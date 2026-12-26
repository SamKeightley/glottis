//! Self-contained speaker profile: anatomy, habits, cloned glottal source, and speaker units.
//!
//! Voice files are used only while a profile is built. Speaking later reads this file alone.

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

use crate::consonant_table::{SPEAKER_CONSONANTS, SpeakerConsonant, SpeakerConsonantTable};
use crate::diphone::DiphoneBank;
use crate::lf_glottis::{GlottalManifold, GlottalWavetable, GlottalWavetableBank};
use crate::profile::SpeakerProfile;
use crate::vowel_table::{SPEAKER_VOWELS, SpeakerVowel, SpeakerVowelTable};

/// Marks the binary unit bank stored after the text profile in `.xvx` files.
const UNITS_MARKER: &[u8] = b"\nunits_xbank_v1=";
/// Legacy embedded unit-bank marker accepted when loading `.phonate` profiles.
const LEGACY_PHONATE_UNITS_MARKER: &[u8] = b"\nunits_pbank_v1=";
/// Legacy embedded unit-bank marker accepted when loading pre-rename `.glottis` profiles.
const LEGACY_UNITS_MARKER: &[u8] = b"\nunits_gbank_v1=";

/// Cloned source stored beside the scalar speaker profile.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StoredGlottalSource {
    /// Soft, modal, and pressed inverse-filtered pulses, when clone extracted them.
    pub wavetable_bank: Option<GlottalWavetableBank>,
    /// Multi-cycle residual manifold harvested from the reference voice.
    pub glottal_manifold: Option<GlottalManifold>,
}

impl StoredGlottalSource {
    /// True when at least one cloned source table is present.
    #[must_use]
    pub fn is_present(&self) -> bool {
        self.wavetable_bank.is_some() || self.glottal_manifold.is_some()
    }
}

/// Speaker identity that can be saved once and used later without the original recordings.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceProfile {
    /// Anatomy and speaking habits.
    pub speaker: SpeakerProfile,
    /// Cloned glottal source. Empty for presets and older profile files.
    pub source: StoredGlottalSource,
    /// Speaker vowel formants measured while the profile was built.
    pub vowels: SpeakerVowelTable,
    /// Speaker fricative spectra measured while the profile was built.
    pub consonants: SpeakerConsonantTable,
    /// Median internal pause measured from the reference voice, in seconds. `0.0` keeps defaults.
    pub pause_median_s: f32,
    /// Optional speaker unit inventory embedded directly after the text profile (`units_xbank_v1`).
    pub units: Option<DiphoneBank>,
    /// Optional path to this speaker's own Multisyn `.xbank` (or legacy `.pbank`/`.gbank`) unit bank.
    pub unit_bank: Option<String>,
}

impl VoiceProfile {
    /// Builds a voice profile from a speaker and an optional cloned source.
    #[must_use]
    pub fn new(speaker: SpeakerProfile, source: StoredGlottalSource) -> Self {
        Self {
            speaker,
            source,
            vowels: SpeakerVowelTable::empty(),
            consonants: SpeakerConsonantTable::empty(),
            pause_median_s: 0.0,
            units: None,
            unit_bank: None,
        }
    }

    /// Attaches a measured vowel table.
    #[must_use]
    pub fn with_vowels(mut self, vowels: SpeakerVowelTable) -> Self {
        self.vowels = vowels;
        self
    }

    /// Attaches a measured fricative table.
    #[must_use]
    pub fn with_consonants(mut self, consonants: SpeakerConsonantTable) -> Self {
        self.consonants = consonants;
        self
    }

    /// Attaches a measured median pause.
    #[must_use]
    pub fn with_pause_median_s(mut self, pause_median_s: f32) -> Self {
        self.pause_median_s = if pause_median_s.is_finite() {
            pause_median_s.clamp(0.0, 0.70)
        } else {
            0.0
        };
        self
    }

    /// Attaches this speaker's unit inventory.
    #[must_use]
    pub fn with_units(mut self, units: DiphoneBank) -> Self {
        self.units = Some(units);
        self
    }

    /// Attaches a speaker-owned `.xbank` (or legacy `.pbank`/`.gbank`) unit bank path (sanitizing whitespace/newlines).
    #[must_use]
    pub fn with_unit_bank(mut self, path: impl Into<String>) -> Self {
        let cleaned = path.into().replace(['\r', '\n'], "").trim().to_owned();
        self.unit_bank = (!cleaned.is_empty()).then_some(cleaned);
        self
    }

    /// Serializes the speaker and any cloned source into the profile text format.
    #[must_use]
    pub fn to_profile_text(&self) -> String {
        let mut text = self.speaker.to_profile_text();
        if self.vowels.is_present() {
            text.push_str("vowel_version=1\n");
            for phoneme in SPEAKER_VOWELS {
                if let (Some(key), Some(vowel)) =
                    (SpeakerVowelTable::key(phoneme), self.vowels.get(phoneme))
                {
                    let _ = writeln!(
                        text,
                        "{key}={:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{}",
                        vowel.f_hz[0],
                        vowel.f_hz[1],
                        vowel.f_hz[2],
                        vowel.f_hz[3],
                        vowel.b_hz[0],
                        vowel.b_hz[1],
                        vowel.b_hz[2],
                        vowel.b_hz[3],
                        vowel.frames
                    );
                }
            }
        }
        if self.pause_median_s >= 0.05 {
            let _ = writeln!(text, "pause_median_s={:.3}", self.pause_median_s);
        }
        if let Some(ref bank) = self.unit_bank {
            let cleaned = bank.replace(['\r', '\n'], "");
            let trimmed = cleaned.trim();
            if !trimmed.is_empty() {
                let _ = writeln!(text, "unit_bank={trimmed}");
            }
        }
        if self.consonants.is_present() {
            text.push_str("consonant_version=1\n");
            for phoneme in SPEAKER_CONSONANTS {
                if let (Some(key), Some(consonant)) = (
                    SpeakerConsonantTable::key(phoneme),
                    self.consonants.get(phoneme),
                ) {
                    let _ = writeln!(
                        text,
                        "{key}={:.2},{:.2},{}",
                        consonant.peak_hz, consonant.centroid_hz, consonant.frames
                    );
                }
            }
        }
        if !self.source.is_present() {
            return text;
        }
        text.push_str("source_version=1\n");
        if let Some(bank) = self.source.wavetable_bank {
            write_wavetable(&mut text, "soft", &bank.soft);
            write_wavetable(&mut text, "modal", &bank.modal);
            write_wavetable(&mut text, "pressed", &bank.pressed);
        }
        if let Some(manifold) = &self.source.glottal_manifold {
            let _ = writeln!(text, "manifold_blend={:.5}", manifold.blend);
            let _ = writeln!(text, "manifold_cycles={}", manifold.cycles.len());
            for (index, cycle) in manifold.cycles.iter().enumerate() {
                let _ = writeln!(text, "manifold_cycle_{index}={}", encode_f32s(cycle));
                let env = manifold
                    .stochastic_envs
                    .get(index)
                    .copied()
                    .unwrap_or([1.0; 128]);
                let _ = writeln!(text, "manifold_env_{index}={}", encode_f32s(&env));
            }
        }
        text
    }

    /// Parses a profile file, including a cloned source when the file contains one.
    ///
    /// # Errors
    /// Returns an error string if the speaker profile or a stored source table is malformed.
    pub fn from_profile_text(text: &str) -> Result<Self, String> {
        let speaker = SpeakerProfile::from_profile_text(text)?;
        let source = parse_source(text)?;
        let vowels = parse_vowels(text)?;
        let consonants = parse_consonants(text)?;
        let pause_median_s = parse_pause_median(text)?;
        let unit_bank = parse_unit_bank(text);
        Ok(Self {
            speaker,
            source,
            vowels,
            consonants,
            pause_median_s,
            units: None,
            unit_bank,
        })
    }

    /// Saves this voice profile to disk.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if the file cannot be written.
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        let mut bytes = self.to_profile_text().into_bytes();
        if let Some(units) = &self.units {
            let encoded = units.save_to_bytes();
            bytes.extend_from_slice(UNITS_MARKER);
            bytes.extend_from_slice(encoded.len().to_string().as_bytes());
            bytes.push(b'\n');
            bytes.extend_from_slice(&encoded);
        }
        fs::write(path, bytes)
    }

    /// Loads a voice profile from disk, including a stored unit bank when the file has one.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if the file cannot be read or parsed.
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_profile_bytes(&bytes)
            .map_err(|msg| io::Error::new(io::ErrorKind::InvalidData, msg))
    }

    /// Parses a profile file that may end with a binary unit bank.
    ///
    /// # Errors
    /// Returns an error string if the text profile or the stored unit bank is malformed.
    pub fn from_profile_bytes(bytes: &[u8]) -> Result<Self, String> {
        let (text_bytes, units) = split_units(bytes)?;
        let text = std::str::from_utf8(text_bytes)
            .map_err(|_| String::from("profile text is not valid UTF-8"))?;
        let mut profile = Self::from_profile_text(text)?;
        profile.units = units;
        Ok(profile)
    }
}

fn split_units(bytes: &[u8]) -> Result<(&[u8], Option<DiphoneBank>), String> {
    let Some((marker_at, marker)) = find_marker(bytes, UNITS_MARKER)
        .map(|pos| (pos, UNITS_MARKER))
        .or_else(|| {
            find_marker(bytes, LEGACY_PHONATE_UNITS_MARKER)
                .map(|pos| (pos, LEGACY_PHONATE_UNITS_MARKER))
        })
        .or_else(|| find_marker(bytes, LEGACY_UNITS_MARKER).map(|pos| (pos, LEGACY_UNITS_MARKER)))
    else {
        return Ok((bytes, None));
    };
    let after_marker = marker_at + marker.len();
    let Some(line_end) = bytes[after_marker..].iter().position(|byte| *byte == b'\n') else {
        return Err(String::from("units_gbank_v1 is missing its byte length"));
    };
    let len_text = std::str::from_utf8(&bytes[after_marker..after_marker + line_end])
        .map_err(|_| String::from("units_gbank_v1 length is not valid UTF-8"))?;
    let len = len_text
        .parse::<usize>()
        .map_err(|err| format!("invalid units_gbank_v1 length: {err}"))?;
    let payload_at = after_marker + line_end + 1;
    let payload_end = payload_at
        .checked_add(len)
        .ok_or_else(|| String::from("units_gbank_v1 payload length overflow"))?;
    let payload = bytes
        .get(payload_at..payload_end)
        .ok_or_else(|| String::from("units_gbank_v1 payload is truncated"))?;
    if payload_end != bytes.len() {
        return Err(String::from(
            "units_gbank_v1 payload length does not match the file",
        ));
    }
    let bank = DiphoneBank::load_from_bytes(payload)?;
    Ok((&bytes[..marker_at], Some(bank)))
}

fn find_marker(bytes: &[u8], marker: &[u8]) -> Option<usize> {
    bytes
        .windows(marker.len())
        .rposition(|window| window == marker)
}

fn write_wavetable(text: &mut String, effort: &str, table: &GlottalWavetable) {
    let _ = writeln!(text, "wt_{effort}_blend={:.5}", table.blend);
    let _ = writeln!(
        text,
        "wt_{effort}_has_derivative={}",
        u8::from(table.has_derivative)
    );
    let _ = writeln!(text, "wt_{effort}_samples={}", encode_f32s(&table.samples));
    let _ = writeln!(
        text,
        "wt_{effort}_derivative={}",
        encode_f32s(&table.derivative)
    );
    let _ = writeln!(
        text,
        "wt_{effort}_stochastic={}",
        encode_f32s(&table.stochastic_env)
    );
}

fn encode_f32s(values: &[f32]) -> String {
    values
        .iter()
        .map(|value| format!("{value:.5}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn parse_f32_list(
    value: &str,
    expect: usize,
    key: &str,
    line_no: usize,
) -> Result<Vec<f32>, String> {
    let parts: Vec<&str> = value.split(',').collect();
    if parts.len() != expect {
        return Err(format!(
            "line {line_no}: expected {expect} comma-separated floats for `{key}`, got {}",
            parts.len()
        ));
    }
    let mut out = Vec::with_capacity(expect);
    for part in parts {
        let parsed = part
            .trim()
            .parse::<f32>()
            .map_err(|err| format!("line {line_no}: invalid float for `{key}`: {err}"))?;
        if !parsed.is_finite() {
            return Err(format!("line {line_no}: non-finite float for `{key}`"));
        }
        out.push(parsed);
    }
    Ok(out)
}

fn parse_array(value: &str, key: &str, line_no: usize) -> Result<[f32; 128], String> {
    let values = parse_f32_list(value, 128, key, line_no)?;
    let mut out = [0.0_f32; 128];
    out.copy_from_slice(&values);
    Ok(out)
}

fn parse_pause_median(text: &str) -> Result<f32, String> {
    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim() != "pause_median_s" {
            continue;
        }
        let parsed = value
            .trim()
            .parse::<f32>()
            .map_err(|err| format!("line {}: invalid pause_median_s: {err}", line_no + 1))?;
        if !parsed.is_finite() {
            return Err(format!("line {}: non-finite pause_median_s", line_no + 1));
        }
        return Ok(parsed.clamp(0.0, 0.70));
    }
    Ok(0.0)
}

fn parse_unit_bank(text: &str) -> Option<String> {
    for raw_line in text.lines() {
        let line = raw_line.trim();
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim() == "unit_bank" {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

fn parse_consonants(text: &str) -> Result<SpeakerConsonantTable, String> {
    let mut table = SpeakerConsonantTable::empty();
    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let line_no = line_no + 1;
        if key == "consonant_version" {
            if value.trim() != "1" {
                return Err(format!(
                    "line {line_no}: unsupported consonant_version `{}`",
                    value.trim()
                ));
            }
            continue;
        }
        let Some(phoneme) = SpeakerConsonantTable::phoneme_for_key(key) else {
            continue;
        };
        let parts: Vec<&str> = value.split(',').collect();
        if parts.len() != 3 {
            return Err(format!(
                "line {line_no}: expected 3 comma-separated values for `{key}`, got {}",
                parts.len()
            ));
        }
        let peak_hz = parts[0]
            .trim()
            .parse::<f32>()
            .map_err(|err| format!("line {line_no}: invalid peak for `{key}`: {err}"))?;
        let centroid_hz = parts[1]
            .trim()
            .parse::<f32>()
            .map_err(|err| format!("line {line_no}: invalid centroid for `{key}`: {err}"))?;
        let frames = parts[2]
            .trim()
            .parse::<u16>()
            .map_err(|err| format!("line {line_no}: invalid frame count for `{key}`: {err}"))?;
        if !peak_hz.is_finite() || !centroid_hz.is_finite() {
            return Err(format!("line {line_no}: non-finite value for `{key}`"));
        }
        table.set(
            phoneme,
            SpeakerConsonant {
                peak_hz,
                centroid_hz,
                frames,
            },
        );
    }
    Ok(table)
}

fn parse_vowels(text: &str) -> Result<SpeakerVowelTable, String> {
    let mut table = SpeakerVowelTable::empty();
    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let line_no = line_no + 1;
        if key == "vowel_version" {
            if value.trim() != "1" {
                return Err(format!(
                    "line {line_no}: unsupported vowel_version `{}`",
                    value.trim()
                ));
            }
            continue;
        }
        let Some(phoneme) = SpeakerVowelTable::phoneme_for_key(key) else {
            continue;
        };
        let parts: Vec<&str> = value.split(',').collect();
        if parts.len() != 9 {
            return Err(format!(
                "line {line_no}: expected 9 comma-separated values for `{key}`, got {}",
                parts.len()
            ));
        }
        let mut nums = [0.0_f32; 8];
        for (index, part) in parts[..8].iter().enumerate() {
            let parsed = part
                .trim()
                .parse::<f32>()
                .map_err(|err| format!("line {line_no}: invalid float for `{key}`: {err}"))?;
            if !parsed.is_finite() {
                return Err(format!("line {line_no}: non-finite float for `{key}`"));
            }
            nums[index] = parsed;
        }
        let frames = parts[8]
            .trim()
            .parse::<u16>()
            .map_err(|err| format!("line {line_no}: invalid frame count for `{key}`: {err}"))?;
        table.set(
            phoneme,
            SpeakerVowel {
                f_hz: [nums[0], nums[1], nums[2], nums[3]],
                b_hz: [nums[4], nums[5], nums[6], nums[7]],
                frames,
            },
        );
    }
    Ok(table)
}

#[allow(clippy::too_many_lines)]
fn parse_source(text: &str) -> Result<StoredGlottalSource, String> {
    let mut soft = GlottalWavetable::default();
    let mut modal = GlottalWavetable::default();
    let mut pressed = GlottalWavetable::default();
    let mut saw_soft = false;
    let mut saw_modal = false;
    let mut saw_pressed = false;
    let mut manifold_blend = None;
    let mut manifold_count = None;
    let mut cycles: Vec<Option<[f32; 128]>> = Vec::new();
    let mut envs: Vec<Option<[f32; 128]>> = Vec::new();

    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let value = value.trim();
        let line_no = line_no + 1;
        match key {
            "source_version" => {
                if value != "1" {
                    return Err(format!(
                        "line {line_no}: unsupported source_version `{value}`"
                    ));
                }
            }
            "wt_soft_blend" => {
                soft.blend = parse_scalar(value, key, line_no)?;
                saw_soft = true;
            }
            "wt_modal_blend" => {
                modal.blend = parse_scalar(value, key, line_no)?;
                saw_modal = true;
            }
            "wt_pressed_blend" => {
                pressed.blend = parse_scalar(value, key, line_no)?;
                saw_pressed = true;
            }
            "wt_soft_has_derivative" => soft.has_derivative = parse_flag(value, key, line_no)?,
            "wt_modal_has_derivative" => modal.has_derivative = parse_flag(value, key, line_no)?,
            "wt_pressed_has_derivative" => {
                pressed.has_derivative = parse_flag(value, key, line_no)?;
            }
            "wt_soft_samples" => soft.samples = parse_array(value, key, line_no)?,
            "wt_modal_samples" => modal.samples = parse_array(value, key, line_no)?,
            "wt_pressed_samples" => pressed.samples = parse_array(value, key, line_no)?,
            "wt_soft_derivative" => soft.derivative = parse_array(value, key, line_no)?,
            "wt_modal_derivative" => modal.derivative = parse_array(value, key, line_no)?,
            "wt_pressed_derivative" => pressed.derivative = parse_array(value, key, line_no)?,
            "wt_soft_stochastic" => soft.stochastic_env = parse_array(value, key, line_no)?,
            "wt_modal_stochastic" => modal.stochastic_env = parse_array(value, key, line_no)?,
            "wt_pressed_stochastic" => pressed.stochastic_env = parse_array(value, key, line_no)?,
            "manifold_blend" => manifold_blend = Some(parse_scalar(value, key, line_no)?),
            "manifold_cycles" => {
                let count = value
                    .parse::<usize>()
                    .map_err(|err| format!("line {line_no}: invalid manifold_cycles: {err}"))?;
                if count > 32 {
                    return Err(format!("line {line_no}: manifold_cycles exceeds 32"));
                }
                manifold_count = Some(count);
                cycles.resize(count, None);
                envs.resize(count, None);
            }
            _ if key.starts_with("manifold_cycle_") => {
                let index = parse_index(key, "manifold_cycle_", line_no)?;
                ensure_slot(&mut cycles, index);
                cycles[index] = Some(parse_array(value, key, line_no)?);
            }
            _ if key.starts_with("manifold_env_") => {
                let index = parse_index(key, "manifold_env_", line_no)?;
                ensure_slot(&mut envs, index);
                envs[index] = Some(parse_array(value, key, line_no)?);
            }
            _ => {}
        }
    }

    let wavetable_bank = if saw_soft || saw_modal || saw_pressed {
        let fallback = if saw_modal {
            modal
        } else if saw_soft {
            soft
        } else {
            pressed
        };
        Some(GlottalWavetableBank {
            soft: if saw_soft { soft } else { fallback },
            modal: if saw_modal { modal } else { fallback },
            pressed: if saw_pressed { pressed } else { fallback },
        })
    } else {
        None
    };

    let glottal_manifold = if let (Some(blend), Some(count)) = (manifold_blend, manifold_count) {
        let mut ready_cycles = Vec::with_capacity(count);
        let mut ready_envs = Vec::with_capacity(count);
        for index in 0..count {
            let cycle = cycles
                .get(index)
                .copied()
                .flatten()
                .ok_or_else(|| format!("missing manifold_cycle_{index}"))?;
            let env = envs.get(index).copied().flatten().unwrap_or([1.0; 128]);
            ready_cycles.push(cycle);
            ready_envs.push(env);
        }
        GlottalManifold::from_cycles(&ready_cycles, &ready_envs, blend)
    } else {
        None
    };

    Ok(StoredGlottalSource {
        wavetable_bank,
        glottal_manifold,
    })
}

fn parse_scalar(value: &str, key: &str, line_no: usize) -> Result<f32, String> {
    let parsed = value
        .parse::<f32>()
        .map_err(|err| format!("line {line_no}: invalid float for `{key}`: {err}"))?;
    if !parsed.is_finite() {
        return Err(format!("line {line_no}: non-finite float for `{key}`"));
    }
    Ok(parsed)
}

fn parse_flag(value: &str, key: &str, line_no: usize) -> Result<bool, String> {
    match value {
        "1" | "true" => Ok(true),
        "0" | "false" => Ok(false),
        _ => Err(format!("line {line_no}: expected 0 or 1 for `{key}`")),
    }
}

const MAX_MANIFOLD_CYCLES: usize = 32;

fn parse_index(key: &str, prefix: &str, line_no: usize) -> Result<usize, String> {
    let index = key[prefix.len()..]
        .parse::<usize>()
        .map_err(|err| format!("line {line_no}: invalid index in `{key}`: {err}"))?;
    if index >= MAX_MANIFOLD_CYCLES {
        return Err(format!(
            "line {line_no}: index {index} in `{key}` exceeds maximum {}",
            MAX_MANIFOLD_CYCLES - 1
        ));
    }
    Ok(index)
}

fn ensure_slot(slots: &mut Vec<Option<[f32; 128]>>, index: usize) {
    if slots.len() <= index {
        slots.resize(index + 1, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consonant_table::{SpeakerConsonant, SpeakerConsonantTable};
    use crate::prosody::Phoneme;

    fn sample_table(blend: f32, seed: f32) -> GlottalWavetable {
        let mut table = GlottalWavetable {
            blend,
            has_derivative: true,
            ..GlottalWavetable::default()
        };
        for index in 0..128 {
            let phase = index as f32 / 128.0;
            table.samples[index] = (phase * seed).sin();
            table.derivative[index] = (phase * seed).cos() - 0.2;
            table.stochastic_env[index] = 0.8 + 0.2 * phase;
        }
        table
    }

    #[test]
    fn cloned_source_round_trips_inside_the_profile() {
        let bank = GlottalWavetableBank {
            soft: sample_table(0.41, 1.3),
            modal: sample_table(0.66, 1.7),
            pressed: sample_table(0.82, 2.1),
        };
        let cycles = vec![
            sample_table(0.5, 1.1).derivative,
            sample_table(0.5, 1.4).derivative,
        ];
        let envs = vec![
            sample_table(0.5, 1.1).stochastic_env,
            sample_table(0.5, 1.4).stochastic_env,
        ];
        let manifold = GlottalManifold::from_cycles(&cycles, &envs, 0.55).expect("manifold");
        let profile = VoiceProfile::new(
            SpeakerProfile::neutral_male(),
            StoredGlottalSource {
                wavetable_bank: Some(bank),
                glottal_manifold: Some(manifold),
            },
        );

        let parsed = VoiceProfile::from_profile_text(&profile.to_profile_text()).expect("parse");
        let restored = parsed.source.wavetable_bank.expect("bank");
        assert!((restored.modal.blend - 0.66).abs() < 1e-4);
        assert!(restored.pressed.has_derivative);
        assert!((restored.soft.samples[16] - bank.soft.samples[16]).abs() < 1e-4);
        let restored_manifold = parsed.source.glottal_manifold.expect("manifold");
        assert_eq!(restored_manifold.cycles.len(), 2);
        assert!((restored_manifold.blend - 0.55).abs() < 1e-3);
    }

    #[test]
    fn older_profiles_without_a_source_still_load() {
        let text = SpeakerProfile::neutral_female().to_profile_text();
        let parsed = VoiceProfile::from_profile_text(&text).expect("legacy profile");
        assert!(!parsed.source.is_present());
        assert!(!parsed.vowels.is_present());
        assert!(!parsed.consonants.is_present());
        assert_eq!(parsed.pause_median_s, 0.0);
        assert_eq!(parsed.speaker.name, SpeakerProfile::neutral_female().name);
    }

    #[test]
    fn vowel_table_round_trips_inside_the_profile() {
        let mut vowels = SpeakerVowelTable::empty();
        vowels.set(
            Phoneme::Ah,
            SpeakerVowel {
                f_hz: [710.0, 1180.0, 2460.0, 3380.0],
                b_hz: [90.0, 120.0, 150.0, 220.0],
                frames: 18,
            },
        );
        let profile = VoiceProfile::new(
            SpeakerProfile::neutral_male(),
            StoredGlottalSource::default(),
        )
        .with_vowels(vowels);
        let parsed = VoiceProfile::from_profile_text(&profile.to_profile_text()).expect("parse");
        let ah = parsed.vowels.get(Phoneme::Ah).expect("ah");
        assert!((ah.f_hz[1] - 1180.0).abs() < 0.05);
        assert_eq!(ah.frames, 18);
        assert_eq!(parsed.vowels.len(), 1);
    }

    #[test]
    fn consonant_table_round_trips_inside_the_profile() {
        let mut consonants = SpeakerConsonantTable::empty();
        consonants.set(
            Phoneme::S,
            SpeakerConsonant {
                peak_hz: 6400.0,
                centroid_hz: 6100.0,
                frames: 11,
            },
        );
        let profile = VoiceProfile::new(
            SpeakerProfile::neutral_male(),
            StoredGlottalSource::default(),
        )
        .with_consonants(consonants);
        let parsed = VoiceProfile::from_profile_text(&profile.to_profile_text()).expect("parse");
        let ess = parsed.consonants.get(Phoneme::S).expect("s");
        assert!((ess.peak_hz - 6400.0).abs() < 0.05);
        assert_eq!(ess.frames, 11);
    }

    #[test]
    fn pause_median_round_trips_inside_the_profile() {
        let profile = VoiceProfile::new(
            SpeakerProfile::neutral_male(),
            StoredGlottalSource::default(),
        )
        .with_pause_median_s(0.184);
        let parsed = VoiceProfile::from_profile_text(&profile.to_profile_text()).expect("parse");
        assert!((parsed.pause_median_s - 0.184).abs() < 0.001);
    }

    #[test]
    fn unit_bank_round_trips_inside_the_profile() {
        let profile = VoiceProfile::new(
            SpeakerProfile::neutral_male(),
            StoredGlottalSource::default(),
        )
        .with_unit_bank("banks/skif_uk.gbank");
        let parsed = VoiceProfile::from_profile_text(&profile.to_profile_text()).expect("parse");
        assert_eq!(parsed.unit_bank.as_deref(), Some("banks/skif_uk.gbank"));
    }

    #[test]
    fn rejects_out_of_bounds_manifold_indices_and_units_overflow() {
        let base = SpeakerProfile::neutral_male().to_profile_text();
        let huge_idx = format!("{base}source_version=1\nmanifold_cycle_1000000000=0\n");
        assert!(VoiceProfile::from_profile_text(&huge_idx).is_err());

        let max_idx = format!("{base}source_version=1\nmanifold_cycle_{}=0\n", usize::MAX);
        assert!(VoiceProfile::from_profile_text(&max_idx).is_err());

        let boundary_idx = format!("{base}source_version=1\nmanifold_env_32=0\n");
        assert!(VoiceProfile::from_profile_text(&boundary_idx).is_err());

        let overflow_units = format!("{base}\nunits_gbank_v1={}\n", usize::MAX);
        assert!(VoiceProfile::from_profile_bytes(overflow_units.as_bytes()).is_err());

        let bank = DiphoneBank::from_units(crate::BankSpeakerMeta::default(), Vec::new());
        let bank_bytes = bank.save_to_bytes();

        for marker in [
            UNITS_MARKER,
            LEGACY_PHONATE_UNITS_MARKER,
            LEGACY_UNITS_MARKER,
        ] {
            let mut embedded = base.clone().into_bytes();
            embedded.extend_from_slice(marker);
            embedded.extend_from_slice(bank_bytes.len().to_string().as_bytes());
            embedded.push(b'\n');
            embedded.extend_from_slice(&bank_bytes);
            let loaded = VoiceProfile::from_profile_bytes(&embedded)
                .expect("xbank/pbank/gbank embedded profile markers all load");
            assert!(loaded.units.is_some());
        }
    }
}
