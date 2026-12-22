//! Self-contained speaker profile: anatomy, habits, and the cloned glottal source.
//!
//! Voice files are used only while a profile is built. Speaking later reads this file alone.

use std::fs;
use std::io;
use std::path::Path;

use crate::lf_glottis::{GlottalManifold, GlottalWavetable, GlottalWavetableBank};
use crate::profile::SpeakerProfile;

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
}

impl VoiceProfile {
    /// Builds a voice profile from a speaker and an optional cloned source.
    #[must_use]
    pub fn new(speaker: SpeakerProfile, source: StoredGlottalSource) -> Self {
        Self { speaker, source }
    }

    /// Serializes the speaker and any cloned source into the profile text format.
    #[must_use]
    pub fn to_profile_text(&self) -> String {
        let mut text = self.speaker.to_profile_text();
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
            text.push_str(&format!("manifold_blend={:.5}\n", manifold.blend));
            text.push_str(&format!("manifold_cycles={}\n", manifold.cycles.len()));
            for (index, cycle) in manifold.cycles.iter().enumerate() {
                text.push_str(&format!("manifold_cycle_{index}={}\n", encode_f32s(cycle)));
                let env = manifold
                    .stochastic_envs
                    .get(index)
                    .copied()
                    .unwrap_or([1.0; 128]);
                text.push_str(&format!("manifold_env_{index}={}\n", encode_f32s(&env)));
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
        Ok(Self { speaker, source })
    }

    /// Saves this voice profile to disk.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if the file cannot be written.
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        fs::write(path, self.to_profile_text())
    }

    /// Loads a voice profile from disk.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if the file cannot be read or parsed.
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let text = fs::read_to_string(path)?;
        Self::from_profile_text(&text).map_err(|msg| io::Error::new(io::ErrorKind::InvalidData, msg))
    }
}

fn write_wavetable(text: &mut String, effort: &str, table: &GlottalWavetable) {
    text.push_str(&format!("wt_{effort}_blend={:.5}\n", table.blend));
    text.push_str(&format!(
        "wt_{effort}_has_derivative={}\n",
        u8::from(table.has_derivative)
    ));
    text.push_str(&format!("wt_{effort}_samples={}\n", encode_f32s(&table.samples)));
    text.push_str(&format!(
        "wt_{effort}_derivative={}\n",
        encode_f32s(&table.derivative)
    ));
    text.push_str(&format!(
        "wt_{effort}_stochastic={}\n",
        encode_f32s(&table.stochastic_env)
    ));
}

fn encode_f32s(values: &[f32]) -> String {
    values
        .iter()
        .map(|value| format!("{value:.5}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn parse_f32_list(value: &str, expect: usize, key: &str, line_no: usize) -> Result<Vec<f32>, String> {
    let parts: Vec<&str> = value.split(',').collect();
    if parts.len() != expect {
        return Err(format!(
            "line {line_no}: expected {expect} comma-separated floats for `{key}`, got {}",
            parts.len()
        ));
    }
    let mut out = Vec::with_capacity(expect);
    for part in parts {
        let parsed = part.trim().parse::<f32>().map_err(|err| {
            format!("line {line_no}: invalid float for `{key}`: {err}")
        })?;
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
            "wt_pressed_has_derivative" => pressed.has_derivative = parse_flag(value, key, line_no)?,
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
                let count = value.parse::<usize>().map_err(|err| {
                    format!("line {line_no}: invalid manifold_cycles: {err}")
                })?;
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
            let cycle = cycles.get(index).copied().flatten().ok_or_else(|| {
                format!("missing manifold_cycle_{index}")
            })?;
            let env = envs
                .get(index)
                .copied()
                .flatten()
                .unwrap_or([1.0; 128]);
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

fn parse_index(key: &str, prefix: &str, line_no: usize) -> Result<usize, String> {
    key[prefix.len()..]
        .parse::<usize>()
        .map_err(|err| format!("line {line_no}: invalid index in `{key}`: {err}"))
}

fn ensure_slot(slots: &mut Vec<Option<[f32; 128]>>, index: usize) {
    if slots.len() <= index {
        slots.resize(index + 1, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_table(blend: f32, seed: f32) -> GlottalWavetable {
        let mut table = GlottalWavetable::default();
        table.blend = blend;
        table.has_derivative = true;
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
        let cycles = vec![sample_table(0.5, 1.1).derivative, sample_table(0.5, 1.4).derivative];
        let envs = vec![sample_table(0.5, 1.1).stochastic_env, sample_table(0.5, 1.4).stochastic_env];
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
        assert_eq!(parsed.speaker.name, SpeakerProfile::neutral_female().name);
    }
}
