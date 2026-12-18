//! WebAssembly and Web Audio host wrapper around [`glottis_core`].
//!
//! By default this crate compiles as strictly safe, zero-external-dependency Rust (`glottis-core`
//! only), exposing [`WasmEngine`] for embedding in WebAssembly hosts or native Rust callers.
//! Enable the optional `wasm-bindings` feature to export JavaScript-facing bindings via
//! `wasm-bindgen`.

#![forbid(unsafe_code)]

use glottis_core::wav::decode_wav;
use glottis_core::{
    Phoneme, SpeakerProfile, StreamingSynthesizer, SynthConfig, Synthesizer,
    clone_voice_from_samples, text_to_utterance,
};
#[cfg(feature = "wasm-bindings")]
use wasm_bindgen::prelude::wasm_bindgen;

/// Stateful speech synthesis engine tailored for WebAssembly and Web Audio hosts.
///
/// Combines offline text-to-speech synthesis ([`Self::synthesize_text`]) with a real-time
/// zero-allocation streaming vocal-tract synthesizer ([`Self::render_chunk`]) and live
/// voice-profile morphing via [`Self::set_preset`], [`Self::set_profile_params`], and
/// [`Self::clone_from_wav_bytes`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "wasm-bindings", wasm_bindgen)]
pub struct WasmEngine {
    config: SynthConfig,
    profile: SpeakerProfile,
    streaming: StreamingSynthesizer,
}

#[cfg_attr(feature = "wasm-bindings", wasm_bindgen)]
impl WasmEngine {
    /// Creates a new [`WasmEngine`] configured for `sample_rate` Hz (clamped to at least 8 kHz)
    /// using the default [`SpeakerProfile::neutral_male`] voice.
    #[cfg_attr(feature = "wasm-bindings", wasm_bindgen(constructor))]
    #[must_use]
    pub fn new(sample_rate: u32) -> Self {
        let config = SynthConfig {
            sample_rate: sample_rate.max(8_000),
            ..SynthConfig::default()
        };
        let profile = SpeakerProfile::neutral_male();
        let streaming = StreamingSynthesizer::new(profile.clone(), config);
        Self {
            config,
            profile,
            streaming,
        }
    }

    /// Returns the active output sample rate in Hz.
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.config.sample_rate
    }

    /// Updates core physical anatomy and speaking-habit parameters on the active speaker profile
    /// and schedules a smooth live morph in the streaming synthesizer.
    ///
    /// Non-finite inputs retain their previous values; finite inputs are clamped to stable
    /// physical ranges.
    pub fn set_profile_params(
        &mut self,
        tract_length_cm: f32,
        base_f0_hz: f32,
        speaking_rate: f32,
        breathiness: f32,
        articulator_stiffness_hz: f32,
        fold_mass_scale: f32,
    ) {
        self.profile.anatomy.tract_length_cm = clamp_finite(
            tract_length_cm,
            12.0,
            22.0,
            self.profile.anatomy.tract_length_cm,
        );
        self.profile.anatomy.fold_mass_scale = clamp_finite(
            fold_mass_scale,
            0.3,
            3.0,
            self.profile.anatomy.fold_mass_scale,
        );
        self.profile.habits.base_f0_hz =
            clamp_finite(base_f0_hz, 45.0, 600.0, self.profile.habits.base_f0_hz);
        self.profile.habits.speaking_rate =
            clamp_finite(speaking_rate, 0.4, 2.5, self.profile.habits.speaking_rate);
        self.profile.habits.breathiness =
            clamp_finite(breathiness, 0.0, 0.8, self.profile.habits.breathiness);
        self.profile.habits.articulator_stiffness_hz = clamp_finite(
            articulator_stiffness_hz,
            5.0,
            60.0,
            self.profile.habits.articulator_stiffness_hz,
        );
        self.streaming.set_profile(self.profile.clone());
    }

    /// Switches the active speaker profile to a built-in preset and morphs the streaming engine
    /// smoothly toward it.
    ///
    /// Supported presets (case-insensitive): `male` (`neutral-male`), `female` (`neutral-female`),
    /// `narrator` (`crisp-narrator`), and `morph` (50/50 blend of male and female).
    ///
    /// # Errors
    /// Returns an error message if `preset` does not match a known preset name.
    pub fn set_preset(&mut self, preset: &str) -> Result<(), String> {
        let normalized = preset.trim().to_ascii_lowercase();
        let profile = match normalized.as_str() {
            "male" | "neutral-male" | "neutral_male" => SpeakerProfile::neutral_male(),
            "female" | "neutral-female" | "neutral_female" => SpeakerProfile::neutral_female(),
            "narrator" | "crisp-narrator" | "crisp_narrator" => SpeakerProfile::crisp_narrator(),
            "morph" => SpeakerProfile::neutral_male().lerp(&SpeakerProfile::neutral_female(), 0.5),
            other => {
                return Err(format!(
                    "unknown preset `{other}` (expected: male, female, narrator, morph)"
                ));
            }
        };
        self.apply_profile(profile);
        Ok(())
    }

    /// Decodes an in-memory WAV payload, fits an anatomical [`SpeakerProfile`] from the audio,
    /// activates it for both offline and streaming synthesis, and returns the serialized
    /// key-value profile text.
    ///
    /// # Errors
    /// Returns an error message if `wav_bytes` is not a valid or supported WAV file.
    pub fn clone_from_wav_bytes(&mut self, wav_bytes: &[u8]) -> Result<String, String> {
        let wav = decode_wav(wav_bytes).map_err(|err| format!("failed to decode WAV: {err}"))?;
        let report = clone_voice_from_samples(&wav.samples, wav.sample_rate, "cloned");
        let text = report.profile.to_profile_text();
        self.apply_profile(report.profile);
        Ok(text)
    }

    /// Returns the active speaker profile formatted as key-value text.
    #[must_use]
    pub fn profile_text(&self) -> String {
        self.profile.to_profile_text()
    }

    /// Synthesizes English `text` (including optional inline tags such as `[stress]`, `[whisper]`,
    /// `[breath]`, and `[pause:200ms]`) into mono floating-point audio in `[-1.0, 1.0]`.
    #[must_use]
    pub fn synthesize_text(&self, text: &str) -> Vec<f32> {
        let utterance = text_to_utterance(text);
        Synthesizer::new(self.profile.clone(), self.config).synthesize(&utterance)
    }

    /// Updates the live streaming articulatory target by phoneme name (case-insensitive, e.g.
    /// `"ah"`, `"ee"`, `"oo"`, `"s"`, `"schwa"`, `"silence"`), target fundamental frequency in Hz,
    /// and whisper mode.
    ///
    /// # Errors
    /// Returns an error message if `phoneme` is not a recognized [`Phoneme`] name.
    pub fn set_target_phoneme(
        &mut self,
        phoneme: &str,
        target_f0_hz: f32,
        whisper: bool,
    ) -> Result<(), String> {
        let parsed = parse_phoneme(phoneme)?;
        self.set_target(parsed, target_f0_hz, whisper);
        Ok(())
    }

    /// Renders mono floating-point audio in `[-1.0, 1.0]` directly into `out` without allocating,
    /// suitable for Web Audio `AudioWorkletProcessor` render quanta.
    pub fn render_chunk(&mut self, out: &mut [f32]) {
        self.streaming.render_chunk(out);
    }
}

impl WasmEngine {
    /// Returns a reference to the target [`SpeakerProfile`].
    #[must_use]
    pub const fn profile(&self) -> &SpeakerProfile {
        &self.profile
    }

    /// Returns the active [`SynthConfig`].
    #[must_use]
    pub const fn config(&self) -> SynthConfig {
        self.config
    }

    /// Updates the live streaming articulatory target [`Phoneme`], fundamental frequency in Hz,
    /// and whisper delivery mode.
    pub fn set_target(&mut self, phoneme: Phoneme, target_f0_hz: f32, whisper: bool) {
        self.streaming.set_target(phoneme, target_f0_hz, whisper);
    }

    fn apply_profile(&mut self, profile: SpeakerProfile) {
        self.streaming.set_profile(profile.clone());
        self.profile = profile;
    }
}

impl Default for WasmEngine {
    fn default() -> Self {
        Self::new(SynthConfig::default().sample_rate)
    }
}

#[inline]
fn clamp_finite(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

fn parse_phoneme(name: &str) -> Result<Phoneme, String> {
    let normalized = name.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "silence" | "sil" => Ok(Phoneme::Silence),
        "breath" => Ok(Phoneme::Breath),
        "ah" => Ok(Phoneme::Ah),
        "ae" => Ok(Phoneme::Ae),
        "ee" => Ok(Phoneme::Ee),
        "ih" => Ok(Phoneme::Ih),
        "eh" => Ok(Phoneme::Eh),
        "uh" => Ok(Phoneme::Uh),
        "oo" => Ok(Phoneme::Oo),
        "uu" => Ok(Phoneme::Uu),
        "oh" => Ok(Phoneme::Oh),
        "aw" => Ok(Phoneme::Aw),
        "er" => Ok(Phoneme::Er),
        "schwa" => Ok(Phoneme::Schwa),
        "m" => Ok(Phoneme::M),
        "n" => Ok(Phoneme::N),
        "ng" => Ok(Phoneme::Ng),
        "l" => Ok(Phoneme::L),
        "r" => Ok(Phoneme::R),
        "w" => Ok(Phoneme::W),
        "y" => Ok(Phoneme::Y),
        "f" => Ok(Phoneme::F),
        "v" => Ok(Phoneme::V),
        "th" => Ok(Phoneme::Th),
        "dh" => Ok(Phoneme::Dh),
        "s" => Ok(Phoneme::S),
        "z" => Ok(Phoneme::Z),
        "sh" => Ok(Phoneme::Sh),
        "zh" => Ok(Phoneme::Zh),
        "h" => Ok(Phoneme::H),
        "p" => Ok(Phoneme::P),
        "b" => Ok(Phoneme::B),
        "t" => Ok(Phoneme::T),
        "d" => Ok(Phoneme::D),
        "k" => Ok(Phoneme::K),
        "g" => Ok(Phoneme::G),
        other => Err(format!("unknown phoneme `{other}`")),
    }
}

#[cfg(test)]
mod tests {
    use glottis_core::wav::encode_wav_i16;

    use super::*;

    #[test]
    fn new_synthesize_text_and_render_chunk() {
        let mut engine = WasmEngine::new(44_100);
        assert_eq!(engine.sample_rate(), 44_100);

        let audio = engine.synthesize_text("Hello world");
        assert!(!audio.is_empty(), "expected non-empty synthesized audio");
        assert!(
            audio
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
            "synthesized text contained non-finite or out-of-range samples"
        );
        let text_rms = (audio.iter().map(|s| s * s).sum::<f32>() / (audio.len() as f32)).sqrt();
        assert!(text_rms > 0.01, "expected audible text RMS, got {text_rms}");

        engine.set_target(Phoneme::Ah, 125.0, false);
        let mut streamed = Vec::with_capacity(128 * 100);
        let mut chunk = [0.0_f32; 128];
        for _ in 0..100 {
            engine.render_chunk(&mut chunk);
            streamed.extend_from_slice(&chunk);
        }
        assert!(
            streamed
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
            "streamed chunk contained non-finite or out-of-range samples"
        );
        let stream_rms =
            (streamed.iter().map(|s| s * s).sum::<f32>() / (streamed.len() as f32)).sqrt();
        assert!(
            stream_rms > 0.001,
            "expected audible streamed RMS, got {stream_rms}"
        );
    }

    #[test]
    fn set_preset_and_profile_params() {
        let mut engine = WasmEngine::default();
        engine.set_preset("female").expect("valid female preset");
        assert_eq!(engine.profile().name, "neutral-female");

        engine
            .set_preset("Narrator")
            .expect("case-insensitive narrator preset");
        assert_eq!(engine.profile().name, "crisp-narrator");

        engine.set_preset("morph").expect("valid morph preset");
        assert!(engine.set_preset("unknown-voice").is_err());

        engine.set_profile_params(15.5, 190.0, 1.15, 0.2, 24.0, 0.85);
        assert!((engine.profile().anatomy.tract_length_cm - 15.5).abs() < 1e-5);
        assert!((engine.profile().habits.base_f0_hz - 190.0).abs() < 1e-5);
        assert!((engine.profile().habits.speaking_rate - 1.15).abs() < 1e-5);
        assert!((engine.profile().habits.breathiness - 0.2).abs() < 1e-5);
        assert!((engine.profile().habits.articulator_stiffness_hz - 24.0).abs() < 1e-5);
        assert!((engine.profile().anatomy.fold_mass_scale - 0.85).abs() < 1e-5);

        // Non-finite inputs retain previous values and out-of-range inputs are clamped.
        engine.set_profile_params(f32::NAN, 9999.0, 0.0, f32::INFINITY, 1.0, -5.0);
        assert!((engine.profile().anatomy.tract_length_cm - 15.5).abs() < 1e-5);
        assert!((engine.profile().habits.base_f0_hz - 600.0).abs() < 1e-5);
        assert!((engine.profile().habits.speaking_rate - 0.4).abs() < 1e-5);
        assert!((engine.profile().habits.breathiness - 0.2).abs() < 1e-5);
        assert!((engine.profile().habits.articulator_stiffness_hz - 5.0).abs() < 1e-5);
        assert!((engine.profile().anatomy.fold_mass_scale - 0.3).abs() < 1e-5);
    }

    #[test]
    fn clone_from_wav_bytes_roundtrip_and_error() {
        let mut engine = WasmEngine::new(22_050);
        assert!(engine.clone_from_wav_bytes(b"not a wav").is_err());

        let samples = engine.synthesize_text("ah");
        let mut wav_bytes = Vec::new();
        encode_wav_i16(&mut wav_bytes, engine.sample_rate(), &samples).expect("encode wav");

        let profile_text = engine
            .clone_from_wav_bytes(&wav_bytes)
            .expect("clone from wav bytes");
        assert!(profile_text.contains("name=cloned"));
        assert_eq!(engine.profile().name, "cloned");
        assert_eq!(engine.profile_text(), profile_text);
    }

    #[test]
    fn set_target_phoneme_parses_names() {
        let mut engine = WasmEngine::new(44_100);
        engine
            .set_target_phoneme("Ee", 200.0, false)
            .expect("valid phoneme");
        engine
            .set_target_phoneme("sil", 120.0, true)
            .expect("valid silence alias");
        assert!(
            engine
                .set_target_phoneme("not_a_phoneme", 120.0, false)
                .is_err()
        );
    }
}
