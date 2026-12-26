//! WebAssembly and Web Audio host wrapper around [`phonate_core`].
//!
//! By default this crate compiles as strictly safe, zero-external-dependency Rust (`phonate-core`
//! only), exposing [`WasmEngine`] for embedding in WebAssembly hosts or native Rust callers.
//! Enable the optional `wasm-bindings` feature to export JavaScript-facing bindings via
//! `wasm-bindgen`.

#![forbid(unsafe_code)]

use std::fmt::Write as _;

use phonate_core::articulator::ArkitFaceFrame;
use phonate_core::director::NeuromuscularSynergy;
use phonate_core::lf_glottis::GlottalManifold;
use phonate_core::profile::VoiceAlgebraSpec;
use phonate_core::stream::MpeVoiceState;
use phonate_core::wav::{decode_wav, encode_wav_i16, encode_wav_stereo_i16};
use phonate_core::{
    AccentPreset, ArticulatorySetting, BinauralConfig, BiometricState, DirectorState,
    DirectorTrack, EmotionPreset, FacialRig, GasMedium, GlottisKind, MicProfile, Phoneme,
    SpatialConfig, SpeakerProfile, StoredGlottalSource, StreamingSynthesizer, SynthConfig,
    Synthesizer, TractModel, VoiceProfile, WallMaterial, clone_voice_from_samples,
    text_to_utterance,
};
#[cfg(feature = "wasm-bindings")]
use wasm_bindgen::prelude::wasm_bindgen;

/// Stateful speech synthesis engine tailored for WebAssembly and Web Audio hosts.
///
/// Combines offline text-to-speech synthesis ([`Self::synthesize_text`], [`Self::synthesize_wav`],
/// [`Self::synthesize_text_binaural_wav`]) with a real-time zero-allocation streaming vocal-tract
/// synthesizer ([`Self::render_chunk`], [`Self::render_chunk_binaural_interleaved`]), selectable
/// physical glottis (`LF`, `TwoMass`, `Continuum`) and tract (`Formant`, `Waveguide`,
/// `HybridWaveguide`) engines, `ARKit` `BlendShape` puppeteering ([`Self::set_arkit_blendshapes`],
/// [`Self::set_facial_rig`]), `MPE` playable instrument controls ([`Self::set_mpe_state`]),
/// Tuvan `Kargyraa`/`Sygyt` overtones & tri-syrinx chords, `6-DOF` head-sway micro-motion,
/// neuromuscular acting synergy, 4-way Voice Algebra ([`Self::compose_voice_algebra`]), mid-utterance
/// and live streaming metamorphosis, planetary atmospheres, wall metamaterials, biometric
/// micro-states, articulatory-setting accents, cranial bone-conduction self-voice, and live voice
/// cloning with living `QCP` glottal residual manifolds via [`Self::clone_from_wav_bytes`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "wasm-bindings", wasm_bindgen)]
pub struct WasmEngine {
    config: SynthConfig,
    glottis_kind: GlottisKind,
    tract_model: TractModel,
    head_motion_depth: f32,
    kargyraa_depth: f32,
    overtone_lock_hz: Option<f32>,
    overtone_lock_strength: f32,
    syrinx_ratio_2: f32,
    morph_target: Option<SpeakerProfile>,
    cloned_manifold: Option<GlottalManifold>,
    base_profile: SpeakerProfile,
    profile: SpeakerProfile,
    director: DirectorState,
    spatial: SpatialConfig,
    binaural: BinauralConfig,
    biometrics: BiometricState,
    accent: ArticulatorySetting,
    self_voice_mix: f32,
    facial_rig: Option<FacialRig>,
    streaming_target: Option<(Phoneme, f32, bool)>,
    streaming: StreamingSynthesizer,
    binaural_scratch: Vec<[f32; 2]>,
}

#[cfg_attr(feature = "wasm-bindings", wasm_bindgen)]
impl WasmEngine {
    /// Creates a new [`WasmEngine`] configured for `sample_rate` Hz (clamped to `8..=192` kHz)
    /// using the default [`SpeakerProfile::neutral_male`] voice.
    #[cfg_attr(feature = "wasm-bindings", wasm_bindgen(constructor))]
    #[must_use]
    pub fn new(sample_rate: u32) -> Self {
        let config = SynthConfig {
            sample_rate: sample_rate.clamp(8_000, 192_000),
            ..SynthConfig::default()
        };
        let profile = SpeakerProfile::neutral_male();
        let streaming = StreamingSynthesizer::new(profile.clone(), config);
        Self {
            glottis_kind: config.glottis,
            tract_model: config.tract_model,
            head_motion_depth: 0.0,
            kargyraa_depth: 0.0,
            overtone_lock_hz: None,
            overtone_lock_strength: 0.0,
            syrinx_ratio_2: 0.0,
            morph_target: None,
            cloned_manifold: None,
            config,
            base_profile: profile.clone(),
            profile,
            director: DirectorState::neutral(),
            spatial: SpatialConfig::default(),
            binaural: BinauralConfig::default(),
            biometrics: BiometricState::healthy(),
            accent: ArticulatorySetting::neutral(),
            self_voice_mix: 0.0,
            facial_rig: None,
            streaming_target: None,
            streaming,
            binaural_scratch: vec![[0.0_f32; 2]; 512],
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
            10.5,
            34.0,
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
        self.base_profile = self.profile.clone();
        self.streaming.set_profile(self.profile.clone());
    }

    /// Switches the active speaker profile to a built-in core preset or base character and morphs
    /// the streaming engine smoothly toward it.
    ///
    /// Supported names (case-insensitive): all 6 core presets (`male`/`neutral-male`,
    /// `female`/`neutral-female`, `narrator`/`crisp-narrator`, `veteran`/`gravelly-veteran`,
    /// `giant`/`giant-titan`/`titan`, `syrinx`/`syrinx-chorus`), `morph` (50/50 male/female
    /// blend), and all 20 base characters from [`SpeakerProfile::character_catalog`] (e.g.
    /// `chloe`, `elena`, `marcus`, `walter`).
    ///
    /// # Errors
    /// Returns an error message if `preset` does not match a known preset or character name.
    pub fn set_preset(&mut self, preset: &str) -> Result<(), String> {
        let profile = parse_preset(preset)?;
        self.apply_profile(profile);
        Ok(())
    }

    /// Returns the catalog of 20 base character voices from [`SpeakerProfile::character_catalog`]
    /// serialized as a compact JSON array for browser UI voice selectors.
    #[must_use]
    pub fn list_character_catalog() -> String {
        let mut json = String::from("[");
        for (idx, info) in SpeakerProfile::character_catalog().iter().enumerate() {
            if idx > 0 {
                json.push(',');
            }
            let _ = write!(
                json,
                "{{\"id\":\"{}\",\"display_name\":\"{}\",\"gender\":\"{}\",\"age_years\":{},\"archetype\":\"{}\",\"base_f0_hz\":{:.1},\"f0_range_semitones\":{:.1},\"glottal_rd\":{:.2},\"mic_profile\":\"{}\",\"tract_length_cm\":{:.2},\"pharynx_ratio\":{:.2},\"breathiness\":{:.3},\"wall_damping\":{:.3},\"epilarynx_twang\":{:.2},\"gravel\":{:.3}}}",
                info.id,
                info.display_name,
                info.gender.label(),
                info.age_years,
                info.archetype,
                info.profile.habits.base_f0_hz,
                info.profile.habits.f0_range_semitones,
                info.profile.habits.glottal_rd,
                info.profile.anatomy.mic_profile.as_str(),
                info.profile.anatomy.tract_length_cm,
                info.profile.anatomy.pharynx_ratio,
                info.profile.habits.breathiness,
                info.profile.anatomy.wall_damping,
                info.profile.anatomy.epilarynx_twang,
                info.profile.habits.gravel,
            );
        }
        json.push(']');
        json
    }

    /// Updates the live `ARKit`-compatible [`FacialRig`] `BlendShape` overlay for zero-latency
    /// vocal-tract puppeteering.
    ///
    /// Oral `BlendShape` weights are clamped to `[0.0, 1.0]`; `larynx_height` is clamped to
    /// `[-1.0, 1.0]`. Non-finite inputs default to `0.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn set_facial_rig(
        &mut self,
        jaw_open: f32,
        lip_funnel: f32,
        lip_pucker: f32,
        lip_close: f32,
        mouth_smile: f32,
        tongue_out: f32,
        larynx_height: f32,
    ) {
        let rig = FacialRig {
            jaw_open: clamp_finite(jaw_open, 0.0, 1.0, 0.0),
            lip_funnel: clamp_finite(lip_funnel, 0.0, 1.0, 0.0),
            lip_pucker: clamp_finite(lip_pucker, 0.0, 1.0, 0.0),
            lip_close: clamp_finite(lip_close, 0.0, 1.0, 0.0),
            mouth_smile: clamp_finite(mouth_smile, 0.0, 1.0, 0.0),
            tongue_out: clamp_finite(tongue_out, 0.0, 1.0, 0.0),
            larynx_height: clamp_finite(larynx_height, -1.0, 1.0, 0.0),
        };
        self.facial_rig = Some(rig);
        self.streaming.set_facial_rig(Some(rig));
    }

    /// Disables the live `ARKit` [`FacialRig`] / [`ArkitFaceFrame`] overlay, returning to pure
    /// phoneme articulation.
    pub fn clear_facial_rig(&mut self) {
        self.facial_rig = None;
        self.streaming.set_facial_rig(None);
    }

    /// Updates physical acting & vocal-delivery director controls from an emotion preset name
    /// (`neutral`, `authority`, `whisper`, `shout`, `exhausted`, `terrified`, `singing`) and
    /// continuous overrides.
    ///
    /// Pass `sing_f0_hz <= 0.0` (or non-finite) to disable singing pitch lock.
    ///
    /// # Errors
    /// Returns an error message if `emotion` does not match a known [`EmotionPreset`].
    pub fn set_director_params(
        &mut self,
        emotion: &str,
        effort: f32,
        twang: f32,
        tremor: f32,
        vibrato_depth: f32,
        sing_f0_hz: f32,
    ) -> Result<(), String> {
        let preset = EmotionPreset::from_name(emotion).ok_or_else(|| {
            format!(
                "unknown emotion `{}` (expected: neutral, authority, whisper, shout, exhausted, terrified, singing)",
                emotion.trim()
            )
        })?;
        let mut state = preset.to_state();
        state.effort = clamp_finite(effort, 0.0, 1.0, state.effort);
        state.epilarynx_twang_offset = clamp_finite(twang, -0.5, 1.0, state.epilarynx_twang_offset);
        state.tremor = clamp_finite(tremor, 0.0, 1.0, state.tremor);
        state.vibrato_depth = clamp_finite(vibrato_depth, 0.0, 1.5, state.vibrato_depth);
        state.sing_f0_hz = if sing_f0_hz.is_finite() && sing_f0_hz > 0.0 {
            Some(sing_f0_hz.clamp(45.0, 1200.0))
        } else {
            None
        };
        let clamped = state.clamped();
        self.director = clamped;
        self.streaming.set_director(clamped);
        Ok(())
    }

    /// Updates 4-radiator spatial positioning (`head_angle_deg` in `[-180, 180]`, `mic_distance_m`
    /// in `[0.03, 25.0]`) for directional beaming, cardioid near-field proximity, and far-field
    /// air absorption.
    pub fn set_spatial_params(&mut self, head_angle_deg: f32, mic_distance_m: f32) {
        self.spatial.head_angle_deg =
            clamp_finite(head_angle_deg, -180.0, 180.0, self.spatial.head_angle_deg);
        self.spatial.mic_distance_m =
            clamp_finite(mic_distance_m, 0.03, 25.0, self.spatial.mic_distance_m);
        self.streaming.set_spatial(self.spatial);
    }

    /// Switches the vocal-tract atmospheric gas medium (`air`, `helium`, `sf6`, `trimix`, `alpine`,
    /// `alien-dense`, `martian-co2`, `cryo-methane`, `hydrogen-helium`), shifting physical
    /// waveguide sound speed and aerodynamic gas density live.
    ///
    /// # Errors
    /// Returns an error message if `gas_name` does not match a known [`GasMedium`].
    pub fn set_gas_medium(&mut self, gas_name: &str) -> Result<(), String> {
        let gas = GasMedium::from_name(gas_name).ok_or_else(|| {
            format!(
                "unknown gas medium `{}` (expected: air, helium, sf6, trimix, alpine, alien-dense, martian-co2, cryo-methane, hydrogen-helium)",
                gas_name.trim()
            )
        })?;
        self.base_profile = self.base_profile.with_gas(gas);
        self.profile = self.profile.with_gas(gas);
        self.streaming.set_gas(gas);
        Ok(())
    }

    /// Applies physiological vocal-tract aging (`5.0..=95.0` years) relative to the active base
    /// speaker profile (pediatric growth below 22, presbyphonia above 55).
    ///
    /// Non-finite inputs are ignored.
    pub fn set_age(&mut self, age_years: f32) {
        if !age_years.is_finite() {
            return;
        }
        let aged = self.base_profile.with_age(age_years);
        self.streaming.set_profile(aged.clone());
        self.profile = aged;
    }

    /// Switches the physical vocal-tract [`WallMaterial`] (`mucosa`, `cello`, `brass`, `stone`,
    /// `glass`, `chitin`) live for both offline and streaming synthesis.
    ///
    /// Returns `true` if `name` matched a valid wall material, or `false` otherwise.
    pub fn set_wall_material(&mut self, name: &str) -> bool {
        let Some(material) = WallMaterial::from_name(name) else {
            return false;
        };
        self.base_profile = self.base_profile.with_wall_material(material);
        self.profile = self.profile.with_wall_material(material);
        self.streaming.set_wall_material(material);
        true
    }

    /// Switches the output studio microphone voicing [`MicProfile`] (`flat`, `condenser`,
    /// `broadcast`, `intimate`, `stage`) live on the active speaker profile.
    ///
    /// Returns `true` if `name` matched a valid [`MicProfile`], or `false` otherwise.
    pub fn set_mic_profile(&mut self, name: &str) -> bool {
        let Some(mic) = MicProfile::from_name(name) else {
            return false;
        };
        self.base_profile = self.base_profile.with_mic_profile(mic);
        self.profile = self.profile.with_mic_profile(mic);
        self.streaming.set_profile(self.profile.clone());
        true
    }

    /// Updates the 9 orthogonal Voice DNA anatomical fields on the active speaker profile and
    /// schedules a smooth live morph in the streaming engine.
    ///
    /// Non-finite inputs preserve their previous values; finite inputs are clamped to valid
    /// physiological bounds.
    #[allow(clippy::too_many_arguments)]
    pub fn set_voice_dna_anatomy(
        &mut self,
        trachea_length_cm: f32,
        subglottal_coupling: f32,
        maxillary_sinus_hz: f32,
        nasal_tract_damping: f32,
        vowel_space_expansion: f32,
        tongue_fronting_bias: f32,
        incisor_gap_mm: f32,
        mucosal_ripple: f32,
        glottal_skew_bias: f32,
    ) {
        let a = &mut self.profile.anatomy;
        a.trachea_length_cm = clamp_finite(trachea_length_cm, 9.0, 18.0, a.trachea_length_cm);
        a.subglottal_coupling = clamp_finite(subglottal_coupling, 0.0, 1.0, a.subglottal_coupling);
        a.maxillary_sinus_hz =
            clamp_finite(maxillary_sinus_hz, 500.0, 1_100.0, a.maxillary_sinus_hz);
        a.nasal_tract_damping = clamp_finite(nasal_tract_damping, 0.5, 2.0, a.nasal_tract_damping);
        a.vowel_space_expansion =
            clamp_finite(vowel_space_expansion, 0.75, 1.25, a.vowel_space_expansion);
        a.tongue_fronting_bias =
            clamp_finite(tongue_fronting_bias, -1.0, 1.0, a.tongue_fronting_bias);
        a.incisor_gap_mm = clamp_finite(incisor_gap_mm, 0.5, 4.0, a.incisor_gap_mm);
        a.mucosal_ripple = clamp_finite(mucosal_ripple, 0.0, 1.0, a.mucosal_ripple);
        a.glottal_skew_bias = clamp_finite(glottal_skew_bias, -0.25, 0.25, a.glottal_skew_bias);
        self.base_profile.anatomy = self.profile.anatomy;
        self.streaming.set_profile(self.profile.clone());
    }

    /// Updates the 8 orthogonal Voice DNA motor and prosodic habit fields on the active speaker
    /// profile and schedules a smooth live morph in the streaming engine.
    ///
    /// Non-finite inputs preserve their previous values; finite inputs are clamped to valid
    /// physical bounds.
    #[allow(clippy::too_many_arguments)]
    pub fn set_voice_dna_habits(
        &mut self,
        voicing_onset_softness: f32,
        phrase_final_creak_onset: f32,
        abduction_anticipation: f32,
        aspiration_softness: f32,
        breath_intake_level: f32,
        declination_slope: f32,
        accent_peak_alignment: f32,
        tempo_elasticity: f32,
    ) {
        let h = &mut self.profile.habits;
        h.voicing_onset_softness =
            clamp_finite(voicing_onset_softness, 0.0, 1.0, h.voicing_onset_softness);
        h.phrase_final_creak_onset = clamp_finite(
            phrase_final_creak_onset,
            0.55,
            0.95,
            h.phrase_final_creak_onset,
        );
        h.abduction_anticipation =
            clamp_finite(abduction_anticipation, 0.0, 1.0, h.abduction_anticipation);
        h.aspiration_softness = clamp_finite(aspiration_softness, 0.0, 1.0, h.aspiration_softness);
        h.breath_intake_level = clamp_finite(breath_intake_level, 0.0, 1.0, h.breath_intake_level);
        h.declination_slope = clamp_finite(declination_slope, 0.4, 1.8, h.declination_slope);
        h.accent_peak_alignment =
            clamp_finite(accent_peak_alignment, -1.0, 1.0, h.accent_peak_alignment);
        h.tempo_elasticity = clamp_finite(tempo_elasticity, 0.0, 1.0, h.tempo_elasticity);
        self.base_profile.habits = self.profile.habits;
        self.streaming.set_profile(self.profile.clone());
    }

    /// Updates live physiological biometric micro-states (`congestion`, `jaw_clench`, `hydration`,
    /// `adrenaline`, `shiver` in `[0.0, 1.0]`, and `heart_rate_bpm` in `[50.0, 190.0]`).
    ///
    /// Non-finite inputs fall back to healthy resting defaults (`0.0`, `0.0`, `0.8`, `72.0`,
    /// `0.0`, `0.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn set_biometrics(
        &mut self,
        congestion: f32,
        jaw_clench: f32,
        hydration: f32,
        heart_rate_bpm: f32,
        adrenaline: f32,
        shiver: f32,
    ) {
        let bio = BiometricState {
            sinus_congestion: congestion,
            jaw_clench,
            hydration,
            heart_rate_bpm,
            adrenaline,
            shiver,
        }
        .clamped();
        self.biometrics = bio;
        self.streaming.set_biometrics(bio);
    }

    /// Updates the biomechanical [`AccentPreset`] articulatory setting (`neutral`, `american`,
    /// `rp`, `slavic`, `twang`, `french`, `tough`) live for both offline and streaming synthesis.
    ///
    /// Returns `true` if `name` matched a known accent preset, or `false` otherwise.
    pub fn set_accent(&mut self, name: &str) -> bool {
        let Some(preset) = AccentPreset::from_name(name) else {
            return false;
        };
        self.accent = preset.setting();
        self.streaming.set_accent_preset(preset);
        true
    }

    /// Updates the cranial bone-conduction "self-voice" blend (`0.0..=1.0`, non-finite resets to
    /// `0.0`) for both mono and binaural synthesis.
    pub fn set_self_voice(&mut self, mix: f32) {
        let clamped = clamp_finite(mix, 0.0, 1.0, 0.0);
        self.self_voice_mix = clamped;
        self.binaural.self_voice_mix = clamped;
        self.streaming.set_self_voice(clamped);
    }

    /// Updates live 3D binaural spatialization parameters:
    /// - `azimuth_deg` in `[-180.0, 180.0]` (`-90` left, `+90` right)
    /// - `elevation_deg` in `[-90.0, 90.0]`
    /// - `distance_m` in `[0.08, 10.0]`
    /// - `head_turn_deg` (`|angle|` clamped to `[0.0, 180.0]`)
    /// - `self_voice_mix` in `[0.0, 1.0]`
    ///
    /// Non-finite parameters preserve their previous values.
    pub fn set_binaural(
        &mut self,
        azimuth_deg: f32,
        elevation_deg: f32,
        distance_m: f32,
        head_turn_deg: f32,
        self_voice_mix: f32,
    ) {
        self.binaural.azimuth_deg =
            clamp_finite(azimuth_deg, -180.0, 180.0, self.binaural.azimuth_deg);
        self.binaural.elevation_deg =
            clamp_finite(elevation_deg, -90.0, 90.0, self.binaural.elevation_deg);
        self.binaural.distance_m = clamp_finite(distance_m, 0.08, 10.0, self.binaural.distance_m);
        self.binaural.head_turn_deg = if head_turn_deg.is_finite() {
            head_turn_deg.abs().clamp(0.0, 180.0)
        } else {
            self.binaural.head_turn_deg
        };
        self.binaural.self_voice_mix =
            clamp_finite(self_voice_mix, 0.0, 1.0, self.binaural.self_voice_mix);
        self.self_voice_mix = self.binaural.self_voice_mix;
        self.streaming.set_binaural(self.binaural);
    }

    /// Orthogonal Voice Algebra: grafts `tract_preset`'s vocal-tract geometry, `glottis_preset`'s
    /// vocal-fold source physics, and `habits_preset`'s motor/prosodic delivery into a composite
    /// speaker profile and morphs smoothly toward it.
    ///
    /// # Errors
    /// Returns an error message if any preset name is not recognized.
    pub fn graft_presets(
        &mut self,
        tract_preset: &str,
        glottis_preset: &str,
        habits_preset: &str,
    ) -> Result<(), String> {
        let tract = parse_preset(tract_preset)?;
        let glottis = parse_preset(glottis_preset)?;
        let habits = parse_preset(habits_preset)?;
        let grafted = SpeakerProfile::graft(&tract, &glottis, &habits);
        self.apply_profile(grafted);
        Ok(())
    }

    /// Selects the active physical vocal-fold excitation engine (`"lf"`, `"two-mass"`, or
    /// `"continuum"`).
    ///
    /// Returns `true` if `kind` matched a supported [`GlottisKind`], or `false` otherwise.
    pub fn set_glottis_kind(&mut self, kind: &str) -> bool {
        let parsed = match kind.trim().to_ascii_lowercase().as_str() {
            "lf" | "liljencrants-fant" | "liljencrants_fant" => GlottisKind::Lf,
            "two-mass" | "two_mass" | "twomass" | "three-mass" | "three_mass" | "3-mass"
            | "story-titze" => GlottisKind::TwoMass,
            "continuum" | "ribbon" | "2d-continuum" | "2d_continuum" | "continuum-ribbon" => {
                GlottisKind::Continuum
            }
            _ => return false,
        };
        self.glottis_kind = parsed;
        if self.config.glottis != parsed {
            self.config.glottis = parsed;
            self.rebuild_streaming();
        }
        true
    }

    /// Selects the active physical vocal-tract acoustic solver (`"formant"`, `"waveguide"`, or
    /// `"hybrid-waveguide"`).
    ///
    /// Returns `true` if `model` matched a supported [`TractModel`], or `false` otherwise.
    pub fn set_tract_model(&mut self, model: &str) -> bool {
        let parsed = match model.trim().to_ascii_lowercase().as_str() {
            "formant" | "klatt" => TractModel::Formant,
            "waveguide" | "kl" | "kelly-lochbaum" => TractModel::Waveguide,
            "hybrid-waveguide" | "hybrid_waveguide" | "hybrid" | "sensitivity-locked" => {
                TractModel::HybridWaveguide
            }
            _ => return false,
        };
        self.tract_model = parsed;
        if self.config.tract_model != parsed {
            self.config.tract_model = parsed;
            self.rebuild_streaming();
        }
        true
    }

    /// Configures Tuvan `Kargyraa` period-2 (`F0/2`) ventricular subharmonic depth (`0.0..=1.0`),
    /// Tuvan `Sygyt` whistle-overtone target frequency in Hz (`<= 0.0` or non-finite disables
    /// overtone lock) and resonance strength (`0.0..=1.0`), plus the optional third tri-syrinx
    /// vocal-source ratio (`0.0..=4.0`, `0.0` disables).
    pub fn set_tuvan_and_syrinx(
        &mut self,
        kargyraa_depth: f32,
        overtone_hz: f32,
        overtone_strength: f32,
        syrinx_ratio_2: f32,
    ) {
        self.kargyraa_depth = clamp_finite(kargyraa_depth, 0.0, 1.0, 0.0);
        self.overtone_lock_hz = if overtone_hz.is_finite() && overtone_hz > 0.0 {
            Some(overtone_hz.clamp(200.0, 6_000.0))
        } else {
            None
        };
        self.overtone_lock_strength = clamp_finite(overtone_strength, 0.0, 1.0, 0.0);
        self.syrinx_ratio_2 = clamp_finite(syrinx_ratio_2, 0.0, 4.0, 0.0);
        self.streaming.set_kargyraa_depth(self.kargyraa_depth);
        self.streaming
            .set_overtone_lock(self.overtone_lock_hz, self.overtone_lock_strength);
        self.streaming.set_syrinx_second_ratio(self.syrinx_ratio_2);
    }

    /// Sets the natural `6-DOF` head-sway micro-motion depth (`0.0..=1.0`, `0.0` disables)
    /// applied to close-mic radiation and desk micro-reflections.
    pub fn set_head_motion_depth(&mut self, depth: f32) {
        self.head_motion_depth = clamp_finite(depth, 0.0, 1.0, 0.0);
        self.streaming.set_head_motion_depth(self.head_motion_depth);
    }

    /// Sets an offline mid-utterance speaker metamorphosis target preset.
    ///
    /// Pass `""` or `"none"` (case-insensitive) to clear the morph target and return `true`.
    /// Returns `false` if a non-empty `preset` does not match any known voice preset or character.
    pub fn set_morph_target_preset(&mut self, preset: &str) -> bool {
        let trimmed = preset.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
            self.morph_target = None;
            return true;
        }
        let Some(target) = SpeakerProfile::by_name(trimmed) else {
            return false;
        };
        self.morph_target = Some(target);
        true
    }

    /// Begins a seamless, click-free timed metamorphosis inside the live streaming synthesizer
    /// toward `target_preset` over `duration_s` seconds (`0.0..=60.0`).
    ///
    /// Returns `true` if `target_preset` matched a known voice preset or character, or `false`
    /// otherwise.
    pub fn start_streaming_morph(&mut self, target_preset: &str, duration_s: f32) -> bool {
        let Some(target) = SpeakerProfile::by_name(target_preset) else {
            return false;
        };
        let dur = clamp_finite(duration_s, 0.0, 60.0, 0.0);
        self.streaming.start_profile_morph(target.clone(), dur);
        self.streaming.set_glottal_manifold(None);
        self.base_profile = target.clone();
        self.profile = target;
        self.cloned_manifold = None;
        true
    }

    /// 4-way orthogonal **Voice Algebra**: independently composes `tract_preset`'s skull/cavity
    /// geometry, `folds_preset`'s vocal-fold source physics, `habits_preset`'s motor/prosodic
    /// habits, and `space_preset`'s acoustic space/wall/gas/mic voicing, followed by proportional
    /// `size_scale` (`0.65..=1.80`) and clean log-frequency `pitch_shift_st` (`-18.0..=18.0`
    /// semitones).
    ///
    /// Returns `true` if all four preset names were recognized, or `false` otherwise.
    pub fn compose_voice_algebra(
        &mut self,
        tract_preset: &str,
        folds_preset: &str,
        habits_preset: &str,
        space_preset: &str,
        size_scale: f32,
        pitch_shift_st: f32,
    ) -> bool {
        let Some(skull_tract) = SpeakerProfile::by_name(tract_preset) else {
            return false;
        };
        let Some(vocal_folds) = SpeakerProfile::by_name(folds_preset) else {
            return false;
        };
        let Some(motor_habits) = SpeakerProfile::by_name(habits_preset) else {
            return false;
        };
        let Some(acoustic_space) = SpeakerProfile::by_name(space_preset) else {
            return false;
        };
        let composed = SpeakerProfile::compose_algebra(
            VoiceAlgebraSpec {
                skull_tract: &skull_tract,
                vocal_folds: &vocal_folds,
                motor_habits: &motor_habits,
                acoustic_space: &acoustic_space,
                age_override: None,
                size_scale: clamp_finite(size_scale, 0.65, 1.80, 1.0),
                pitch_shift_semitones: clamp_finite(pitch_shift_st, -18.0, 18.0, 0.0),
            },
            format!(
                "algebra({}+{}+{}+{})",
                skull_tract.name, vocal_folds.name, motor_habits.name, acoustic_space.name
            ),
        );
        self.apply_profile(composed);
        true
    }

    /// Applies 4-axis coupled [`NeuromuscularSynergy`] (`arousal`, `warmth`, `dominance` in
    /// `[-1.0, 1.0]`, and `vocal_grit` in `[0.0, 1.0]`) cohesively onto both the active director
    /// state and profile-level vowel-space/prosodic-dynamics couplings without double-application.
    pub fn set_neuromuscular_synergy(
        &mut self,
        arousal: f32,
        warmth: f32,
        dominance: f32,
        vocal_grit: f32,
    ) {
        let syn = NeuromuscularSynergy {
            arousal,
            warmth,
            dominance,
            vocal_grit,
        }
        .clamped();
        let director = syn.to_director_state();
        let synergized = syn.apply_synergy_to_profile(&self.base_profile);
        self.director = director;
        self.profile.anatomy.vowel_space_expansion = synergized.anatomy.vowel_space_expansion;
        self.profile.habits.prosodic_dynamics = synergized.habits.prosodic_dynamics;
        self.streaming.set_profile(self.profile.clone());
        self.streaming.set_director(director);
    }

    /// Updates the full live `ARKit` [`ArkitFaceFrame`] `BlendShape` overlay for zero-latency
    /// vocal-tract puppeteering including buccal cheek compliance, velar sneer nasality, and
    /// anterior tongue fronting.
    ///
    /// All weights are clamped to `[0.0, 1.0]`; non-finite inputs default to `0.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn set_arkit_blendshapes(
        &mut self,
        jaw_open: f32,
        mouth_close: f32,
        mouth_funnel: f32,
        mouth_pucker: f32,
        smile: f32,
        cheek_puff: f32,
        tongue_out: f32,
        nose_sneer: f32,
    ) {
        let frame = ArkitFaceFrame {
            jaw_open,
            mouth_close,
            mouth_funnel,
            mouth_pucker,
            mouth_smile_left: smile,
            mouth_smile_right: smile,
            cheek_puff,
            tongue_out,
            nose_sneer_left: nose_sneer,
            nose_sneer_right: nose_sneer,
            ..ArkitFaceFrame::default()
        }
        .clamped();
        self.facial_rig = None;
        self.streaming.set_arkit_frame(frame);
    }

    /// Updates live `MIDI` / `MPE` expressive playable-instrument controllers
    /// ([`MpeVoiceState`]) on the streaming synthesizer.
    ///
    /// Pass `note_hz <= 0.0` (or non-finite) to release explicit pitch lock (`note_hz = None`).
    pub fn set_mpe_state(
        &mut self,
        note_hz: f32,
        pitch_bend_st: f32,
        pressure: f32,
        slide_cc74: f32,
        vibrato_mod: f32,
        gate: bool,
    ) {
        let mpe = MpeVoiceState {
            note_hz: if note_hz.is_finite() && note_hz > 0.0 {
                Some(note_hz.clamp(30.0, 1_100.0))
            } else {
                None
            },
            pitch_bend_semitones: clamp_finite(pitch_bend_st, -24.0, 24.0, 0.0),
            pressure: clamp_finite(pressure, 0.0, 1.0, 0.5),
            slide_cc74: clamp_finite(slide_cc74, 0.0, 1.0, 0.5),
            vibrato_mod: clamp_finite(vibrato_mod, 0.0, 1.0, 0.0),
            gate,
        }
        .sanitized();
        self.streaming.set_mpe_state(mpe);
    }

    /// Applies the continuous physical-exertion / running biometric preset
    /// ([`BiometricState::exertion_preset`], `level` in `[0.0, 1.0]`) to both offline synthesis
    /// and click-free slewed live streaming biometrics.
    pub fn set_exertion_biometrics(&mut self, level: f32) {
        let bio = BiometricState::exertion_preset(level);
        self.biometrics = bio;
        self.streaming.set_target_biometrics(bio);
    }

    /// Decodes an in-memory WAV payload, fits an anatomical [`SpeakerProfile`] and living `QCP`
    /// [`GlottalManifold`] from the audio, activates both for synthesis, and returns the
    /// serialized key-value profile text.
    ///
    /// # Errors
    /// Returns an error message if `wav_bytes` is not a valid or supported WAV file.
    pub fn clone_from_wav_bytes(&mut self, wav_bytes: &[u8]) -> Result<String, String> {
        let wav = decode_wav(wav_bytes).map_err(|err| format!("failed to decode WAV: {err}"))?;
        let report = clone_voice_from_samples(&wav.samples, wav.sample_rate, "cloned");
        self.apply_profile(report.profile);
        self.cloned_manifold = report.glottal_manifold;
        self.streaming
            .set_glottal_manifold(self.cloned_manifold.as_ref());
        Ok(self.profile_text())
    }

    /// Returns the active speaker profile (and any cloned glottal manifold) formatted as
    /// key-value [`VoiceProfile`] text.
    #[must_use]
    pub fn profile_text(&self) -> String {
        VoiceProfile::new(
            self.profile.clone(),
            StoredGlottalSource {
                wavetable_bank: None,
                glottal_manifold: self.cloned_manifold.clone(),
            },
        )
        .to_profile_text()
    }

    /// Synthesizes English `text` (including optional inline tags such as `[stress]`, `[whisper]`,
    /// `[breath]`, `[pause:200ms]`, `[material:cello]`, `[accent:rp]`, `[cold]`) into mono
    /// floating-point audio in `[-1.0, 1.0]`, applying active glottis/tract engines, Tuvan/syrinx
    /// modes, head motion, morph target, cloned glottal manifold, wall material, biometrics,
    /// accent, and cranial self-voice settings.
    #[must_use]
    pub fn synthesize_text(&self, text: &str) -> Vec<f32> {
        let utterance = text_to_utterance(text);
        let director = self.effective_director();
        self.build_synthesizer().synthesize_full(
            &utterance,
            director.as_ref(),
            self.spatial,
            self.biometrics,
            self.accent,
            self.self_voice_mix,
            None,
        )
    }

    /// Synthesizes English `text` into an encoded mono 16-bit PCM WAV file payload (`Vec<u8>`)
    /// ready for browser download or `AudioContext.decodeAudioData`.
    #[must_use]
    pub fn synthesize_wav(&self, text: &str) -> Vec<u8> {
        let samples = self.synthesize_text(text);
        let mut wav_bytes = Vec::with_capacity(44 + samples.len() * 2);
        if encode_wav_i16(&mut wav_bytes, self.config.sample_rate, &samples).is_err() {
            return Vec::new();
        }
        wav_bytes
    }

    /// Synthesizes English `text` into 3D binaural interleaved stereo floating-point samples
    /// `[L0, R0, L1, R1, ...]` in `[-1.0, 1.0]` using active wall material, biometrics, accent,
    /// self-voice, and 3D binaural spatialization settings.
    #[must_use]
    pub fn synthesize_text_binaural_interleaved(&self, text: &str) -> Vec<f32> {
        let frames = self.synthesize_binaural_frames(text);
        let mut interleaved = Vec::with_capacity(frames.len() * 2);
        for [l, r] in frames {
            interleaved.push(l);
            interleaved.push(r);
        }
        interleaved
    }

    /// Synthesizes English `text` into an encoded 2-channel 16-bit PCM stereo binaural WAV file
    /// payload (`Vec<u8>`) ready for browser download or `AudioContext.decodeAudioData`.
    #[must_use]
    pub fn synthesize_text_binaural_wav(&self, text: &str) -> Vec<u8> {
        let frames = self.synthesize_binaural_frames(text);
        let mut wav_bytes = Vec::with_capacity(44 + frames.len() * 4);
        if encode_wav_stereo_i16(&mut wav_bytes, self.config.sample_rate, &frames).is_err() {
            return Vec::new();
        }
        wav_bytes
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

    /// Renders stereo 3D binaural audio frames from the live streaming synthesizer directly into
    /// an interleaved `[L0, R0, L1, R1, ...]` slice without steady-state heap allocations.
    pub fn render_chunk_binaural_into(&mut self, out_interleaved: &mut [f32]) {
        let num_frames = out_interleaved.len() / 2;
        if num_frames == 0 {
            return;
        }
        if self.binaural_scratch.len() < num_frames {
            self.binaural_scratch.resize(num_frames, [0.0_f32; 2]);
        }
        let scratch = &mut self.binaural_scratch[..num_frames];
        self.streaming.render_chunk_binaural(scratch);
        for (idx, &[left, right]) in scratch.iter().enumerate() {
            out_interleaved[idx * 2] = left;
            out_interleaved[idx * 2 + 1] = right;
        }
    }

    /// Renders `num_frames` stereo 3D binaural audio frames from the live streaming synthesizer
    /// and returns interleaved floating-point samples `[L0, R0, L1, R1, ...]` of length
    /// `2 * num_frames` in `[-1.0, 1.0]`.
    #[must_use]
    pub fn render_chunk_binaural_interleaved(&mut self, num_frames: usize) -> Vec<f32> {
        let mut interleaved = vec![0.0_f32; num_frames.saturating_mul(2)];
        self.render_chunk_binaural_into(&mut interleaved);
        interleaved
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

    /// Returns the active physiological [`BiometricState`].
    #[must_use]
    pub const fn biometrics(&self) -> BiometricState {
        self.biometrics
    }

    /// Returns the active biomechanical [`ArticulatorySetting`].
    #[must_use]
    pub const fn accent(&self) -> ArticulatorySetting {
        self.accent
    }

    /// Returns the active 3D [`BinauralConfig`].
    #[must_use]
    pub const fn binaural(&self) -> BinauralConfig {
        self.binaural
    }

    /// Returns the active cranial bone-conduction self-voice mix in `[0.0, 1.0]`.
    #[must_use]
    pub const fn self_voice_mix(&self) -> f32 {
        self.self_voice_mix
    }

    /// Returns the active physical vocal-fold excitation engine ([`GlottisKind`]).
    #[must_use]
    pub const fn glottis_kind(&self) -> GlottisKind {
        self.glottis_kind
    }

    /// Returns the active physical vocal-tract acoustic solver ([`TractModel`]).
    #[must_use]
    pub const fn tract_model(&self) -> TractModel {
        self.tract_model
    }

    /// Returns the configured `6-DOF` head-sway micro-motion depth in `[0.0, 1.0]`.
    #[must_use]
    pub const fn head_motion_depth(&self) -> f32 {
        self.head_motion_depth
    }

    /// Returns the configured Tuvan `Kargyraa` period-2 subharmonic depth in `[0.0, 1.0]`.
    #[must_use]
    pub const fn kargyraa_depth(&self) -> f32 {
        self.kargyraa_depth
    }

    /// Returns the optional Tuvan `Sygyt` overtone-lock target frequency in Hz.
    #[must_use]
    pub const fn overtone_lock_hz(&self) -> Option<f32> {
        self.overtone_lock_hz
    }

    /// Returns the configured Tuvan `Sygyt` overtone-lock resonance strength in `[0.0, 1.0]`.
    #[must_use]
    pub const fn overtone_lock_strength(&self) -> f32 {
        self.overtone_lock_strength
    }

    /// Returns the configured third tri-syrinx vocal-source frequency ratio.
    #[must_use]
    pub const fn syrinx_ratio_2(&self) -> f32 {
        self.syrinx_ratio_2
    }

    /// Returns the optional offline mid-utterance metamorphosis target [`SpeakerProfile`].
    #[must_use]
    pub fn morph_target(&self) -> Option<&SpeakerProfile> {
        self.morph_target.as_ref()
    }

    /// Returns the optional cloned living `QCP` [`GlottalManifold`].
    #[must_use]
    pub fn cloned_manifold(&self) -> Option<&GlottalManifold> {
        self.cloned_manifold.as_ref()
    }

    /// Returns `true` while a timed live streaming profile morph is active.
    #[must_use]
    pub const fn is_streaming_morphing(&self) -> bool {
        self.streaming.is_morphing()
    }

    /// Returns normalized progress (`0.0..=1.0`) of an active live streaming profile morph.
    #[must_use]
    pub fn streaming_morph_progress(&self) -> f32 {
        self.streaming.morph_progress()
    }

    /// Returns the active `ARKit` [`ArkitFaceFrame`] on the streaming synthesizer, if set.
    #[must_use]
    pub const fn arkit_frame(&self) -> Option<ArkitFaceFrame> {
        self.streaming.arkit_frame()
    }

    /// Returns the active [`MpeVoiceState`] on the streaming synthesizer.
    #[must_use]
    pub const fn mpe_state(&self) -> MpeVoiceState {
        self.streaming.mpe_state()
    }

    /// Updates the live streaming articulatory target [`Phoneme`], fundamental frequency in Hz,
    /// and whisper delivery mode.
    pub fn set_target(&mut self, phoneme: Phoneme, target_f0_hz: f32, whisper: bool) {
        self.streaming_target = Some((phoneme, target_f0_hz, whisper));
        self.streaming.set_target(phoneme, target_f0_hz, whisper);
    }

    fn build_synthesizer(&self) -> Synthesizer {
        let mut config = self.config;
        config.glottis = self.glottis_kind;
        config.tract_model = self.tract_model;
        let mut synth = Synthesizer::new(self.profile.clone(), config)
            .with_head_motion_depth(self.head_motion_depth)
            .with_kargyraa_depth(self.kargyraa_depth)
            .with_overtone_lock(self.overtone_lock_hz, self.overtone_lock_strength)
            .with_syrinx_second_ratio(self.syrinx_ratio_2);
        if let Some(target) = &self.morph_target {
            synth = synth.with_morph_target(target.clone());
        }
        if let Some(manifold) = &self.cloned_manifold {
            synth = synth.with_glottal_manifold(manifold.clone());
        }
        synth
    }

    fn rebuild_streaming(&mut self) {
        let arkit = self.streaming.arkit_frame();
        let mpe = self.streaming.mpe_state();
        let morph_rem = self.streaming.morph_remaining_s();
        let start_profile = if morph_rem.is_some() {
            self.streaming.profile().clone()
        } else {
            self.profile.clone()
        };
        let mut streaming = StreamingSynthesizer::new(start_profile, self.config);
        streaming.set_director(self.director);
        streaming.set_spatial(self.spatial);
        streaming.set_binaural(self.binaural);
        streaming.set_biometrics(self.biometrics);
        streaming.set_accent(self.accent);
        streaming.set_self_voice(self.self_voice_mix);
        streaming.set_kargyraa_depth(self.kargyraa_depth);
        streaming.set_overtone_lock(self.overtone_lock_hz, self.overtone_lock_strength);
        streaming.set_syrinx_second_ratio(self.syrinx_ratio_2);
        streaming.set_head_motion_depth(self.head_motion_depth);
        streaming.set_glottal_manifold(self.cloned_manifold.as_ref());
        if let Some(frame) = arkit {
            streaming.set_arkit_frame(frame);
        } else if let Some(rig) = self.facial_rig {
            streaming.set_facial_rig(Some(rig));
        }
        if !mpe.is_neutral() {
            streaming.set_mpe_state(mpe);
        }
        if let Some(rem) = morph_rem
            && rem > 1e-4
        {
            streaming.start_profile_morph(self.profile.clone(), rem);
        }
        if let Some((phoneme, f0, whisper)) = self.streaming_target {
            streaming.set_target(phoneme, f0, whisper);
        }
        self.streaming = streaming;
    }

    fn effective_director(&self) -> Option<DirectorTrack> {
        if self.director == DirectorState::neutral() {
            None
        } else {
            let mut state = self.director;
            if self.spatial.head_angle_deg.abs() > 1e-3 {
                state.head_angle_deg = self.spatial.head_angle_deg;
            }
            if (self.spatial.mic_distance_m - SpatialConfig::default().mic_distance_m).abs() > 1e-3
            {
                state.mic_distance_m = self.spatial.mic_distance_m;
            }
            Some(DirectorTrack::constant(state))
        }
    }

    fn synthesize_binaural_frames(&self, text: &str) -> Vec<[f32; 2]> {
        let utterance = text_to_utterance(text);
        let director = self.effective_director();
        self.build_synthesizer().synthesize_binaural(
            &utterance,
            director.as_ref(),
            self.binaural,
            self.biometrics,
            self.accent,
            None,
        )
    }

    fn apply_profile(&mut self, profile: SpeakerProfile) {
        self.streaming.set_profile(profile.clone());
        self.streaming.set_glottal_manifold(None);
        self.base_profile = profile.clone();
        self.profile = profile;
        self.cloned_manifold = None;
    }
}

impl Default for WasmEngine {
    fn default() -> Self {
        Self::new(SynthConfig::default().sample_rate)
    }
}

fn parse_preset(preset: &str) -> Result<SpeakerProfile, String> {
    SpeakerProfile::by_name(preset).ok_or_else(|| {
        format!(
            "unknown preset `{}` (expected a core preset like male/female/narrator/veteran/giant/syrinx/morph or one of the 20 base characters like chloe/elena/marcus/walter)",
            preset.trim()
        )
    })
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

    fn render_stream(engine: &mut WasmEngine, chunks: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(chunks * 128);
        let mut buf = [0.0_f32; 128];
        for _ in 0..chunks {
            engine.render_chunk(&mut buf);
            out.extend_from_slice(&buf);
        }
        out
    }

    fn assert_finite_bounded(samples: &[f32], label: &str) {
        assert!(!samples.is_empty(), "{label}: expected non-empty audio");
        assert!(
            samples
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
            "{label}: audio contained non-finite or out-of-range samples"
        );
        let rms = (samples.iter().map(|s| s * s).sum::<f32>() / (samples.len() as f32)).sqrt();
        assert!(rms > 0.001, "{label}: expected audible RMS, got {rms}");
    }

    fn slice_rms_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        (a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>() / (a.len().max(1) as f32))
            .sqrt()
    }

    #[test]
    fn phase_b_presets_veteran_giant_syrinx_render_cleanly() {
        let mut renders = Vec::new();
        for (preset, expected_name) in [
            ("veteran", "gravelly-veteran"),
            ("giant", "giant-titan"),
            ("syrinx", "syrinx-chorus"),
        ] {
            let mut engine = WasmEngine::new(44_100);
            engine.set_preset(preset).expect("valid Phase B preset");
            assert_eq!(engine.profile().name, expected_name);
            match preset {
                "veteran" => assert!(engine.profile().habits.gravel > 0.1),
                "giant" => assert!(engine.profile().anatomy.tract_length_cm > 22.0),
                "syrinx" => assert!(engine.profile().anatomy.syrinx_ratio > 0.0),
                _ => unreachable!(),
            }
            engine.set_target(Phoneme::Ah, engine.profile().habits.base_f0_hz, false);
            let streamed = render_stream(&mut engine, 40);
            assert_finite_bounded(&streamed, preset);
            renders.push((preset, streamed));
        }
        for i in 0..renders.len() {
            for j in (i + 1)..renders.len() {
                let diff = slice_rms_diff(&renders[i].1, &renders[j].1);
                assert!(
                    diff > 0.01,
                    "presets {} and {} must render audibly distinct streams, diff={diff}",
                    renders[i].0,
                    renders[j].0
                );
            }
        }
    }

    #[test]
    fn facial_rig_and_clear_modulate_streaming_audio() {
        let mut base = WasmEngine::new(44_100);
        base.set_target(Phoneme::Ah, 125.0, false);
        let base_out = render_stream(&mut base, 32);
        assert_finite_bounded(&base_out, "facial_rig_base");

        let mut rigged = WasmEngine::new(44_100);
        rigged.set_target(Phoneme::Ah, 125.0, false);
        rigged.set_facial_rig(0.85, 0.1, 0.0, 0.0, 0.8, 0.25, 0.4);
        let rigged_out = render_stream(&mut rigged, 32);
        assert_finite_bounded(&rigged_out, "facial_rig_active");

        let diff_rms = (base_out
            .iter()
            .zip(&rigged_out)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / (base_out.len() as f32))
            .sqrt();
        assert!(
            diff_rms > 0.005,
            "expected facial rig to audibly modulate stream, got diff_rms={diff_rms}"
        );

        // Non-finite BlendShapes clamp safely and clear_facial_rig restores clean rendering.
        rigged.set_facial_rig(
            f32::NAN,
            f32::INFINITY,
            -1.0,
            2.0,
            0.0,
            0.0,
            f32::NEG_INFINITY,
        );
        let safe_out = render_stream(&mut rigged, 16);
        assert!(
            safe_out
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );
        rigged.clear_facial_rig();
        let cleared_out = render_stream(&mut rigged, 32);
        assert_finite_bounded(&cleared_out, "facial_rig_cleared");
    }

    #[test]
    fn director_and_spatial_params_produce_bounded_audio() {
        let mut baseline = WasmEngine::new(44_100);
        baseline.set_target(Phoneme::Ah, 125.0, false);
        let neutral_stream = render_stream(&mut baseline, 40);
        assert_finite_bounded(&neutral_stream, "director_neutral_baseline");

        let mut engine = WasmEngine::new(44_100);
        assert!(
            engine
                .set_director_params("nonexistent", 0.5, 0.0, 0.0, 0.0, 0.0)
                .is_err()
        );

        engine
            .set_director_params("singing", 0.72, 0.45, 0.05, 0.65, 246.94)
            .expect("valid singing director");
        engine.set_spatial_params(65.0, 0.10);
        engine.set_target(Phoneme::Ah, 125.0, false);
        let singing_stream = render_stream(&mut engine, 40);
        assert_finite_bounded(&singing_stream, "director_singing_stream");
        assert!(
            slice_rms_diff(&neutral_stream, &singing_stream) > 0.01,
            "singing director + spatial params must audibly alter stream"
        );

        let singing_tts = engine.synthesize_text("ah");
        assert_finite_bounded(&singing_tts, "director_singing_tts");

        // Compare near vs far spatial microphone distance on identical authority director.
        let mut near_eng = WasmEngine::new(44_100);
        near_eng
            .set_director_params("authority", 0.7, 0.25, 0.0, 0.0, 0.0)
            .expect("valid authority director");
        near_eng.set_spatial_params(-45.0, 0.10);
        near_eng.set_target(Phoneme::Ah, 125.0, false);
        let near_stream = render_stream(&mut near_eng, 40);
        assert_finite_bounded(&near_stream, "director_authority_near");

        let mut far_eng = WasmEngine::new(44_100);
        far_eng
            .set_director_params("authority", 0.7, 0.25, 0.0, 0.0, 0.0)
            .expect("valid authority director");
        far_eng.set_spatial_params(-45.0, 3.0);
        far_eng.set_target(Phoneme::Ah, 125.0, false);
        let far_stream = render_stream(&mut far_eng, 40);
        assert_finite_bounded(&far_stream, "director_authority_far");

        let spatial_diff = slice_rms_diff(&near_stream, &far_stream);
        assert!(
            spatial_diff > 0.01,
            "near vs far spatial distance must audibly modulate stream, diff={spatial_diff:.4}"
        );
        let director_diff = slice_rms_diff(&singing_stream, &far_stream);
        assert!(
            director_diff > 0.01,
            "switching singing -> authority director must audibly alter stream, diff={director_diff:.4}"
        );
    }

    #[test]
    fn gas_medium_and_age_modulate_profile_and_render_cleanly() {
        let mut engine = WasmEngine::new(44_100);
        assert!(engine.set_gas_medium("kryptonite").is_err());

        for gas in ["air", "helium", "sf6", "trimix", "alpine"] {
            engine.set_gas_medium(gas).expect("valid gas medium");
            engine.set_target(Phoneme::Ah, 130.0, false);
            let samples = render_stream(&mut engine, 32);
            assert_finite_bounded(&samples, gas);
        }

        // Verify helium speed of sound is applied.
        engine.set_gas_medium("helium").expect("helium");
        assert!((engine.profile().anatomy.gas_sound_speed_cm_s - 97_000.0).abs() < 1.0);

        // Verify physiological aging (pediatric -> elder -> idempotent) preserves finite audio.
        engine.set_gas_medium("air").expect("reset to air");
        engine.set_age(8.0);
        let child_len = engine.profile().anatomy.tract_length_cm;
        assert!(
            child_len < 15.0,
            "expected shorter child tract, got {child_len}"
        );
        let child_stream = render_stream(&mut engine, 32);
        assert_finite_bounded(&child_stream, "age_child");

        // Repeated call is idempotent relative to base profile.
        engine.set_age(8.0);
        assert!((engine.profile().anatomy.tract_length_cm - child_len).abs() < 1e-4);

        // Non-finite age is ignored.
        engine.set_age(f32::NAN);
        assert!((engine.profile().anatomy.tract_length_cm - child_len).abs() < 1e-4);

        engine.set_age(82.0);
        assert!(engine.profile().habits.tremor_amount > 0.1);
        let elder_stream = render_stream(&mut engine, 32);
        assert_finite_bounded(&elder_stream, "age_elder");
    }

    #[test]
    fn graft_presets_combines_orthogonal_traits_and_renders() {
        let mut engine = WasmEngine::new(44_100);
        assert!(
            engine
                .graft_presets("female", "unknown", "narrator")
                .is_err()
        );

        engine
            .graft_presets("female", "veteran", "narrator")
            .expect("valid voice algebra graft");

        let female = SpeakerProfile::neutral_female();
        let veteran = SpeakerProfile::gravelly_veteran();
        let narrator = SpeakerProfile::crisp_narrator();

        assert!(
            (engine.profile().anatomy.tract_length_cm - female.anatomy.tract_length_cm).abs()
                < 1e-4
        );
        assert!((engine.profile().habits.base_f0_hz - veteran.habits.base_f0_hz).abs() < 1e-4);
        assert!((engine.profile().habits.gravel - veteran.habits.gravel).abs() < 1e-4);
        assert!(
            (engine.profile().habits.speaking_rate - narrator.habits.speaking_rate).abs() < 1e-4
        );

        engine.set_target(Phoneme::Ah, engine.profile().habits.base_f0_hz, false);
        let streamed = render_stream(&mut engine, 40);
        assert_finite_bounded(&streamed, "graft_presets_stream");
    }

    #[test]
    fn wall_material_biometrics_accent_and_self_voice_render_cleanly() {
        let mut engine = WasmEngine::new(44_100);
        assert!(!engine.set_wall_material("unobtanium"));
        assert!(engine.set_wall_material("cello"));
        assert_eq!(
            engine.profile().anatomy.wall_material,
            WallMaterial::SpruceCello
        );
        assert!(engine.set_wall_material("glass"));
        assert_eq!(
            engine.profile().anatomy.wall_material,
            WallMaterial::CrystalGlass
        );

        assert!(!engine.set_accent("klingon"));
        assert!(engine.set_accent("rp"));
        assert_eq!(
            engine.accent(),
            AccentPreset::ReceivedPronunciation.setting()
        );
        assert!(engine.set_accent("slavic"));
        assert_eq!(engine.accent(), AccentPreset::DarkSlavic.setting());

        engine.set_biometrics(0.8, 0.5, 0.2, 148.0, 0.7, 0.4);
        let bio = engine.biometrics();
        assert!((bio.sinus_congestion - 0.8).abs() < 1e-5);
        assert!((bio.jaw_clench - 0.5).abs() < 1e-5);
        assert!((bio.hydration - 0.2).abs() < 1e-5);
        assert!((bio.heart_rate_bpm - 148.0).abs() < 1e-5);
        assert!((bio.adrenaline - 0.7).abs() < 1e-5);
        assert!((bio.shiver - 0.4).abs() < 1e-5);

        // Non-finite biometric values fall back safely to healthy defaults.
        engine.set_biometrics(f32::NAN, -1.0, f32::INFINITY, 400.0, 2.0, f32::NEG_INFINITY);
        let safe_bio = engine.biometrics();
        assert!(safe_bio.sinus_congestion.abs() < 1e-5);
        assert!(safe_bio.jaw_clench.abs() < 1e-5);
        assert!((safe_bio.hydration - 0.8).abs() < 1e-5);
        assert!((safe_bio.heart_rate_bpm - 190.0).abs() < 1e-5);
        assert!((safe_bio.adrenaline - 1.0).abs() < 1e-5);
        assert!(safe_bio.shiver.abs() < 1e-5);

        engine.set_self_voice(0.45);
        assert!((engine.self_voice_mix() - 0.45).abs() < 1e-5);
        assert!((engine.binaural().self_voice_mix - 0.45).abs() < 1e-5);
        engine.set_self_voice(f32::NAN);
        assert!(engine.self_voice_mix().abs() < 1e-5);
        engine.set_self_voice(0.35);

        engine.set_target(Phoneme::Ah, 125.0, false);
        let streamed = render_stream(&mut engine, 40);
        assert_finite_bounded(&streamed, "phase_cd_stream");

        let tts = engine.synthesize_text("Hello world");
        assert_finite_bounded(&tts, "phase_cd_tts");
    }

    #[test]
    fn binaural_streaming_interleaved_and_wav_synthesis() {
        let mut engine = WasmEngine::new(44_100);
        assert!(engine.set_wall_material("brass"));
        assert!(engine.set_accent("american"));
        engine.set_biometrics(0.15, 0.1, 0.75, 88.0, 0.2, 0.0);
        engine.set_binaural(75.0, 15.0, 0.40, 10.0, 0.15);

        let b_cfg = engine.binaural();
        assert!((b_cfg.azimuth_deg - 75.0).abs() < 1e-5);
        assert!((b_cfg.elevation_deg - 15.0).abs() < 1e-5);
        assert!((b_cfg.distance_m - 0.40).abs() < 1e-5);
        assert!((b_cfg.head_turn_deg - 10.0).abs() < 1e-5);
        assert!((b_cfg.self_voice_mix - 0.15).abs() < 1e-5);

        engine.set_target(Phoneme::Ah, 125.0, false);
        let interleaved = engine.render_chunk_binaural_interleaved(4_410);
        assert_eq!(interleaved.len(), 4_410 * 2);
        assert_finite_bounded(&interleaved, "binaural_interleaved_right");

        let mut sum_l = 0.0_f32;
        let mut sum_r = 0.0_f32;
        for &[l, r] in interleaved.as_chunks::<2>().0 {
            sum_l += l * l;
            sum_r += r * r;
        }
        let rms_l = (sum_l / 4_410.0).sqrt();
        let rms_r = (sum_r / 4_410.0).sqrt();
        assert!(
            rms_r > rms_l * 1.10,
            "expected +75 deg azimuth to favor right ear: L={rms_l:.4}, R={rms_r:.4}"
        );

        // Verify negative azimuth (-75 deg) shifts energy to the left ear.
        let mut left_engine = WasmEngine::new(44_100);
        left_engine.set_binaural(-75.0, 0.0, 0.40, 0.0, 0.0);
        left_engine.set_target(Phoneme::Ah, 125.0, false);
        let left_interleaved = left_engine.render_chunk_binaural_interleaved(4_410);
        let l_rms = (left_interleaved
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[l, _]| l * l)
            .sum::<f32>()
            / 4_410.0)
            .sqrt();
        let r_rms = (left_interleaved
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[_, r]| r * r)
            .sum::<f32>()
            / 4_410.0)
            .sqrt();
        assert!(
            l_rms > r_rms * 1.10,
            "expected -75 deg azimuth to favor left ear: L={l_rms:.4}, R={r_rms:.4}"
        );

        // Verify stereo binaural WAV synthesis produces a valid 2-channel RIFF/WAVE payload.
        let wav_bytes = engine.synthesize_text_binaural_wav("ah");
        assert!(wav_bytes.len() > 44, "expected non-empty stereo WAV bytes");
        assert_eq!(&wav_bytes[0..4], b"RIFF");
        assert_eq!(&wav_bytes[8..12], b"WAVE");
        let channels = u16::from_le_bytes([wav_bytes[22], wav_bytes[23]]);
        assert_eq!(channels, 2, "expected 2-channel stereo WAV");
        let decoded = decode_wav(&wav_bytes).expect("decode stereo binaural WAV");
        assert_eq!(decoded.sample_rate, 44_100);
        assert_finite_bounded(&decoded.samples, "binaural_wav_decoded");

        let stereo_tts = engine.synthesize_text_binaural_interleaved("ah");
        assert!(stereo_tts.len() >= 2 && stereo_tts.len().is_multiple_of(2));
        assert_finite_bounded(&stereo_tts, "binaural_tts_interleaved");
    }

    #[test]
    fn character_catalog_presets_graft_and_json_export() {
        let mut engine = WasmEngine::new(44_100);

        for (id, expected_f0) in [("chloe", 224.0_f32), ("walter", 88.0_f32)] {
            engine.set_preset(id).expect("valid character preset");
            assert_eq!(engine.profile().name, id);
            assert!((engine.profile().habits.base_f0_hz - expected_f0).abs() < 1e-4);
            engine.set_target(Phoneme::Ah, expected_f0, false);
            let streamed = render_stream(&mut engine, 32);
            assert_finite_bounded(&streamed, id);
        }

        engine
            .set_preset("Elena")
            .expect("case-insensitive character preset");
        assert_eq!(engine.profile().name, "elena");

        engine
            .graft_presets("chloe", "walter", "elena")
            .expect("graft base characters");
        let chloe = SpeakerProfile::by_name("chloe").expect("chloe");
        let walter = SpeakerProfile::by_name("walter").expect("walter");
        let elena = SpeakerProfile::by_name("elena").expect("elena");
        assert!(
            (engine.profile().anatomy.tract_length_cm - chloe.anatomy.tract_length_cm).abs() < 1e-4
        );
        assert!((engine.profile().habits.base_f0_hz - walter.habits.base_f0_hz).abs() < 1e-4);
        assert!((engine.profile().habits.speaking_rate - elena.habits.speaking_rate).abs() < 1e-4);

        let catalog_json = WasmEngine::list_character_catalog();
        assert!(catalog_json.starts_with('[') && catalog_json.ends_with(']'));
        for info in SpeakerProfile::character_catalog() {
            let needle = format!("\"id\":\"{}\"", info.id);
            assert!(
                catalog_json.contains(&needle),
                "catalog JSON missing `{}`",
                info.id
            );
        }
    }

    #[test]
    fn mic_profile_and_voice_dna_setters_clamp_and_render_cleanly() {
        let mut engine = WasmEngine::new(44_100);

        assert!(!engine.set_mic_profile("tin-can"));
        for (name, expected) in [
            ("flat", MicProfile::FlatReference),
            ("condenser", MicProfile::StudioCondenser),
            ("broadcast", MicProfile::BroadcastDynamic),
            ("intimate", MicProfile::CloseIntimate),
            ("stage", MicProfile::StageRoom),
        ] {
            assert!(engine.set_mic_profile(name), "expected valid mic `{name}`");
            assert_eq!(engine.profile().anatomy.mic_profile, expected);
        }

        engine.set_voice_dna_anatomy(14.5, 0.55, 840.0, 1.35, 1.12, -0.35, 2.2, 0.45, 0.14);
        let a = engine.profile().anatomy;
        assert!((a.trachea_length_cm - 14.5).abs() < 1e-5);
        assert!((a.subglottal_coupling - 0.55).abs() < 1e-5);
        assert!((a.maxillary_sinus_hz - 840.0).abs() < 1e-3);
        assert!((a.nasal_tract_damping - 1.35).abs() < 1e-5);
        assert!((a.vowel_space_expansion - 1.12).abs() < 1e-5);
        assert!((a.tongue_fronting_bias + 0.35).abs() < 1e-5);
        assert!((a.incisor_gap_mm - 2.2).abs() < 1e-5);
        assert!((a.mucosal_ripple - 0.45).abs() < 1e-5);
        assert!((a.glottal_skew_bias - 0.14).abs() < 1e-5);

        // Out-of-range values clamp safely and non-finite inputs retain prior values.
        engine.set_voice_dna_anatomy(
            f32::NAN,
            5.0,
            100.0,
            f32::INFINITY,
            0.2,
            3.0,
            0.0,
            -2.0,
            -1.0,
        );
        let a_clamped = engine.profile().anatomy;
        assert!((a_clamped.trachea_length_cm - 14.5).abs() < 1e-5);
        assert!((a_clamped.subglottal_coupling - 1.0).abs() < 1e-5);
        assert!((a_clamped.maxillary_sinus_hz - 500.0).abs() < 1e-3);
        assert!((a_clamped.nasal_tract_damping - 1.35).abs() < 1e-5);
        assert!((a_clamped.vowel_space_expansion - 0.75).abs() < 1e-5);
        assert!((a_clamped.tongue_fronting_bias - 1.0).abs() < 1e-5);
        assert!((a_clamped.incisor_gap_mm - 0.5).abs() < 1e-5);
        assert!(a_clamped.mucosal_ripple.abs() < 1e-5);
        assert!((a_clamped.glottal_skew_bias + 0.25).abs() < 1e-5);

        engine.set_voice_dna_habits(0.62, 0.70, 0.75, 0.65, 0.48, 1.32, -0.45, 0.80);
        let h = engine.profile().habits;
        assert!((h.voicing_onset_softness - 0.62).abs() < 1e-5);
        assert!((h.phrase_final_creak_onset - 0.70).abs() < 1e-5);
        assert!((h.abduction_anticipation - 0.75).abs() < 1e-5);
        assert!((h.aspiration_softness - 0.65).abs() < 1e-5);
        assert!((h.breath_intake_level - 0.48).abs() < 1e-5);
        assert!((h.declination_slope - 1.32).abs() < 1e-5);
        assert!((h.accent_peak_alignment + 0.45).abs() < 1e-5);
        assert!((h.tempo_elasticity - 0.80).abs() < 1e-5);

        engine.set_voice_dna_habits(f32::NAN, 1.5, -0.5, f32::NEG_INFINITY, 2.5, 0.1, 2.0, 1.5);
        let h_clamped = engine.profile().habits;
        assert!((h_clamped.voicing_onset_softness - 0.62).abs() < 1e-5);
        assert!((h_clamped.phrase_final_creak_onset - 0.95).abs() < 1e-5);
        assert!(h_clamped.abduction_anticipation.abs() < 1e-5);
        assert!((h_clamped.aspiration_softness - 0.65).abs() < 1e-5);
        assert!((h_clamped.breath_intake_level - 1.0).abs() < 1e-5);
        assert!((h_clamped.declination_slope - 0.4).abs() < 1e-5);
        assert!((h_clamped.accent_peak_alignment - 1.0).abs() < 1e-5);
        assert!((h_clamped.tempo_elasticity - 1.0).abs() < 1e-5);

        let tts = engine.synthesize_text("Hello world");
        assert_finite_bounded(&tts, "voice_dna_tts");

        engine.set_target(Phoneme::Ah, 125.0, false);
        let streamed = render_stream(&mut engine, 32);
        assert_finite_bounded(&streamed, "voice_dna_stream");
    }

    #[test]
    fn continuum_and_hybrid_waveguide_synthesis() {
        let mut engine = WasmEngine::new(44_100);
        assert_eq!(engine.glottis_kind(), GlottisKind::Lf);
        assert_eq!(engine.tract_model(), TractModel::Formant);

        assert!(!engine.set_glottis_kind("neural-magic"));
        assert!(!engine.set_tract_model("quantum-tube"));
        assert_eq!(engine.glottis_kind(), GlottisKind::Lf);
        assert_eq!(engine.tract_model(), TractModel::Formant);

        assert!(engine.set_glottis_kind("two-mass"));
        assert_eq!(engine.glottis_kind(), GlottisKind::TwoMass);
        assert!(engine.set_tract_model("waveguide"));
        assert_eq!(engine.tract_model(), TractModel::Waveguide);

        assert!(engine.set_glottis_kind("continuum"));
        assert!(engine.set_tract_model("hybrid-waveguide"));
        assert_eq!(engine.glottis_kind(), GlottisKind::Continuum);
        assert_eq!(engine.tract_model(), TractModel::HybridWaveguide);

        let mono = engine.synthesize_text("ah");
        assert_finite_bounded(&mono, "continuum_hybrid_mono");

        let wav_bytes = engine.synthesize_wav("ah");
        assert!(wav_bytes.len() > 44);
        assert_eq!(&wav_bytes[0..4], b"RIFF");
        let decoded = decode_wav(&wav_bytes).expect("decode mono wav");
        assert_finite_bounded(&decoded.samples, "continuum_hybrid_wav");

        let bin_wav = engine.synthesize_text_binaural_wav("ah");
        assert!(bin_wav.len() > 44);
        assert_eq!(&bin_wav[0..4], b"RIFF");

        engine.set_target(Phoneme::Ah, 125.0, false);
        let streamed = render_stream(&mut engine, 60);
        assert_finite_bounded(&streamed, "continuum_hybrid_stream");
    }

    #[test]
    fn tuvan_kargyraa_sygit_syrinx_head_motion_and_offline_morph() {
        let mut engine = WasmEngine::new(44_100);
        engine.set_tuvan_and_syrinx(0.75, 1_850.0, 0.80, 1.25);
        engine.set_head_motion_depth(0.65);

        assert!((engine.kargyraa_depth() - 0.75).abs() < 1e-5);
        assert!(
            engine
                .overtone_lock_hz()
                .is_some_and(|hz| (hz - 1_850.0).abs() < 1e-4)
        );
        assert!((engine.overtone_lock_strength() - 0.80).abs() < 1e-5);
        assert!((engine.syrinx_ratio_2() - 1.25).abs() < 1e-5);
        assert!((engine.head_motion_depth() - 0.65).abs() < 1e-5);

        let throat = engine.synthesize_text("ah");
        assert_finite_bounded(&throat, "tuvan_syrinx_head_motion");

        // `overtone_hz <= 0.0` disables overtone lock; non-finite values clamp safely.
        engine.set_tuvan_and_syrinx(f32::NAN, 0.0, f32::INFINITY, -2.0);
        assert!(engine.kargyraa_depth().abs() < 1e-5);
        assert!(engine.overtone_lock_hz().is_none());
        assert!(engine.overtone_lock_strength().abs() < 1e-5);
        assert!(engine.syrinx_ratio_2().abs() < 1e-5);

        assert!(!engine.set_morph_target_preset("not-a-voice"));
        assert!(engine.set_morph_target_preset("female"));
        assert_eq!(
            engine.morph_target().map(|p| p.name.as_str()),
            Some("neutral-female")
        );
        let morphed = engine.synthesize_text("Hello world");
        assert_finite_bounded(&morphed, "offline_morph_target");

        assert!(engine.set_morph_target_preset("none"));
        assert!(engine.morph_target().is_none());
        assert!(engine.set_morph_target_preset(""));
        assert!(engine.morph_target().is_none());
    }

    #[test]
    fn four_way_voice_algebra_synergy_and_exotic_gases() {
        let mut engine = WasmEngine::new(44_100);
        assert!(!engine.compose_voice_algebra("female", "missing", "narrator", "giant", 1.0, 0.0));
        assert!(engine.compose_voice_algebra("female", "veteran", "narrator", "giant", 1.15, -3.0));

        let female = SpeakerProfile::neutral_female();
        let veteran = SpeakerProfile::gravelly_veteran();
        let narrator = SpeakerProfile::crisp_narrator();
        let giant = SpeakerProfile::giant_titan();

        assert!(
            (engine.profile().anatomy.tract_length_cm - female.anatomy.tract_length_cm * 1.15)
                .abs()
                < 1e-3
        );
        assert!((engine.profile().habits.gravel - veteran.habits.gravel).abs() < 1e-4);
        let expected_f0 = narrator.habits.base_f0_hz * 2.0_f32.powf(-3.0 / 12.0);
        assert!((engine.profile().habits.base_f0_hz - expected_f0).abs() < 1e-2);
        assert!(
            (engine.profile().anatomy.chest_resonance - giant.anatomy.chest_resonance).abs() < 1e-4
        );

        let base_vs = engine.profile().anatomy.vowel_space_expansion;
        let base_dyn = engine.profile().habits.prosodic_dynamics;
        engine.set_neuromuscular_synergy(0.85, 0.60, 0.70, 0.35);
        assert!(engine.profile().anatomy.vowel_space_expansion > base_vs);
        assert!(engine.profile().habits.prosodic_dynamics > base_dyn);

        let syn_audio = engine.synthesize_text("Hello world");
        assert_finite_bounded(&syn_audio, "algebra_synergy_tts");

        // Returning synergy to neutral restores baseline couplings idempotently.
        engine.set_neuromuscular_synergy(0.0, 0.0, 0.0, 0.0);
        assert!((engine.profile().anatomy.vowel_space_expansion - base_vs).abs() < 1e-5);
        assert!((engine.profile().habits.prosodic_dynamics - base_dyn).abs() < 1e-5);

        for gas in [
            "alien-dense",
            "martian-co2",
            "cryo-methane",
            "hydrogen-helium",
        ] {
            engine.set_gas_medium(gas).expect("valid exotic gas");
            engine.set_target(Phoneme::Ah, engine.profile().habits.base_f0_hz, false);
            let out = render_stream(&mut engine, 32);
            assert_finite_bounded(&out, gas);
        }
    }

    #[test]
    fn arkit_blendshapes_modulate_streaming_audio() {
        let mut base = WasmEngine::new(44_100);
        base.set_target(Phoneme::Ah, 125.0, false);
        let base_out = render_stream(&mut base, 36);
        assert_finite_bounded(&base_out, "arkit_base");

        let mut rigged = WasmEngine::new(44_100);
        rigged.set_target(Phoneme::Ah, 125.0, false);
        rigged.set_arkit_blendshapes(0.75, 0.0, 0.25, 0.15, 0.65, 0.50, 0.30, 0.45);
        let frame = rigged.arkit_frame().expect("arkit frame active");
        assert!((frame.jaw_open - 0.75).abs() < 1e-5);
        assert!((frame.mouth_smile_left - 0.65).abs() < 1e-5);
        assert!((frame.mouth_smile_right - 0.65).abs() < 1e-5);
        assert!((frame.cheek_puff - 0.50).abs() < 1e-5);
        assert!((frame.nose_sneer_left - 0.45).abs() < 1e-5);
        assert!((frame.nose_sneer_right - 0.45).abs() < 1e-5);

        let rigged_out = render_stream(&mut rigged, 36);
        assert_finite_bounded(&rigged_out, "arkit_active");

        let diff_rms = (base_out
            .iter()
            .zip(&rigged_out)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / (base_out.len() as f32))
            .sqrt();
        assert!(
            diff_rms > 0.002,
            "expected ARKit BlendShapes to audibly modulate stream, got diff_rms={diff_rms}"
        );

        rigged.set_arkit_blendshapes(
            f32::NAN,
            f32::INFINITY,
            -1.0,
            2.0,
            0.5,
            f32::NEG_INFINITY,
            0.0,
            0.0,
        );
        let safe = render_stream(&mut rigged, 16);
        assert!(
            safe.iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );

        rigged.clear_facial_rig();
        assert!(rigged.arkit_frame().is_none());
    }

    #[test]
    fn mpe_state_and_exertion_biometrics_drive_streaming() {
        let mut engine = WasmEngine::new(44_100);
        engine.set_target(Phoneme::Ah, 120.0, false);
        engine.set_mpe_state(261.63, 2.0, 0.85, 0.78, 0.55, true);
        let mpe = engine.mpe_state();
        assert!(mpe.note_hz.is_some_and(|hz| (hz - 261.63).abs() < 1e-2));
        assert!((mpe.pitch_bend_semitones - 2.0).abs() < 1e-5);
        assert!((mpe.pressure - 0.85).abs() < 1e-5);
        assert!((mpe.slide_cc74 - 0.78).abs() < 1e-5);
        assert!((mpe.vibrato_mod - 0.55).abs() < 1e-5);
        assert!(mpe.gate);

        let active = render_stream(&mut engine, 40);
        assert_finite_bounded(&active, "mpe_note_on");

        // Releasing gate and clearing note_hz <= 0.0 decays smoothly without NaN.
        engine.set_mpe_state(0.0, 0.0, 0.5, 0.5, 0.0, false);
        let released_mpe = engine.mpe_state();
        assert!(released_mpe.note_hz.is_none());
        assert!(!released_mpe.gate);
        let release = render_stream(&mut engine, 40);
        assert!(
            release
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );

        // Exertion biometrics update both offline biometrics and streaming envelope cleanly.
        engine.set_mpe_state(0.0, 0.0, 0.5, 0.5, 0.0, true);
        engine.set_exertion_biometrics(0.85);
        assert!(engine.biometrics().heart_rate_bpm > 130.0);
        assert!(engine.biometrics().adrenaline > 0.5);
        assert!(engine.biometrics().hydration < 0.6);

        let exertion_stream = render_stream(&mut engine, 40);
        assert_finite_bounded(&exertion_stream, "exertion_stream");
        let exertion_tts = engine.synthesize_text("ah");
        assert_finite_bounded(&exertion_tts, "exertion_tts");

        engine.set_exertion_biometrics(0.0);
        assert!((engine.biometrics().heart_rate_bpm - 72.0).abs() < 1e-4);
    }

    #[test]
    fn streaming_profile_morph_transitions_smoothly() {
        let mut engine = WasmEngine::new(44_100);
        assert!(!engine.start_streaming_morph("nonexistent", 0.25));
        assert!(!engine.is_streaming_morphing());

        engine.set_target(Phoneme::Ah, 118.0, false);
        assert!(engine.start_streaming_morph("female", 0.12));
        assert!(engine.is_streaming_morphing());
        assert!(engine.streaming_morph_progress() < 0.1);

        let mid = render_stream(&mut engine, 20);
        assert_finite_bounded(&mid, "streaming_morph_mid");
        let mid_prog = engine.streaming_morph_progress();
        assert!(
            mid_prog > 0.1 && mid_prog < 0.99,
            "expected mid-morph progress in (0.1, 0.99), got {mid_prog}"
        );

        let tail = render_stream(&mut engine, 45);
        assert_finite_bounded(&tail, "streaming_morph_tail");
        assert!(!engine.is_streaming_morphing());
        assert!((engine.streaming_morph_progress() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn clamps_extreme_sample_rate_and_renders_binaural_into_slice() {
        let mut engine = WasmEngine::new(u32::MAX);
        assert_eq!(engine.sample_rate(), 192_000);
        engine.set_target(Phoneme::Ah, 120.0, false);
        let mut stereo = [0.0_f32; 256];
        for _ in 0..8 {
            engine.render_chunk_binaural_into(&mut stereo);
            assert!(
                stereo
                    .iter()
                    .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
                "binaural slice render must stay finite and bounded"
            );
        }
    }

    #[test]
    fn rebuild_streaming_preserves_active_morph_and_frontier_controls() {
        let mut engine = WasmEngine::new(44_100);
        engine.set_target(Phoneme::Ah, 118.0, false);
        engine.set_tuvan_and_syrinx(0.75, 2400.0, 0.65, 1.5);
        engine.set_head_motion_depth(0.5);
        assert!(engine.start_streaming_morph("female", 0.25));
        let _ = render_stream(&mut engine, 16);
        assert!(engine.is_streaming_morphing());

        // Switching tract model triggers `rebuild_streaming()`, which must keep morphing active.
        assert!(engine.set_tract_model("waveguide"));
        assert!(
            engine.is_streaming_morphing(),
            "rebuild_streaming must preserve active timed morph instead of snapping"
        );
        let after = render_stream(&mut engine, 16);
        assert_finite_bounded(&after, "rebuild_streaming_mid_morph");
    }

    #[test]
    fn binaural_into_reuses_scratch_buffer_across_webaudio_quanta() {
        let mut engine = WasmEngine::new(48_000);
        engine.set_binaural(30.0, 10.0, 0.4, 0.0, 0.15);
        let mut out = [0.0_f32; 256]; // 128 stereo frames
        engine.render_chunk_binaural_into(&mut out);
        let ptr_before = engine.binaural_scratch.as_ptr() as usize;
        let cap_before = engine.binaural_scratch.capacity();
        assert!(cap_before >= 128);

        for step in 0..128 {
            if step == 32 {
                engine.set_mpe_state(180.0, 0.5, 0.7, 0.6, 0.2, true);
            }
            engine.render_chunk_binaural_into(&mut out);
            assert_eq!(engine.binaural_scratch.as_ptr() as usize, ptr_before);
            assert_eq!(engine.binaural_scratch.capacity(), cap_before);
        }
        assert_finite_bounded(&out, "binaural_into_zero_realloc");
    }

    #[test]
    fn web_studio_wasm_bridge_methods_all_exist_on_wasm_engine() {
        let html_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("web")
            .join("index.html");
        let html = std::fs::read_to_string(&html_path).expect("read web/index.html");
        let lib_src = include_str!("lib.rs");

        let mut called = std::collections::BTreeSet::new();
        let needle = "wasmEngine.";
        let mut rest = html.as_str();
        while let Some(pos) = rest.find(needle) {
            rest = &rest[pos + needle.len()..];
            let ident: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !ident.is_empty() {
                called.insert(ident);
            }
        }
        assert!(
            called.len() >= 30,
            "expected >= 30 wasmEngine calls in web/index.html, found {}",
            called.len()
        );
        for method in &called {
            let decl = format!("pub fn {method}(");
            assert!(
                lib_src.contains(&decl),
                "web/index.html calls `wasmEngine.{method}` which is missing from WasmEngine"
            );
        }
    }
}
