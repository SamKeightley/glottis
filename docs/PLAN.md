# `glottis` Implementation Plan & Roadmap

## Phase 1: Foundation & Zero-Dependency Core (Completed)
- [x] Initialize `glottis` git repo and Cargo workspace (`glottis-core`, `glottis-gpu`, `glottis-cli`)
- [x] Author technical specification (`docs/SPEC.md`) and roadmap (`docs/PLAN.md`)
- [x] Implement `glottis-core` foundational modules:
  - `profile.rs`: `SpeakerProfile`, `Anatomy`, `SpeakingHabits` with presets (Neutral Male, Neutral Female, Crisp Narrator, morphing)
  - `rng.rs`: Deterministic xorshift64* + pink/1/f noise generator (zero deps)
  - `articulator.rs`: Critically damped spring-mass articulator bank + vowel/consonant area-function generator
  - `glottis.rs`: Two-mass (Ishizaka–Flanagan) self-oscillating vocal fold solver + pitch-synchronous aspiration
  - `tract.rs`: 1D branched Kelly–Lochbaum waveguide (pharynx + oral + nasal branch + wall loss + lip radiation + Reynolds turbulence)
  - `prosody.rs`: Phoneme sequence timeline, Klatt-style duration rules, Fujisaki-inspired $F_0$ intonation contour, breath insertion
  - `wav.rs`: Pure-Rust 16-bit PCM & 32-bit IEEE float WAV encoder/decoder
  - `synth.rs`: High-level `Synthesizer` orchestrating all stages
  - `stream.rs`: Chunked `StreamingSynthesizer` with live speaker anatomy/habit morphing
- [x] Scaffold `glottis-gpu` (`wgpu` compute pipeline + WGSL 1D waveguide shader)
- [x] Scaffold `glottis-cli` to render demo utterances and morph between speaker profiles

## Phase 2: Full Phonetics & Natural Prosody (Completed)
- [x] Complete English phoneme inventory (vowels, nasals, liquids, glides, fricatives, plosives)
- [x] Lightweight built-in grapheme-to-phoneme (G2P) rule engine + compact exception dictionary (zero external deps)
- [x] Function-word reduction + discourse stress memory (automatic de-accenting of repeated words and emphatic focus)
- [x] Phrase-level breath insertion and phrase-final vocal fry

## Phase 3: GPU Acceleration (`glottis-gpu` via `wgpu`) (Completed)
- [x] Upgraded 1D branched Kelly–Lochbaum WGSL shader (with 3-port velopharyngeal nasal branch) + `GpuWaveguideEngine`
- [x] Implemented **2D FDTD vocal-tract acoustic solver** (`fdtd_2d.wgsl`) with piriform fossa sagittal mask builder, PML lip radiation, and GPU waveform readback (`GpuFdtd2dEngine`)
- [x] Verified $<10^{-4}$ RMS parity between WGSL 1D branched waveguide shader and `glottis-core` CPU reference on live `wgpu` GPU hardware
- [x] Real-time interactive chunked audio streaming (`StreamingSynthesizer`) & live anatomy/habit morphing

## Phase 4: Anatomical Voice Cloning (Inverse Fitting) (Completed)
- [x] Pure-Rust WAV decoder + acoustic analyzer in `glottis-core`: YIN $F_0$ tracker, Levinson–Durbin LPC formant extractor ($F_1$–$F_3$), jitter/shimmer/harmonicity estimator, speaking-rate estimator
- [x] Automated `SpeakerProfile` initializer + save/load (`.glottis` format) from a reference WAV (`--clone <voice.wav> --text "..."`)
- [x] Synthesis-by-analysis iterative anatomical optimizer (`optimize_cloned_profile`, `--optimize-steps <N>`)
- [x] GPU-batched anatomical parameter fitter in `glottis-gpu` (`--features gpu --gpu-fit`)

## Phase 5: Polish & Ecosystem (Completed)
- [x] Inline SSML-lite director tags (`[stress]`, `[whisper]`, `[/whisper]`, `[breath]`, `[pause:200ms]`)
- [x] Speech-to-speech physical voice conversion (`convert_voice`, `--convert <source.wav>`)
- [x] Real-time chunked streaming voice conversion (`StreamingConverter`, `--pipe-convert` stdin/stdout raw PCM) for live microphone pipelines
- [x] True 2× oversampled waveguide acoustics (`VocalTract::step_audio`, closed-velum gating, single lip-radiation differentiator) with calibrated Peterson–Barney cardinal vowel formant tests and 10-second continuous synthesis stability tests
- [x] CLI workflows for high-dynamic-range output (`--wav-f32`), streaming live morphing (`--stream-morph`), performance profiling (`--benchmark`), and GPU synthesis/fitting (`--features gpu` with `--gpu-fit` and `--fdtd-2d`)
- [x] WebAssembly crate (`crates/glottis-wasm` with optional `wasm-bindgen`) and GitHub Actions CI (`.github/workflows/ci.yml`)
- [x] Zero-dependency offline interactive browser studio (`web/index.html`) with live 2D sagittal vocal-tract visualization, live microphone voice-to-voice conversion, browser WAV voice cloning, inline TTS, and 2× oversampled WebAudio Kelly–Lochbaum synthesis
