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
  - `wav.rs`: Pure-Rust 16-bit PCM WAV encoder
  - `synth.rs`: High-level `Synthesizer` orchestrating all stages
- [x] Scaffold `glottis-gpu` (`wgpu` compute pipeline + WGSL 1D waveguide shader)
- [x] Scaffold `glottis-cli` to render demo utterances and morph between speaker profiles

## Phase 2: Full Phonetics & Natural Prosody
- [x] Complete English phoneme inventory (vowels, nasals, liquids, glides, fricatives, plosives)
- [x] Lightweight built-in grapheme-to-phoneme (G2P) rule engine + compact exception dictionary (zero external deps)
- [x] Function-word reduction + discourse stress memory (automatic de-accenting of repeated words and emphatic focus)
- [x] Phrase-level breath insertion and phrase-final vocal fry

## Phase 3: GPU Acceleration (`glottis-gpu` via `wgpu`)
- [x] Upgraded 1D branched Kelly–Lochbaum WGSL shader (with 3-port velopharyngeal nasal branch) + `GpuWaveguideEngine`
- [x] Implemented **2D FDTD vocal-tract acoustic solver** (`fdtd_2d.wgsl`) with piriform fossa sagittal mask builder and PML lip radiation (`GpuFdtd2dEngine`)
- [ ] Verify bit-accurate / $<10^{-4}$ RMS parity between WGSL 1D waveguide shader and `glottis-core` CPU reference on live GPU hardware
- [ ] Real-time interactive audio streaming & live anatomy/habit morphing

## Phase 4: Anatomical Voice Cloning (Inverse Fitting)
- [x] Pure-Rust WAV decoder + acoustic analyzer in `glottis-core`: YIN $F_0$ tracker, Levinson–Durbin LPC formant extractor ($F_1$–$F_3$), jitter/shimmer/harmonicity estimator, speaking-rate estimator
- [x] Automated `SpeakerProfile` initializer + save/load (`.glottis` format) from a reference WAV (`--clone <voice.wav> --text "..."`)
- [x] Synthesis-by-analysis iterative anatomical optimizer (`optimize_cloned_profile`, `--optimize-steps <N>`)

## Phase 5: Polish & Ecosystem
- [x] Inline SSML-lite director tags (`[stress]`, `[whisper]`, `[/whisper]`, `[breath]`, `[pause:200ms]`)
- [x] Speech-to-speech physical voice conversion (`convert_voice`, `--convert <source.wav>`)
- [ ] Live microphone streaming, benchmarks, and WebAssembly/WebGPU demo
