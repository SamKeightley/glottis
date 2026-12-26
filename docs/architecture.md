# Architecture Overview — glottis

> Keep this document concise and high-signal so any engineer or coding agent can understand the system in one read. Update it when boundaries or data flows change. *(Note: `docs/SPEC.md` and `docs/PLAN.md` preserve the original design roadmap; this file reflects the current codebase.)*

## System Summary

`glottis` is a safe-Rust (`#![forbid(unsafe_code)]`), strictly 0%-AI speech synthesis and anatomical voice-cloning engine with a zero-dependency CPU core, an optional `wgpu` compute backend, a WebAssembly wrapper, a CLI driver, and a self-contained offline browser studio.

`glottis-core` implements **two complementary pure-DSP synthesis stacks**:
1. **Parametric Physical Pipeline (`crates/glottis-core/src/synth.rs`):** Symbolic NLP/G2P/prosody (`nlp.rs`, `text.rs`, `text_lexicon.rs`, `prosody.rs`, `qta.rs`, including `ukrainian-zone` accent) → 0.5 ms (`2000 Hz`) Task Dynamics trajectory (`gtrack.rs`) → glottal excitation (`GlottisKind::Lf` default in `lf_glottis.rs` + QCP wavetable/manifold `lf_wavetable.rs`; optional `TwoMass` / 12-strip `Continuum` in `glottis.rs`) → vocal tract (`TractModel::Formant` default cascade+parallel Klatt–Fant in `formant.rs` + coarticulated `FormantTrack` planner `formant_track.rs`; optional 1D branched Kelly–Lochbaum `Waveguide` / `HybridWaveguide` in `tract.rs` + `area_tables.rs`, plus aeroacoustics in `aero.rs`) → spatial/binaural rendering (`spatial.rs`) and ITU-R BS.1770 K-weighted `-23 LUFS` / `-1 dBTP` programme loudness mastering (`loudness.rs`).
2. **Pure-DSP Unit-Selection & Vocoder Pipeline (`diphone.rs`, `diphone_lab.rs`, `vocoder.rs`, `psola.rs`):** Multisyn v2 `.gbank` diphone banks (5 ms `AcousticFrame`: 40 Bark-cepstral `mcep` + 5 D4C `ap` bands at 16 kHz wideband or 32 kHz fullband) + `.lab`/`.TextGrid` parsers (`diphone_lab.rs`) + built-in pure-Rust Viterbi forced aligner → pure-DSP WORLD `CheapTrick`/D4C vocoder with Fant VTLN (`vocoder.rs`) or lossless GCI-synchronous `TD-PSOLA`/`WSOLA` via companion `.gwav` `WaveformPool` (`psola.rs`).

Voice cloning (`clone.rs`, YIN + QCP-WLP LPC, with CLI `--source-lang en|uk|auto` vowel bucketing), self-contained `VoiceProfile` serialization (`voice_profile.rs`), speech-to-speech (`convert.rs`), zero-alloc real-time streaming (`stream.rs`), voiced-only 48 kHz FFT Wiener–Khinchin HNM post-processing with GP-5/SEVA respirator cavities (`post.rs` via CLI `--post-wav` / `--post-stdin --post-stdout`), CLI prosody extraction (`crates/glottis-cli/src/prosody_extract.rs` via `--extract-prosody --out-json`), and non-neural forensic/GOP auditors (`benchmark.rs`, `audit.rs`, `phone_check.rs`) build on these primitives.

## Components & Boundaries

| Component | Location | Responsibility |
| :--- | :--- | :--- |
| Core DSP & Speech Engine | [`crates/glottis-core/`](../crates/glottis-core/src/lib.rs) | Zero-dependency (`std`-only) physical & unit-selection synthesis, cloning, profiles, streaming, WAV I/O, & objective audits |
| GPU Compute Backend | [`crates/glottis-gpu/`](../crates/glottis-gpu/src/lib.rs) | Optional `wgpu` 24 WGSL shaders (`waveguide_1d.wgsl`, `fdtd_2d.wgsl`), GPU-batched voice fitter (`fitter.rs`), & multimodal 3D (`multimodal.rs`) |
| WebAssembly Wrapper | [`crates/glottis-wasm/`](../crates/glottis-wasm/src/lib.rs) | Safe `cdylib`/`rlib` `WasmEngine` boundary with optional `wasm-bindgen` JS exports and zero-alloc `render_chunk` |
| CLI & Streamer | [`crates/glottis-cli/`](../crates/glottis-cli/src/main.rs) | Hand-rolled CLI parser, bank builder/aligner, profile manager, raw `f32` PCM `--pipe-convert`, benchmarks, & optional GPU dispatch |
| Offline Browser Studio | [`web/index.html`](../web/index.html) | Self-contained `file://` 2D sagittal vocal-tract studio with standalone JS DSP engine and optional `WasmEngine` bridge |

## Key Invariants & Contracts

- **Safety & zero-dep clean room:** Workspace `unsafe_code = "forbid"`, `missing_docs = "warn"`, `clippy::pedantic = "warn"` (`-D warnings` in CI); `glottis-core` has empty `[dependencies]`; strictly 0% AI/neural dependencies.
- **Determinism & numerical bounds:** Deterministic xorshift64* PRNG (`rng.rs`, default seed `0x676C_6F74_7469_7301`); `2×` default internal oversampling; all rendered samples finite and clamped to `[-1.0, 1.0]`.
- **Cross-engine parity:** `VocalTract::step()` maintains `< 1e-4` RMS parity with `waveguide_1d.wgsl`; WGSL uniform byte packing matches `Params` (32 B) and `FdtdParams` (64 B) without `unsafe`.
- **Real-time & data contracts:** `StreamingSynthesizer::render_chunk` and `WasmEngine::render_chunk` are zero-allocation on the audio path; `WaveformPool::pcm.len() == bank.frame_pool.len() * hop_samples`; loaded `VoiceProfile` files never fall back to foreign `.gbank` files.

## External Integrations & Local Assets

- **Optional crates:** `wgpu = "24"` (gated behind `glottis-gpu/wgpu-backend`), `wasm-bindgen = "0.2"` (gated behind `glottis-wasm/wasm-bindings`).
- **Untracked local data assets:** `banks/` (`.gbank`/`.gwav`), `profiles/` (`.glottis`), `corpora/` (studio WAV + TXT/TextGrid/lab corpora), and `samples/` (rendered evaluation WAVs).

## Decision History

Significant architectural choices are recorded in [`docs/decisions/`](./decisions/0000-template.md).
