# Architecture Overview — XOVOX

> Keep this document concise and high-signal so any engineer or coding agent can understand the system in one read. Update it when boundaries or data flows change. *(Note: `docs/SPEC.md` and `docs/PLAN.md` preserve the original pre-rename `glottis` design roadmap; this file reflects the current `XOVOX` codebase.)*

## System Summary

`XOVOX` (*"**X**OVOX **O**rchestrates **VOX**"*) is a safe-Rust (`#![forbid(unsafe_code)]`), deterministic physical vocal-tract synthesis, pure-DSP unit-selection/vocoder, and anatomical voice-cloning engine with a zero-dependency CPU core, an optional `wgpu` compute backend, a WebAssembly wrapper, a CLI driver (`xovox`), and a self-contained offline browser studio.

`xovox-core` implements **two complementary pure-DSP synthesis stacks**:
1. **Parametric Physical Pipeline (`crates/xovox-core/src/synth.rs`):** Symbolic NLP/G2P/prosody (`nlp.rs`, `text.rs`, `text_lexicon.rs`, `prosody.rs`, `qta.rs` with $C^2$ `CF0` laryngeal impulses and `ukrainian-zone` accent) → 0.5 ms (`2000 Hz`) Task Dynamics & speaker-calibrated VOT trajectory (`xtrack.rs`) → glottal excitation (`GlottisKind::Lf` default in `lf_glottis.rs` + QCP wavetable/manifold `lf_wavetable.rs` + dynamic $F_{\text{mvf}}(t) \in [2.0, 5.1]\text{ kHz}$ DSM/D4C split; optional `TwoMass` / 12-strip `Continuum` in `glottis.rs`) → vocal tract (`TractModel::Formant` default cascade+parallel Klatt–Fant with intra-cycle closed-phase GCI ringing & open-phase tracheal coupling in `formant.rs` + coarticulated `FormantTrack` planner `formant_track.rs`; optional 1D branched Kelly–Lochbaum `Waveguide` / `HybridWaveguide` in `tract.rs` + `area_tables.rs`, plus aeroacoustics in `aero.rs`) → spatial/binaural rendering (`spatial.rs`) and ITU-R BS.1770 K-weighted `-23 LUFS` / `-1 dBTP` programme loudness mastering (`loudness.rs`).
2. **Pure-DSP Unit-Selection & Vocoder Pipeline (`diphone.rs`, `diphone_lab.rs`, `vocoder.rs`, `psola.rs`):** Multisyn v2 `.xbank` (and legacy `.pbank`/`.gbank`) diphone banks (5 ms `AcousticFrame`: 40 Bark-cepstral `mcep` + 5 D4C `ap` bands at 16 kHz wideband or 32 kHz fullband) + `.lab`/`.TextGrid` parsers (`diphone_lab.rs`) + built-in pure-Rust Viterbi forced aligner with two-pass Witt & Young GOP outlier pruning & QTA-guided target/edge-`F0` + $\Delta\text{mcep}$ join costs → pure-DSP WORLD `CheapTrick`/D4C vocoder with Fant VTLN (`vocoder.rs`) or lossless GCI-synchronous & PARCOR lattice LPC-residual `TD-PSOLA`/`WSOLA` via companion `.xwav` (and legacy `.pwav`/`.gwav`) `WaveformPool` (`psola.rs`).

Voice cloning (`clone.rs`, YIN + QCP-WLP LPC, with CLI `--source-lang en|uk|auto` vowel bucketing), self-contained `VoiceProfile` serialization (`.xvx`, plus legacy `.phonate` and `.glottis` in `voice_profile.rs`), speech-to-speech (`convert.rs`), zero-alloc real-time streaming (`stream.rs`), voiced-only 48 kHz FFT Wiener–Khinchin HNM post-processing with GP-5/SEVA respirator cavities (`post.rs` via CLI `--post-wav` / `--post-stdin --post-stdout`), CLI prosody extraction (`crates/xovox-cli/src/prosody_extract.rs` via `--extract-prosody --out-json`), and non-neural forensic/GOP auditors (`benchmark.rs`, `audit.rs`, `phone_check.rs`) build on these primitives.

## Components & Boundaries

| Component | Location | Responsibility |
| :--- | :--- | :--- |
| Core DSP & Speech Engine | [`crates/xovox-core/`](../crates/xovox-core/src/lib.rs) | Zero-dependency (`std`-only) physical & unit-selection synthesis, cloning, `.xvx` profiles, streaming, WAV I/O, & objective audits |
| GPU Compute Backend | [`crates/xovox-gpu/`](../crates/xovox-gpu/src/lib.rs) | Optional `wgpu` 24 WGSL shaders (`waveguide_1d.wgsl`, `fdtd_2d.wgsl`), GPU-batched voice fitter (`fitter.rs`), & multimodal 3D (`multimodal.rs`) |
| WebAssembly Wrapper | [`crates/xovox-wasm/`](../crates/xovox-wasm/src/lib.rs) | Safe `cdylib`/`rlib` `WasmEngine` boundary with optional `wasm-bindgen` JS exports and zero-alloc `render_chunk` |
| CLI & Streamer (`xovox`) | [`crates/xovox-cli/`](../crates/xovox-cli/src/main.rs) | Hand-rolled CLI parser, bank builder/aligner, profile manager, raw `f32` PCM `--pipe-convert`, benchmarks, & optional GPU dispatch |
| Offline Browser Studio | [`web/index.html`](../web/index.html) | Self-contained `file://` 2D sagittal vocal-tract studio (`window.xovoxStudio`) with standalone JS DSP engine and optional `WasmEngine` bridge |

## Key Invariants & Contracts

- **Safety & zero-dep clean room:** Workspace `unsafe_code = "forbid"`, `missing_docs = "warn"`, `clippy::pedantic = "warn"` (`-D warnings` in CI); `xovox-core` has empty `[dependencies]` (`0` external or neural runtime crates inside the core).
- **Determinism & numerical bounds:** Deterministic xorshift64* PRNG (`rng.rs`, default seed `0x676C_6F74_7469_7301`); `2×` default internal oversampling; all rendered samples finite and clamped to `[-1.0, 1.0]`.
- **Cross-engine parity:** `VocalTract::step()` maintains `< 1e-4` RMS parity with `waveguide_1d.wgsl`; WGSL uniform byte packing matches `Params` (32 B) and `FdtdParams` (64 B) without `unsafe`.
- **Real-time & tri-format contracts:** `StreamingSynthesizer::render_chunk` and `WasmEngine::render_chunk` are zero-allocation on the audio path; `WaveformPool::pcm.len() == bank.frame_pool.len() * hop_samples`; loaded `VoiceProfile` files never fall back to foreign banks; writers emit `.xvx`/`.xbank`/`.xwav`/`.xtrack` while readers transparently accept legacy `.phonate`/`.pbank`/`.pwav`/`.ptrack` and `.glottis`/`.gbank`/`.gwav`/`.gtrack`.

## External Integrations & Local Assets

- **Optional crates:** `wgpu = "24"` (gated behind `xovox-gpu/wgpu-backend`), `wasm-bindgen = "0.2"` (gated behind `xovox-wasm/wasm-bindings`).
- **Untracked local data assets:** `banks/` (`.xbank`/`.xwav` + legacy `.pbank`/`.pwav` and `.gbank`/`.gwav`), `profiles/` (`.xvx` + legacy `.phonate` and `.glottis`), `corpora/` (studio WAV + TXT/TextGrid/lab corpora), and `samples/` (rendered evaluation WAVs).

## Decision History

Significant architectural choices are recorded in [`docs/decisions/`](./decisions/0002-rename-to-xovox-with-xvx-format-compat.md).
