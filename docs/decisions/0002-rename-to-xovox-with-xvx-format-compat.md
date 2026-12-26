# 0002: Rename Project to XOVOX with `.xvx` and Tri-Generation Format Compatibility

- **Status:** Accepted (supersedes [0001](./0001-rename-to-phonate-with-legacy-format-compat.md))
- **Date:** 2026-12-26

## Context

To reflect the engine's permanent cybernetic identity—a deterministic, zero-dependency physical vocal-tract and DSP speech engine built both for standalone synthesis and for orchestration alongside neural dialogue systems—the project is renamed to **XOVOX** (*"**X**OVOX **O**rchestrates **VOX**"*), with **`.xvx`** as the concise file extension for self-contained speaker profiles. Existing local corpora and scripts store `.phonate`/`.pbank`/`.pwav`/`.ptrack` and original `.glottis`/`.gbank`/`.gwav`/`.gtrack` assets that must continue loading without rebuilds.

## Decision

1. **Workspace, Binary & Studio Names:** Rename Cargo packages to `xovox-core`, `xovox-gpu`, `xovox-wasm`, and `xovox-cli` (CLI binary `xovox`) and browser globals to `window.xovoxStudio` / `window.xovoxWasmEngine` (retaining `window.phonateStudio` and `window.glottisStudio` aliases). Preserve anatomical physics identifiers (`GlottisKind`, `LfGlottis`, `GlottalManifold`, `--glottis`) and the English verb `"phonate"` in G2P lexicons.
2. **`.xvx` & Tri-Generation Format Read Compatibility:** Emit `.xvx` (`\nunits_xbank_v1=`), `.xbank` (`b"XOVXBANK"`), `.xwav` (`b"XOVXWAVE"`), and `.xtrack` (`# xovox-track v1`). Deserializers, linked-bank confinement, companion waveform lookup, default bank discovery, and diagnostic env vars (`XOVOX_*` with `PHONATE_*`/`GLOTTIS_*` fallbacks) transparently accept all three generations (`XOVX*`/`.x*`, `PHON*`/`.p*`, and `GLOT*`/`.g*`).
3. **Deterministic Seed Invariance:** Retain PRNG seed `0x676C_6F74_7469_7301` in `rng.rs` for bit-exact deterministic regression parity.

## Alternatives Considered

- **Drop `.phonate`/`.glottis` or `PHON*`/`GLOT*` readers:** Rejected because it breaks multi-gigabyte local speaker banks and pipelines immediately.
- **Keep `.phonate` or `.xovox` for voice profiles:** Rejected in favor of `.xvx`, which matches the 5-letter mirror-symmetric `XOVOX` brand in a compact 3-letter extension.

## Consequences

- **Positive:** Cohesive `XOVOX` identity (`xovox`, `.xvx`, `.xbank`, `.xwav`, `.xtrack`) across Rust crates, CLI, and Browser Studio with zero migration friction for existing voice assets.
- **Trade-offs / Risks:** Tri-header/marker parser branches (`XOVX*`/`PHON*`/`GLOT*`) remain in `diphone.rs`, `psola.rs`, `voice_profile.rs`, and `xtrack.rs`, covered by roundtrip unit tests.
