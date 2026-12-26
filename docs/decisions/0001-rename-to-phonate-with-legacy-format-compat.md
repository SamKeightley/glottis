# 0001: Rename Project to Phonate with Legacy Format Read Compatibility

- **Status:** Superseded by [0002](./0002-rename-to-xovox-with-xvx-format-compat.md)
- **Date:** 2026-12-26

## Context

The project has outgrown its original working name (`glottis` — one anatomical organ inside the larynx) into a complete physical vocal-tract synthesizer, Multisyn/PSOLA unit-selection engine, anatomical voice cloner, `wgpu` solver, and offline studio, now named **Phonate**. Existing local corpora and external ingestion scripts already store ~2.5 GB of `.glottis`, `.gbank`, `.gwav`, and `.gtrack` voice assets that must continue loading without forced rebuilds.

## Decision

1. **Workspace & CLI Names:** Rename Cargo packages to `phonate-core`, `phonate-gpu`, `phonate-wasm`, and `phonate-cli` (producing CLI binary `phonate`). Preserve anatomical physics identifiers (`GlottisKind`, `LfGlottis`, `TwoMassGlottis`, `GlottalManifold`, `--glottis`, etc.) where *glottis/glottal* denotes vocal-fold anatomy rather than project branding.
2. **File Formats & Dual-Magic Compatibility:** Emit `.phonate`, `.pbank` (`PHONBANK`), `.pwav` (`PHONWAVE`), and `.ptrack` (`# phonate-track v1`), plus embedded profile marker `units_pbank_v1=`. Deserializers, linked-bank path confinement, companion waveform resolution, and default studio-bank discovery transparently accept both the new `PHON*`/`.p*` and legacy `GLOT*`/`.g*`/`.glottis` formats.
3. **Deterministic PRNG Preservation:** Retain numerical default seed `0x676C_6F74_7469_7301` so bit-exact deterministic audio tests and regression fixtures remain invariant across the rename.

## Alternatives Considered

- **Clean-slate break (drop `GLOT*`/`.gbank`/`.glottis` readers):** Rejected because it invalidates gigabytes of pre-built speaker banks and breaks downstream pipelines immediately.
- **Keep `.gbank`/`.gwav`/`.gtrack` forever:** Rejected because newly built voice assets would retain inconsistent legacy branding.

## Consequences

- **Positive:** Cohesive `Phonate` branding across crates, CLI (`phonate`), Browser Studio (`window.phonateStudio`), and generated artifacts, with zero data migration pain for existing assets.
- **Trade-offs / Risks:** Four small dual-header branches (`PHONBANK`/`GLOTBANK`, `PHONWAVE`/`GLOTWAVE`, `units_pbank_v1`/`units_gbank_v1`, `.pwav`/`.gwav` companion lookup) remain in core parsers, pinned by dedicated roundtrip tests.
