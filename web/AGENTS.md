# `web/` — Local Agent Guide

> Monolithic single-file offline 2D sagittal vocal-tract studio (`web/index.html`, ~6.2k lines). Inherit root [`AGENTS.md`](../AGENTS.md).

## Local Checks
- Run directly by opening `web/index.html` over `file://` in a browser (no dev server or bundler).
- Indentation is 2 spaces per root `.editorconfig` (`[*.{yml,yaml,json,toml,html,css,js}]`).
- When editing WASM bridge calls, also verify `cargo check -p xovox-wasm --target wasm32-unknown-unknown --features wasm-bindings`.

## Non-Negotiable Invariants & Landmines
- **Zero-dependency offline `file://` contract:** Never add external CDN scripts, stylesheets, fonts, or build-step assumptions. Everything must remain self-contained in `web/index.html`.
- **`ScriptProcessorNode` is intentional:** Do not replace `ScriptProcessorNode` with `AudioWorklet` unless a `file://`-safe fallback remains—`AudioWorklet` module loading fails over `file://` origins.
- **Dual-engine parity (JS DSP vs `WasmEngine`):** `web/index.html` ships a complete standalone JS DSP engine (2× oversampled 44-segment Kelly–Lochbaum waveguide, YIN pitch, LPC formants, live mic, WAV cloner, TTS) and optionally delegates to `window.xovoxWasmEngine` (`window.xovoxStudio.attachWasmEngine`, with `window.phonateStudio` and `window.glottisStudio` compatibility aliases). `processAudioBlock` only delegates to WASM when `!micState.active && !ttsState.active`, and `updateWebAudioBinauralNodes` disables JS binaural nodes when WASM is attached to prevent double-binauralization.
- **Silent `snake_case` ABI coupling:** `syncWasmState` and `processAudioBlock` probe `WasmEngine` methods dynamically inside `try { ... } catch (_) {}`. Any method rename, arity change, or character catalog mismatch against `crates/xovox-wasm/src/lib.rs` fails silently at runtime.
