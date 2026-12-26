# `crates/glottis-core` — Local Agent Guide

> Zero-dependency pure-Rust DSP & physical speech core (~96k LOC, 42 `.rs` files). Inherit root [`AGENTS.md`](../../AGENTS.md).

## Local Commands
- Package tests: `cargo test -p glottis-core`
- Single test: `cargo test -p glottis-core <module>::tests::<name> -- --nocapture`
- Lint: `cargo clippy -p glottis-core --all-targets -- -D warnings`

## Non-Negotiable Invariants
- **Clean-room core:** `[dependencies]` in `Cargo.toml` stays empty (`std` only); `#![forbid(unsafe_code)]`; strictly 0% AI/ML; deterministic xorshift64* PRNG (`src/rng.rs`, default seed `0x676C_6F74_7469_7301`).
- **Real-time & numerical safety:** `StreamingSynthesizer::render_chunk` (`src/stream.rs`) must stay allocation-free; all audio outputs must be finite and clamped to `[-1.0, 1.0]`; default oversampling is `2×` (`SynthConfig::default().oversample == 2`).
- **CPU/GPU parity boundary:** Never add `dipole_injection`, yielding walls, subglottal trachea, or lip-reflection LPF to `VocalTract::step()` (`src/tract.rs`)—those belong strictly in `step_audio_coupled()` to preserve `< 1e-4` RMS parity with `waveguide_1d.wgsl`.
- **Pool & identity invariants:** `WaveformPool::pcm.len()` (`src/psola.rs`) must equal `bank.frame_pool.len() * hop_samples` (`160` at 32 kHz, `80` at 16 kHz) or CLI silently falls back to WORLD; `VoiceProfile` (`src/voice_profile.rs`) must never fall back to a foreign `.gbank`.

## Acoustic Landmines
- Keep vowel areas `>= 0.36 cm²` (`src/area_tables.rs`; Reynolds turbulence triggers `< 0.35 cm²`), gate `nasal_fwd[0]` by `velum_gain`, and slew waveguide areas at audio rate (`src/tract.rs`).
- Keep booth early-reflection taps `> 11 ms` (`src/tract.rs`), preserve `> 2.1 kHz` phase dispersion (`src/vocoder.rs`), gate vocal fry below `470 Pa` (`src/lf_glottis.rs`), avoid F0 square-wave HF aspiration gating and double-allpass stacking (`src/formant.rs`), and preserve `/s/` headroom up to `12 kHz` (`src/consonant_table.rs`).
- Monolithic modules (`text.rs`, `diphone.rs`, `formant.rs`, `lf_glottis.rs`, `prosody.rs`, `glottis.rs`) are 4.9k–13.2k lines—use targeted symbol searches and line-ranged reads.
