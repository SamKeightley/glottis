# Assurance Ledger — glottis

> Finite coverage record for bounded, convergent security and fault audits (`convergent-audit`). Keep this file concise: agents skip `Accepted Risk` entries and unchanged `Verified` surfaces instead of re-auditing from scratch.

## Threat Model & Severity Floor

- **Trust Boundaries:** Untrusted inputs include local/user-supplied WAV files (`wav.rs`), binary voice banks (`.gbank` in `diphone.rs`, `.gwav` in `psola.rs`), alignment files (`.lab`/`.TextGrid` in `diphone.rs`), `.gtrack` files (`gtrack.rs`), `.mscore` files (`performance.rs`), `.glottis` profiles (`profile.rs`, `voice_profile.rs`), CLI text & director tags (`director.rs`, `text.rs`), `--biometrics` flat JSON (`post.rs`), raw stdin PCM pipes (`glottis-cli --pipe-convert` and `--post-stdin`), and JS/browser calls into `WasmEngine` (`glottis-wasm`). Trusted components include the Rust `std` library, OS filesystem/process boundary, and local GPU driver/WebGPU runtime.
- **Out of Scope / Attacker Assumptions:** Local OS/root compromise, malicious GPU driver firmware, and network attack surfaces (the engine has zero intentional network I/O).
- **Release Gate:** `0 open Blocker / High findings`, deterministic gates green (`cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all -- --check`, `cargo test --workspace`, GPU & WASM checks), convergence delta `= 0`.

## Attack-Surface & Invariant Coverage Matrix

| Surface / Invariant | Location | Lane | Status | Verified Commit | Notes / Proof |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `.gbank` v2 & `.gwav` v1 binary parsers | `crates/glottis-core/src/{diphone,psola}.rs` | Security | Verified (Audit + Retraction) | `6670aca+fix` | Checked bounds before alloc, UTF-8 char-boundary truncation, & strict trailing-byte rejection tested |
| `.TextGrid` & `.lab` alignment parsers | `crates/glottis-core/src/diphone_lab.rs` | Security | Verified (Tool + Test) | `5aff1b4+next` | **C2 Closed + Extracted:** `std`-only leaf (`0` internal deps); `num_tiers` & `count` bounded before alloc + headerless/tier-density characterization tests |
| `.wav` binary parser & encoders | `crates/glottis-core/src/wav.rs:47-470` | Security / Fault | Verified (Tool + Test) | `6670aca+fix` | **C6, M1, M2 Closed:** `checked_add`, `sr in 1_000..=768_000`, NaN sanitization, `saturating_mul` + regression test |
| `.glottis` `VoiceProfile` parser & `unit_bank=` resolution | `crates/glottis-core/src/voice_profile.rs`, `crates/glottis-cli/src/main.rs` | Security | Verified (Tool + Test) | `6670aca+fix` | **C1, C3, M3 Closed:** `index < 32`, `checked_add`, UNC/`..`/non-`.gbank`/root-confinement checks + regression tests |
| `.gtrack` & `.mscore` trajectory parsers | `crates/glottis-core/src/{gtrack,synth,performance}.rs` | Security / Fault | Verified (Tool + Test) | `6670aca+fix` | **C4, M1 Closed:** `<= 3600 s` duration & `<= 0.1 s` hop caps, `hop_ms` validation, `!rms.is_finite()` guard + regression tests |
| CLI `--pipe-convert` raw `f32` PCM stdout contract | `crates/glottis-cli/src/main.rs` | Protocol / Fault | Verified (Tool + Test) | `6670aca+fix` | **C5 Closed:** All pre-dispatch `println!` sites (`resolve_profile`, `resolve_cloned_profile`, `apply_voice_algebra`, `run_gpu_fit`, `--save-profile`) gated on `!PipeConvert` + tested |
| Core DSP numeric finiteness, CFL stability & zero-alloc step | `crates/glottis-core/src/{tract,formant,formant_track,lf_glottis,lf_wavetable,aero,stream,director}.rs` | Fault / Real-Time | Verified (Tool + Test) | `5aff1b4+next` | 16-buffer `(ptr, capacity)` zero-reallocation invariance & `< 520 us` (`5.1-6.1x` RT) 128-sample WebAudio quantum budget verified in `stream.rs` + `WasmEngine` |
| CPU/GPU WGSL uniform layout & `< 1e-4` parity | `crates/glottis-gpu/src/{lib.rs,shaders/*.wgsl}`, `crates/glottis-core/src/tract.rs` | Determinism / ABI | Verified (Tool + Test) | `6670aca+fix` | 18/18 live `wgpu-backend` tests pass; 32 B `Params`, 64 B `FdtdParams`, 12 storage buffers, Helium CFL verified; CLI uses `run_steps` |
| WASM JS-ABI boundary & `web/index.html` bridge | `crates/glottis-wasm/src/lib.rs`, `web/index.html` | ABI / Real-Time | Verified (Tool + Test) | `6670aca+fix` | **C7, C8, A9 Closed:** `sample_rate` clamped `8k..=192k`, `render_chunk_binaural_into` reuses scratch, `VoiceProfile` export preserves manifold, `clear_facial_rig()` restores neutral F1, Voice DNA sync & mid-morph `rebuild_streaming` preserved; 22/22 tests + `wasm32` (`--features wasm-bindings`) green |
| Voiced-only HNM post-processor & `--post-wav`/`--post-stdin` CLI | `crates/glottis-core/src/post.rs`, `crates/glottis-cli/src/main.rs` | Security / Perf | Verified (Tool + Test) | `5aff1b4+next` | Dual-real 4096-pt FFT Wiener-Khinchin (`9.0x -> 81.8x` RT, `9.1x` speedup, differential scalar oracle `< 1e-5`); `resample` `1k..=768k` Hz & 1 h cap; `--post-stdin` 3600 s cap |
| ITU-R BS.1770 K-weighted LUFS & true-peak limiter | `crates/glottis-core/src/loudness.rs` | Fault / Real-Time | Verified (Tool + Test) | `6b95d21+merge` | Offline batch only (0-alloc streaming intact); deterministic; below-gate buffers sanitized/clamped to `[-1, 1]`, gain capped, stereo true-peak limiter converges in up to 8 passes + regression tests |
| CLI prosody extractor (`--extract-prosody --out-json`) | `crates/glottis-cli/src/prosody_extract.rs` | Security / Fault | Verified (Tool + Test) | `6b95d21+merge` | Uses verified `wav::read_wav`, `same_file` overwrite guard, rejects `sr < 100`/empty/non-finite, `f64` RMS accumulation, finite JSON output, deterministic, 0 `unsafe`/`Command` |
| Determinism firewall & zero-`unsafe` / zero-AI clean room | Workspace-wide (`crates/`) | Determinism / Policy | Verified (Audit + Retraction) | `6b95d21+merge` | 0 `unsafe`, 0 `HashMap`, 0 `SystemTime`, 0 AI crates, 0 external deps in `glottis-core` |

> Allowed statuses: `Pending` · `Verified (Tool + Test)` · `Verified (Audit + Retraction)` · `Accepted Risk` · `Open Finding`

## Accepted Risks (Do Not Re-Report Unless Assumptions Change)

| ID | Risk Summary | Rationale / Compensating Control | Approved By & Date |
| :--- | :--- | :--- | :--- |
| _None yet_ | — | — | — |

## Audit Sign-Off History

| Date | Commit | Scope | Deterministic Gate | Confirmed Blocker/High | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `2026-12-25` | `6670aca` (+WIP) | Full baseline (convergent, realtime/GPU/ABI, codec/determinism, architecture/mutation) | **FAIL** (`fmt`, `clippy` 46 warnings, 1 CLI test; `wasm32` target absent) | **0 Blocker / 5 High** (C1–C5) | **BLOCKED** |
| `2026-12-26` | `6670aca+fix` | Post-remediation convergence + P1/P2 ratchets | **PASS** (`fmt`, `clippy --all-targets -D warnings` + GPU features, `wasm32` default + `wasm-bindings`, 475 workspace + 11 GPU CLI + 18 live `wgpu` tests, release builds) | **0 Blocker / 0 High** (Convergence Delta = 0) | **PASS — Release-Ready** |
| `2026-12-26` | `6b95d21+merge` | Merge with `origin/main` (PRs #6–#10) + audit & hardening of `post.rs`, `loudness.rs`, `prosody_extract.rs` | **PASS** (full workspace `fmt`, `clippy`, `wasm32` + `wasm-bindings`, workspace + GPU + CLI tests, release build) | **0 Blocker / 0 High** (3 Medium + 2 Low fixed & tested) | **PASS — Release-Ready** |
