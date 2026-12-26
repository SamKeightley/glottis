# Phonate

> Native safe-Rust physical vocal-tract speech synthesizer, pure-DSP unit-selection/vocoder engine, anatomical voice cloner, `wgpu` compute backend, and offline browser studio.

- **Stack:** Rust 2024 workspace (`phonate-core` 0 deps, `phonate-gpu` optional `wgpu 24`, `phonate-wasm` optional `wasm-bindgen`, `phonate-cli` binary `phonate`), WGSL compute shaders, zero-dep offline HTML/JS/WebAudio (`web/index.html`).
- **Single Source of Truth:** This file and `.agents/` govern all coding agents. Check `.agents/handoff.md` (if present) and local shards ([`crates/phonate-core/AGENTS.md`](./crates/phonate-core/AGENTS.md), [`crates/phonate-gpu/AGENTS.md`](./crates/phonate-gpu/AGENTS.md), [`web/AGENTS.md`](./web/AGENTS.md)) before editing those subdirectories.

## Commands

| Task | Command |
| :--- | :--- |
| Install | `rustup target add wasm32-unknown-unknown` *(only needed for WASM check; core has 0 deps)* |
| Dev | `cargo run -p phonate-cli -- --profile narrator --text "Hello." --out hello.wav` *(or open `web/index.html` over `file://`)* |
| Single Test | `cargo test -p phonate-core rng::tests::rng_is_deterministic_and_bounded -- --nocapture` |
| Affected / Package Test | `cargo test -p <crate>` *(add `--features wgpu-backend` for `phonate-gpu`, `--features gpu` for `phonate-cli`)* |
| Full Test | `cargo test --workspace` |
| Lint / Format | `cargo clippy --workspace --all-targets -- -D warnings && cargo fmt --all -- --check` |
| Multi-Target Check | `cargo check -p phonate-gpu --features wgpu-backend && cargo check -p phonate-cli --features gpu && cargo check -p phonate-wasm --target wasm32-unknown-unknown --features wasm-bindings` |
| Build | `cargo build --workspace --release` |

## Boundaries

| Policy | Scope |
| :--- | :--- |
| **Do freely** | Read code, trace callers/graphs, run local tests/linters/builds, make focused edits on a feature branch. |
| **Ask first** | Add/upgrade dependencies (especially never into `phonate-core`), alter public APIs or binary formats (`.pbank`/`.pwav`/`.ptrack`/`.phonate` + legacy `.gbank`/`.gwav`/`.gtrack`/`.glottis`), rename/delete shared modules, change CI/infra, merge PRs, or do broad refactors. |
| **Never do** | Push directly to `main`, pass `--no-verify`, force-push shared branches, commit secrets/binaries, run unapproved destructive resets (`reset --hard`), weaken checks/characterization tests, introduce `unsafe` or AI/ML dependencies, imitate quarantined legacy code, or guess past 2 failed bug hypotheses. |

## Task-Tier Routing

| Tier | Scope | Required Rigor |
| :--- | :--- | :--- |
| **Tier 1** | Localized fix / 1–2 files | Edit directly, run single test + lint, atomic commit, report concisely. No ceremony. |
| **Tier 2** | Multi-file feature or refactor | Brief plan + blast-radius check (`plan-and-verify` / `safe-refactor`), affected suite, `sync-docs` if public surface changed, fresh-context diff review, Draft PR. |
| **Tier 3** | Binary format, shader/ABI parity, infra, architecture | Explicit approval upfront, full suite + GPU/WASM checks, `sync-docs`, fresh-context verifier, Draft PR, log ADR (`record-decision`). |

## Canonical Examples vs. Legacy Quarantine

| Pattern | Canonical Reference (Mirror This) |
| :--- | :--- |
| First-principles DSP physics (units, zero-alloc step, tests) | [`crates/phonate-core/src/aero.rs`](./crates/phonate-core/src/aero.rs) |
| Compact data model, clamps, & physical invariant tests | [`crates/phonate-core/src/vowel_table.rs`](./crates/phonate-core/src/vowel_table.rs) |
| Safe feature-gated cross-crate ABI boundary (`WasmEngine`) | [`crates/phonate-wasm/src/lib.rs`](./crates/phonate-wasm/src/lib.rs) |

- **Legacy Quarantine (Do Not Imitate):** Flow-only `GlottalWavetable` (`has_derivative == false` in `lf_wavetable.rs` → use QCP derivative wavetables / `GlottalManifold`); `.gbank` v1 & per-unit `DiphoneUnit::frames` (`diphone.rs` → use v2 shared `frame_pool`); 2.0 ms `.ptrack`/`.gtrack` hop (`ptrack.rs` → use `0.0005` s); bare `SpeakerProfile` file I/O (`profile.rs` → use `VoiceProfile`); `GpuFdtd2dEngine::synthesize_steps` alias (`phonate-gpu` → use `run_steps`).

## Known Landmines & Non-Obvious Rules

- **Clean-room & CI invariants:** `phonate-core` stays at 0 external deps (`std` only); workspace forbids `unsafe_code`; strictly 0% AI/neural models; CI fails on any `missing_docs` or `clippy::pedantic` warning (`-D warnings`); `rustfmt.toml` enforces LF (`newline_style = "Unix"`—avoid Windows CRLF).
- **Optional-feature blind spots:** `cargo test --workspace` skips `phonate-gpu`'s `wgpu-backend`, `phonate-cli`'s `gpu` paths, and `phonate-wasm`'s `wasm-bindings` JS ABI validation. Always run the **Multi-Target Check** above when touching those crates.
- **Cross-boundary & dual-format contracts:** `VocalTract::step()` must maintain `< 1e-4` RMS parity with `waveguide_1d.wgsl` (add enhanced acoustics only in `step_audio_coupled()`); `web/index.html` calls `WasmEngine` methods by exact `snake_case` name inside silent `try/catch` blocks; `phonate --pipe-convert` and `--post-stdin --post-stdout` stream raw little-endian `f32` PCM on stdout—never print logs to stdout in pipe mode; preserve legacy `GLOT*`/`.gbank`/`.gwav`/`.gtrack`/`.glottis` read compatibility ([ADR 0001](./docs/decisions/0001-rename-to-phonate-with-legacy-format-compat.md)).
- **Speaker isolation & stale docs:** `--load-profile` must never auto-discover generic `banks/studio_*` (only its own `unit_bank=` / embedded bank). `docs/SPEC.md` and `docs/PLAN.md` predate the Phonate rename and current defaults—consult [`docs/architecture.md`](./docs/architecture.md) and code.

## On-Demand Context Hub

- **Rules & Skills Catalog:** [`.agents/INDEX.md`](./.agents/INDEX.md) *(skills under `.agents/skills/` are auto-discovered natively; read `INDEX.md` for all installed core, stack, and domain packs)*
- **Project Docs:** [`docs/architecture.md`](./docs/architecture.md) · [`docs/assurance-ledger.md`](./docs/assurance-ledger.md) · [`docs/decisions/`](./docs/decisions/0001-rename-to-phonate-with-legacy-format-compat.md) · [`.github/pull_request_template.md`](./.github/pull_request_template.md)
