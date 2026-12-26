# `crates/phonate-gpu` — Local Agent Guide

> Optional `wgpu` 24 compute backend (`waveguide_1d.wgsl`, `fdtd_2d.wgsl`, GPU-batched voice fitter, multimodal 3D). Inherit root [`AGENTS.md`](../../AGENTS.md).

## Local Commands
- Check with GPU backend: `cargo check -p phonate-gpu --features wgpu-backend`
- Test with GPU backend: `cargo test -p phonate-gpu --features wgpu-backend` *(gracefully skips hardware tests if no adapter)*
- Lint with GPU backend: `cargo clippy -p phonate-gpu --features wgpu-backend --all-targets -- -D warnings`

## Non-Negotiable Invariants & Landmines
- **Feature-flag blind spot:** `wgpu-backend` is NOT enabled by default, so `cargo test --workspace` skips `pub mod backend` and all GPU tests. Always verify with `--features wgpu-backend`.
- **Manual WGSL uniform packing (no `unsafe`, no `bytemuck`):** Keep `GpuTractConfig::to_uniform_bytes()` (32 bytes, `src/lib.rs`) byte-identical to `struct Params` in `src/shaders/waveguide_1d.wgsl`, and `GpuFdtd2dConfig::to_uniform_bytes_dual()` (64 bytes, 16-byte aligned with `_pad`/`_pad2`) byte-identical to `struct FdtdParams` in `src/shaders/fdtd_2d.wgsl`.
- **Storage buffer limit:** `waveguide_1d.wgsl` binds 12 storage buffers (`@binding(1..=12)`). `request_headless_device()` must explicitly request `max_storage_buffers_per_shader_stage: 12` (default `wgpu` limit is 8).
- **CPU/GPU parity (`< 1e-4` RMS):** `gpu_waveguide_matches_cpu_reference` compares against `phonate_core::tract::VocalTract::step()`. The shader outputs raw `lip_wave * 0.85 + nostril_wave * 0.35`; host/tests apply `y[n] = x[n] - 0.92 * x[n-1]`.
- **2D FDTD CFL stability & VRAM chunking:** Preserve `dt <= dx / (c * sqrt(2))` (`0.45` safety factor in `GpuFdtd2dConfig::with_gas`, especially for Helium), keep `MAX_GPU_CHUNK_SIZE = 512` in `src/fitter.rs`, serialize GPU tests with `crate::acquire_gpu_test_lock()`, and keep `backend::block_on` on pure `std::task::Wake` + `thread::park()` (no async runtime crates or `unsafe`).
