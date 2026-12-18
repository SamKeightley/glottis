# glottis

A native, safe Rust (`#![forbid(unsafe_code)]`) physical vocal-tract speech synthesizer and anatomical voice-cloning engine, with a zero-dependency CPU core and a `wgpu` compute backend.

## Philosophy

Instead of relying on large black-box neural networks, `glottis` models the **physics of human speech**:

1. **Linguistic & Prosody Engine (CPU):** Phonemes, syntactic phrasing, discourse-aware stress, breath scheduling, and speaking habits.
2. **Articulator Dynamics (CPU):** Critically damped spring-mass models for the jaw, tongue, lips, and velum—producing natural coarticulation (slurred vs. crisp speech) automatically.
3. **Self-Oscillating Vocal Folds (CPU/GPU):** Coupled two-mass (Ishizaka–Flanagan) glottal mechanics driven by lung pressure, so micro-jitter, shimmer, breathiness, falsetto, and vocal fry emerge from physics.
4. **Vocal-Tract Acoustics (CPU Reference + `wgpu` Compute):**
   - **1D Branched Kelly–Lochbaum Waveguide** (pharynx, oral cavity, nasal branch, soft-tissue wall losses, lip radiation).
   - **2D FDTD Acoustic Grid** (planned on `wgpu` for piriform fossa anti-resonances and cross-modes).
5. **Aeroacoustic Turbulence:** Reynolds-number-gated dipole noise at narrow constrictions for realistic fricatives (`s`, `sh`, `f`, `h`) and plosive bursts (`p`, `t`, `k`).

## Workspace Layout

| Crate | Purpose | External Dependencies |
| :--- | :--- | :--- |
| `crates/glottis-core` | Pure-Rust physical speech engine, speaker anatomy profiles, prosody, and WAV encoder | **None (0)** |
| `crates/glottis-gpu` | `wgpu` compute shaders (WGSL) for parallel waveguide & 2D FDTD simulation | `wgpu` |
| `crates/glottis-cli` | Command-line synthesizer & diagnostic WAV renderer | `glottis-core` (optional `glottis-gpu`) |

## Documentation

- [Technical Specification](docs/SPEC.md)
- [Implementation Plan & Roadmap](docs/PLAN.md)

## Quick Start

```bash
# Run unit tests on the workspace
cargo test --workspace

# Synthesize arbitrary text with director tags using a built-in speaker preset
cargo run -p glottis-cli -- \
  --profile narrator \
  --text "[breath] Hello world! [pause:200ms] [whisper] This is physical speech synthesis [/whisper] in [stress] Rust." \
  --out hello.wav

# Clone a voice from a reference WAV, refine it iteratively, save the profile, and speak new text
cargo run -p glottis-cli -- \
  --clone reference_voice.wav \
  --optimize-steps 16 \
  --save-profile cloned.glottis \
  --text "Hello world, how does this cloned voice sound?" \
  --out cloned.wav

# Speech-to-speech: preserve your own acting/timing while speaking through another anatomy
cargo run -p glottis-cli -- \
  --load-profile cloned.glottis \
  --convert my_recording.wav \
  --out converted.wav
```
