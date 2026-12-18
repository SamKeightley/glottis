# glottis

A native, safe Rust (`#![forbid(unsafe_code)]`) physical vocal-tract speech synthesizer and anatomical voice-cloning engine, with a zero-dependency CPU core, a `wgpu` compute backend, and a zero-dependency interactive browser studio.

## Philosophy

Instead of relying on large black-box neural networks, `glottis` models the **physics of human speech**:

1. **Linguistic & Prosody Engine (CPU):** Phonemes, syntactic phrasing, discourse-aware stress, breath scheduling, and speaking habits.
2. **Articulator Dynamics (CPU):** Critically damped spring-mass models for the jaw, tongue, lips, and velum—producing natural coarticulation (slurred vs. crisp speech) automatically.
3. **Self-Oscillating Vocal Folds (CPU/GPU):** Coupled two-mass (Ishizaka–Flanagan) glottal mechanics driven by lung pressure, so micro-jitter, shimmer, breathiness, falsetto, and vocal fry emerge from physics.
4. **Vocal-Tract Acoustics (CPU Reference + `wgpu` Compute):**
   - **1D Branched Kelly–Lochbaum Waveguide** (pharynx, oral cavity, nasal branch, soft-tissue wall losses, lip radiation) with verified `< 1e-4` RMS CPU/GPU parity.
   - **2D FDTD Acoustic Grid** on `wgpu` for piriform fossa anti-resonances, cross-modes, and PML lip radiation.
5. **Aeroacoustic Turbulence:** Reynolds-number-gated dipole noise at narrow constrictions for realistic fricatives (`s`, `sh`, `f`, `h`) and plosive bursts (`p`, `t`, `k`).

## Workspace Layout

| Path | Purpose | External Dependencies |
| :--- | :--- | :--- |
| `crates/glottis-core` | Pure-Rust physical speech engine, speaker anatomy profiles, streaming synthesizer, prosody, and 16-bit/32-bit float WAV I/O | **None (0)** |
| `crates/glottis-gpu` | `wgpu` compute shaders (WGSL) for 1D branched waveguide, 2D FDTD simulation, and GPU-batched anatomical voice fitting | `wgpu` |
| `crates/glottis-cli` | Command-line synthesizer, voice cloner/converter, streamer, and benchmark runner | `glottis-core` (optional `glottis-gpu`) |
| `web/index.html` | Offline interactive 2D sagittal vocal-tract studio (WebAudio Kelly–Lochbaum + spring-mass articulators) | **None (0)** |

## Documentation

- [Technical Specification](docs/SPEC.md)
- [Implementation Plan & Roadmap](docs/PLAN.md)

## Quick Start

```bash
# Run unit & acoustic stability tests across the workspace
cargo test --workspace

# Synthesize arbitrary text with director tags using a built-in speaker preset
cargo run -p glottis-cli -- \
  --profile narrator \
  --text "[breath] Hello world! [pause:200ms] [whisper] This is physical speech synthesis [/whisper] in [stress] Rust." \
  --out hello.wav

# Export high-dynamic-range 32-bit IEEE float WAV
cargo run -p glottis-cli -- \
  --profile female \
  --text "Crystal clear thirty-two bit floating point audio." \
  --wav-f32 \
  --out hello_f32.wav

# Stream-synthesize with live mid-utterance speaker anatomy morphing (male -> female)
cargo run -p glottis-cli -- \
  --stream-morph \
  --text "My vocal tract smoothly transforms from one anatomy into another as I speak." \
  --out morphed_stream.wav

# Run synthesis throughput & real-time factor (RTF) benchmark
cargo run --release -p glottis-cli -- --benchmark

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

### GPU-Accelerated Modes (`--features gpu`)

Enable the `wgpu` compute backend in `glottis-cli` to run GPU-batched anatomical voice fitting or 2D FDTD sagittal vocal-tract acoustic simulation:

```bash
# GPU-batched anatomical voice fitting from a reference WAV
cargo run -p glottis-cli --features gpu -- \
  --clone reference_voice.wav \
  --gpu-fit \
  --text "Fitted on the GPU with parallel waveguide evaluation." \
  --out gpu_cloned.wav

# Render a vowel impulse/phonation through the 2D FDTD vocal-tract solver (with piriform fossa + PML)
cargo run -p glottis-cli --features gpu -- \
  --fdtd-2d \
  --out fdtd_2d.wav
```

### Interactive Browser Studio (`web/index.html`)

Open `web/index.html` directly in any modern browser (works completely offline over `file://` with zero external CDN dependencies):

- **Live 2D Sagittal Cross-Section:** Visualizes the glottis, piriform fossa, pharynx, oral cavity, branching nasal cavity, and lips with real-time animated acoustic wave pressure glow and an output oscilloscope.
- **Direct Manipulation & Presets:** Click or drag directly inside the vocal tract to shape the tongue, switch between `Neutral Male`, `Neutral Female`, and `Crisp Narrator` anatomies, or click `/a/`, `/e/`, `/i/`, `/o/`, `/u/`, `/m/` to glide articulators smoothly with critically damped spring physics.
- **Real-Time WebAudio Physics:** Runs a 1D branched Kelly–Lochbaum waveguide with glottal pulse excitation, pitch-synchronous aspiration, and soft limiting directly in the browser.
