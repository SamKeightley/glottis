# XOVOX

A native, safe Rust (`#![forbid(unsafe_code)]`) physical vocal-tract speech synthesizer, pure-DSP unit-selection/vocoder engine, and anatomical voice-cloning engine (*"**X**OVOX **O**rchestrates **VOX**"*), with a zero-dependency CPU core, a `wgpu` compute backend, and a zero-dependency interactive browser studio.

## Philosophy

Designed both for standalone synthesis and for cybernetic orchestration alongside neural language or audio models, `XOVOX` models the **physics of human speech** in deterministic Rust:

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
| `crates/xovox-core` | Pure-Rust physical speech engine, 2× oversampled waveguide, `.xvx` speaker anatomy profiles, Multisyn/PSOLA unit selection, streaming synth/converter, prosody, and 16/24/32-bit WAV I/O | **None (0)** |
| `crates/xovox-gpu` | `wgpu` compute shaders (WGSL) for 1D branched waveguide, 2D FDTD simulation, and GPU-batched anatomical voice fitting | `wgpu` (optional) |
| `crates/xovox-wasm` | WebAssembly (`wasm32-unknown-unknown`) safe Rust wrapper exposing `WasmEngine` | `xovox-core` (optional `wasm-bindgen`) |
| `crates/xovox-cli` | Command-line `xovox` synthesizer, voice cloner/converter, real-time PCM pipe streamer, and benchmark runner | `xovox-core` (optional `xovox-gpu`) |
| `web/index.html` | Offline interactive 2D sagittal vocal-tract studio (live mic, WAV cloning, TTS, WebAudio Kelly–Lochbaum) | **None (0)** |

## Documentation

- [Architecture Overview](docs/architecture.md)
- [Assurance Ledger](docs/assurance-ledger.md)
- [Architecture Decision Records](docs/decisions/0002-rename-to-xovox-with-xvx-format-compat.md)
- [Historical Technical Specification](docs/SPEC.md)
- [Historical Implementation Plan & Roadmap](docs/PLAN.md)

## Quick Start

```bash
# Run unit & acoustic stability tests across the workspace
cargo test --workspace

# Synthesize arbitrary text with director tags using a built-in speaker preset
cargo run -p xovox-cli -- \
  --profile narrator \
  --text "[breath] Hello world! [pause:200ms] [whisper] This is physical speech synthesis [/whisper] in [stress] Rust." \
  --out hello.wav

# Export high-dynamic-range 32-bit IEEE float WAV
cargo run -p xovox-cli -- \
  --profile female \
  --text "Crystal clear thirty-two bit floating point audio." \
  --wav-f32 \
  --out hello_f32.wav

# Stream-synthesize with live mid-utterance speaker anatomy morphing (male -> female)
cargo run -p xovox-cli -- \
  --profile male \
  --stream-morph female \
  --out morphed_stream.wav

# Real-time streaming voice conversion via raw little-endian f32 mono PCM pipe (44.1 kHz)
# (works with ffmpeg, sox, or any live microphone capture piped into stdin)
cargo run --release -p xovox-cli -- \
  --profile female \
  --pipe-convert < mic_in.f32 > voice_out.f32

# Run synthesis throughput & real-time factor (RTF) benchmark
cargo run --release -p xovox-cli -- --benchmark

# Deterministic pure-DSP Multisyn v2 .xbank voice banks from studio corpora:
# - Fullband 24-48 kHz corpora (e.g. LibriTTS-R with wav/ + lab/*.TextGrid) auto-select native 32->48 kHz
#   fullband (0-16 kHz) analysis and full-corpus variable-length contiguous unit selection (`max_variants=0`)
cargo run --release -p xovox-cli -- \
  --build-bank /path/to/libritts_r/7976 banks/studio_female_fullband.xbank \
  --bank-name libritts-r-7976 --bank-female --bank-tract-cm 14.8
cargo run --release -p xovox-cli -- \
  --build-bank /path/to/libritts_r/251 banks/studio_male_fullband.xbank \
  --bank-name libritts-r-251 --bank-tract-cm 17.4

# Or align ANY unaligned studio corpus (wav/ + txt/) with zero external tools via the built-in
# pure-Rust Viterbi forced aligner (`--align-from <boot.xbank>`):
cargo run --release -p xovox-cli -- \
  --build-bank /path/to/my_studio_voice banks/my_voice.xbank \
  --bank-name my-voice --align-from banks/studio_female_fullband.xbank

# Public-domain 16 kHz CMU Arctic corpora (wav/ + lab/*.lab) are also supported natively:
cargo run --release -p xovox-cli -- \
  --build-bank /path/to/cmu_arctic/slt banks/us_female_slt.xbank \
  --bank-name cmu-us-slt --bank-female --bank-tract-cm 14.8
cargo run --release -p xovox-cli -- \
  --build-bank /path/to/cmu_arctic/rms banks/us_male_rms.xbank \
  --bank-name cmu-us-rms --bank-tract-cm 17.4

# Auto-discovery prefers fullband studio banks (`banks/studio_{female,male}_fullband.xbank`) over
# 16 kHz CMU Arctic banks (override with `--engine diphone`, `--engine parametric`, or `--bank <path.xbank>`)
cargo run --release -p xovox-cli -- \
  --profile elena --sample-rate 48000 \
  --text "Good morning. Listen closely to the quiet wind moving through the blue valley." \
  --out elena_natural.wav

# Transparent pure-DSP WORLD vocoder copy-synthesis (or physical VTLN conversion with --profile/--gas)
cargo run --release -p xovox-cli -- \
  --copy-synth reference_voice.wav --sample-rate 48000 --out copy_synth.wav

# Extract a reference performance's timing, pitch, energy, pauses, and estimated delivery
cargo run --release -p xovox-cli -- \
  --extract-prosody original_ukrainian.wav --out-json prosody.json

# Apply the Ukrainian Zone articulatory setting to English synthesis
cargo run -p xovox-cli -- \
  --accent ukrainian-zone --text "Stay close." --out zone.wav

# Clone a voice from a reference WAV (optionally passing `--source-lang en|uk|auto` for vowel bucketing),
# refine it iteratively, save the `.xvx` profile, and speak new text
cargo run -p xovox-cli -- \
  --clone reference_voice.wav \
  --source-lang auto \
  --optimize-steps 16 \
  --save-profile cloned.xvx \
  --text "Hello world, how does this cloned voice sound?" \
  --out cloned.wav

# Speech-to-speech: preserve your own acting/timing while speaking through another anatomy
cargo run -p xovox-cli -- \
  --load-profile cloned.xvx \
  --convert my_recording.wav \
  --out converted.wav
```

Prosody extraction downmixes WAV input to mono. It uses 10 ms RMS windows and a
peak-relative silence threshold; `active_speech_s` excludes all detected silent
windows, while `pauses_s` includes only internal silent runs of at least 120 ms.
Contours cover the entire recording in consecutive 100 ms bins (including a
partial final bin). Pitch is in semitones relative to the utterance's median
voiced F0; unvoiced bins and unavailable pitch statistics are `null`. Energy is
in dB relative to the median active 10 ms RMS, with a -80 dB floor. A fully
silent clip reports its entire duration as leading silence. Delivery and effort
are rough heuristics based on recording level and voicing, not calibrated vocal
effort: microphone gain, noise, and mastering can change the estimates.

### GPU-Accelerated Modes (`--features gpu`)

Enable the `wgpu` compute backend in `xovox-cli` to run GPU-batched anatomical voice fitting or 2D FDTD sagittal vocal-tract acoustic simulation:

```bash
# GPU-batched anatomical voice fitting from a reference WAV
cargo run -p xovox-cli --features gpu -- \
  --clone reference_voice.wav \
  --gpu-fit \
  --text "Fitted on the GPU with parallel waveguide evaluation." \
  --out gpu_cloned.wav

# Render a vowel impulse/phonation through the 2D FDTD vocal-tract solver (with piriform fossa + PML)
cargo run -p xovox-cli --features gpu -- \
  --fdtd-2d \
  --out fdtd_2d.wav
```

### Interactive Browser Studio (`web/index.html`)

Open `web/index.html` directly in any modern browser (works completely offline over `file://` with zero external CDN dependencies):

- **Live 2D Sagittal Cross-Section:** Visualizes the glottis, piriform fossa, pharynx, oral cavity, branching nasal cavity, and lips with real-time animated acoustic wave pressure glow and an output oscilloscope.
- **Direct Manipulation & Presets:** Click or drag directly inside the vocal tract to shape the tongue, switch between `Neutral Male`, `Neutral Female`, and `Crisp Narrator` anatomies, or click `/a/`, `/e/`, `/i/`, `/o/`, `/u/`, `/m/` to glide articulators smoothly with critically damped spring physics.
- **Live Microphone Voice-to-Voice (`Live Mic`):** Captures mic input via WebAudio, runs real-time YIN pitch + RMS + LPC formant tracking, and drives the physical waveguide live with the active or cloned anatomy.
- **Browser WAV Voice Cloner & Text-to-Speech:** Load any local `.wav` file to automatically clone its pitch, tract length, breathiness, and wall damping, then type sentences (with `[pause]` and `[whisper]`) into the inline `Speak Text` box.
- **Real-Time WebAudio Physics:** Runs a 2× oversampled 1D branched Kelly–Lochbaum waveguide (`44` segments = 17.5 cm, `500/1500/2510 Hz` uniform-tube resonances) with glottal pulse excitation, pitch-synchronous aspiration, and soft limiting directly in the browser.
