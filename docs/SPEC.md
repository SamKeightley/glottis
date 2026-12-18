# `glottis` Technical Specification

## 1. Goals & Design Constraints

- **Safety:** `#![forbid(unsafe_code)]` across every crate in the workspace.
- **Zero-Dependency Core:** `glottis-core` depends solely on the Rust standard library (`std`). All DSP math, RNG, ODE/waveguide solvers, phoneme tables, and PCM/WAV I/O are implemented natively in safe Rust.
- **Portable GPU Acceleration:** `glottis-gpu` uses `wgpu` (WGSL compute shaders) to run across Vulkan, DirectX 12, Metal, and WebGPU without vendor lock-in.
- **Determinism:** Given the same `SpeakerProfile`, input script, and RNG seed, CPU and GPU backends produce reproducible waveforms within floating-point tolerance.
- **Real-Time Target:** Capable of synthesizing 44.1 kHz / 48 kHz audio faster than real time on a single CPU core (1D waveguide) and running 2D FDTD or batched speaker-anatomy optimization on GPU.

---

## 2. System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                         Stage 1: Text & Prosody                         │
│  Text / Phonemes ──▶ POS & Clause Phrasing ──▶ Discourse Stress Memory  │
│       ──▶ Breath Scheduler + Fujisaki F0 Curve + Klatt Durations        │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ Control Frames (200–1000 Hz)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      Stage 2: Articulator Physics                       │
│  Jaw, Tongue Body, Tongue Tip, Lips, Velum                              │
│  Critically damped 2nd-order spring-mass filters (coarticulation)       │
│       ──▶ Tract Cross-Sectional Area Function A(x, t)                   │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ Area Function + Subglottal Pressure
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   Stage 3: Two-Mass Vocal Fold Solver                   │
│  Ishizaka–Flanagan coupled 2-mass glottal oscillator                    │
│  Driven by lung pressure P_sub + muscle tension + 1/f micro-jitter      │
│       ──▶ Glottal Volume Velocity U_g(t) & Pitch-Synced Aspiration      │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ Glottal Flow + Area Function
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                 Stage 4: Vocal-Tract Acoustic Solver                    │
│  [CPU Reference] 1D Branched Kelly–Lochbaum Waveguide (44+ segments)    │
│  [GPU wgpu]      Parallel 1D Waveguide / 2D FDTD Acoustic Grid          │
│       + Reynolds-Number Aeroacoustic Turbulence (Fricatives/Plosives)   │
│       + Soft-Tissue Wall Losses + Lip/Nostril Radiation Impedance       │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ Radiated Pressure p_rad(t)
                                    ▼
                              PCM / WAV Output
```

---

## 3. Data Model: `SpeakerProfile`

A voice identity is defined entirely by **physical anatomy** and **motor habits** (roughly 25–30 scalar parameters), making speaker profiles human-readable, tiny, and optimizable against reference recordings.

### 3.1 Anatomical Parameters (`Anatomy`)
| Field | Units | Typical Range | Acoustic Effect |
| :--- | :--- | :--- | :--- |
| `tract_length_cm` | cm | 13.0 – 19.5 | Scales all formant frequencies inversely ($F_n \propto c / 4L$) |
| `pharynx_ratio` | ratio | 0.40 – 0.55 | Back-cavity vs. oral-cavity length balance (male vs. female timbre) |
| `nasal_length_cm` | cm | 10.0 – 13.5 | Nasal resonance frequencies & anti-formants |
| `fold_mass_scale` | ratio | 0.5 – 1.8 | Base vocal fold inertia & fundamental frequency range |
| `fold_stiffness_scale` | ratio | 0.5 – 2.0 | Vocal fold tension & register transition |
| `glottal_rest_area_cm2` | cm² | 0.005 – 0.06 | Resting glottal chink (breathiness vs. pressed voice) |
| `wall_damping` | 0..1 | 0.005 – 0.04 | Formant bandwidths (soft tissue absorption) |

### 3.2 Motor & Prosodic Habits (`SpeakingHabits`)
| Field | Units | Typical Range | Perceptual Effect |
| :--- | :--- | :--- | :--- |
| `base_f0_hz` | Hz | 75 – 280 | Speaker's habitual fundamental frequency |
| `f0_range_semitones` | st | 3.0 – 14.0 | Monotone vs. expressive pitch excursion |
| `speaking_rate` | ratio | 0.7 – 1.4 | Global phoneme duration multiplier |
| `articulator_stiffness` | Hz | 12.0 – 35.0 | Spring cutoff: low = slurred/relaxed, high = crisp/enunciated |
| `jitter_amount` | ratio | 0.002 – 0.02 | Natural $1/f$ micro-fluctuation on vocal-fold tension |
| `shimmer_amount` | ratio | 0.005 – 0.04 | Natural micro-fluctuation on subglottal pressure |
| `breathiness` | 0..1 | 0.02 – 0.40 | Glottal aspiration noise gain (pitch-synchronous) |
| `fry_tendency` | 0..1 | 0.0 – 0.5 | Sub-harmonic creak at phrase-final low lung pressure |

---

## 4. Physical Equations

### 4.1 Articulator Dynamics (Coarticulation)
Each articulatory degree of freedom $q_i(t)$ tracks its phoneme target $q_i^*(t)$ via a critically damped second-order system:

$$\ddot{q}_i + 2\omega_i \dot{q}_i + \omega_i^2 (q_i - q_i^*) = 0$$

where $\omega_i = 2\pi f_{c,i}$ is governed by `articulator_stiffness` (with anatomically weighted speeds: tongue tip fastest, jaw slowest).

### 4.2 Two-Mass Vocal Fold Model (Ishizaka–Flanagan)
Two vertically coupled masses $(m_1, m_2)$ per fold with displacements $(x_1, x_2)$, spring constants $(k_1, k_2)$, coupling stiffness $k_c$, and damping $(r_1, r_2)$:

$$m_1 \ddot{x}_1 + r_1 \dot{x}_1 + k_1 x_1 + k_c (x_1 - x_2) = F_{\text{aero},1}(P_{\text{sub}}, a_1, a_2)$$
$$m_2 \ddot{x}_2 + r_2 \dot{x}_2 + k_2 x_2 + k_c (x_2 - x_1) = F_{\text{aero},2}(P_{\text{sub}}, a_1, a_2)$$

Collision restoring forces engage smoothly when $a_i \le 0$. Glottal volume velocity $U_g(t)$ follows Bernoulli + viscous resistance through the minimum glottal area $a_{\min} = \max(0, \min(a_1, a_2))$.

### 4.3 1D Branched Kelly–Lochbaum Waveguide
The vocal tract is discretized into $N$ cylindrical tube segments of equal length $\Delta x = c / (2 f_s)$ (with $c = 35000\text{ cm/s}$ in warm moist air). At the junction between segment $i$ and $i+1$, the reflection coefficient is:

$$k_i = \frac{A_i - A_{i+1}}{A_i + A_{i+1}}$$

Forward ($f_i$) and backward ($b_i$) traveling pressure waves scatter at each step:

$$f_{i+1}' = (1 + k_i) f_i - k_i b_{i+1}$$
$$b_i' = k_i f_i + (1 - k_i) b_{i+1}$$

At the velopharyngeal port (3-way junction between pharynx, oral cavity, and nasal tract), standard multi-port admittance scattering conserves acoustic energy:

$$\alpha_p = \frac{2 A_p}{A_p + A_o + A_n}, \quad \alpha_o = \frac{2 A_o}{A_p + A_o + A_n}, \quad \alpha_n = \frac{2 A_n}{A_p + A_o + A_n}$$

### 4.4 Aeroacoustic Turbulence
At any tube segment $i$ with cross-sectional area $A_i$ and local volume velocity $U_i$, the Reynolds number is estimated as:

$$Re_i = \frac{|U_i|}{\nu \sqrt{\pi A_i}}$$

When $Re_i > Re_{\text{crit}}$, bandpass-filtered white noise scaled by $(Re_i^2 - Re_{\text{crit}}^2)$ is injected symmetrically as a dipole pressure source at junction $i$.

### 4.5 2D FDTD Acoustic Grid (GPU `wgpu` Phase)
On a staggered Yee grid $(p, u_x, u_y)$ with cell spacing $\Delta x \approx 0.2\text{ cm}$ and CFL-stable timestep $\Delta t \le \Delta x / (c\sqrt{2})$:

$$p^{n+1} = p^n - \rho c^2 \Delta t (\nabla \cdot \mathbf{u}^{n+1/2}) + S_{\text{glottis}} + S_{\text{turb}}$$
$$\mathbf{u}^{n+1/2} = \mathbf{u}^{n-1/2} - \frac{\Delta t}{\rho} \nabla p^n - \sigma_{\text{wall}} \mathbf{u}^{n-1/2}$$

Executed via ping-pong storage buffers in WGSL compute shaders with PML (Perfectly Matched Layer) absorbing boundaries outside the lips.

---

## 5. Verification & Quality Criteria

1. **Formant Accuracy:** Synthesized cardinal vowels (`/a/`, `/i/`, `/u/`, `/e/`, `/o/`) must match canonical Peterson–Barney formant frequencies ($F_1, F_2, F_3$) within $\pm 10\%$ for the default adult male/female anatomy presets.
2. **Numerical Stability:** Zero `NaN`/`Inf` outputs across extreme speaker profiles, plosive closures ($A_i \to 0$), and 10+ second continuous utterances.
3. **CPU/GPU Parity:** 1D waveguide WGSL shader output must match `glottis-core` CPU reference output to within $< 10^{-4}$ RMS error.
4. **Zero-Unsafe & Zero-Dep Core:** Verified via `#![forbid(unsafe_code)]` and empty `[dependencies]` in `crates/glottis-core/Cargo.toml`.
