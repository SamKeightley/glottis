//! Shared compact acoustic-frame and bank-speaker metadata types for the pure-DSP
//! WORLD-style spectral vocoder ([`crate::vocoder`]) and Multisyn variable-length
//! diphone/unit-selection engine ([`crate::diphone`]).

/// Number of Bark-warped spectral-envelope cepstral coefficients per 5 ms frame.
///
/// `40` Bark-cepstral coefficients preserve razor-sharp `F1–F5` formant peaks across both
/// `0..8 kHz` (`16 kHz` analysis) and fullband `0..16 kHz` (`32 kHz` studio analysis).
pub const MCEP_ORDER: usize = 40;

/// Number of frequency bands for D4C-style continuous aperiodicity
/// (`[0–1k, 1–2.5k, 2.5–4.5k, 4.5–8k, 8–16k Hz]`).
///
/// At `16 kHz` analysis rate (`8 kHz` Nyquist), band 4 mirrors band 3 cleanly; at `32 kHz`
/// fullband studio analysis (`16 kHz` Nyquist), band 4 captures real measured `8–16 kHz` air.
pub const AP_BANDS: usize = 5;

/// Classic narrowband/wideband analysis sample rate in Hz (`8 kHz` Nyquist, `512`-pt FFT).
pub const ANALYSIS_SR_HZ: u32 = 16_000;

/// Fullband studio analysis sample rate in Hz (`16 kHz` Nyquist, `1024`-pt FFT, `31.25 Hz`/bin).
pub const FULLBAND_ANALYSIS_SR_HZ: u32 = 32_000;

/// Canonical analysis hop duration in seconds (`5.0 ms`).
pub const FRAME_HOP_S: f32 = 0.005;

/// Canonical analysis hop size in samples at `16 kHz` (`5.0 ms`).
pub const FRAME_HOP_SAMPLES_16K: usize = 80;

/// Canonical analysis hop size in samples at `32 kHz` (`5.0 ms`).
pub const FRAME_HOP_SAMPLES_32K: usize = 160;

/// Compact 5 ms physical acoustic frame decomposed via `CheapTrick` + D4C analysis.
///
/// Unconditionally stable under linear interpolation, time-scaling, and non-uniform
/// Fant VTLN vocal-tract frequency warping across both `16 kHz` and fullband `32 kHz` banks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcousticFrame {
    /// 40 Bark-warped log-magnitude spectral envelope cepstral coefficients (`ln`-power domain).
    pub mcep: [f32; MCEP_ORDER],
    /// 5-band continuous aperiodicity in `0.0..=1.0` (`[0–1k, 1–2.5k, 2.5–4.5k, 4.5–8k, 8–16k Hz]`).
    pub ap: [f32; AP_BANDS],
    /// Fundamental frequency in Hz (`0.0` when unvoiced or silent).
    pub f0_hz: f32,
    /// Natural log of frame RMS energy (`ln(rms.max(1e-6))`), typically `-13.8..=0.0`.
    pub log_energy: f32,
    /// Voiced probability / flag (`true` for periodic voiced speech, `false` for unvoiced/silence).
    pub voiced: bool,
    /// Dynamic per-frame prosodic spectral tilt offset in dB at 3 kHz (`0.0` = neutral,
    /// positive = brighter nuclear focus, negative = warmer phrase-final relaxation).
    pub tilt_db: f32,
}

impl Default for AcousticFrame {
    fn default() -> Self {
        Self {
            mcep: [0.0; MCEP_ORDER],
            ap: [1.0; AP_BANDS],
            f0_hz: 0.0,
            log_energy: -13.8,
            voiced: false,
            tilt_db: 0.0,
        }
    }
}

impl AcousticFrame {
    /// Linearly interpolates two acoustic frames cleanly in Bark-cepstral, log-energy, tilt,
    /// and log-`F0` space (preserving voicing cleanly across voiced/unvoiced boundaries).
    #[must_use]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let w = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let inv = 1.0 - w;
        let mcep = std::array::from_fn(|k| self.mcep[k] * inv + other.mcep[k] * w);
        let ap = std::array::from_fn(|b| (self.ap[b] * inv + other.ap[b] * w).clamp(0.0, 1.0));
        let log_energy = self.log_energy * inv + other.log_energy * w;
        let tilt_db = self.tilt_db * inv + other.tilt_db * w;
        let (voiced, f0_hz) = match (
            self.voiced && self.f0_hz > 35.0,
            other.voiced && other.f0_hz > 35.0,
        ) {
            (true, true) => {
                let lf = self.f0_hz.ln() * inv + other.f0_hz.ln() * w;
                (true, lf.exp())
            }
            (true, false) => (w < 0.5, if w < 0.5 { self.f0_hz } else { 0.0 }),
            (false, true) => (w >= 0.5, if w >= 0.5 { other.f0_hz } else { 0.0 }),
            (false, false) => (false, 0.0),
        };
        Self {
            mcep,
            ap,
            f0_hz,
            log_energy,
            voiced,
            tilt_db,
        }
    }
}

/// Physical reference metadata of the recorded human speaker stored in a `.gbank` diphone bank.
///
/// Used by non-uniform Fant VTLN warping to transform the recorded speaker's vocal-tract
/// spectral envelopes onto any target [`crate::profile::SpeakerProfile`].
#[derive(Debug, Clone, PartialEq)]
pub struct BankSpeakerMeta {
    /// Human-readable identifier of the source corpus speaker (e.g., `"libritts-r-6313"`, `"cmu-us-slt"`).
    pub name: String,
    /// `true` for adult female source acoustics, `false` for adult male.
    pub is_female: bool,
    /// Median voiced fundamental frequency of the source speaker in Hz.
    pub base_f0_hz: f32,
    /// Effective vocal-tract length of the source speaker in cm (`~14.8 cm` F, `~17.4 cm` M).
    pub tract_length_cm: f32,
    /// Analysis sample rate in Hz (`16_000` for wideband or `32_000` for fullband studio `0..16 kHz`).
    pub sample_rate: u32,
    /// Long-term average voiced Bark-cepstrum of the source speaker (used for spectral tilt anchoring).
    pub mean_mcep: [f32; MCEP_ORDER],
}

impl Default for BankSpeakerMeta {
    fn default() -> Self {
        Self {
            name: String::from("default-speaker"),
            is_female: false,
            base_f0_hz: 110.0,
            tract_length_cm: 17.4,
            sample_rate: ANALYSIS_SR_HZ,
            mean_mcep: [0.0; MCEP_ORDER],
        }
    }
}
