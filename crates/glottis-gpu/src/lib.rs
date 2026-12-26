//! Portable GPU compute backend for `glottis` built on `wgpu` (WGSL).
//!
//! This crate exposes:
//! - [`WAVEGUIDE_1D_WGSL`]: WGSL compute shader implementing parallel 1D branched Kelly–Lochbaum
//!   vocal-tract scattering (pharynx + oral + 3-port velopharyngeal nasal branch) across batched voices.
//! - [`FDTD_2D_WGSL`]: WGSL compute shader implementing a 2D staggered Yee FDTD acoustic solver
//!   with smooth PML/wall absorption and lip microphone tapping.
//! - [`GpuTractConfig`] and [`GpuFdtd2dConfig`] (aliased as [`Fdtd2dConfig`]): Host-side dispatch
//!   parameters shared between CPU staging and WGSL uniform buffers, including atmospheric gas
//!   physics and dual-source syrinx excitation.
//! - [`build_sagittal_mask`] and [`build_anatomical_sagittal_mask`]: Procedural 2D vocal-tract
//!   geometry builders with piriform fossa side-branch recess, dental incisor diffraction baffle,
//!   cheek-pouch cavities, giant scaling, and open PML radiation region beyond the lips.
//! - [`FdtdTrackRenderConfig`] and [`render_track_fdtd_2d`]: Real-time 2D sagittal + transverse
//!   staggered Yee FDTD speech renderer driven directly from a [`glottis_core::GlottisTrack`]
//!   with live vocal-tract aperture updates, glottal + oral constriction turbulence excitation,
//!   and automatic `wgpu` GPU execution with seamless pure-Rust CPU fallback.
//! - [`multimodal`] (re-exported as [`Multimodal3dSolver`] and [`MultimodalConfig`]): Blandin et
//!   al. (2022) 3-mode 3D cross-mode vocal-tract waveguide solver and exact 3×3 frequency-domain
//!   multimodal scattering-matrix transfer evaluator.
//! - When compiled with `--features wgpu-backend`, provides `wgpu` device/pipeline/buffer setup in
//!   [`backend`].

#![forbid(unsafe_code)]

pub mod fitter;
pub mod multimodal;

pub use multimodal::{Multimodal3dSolver, MultimodalConfig};

use core::f32::consts::{PI, SQRT_2, TAU};

use glottis_core::area_tables::resample_mri_area_with_anatomy;
use glottis_core::formant::FormantFrame;
use glottis_core::glottis::{GlottalControl, GlottalVoiceQuality};
use glottis_core::prosody::Phoneme;
use glottis_core::rng::Rng;
use glottis_core::tract::DEFAULT_TRACT_SEGMENTS;
use glottis_core::{
    ArticulatorySetting, BiometricState, GasMedium, GlottisTrack, LfGlottis, SpatialConfig,
    SpeakerProfile, SynthConfig, Synthesizer, TrackFrame,
};

/// WGSL compute shader source for batched 1D branched Kelly–Lochbaum vocal-tract scattering.
pub const WAVEGUIDE_1D_WGSL: &str = include_str!("shaders/waveguide_1d.wgsl");

/// WGSL compute shader source for the 2D staggered Yee FDTD acoustic vocal-tract solver.
pub const FDTD_2D_WGSL: &str = include_str!("shaders/fdtd_2d.wgsl");

/// Parameters controlling a GPU 1D branched vocal-tract waveguide compute dispatch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuTractConfig {
    /// Number of parallel vocal-tract voices simulated in a single dispatch.
    pub batch_size: u32,
    /// Number of cylindrical segments per main vocal tract (pharynx + oral).
    pub tract_segments: u32,
    /// Number of cylindrical segments per branching nasal cavity.
    pub nasal_segments: u32,
    /// Segment index where the 3-port velopharyngeal junction couples the nasal branch.
    pub velum_index: u32,
    /// Soft-tissue damping factor `(1.0 - wall_damping)`.
    pub wall_retention: f32,
    /// Open-end lip reflection coefficient (typically `-0.82`).
    pub lip_reflection: f32,
    /// Open-end nostril reflection coefficient (typically `-0.85`).
    pub nostril_reflection: f32,
    /// Velopharyngeal port opening factor in `[0.0, 1.0]`.
    pub velum_open: f32,
}

impl Default for GpuTractConfig {
    fn default() -> Self {
        let tract_segments = glottis_core::tract::DEFAULT_TRACT_SEGMENTS as u32;
        let nasal_segments = glottis_core::tract::DEFAULT_NASAL_SEGMENTS as u32;
        Self {
            batch_size: 64,
            tract_segments,
            nasal_segments,
            velum_index: (tract_segments * 45) / 100,
            wall_retention: 0.988,
            lip_reflection: -0.82,
            nostril_reflection: -0.85,
            velum_open: 0.0,
        }
    }
}

impl GpuTractConfig {
    /// Serializes this configuration into the 32-byte WGSL uniform layout for `waveguide_1d.wgsl`.
    #[must_use]
    pub fn to_uniform_bytes(&self) -> [u8; 32] {
        let mut bytes = [0_u8; 32];
        bytes[0..4].copy_from_slice(&self.batch_size.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.tract_segments.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.nasal_segments.to_le_bytes());
        bytes[12..16].copy_from_slice(&self.velum_index.to_le_bytes());
        bytes[16..20].copy_from_slice(&self.wall_retention.to_le_bytes());
        bytes[20..24].copy_from_slice(&self.lip_reflection.to_le_bytes());
        bytes[24..28].copy_from_slice(&self.nostril_reflection.to_le_bytes());
        bytes[28..32].copy_from_slice(&self.velum_open.to_le_bytes());
        bytes
    }
}

/// Parameters controlling a GPU 2D staggered Yee FDTD acoustic compute dispatch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuFdtd2dConfig {
    /// Horizontal grid resolution (cells from glottis through lips to outer PML).
    pub width: u32,
    /// Vertical sagittal grid resolution (cells).
    pub height: u32,
    /// Spatial cell spacing in meters (e.g., `0.002` m = 2 mm).
    pub dx: f32,
    /// Time step in seconds (must satisfy the 2D CFL condition `dt <= dx / (c * sqrt(2))`).
    pub dt: f32,
    /// Speed of sound in m/s (synchronized with `gas_sound_speed_cm_s` by [`Self::for_gas`]).
    pub sound_speed: f32,
    /// Gas density in kg/m³ (synchronized with `gas_density_g_cm3` by [`Self::for_gas`]).
    pub air_density: f32,
    /// Speed of sound of the vocal-tract gas medium in cm/s (default `35_000.0` warm air).
    pub gas_sound_speed_cm_s: f32,
    /// Density of the vocal-tract gas medium in g/cm³ (default `0.001_14` warm air).
    pub gas_density_g_cm3: f32,
    /// X grid coordinate of the glottal pressure source.
    pub glottis_x: u32,
    /// Y grid coordinate of the glottal pressure source.
    pub glottis_y: u32,
    /// X grid coordinate of the secondary acoustic source (avian syrinx or turbulence).
    pub syrinx_x: u32,
    /// Y grid coordinate of the secondary acoustic source (avian syrinx or turbulence).
    pub syrinx_y: u32,
    /// X grid coordinate of the lip/radiation microphone tap.
    pub lip_x: u32,
    /// Y grid coordinate of the lip/radiation microphone tap.
    pub lip_y: u32,
}

/// Type alias for [`GpuFdtd2dConfig`].
pub type Fdtd2dConfig = GpuFdtd2dConfig;

impl Default for GpuFdtd2dConfig {
    fn default() -> Self {
        let width = 128_u32;
        let height = 64_u32;
        let dx = 0.002_f32;
        let gas_sound_speed_cm_s = 35_000.0_f32;
        let gas_density_g_cm3 = 0.001_14_f32;
        let sound_speed = gas_sound_speed_cm_s * 0.01;
        let air_density = gas_density_g_cm3 * 1_000.0;
        let dt = (0.45 * dx) / (sound_speed * SQRT_2);
        Self {
            width,
            height,
            dx,
            dt,
            sound_speed,
            air_density,
            gas_sound_speed_cm_s,
            gas_density_g_cm3,
            glottis_x: 8,
            glottis_y: height / 2,
            syrinx_x: 10,
            syrinx_y: (height / 2).saturating_add(2),
            lip_x: (width * 72) / 100,
            lip_y: height / 2,
        }
    }
}

impl GpuFdtd2dConfig {
    /// Constructs a 2D FDTD configuration for the specified atmospheric [`GasMedium`],
    /// automatically computing a CFL-stable time step `dt = 0.45 * dx / (c * sqrt(2))`.
    #[must_use]
    pub fn for_gas(gas: GasMedium) -> Self {
        Self::default().with_gas(gas)
    }

    /// Returns a copy of this configuration updated for `gas` with a recomputed CFL-stable
    /// time step `dt = 0.45 * dx / (c * sqrt(2))`.
    #[must_use]
    pub fn with_gas(mut self, gas: GasMedium) -> Self {
        let (gas_speed_cm_s, rho_g_cm3) = gas.physical_constants();
        let speed_m_s = (gas_speed_cm_s * 0.01).clamp(10.0, 5_000.0);
        let rho_kg_m3 = (rho_g_cm3 * 1_000.0).clamp(0.01, 50.0);
        self.gas_sound_speed_cm_s = gas_speed_cm_s;
        self.gas_density_g_cm3 = rho_g_cm3;
        self.sound_speed = speed_m_s;
        self.air_density = rho_kg_m3;
        self.dt = (0.45 * self.dx.max(1e-6)) / (speed_m_s * SQRT_2);
        self
    }

    /// Returns the 2D Courant–Friedrichs–Lewy stability ratio `c * dt * sqrt(2) / dx`.
    /// Values `<= 1.0` are stable for the 2D staggered Yee scheme.
    #[must_use]
    pub fn cfl_number(&self) -> f32 {
        let c_m_s = (self.gas_sound_speed_cm_s * 0.01).clamp(10.0, 5_000.0);
        (c_m_s * self.dt * SQRT_2) / self.dx.max(1e-6)
    }

    /// Returns the pressure update coefficient `rho * c^2 * dt / dx` used in `step_pressure`,
    /// derived from [`Self::gas_sound_speed_cm_s`] and [`Self::gas_density_g_cm3`].
    #[must_use]
    pub fn c2_dt_over_dx(&self) -> f32 {
        let c_m_s = (self.gas_sound_speed_cm_s * 0.01).clamp(10.0, 5_000.0);
        let rho_kg_m3 = (self.gas_density_g_cm3 * 1_000.0).clamp(0.01, 50.0);
        rho_kg_m3 * c_m_s * c_m_s * self.dt / self.dx.max(1e-6)
    }

    /// Returns the velocity update coefficient `dt / (rho * dx)` used in `step_velocity`,
    /// derived from [`Self::gas_density_g_cm3`].
    #[must_use]
    pub fn dt_over_rho_dx(&self) -> f32 {
        let rho_kg_m3 = (self.gas_density_g_cm3 * 1_000.0).clamp(0.01, 50.0);
        self.dt / (rho_kg_m3 * self.dx).max(1e-6)
    }

    /// Serializes this configuration and the current `glottis_excitation` sample into the
    /// 64-byte WGSL uniform layout for `fdtd_2d.wgsl` (with secondary syrinx excitation `0.0`).
    #[must_use]
    pub fn to_uniform_bytes(&self, glottis_excitation: f32) -> [u8; 64] {
        self.to_uniform_bytes_dual(glottis_excitation, 0.0)
    }

    /// Serializes this configuration with both primary `glottis_excitation` and secondary
    /// `syrinx_excitation` samples into the 64-byte (16-byte aligned) WGSL uniform layout
    /// for `fdtd_2d.wgsl`.
    #[must_use]
    pub fn to_uniform_bytes_dual(
        &self,
        glottis_excitation: f32,
        syrinx_excitation: f32,
    ) -> [u8; 64] {
        let mut bytes = [0_u8; 64];
        bytes[0..4].copy_from_slice(&self.width.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.height.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.dx.to_le_bytes());
        bytes[12..16].copy_from_slice(&self.dt.to_le_bytes());
        bytes[16..20].copy_from_slice(&self.c2_dt_over_dx().to_le_bytes());
        bytes[20..24].copy_from_slice(&self.dt_over_rho_dx().to_le_bytes());
        bytes[24..28].copy_from_slice(&self.glottis_x.to_le_bytes());
        bytes[28..32].copy_from_slice(&self.glottis_y.to_le_bytes());
        bytes[32..36].copy_from_slice(&self.lip_x.to_le_bytes());
        bytes[36..40].copy_from_slice(&self.lip_y.to_le_bytes());
        bytes[40..44].copy_from_slice(&glottis_excitation.to_le_bytes());
        bytes[44..48].copy_from_slice(&0.0_f32.to_le_bytes());
        bytes[48..52].copy_from_slice(&self.syrinx_x.to_le_bytes());
        bytes[52..56].copy_from_slice(&self.syrinx_y.to_le_bytes());
        bytes[56..60].copy_from_slice(&syrinx_excitation.to_le_bytes());
        bytes[60..64].copy_from_slice(&0.0_f32.to_le_bytes());
        bytes
    }
}

/// Anatomical cavity and diffraction options for [`build_anatomical_sagittal_mask`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SagittalMaskOptions {
    /// Depth of the piriform fossa side-branch recess in centimeters (`0.0` disables;
    /// `2.1` cm = adult baseline producing the 4–5 kHz spectral antiresonance).
    pub piriform_depth_cm: f32,
    /// Places upper and lower dental incisor baffles just behind the lips to physically diffract
    /// >4 kHz turbulent jets for `/s, sh, f/` fricatives.
    pub dental_incisor_baffle: bool,
    /// Depth factor for buccal cheek-pouch side cavities along the mid-to-anterior oral tract
    /// (`0.0` disables, `0.25` = subtle human buccal cavity, up to `1.5` = exaggerated pouches).
    pub cheek_pouch_depth: f32,
    /// Global anatomical lumen and pocket scaling multiplier (`1.0` = adult human baseline,
    /// `> 1.0` = mythical giant/titan airway).
    pub giant_scale: f32,
}

impl Default for SagittalMaskOptions {
    fn default() -> Self {
        Self {
            piriform_depth_cm: 2.1,
            dental_incisor_baffle: true,
            cheek_pouch_depth: 0.25,
            giant_scale: 1.0,
        }
    }
}

/// Builds a 2D sagittal vocal-tract wall/PML mask of length `width * height` (row-major).
///
/// Mask values lie in `[0.0, 1.0]`:
/// - `0.0`: open air (vocal-tract lumen, piriform fossa pocket, and interior radiation field).
/// - `(0.0, 1.0)`: smooth quadratic PML absorption ramp along the outer radiation boundary.
/// - `1.0`: solid vocal-tract wall tissue.
///
/// When `include_piriform_fossa` is `true`, a side-branch pharyngeal recess is carved just above
/// the larynx (10%–24% along the tract) to reproduce the 4–5 kHz piriform spectral antiresonance.
#[must_use]
pub fn build_sagittal_mask(
    width: usize,
    height: usize,
    areas_cm2: &[f32],
    include_piriform_fossa: bool,
) -> Vec<f32> {
    if width == 0 || height == 0 {
        return Vec::new();
    }

    let mut mask = vec![1.0_f32; width * height];
    let pml_margin = (width.min(height) / 10).clamp(2, 8);
    let center_y = height / 2;
    let tract_start_x = pml_margin.min(width.saturating_sub(1));
    let lip_x = ((width * 70) / 100)
        .max(tract_start_x.saturating_add(1))
        .min(width.saturating_sub(pml_margin.max(1)));
    let tract_span = lip_x.saturating_sub(tract_start_x).max(1);
    let max_half = ((height / 2).saturating_sub(pml_margin).max(1)) as f32;

    // 1. Carve the main vocal-tract air corridor from glottis to lips.
    for x in tract_start_x..lip_x {
        let area = sample_area(areas_cm2, x - tract_start_x, tract_span);
        let radius_cm = (area.max(0.05) / PI).sqrt();
        let half_h = (radius_cm * (height as f32) * 0.14).clamp(1.0, max_half);

        for y in pml_margin..height.saturating_sub(pml_margin) {
            if ((y as f32) - (center_y as f32)).abs() <= half_h {
                mask[y * width + x] = 0.0;
            }
        }
    }

    // 2. Carve the piriform fossa side-branch recess near the larynx.
    if include_piriform_fossa {
        let fossa_start = tract_start_x + (tract_span * 10) / 100;
        let fossa_end = (tract_start_x + (tract_span * 24) / 100)
            .max(fossa_start + 1)
            .min(lip_x);
        let fossa_depth = (height / 10).clamp(2, 6);
        let y_limit = height.saturating_sub(pml_margin);

        for x in fossa_start..fossa_end {
            let mut airway_bottom = center_y;
            for y in center_y..y_limit {
                if mask[y * width + x] == 0.0 {
                    airway_bottom = y;
                }
            }
            let pocket_end = (airway_bottom + 1 + fossa_depth).min(y_limit);
            for y in airway_bottom..pocket_end {
                mask[y * width + x] = 0.0;
            }
        }
    }

    // 3. Carve the open acoustic radiation region beyond the lips with a smooth outer PML border.
    carve_radiation_pml(&mut mask, width, height, lip_x, pml_margin);

    mask
}

/// Builds a physically detailed 2D sagittal vocal-tract wall/PML mask of length
/// `cfg.width * cfg.height` (row-major) with configurable piriform fossa depth, dental incisor
/// diffraction obstacles near the lips, buccal cheek-pouch side cavities, and giant scaling.
///
/// Mask values lie in `[0.0, 1.0]`:
/// - `0.0`: open air (vocal-tract lumen, side cavities, and interior radiation field).
/// - `(0.0, 1.0)`: smooth quadratic PML absorption ramp along the outer radiation boundary.
/// - `1.0`: solid vocal-tract tissue or enamel incisor baffle.
#[must_use]
pub fn build_anatomical_sagittal_mask(
    cfg: &Fdtd2dConfig,
    areas_cm2: &[f32],
    options: SagittalMaskOptions,
) -> Vec<f32> {
    let width = cfg.width as usize;
    let height = cfg.height as usize;
    if width == 0 || height == 0 {
        return Vec::new();
    }

    let mut mask = vec![1.0_f32; width * height];
    let pml_margin = (width.min(height) / 10).clamp(2, 8);
    let center_y = height / 2;
    let min_x = pml_margin.min(width.saturating_sub(1));
    let tract_start_x = (cfg.glottis_x as usize)
        .saturating_sub(2)
        .clamp(min_x, width.saturating_sub(1));
    let default_lip_x = (width * 70) / 100;
    let lip_x = default_lip_x
        .min(cfg.lip_x as usize)
        .max(tract_start_x.saturating_add(1))
        .min(width.saturating_sub(pml_margin.max(1)));
    let tract_span = lip_x.saturating_sub(tract_start_x).max(1);
    let max_half = ((height / 2).saturating_sub(pml_margin).max(1)) as f32;
    let scale = options.giant_scale.clamp(0.5, 2.5);

    // 1. Carve the main vocal-tract air corridor from glottis to lips with giant scaling.
    for x in tract_start_x..lip_x {
        let area = sample_area(areas_cm2, x - tract_start_x, tract_span);
        let radius_cm = (area.max(0.05) / PI).sqrt();
        let half_h = (radius_cm * (height as f32) * 0.14 * scale).clamp(1.0, max_half);

        for y in pml_margin..height.saturating_sub(pml_margin) {
            if ((y as f32) - (center_y as f32)).abs() <= half_h {
                mask[y * width + x] = 0.0;
            }
        }
    }

    // 2. Carve piriform fossa side-branch recess above the larynx scaled to physical `cfg.dx`.
    if options.piriform_depth_cm > 0.05 {
        carve_piriform_pocket(
            &mut mask,
            width,
            height,
            pml_margin,
            center_y,
            tract_start_x,
            lip_x,
            tract_span,
            cfg.dx,
            options.piriform_depth_cm * scale,
        );
    }

    // 3. Carve smooth buccal cheek-pouch side cavities in the mid-to-anterior oral region.
    if options.cheek_pouch_depth > 0.01 {
        carve_cheek_pouches(
            &mut mask,
            width,
            height,
            pml_margin,
            tract_start_x,
            lip_x,
            tract_span,
            options.cheek_pouch_depth * scale,
        );
    }

    // 4. Place upper and lower dental incisor obstacles just behind the lips for >4 kHz diffraction.
    if options.dental_incisor_baffle {
        place_dental_incisor_baffle(
            &mut mask,
            width,
            height,
            pml_margin,
            center_y,
            tract_start_x,
            lip_x,
            tract_span,
        );
    }

    // 5. Carve the open acoustic radiation field beyond the lips with a smooth outer PML border.
    carve_radiation_pml(&mut mask, width, height, lip_x, pml_margin);

    mask
}

/// Carves a physically sized piriform fossa pharyngeal recess just above the larynx.
#[allow(clippy::too_many_arguments)]
fn carve_piriform_pocket(
    mask: &mut [f32],
    width: usize,
    height: usize,
    pml_margin: usize,
    center_y: usize,
    tract_start_x: usize,
    lip_x: usize,
    tract_span: usize,
    cell_spacing_m: f32,
    depth_cm: f32,
) {
    let cell_cm = (cell_spacing_m.max(1e-4) * 100.0).max(0.05);
    let fossa_depth = ((depth_cm / cell_cm).round() as usize).clamp(1, (height / 4).max(2));
    let fossa_start = tract_start_x + (tract_span * 10) / 100;
    let fossa_end = (tract_start_x + (tract_span * 24) / 100)
        .max(fossa_start + 1)
        .min(lip_x);
    let y_limit = height.saturating_sub(pml_margin);

    for x in fossa_start..fossa_end {
        let mut airway_bottom = center_y;
        for y in center_y..y_limit {
            if mask[y * width + x] == 0.0 {
                airway_bottom = y;
            }
        }
        let pocket_end = (airway_bottom + 1 + fossa_depth).min(y_limit);
        for y in airway_bottom..pocket_end {
            mask[y * width + x] = 0.0;
        }
    }
}

/// Carves curved buccal cheek-pouch side cavities along the mid-to-anterior oral tract.
#[allow(clippy::too_many_arguments)]
fn carve_cheek_pouches(
    mask: &mut [f32],
    width: usize,
    height: usize,
    pml_margin: usize,
    tract_start_x: usize,
    lip_x: usize,
    tract_span: usize,
    scaled_depth: f32,
) {
    let pouch_start = tract_start_x + (tract_span * 54) / 100;
    let pouch_end = (tract_start_x + (tract_span * 82) / 100)
        .max(pouch_start + 2)
        .min(lip_x.saturating_sub(2));
    if pouch_end <= pouch_start {
        return;
    }

    let max_cells = ((scaled_depth.clamp(0.0, 3.0) * (height as f32) * 0.12).round() as usize)
        .clamp(1, (height / 5).max(1));
    let y_min = pml_margin;
    let y_max = height.saturating_sub(pml_margin);
    let span_f = (pouch_end - pouch_start).max(1) as f32;

    for x in pouch_start..pouch_end {
        let u = ((x - pouch_start) as f32 + 0.5) / span_f;
        let extra = ((PI * u).sin() * (max_cells as f32)).round() as usize;
        if extra == 0 {
            continue;
        }
        let mut airway_top = y_max;
        let mut airway_bottom = y_min;
        for y in y_min..y_max {
            if mask[y * width + x] == 0.0 {
                airway_top = airway_top.min(y);
                airway_bottom = airway_bottom.max(y);
            }
        }
        if airway_top > airway_bottom {
            continue;
        }
        let top_start = airway_top.saturating_sub(extra).max(y_min);
        for y in top_start..airway_top {
            mask[y * width + x] = 0.0;
        }
        let bot_end = (airway_bottom + 1 + extra).min(y_max);
        for y in (airway_bottom + 1)..bot_end {
            mask[y * width + x] = 0.0;
        }
    }
}

/// Places solid upper and lower dental incisor baffles just behind the lips while keeping a
/// central acoustic jet aperture around `center_y` unobstructed.
#[allow(clippy::too_many_arguments)]
fn place_dental_incisor_baffle(
    mask: &mut [f32],
    width: usize,
    height: usize,
    pml_margin: usize,
    center_y: usize,
    tract_start_x: usize,
    lip_x: usize,
    tract_span: usize,
) {
    let tooth_start = tract_start_x + (tract_span * 86) / 100;
    let tooth_width = (tract_span / 26).clamp(2, 4);
    let tooth_end = (tooth_start + tooth_width).min(lip_x.saturating_sub(2));
    if tooth_end <= tooth_start {
        return;
    }

    let y_min = pml_margin;
    let y_max = height.saturating_sub(pml_margin);
    let gap_half = 1_usize;

    for x in tooth_start..tooth_end {
        let mut airway_top = y_max;
        let mut airway_bottom = y_min;
        for y in y_min..y_max {
            if mask[y * width + x] == 0.0 {
                airway_top = airway_top.min(y);
                airway_bottom = airway_bottom.max(y);
            }
        }
        if airway_top >= airway_bottom {
            continue;
        }

        let upper_limit = center_y.saturating_sub(gap_half);
        if upper_limit > airway_top + 1 {
            let tooth_len = (upper_limit - airway_top).div_ceil(2).max(1);
            let upper_end = (airway_top + tooth_len).min(upper_limit);
            for y in airway_top..upper_end {
                mask[y * width + x] = 1.0;
            }
        }

        let lower_limit = center_y.saturating_add(gap_half);
        if airway_bottom > lower_limit + 1 {
            let tooth_len = (airway_bottom - lower_limit).div_ceil(2).max(1);
            let lower_start = airway_bottom
                .saturating_add(1)
                .saturating_sub(tooth_len)
                .max(lower_limit + 1);
            for y in lower_start..=airway_bottom {
                mask[y * width + x] = 1.0;
            }
        }
    }
}

/// Carves the open radiation field beyond `lip_x` with a smooth outer quadratic PML absorption ramp.
fn carve_radiation_pml(
    mask: &mut [f32],
    width: usize,
    height: usize,
    lip_x: usize,
    pml_margin: usize,
) {
    for y in 0..height {
        for x in lip_x..width {
            let dist_right = (width - 1).saturating_sub(x);
            let dist_top = y;
            let dist_bottom = (height - 1).saturating_sub(y);
            let dist_edge = dist_right.min(dist_top).min(dist_bottom);

            if dist_edge >= pml_margin {
                mask[y * width + x] = 0.0;
            } else {
                let ratio = ((pml_margin - dist_edge) as f32) / (pml_margin as f32);
                mask[y * width + x] = (0.9 * ratio * ratio).clamp(0.05, 0.95);
            }
        }
    }
}

/// Samples a vocal-tract area profile (cm²) at segment offset `offset` out of `span`.
fn sample_area(areas_cm2: &[f32], offset: usize, span: usize) -> f32 {
    if areas_cm2.is_empty() {
        return 2.0;
    }
    if areas_cm2.len() == 1 || span <= 1 {
        return areas_cm2[0];
    }
    let pos = (offset as f32) * ((areas_cm2.len() - 1) as f32) / ((span - 1) as f32);
    let idx = (pos.floor() as usize).min(areas_cm2.len() - 2);
    let frac = pos - (idx as f32);
    areas_cm2[idx] * (1.0 - frac) + areas_cm2[idx + 1] * frac
}

/// Builds the default anatomical nasal-cavity cross-sectional area profile (cm²),
/// matching `glottis_core::tract::VocalTract::new`.
pub(crate) fn default_nasal_areas(nasal_segments: usize) -> Vec<f32> {
    let n = nasal_segments.max(2);
    let mut nasal_areas = vec![1.6_f32; n];
    for (i, area) in nasal_areas.iter_mut().enumerate() {
        let x = (i as f32) / ((n - 1) as f32);
        *area = if x < 0.25 {
            1.2 + x * 3.2
        } else if x < 0.75 {
            2.0
        } else {
            2.0 - (x - 0.75) * 4.4
        }
        .max(0.45);
    }
    nasal_areas
}

/// Configuration for real-time 2D sagittal + transverse staggered Yee FDTD speech rendering
/// from a [`GlottisTrack`] via [`render_track_fdtd_2d`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FdtdTrackRenderConfig {
    /// Output audio sample rate in Hz (default `48_000`).
    pub sample_rate: u32,
    /// Horizontal FDTD grid resolution in cells from glottis through lips to outer PML (default `128`).
    pub width: u32,
    /// Vertical sagittal FDTD grid resolution in cells (default `64`).
    pub height: u32,
    /// Spatial cell spacing `dx` in meters (default `0.002` m = 2 mm).
    pub dx_m: f32,
    /// Blend ratio between pure 2D FDTD (`0.0`) and core formant synthesis (`0.5` = hybrid blend).
    pub hybrid_mix: f32,
    /// Deterministic PRNG seed for glottal micro-jitter, aspiration, and constriction turbulence.
    pub seed: u64,
}

impl Default for FdtdTrackRenderConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            width: 128,
            height: 64,
            dx_m: 0.002,
            hybrid_mix: 0.0,
            seed: 0x676C_6F74_7469_7301,
        }
    }
}

/// Control hop interval (seconds) between live 2D vocal-tract wall aperture mask updates (~6 ms).
const FDTD_CONTROL_HOP_S: f32 = 0.006;

/// Renders a [`GlottisTrack`] through the 2D staggered Yee FDTD sagittal acoustic vocal-tract
/// solver, returning DC-blocked mono audio bounded cleanly in `[-1.0, 1.0]` at `cfg.sample_rate`.
///
/// Physics modeled every frame and `~6 ms` control hop:
/// - Atmospheric [`GasMedium`] sound speed and density from `profile.anatomy`, enforcing strict
///   2D CFL stability (`dt <= 0.72 * dx / (c * sqrt(2))` and `dt <= 1 / sample_rate`).
/// - Live vocal-tract sagittal wall aperture updates driven by instantaneous
///   `(F1, F2, F3, av, af, velum_open)` via MRI base profiles + Schroeder perturbation sensitivity
///   functions, piriform fossa side-branch recess, cheek-pouch acoustics, dental incisor
///   diffraction baffle, and velopharyngeal nasal side-pocket coupling.
/// - Primary glottal excitation at `(glottis_x, glottis_y)` via [`LfGlottis`] plus oral
///   constriction turbulence at the alveolar/incisor coordinate during fricatives
///   (`/s, z, ʃ, ʒ, f, v, θ, ð/`) and plosive bursts.
/// - Dispatches directly onto `wgpu` `backend::GpuFdtd2dEngine` when compiled with
///   `--features wgpu-backend` and a compatible GPU adapter is available, falling back seamlessly
///   to an identical pure-Rust 2D staggered Yee FDTD reference solver otherwise.
#[must_use]
pub fn render_track_fdtd_2d(
    track: &GlottisTrack,
    profile: &SpeakerProfile,
    cfg: FdtdTrackRenderConfig,
) -> Vec<f32> {
    if track.frames.is_empty() || !track.duration_s.is_finite() || track.duration_s <= 0.0 {
        return Vec::new();
    }

    let sample_rate = cfg.sample_rate.clamp(8_000, 192_000);
    let sample_rate_hz = sample_rate as f32;
    let dt_audio = 1.0 / sample_rate_hz;
    let width = cfg.width.clamp(32, 512);
    let height = cfg.height.clamp(16, 256);
    let dx_m = if cfg.dx_m.is_finite() {
        cfg.dx_m.clamp(0.0005, 0.02)
    } else {
        0.002
    };
    let hybrid_mix = if cfg.hybrid_mix.is_finite() {
        cfg.hybrid_mix.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let total_samples = ((track.duration_s * sample_rate_hz).ceil() as usize).max(1);

    let mut fdtd_cfg = build_fdtd_config_for_profile(profile, width, height, dx_m, dt_audio);
    let center_y = fdtd_cfg.glottis_y;

    let init_tf = track.sample_at(0.0);
    let (init_mask, init_turb_x) = build_track_sagittal_mask(&init_tf, profile, &fdtd_cfg);
    fdtd_cfg.syrinx_x = init_turb_x;

    let mut runner = Fdtd2dRunner::new(fdtd_cfg, &init_mask);
    let mut exc_gen = FdtdExcitationGen::new(cfg.seed, sample_rate_hz);
    let mut resampler = FdtdSubstepResampler::new(sample_rate_hz, fdtd_cfg.dt);

    let hop_audio_samples = ((FDTD_CONTROL_HOP_S * sample_rate_hz).round() as usize).clamp(32, 512);
    let dt_audio_f64 = 1.0 / f64::from(sample_rate_hz);
    let dt_fdtd_f64 = f64::from(fdtd_cfg.dt);

    let mut fdtd_audio = Vec::with_capacity(total_samples);
    let mut global_fdtd_step = 0_usize;
    let mut prev_glottis_exc = 0.0_f32;
    let mut prev_turb_exc = 0.0_f32;

    let mut sample_start = 0_usize;
    while sample_start < total_samples {
        let sample_end = (sample_start + hop_audio_samples).min(total_samples);
        let chunk_audio_len = sample_end - sample_start;

        if sample_start > 0 {
            let mid_t = ((sample_start + chunk_audio_len / 2) as f32) * dt_audio;
            let mid_tf = track.sample_at(mid_t);
            let (mask, turb_x) = build_track_sagittal_mask(&mid_tf, profile, &fdtd_cfg);
            runner.update_geometry(&mask, turb_x, center_y);
        }

        let (audio_glottis, audio_turb) =
            exc_gen.render_chunk(track, profile, sample_start, chunk_audio_len, dt_audio);

        let chunk_end_time = (sample_end as f64) * dt_audio_f64;
        let target_end_step =
            ((chunk_end_time / dt_fdtd_f64).ceil() as usize).max(global_fdtd_step + 1);
        let chunk_fdtd_steps = target_end_step - global_fdtd_step;

        let (fdtd_glottis, fdtd_turb) = upsample_chunk_excitations(
            prev_glottis_exc,
            prev_turb_exc,
            &audio_glottis,
            &audio_turb,
            sample_start,
            global_fdtd_step,
            chunk_fdtd_steps,
            dt_audio_f64,
            dt_fdtd_f64,
        );

        let raw_mic = runner.run_chunk(&fdtd_glottis, &fdtd_turb);
        resampler.downsample_chunk(
            &raw_mic,
            global_fdtd_step,
            sample_start,
            sample_end,
            dt_audio_f64,
            dt_fdtd_f64,
            &mut fdtd_audio,
        );

        prev_glottis_exc = audio_glottis.last().copied().unwrap_or(0.0);
        prev_turb_exc = audio_turb.last().copied().unwrap_or(0.0);
        global_fdtd_step = target_end_step;
        sample_start = sample_end;
    }

    finalize_fdtd_audio(
        &mut fdtd_audio,
        track,
        profile,
        &fdtd_cfg,
        sample_rate,
        hybrid_mix,
        cfg.seed,
    );
    fdtd_audio
}

/// Builds a CFL-stable [`GpuFdtd2dConfig`] matching `profile.anatomy` gas physics and grid size.
fn build_fdtd_config_for_profile(
    profile: &SpeakerProfile,
    width: u32,
    height: u32,
    dx_m: f32,
    dt_audio: f32,
) -> GpuFdtd2dConfig {
    let gas_c_cm_s = if profile.anatomy.gas_sound_speed_cm_s.is_finite() {
        profile
            .anatomy
            .gas_sound_speed_cm_s
            .clamp(8_000.0, 150_000.0)
    } else {
        35_000.0
    };
    let gas_rho_g_cm3 = if profile.anatomy.gas_density_g_cm3.is_finite() {
        profile.anatomy.gas_density_g_cm3.clamp(0.000_05, 0.02)
    } else {
        0.001_14
    };
    let gas = GasMedium::Custom {
        sound_speed_cm_s: gas_c_cm_s,
        density_g_cm3: gas_rho_g_cm3,
    };

    let pml_margin = (width.min(height) / 10).clamp(2, 8);
    let center_y = height / 2;
    let glottis_x = 8
        .min(width / 5)
        .max(pml_margin + 1)
        .min(width.saturating_sub(6));
    let lip_x = ((width * 72) / 100)
        .max(glottis_x + 4)
        .min(width.saturating_sub(pml_margin + 2));
    let syrinx_x = glottis_x + ((lip_x - glottis_x) * 80) / 100;

    let mut fdtd_cfg = GpuFdtd2dConfig {
        width,
        height,
        dx: dx_m,
        glottis_x,
        glottis_y: center_y,
        syrinx_x,
        syrinx_y: center_y,
        lip_x,
        lip_y: center_y,
        ..GpuFdtd2dConfig::default()
    }
    .with_gas(gas);

    // Guarantee strict 2D CFL stability (`CFL <= 0.72 < 1.0`) and `fs_fdtd >= sample_rate`.
    let dt_cfl = (0.72 * fdtd_cfg.dx.max(1e-6)) / (fdtd_cfg.sound_speed * SQRT_2);
    fdtd_cfg.dt = dt_cfl.min(dt_audio);
    fdtd_cfg
}

/// Computes the 44-segment cross-sectional area profile (cm²) for a [`TrackFrame`] by
/// combining MRI anatomical resampling with Schroeder (1967) formant sensitivity functions
/// and oral frication constriction shaping.
fn build_track_areas_for_frame(
    tf: &TrackFrame,
    eff_anatomy: &glottis_core::Anatomy,
    place_u: f32,
) -> [f32; DEFAULT_TRACT_SEGMENTS] {
    let mut areas = [2.0_f32; DEFAULT_TRACT_SEGMENTS];
    resample_mri_area_with_anatomy(tf.formant.phoneme, eff_anatomy, false, &mut areas);

    let canon = FormantFrame::canonical_for_phoneme(tf.formant.phoneme, false);
    let df1 = (tf.formant.f[0].max(160.0) / canon.f[0].max(160.0))
        .ln()
        .clamp(-0.65, 0.65);
    let df2 = (tf.formant.f[1].max(500.0) / canon.f[1].max(500.0))
        .ln()
        .clamp(-0.65, 0.65);
    let df3 = (tf.formant.f[2].max(1_200.0) / canon.f[2].max(1_200.0))
        .ln()
        .clamp(-0.50, 0.50);

    let af = tf.formant.af.clamp(0.0, 1.5);
    let last_f = (DEFAULT_TRACT_SEGMENTS - 1) as f32;

    for (idx, area) in areas.iter_mut().enumerate() {
        let u = (idx as f32) / last_f;
        let sens1 = -(PI * u).cos();
        let sens2 = -(3.0 * PI * u).cos();
        let sens3 = -(5.0 * PI * u).cos();
        let mut log_a =
            area.max(0.08).ln() + 0.36 * df1 * sens1 + 0.28 * df2 * sens2 + 0.20 * df3 * sens3;

        if af > 0.05 {
            let dist = ((u - place_u) / 0.10).abs();
            if dist < 1.0 {
                let win = f32::midpoint(1.0, (PI * dist).cos());
                let squeeze = (af * 0.85).clamp(0.0, 0.95) * win;
                let target_log = 0.24_f32.ln();
                log_a = log_a * (1.0 - squeeze) + target_log * squeeze;
            }
        }
        *area = log_a.exp().clamp(0.14, 14.0);
    }

    areas
}

/// Maps instantaneous [`TrackFrame`] `(F1, F2, F3, av, af, velum_open)` and [`SpeakerProfile`]
/// anatomy onto a 2D sagittal vocal-tract wall/PML mask and alveolar/incisor turbulence `x` cell.
fn build_track_sagittal_mask(
    tf: &TrackFrame,
    profile: &SpeakerProfile,
    fdtd_cfg: &GpuFdtd2dConfig,
) -> (Vec<f32>, u32) {
    let mut eff_anatomy = profile.anatomy;
    eff_anatomy.larynx_height = (eff_anatomy.larynx_height + tf.larynx_offset).clamp(-1.0, 1.0);
    eff_anatomy.epilarynx_twang = (eff_anatomy.epilarynx_twang + tf.twang_offset).clamp(0.0, 1.0);

    let place_u = constriction_place_norm(tf.formant.phoneme);
    let areas = build_track_areas_for_frame(tf, &eff_anatomy, place_u);

    let piri_len = if eff_anatomy.piriform_length_cm.is_finite() {
        eff_anatomy.piriform_length_cm.clamp(0.0, 3.2)
    } else {
        2.1
    };
    let piri_asym = if eff_anatomy.piriform_asymmetry_cm.is_finite() {
        eff_anatomy.piriform_asymmetry_cm.clamp(0.0, 0.9)
    } else {
        0.34
    };
    let lip_bias = if eff_anatomy.lip_protrusion_bias.is_finite() {
        eff_anatomy.lip_protrusion_bias.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let tract_len = if eff_anatomy.tract_length_cm.is_finite() {
        eff_anatomy.tract_length_cm.clamp(8.0, 40.0)
    } else {
        17.5
    };

    let options = SagittalMaskOptions {
        piriform_depth_cm: (piri_len + 0.25 * piri_asym).clamp(0.0, 3.5),
        dental_incisor_baffle: true,
        cheek_pouch_depth: (0.24 + 0.14 * lip_bias.max(0.0)).clamp(0.05, 0.85),
        giant_scale: (tract_len / 17.5).clamp(0.65, 2.2),
    };

    let mut mask = build_anatomical_sagittal_mask(fdtd_cfg, &areas, options);

    let width = fdtd_cfg.width as usize;
    let height = fdtd_cfg.height as usize;
    let pml_margin = (width.min(height) / 10).clamp(2, 8);
    let tract_start_x = (fdtd_cfg.glottis_x as usize)
        .saturating_sub(2)
        .clamp(pml_margin, width.saturating_sub(1));
    let mask_lip_x = ((width * 70) / 100)
        .min(fdtd_cfg.lip_x as usize)
        .max(tract_start_x + 1)
        .min(width.saturating_sub(pml_margin.max(1)));
    let tract_span = mask_lip_x.saturating_sub(tract_start_x).max(1);

    if tf.formant.velum_open > 0.05 {
        carve_nasal_velum_pocket(
            &mut mask,
            width,
            height,
            pml_margin,
            tract_start_x,
            mask_lip_x,
            tract_span,
            tf.formant.velum_open,
        );
    }

    let raw_turb_x = tract_start_x + ((place_u * (tract_span as f32)).round() as usize);
    let min_turb = (fdtd_cfg.glottis_x as usize).saturating_add(1);
    let max_turb = mask_lip_x.saturating_sub(2).max(min_turb);
    let turb_x = raw_turb_x.clamp(min_turb, max_turb) as u32;

    (mask, turb_x)
}

/// Returns normalized longitudinal oral constriction coordinate `u in [0, 1]` for fricatives/stops.
const fn constriction_place_norm(phoneme: Phoneme) -> f32 {
    match phoneme {
        Phoneme::F | Phoneme::V | Phoneme::P | Phoneme::B => 0.90,
        Phoneme::Sh | Phoneme::Zh => 0.76,
        Phoneme::K | Phoneme::G => 0.58,
        _ => 0.84,
    }
}

/// Carves a dorsal velopharyngeal nasal cavity side-branch pocket above the mid-vocal tract
/// proportional to `velum_open` (`0.0..=1.0`).
#[allow(clippy::too_many_arguments)]
fn carve_nasal_velum_pocket(
    mask: &mut [f32],
    width: usize,
    height: usize,
    pml_margin: usize,
    tract_start_x: usize,
    mask_lip_x: usize,
    tract_span: usize,
    velum_open: f32,
) {
    let velum = velum_open.clamp(0.0, 1.0);
    let nasal_start = tract_start_x + (tract_span * 42) / 100;
    let nasal_end = (tract_start_x + (tract_span * 74) / 100)
        .max(nasal_start + 2)
        .min(mask_lip_x.saturating_sub(2));
    if nasal_end <= nasal_start {
        return;
    }

    let max_depth =
        ((velum * (height as f32) * 0.16).round() as usize).clamp(1, (height / 5).max(1));
    let y_min = pml_margin;
    let y_max = height.saturating_sub(pml_margin);
    let span_f = (nasal_end - nasal_start).max(1) as f32;

    for col in nasal_start..nasal_end {
        let u = ((col - nasal_start) as f32 + 0.5) / span_f;
        let depth = ((PI * u).sin() * (max_depth as f32)).round() as usize;
        if depth == 0 {
            continue;
        }
        let mut airway_top = y_max;
        for row in y_min..y_max {
            if mask[row * width + col] <= 0.01 {
                airway_top = row;
                break;
            }
        }
        if airway_top >= y_max {
            continue;
        }
        let pocket_top = airway_top.saturating_sub(depth).max(y_min);
        for row in pocket_top..airway_top {
            mask[row * width + col] = 0.0;
        }
    }
}

/// Zero-DC 2-pole constant-peak-gain bandpass resonator (`f64`) shaping oral frication turbulence.
#[derive(Debug, Clone, Copy)]
struct FdtdBandpass {
    b0: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
    cached_fc: f32,
    cached_q: f32,
    cached_sr: f32,
}

impl FdtdBandpass {
    const fn new() -> Self {
        Self {
            b0: 0.0,
            a1: 0.0,
            a2: 0.0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
            cached_fc: -1.0,
            cached_q: -1.0,
            cached_sr: -1.0,
        }
    }

    fn configure(&mut self, fc_hz: f32, quality: f32, sample_rate_hz: f32) {
        let sr = sample_rate_hz.max(8_000.0);
        let fc = if fc_hz.is_finite() {
            fc_hz.clamp(400.0, sr * 0.43)
        } else {
            3_500.0
        };
        let q = if quality.is_finite() {
            quality.clamp(0.7, 12.0)
        } else {
            2.5
        };
        if (self.cached_fc - fc).abs() < 4.0
            && (self.cached_q - q).abs() < 0.05
            && (self.cached_sr - sr).abs() < 1.0
        {
            return;
        }
        let w0 = core::f64::consts::TAU * f64::from(fc) / f64::from(sr);
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * f64::from(q));
        let inv_a0 = 1.0 / (1.0 + alpha).max(1e-12);
        self.b0 = alpha * inv_a0;
        self.a1 = (-2.0 * cos_w0) * inv_a0;
        self.a2 = (1.0 - alpha) * inv_a0;
        self.cached_fc = fc;
        self.cached_q = q;
        self.cached_sr = sr;
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let x0 = if input.is_finite() {
            f64::from(input)
        } else {
            0.0
        };
        let y0 = self.b0 * (x0 - self.x2) - self.a1 * self.y1 - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x0;
        self.y2 = self.y1;
        self.y1 = if y0.abs() < 1e-24 { 0.0 } else { y0 };
        self.y1 as f32
    }
}

/// Stateful audio-rate glottal (`LfGlottis`) + oral constriction turbulence excitation generator.
struct FdtdExcitationGen {
    glottis: LfGlottis,
    rng: Rng,
    turb_bp: FdtdBandpass,
    asp_lpf: f32,
    sample_rate_hz: f32,
}

impl FdtdExcitationGen {
    const fn new(seed: u64, sample_rate_hz: f32) -> Self {
        Self {
            glottis: LfGlottis::new(),
            rng: Rng::new(seed),
            turb_bp: FdtdBandpass::new(),
            asp_lpf: 0.0,
            sample_rate_hz,
        }
    }

    fn render_chunk(
        &mut self,
        track: &GlottisTrack,
        profile: &SpeakerProfile,
        sample_start: usize,
        chunk_len: usize,
        dt_audio: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut glottis_out = Vec::with_capacity(chunk_len);
        let mut turb_out = Vec::with_capacity(chunk_len);
        let asp_alpha = {
            let rc = 1.0 / (TAU * 3_500.0);
            (dt_audio / (rc + dt_audio)).clamp(0.0, 1.0)
        };
        let gas_scale = (profile
            .anatomy
            .gas_sound_speed_cm_s
            .clamp(8_000.0, 150_000.0)
            / 35_000.0)
            .clamp(0.35, 3.0);
        let len_scale = (17.5 / profile.anatomy.tract_length_cm.clamp(8.0, 40.0)).clamp(0.45, 2.0);
        let freq_scale = (gas_scale * len_scale).clamp(0.35, 3.2);

        for local_idx in 0..chunk_len {
            let t_s = ((sample_start + local_idx) as f32) * dt_audio;
            let tf = track.sample_at(t_s);

            let mut eff_anatomy = profile.anatomy;
            eff_anatomy.larynx_height =
                (eff_anatomy.larynx_height + tf.larynx_offset).clamp(-1.0, 1.0);
            eff_anatomy.epilarynx_twang =
                (eff_anatomy.epilarynx_twang + tf.twang_offset).clamp(0.0, 1.0);

            let mut eff_habits = profile.habits;
            eff_habits.gravel = (eff_habits.gravel + tf.gravel_boost).clamp(0.0, 1.0);

            self.glottis.set_tract_f1_hz(tf.formant.f[0]);
            self.glottis
                .set_epilarynx_inertance((1.0 + 1.4 * eff_anatomy.epilarynx_twang).clamp(0.5, 3.0));
            self.glottis.set_voice_quality(GlottalVoiceQuality {
                oq_override: (tf.oq > 0.0).then_some(tf.oq),
                sq_override: (tf.sq > 0.0).then_some(tf.sq),
                tilt_db: tf.tilt_db,
                glottalization: tf.glottalization,
            });

            let voicing = tf.formant.av.clamp(0.0, 1.0);
            let _glottal = self.glottis.step(
                GlottalControl {
                    target_f0_hz: tf.f0_hz,
                    lung_pressure_pa: tf.lung_pressure_pa,
                    voicing,
                    phrase_end_factor: tf.phrase_end_factor,
                    supraglottal_pressure_pa: 0.0,
                },
                &eff_anatomy,
                &eff_habits,
                &mut self.rng,
                dt_audio,
            );
            let cycle = self.glottis.last_cycle_state();

            let raw_asp = self.rng.next_bipolar() * tf.formant.ah.clamp(0.0, 1.0) * 0.45;
            self.asp_lpf += (raw_asp - self.asp_lpf) * asp_alpha;
            let glottis_val = (cycle.flow_derivative * tf.formant.av.clamp(0.0, 1.5)
                + self.asp_lpf)
                .clamp(-2.5, 2.5);
            glottis_out.push(glottis_val);

            let af = tf.formant.af.clamp(0.0, 1.5);
            if af > 0.005 {
                let (fric_fc, fric_q) = frication_band_params(&tf.formant, freq_scale);
                self.turb_bp.configure(fric_fc, fric_q, self.sample_rate_hz);
                let v_mod = 1.0 - 0.35 * tf.formant.voice_mod_fric
                    + 0.55 * tf.formant.voice_mod_fric * cycle.open_phase_norm;
                let shaped = self.turb_bp.process(self.rng.next_bipolar());
                turb_out.push((shaped * af * v_mod * 0.42).clamp(-2.0, 2.0));
            } else {
                let _ = self.turb_bp.process(0.0);
                turb_out.push(0.0);
            }
        }

        (glottis_out, turb_out)
    }
}

/// Derives oral constriction turbulence center frequency (Hz) and `Q` from a [`FormantFrame`].
fn frication_band_params(frame: &FormantFrame, freq_scale: f32) -> (f32, f32) {
    let mut weight_sum = 0.0_f32;
    let mut weighted_f = 0.0_f32;
    let mut weighted_bw = 0.0_f32;
    for k in 0..5 {
        let g = frame.parallel_gains[k].abs();
        if g > 1e-3 {
            weight_sum += g;
            weighted_f += g * frame.parallel_f[k];
            weighted_bw += g * frame.parallel_b[k];
        }
    }
    if weight_sum > 0.05 {
        let fc = (weighted_f / weight_sum) * freq_scale;
        let bw = (weighted_bw / weight_sum).max(180.0);
        let quality = (fc / bw).clamp(1.2, 8.0);
        return (fc, quality);
    }
    let (base_fc, base_q) = match frame.phoneme {
        Phoneme::S | Phoneme::Z => (5_800.0, 4.2),
        Phoneme::Sh | Phoneme::Zh => (2_900.0, 3.6),
        Phoneme::F | Phoneme::V | Phoneme::Th | Phoneme::Dh => (4_300.0, 1.6),
        Phoneme::K | Phoneme::G => (2_200.0, 3.0),
        _ => (3_800.0, 2.4),
    };
    (base_fc * freq_scale, base_q)
}

/// Linearly upsamples audio-rate glottal and constriction turbulence excitations onto the fine
/// FDTD sub-step grid for one control hop chunk.
#[allow(clippy::too_many_arguments)]
fn upsample_chunk_excitations(
    prev_glottis: f32,
    prev_turb: f32,
    audio_glottis: &[f32],
    audio_turb: &[f32],
    sample_start: usize,
    global_fdtd_step: usize,
    chunk_fdtd_steps: usize,
    dt_audio_f64: f64,
    dt_fdtd_f64: f64,
) -> (Vec<f32>, Vec<f32>) {
    if audio_glottis.is_empty() || audio_turb.is_empty() {
        return (vec![0.0; chunk_fdtd_steps], vec![0.0; chunk_fdtd_steps]);
    }
    let mut fdtd_glottis = Vec::with_capacity(chunk_fdtd_steps);
    let mut fdtd_turb = Vec::with_capacity(chunk_fdtd_steps);
    let last_idx = audio_glottis.len().min(audio_turb.len()).saturating_sub(1);

    for step_offset in 0..chunk_fdtd_steps {
        let step_t = ((global_fdtd_step + step_offset) as f64) * dt_fdtd_f64;
        let rel = (step_t / dt_audio_f64) - (sample_start as f64);
        let (glottis_val, turb_val) = if rel <= 0.0 {
            let frac = (rel + 1.0).clamp(0.0, 1.0) as f32;
            (
                prev_glottis + (audio_glottis[0] - prev_glottis) * frac,
                prev_turb + (audio_turb[0] - prev_turb) * frac,
            )
        } else {
            let idx0 = (rel.floor() as usize).min(last_idx);
            let idx1 = (idx0 + 1).min(last_idx);
            let frac = (rel - (idx0 as f64)).clamp(0.0, 1.0) as f32;
            (
                audio_glottis[idx0] + (audio_glottis[idx1] - audio_glottis[idx0]) * frac,
                audio_turb[idx0] + (audio_turb[idx1] - audio_turb[idx0]) * frac,
            )
        };
        fdtd_glottis.push(glottis_val);
        fdtd_turb.push(turb_val);
    }

    (fdtd_glottis, fdtd_turb)
}

/// Anti-aliased 2-pole sub-step downsampler mapping fine FDTD lip-mic steps onto `sample_rate`.
struct FdtdSubstepResampler {
    aa_alpha: f32,
    lp1: f32,
    lp2: f32,
    last_filtered: f32,
}

impl FdtdSubstepResampler {
    fn new(sample_rate_hz: f32, dt_fdtd: f32) -> Self {
        let aa_fc = (0.42 * sample_rate_hz).clamp(2_000.0, 22_000.0);
        let rc = 1.0 / (TAU * aa_fc);
        let aa_alpha = (dt_fdtd / (rc + dt_fdtd)).clamp(0.0, 1.0);
        Self {
            aa_alpha,
            lp1: 0.0,
            lp2: 0.0,
            last_filtered: 0.0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn downsample_chunk(
        &mut self,
        raw_mic: &[f32],
        global_fdtd_step: usize,
        sample_start: usize,
        sample_end: usize,
        dt_audio_f64: f64,
        dt_fdtd_f64: f64,
        out: &mut Vec<f32>,
    ) {
        if raw_mic.is_empty() {
            out.resize(out.len() + (sample_end - sample_start), 0.0);
            return;
        }
        let mut filtered = Vec::with_capacity(raw_mic.len());
        for &raw in raw_mic {
            let clean = if raw.is_finite() { raw } else { 0.0 };
            self.lp1 += (clean - self.lp1) * self.aa_alpha;
            self.lp2 += (self.lp1 - self.lp2) * self.aa_alpha;
            filtered.push(self.lp2);
        }

        let last_local = filtered.len() - 1;
        for sample_idx in sample_start..sample_end {
            let f_pos = ((sample_idx as f64) * dt_audio_f64) / dt_fdtd_f64;
            let local_pos = f_pos - (global_fdtd_step as f64);
            let sample = if local_pos <= 0.0 {
                let frac = (local_pos + 1.0).clamp(0.0, 1.0) as f32;
                self.last_filtered + (filtered[0] - self.last_filtered) * frac
            } else {
                let idx0 = (local_pos.floor() as usize).min(last_local);
                let idx1 = (idx0 + 1).min(last_local);
                let frac = (local_pos - (idx0 as f64)).clamp(0.0, 1.0) as f32;
                filtered[idx0] + (filtered[idx1] - filtered[idx0]) * frac
            };
            out.push(sample);
        }

        self.last_filtered = filtered[last_local];
    }
}

/// Applies 30 Hz DC blocking, loudness calibration, soft limiting into `[-1.0, 1.0]`, and optional
/// propagation-delay-compensated hybrid blending with `glottis-core` formant synthesis.
fn finalize_fdtd_audio(
    fdtd_audio: &mut [f32],
    track: &GlottisTrack,
    profile: &SpeakerProfile,
    fdtd_cfg: &GpuFdtd2dConfig,
    sample_rate: u32,
    hybrid_mix: f32,
    seed: u64,
) {
    let sample_rate_hz = sample_rate as f32;
    let dt_audio = 1.0 / sample_rate_hz;
    let rc = 1.0 / (TAU * 30.0);
    let dc_alpha = (rc / (rc + dt_audio)).clamp(0.90, 0.9999);

    let mut prev_x = 0.0_f32;
    let mut prev_y = 0.0_f32;
    let mut peak = 0.0_f32;
    let mut sq_sum = 0.0_f64;

    for sample in fdtd_audio.iter_mut() {
        let x = if sample.is_finite() { *sample } else { 0.0 };
        let y = dc_alpha * (prev_y + x - prev_x);
        prev_x = x;
        prev_y = if y.abs() < 1e-20 { 0.0 } else { y };
        *sample = prev_y;
        peak = peak.max(prev_y.abs());
        sq_sum += f64::from(prev_y) * f64::from(prev_y);
    }

    if peak > 1e-8 && !fdtd_audio.is_empty() {
        let rms = (sq_sum / (fdtd_audio.len() as f64)).sqrt() as f32;
        let gain = (0.18 / rms.max(1e-6)).min(0.88 / peak);
        for sample in fdtd_audio.iter_mut() {
            *sample = soft_limit_unit(*sample * gain);
        }
    }

    if hybrid_mix > 1e-4 {
        let synth = Synthesizer::new(
            profile.clone(),
            SynthConfig {
                sample_rate,
                seed,
                ..SynthConfig::default()
            },
        );
        let core_audio = synth.synthesize_from_track(
            track,
            SpatialConfig::default(),
            BiometricState::healthy(),
            ArticulatorySetting::neutral(),
            0.0,
            None,
        );
        let path_m = (fdtd_cfg.lip_x.saturating_sub(fdtd_cfg.glottis_x) as f32) * fdtd_cfg.dx;
        let delay_samples = ((path_m / fdtd_cfg.sound_speed.max(10.0)) * sample_rate_hz)
            .round()
            .max(0.0) as usize;
        let fdtd_copy = fdtd_audio.to_vec();
        for (idx, dst) in fdtd_audio.iter_mut().enumerate() {
            let fdtd_s = fdtd_copy.get(idx + delay_samples).copied().unwrap_or(0.0);
            let core_s = core_audio.get(idx).copied().unwrap_or(0.0);
            *dst = soft_limit_unit((1.0 - hybrid_mix) * fdtd_s + hybrid_mix * core_s);
        }
    }
}

/// Strictly linear below `0.90`, asymptotically soft-limited inside `(-0.98, 0.98)` above `0.90`.
#[inline]
fn soft_limit_unit(sample: f32) -> f32 {
    if !sample.is_finite() {
        return 0.0;
    }
    let abs_s = sample.abs();
    if abs_s <= 0.90 {
        sample
    } else {
        sample.signum() * (0.90 + 0.08 * ((abs_s - 0.90) / 0.08).tanh())
    }
}

/// Evaluates the exact quadratic outer PML damping profile matching `fdtd_2d.wgsl`.
#[inline]
fn fdtd_pml_damping(col: usize, row: usize, width: usize, height: usize) -> f32 {
    const PML_CELLS: f32 = 8.0;
    let dist_x = col.min(width.saturating_sub(1).saturating_sub(col)) as f32;
    let dist_y = row.min(height.saturating_sub(1).saturating_sub(row)) as f32;
    let dist = dist_x.min(dist_y);
    if dist >= PML_CELLS {
        return 0.0;
    }
    let ratio = (PML_CELLS - dist) / PML_CELLS;
    0.35 * ratio * ratio
}

/// Pure-Rust 2D staggered Yee FDTD reference solver mirroring `fdtd_2d.wgsl` with precomputed
/// inverse wall/PML damping tables and active per-row column spans.
struct CpuFdtd2dSolver {
    config: GpuFdtd2dConfig,
    pressure: Vec<f32>,
    vel_x: Vec<f32>,
    vel_y: Vec<f32>,
    damp_p: Vec<f32>,
    damp_x: Vec<f32>,
    damp_y: Vec<f32>,
    row_spans: Vec<(usize, usize)>,
}

impl CpuFdtd2dSolver {
    fn new(config: GpuFdtd2dConfig, wall_mask: &[f32]) -> Self {
        let width = config.width.max(1) as usize;
        let height = config.height.max(1) as usize;
        let cells = width * height;
        let mut solver = Self {
            config,
            pressure: vec![0.0; cells],
            vel_x: vec![0.0; cells],
            vel_y: vec![0.0; cells],
            damp_p: vec![0.0; cells],
            damp_x: vec![0.0; cells],
            damp_y: vec![0.0; cells],
            row_spans: vec![(0, 0); height],
        };
        solver.update_mask(wall_mask);
        solver
    }

    fn set_secondary_source(&mut self, coord_x: u32, coord_y: u32) {
        self.config.syrinx_x = coord_x.min(self.config.width.saturating_sub(1));
        self.config.syrinx_y = coord_y.min(self.config.height.saturating_sub(1));
    }

    fn update_mask(&mut self, wall_mask: &[f32]) {
        let width = self.config.width.max(1) as usize;
        let height = self.config.height.max(1) as usize;

        for row in 0..height {
            let row_base = row * width;
            let mut min_col = width;
            let mut max_col = 0_usize;

            for col in 0..width {
                let idx = row_base + col;
                let pml = fdtd_pml_damping(col, row, width, height);
                let mask_c = wall_mask.get(idx).copied().unwrap_or(1.0);

                if col + 1 < width {
                    let mask_nx = mask_c.max(wall_mask.get(idx + 1).copied().unwrap_or(1.0));
                    if mask_nx >= 0.99 {
                        self.damp_x[idx] = 0.0;
                        self.vel_x[idx] = 0.0;
                    } else {
                        self.damp_x[idx] = 1.0 / (1.0 + pml + mask_nx * 0.45);
                    }
                } else {
                    self.damp_x[idx] = 0.0;
                    self.vel_x[idx] = 0.0;
                }

                if row + 1 < height {
                    let mask_ny = mask_c.max(wall_mask.get(idx + width).copied().unwrap_or(1.0));
                    if mask_ny >= 0.99 {
                        self.damp_y[idx] = 0.0;
                        self.vel_y[idx] = 0.0;
                    } else {
                        self.damp_y[idx] = 1.0 / (1.0 + pml + mask_ny * 0.45);
                    }
                } else {
                    self.damp_y[idx] = 0.0;
                    self.vel_y[idx] = 0.0;
                }

                if col == 0 || row == 0 || col + 1 >= width || row + 1 >= height || mask_c >= 0.99 {
                    self.damp_p[idx] = 0.0;
                    self.pressure[idx] = 0.0;
                } else {
                    self.damp_p[idx] = 1.0 / (1.0 + pml + mask_c * 0.45);
                }

                if self.damp_p[idx] > 0.0 || self.damp_x[idx] > 0.0 || self.damp_y[idx] > 0.0 {
                    min_col = min_col.min(col);
                    max_col = max_col.max(col + 1);
                }
            }

            self.row_spans[row] = if min_col < max_col {
                (min_col, max_col)
            } else {
                (0, 0)
            };
        }
    }

    fn run_steps(&mut self, glottis_exc: &[f32], turbulence_exc: &[f32]) -> Vec<f32> {
        let width = self.config.width.max(1) as usize;
        let height = self.config.height.max(1) as usize;
        let vel_coeff = self.config.dt_over_rho_dx();
        let pressure_coeff = self.config.c2_dt_over_dx();

        let max_row = self.config.height.saturating_sub(1);
        let max_col = self.config.width.saturating_sub(1);
        let glottis_idx = (self.config.glottis_y.min(max_row) as usize) * width
            + (self.config.glottis_x.min(max_col) as usize);
        let turb_idx = (self.config.syrinx_y.min(max_row) as usize) * width
            + (self.config.syrinx_x.min(max_col) as usize);
        let lip_idx = (self.config.lip_y.min(max_row) as usize) * width
            + (self.config.lip_x.min(max_col) as usize);

        let mut mic_out = Vec::with_capacity(glottis_exc.len());
        for (&glottis_sample, &turb_sample) in glottis_exc.iter().zip(turbulence_exc) {
            // 1. Staggered particle velocity update.
            for row in 0..height {
                let (x_lo, x_hi) = self.row_spans[row];
                if x_lo >= x_hi {
                    continue;
                }
                let row_base = row * width;
                let vel_x_end = x_hi.min(width - 1);
                if row + 1 < height {
                    for col in x_lo..vel_x_end {
                        let idx = row_base + col;
                        let p_cur = self.pressure[idx];
                        self.vel_x[idx] = (self.vel_x[idx]
                            - vel_coeff * (self.pressure[idx + 1] - p_cur))
                            * self.damp_x[idx];
                        self.vel_y[idx] = (self.vel_y[idx]
                            - vel_coeff * (self.pressure[idx + width] - p_cur))
                            * self.damp_y[idx];
                    }
                    if x_hi == width {
                        let idx = row_base + width - 1;
                        self.vel_y[idx] = (self.vel_y[idx]
                            - vel_coeff * (self.pressure[idx + width] - self.pressure[idx]))
                            * self.damp_y[idx];
                    }
                } else {
                    for col in x_lo..vel_x_end {
                        let idx = row_base + col;
                        self.vel_x[idx] = (self.vel_x[idx]
                            - vel_coeff * (self.pressure[idx + 1] - self.pressure[idx]))
                            * self.damp_x[idx];
                    }
                }
            }

            // 2. Acoustic pressure divergence update.
            for row in 1..height.saturating_sub(1) {
                let (x_lo, x_hi) = self.row_spans[row];
                if x_lo >= x_hi {
                    continue;
                }
                let row_base = row * width;
                let press_x_start = x_lo.max(1);
                let press_x_end = x_hi.min(width - 1);
                for col in press_x_start..press_x_end {
                    let idx = row_base + col;
                    let div_u = (self.vel_x[idx] - self.vel_x[idx - 1])
                        + (self.vel_y[idx] - self.vel_y[idx - width]);
                    self.pressure[idx] =
                        (self.pressure[idx] - pressure_coeff * div_u) * self.damp_p[idx];
                }
            }

            // 3. Soft glottal + oral constriction acoustic sources.
            if self.damp_p[glottis_idx] > 0.0 {
                self.pressure[glottis_idx] += glottis_sample;
            }
            if turb_sample.abs() > 0.0 && self.damp_p[turb_idx] > 0.0 {
                self.pressure[turb_idx] += turb_sample;
            }

            mic_out.push(self.pressure[lip_idx]);
        }

        mic_out
    }
}

/// Active 2D FDTD execution engine preferring live `wgpu` compute with seamless CPU fallback.
enum Fdtd2dRunner {
    #[cfg(feature = "wgpu-backend")]
    Gpu(Box<backend::GpuFdtd2dEngine>),
    Cpu(Box<CpuFdtd2dSolver>),
}

impl Fdtd2dRunner {
    fn new(config: GpuFdtd2dConfig, wall_mask: &[f32]) -> Self {
        #[cfg(feature = "wgpu-backend")]
        if let Ok(engine) = backend::GpuFdtd2dEngine::new_headless(config, wall_mask) {
            return Self::Gpu(Box::new(engine));
        }
        Self::Cpu(Box::new(CpuFdtd2dSolver::new(config, wall_mask)))
    }

    fn update_geometry(&mut self, wall_mask: &[f32], turb_x: u32, turb_y: u32) {
        match self {
            #[cfg(feature = "wgpu-backend")]
            Self::Gpu(engine) => {
                engine.update_wall_mask(wall_mask);
                engine.set_secondary_source(turb_x, turb_y);
            }
            Self::Cpu(cpu) => {
                cpu.update_mask(wall_mask);
                cpu.set_secondary_source(turb_x, turb_y);
            }
        }
    }

    fn run_chunk(&mut self, glottis_exc: &[f32], turbulence_exc: &[f32]) -> Vec<f32> {
        match self {
            #[cfg(feature = "wgpu-backend")]
            Self::Gpu(engine) => engine
                .run_steps_dual_source(glottis_exc, turbulence_exc)
                .unwrap_or_else(|_| vec![0.0; glottis_exc.len()]),
            Self::Cpu(cpu) => cpu.run_steps(glottis_exc, turbulence_exc),
        }
    }
}

#[cfg(feature = "wgpu-backend")]
pub mod backend {
    //! `wgpu` runtime adapter, shader compilation, buffer allocation, and compute pipeline setup.

    use std::future::Future;
    use std::pin::pin;
    use std::sync::{Arc, mpsc};
    use std::task::{Context, Poll, Wake, Waker};
    use std::thread::{self, Thread};

    use super::{FDTD_2D_WGSL, GpuFdtd2dConfig, GpuTractConfig, WAVEGUIDE_1D_WGSL};

    struct ThreadWaker(Thread);

    impl Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }

    /// Synchronously drives a `Future` to completion on the current thread using `thread::park`.
    fn block_on<F: Future>(future: F) -> F::Output {
        let mut pinned = pin!(future);
        let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
        let mut cx = Context::from_waker(&waker);
        loop {
            match pinned.as_mut().poll(&mut cx) {
                Poll::Ready(output) => return output,
                Poll::Pending => thread::park(),
            }
        }
    }

    /// Requests a default headless `wgpu` adapter and logical device/queue.
    fn request_headless_device() -> Result<(wgpu::Device, wgpu::Queue), String> {
        let instance = wgpu::Instance::default();
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .or_else(|| {
            block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            }))
        })
        .ok_or_else(|| String::from("no compatible wgpu adapter available"))?;

        let adapter_limits = adapter.limits();
        if adapter_limits.max_storage_buffers_per_shader_stage < 12 {
            return Err(format!(
                "wgpu adapter only supports {} storage buffers per shader stage (need 12)",
                adapter_limits.max_storage_buffers_per_shader_stage
            ));
        }

        let required_limits = wgpu::Limits {
            max_storage_buffers_per_shader_stage: 12,
            ..wgpu::Limits::default()
        };

        block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("glottis_gpu_headless_device"),
                required_features: wgpu::Features::empty(),
                required_limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|err| format!("failed to request wgpu device: {err}"))
    }

    /// Synchronously maps a `MAP_READ` staging buffer and copies `count` little-endian `f32`s.
    fn read_back_f32(
        device: &wgpu::Device,
        staging: &wgpu::Buffer,
        count: usize,
    ) -> Result<Vec<f32>, String> {
        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => return Err(format!("failed to map GPU readback buffer: {err}")),
            Err(err) => return Err(format!("GPU readback callback channel closed: {err}")),
        }

        let mapped = slice.get_mapped_range();
        let mut out = Vec::with_capacity(count);
        for &chunk in mapped.as_chunks::<4>().0.iter().take(count) {
            out.push(f32::from_le_bytes(chunk));
        }
        drop(mapped);
        staging.unmap();
        Ok(out)
    }

    /// Converts a slice of `f32` values into little-endian bytes without `unsafe`.
    fn f32_slice_to_bytes(values: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    /// Creates a `wgpu` buffer with the given label, size in bytes, and usage flags.
    fn create_buffer(
        device: &wgpu::Device,
        label: &str,
        size: u64,
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(4),
            usage,
            mapped_at_creation: false,
        })
    }

    /// Helper for a `wgpu::BindGroupLayoutEntry` targeting compute shaders.
    const fn compute_buffer_entry(
        binding: u32,
        ty: wgpu::BufferBindingType,
    ) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    /// Compiled `wgpu` compute pipeline and ping-pong buffers for the 1D branched vocal-tract waveguide.
    pub struct GpuWaveguideEngine {
        /// Active `wgpu` device.
        pub device: wgpu::Device,
        /// Active `wgpu` command queue.
        pub queue: wgpu::Queue,
        /// Compiled 1D waveguide compute pipeline.
        pub pipeline: wgpu::ComputePipeline,
        /// Bind group layout for `waveguide_1d.wgsl`.
        pub bind_group_layout: wgpu::BindGroupLayout,
        /// Dispatch configuration.
        pub config: GpuTractConfig,
        /// Uniform buffer holding `Params`.
        pub params_buffer: wgpu::Buffer,
        /// Storage buffer holding main vocal-tract cross-sectional areas.
        pub areas_buffer: wgpu::Buffer,
        /// Storage buffer holding per-voice glottal excitation samples.
        pub excitation_buffer: wgpu::Buffer,
        /// Ping-pong main tract forward wave buffer A.
        pub fwd_a: wgpu::Buffer,
        /// Ping-pong main tract backward wave buffer A.
        pub bwd_a: wgpu::Buffer,
        /// Ping-pong main tract forward wave buffer B.
        pub fwd_b: wgpu::Buffer,
        /// Ping-pong main tract backward wave buffer B.
        pub bwd_b: wgpu::Buffer,
        /// Output buffer holding per-voice combined lip + nostril pressure taps.
        pub lip_output_buffer: wgpu::Buffer,
        /// Storage buffer holding branching nasal-cavity cross-sectional areas.
        pub nasal_areas_buffer: wgpu::Buffer,
        /// Ping-pong nasal forward wave buffer A.
        pub nasal_fwd_a: wgpu::Buffer,
        /// Ping-pong nasal backward wave buffer A.
        pub nasal_bwd_a: wgpu::Buffer,
        /// Ping-pong nasal forward wave buffer B.
        pub nasal_fwd_b: wgpu::Buffer,
        /// Ping-pong nasal backward wave buffer B.
        pub nasal_bwd_b: wgpu::Buffer,
        bind_group_ab: wgpu::BindGroup,
        bind_group_ba: wgpu::BindGroup,
        parity: bool,
    }

    impl GpuWaveguideEngine {
        /// Requests a default headless `wgpu` adapter and device, then builds the 1D waveguide engine.
        ///
        /// # Errors
        /// Returns an error if no compatible `wgpu` adapter or logical device is available.
        pub fn new_headless(config: GpuTractConfig) -> Result<Self, String> {
            let (device, queue) = request_headless_device()?;
            Ok(Self::from_device(device, queue, config))
        }

        /// Compiles the WGSL waveguide compute shader and allocates ping-pong storage buffers
        /// against an existing `wgpu` device and queue.
        #[must_use]
        #[allow(clippy::similar_names)]
        pub fn from_device(
            device: wgpu::Device,
            queue: wgpu::Queue,
            config: GpuTractConfig,
        ) -> Self {
            let bind_group_layout = Self::create_layout(&device);
            let pipeline = Self::create_pipeline(&device, &bind_group_layout);

            let batch = u64::from(config.batch_size.max(1));
            let tract_bytes = batch * u64::from(config.tract_segments.max(2)) * 4;
            let nasal_bytes = batch * u64::from(config.nasal_segments.max(2)) * 4;
            let voice_bytes = batch * 4;

            let rw_storage = wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC;
            let ro_storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;

            let params_buffer = create_buffer(
                &device,
                "waveguide_params",
                32,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            queue.write_buffer(&params_buffer, 0, &config.to_uniform_bytes());

            let areas_buffer = create_buffer(&device, "waveguide_areas", tract_bytes, ro_storage);
            let excitation_buffer =
                create_buffer(&device, "waveguide_excitation", voice_bytes, ro_storage);
            let fwd_a = create_buffer(&device, "waveguide_fwd_a", tract_bytes, rw_storage);
            let bwd_a = create_buffer(&device, "waveguide_bwd_a", tract_bytes, rw_storage);
            let fwd_b = create_buffer(&device, "waveguide_fwd_b", tract_bytes, rw_storage);
            let bwd_b = create_buffer(&device, "waveguide_bwd_b", tract_bytes, rw_storage);
            let lip_output_buffer =
                create_buffer(&device, "waveguide_lip_out", voice_bytes, rw_storage);
            let nasal_areas_buffer =
                create_buffer(&device, "waveguide_nasal_areas", nasal_bytes, ro_storage);
            let nasal_fwd_a =
                create_buffer(&device, "waveguide_nasal_fwd_a", nasal_bytes, rw_storage);
            let nasal_bwd_a =
                create_buffer(&device, "waveguide_nasal_bwd_a", nasal_bytes, rw_storage);
            let nasal_fwd_b =
                create_buffer(&device, "waveguide_nasal_fwd_b", nasal_bytes, rw_storage);
            let nasal_bwd_b =
                create_buffer(&device, "waveguide_nasal_bwd_b", nasal_bytes, rw_storage);

            let bind_group_ab = Self::create_bind_group(
                &device,
                &bind_group_layout,
                "waveguide_bg_ab",
                [
                    &params_buffer,
                    &areas_buffer,
                    &excitation_buffer,
                    &fwd_a,
                    &bwd_a,
                    &fwd_b,
                    &bwd_b,
                    &lip_output_buffer,
                    &nasal_areas_buffer,
                    &nasal_fwd_a,
                    &nasal_bwd_a,
                    &nasal_fwd_b,
                    &nasal_bwd_b,
                ],
            );
            let bind_group_ba = Self::create_bind_group(
                &device,
                &bind_group_layout,
                "waveguide_bg_ba",
                [
                    &params_buffer,
                    &areas_buffer,
                    &excitation_buffer,
                    &fwd_b,
                    &bwd_b,
                    &fwd_a,
                    &bwd_a,
                    &lip_output_buffer,
                    &nasal_areas_buffer,
                    &nasal_fwd_b,
                    &nasal_bwd_b,
                    &nasal_fwd_a,
                    &nasal_bwd_a,
                ],
            );

            Self {
                device,
                queue,
                pipeline,
                bind_group_layout,
                config,
                params_buffer,
                areas_buffer,
                excitation_buffer,
                fwd_a,
                bwd_a,
                fwd_b,
                bwd_b,
                lip_output_buffer,
                nasal_areas_buffer,
                nasal_fwd_a,
                nasal_bwd_a,
                nasal_fwd_b,
                nasal_bwd_b,
                bind_group_ab,
                bind_group_ba,
                parity: false,
            }
        }

        fn create_pipeline(
            device: &wgpu::Device,
            bind_group_layout: &wgpu::BindGroupLayout,
        ) -> wgpu::ComputePipeline {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("glottis_waveguide_1d"),
                source: wgpu::ShaderSource::Wgsl(WAVEGUIDE_1D_WGSL.into()),
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("glottis_waveguide_1d_pipeline_layout"),
                bind_group_layouts: &[bind_group_layout],
                push_constant_ranges: &[],
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("glottis_waveguide_1d_pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("step_waveguide"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        }

        /// Encodes one 1D branched waveguide compute dispatch and flips the ping-pong state.
        pub fn step(&mut self, encoder: &mut wgpu::CommandEncoder) {
            let bind_group = if self.parity {
                &self.bind_group_ba
            } else {
                &self.bind_group_ab
            };
            let workgroups = self.config.batch_size.div_ceil(64).max(1);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("glottis_waveguide_1d_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            self.parity = !self.parity;
        }

        /// Runs `excitations_per_step.len()` batched 1D branched waveguide steps on the GPU
        /// using ping-pong state buffers and reads back `lip_output` per voice per step.
        ///
        /// The returned nested vector is indexed as `output[step][voice]`.
        ///
        /// # Errors
        /// Returns an error if input slice lengths do not match `self.config` or if GPU
        /// readback buffer mapping fails.
        pub fn run_batch(
            &mut self,
            areas: &[f32],
            nasal_areas: &[f32],
            excitations_per_step: &[Vec<f32>],
        ) -> Result<Vec<Vec<f32>>, String> {
            let batch = self.config.batch_size.max(1) as usize;
            let tract_len = self.config.tract_segments.max(2) as usize;
            let nasal_len = self.config.nasal_segments.max(2) as usize;

            let expected_areas = batch * tract_len;
            if areas.len() != expected_areas {
                return Err(format!(
                    "expected {expected_areas} tract area samples, got {}",
                    areas.len()
                ));
            }
            let expected_nasal = batch * nasal_len;
            if nasal_areas.len() != expected_nasal {
                return Err(format!(
                    "expected {expected_nasal} nasal area samples, got {}",
                    nasal_areas.len()
                ));
            }
            if excitations_per_step.is_empty() {
                return Ok(Vec::new());
            }
            for (step_idx, step_exc) in excitations_per_step.iter().enumerate() {
                if step_exc.len() != batch {
                    return Err(format!(
                        "expected {batch} excitation samples at step {step_idx}, got {}",
                        step_exc.len()
                    ));
                }
            }

            let num_steps = excitations_per_step.len();
            let total_samples = num_steps * batch;
            let voice_bytes = (batch as u64) * 4;
            let total_bytes = (total_samples as u64) * 4;

            // Upload latest uniform params, geometry, and packed per-step excitations.
            self.queue
                .write_buffer(&self.params_buffer, 0, &self.config.to_uniform_bytes());
            self.queue
                .write_buffer(&self.areas_buffer, 0, &f32_slice_to_bytes(areas));
            self.queue.write_buffer(
                &self.nasal_areas_buffer,
                0,
                &f32_slice_to_bytes(nasal_areas),
            );

            let mut packed_exc = Vec::with_capacity(total_samples);
            for step_exc in excitations_per_step {
                packed_exc.extend_from_slice(step_exc);
            }
            let exc_staging = create_buffer(
                &self.device,
                "waveguide_exc_staging",
                total_bytes,
                wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            );
            self.queue
                .write_buffer(&exc_staging, 0, &f32_slice_to_bytes(&packed_exc));

            let readback_buffer = create_buffer(
                &self.device,
                "waveguide_lip_readback",
                total_bytes,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            );

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("glottis_waveguide_1d_batch_encoder"),
                });

            // Reset ping-pong wave state so each batch starts from acoustic silence.
            encoder.clear_buffer(&self.fwd_a, 0, None);
            encoder.clear_buffer(&self.bwd_a, 0, None);
            encoder.clear_buffer(&self.fwd_b, 0, None);
            encoder.clear_buffer(&self.bwd_b, 0, None);
            encoder.clear_buffer(&self.nasal_fwd_a, 0, None);
            encoder.clear_buffer(&self.nasal_bwd_a, 0, None);
            encoder.clear_buffer(&self.nasal_fwd_b, 0, None);
            encoder.clear_buffer(&self.nasal_bwd_b, 0, None);
            self.parity = false;

            for step_idx in 0..num_steps {
                let offset = (step_idx as u64) * voice_bytes;
                encoder.copy_buffer_to_buffer(
                    &exc_staging,
                    offset,
                    &self.excitation_buffer,
                    0,
                    voice_bytes,
                );
                self.step(&mut encoder);
                encoder.copy_buffer_to_buffer(
                    &self.lip_output_buffer,
                    0,
                    &readback_buffer,
                    offset,
                    voice_bytes,
                );
            }

            self.queue.submit(Some(encoder.finish()));

            let flat = read_back_f32(&self.device, &readback_buffer, total_samples)?;
            let mut outputs = Vec::with_capacity(num_steps);
            for chunk in flat.chunks_exact(batch) {
                outputs.push(chunk.to_vec());
            }
            Ok(outputs)
        }

        fn create_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
            let ro = wgpu::BufferBindingType::Storage { read_only: true };
            let rw = wgpu::BufferBindingType::Storage { read_only: false };
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("glottis_waveguide_1d_layout"),
                entries: &[
                    compute_buffer_entry(0, wgpu::BufferBindingType::Uniform),
                    compute_buffer_entry(1, ro),
                    compute_buffer_entry(2, ro),
                    compute_buffer_entry(3, rw),
                    compute_buffer_entry(4, rw),
                    compute_buffer_entry(5, rw),
                    compute_buffer_entry(6, rw),
                    compute_buffer_entry(7, rw),
                    compute_buffer_entry(8, ro),
                    compute_buffer_entry(9, rw),
                    compute_buffer_entry(10, rw),
                    compute_buffer_entry(11, rw),
                    compute_buffer_entry(12, rw),
                ],
            })
        }

        fn create_bind_group(
            device: &wgpu::Device,
            layout: &wgpu::BindGroupLayout,
            label: &str,
            buffers: [&wgpu::Buffer; 13],
        ) -> wgpu::BindGroup {
            let entries: [wgpu::BindGroupEntry<'_>; 13] =
                core::array::from_fn(|i| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: buffers[i].as_entire_binding(),
                });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries,
            })
        }
    }

    /// Compiled `wgpu` compute pipelines and field buffers for the 2D staggered Yee FDTD solver.
    pub struct GpuFdtd2dEngine {
        /// Active `wgpu` device.
        pub device: wgpu::Device,
        /// Active `wgpu` command queue.
        pub queue: wgpu::Queue,
        /// Compute pipeline for `step_velocity`.
        pub velocity_pipeline: wgpu::ComputePipeline,
        /// Compute pipeline for `step_pressure`.
        pub pressure_pipeline: wgpu::ComputePipeline,
        /// Shared bind group layout for both FDTD passes.
        pub bind_group_layout: wgpu::BindGroupLayout,
        /// Active bind group referencing the field and parameter buffers.
        pub bind_group: wgpu::BindGroup,
        /// Grid and physical simulation configuration.
        pub config: GpuFdtd2dConfig,
        /// Uniform buffer holding `FdtdParams`.
        pub params_buffer: wgpu::Buffer,
        /// Acoustic pressure field buffer `p`.
        pub pressure_buffer: wgpu::Buffer,
        /// Horizontal staggered velocity buffer `ux`.
        pub ux_buffer: wgpu::Buffer,
        /// Vertical staggered velocity buffer `uy`.
        pub uy_buffer: wgpu::Buffer,
        /// Read-only sagittal wall and PML damping mask buffer.
        pub wall_mask_buffer: wgpu::Buffer,
        /// Output microphone tap buffer `mic_out`.
        pub mic_out_buffer: wgpu::Buffer,
    }

    impl GpuFdtd2dEngine {
        /// Requests a default headless `wgpu` adapter and device, then builds the 2D FDTD engine.
        ///
        /// # Errors
        /// Returns an error if no compatible `wgpu` adapter or logical device is available.
        pub fn new_headless(config: GpuFdtd2dConfig, wall_mask: &[f32]) -> Result<Self, String> {
            let (device, queue) = request_headless_device()?;
            Ok(Self::from_device(device, queue, config, wall_mask))
        }

        /// Compiles the 2D FDTD compute shader, allocates field buffers, and uploads `wall_mask`.
        #[must_use]
        #[allow(clippy::similar_names)]
        pub fn from_device(
            device: wgpu::Device,
            queue: wgpu::Queue,
            config: GpuFdtd2dConfig,
            wall_mask: &[f32],
        ) -> Self {
            let (bind_group_layout, velocity_pipeline, pressure_pipeline) =
                Self::create_pipelines(&device);

            let cell_count = u64::from(config.width.max(1)) * u64::from(config.height.max(1));
            let field_bytes = cell_count * 4;
            let rw_storage = wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC;
            let ro_storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;

            let params_buffer = create_buffer(
                &device,
                "fdtd_2d_params",
                64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            queue.write_buffer(&params_buffer, 0, &config.to_uniform_bytes(0.0));

            let pressure_buffer = create_buffer(&device, "fdtd_2d_p", field_bytes, rw_storage);
            let ux_buffer = create_buffer(&device, "fdtd_2d_ux", field_bytes, rw_storage);
            let uy_buffer = create_buffer(&device, "fdtd_2d_uy", field_bytes, rw_storage);
            let wall_mask_buffer =
                create_buffer(&device, "fdtd_2d_wall_mask", field_bytes, ro_storage);
            let mic_out_buffer = create_buffer(&device, "fdtd_2d_mic_out", 4, rw_storage);

            let mask_bytes = f32_slice_to_bytes(wall_mask);
            let upload_len = mask_bytes.len().min(field_bytes as usize);
            if upload_len > 0 {
                queue.write_buffer(&wall_mask_buffer, 0, &mask_bytes[..upload_len]);
            }

            let bind_group = Self::create_bind_group(
                &device,
                &bind_group_layout,
                [
                    &params_buffer,
                    &pressure_buffer,
                    &ux_buffer,
                    &uy_buffer,
                    &wall_mask_buffer,
                    &mic_out_buffer,
                ],
            );

            Self {
                device,
                queue,
                velocity_pipeline,
                pressure_pipeline,
                bind_group_layout,
                bind_group,
                config,
                params_buffer,
                pressure_buffer,
                ux_buffer,
                uy_buffer,
                wall_mask_buffer,
                mic_out_buffer,
            }
        }

        fn create_pipelines(
            device: &wgpu::Device,
        ) -> (
            wgpu::BindGroupLayout,
            wgpu::ComputePipeline,
            wgpu::ComputePipeline,
        ) {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("glottis_fdtd_2d"),
                source: wgpu::ShaderSource::Wgsl(FDTD_2D_WGSL.into()),
            });
            let ro = wgpu::BufferBindingType::Storage { read_only: true };
            let rw = wgpu::BufferBindingType::Storage { read_only: false };
            let bind_group_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("glottis_fdtd_2d_layout"),
                    entries: &[
                        compute_buffer_entry(0, wgpu::BufferBindingType::Uniform),
                        compute_buffer_entry(1, rw),
                        compute_buffer_entry(2, rw),
                        compute_buffer_entry(3, rw),
                        compute_buffer_entry(4, ro),
                        compute_buffer_entry(5, rw),
                    ],
                });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("glottis_fdtd_2d_pipeline_layout"),
                bind_group_layouts: &[&bind_group_layout],
                push_constant_ranges: &[],
            });
            let velocity_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("glottis_fdtd_2d_velocity"),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some("step_velocity"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });
            let pressure_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("glottis_fdtd_2d_pressure"),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some("step_pressure"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });
            (bind_group_layout, velocity_pipeline, pressure_pipeline)
        }

        fn create_bind_group(
            device: &wgpu::Device,
            layout: &wgpu::BindGroupLayout,
            buffers: [&wgpu::Buffer; 6],
        ) -> wgpu::BindGroup {
            let entries: [wgpu::BindGroupEntry<'_>; 6] =
                core::array::from_fn(|i| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: buffers[i].as_entire_binding(),
                });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("glottis_fdtd_2d_bg"),
                layout,
                entries: &entries,
            })
        }

        /// Updates the uniform buffer with the latest primary glottal excitation sample.
        pub fn update_excitation(&self, glottis_excitation: f32) {
            self.update_excitations(glottis_excitation, 0.0);
        }

        /// Updates the uniform buffer with both primary glottal and secondary syrinx excitation samples.
        pub fn update_excitations(&self, glottis_excitation: f32, syrinx_excitation: f32) {
            self.queue.write_buffer(
                &self.params_buffer,
                0,
                &self
                    .config
                    .to_uniform_bytes_dual(glottis_excitation, syrinx_excitation),
            );
        }

        /// Uploads an updated sagittal wall/PML mask of length `width * height` to the GPU
        /// without resetting live acoustic pressure and velocity fields, enabling continuous
        /// time-varying vocal-tract aperture articulation across control hops.
        pub fn update_wall_mask(&self, wall_mask: &[f32]) {
            let cell_count =
                (self.config.width.max(1) as usize) * (self.config.height.max(1) as usize);
            let mask_bytes = f32_slice_to_bytes(wall_mask);
            let upload_len = mask_bytes.len().min(cell_count * 4);
            if upload_len > 0 {
                self.queue
                    .write_buffer(&self.wall_mask_buffer, 0, &mask_bytes[..upload_len]);
            }
        }

        /// Updates the secondary acoustic source grid coordinate `(syrinx_x, syrinx_y)` used for
        /// oral constriction turbulence or dual-source syrinx excitation on subsequent steps.
        pub fn set_secondary_source(&mut self, coord_x: u32, coord_y: u32) {
            self.config.syrinx_x = coord_x.min(self.config.width.saturating_sub(1));
            self.config.syrinx_y = coord_y.min(self.config.height.saturating_sub(1));
        }

        /// Encodes one full Yee FDTD time step (`step_velocity` followed by `step_pressure`).
        pub fn step(&self, encoder: &mut wgpu::CommandEncoder) {
            let wg_x = self.config.width.div_ceil(8).max(1);
            let wg_y = self.config.height.div_ceil(8).max(1);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("glottis_fdtd_2d_velocity_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.velocity_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("glottis_fdtd_2d_pressure_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pressure_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
        }

        /// Runs `excitations.len()` single-source 2D Yee FDTD time steps on the GPU and reads
        /// back the `mic_out` acoustic pressure waveform.
        ///
        /// # Errors
        /// Returns an error if GPU readback buffer mapping fails.
        pub fn run_steps(&mut self, excitations: &[f32]) -> Result<Vec<f32>, String> {
            self.run_steps_impl(excitations, None)
        }

        /// Runs `glottis_exc.len()` dual-source 2D Yee FDTD time steps on the GPU (driving both
        /// the glottal source and the secondary avian syrinx / constriction source) and reads
        /// back the `mic_out` acoustic pressure waveform.
        ///
        /// # Errors
        /// Returns an error if `glottis_exc.len() != syrinx_exc.len()` or if GPU readback
        /// buffer mapping fails.
        pub fn run_steps_dual_source(
            &mut self,
            glottis_exc: &[f32],
            syrinx_exc: &[f32],
        ) -> Result<Vec<f32>, String> {
            if glottis_exc.len() != syrinx_exc.len() {
                return Err(format!(
                    "glottis_exc length ({}) must match syrinx_exc length ({})",
                    glottis_exc.len(),
                    syrinx_exc.len()
                ));
            }
            self.run_steps_impl(glottis_exc, Some(syrinx_exc))
        }

        /// Alias for [`Self::run_steps`], retained for backwards compatibility.
        ///
        /// # Errors
        /// Returns an error if GPU readback buffer mapping fails.
        pub fn synthesize_steps(&mut self, excitations: &[f32]) -> Result<Vec<f32>, String> {
            self.run_steps(excitations)
        }

        fn run_steps_impl(
            &mut self,
            glottis_exc: &[f32],
            syrinx_exc: Option<&[f32]>,
        ) -> Result<Vec<f32>, String> {
            if glottis_exc.is_empty() {
                return Ok(Vec::new());
            }

            let num_steps = glottis_exc.len();
            let params_stride = 64_u64;
            let params_staging_bytes = (num_steps as u64) * params_stride;
            let readback_bytes = (num_steps as u64) * 4;

            let mut packed_params = Vec::with_capacity(num_steps * 64);
            for (idx, &g_exc) in glottis_exc.iter().enumerate() {
                let s_exc = syrinx_exc.map_or(0.0, |slice| slice[idx]);
                packed_params.extend_from_slice(&self.config.to_uniform_bytes_dual(g_exc, s_exc));
            }
            let params_staging = create_buffer(
                &self.device,
                "fdtd_2d_params_staging",
                params_staging_bytes,
                wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            );
            self.queue.write_buffer(&params_staging, 0, &packed_params);

            let readback_buffer = create_buffer(
                &self.device,
                "fdtd_2d_mic_readback",
                readback_bytes,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            );

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("glottis_fdtd_2d_synth_encoder"),
                });

            for step_idx in 0..num_steps {
                let param_offset = (step_idx as u64) * params_stride;
                let mic_offset = (step_idx as u64) * 4;
                encoder.copy_buffer_to_buffer(
                    &params_staging,
                    param_offset,
                    &self.params_buffer,
                    0,
                    params_stride,
                );
                self.step(&mut encoder);
                encoder.copy_buffer_to_buffer(
                    &self.mic_out_buffer,
                    0,
                    &readback_buffer,
                    mic_offset,
                    4,
                );
            }

            self.queue.submit(Some(encoder.finish()));
            read_back_f32(&self.device, &readback_buffer, num_steps)
        }
    }
}

#[cfg(test)]
pub(crate) fn acquire_gpu_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waveguide_1d_wgsl_contains_nasal_branch_and_entry_point() {
        assert!(WAVEGUIDE_1D_WGSL.contains("@compute"));
        assert!(WAVEGUIDE_1D_WGSL.contains("fn step_waveguide"));
        assert!(WAVEGUIDE_1D_WGSL.contains("velum_index"));
        assert!(WAVEGUIDE_1D_WGSL.contains("nasal_segments"));
        assert!(WAVEGUIDE_1D_WGSL.contains("velum_open"));
        assert!(WAVEGUIDE_1D_WGSL.contains("nasal_areas"));
        assert!(WAVEGUIDE_1D_WGSL.contains("nasal_fwd_in"));
        assert!(WAVEGUIDE_1D_WGSL.contains("nasal_bwd_out"));
    }

    #[test]
    fn fdtd_2d_wgsl_contains_yee_entry_points_and_buffers() {
        assert!(FDTD_2D_WGSL.contains("struct FdtdParams"));
        assert!(FDTD_2D_WGSL.contains("fn step_velocity"));
        assert!(FDTD_2D_WGSL.contains("fn step_pressure"));
        assert!(FDTD_2D_WGSL.contains("wall_mask"));
        assert!(FDTD_2D_WGSL.contains("mic_out"));
        assert!(FDTD_2D_WGSL.contains("c2_dt_over_dx"));
        assert!(FDTD_2D_WGSL.contains("dt_over_rho_dx"));
        assert!(FDTD_2D_WGSL.contains("syrinx_x"));
        assert!(FDTD_2D_WGSL.contains("syrinx_y"));
        assert!(FDTD_2D_WGSL.contains("syrinx_excitation"));
    }

    #[test]
    fn build_sagittal_mask_has_air_corridor_piriform_fossa_and_pml_border() {
        let width = 128;
        let height = 64;
        let areas = vec![2.2_f32; 44];

        let mask_no_fossa = build_sagittal_mask(width, height, &areas, false);
        let mask_with_fossa = build_sagittal_mask(width, height, &areas, true);

        assert_eq!(mask_no_fossa.len(), width * height);
        assert_eq!(mask_with_fossa.len(), width * height);

        // Air corridor along the vocal-tract centerline from glottis through lips.
        let center_y = height / 2;
        for x in 10..95 {
            assert!(
                mask_with_fossa[center_y * width + x] == 0.0,
                "expected open air along centerline at x={x}"
            );
        }

        // Piriform fossa adds an extra air pocket near the larynx (10%-24% of tract).
        let air_cells_without = mask_no_fossa.iter().filter(|&&v| v == 0.0).count();
        let air_cells_with = mask_with_fossa.iter().filter(|&&v| v == 0.0).count();
        assert!(
            air_cells_with > air_cells_without,
            "expected piriform fossa to carve additional pharyngeal air cells ({air_cells_with} vs {air_cells_without})"
        );

        // Outer PML border beyond the lips has smooth non-zero damping in (0.0, 1.0).
        let right_edge = mask_with_fossa[center_y * width + (width - 1)];
        assert!(
            right_edge > 0.0 && right_edge < 1.0,
            "expected smooth PML damping at outer right border, got {right_edge}"
        );
        let top_right_pml = mask_with_fossa[width - 2];
        assert!(
            top_right_pml > 0.0 && top_right_pml < 1.0,
            "expected smooth PML damping at top-right radiation border, got {top_right_pml}"
        );

        // Interior radiation field just outside the lips is open air.
        let open_rad_x = (width * 78) / 100;
        assert_eq!(mask_with_fossa[center_y * width + open_rad_x], 0.0);
    }

    #[test]
    fn uniform_serialization_sizes_match_wgsl_alignment() {
        let tract_cfg = GpuTractConfig::default();
        assert_eq!(tract_cfg.to_uniform_bytes().len(), 32);

        let fdtd_cfg = Fdtd2dConfig::default();
        assert_eq!(fdtd_cfg.to_uniform_bytes(0.5).len(), 64);
        assert_eq!(fdtd_cfg.to_uniform_bytes_dual(0.5, -0.25).len(), 64);
        assert!(fdtd_cfg.c2_dt_over_dx() > 0.0);
        assert!(fdtd_cfg.dt_over_rho_dx() > 0.0);
        assert!(fdtd_cfg.cfl_number() <= 0.5);
    }

    #[test]
    fn fdtd_2d_config_for_gas_enforces_cfl_and_physical_constants() {
        let air = Fdtd2dConfig::for_gas(GasMedium::Air);
        let helium = Fdtd2dConfig::for_gas(GasMedium::Helium);
        let sf6 = Fdtd2dConfig::for_gas(GasMedium::Sf6);
        let trimix = Fdtd2dConfig::for_gas(GasMedium::Trimix);
        let alpine = Fdtd2dConfig::for_gas(GasMedium::ColdAlpine);

        for cfg in [air, helium, sf6, trimix, alpine] {
            let cfl = cfg.cfl_number();
            assert!(
                (cfl - 0.45).abs() < 1e-4,
                "expected CFL ≈ 0.45 for {:?}, got {cfl}",
                cfg.gas_sound_speed_cm_s
            );
            assert!(cfg.c2_dt_over_dx().is_finite() && cfg.c2_dt_over_dx() > 0.0);
            assert!(cfg.dt_over_rho_dx().is_finite() && cfg.dt_over_rho_dx() > 0.0);
        }

        // Helium has much faster speed of sound (smaller CFL dt) and much lower density than SF6.
        assert!((helium.gas_sound_speed_cm_s - 97_000.0).abs() < 1e-2);
        assert!((sf6.gas_sound_speed_cm_s - 13_400.0).abs() < 1e-2);
        assert!(helium.dt < air.dt && air.dt < sf6.dt);
        assert!(
            helium.dt_over_rho_dx() > air.dt_over_rho_dx()
                && air.dt_over_rho_dx() > sf6.dt_over_rho_dx(),
            "expected helium velocity response > air > SF6"
        );
    }

    #[test]
    fn anatomical_sagittal_mask_supports_teeth_cheeks_piriform_and_giant_scale() {
        let cfg = Fdtd2dConfig::default();
        let width = cfg.width as usize;
        let height = cfg.height as usize;
        let center_y = height / 2;
        let areas = vec![2.4_f32; 44];

        let base_opts = SagittalMaskOptions {
            piriform_depth_cm: 0.0,
            dental_incisor_baffle: false,
            cheek_pouch_depth: 0.0,
            giant_scale: 1.0,
        };
        let base = build_anatomical_sagittal_mask(&cfg, &areas, base_opts);
        let with_piriform = build_anatomical_sagittal_mask(
            &cfg,
            &areas,
            SagittalMaskOptions {
                piriform_depth_cm: 2.2,
                ..base_opts
            },
        );
        let with_cheeks = build_anatomical_sagittal_mask(
            &cfg,
            &areas,
            SagittalMaskOptions {
                cheek_pouch_depth: 0.55,
                ..base_opts
            },
        );
        let with_teeth = build_anatomical_sagittal_mask(
            &cfg,
            &areas,
            SagittalMaskOptions {
                dental_incisor_baffle: true,
                ..base_opts
            },
        );
        let giant = build_anatomical_sagittal_mask(
            &cfg,
            &areas,
            SagittalMaskOptions {
                giant_scale: 1.65,
                ..base_opts
            },
        );
        let default_mask =
            build_anatomical_sagittal_mask(&cfg, &areas, SagittalMaskOptions::default());

        assert_eq!(default_mask.len(), width * height);
        assert!(
            default_mask
                .iter()
                .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v))
        );

        // Acoustic centerline remains strictly open air through the dental baffle and lips.
        for x in (cfg.glottis_x as usize)..=(cfg.lip_x as usize) {
            assert_eq!(
                default_mask[center_y * width + x],
                0.0,
                "expected unobstructed centerline at x={x}"
            );
        }

        let count_air = |m: &[f32]| m.iter().filter(|&&v| v == 0.0).count();
        assert!(count_air(&with_piriform) > count_air(&base));
        assert!(count_air(&with_cheeks) > count_air(&base));
        assert!(count_air(&giant) > count_air(&base));
        // Dental incisor baffle protrudes solid enamel obstacles into the anterior airway.
        assert!(
            count_air(&with_teeth) < count_air(&base),
            "expected dental incisor baffle to add solid diffraction cells ({} vs {})",
            count_air(&with_teeth),
            count_air(&base)
        );
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn gpu_fdtd_2d_dual_source_and_gas_medium_execute_cleanly() {
        let _gpu_guard = crate::acquire_gpu_test_lock();
        let mut cfg = Fdtd2dConfig::for_gas(GasMedium::Helium);
        cfg.width = 64;
        cfg.height = 32;
        cfg.dx = 0.004;
        cfg.glottis_x = 5;
        cfg.glottis_y = 16;
        cfg.syrinx_x = 7;
        cfg.syrinx_y = 17;
        cfg.lip_x = 46;
        cfg.lip_y = 16;
        cfg = cfg.with_gas(GasMedium::Helium);

        let areas = vec![2.4_f32; 44];
        let mask = build_anatomical_sagittal_mask(&cfg, &areas, SagittalMaskOptions::default());

        let Ok(mut engine_single) = backend::GpuFdtd2dEngine::new_headless(cfg, &mask) else {
            return;
        };
        let Ok(mut engine_dual) = backend::GpuFdtd2dEngine::new_headless(cfg, &mask) else {
            return;
        };

        let steps = 240_usize;
        let mut glottis_exc = vec![0.0_f32; steps];
        let mut syrinx_exc = vec![0.0_f32; steps];
        glottis_exc[0] = 1.0;
        syrinx_exc[2] = 0.75;

        let out_single = engine_single
            .run_steps(&glottis_exc)
            .expect("single-source GPU 2D FDTD should succeed");
        let out_dual = engine_dual
            .run_steps_dual_source(&glottis_exc, &syrinx_exc)
            .expect("dual-source GPU 2D FDTD should succeed");

        assert_eq!(out_single.len(), steps);
        assert_eq!(out_dual.len(), steps);
        assert!(out_single.iter().all(|v| v.is_finite()));
        assert!(out_dual.iter().all(|v| v.is_finite()));

        let single_energy: f32 = out_single.iter().map(|&v| v * v).sum();
        let max_diff = out_single
            .iter()
            .zip(&out_dual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            single_energy > 1e-8,
            "expected radiated acoustic energy at lip mic, got {single_energy}"
        );
        assert!(
            max_diff > 1e-5,
            "expected dual-source syrinx excitation to alter radiated pressure, max_diff={max_diff}"
        );

        // Verify length mismatch returns an error cleanly.
        assert!(
            engine_dual
                .run_steps_dual_source(&glottis_exc, &[0.0; 4])
                .is_err()
        );
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn gpu_waveguide_matches_cpu_reference() {
        use glottis_core::articulator::{ArticulatorTarget, build_tract_areas};
        use glottis_core::profile::SpeakerProfile;
        use glottis_core::rng::Rng;
        use glottis_core::tract::{DEFAULT_NASAL_SEGMENTS, DEFAULT_TRACT_SEGMENTS, VocalTract};
        let _gpu_guard = crate::acquire_gpu_test_lock();

        let wall_damping = 0.012_f32;
        let velum_open = 0.25_f32;
        let config = GpuTractConfig {
            batch_size: 1,
            tract_segments: DEFAULT_TRACT_SEGMENTS as u32,
            nasal_segments: DEFAULT_NASAL_SEGMENTS as u32,
            velum_index: ((DEFAULT_TRACT_SEGMENTS * 45) / 100) as u32,
            wall_retention: 1.0 - wall_damping,
            lip_reflection: -0.82,
            nostril_reflection: -0.85,
            velum_open,
        };

        let Ok(mut gpu) = backend::GpuWaveguideEngine::new_headless(config) else {
            // Gracefully skip when no GPU adapter is present in the test environment.
            return;
        };

        let profile = SpeakerProfile::neutral_male();
        let mut areas = vec![2.0_f32; DEFAULT_TRACT_SEGMENTS];
        build_tract_areas(&ArticulatorTarget::neutral(), &profile.anatomy, &mut areas);
        let nasal_areas = default_nasal_areas(DEFAULT_NASAL_SEGMENTS);

        let steps = 256_usize;
        let mut excitations = Vec::with_capacity(steps);
        for i in 0..steps {
            excitations.push(vec![if i == 0 { 1.0_f32 } else { 0.0_f32 }]);
        }

        let gpu_steps = gpu
            .run_batch(&areas, &nasal_areas, &excitations)
            .expect("GPU waveguide batch execution should succeed");
        assert_eq!(gpu_steps.len(), steps);

        let mut cpu_tract = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
        cpu_tract.areas_mut().copy_from_slice(&areas);
        let mut rng = Rng::new(12345);

        let mut prev_gpu_combined = 0.0_f32;
        let mut max_diff = 0.0_f32;
        let mut cpu_energy = 0.0_f32;

        for (step_idx, gpu_step) in gpu_steps.iter().enumerate() {
            let exc = if step_idx == 0 { 1.0_f32 } else { 0.0_f32 };
            let cpu_rad = cpu_tract.step(exc, 0.0, velum_open, wall_damping, &mut rng);

            // Apply the same one-pole lip/nostril radiation differentiator as `VocalTract::step`.
            let gpu_combined = gpu_step[0];
            let gpu_rad = gpu_combined - 0.92 * prev_gpu_combined;
            prev_gpu_combined = gpu_combined;

            assert!(
                gpu_rad.is_finite(),
                "GPU output non-finite at step {step_idx}"
            );
            let diff = (cpu_rad - gpu_rad).abs();
            max_diff = max_diff.max(diff);
            cpu_energy += cpu_rad * cpu_rad;
        }

        assert!(
            cpu_energy > 1e-4,
            "expected non-trivial impulse response energy"
        );
        assert!(
            max_diff < 1e-4,
            "CPU vs GPU waveguide mismatch: max_diff={max_diff}"
        );
    }

    /// Builds a compact `0.18 s` test [`GlottisTrack`] spanning an open vowel `/a/`, a crisp
    /// alveolar sibilant `/s/`, and a close front vowel `/i/` for fast 2D FDTD verification.
    fn make_vowel_sibilant_test_track() -> GlottisTrack {
        let hop_s = 0.002_f32;
        let duration_s = 0.18_f32;
        let num_frames = ((duration_s / hop_s).ceil() as usize) + 1;
        let mut frames = Vec::with_capacity(num_frames);

        for idx in 0..num_frames {
            let time_s = (idx as f32) * hop_s;
            let (phoneme, f0_hz, lung_pa) = if time_s < 0.06 {
                (Phoneme::Ah, 128.0, 920.0)
            } else if time_s < 0.12 {
                (Phoneme::S, 128.0, 900.0)
            } else {
                (Phoneme::Ee, 142.0, 920.0)
            };
            let mut formant = FormantFrame::canonical_for_phoneme(phoneme, false);
            if phoneme == Phoneme::S {
                formant.av = 0.0;
                formant.af = 0.85;
            } else {
                formant.av = 1.0;
                formant.af = 0.0;
            }
            frames.push(TrackFrame {
                time_s,
                f0_hz,
                formant,
                lung_pressure_pa: lung_pa,
                ..TrackFrame::default()
            });
        }

        GlottisTrack {
            hop_s,
            duration_s,
            frames,
        }
    }

    #[test]
    fn render_track_fdtd_2d_renders_vowels_and_sibilants_cleanly() {
        let _gpu_guard = crate::acquire_gpu_test_lock();
        let track = make_vowel_sibilant_test_track();
        let profile = SpeakerProfile::neutral_male();
        let cfg = FdtdTrackRenderConfig {
            sample_rate: 24_000,
            width: 64,
            height: 32,
            dx_m: 0.004,
            hybrid_mix: 0.0,
            seed: 42,
        };

        // Pure 2D FDTD rendering across vowel -> sibilant -> vowel.
        let audio = render_track_fdtd_2d(&track, &profile, cfg);
        let expected_len = (track.duration_s * (cfg.sample_rate as f32)).ceil() as usize;
        assert_eq!(audio.len(), expected_len);
        assert!(
            audio
                .iter()
                .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s)),
            "all rendered 2D FDTD samples must be finite and within [-1.0, 1.0]"
        );

        let third = audio.len() / 3;
        let seg_open_vowel = &audio[..third];
        let seg_sibilant = &audio[third..2 * third];
        let seg_front_vowel = &audio[2 * third..];

        let rms = |slice: &[f32]| -> f32 {
            (slice.iter().map(|&v| v * v).sum::<f32>() / (slice.len().max(1) as f32)).sqrt()
        };
        let zcr = |slice: &[f32]| -> f32 {
            let crossings = slice
                .windows(2)
                .filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0))
                .count();
            (crossings as f32) / (slice.len().max(1) as f32)
        };

        let rms_open = rms(seg_open_vowel);
        let rms_sibilant = rms(seg_sibilant);
        let rms_front = rms(seg_front_vowel);
        assert!(
            rms_open > 1e-3,
            "expected voiced /a/ acoustic energy, got {rms_open}"
        );
        assert!(
            rms_sibilant > 1e-4,
            "expected sibilant /s/ turbulence energy, got {rms_sibilant}"
        );
        assert!(
            rms_front > 1e-3,
            "expected voiced /i/ acoustic energy, got {rms_front}"
        );
        let zcr_sibilant = zcr(seg_sibilant);
        let zcr_open = zcr(seg_open_vowel);
        assert!(
            zcr_sibilant > zcr_open,
            "expected sibilant /s/ to exhibit higher zero-crossing rate than /a/ ({zcr_sibilant} vs {zcr_open})"
        );

        // Verify atmospheric gas-medium CFL stability (Helium) and hybrid blending.
        let mut helium_profile = profile.clone();
        let (he_c, he_rho) = GasMedium::Helium.physical_constants();
        helium_profile.anatomy.gas_sound_speed_cm_s = he_c;
        helium_profile.anatomy.gas_density_g_cm3 = he_rho;
        let he_audio = render_track_fdtd_2d(&track, &helium_profile, cfg);
        assert_eq!(he_audio.len(), expected_len);
        assert!(
            he_audio
                .iter()
                .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s))
        );
        assert!(
            rms(&he_audio) > 1e-3,
            "expected non-zero Helium 2D FDTD audio"
        );

        let hybrid_audio = render_track_fdtd_2d(
            &track,
            &profile,
            FdtdTrackRenderConfig {
                hybrid_mix: 0.5,
                ..cfg
            },
        );
        assert_eq!(hybrid_audio.len(), expected_len);
        assert!(
            hybrid_audio
                .iter()
                .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s))
        );
        assert!(rms(&hybrid_audio) > 1e-3);

        // Verify empty track returns empty audio cleanly.
        let empty = GlottisTrack {
            hop_s: 0.002,
            duration_s: 0.0,
            frames: Vec::new(),
        };
        assert_eq!(
            render_track_fdtd_2d(&empty, &profile, FdtdTrackRenderConfig::default()),
            Vec::<f32>::new()
        );
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn gpu_render_track_fdtd_2d_executes_live_wgpu_pipeline() {
        let _gpu_guard = crate::acquire_gpu_test_lock();
        let track = make_vowel_sibilant_test_track();
        let profile = SpeakerProfile::neutral_male();
        let cfg = FdtdTrackRenderConfig {
            sample_rate: 24_000,
            width: 64,
            height: 32,
            dx_m: 0.004,
            hybrid_mix: 0.0,
            seed: 99,
        };

        // Explicitly verify live wgpu GpuFdtd2dEngine mask updates when an adapter exists.
        let fdtd_cfg = build_fdtd_config_for_profile(
            &profile,
            cfg.width,
            cfg.height,
            cfg.dx_m,
            1.0 / (cfg.sample_rate as f32),
        );
        let (mask_vowel, turb_vowel) =
            build_track_sagittal_mask(&track.sample_at(0.02), &profile, &fdtd_cfg);
        let (mask_sibilant, turb_sibilant) =
            build_track_sagittal_mask(&track.sample_at(0.09), &profile, &fdtd_cfg);
        let Ok(mut engine) = backend::GpuFdtd2dEngine::new_headless(fdtd_cfg, &mask_vowel) else {
            return;
        };

        engine.set_secondary_source(turb_vowel, fdtd_cfg.glottis_y);
        let out_vowel = engine
            .run_steps_dual_source(&[1.0, 0.0, 0.0, 0.0], &[0.0; 4])
            .expect("GPU FDTD vowel chunk should succeed");
        assert!(out_vowel.iter().all(|v| v.is_finite()));

        engine.update_wall_mask(&mask_sibilant);
        engine.set_secondary_source(turb_sibilant, fdtd_cfg.glottis_y);
        let out_sibilant = engine
            .run_steps_dual_source(&[0.0; 4], &[0.5, -0.4, 0.3, -0.2])
            .expect("GPU FDTD sibilant chunk with updated mask should succeed");
        assert!(out_sibilant.iter().all(|v| v.is_finite()));

        // Full end-to-end track render using the live wgpu backend.
        let rendered = render_track_fdtd_2d(&track, &profile, cfg);
        assert_ne!(rendered.len(), 0);
        assert!(
            rendered
                .iter()
                .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s))
        );
        let energy: f32 = rendered.iter().map(|&v| v * v).sum();
        assert!(
            energy > 1e-2,
            "expected non-zero acoustic energy from live GPU render_track_fdtd_2d, got {energy}"
        );
    }
}
