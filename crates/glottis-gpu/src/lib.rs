//! Portable GPU compute backend for `glottis` built on `wgpu` (WGSL).
//!
//! This crate exposes:
//! - [`WAVEGUIDE_1D_WGSL`]: WGSL compute shader implementing parallel 1D branched Kelly–Lochbaum
//!   vocal-tract scattering (pharynx + oral + 3-port velopharyngeal nasal branch) across batched voices.
//! - [`FDTD_2D_WGSL`]: WGSL compute shader implementing a 2D staggered Yee FDTD acoustic solver
//!   with smooth PML/wall absorption and lip microphone tapping.
//! - [`GpuTractConfig`] and [`GpuFdtd2dConfig`]: Host-side dispatch parameters shared between CPU
//!   staging and WGSL uniform buffers.
//! - [`build_sagittal_mask`]: Procedural 2D vocal-tract geometry builder with optional piriform fossa
//!   side-branch recess and open PML radiation region beyond the lips.
//! - When compiled with `--features wgpu-backend`, provides `wgpu` device/pipeline/buffer setup in
//!   [`backend`].

#![forbid(unsafe_code)]

pub mod fitter;

use core::f32::consts::{PI, SQRT_2};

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
    /// Speed of sound in warm vocal-tract air (m/s, typically `350.0`).
    pub sound_speed: f32,
    /// Air density (kg/m³, typically `1.14`).
    pub air_density: f32,
    /// X grid coordinate of the glottal pressure source.
    pub glottis_x: u32,
    /// Y grid coordinate of the glottal pressure source.
    pub glottis_y: u32,
    /// X grid coordinate of the lip/radiation microphone tap.
    pub lip_x: u32,
    /// Y grid coordinate of the lip/radiation microphone tap.
    pub lip_y: u32,
}

impl Default for GpuFdtd2dConfig {
    fn default() -> Self {
        let width = 128_u32;
        let height = 64_u32;
        let dx = 0.002_f32;
        let sound_speed = 350.0_f32;
        let dt = (0.9 * dx) / (sound_speed * SQRT_2);
        Self {
            width,
            height,
            dx,
            dt,
            sound_speed,
            air_density: 1.14,
            glottis_x: 8,
            glottis_y: height / 2,
            lip_x: (width * 72) / 100,
            lip_y: height / 2,
        }
    }
}

impl GpuFdtd2dConfig {
    /// Returns the pressure update coefficient `rho * c^2 * dt / dx` used in `step_pressure`.
    #[must_use]
    pub fn c2_dt_over_dx(&self) -> f32 {
        self.air_density * self.sound_speed * self.sound_speed * self.dt / self.dx.max(1e-6)
    }

    /// Returns the velocity update coefficient `dt / (rho * dx)` used in `step_velocity`.
    #[must_use]
    pub fn dt_over_rho_dx(&self) -> f32 {
        self.dt / (self.air_density * self.dx).max(1e-6)
    }

    /// Serializes this configuration and the current `glottis_excitation` sample into the
    /// 48-byte WGSL uniform layout for `fdtd_2d.wgsl`.
    #[must_use]
    pub fn to_uniform_bytes(&self, glottis_excitation: f32) -> [u8; 48] {
        let mut bytes = [0_u8; 48];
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
        bytes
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

    mask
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
                    &params_buffer, &areas_buffer, &excitation_buffer, &fwd_a, &bwd_a, &fwd_b,
                    &bwd_b, &lip_output_buffer, &nasal_areas_buffer, &nasal_fwd_a, &nasal_bwd_a,
                    &nasal_fwd_b, &nasal_bwd_b,
                ],
            );
            let bind_group_ba = Self::create_bind_group(
                &device,
                &bind_group_layout,
                "waveguide_bg_ba",
                [
                    &params_buffer, &areas_buffer, &excitation_buffer, &fwd_b, &bwd_b, &fwd_a,
                    &bwd_a, &lip_output_buffer, &nasal_areas_buffer, &nasal_fwd_b, &nasal_bwd_b,
                    &nasal_fwd_a, &nasal_bwd_a,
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
            let entries: [wgpu::BindGroupEntry<'_>; 13] = core::array::from_fn(|i| {
                wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: buffers[i].as_entire_binding(),
                }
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
                48,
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
            let entries: [wgpu::BindGroupEntry<'_>; 6] = core::array::from_fn(|i| {
                wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: buffers[i].as_entire_binding(),
                }
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("glottis_fdtd_2d_bg"),
                layout,
                entries: &entries,
            })
        }

        /// Updates the uniform buffer with the latest glottal excitation sample.
        pub fn update_excitation(&self, glottis_excitation: f32) {
            self.queue.write_buffer(
                &self.params_buffer,
                0,
                &self.config.to_uniform_bytes(glottis_excitation),
            );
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

        /// Runs `excitations.len()` 2D Yee FDTD time steps on the GPU and reads back the
        /// `mic_out` acoustic pressure waveform.
        ///
        /// # Errors
        /// Returns an error if GPU readback buffer mapping fails.
        pub fn synthesize_steps(&mut self, excitations: &[f32]) -> Result<Vec<f32>, String> {
            if excitations.is_empty() {
                return Ok(Vec::new());
            }

            let num_steps = excitations.len();
            let params_stride = 48_u64;
            let params_staging_bytes = (num_steps as u64) * params_stride;
            let readback_bytes = (num_steps as u64) * 4;

            let mut packed_params = Vec::with_capacity(num_steps * 48);
            for &exc in excitations {
                packed_params.extend_from_slice(&self.config.to_uniform_bytes(exc));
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

        let fdtd_cfg = GpuFdtd2dConfig::default();
        assert_eq!(fdtd_cfg.to_uniform_bytes(0.5).len(), 48);
        assert!(fdtd_cfg.c2_dt_over_dx() > 0.0);
        assert!(fdtd_cfg.dt_over_rho_dx() > 0.0);
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn gpu_waveguide_matches_cpu_reference() {
        use glottis_core::articulator::{ArticulatorTarget, build_tract_areas};
        use glottis_core::profile::SpeakerProfile;
        use glottis_core::rng::Rng;
        use glottis_core::tract::{DEFAULT_NASAL_SEGMENTS, DEFAULT_TRACT_SEGMENTS, VocalTract};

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

            assert!(gpu_rad.is_finite(), "GPU output non-finite at step {step_idx}");
            let diff = (cpu_rad - gpu_rad).abs();
            max_diff = max_diff.max(diff);
            cpu_energy += cpu_rad * cpu_rad;
        }

        assert!(cpu_energy > 1e-4, "expected non-trivial impulse response energy");
        assert!(
            max_diff < 1e-4,
            "CPU vs GPU waveguide mismatch: max_diff={max_diff}"
        );
    }
}
