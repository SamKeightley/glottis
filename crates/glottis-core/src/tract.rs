//! 1D branched Kelly–Lochbaum vocal-tract waveguide (pharynx + oral + nasal branch)
//! with soft-tissue wall losses, lip/nostril radiation, and Reynolds-number aeroacoustic turbulence.

use crate::rng::Rng;

/// Default number of oral+pharynx waveguide segments (44 segments ≈ 17.5 cm at 44.1 kHz).
pub const DEFAULT_TRACT_SEGMENTS: usize = 44;
/// Default number of branching nasal-cavity segments.
pub const DEFAULT_NASAL_SEGMENTS: usize = 28;
/// Kinematic viscosity of warm air (cm²/s).
const NU_AIR: f32 = 0.16;
/// Critical Reynolds number above which turbulent frication noise is generated.
const RE_CRITICAL: f32 = 1200.0;

/// 1D branched Kelly–Lochbaum waveguide solver.
#[derive(Debug, Clone)]
pub struct VocalTract {
    /// Forward-traveling pressure waves along the main tract (glottis -> lips).
    fwd: Vec<f32>,
    /// Backward-traveling pressure waves along the main tract (lips -> glottis).
    bwd: Vec<f32>,
    /// Scratch buffer for forward wave update.
    next_fwd: Vec<f32>,
    /// Scratch buffer for backward wave update.
    next_bwd: Vec<f32>,
    /// Cross-sectional areas along the main tract (cm²).
    areas: Vec<f32>,
    /// Forward-traveling waves in the branching nasal cavity.
    nasal_fwd: Vec<f32>,
    /// Backward-traveling waves in the branching nasal cavity.
    nasal_bwd: Vec<f32>,
    /// Scratch buffer for nasal forward waves.
    next_nasal_fwd: Vec<f32>,
    /// Scratch buffer for nasal backward waves.
    next_nasal_bwd: Vec<f32>,
    /// Fixed anatomical cross-sectional areas of the nasal cavity (cm²).
    nasal_areas: Vec<f32>,
    /// Segment index where the velopharyngeal port connects pharynx, oral, and nasal tracts.
    velum_index: usize,
    /// One-pole high-pass radiation filter state (lips + nostrils).
    prev_rad: f32,
    /// One-pole radiation differentiator state for [`Self::step_audio`] volume-velocity output.
    prev_audio_rad: f32,
}

impl VocalTract {
    /// Creates a new branched waveguide with `tract_len` main segments and `nasal_len` nasal segments.
    #[must_use]
    pub fn new(tract_len: usize, nasal_len: usize) -> Self {
        let tract_len = tract_len.max(8);
        let nasal_len = nasal_len.max(6);
        let velum_index = (tract_len * 45) / 100;

        // Anatomically inspired nasal cavity area profile (cm²).
        let mut nasal_areas = vec![1.6; nasal_len];
        for (i, area) in nasal_areas.iter_mut().enumerate() {
            let x = (i as f32) / ((nasal_len - 1) as f32);
            *area = if x < 0.25 {
                1.2 + x * 3.2
            } else if x < 0.75 {
                2.0
            } else {
                2.0 - (x - 0.75) * 4.4
            }
            .max(0.45);
        }

        Self {
            fwd: vec![0.0; tract_len],
            bwd: vec![0.0; tract_len],
            next_fwd: vec![0.0; tract_len],
            next_bwd: vec![0.0; tract_len],
            areas: vec![2.0; tract_len],
            nasal_fwd: vec![0.0; nasal_len],
            nasal_bwd: vec![0.0; nasal_len],
            next_nasal_fwd: vec![0.0; nasal_len],
            next_nasal_bwd: vec![0.0; nasal_len],
            nasal_areas,
            velum_index,
            prev_rad: 0.0,
            prev_audio_rad: 0.0,
        }
    }

    /// Returns the number of main tract segments.
    #[must_use]
    pub fn segment_count(&self) -> usize {
        self.areas.len()
    }

    /// Returns a mutable slice of the main tract cross-sectional areas (cm²).
    pub fn areas_mut(&mut self) -> &mut [f32] {
        &mut self.areas
    }

    /// Advances the waveguide by one sample, injecting `glottal_excitation` at the glottis
    /// and returning the radiated acoustic pressure at the lips and nostrils.
    pub fn step(
        &mut self,
        glottal_excitation: f32,
        volume_velocity_cm3_s: f32,
        velum_open: f32,
        wall_damping: f32,
        rng: &mut Rng,
    ) -> f32 {
        let tract_len = self.areas.len();
        let nasal_len = self.nasal_areas.len();
        let damp = (1.0 - wall_damping.clamp(0.001, 0.15)).clamp(0.85, 0.999);

        // Glottal boundary reflection (partially reflective impedance).
        let glottal_reflection = 0.75_f32;
        self.next_fwd[0] = glottal_excitation + self.bwd[0] * glottal_reflection;

        // 2-port Kelly–Lochbaum scattering along the main vocal tract.
        for seg in 0..(tract_len - 1) {
            if seg == self.velum_index {
                continue; // Handled by 3-port velopharyngeal junction below.
            }
            let area_left = self.areas[seg].max(1e-4);
            let area_right = self.areas[seg + 1].max(1e-4);
            let refl = (area_left - area_right) / (area_left + area_right);

            let fwd_wave = self.fwd[seg];
            let bwd_wave = self.bwd[seg + 1];
            let scatter = refl * (fwd_wave - bwd_wave);

            // Reynolds-number aeroacoustic turbulence at narrow constrictions.
            let min_area = area_left.min(area_right);
            let turb = if min_area < 0.35 && volume_velocity_cm3_s > 15.0 {
                let reynolds =
                    volume_velocity_cm3_s / (NU_AIR * (std::f32::consts::PI * min_area).sqrt());
                if reynolds > RE_CRITICAL {
                    let excess =
                        ((reynolds * reynolds - RE_CRITICAL * RE_CRITICAL) / 2.5e7).clamp(0.0, 0.45);
                    rng.next_bipolar() * excess
                } else {
                    0.0
                }
            } else {
                0.0
            };

            self.next_fwd[seg + 1] = ((fwd_wave + scatter) + turb) * damp;
            self.next_bwd[seg] = ((bwd_wave + scatter) - turb) * damp;
        }

        // 3-port velopharyngeal junction connecting pharynx (velum), oral (velum+1), and nasal (0).
        let velum = self.velum_index;
        let a_pharynx = self.areas[velum].max(1e-4);
        let a_oral = self.areas[velum + 1].max(1e-4);
        let a_nasal_port = (velum_open.clamp(0.0, 1.0) * self.nasal_areas[0]).max(1e-4);
        let a_sum = a_pharynx + a_oral + a_nasal_port;

        let alpha_p = (2.0 * a_pharynx) / a_sum;
        let alpha_o = (2.0 * a_oral) / a_sum;
        let alpha_n = (2.0 * a_nasal_port) / a_sum;

        let fwd_pharynx = self.fwd[velum];
        let bwd_oral = self.bwd[velum + 1];
        let bwd_nasal = self.nasal_bwd[0];
        let junction_p = alpha_p * fwd_pharynx + alpha_o * bwd_oral + alpha_n * bwd_nasal;

        self.next_bwd[velum] = (junction_p - fwd_pharynx) * damp;
        self.next_fwd[velum + 1] = (junction_p - bwd_oral) * damp;
        self.next_nasal_fwd[0] = (junction_p - bwd_nasal) * damp;

        // 2-port scattering along the branching nasal cavity.
        for nasal_seg in 0..(nasal_len - 1) {
            let area_left = self.nasal_areas[nasal_seg].max(1e-4);
            let area_right = self.nasal_areas[nasal_seg + 1].max(1e-4);
            let refl = (area_left - area_right) / (area_left + area_right);
            let fwd_wave = self.nasal_fwd[nasal_seg];
            let bwd_wave = self.nasal_bwd[nasal_seg + 1];
            let scatter = refl * (fwd_wave - bwd_wave);
            self.next_nasal_fwd[nasal_seg + 1] = (fwd_wave + scatter) * damp;
            self.next_nasal_bwd[nasal_seg] = (bwd_wave + scatter) * damp;
        }

        // Lip & nostril open-end reflection (pressure inverts at open air interface).
        let lip_reflection = -0.82_f32;
        let nostril_reflection = -0.85_f32;
        let lip_out = self.fwd[tract_len - 1];
        let nostril_out = self.nasal_fwd[nasal_len - 1];

        self.next_bwd[tract_len - 1] = lip_out * lip_reflection;
        self.next_nasal_bwd[nasal_len - 1] = nostril_out * nostril_reflection;

        // Swap ping-pong buffers.
        std::mem::swap(&mut self.fwd, &mut self.next_fwd);
        std::mem::swap(&mut self.bwd, &mut self.next_bwd);
        std::mem::swap(&mut self.nasal_fwd, &mut self.next_nasal_fwd);
        std::mem::swap(&mut self.nasal_bwd, &mut self.next_nasal_bwd);

        // Simple lip/nostril radiation differentiator (+6 dB/octave acoustic radiation).
        let combined = lip_out * 0.85 + nostril_out * 0.35;
        let radiated = combined - 0.92 * self.prev_rad;
        self.prev_rad = combined;
        radiated
    }

    /// Advances the waveguide by one audio sample using 2× internal oversampling.
    ///
    /// An un-staggered 1D Kelly–Lochbaum waveguide with `44` segments (`17.5 cm` at `c = 35000 cm/s`)
    /// requires two internal propagation steps per `44.1 kHz` audio sample (`88.2 kHz` internal wave
    /// rate) so that uniform-tube quarter-wave resonances align with `500 / 1500 / 2500 Hz`.
    /// Each internal sub-step uses `wall_damping * 0.5` so total attenuation per audio sample stays
    /// equivalent.
    pub fn step_audio(
        &mut self,
        glottal_excitation: f32,
        volume_velocity_cm3_s: f32,
        velum_open: f32,
        wall_damping: f32,
        rng: &mut Rng,
    ) -> f32 {
        let sub_damping = wall_damping * 0.5;
        let velum_gain = velum_open.clamp(0.0, 1.0);
        let lip_area = self.areas[self.areas.len() - 1];
        let nostril_area = self.nasal_areas[self.nasal_areas.len() - 1];

        let mut s = [0.0_f32; 2];
        for slot in &mut s {
            let lip_p = self.fwd[self.areas.len() - 1];
            let nostril_p = self.nasal_fwd[self.nasal_areas.len() - 1];
            let _ = self.step(
                glottal_excitation,
                volume_velocity_cm3_s,
                velum_open,
                sub_damping,
                rng,
            );
            // Gate closed-velum nasal injection so oral vowels are not colored by the nasal branch.
            self.nasal_fwd[0] *= velum_gain;
            // Convert exit pressure waves to volume velocity (U ∝ A * p) so open vowels (/a/) and
            // narrow/nasal sounds (/u/, /m/) radiate at balanced physical levels.
            let combined = lip_p * lip_area * 0.85 + nostril_p * nostril_area * velum_gain * 0.45;
            *slot = combined - 0.92 * self.prev_audio_rad;
            self.prev_audio_rad = combined;
        }
        f32::midpoint(s[0], s[1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waveguide_stays_stable_for_impulse_and_turbulence() {
        let mut tract = VocalTract::new(DEFAULT_TRACT_SEGMENTS, DEFAULT_NASAL_SEGMENTS);
        let mut rng = Rng::new(99);
        // Simulate a narrow fricative constriction near the alveolar ridge.
        tract.areas_mut()[36] = 0.08;

        let mut energy = 0.0_f32;
        for i in 0..4096 {
            let exc = if i == 0 { 1.0 } else { 0.0 };
            let out = tract.step(exc, 250.0, 0.2, 0.015, &mut rng);
            assert!(out.is_finite());
            assert!(out.abs() < 20.0, "waveguide blew up: {out}");
            energy += out * out;
        }
        assert!(energy > 1e-4, "expected non-trivial acoustic output");
    }
}
