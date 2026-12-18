//! Deterministic zero-dependency pseudo-random and pink ($1/f$) noise generators.

/// Fast, deterministic xorshift64* PRNG for reproducible aeroacoustic and micro-jitter synthesis.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Creates a new generator from a 64-bit seed (zero is remapped to a non-zero constant).
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        let state = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        Self { state }
    }

    /// Generates the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Generates a uniform floating-point sample in `[-1.0, 1.0)`.
    #[inline]
    pub fn next_bipolar(&mut self) -> f32 {
        // Use top 24 bits for an exact f32 mantissa in [0, 1).
        let bits = (self.next_u64() >> 40) as u32;
        let unit = (bits as f32) * (1.0 / 16_777_216.0);
        unit * 2.0 - 1.0
    }
}

/// Paul Kellet's lightweight 3-stage pink ($1/f$) noise filter for natural biological jitter/shimmer.
#[derive(Debug, Clone, Default)]
pub struct PinkNoise {
    b0: f32,
    b1: f32,
    b2: f32,
}

impl PinkNoise {
    /// Creates a zero-initialized pink noise filter.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            b0: 0.0,
            b1: 0.0,
            b2: 0.0,
        }
    }

    /// Advances the filter by one sample using the supplied [`Rng`], returning approximately `[-1.0, 1.0]`.
    #[inline]
    pub fn next_sample(&mut self, rng: &mut Rng) -> f32 {
        let white = rng.next_bipolar();
        self.b0 = 0.997_65 * self.b0 + white * 0.099_046_0;
        self.b1 = 0.963_00 * self.b1 + white * 0.296_516_4;
        self.b2 = 0.570_00 * self.b2 + white * 1.052_691_3;
        (self.b0 + self.b1 + self.b2 + white * 0.1848) * 0.25
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_is_deterministic_and_bounded() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..1024 {
            let va = a.next_bipolar();
            let vb = b.next_bipolar();
            assert_eq!(va.to_bits(), vb.to_bits());
            assert!((-1.0..=1.0).contains(&va));
        }
    }

    #[test]
    fn pink_noise_stays_finite() {
        let mut rng = Rng::new(7);
        let mut pink = PinkNoise::new();
        for _ in 0..4096 {
            let s = pink.next_sample(&mut rng);
            assert!(s.is_finite());
        }
    }
}
