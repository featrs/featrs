//! Numerically stable statistics for rolling windows and expanding prefixes.

const EXPONENT_BITS: u64 = 0x7ff0_0000_0000_0000;

// Keep the exponent of a positive normal value and clear its significand.
fn power_of_two_scale(magnitude: f64) -> f64 {
    f64::from_bits(magnitude.to_bits() & EXPONENT_BITS)
}

/// Welford's accumulator in power-of-two units, centered at the first sample.
pub(super) struct RunningStdDev {
    origin: f64,
    scaled_origin: f64,
    scale: f64,
    mean_offset: f64,
    m2: f64,
}

impl RunningStdDev {
    pub(super) fn new() -> Self {
        Self {
            origin: 0.0,
            scaled_origin: 0.0,
            scale: f64::MIN_POSITIVE,
            mean_offset: 0.0,
            m2: 0.0,
        }
    }

    pub(super) fn push(&mut self, value: f64, count: usize) {
        if !value.is_finite() {
            self.m2 = f64::NAN;
            return;
        }

        let magnitude = value.abs();
        if magnitude >= 2.0 * self.scale {
            let scale = power_of_two_scale(magnitude);
            let ratio = self.scale / scale;
            self.mean_offset *= ratio;
            self.m2 *= ratio * ratio;
            self.scale = scale;
            self.scaled_origin = self.origin / scale;
        }

        if count == 1 {
            self.origin = value;
            self.scaled_origin = value / self.scale;
            return;
        }

        let offset = value / self.scale - self.scaled_origin;
        let delta = offset - self.mean_offset;
        let step = delta / count as f64;
        self.mean_offset += step;
        self.m2 += delta * (delta - step);
    }

    pub(super) fn population_std_dev(&self, count: usize) -> f64 {
        // The population standard deviation of finite f64 values is at most MAX.
        (self.scale * (self.m2 / count as f64).sqrt()).clamp(0.0, f64::MAX)
    }
}

/// Mean of a complete window. The caller has already filtered out nulls.
pub(super) fn window_mean(window: &[Option<f64>]) -> f64 {
    let count = window.len() as f64;
    let (sum, abs_sum) = window
        .iter()
        .flatten()
        .fold((0.0_f64, 0.0_f64), |(s, a), &v| (s + v, a + v.abs()));
    // A plain sum errs by at most about count * EPSILON * abs_sum; keep it when that is
    // negligible next to the sum, and compensate only when large terms cancel or overflow.
    if sum.is_finite() && abs_sum.is_finite() && count * f64::EPSILON * abs_sum <= 1e-12 * sum.abs()
    {
        return sum / count;
    }
    if abs_sum == 0.0 {
        return sum / count;
    }

    // A finite plain sum has finite partial sums, so compensation needs no rescaling, and
    // rescaling would flush tiny terms next to huge ones to zero.
    let scale = if sum.is_finite() {
        1.0
    } else {
        let magnitude = window.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);
        if !magnitude.is_finite() {
            // NaN and infinities propagate exactly as a plain sum would.
            return sum / count;
        }
        power_of_two_scale(magnitude)
    };
    let mut sum = 0.0_f64;
    let mut correction = 0.0_f64;
    for &value in window.iter().flatten() {
        let v = value / scale;
        let next = sum + v;
        // Neumaier compensation retains small contributions when large terms cancel.
        correction += if sum.abs() >= v.abs() {
            (sum - next) + v
        } else {
            (v - next) + sum
        };
        sum = next;
    }
    let total = sum + correction;
    let mean = if !total.is_finite() {
        // The parts are finite but their total overflows: divide them before combining.
        (sum / count + correction / count) * scale
    } else if total.abs() < 1.0 {
        // Rescale a small residual before dividing it into the subnormal range.
        (total * scale) / count
    } else {
        (total / count) * scale
    };
    mean.clamp(-f64::MAX, f64::MAX)
}

/// Population standard deviation of a complete window.
pub(super) fn window_std_dev(window: &[Option<f64>]) -> f64 {
    if window[0] == Some(0.0)
        && window[window.len() - 1] == Some(0.0)
        && window.iter().flatten().all(|&v| v == 0.0)
    {
        return 0.0;
    }

    let count = window.len() as f64;
    let mean = window.iter().flatten().copied().sum::<f64>() / count;
    let squares = window
        .iter()
        .flatten()
        .map(|v| (v - mean).powi(2))
        .sum::<f64>();
    let variance = squares / count;
    if variance.is_normal() || variance.is_nan() {
        return variance.sqrt();
    }
    // Above this mean's magnitude, even a one-ULP difference has a representable square.
    if squares == 0.0
        && (mean.abs() >= f64::MIN_POSITIVE.sqrt() / f64::EPSILON
            || window.iter().flatten().all(|&v| v == mean))
    {
        return 0.0;
    }

    let mut std_dev = RunningStdDev::new();
    for (i, &value) in window.iter().flatten().enumerate() {
        std_dev.push(value, i + 1);
    }
    std_dev.population_std_dev(window.len())
}
