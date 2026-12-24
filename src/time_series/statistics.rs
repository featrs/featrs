//! Numerically stable statistics for rolling windows and expanding prefixes.

use crate::util::add_exact;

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

/// Values at or above this magnitude (`2^900`) are summed in units of
/// [`HUGE_UNIT`], so no partial sum can overflow.
const HUGE: f64 = f64::from_bits(0x7830_0000_0000_0000);
/// `2^100`.
const HUGE_UNIT: f64 = f64::from_bits(0x4630_0000_0000_0000);

/// The parts of an exact sum added up with one rounding, half to even.
fn round_exact(parts: &[f64]) -> f64 {
    let mut rest = parts.iter().rev().copied();
    let Some(mut total) = rest.next() else {
        return 0.0;
    };
    while let Some(part) = rest.next() {
        let next = total + part;
        let error = part - (next - total);
        total = next;
        if error != 0.0 {
            // A tie was rounded to even without looking at the smaller parts.
            // One with the sign of `error` breaks the tie the other way.
            if rest.next().is_some_and(|p| (p < 0.0) == (error < 0.0)) {
                let twice = error * 2.0;
                let nudged = total + twice;
                if nudged - total == twice {
                    total = nudged;
                }
            }
            break;
        }
    }
    total
}

/// The exact sum of the values pushed so far, rounded only when it is read.
///
/// A plain sum loses a small value next to a large one that later cancels,
/// and one correction term loses it again when the values span several
/// magnitudes (`[1e100, 1e50, 1.0, -1e50, -1e100]`). This sum keeps every
/// bit. Values of `2^900` and more are added in units of `2^100`, so a sum
/// that passes `f64::MAX` can still come back, and tiny values stay exact in
/// their own units. Infinities and `NaN` propagate as in a plain sum.
#[derive(Default)]
pub(super) struct ExactSum {
    parts: Vec<f64>,
    huge_parts: Vec<f64>,
    non_finite: Option<f64>,
}

impl ExactSum {
    pub(super) fn push(&mut self, value: f64) {
        if !value.is_finite() {
            self.non_finite = Some(self.non_finite.map_or(value, |sum| sum + value));
        } else if value.abs() >= HUGE {
            add_exact(&mut self.huge_parts, value / HUGE_UNIT);
        } else {
            add_exact(&mut self.parts, value);
        }
    }

    /// The rounded sum and the unit it is in.
    fn rounded(&self) -> (f64, f64) {
        if let Some(sum) = self.non_finite {
            return (sum, 1.0);
        }
        if self.huge_parts.is_empty() {
            return (round_exact(&self.parts), 1.0);
        }
        let mut parts = self.huge_parts.clone();
        for &part in self.parts.iter().rev() {
            let scaled = part / HUGE_UNIT;
            if scaled * HUGE_UNIT != part {
                // Too small for this unit. Next to a huge sum, only the sign
                // of what is left matters, to break a rounding tie.
                add_exact(&mut parts, f64::from_bits(1).copysign(part));
                break;
            }
            add_exact(&mut parts, scaled);
        }
        let sum = round_exact(&parts);
        if sum.abs() >= HUGE {
            return (sum, HUGE_UNIT);
        }
        // The sum is far from overflowing, and smaller values may have
        // cancelled the huge ones, so add up in the original unit.
        let mut parts = self.parts.clone();
        for &part in &self.huge_parts {
            add_exact(&mut parts, part * HUGE_UNIT);
        }
        (round_exact(&parts), 1.0)
    }

    /// The sum: infinite when it is past `f64::MAX`.
    pub(super) fn total(&self) -> f64 {
        let (sum, unit) = self.rounded();
        sum * unit
    }

    /// The sum divided by `count`, the number of values pushed.
    pub(super) fn mean(&self, count: usize) -> f64 {
        let (sum, unit) = self.rounded();
        let mean = sum / count as f64 * unit;
        if sum.is_finite() {
            // The mean of finite values is at most MAX; rounding can pass it.
            mean.clamp(-f64::MAX, f64::MAX)
        } else {
            mean
        }
    }
}

/// The plain sum of a window and whether it is accurate enough to keep. The
/// caller has already filtered out nulls.
///
/// A plain sum errs by at most about `count * EPSILON * abs_sum`. That only
/// matters when large terms cancel or overflow. A window of zeros keeps the
/// sign of its plain sum, and one with a `NaN` keeps the `NaN`.
fn plain_sum(window: &[Option<f64>]) -> (f64, bool) {
    let sum: f64 = window.iter().flatten().sum();
    let abs_sum: f64 = window.iter().flatten().map(|v| v.abs()).sum();
    let error = window.len() as f64 * f64::EPSILON * abs_sum;
    let keep =
        abs_sum == 0.0 || abs_sum.is_nan() || (abs_sum.is_finite() && error <= 1e-12 * sum.abs());
    (sum, keep)
}

fn exact_sum(window: &[Option<f64>]) -> ExactSum {
    let mut sum = ExactSum::default();
    for &value in window.iter().flatten() {
        sum.push(value);
    }
    sum
}

/// Sum of a complete window. The caller has already filtered out nulls.
pub(super) fn window_sum(window: &[Option<f64>]) -> f64 {
    match plain_sum(window) {
        (sum, true) => sum,
        _ => exact_sum(window).total(),
    }
}

/// Mean of a complete window. The caller has already filtered out nulls.
pub(super) fn window_mean(window: &[Option<f64>]) -> f64 {
    match plain_sum(window) {
        // Adding 0.0 keeps the mean of a window of `-0.0` at `0.0`.
        (sum, true) => (sum + 0.0) / window.len() as f64,
        _ => exact_sum(window).mean(window.len()),
    }
}

/// Population standard deviation of a complete window.
pub(super) fn window_std_dev(window: &[Option<f64>]) -> f64 {
    let origin = window[0].unwrap_or(0.0);
    if origin.is_finite()
        && window[window.len() - 1] == Some(origin)
        && window.iter().flatten().all(|&v| v == origin)
    {
        return 0.0;
    }

    // Keep both passes relative to the first sample. Adding the origin back
    // can round the mean of adjacent floats to one of the samples.
    let count = window.len() as f64;
    let offsets = window.iter().flatten().map(|v| v - origin);
    let mean_offset = offsets.clone().sum::<f64>() / count;
    let squares = offsets.map(|v| (v - mean_offset).powi(2)).sum::<f64>();
    let variance = squares / count;
    if variance.is_normal() {
        return variance.sqrt();
    }

    // Even finite inputs can give NaN if subtracting opposite extremes overflows.
    let mut std_dev = RunningStdDev::new();
    for (i, &value) in window.iter().flatten().enumerate() {
        std_dev.push(value, i + 1);
    }
    std_dev.population_std_dev(window.len())
}
