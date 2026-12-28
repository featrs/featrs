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

// Rolling windows.
//
// `window_sum`, `window_mean` and `window_std_dev` above define every result.
// The code below only reaches the same bits without a pass per window, and
// leaves a window to those functions whenever it cannot prove that it does.

/// Windows computed side by side by [`lane_sums`] and [`lane_variances`].
const LANES: usize = 16;

/// Smallest window worth a kernel. Adding up fewer values costs no more than
/// finding out how to avoid it.
const MIN_KERNEL_WINDOW: usize = 8;

/// The statistic of each complete window of `w` rows, at the window's last
/// row. Incomplete windows and windows holding a null yield `None`.
///
/// Each result has the bits of `whole(window)`. `fill(values, w, out)` is the
/// fast way there: it gets at least [`LANES`] windows of finite values below
/// [`HUGE`], and sets `out[k]` for each window `values[k..k + w]` it can prove.
pub(super) fn rolling_windows(
    vals: &[Option<f64>],
    w: usize,
    whole: fn(&[Option<f64>]) -> f64,
    fill: fn(&[f64], usize, &mut [Option<f64>]),
) -> Vec<Option<f64>> {
    let mut out = vec![None; vals.len()];
    if w >= MIN_KERNEL_WINDOW {
        fill_runs(vals, w, fill, &mut out);
    }

    // The newest null, the newest NaN or infinity with its statistic, and the
    // newest NaN or infinity whose bits differ from that one.
    let mut last_null = None;
    let mut last_non_finite: Option<(usize, f64, f64)> = None;
    let mut last_other = None;
    for (i, &value) in vals.iter().enumerate() {
        match value {
            None => last_null = Some(i),
            Some(v) if !v.is_finite() => {
                let statistic = match last_non_finite {
                    Some((_, last, statistic)) if last.to_bits() == v.to_bits() => statistic,
                    last => {
                        last_other = last.map(|(row, ..)| row);
                        // Twice, so that an addition always quiets a signalling
                        // NaN, as in a real window: the compiler may fold away
                        // the arithmetic on a single value.
                        whole(&[value, value])
                    }
                };
                last_non_finite = Some((i, v, statistic));
            }
            Some(_) => {}
        }
        if i + 1 < w || out[i].is_some() {
            continue;
        }
        let start = i + 1 - w;
        let in_window = |row: Option<usize>| row.is_some_and(|row| row >= start);
        if in_window(last_null) {
            continue;
        }
        out[i] = Some(match last_non_finite {
            // Every NaN or infinity here has the same bits, and finite values
            // do not change what it makes of a sum, mean or deviation: the
            // result is that of the value alone. (Finite values that overflow
            // to the opposite infinity spoil only the plain sum, and next to
            // an infinity the exact sum is used.) Values that differ go to
            // `whole`, as their order decides which NaN comes out.
            Some((row, _, statistic)) if row >= start && !in_window(last_other) => statistic,
            _ => whole(&vals[start..=i]),
        });
    }
    out
}

/// Apply `fill` to every run of finite values below [`HUGE`] in `vals`.
///
/// It works in chunks, so that scratch memory stays O(w) and an outlier only
/// affects the windows near it.
fn fill_runs(
    vals: &[Option<f64>],
    w: usize,
    fill: fn(&[f64], usize, &mut [Option<f64>]),
    out: &mut [Option<f64>],
) {
    let mut values = Vec::new();
    let mut start = 0;
    for run in vals.split(|v| !v.is_some_and(|v| v.abs() < HUGE)) {
        let windows = (run.len() + 1).saturating_sub(w);
        if windows >= LANES {
            let chunk = (4 * w).max(4096);
            for first in (0..windows).step_by(chunk) {
                let first = first.min(windows - LANES);
                let end = (first + chunk).min(windows);
                values.clear();
                values.extend(run[first..end + w - 1].iter().flatten());
                let row = start + w - 1;
                fill(&values, w, &mut out[row + first..row + end]);
            }
        }
        start += run.len() + 1;
    }
}

/// [`rolling_windows`] kernel for [`window_sum`].
pub(super) fn fill_sums(values: &[f64], w: usize, out: &mut [Option<f64>]) {
    fill_from_sums(values, w, out, |sum| sum);
}

/// [`rolling_windows`] kernel for [`window_mean`].
pub(super) fn fill_means(values: &[f64], w: usize, out: &mut [Option<f64>]) {
    // Both branches of `window_mean` divide the sum by the count. The clamp
    // and the units of `ExactSum::mean` do nothing for values below `HUGE`.
    let count = w as f64;
    fill_from_sums(values, w, out, |sum| (sum + 0.0) / count);
}

/// Which sum [`window_sum`] and [`window_mean`] use for a window.
#[derive(Clone, Copy, PartialEq)]
enum Branch {
    Plain,
    Exact,
    /// Too close to the limit to tell without the whole window.
    Unsure,
}

fn fill_from_sums(values: &[f64], w: usize, out: &mut [Option<f64>], finish: impl Fn(f64) -> f64) {
    if on_common_grid(values, w) {
        slide_grid_sum(values, w, out, finish);
        return;
    }
    let branches = sum_branches(values, w);

    // The exact sum rounds the true sum once, whatever the order of the
    // pushes, so adding the new values and taking back the old ones gives the
    // bits of a fresh sum. `ExactSum` never rounds before it is read. After a
    // long gap a fresh sum is cheaper.
    let mut exact = ExactSum::default();
    let mut summed = None;
    for (k, _) in branches
        .iter()
        .enumerate()
        .filter(|(_, branch)| **branch == Branch::Exact)
    {
        match summed {
            Some(last) if k - last <= w / 2 => {
                for j in last..k {
                    exact.push(values[j + w]);
                    exact.push(-values[j]);
                }
            }
            _ => {
                exact = ExactSum::default();
                values[k..k + w].iter().for_each(|&v| exact.push(v));
            }
        }
        summed = Some(k);
        out[k] = Some(finish(exact.total()));
    }

    // The plain sum depends on the order of its additions, so it cannot
    // slide. Add up `LANES` windows at a time instead.
    for first in (0..out.len()).step_by(LANES) {
        let first = first.min(out.len() - LANES);
        let block = &branches[first..first + LANES];
        if block.contains(&Branch::Plain) {
            let sums = lane_sums(&values[first..first + LANES + w - 1]);
            for (k, (sum, &branch)) in sums.into_iter().zip(block).enumerate() {
                if branch == Branch::Plain {
                    out[first + k] = Some(finish(sum));
                }
            }
        }
    }
}

/// Whether every value is a multiple of one power of two that is coarse
/// enough for any sum of up to `w` of them to be exact. True for integers and
/// for most data that started as `f32`.
///
/// `bound` is a power of two above `w * max`, even after that product is
/// rounded, and at least twice every value as `w >= 2`. Around
/// `1.5 * bound` floats are `unit = bound * 2^-52` apart, so adding `shift`
/// rounds a value to a multiple of `unit` and subtracting it again is exact:
/// a value survives only if it is such a multiple. Each partial sum is then
/// a multiple of `unit` below `2^52 * unit`, which a float holds exactly.
/// If `w * max` is subnormal, `bound` is zero, every value passes, and sums
/// are exact because all floats are multiples of the smallest one.
fn on_common_grid(values: &[f64], w: usize) -> bool {
    let max = values.iter().fold(0.0_f64, |max, v| max.max(v.abs()));
    let bound = 2.0 * power_of_two_scale(w as f64 * max);
    let shift = 1.5 * bound;
    values.iter().all(|&v| (v + shift) - shift == v)
}

/// Sums of windows that satisfy [`on_common_grid`].
///
/// No addition rounds, so the plain sum is the true sum, the exact sum is
/// too, and it does not matter which one [`window_sum`] picks. `sum` holds
/// `w - 1` or `w` values of a window at all times, so it is exact as well.
///
/// Only the sign of a zero needs care. The plain sum starts at `-0.0` and
/// keeps it only if every value is `-0.0`. Any other zero sum is `0.0`, from
/// the exact sum too, and here `sum` starts at `0.0` and never turns `-0.0`.
fn slide_grid_sum(values: &[f64], w: usize, out: &mut [Option<f64>], finish: impl Fn(f64) -> f64) {
    let mut sum = 0.0;
    let mut negative_zeros = 0; // in a row, up to the current value
    for (i, &value) in values.iter().enumerate() {
        if i >= w {
            sum -= values[i - w];
        }
        sum += value;
        if value == 0.0 && value.is_sign_negative() {
            negative_zeros += 1;
        } else {
            negative_zeros = 0;
        }
        if i + 1 >= w {
            let sum = if negative_zeros >= w { -0.0 } else { sum };
            out[i + 1 - w] = Some(finish(sum));
        }
    }
}

/// The branch that [`plain_sum`] picks for each window, from approximate sums.
///
/// `plain_sum` keeps its sum when `w * EPSILON * abs_sum <= 1e-12 * |sum|`,
/// where both sums are rounded folds. Let `T` be the true sum of the absolute
/// values. The folds and [`approximate_sums`] all pass a value through at
/// most `w` additions, so each errs by at most about `w * EPSILON / 2 * T`,
/// and the two versions of a sum are within `w * EPSILON * T` of each other.
/// `margin` is eight times that, relative to `T`, which leaves room for
/// `abs_sum` standing in for `T` and for the few roundings of the comparison
/// itself. A window further than `slack` from the limit is thus on the same
/// side for `plain_sum`.
///
/// The bounds need products that do not underflow, hence the lower limit on
/// `abs_sum`. Nothing overflows, as values are below [`HUGE`]. A sum of
/// absolute values is zero only if they all are, and `plain_sum` keeps those.
fn sum_branches(values: &[f64], w: usize) -> Vec<Branch> {
    let relative_error = w as f64 * f64::EPSILON;
    let margin = 8.0 * (w as f64 + 4.0) * f64::EPSILON;
    let abs_sums = approximate_sums(values, w, f64::abs);
    let sums = approximate_sums(values, w, |v| v);
    abs_sums
        .into_iter()
        .zip(sums)
        .map(|(abs_sum, sum)| {
            let error = relative_error * abs_sum;
            let limit = 1e-12 * sum.abs();
            let slack = margin * abs_sum * (relative_error + 1e-12);
            if abs_sum == 0.0 {
                Branch::Plain
            } else if abs_sum < 1e-250 {
                Branch::Unsure
            } else if error > limit + slack {
                Branch::Exact
            } else if error + slack < limit {
                Branch::Plain
            } else {
                Branch::Unsure
            }
        })
        .collect()
}

/// The sum of `term` over each window, up to rounding, in O(1) per window.
///
/// Cut into blocks of `w` values, a window is the end of one block plus the
/// start of the next. Nothing is subtracted, so no error is carried along
/// and each value passes through at most `w` additions.
fn approximate_sums(values: &[f64], w: usize, term: impl Fn(f64) -> f64) -> Vec<f64> {
    let windows = values.len() + 1 - w;
    let mut sums = vec![0.0; windows];
    for block in (0..windows).step_by(w) {
        let mut end_of_block = 0.0;
        for k in (block..block + w).rev() {
            end_of_block += term(values[k]);
            if k < windows {
                sums[k] = end_of_block;
            }
        }
        let mut start_of_next = 0.0;
        for k in block + 1..(block + w).min(windows) {
            start_of_next += term(values[k + w - 1]);
            sums[k] += start_of_next;
        }
    }
    sums
}

/// The plain sums of the [`LANES`] windows in `values`, one per lane.
///
/// Lane `k` adds the values of window `k` in order, starting from `-0.0` as
/// `Iterator::sum` does, so it has the bits of [`plain_sum`].
fn lane_sums(values: &[f64]) -> [f64; LANES] {
    let mut sums = [-0.0; LANES];
    for row in values.windows(LANES) {
        for (sum, value) in sums.iter_mut().zip(row) {
            *sum += value;
        }
    }
    sums
}

/// [`rolling_windows`] kernel for [`window_std_dev`].
pub(super) fn fill_std_devs(values: &[f64], w: usize, out: &mut [Option<f64>]) {
    // A window of equal values has a deviation of zero.
    let mut equal = 0; // in a row, up to the current value
    let mut previous = f64::NAN;
    for (i, &value) in values.iter().enumerate() {
        equal = if value == previous { equal + 1 } else { 1 };
        previous = value;
        if equal >= w {
            out[i + 1 - w] = Some(0.0);
        }
    }

    for first in (0..out.len()).step_by(LANES) {
        let first = first.min(out.len() - LANES);
        let block = &mut out[first..first + LANES];
        if block.iter().all(Option::is_some) {
            continue;
        }
        let variances = lane_variances(&values[first..first + LANES + w - 1], w);
        for (std_dev, variance) in block.iter_mut().zip(variances) {
            // As in `window_std_dev`, which rescales the values otherwise.
            // The variance of equal values is zero, so theirs stay as set.
            if variance.is_normal() {
                *std_dev = Some(variance.sqrt());
            }
        }
    }
}

/// The variances of the [`LANES`] windows in `values`, one per lane, with the
/// operations of [`window_std_dev`] in the same order.
fn lane_variances(values: &[f64], w: usize) -> [f64; LANES] {
    let count = w as f64;
    let mut origins = [0.0; LANES];
    origins.copy_from_slice(&values[..LANES]);

    let mut mean_offsets = [-0.0; LANES];
    for row in values.windows(LANES) {
        for ((sum, value), origin) in mean_offsets.iter_mut().zip(row).zip(&origins) {
            *sum += value - origin;
        }
    }
    mean_offsets.iter_mut().for_each(|sum| *sum /= count);

    let mut variances = [-0.0; LANES];
    for row in values.windows(LANES) {
        for (((sum, value), origin), mean_offset) in variances
            .iter_mut()
            .zip(row)
            .zip(&origins)
            .zip(&mean_offsets)
        {
            // `powi`, as there: without optimizations it is not always `x * x`.
            *sum += (value - origin - mean_offset).powi(2);
        }
    }
    variances.iter_mut().for_each(|sum| *sum /= count);
    variances
}
