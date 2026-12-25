//! Exponentially weighted moving average (EWMA) statistics.
//!
//! [`ExponentiallyWeightedMovingAverage`] computes a weighted moving average
//! where the weights decay exponentially: the most recent observation carries
//! the highest weight. The smoothing-factor options (`alpha`, `span`, `com`,
//! `half_life`) and the `adjust`, `min_periods`, and `ignore_na` flags follow
//! the pandas `DataFrame.ewm` conventions.

use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{
    ensure_fitted, ensure_required_present, with_fresh_generated_names,
};
use crate::traits::{Error, Fit, Result, Transform};
use polars::prelude::*;
use std::collections::HashSet;

/// How the EWMA smoothing factor is configured.
///
/// Every variant is converted to an `alpha` in `(0, 1]` at fit time. For the
/// [`EWMAStatistic::Mean`] statistic an `alpha` of `1.0` disables smoothing
/// (the output equals the input).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum EWMASmoothing {
    /// Direct smoothing factor in `(0, 1]`.
    Alpha(f64),
    /// `alpha = 2 / (span + 1)`, with `span >= 1`.
    Span(f64),
    /// Center of mass: `alpha = 1 / (1 + com)`, with `com >= 0`.
    Com(f64),
    /// `alpha = 1 - exp(ln(0.5) / half_life)`, with `half_life > 0`.
    ///
    /// Very large half-lives give an `alpha` below `f64::EPSILON / 2`, where
    /// `1 - alpha` rounds to `1.0`: the weights are then equal to within f64
    /// precision, so the mean of `n` rows is the plain mean, off from exact
    /// weighting by a relative amount of about `n * alpha`.
    HalfLife(f64),
}

/// The statistic to compute.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum EWMAStatistic {
    /// Exponentially weighted mean.
    Mean,
    /// Exponentially weighted standard deviation.
    Std,
    /// Exponentially weighted variance.
    Var,
}

/// Compute exponentially weighted moving average statistics.
///
/// At each row `i` the weighted statistic is computed over the series seen so
/// far, with exponentially decaying weights. The most recent observation has
/// the highest weight.
///
/// The smoothing factor is configured through [`EWMASmoothing`]. The `adjust`
/// flag controls the normalization of the [`EWMAStatistic::Mean`] statistic:
/// with `adjust = true` (the default) the mean is a normalized weighted
/// average `(Σ (1-α)^j * x[i-j]) / (Σ (1-α)^j)`; with `adjust = false` it is
/// the recursive form `y[i] = α * x[i] + (1-α) * y[i-1]`, initialised to
/// `x[0]`.
///
/// For [`EWMAStatistic::Var`] and [`EWMAStatistic::Std`], the exponentially
/// weighted variance recurrence
/// `var[i] = (1-α) * (var[i-1] + α * (x[i] - mean[i-1])^2)` is used, with the
/// running mean following the unadjusted recursion. This is the biased
/// estimator (pandas `bias=True` form); pandas defaults to the unbiased
/// `bias=False` estimator, so `Var`/`Std` diverge from pandas' default.
/// Variance requires at least two observations, so the output is `null` until
/// two non-null values have been seen. `adjust` does not affect the
/// variance/standard deviation.
///
/// Null handling follows the `ignore_na` option: when `false` (default) a
/// `null` in the input propagates to `null` in the output from that row on
/// (the recursion cannot continue); when `true`, `null` rows produce `null`
/// output but do not advance the recursive state, so later non-null rows
/// continue correctly. `NaN` values are treated as values, not as missing, and
/// propagate through the recursion.
///
/// `min_periods` (default `0`) is the minimum number of non-null observations
/// required before a non-null value is produced. Rows before that point get
/// `null`.
///
/// New `Float64` columns named `{column}_ewm_{statistic}_{alpha}` are appended
/// (e.g. `value_ewm_mean_0.5`). A generated name that collides with an existing
/// input column or with another generated name is rejected at fit time with
/// [`Error::InvalidInput`]; existing columns otherwise pass through unchanged.
///
/// Call `fit` again after configuring an already fitted transformer.
///
/// # Example
///
/// ```rust
/// use featrs::time_series::ewma::{EWMASmoothing, ExponentiallyWeightedMovingAverage};
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("value".into(), &[1.0_f64, 2.0, 3.0]));
/// let df = DataFrame::new(3, vec![col])?;
///
/// let mut e = ExponentiallyWeightedMovingAverage::new(&["value"], EWMASmoothing::Alpha(0.5));
/// e.fit(df.clone())?;
/// let out = e.transform(df)?;
/// assert_eq!(out.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExponentiallyWeightedMovingAverage {
    fitted: bool,
    columns: Vec<String>,
    smoothing: EWMASmoothing,
    statistic: EWMAStatistic,
    adjust: bool,
    min_periods: usize,
    ignore_na: bool,
    alpha: f64,
}

impl ExponentiallyWeightedMovingAverage {
    /// Create a new EWMA transformer for `columns` using `smoothing`.
    ///
    /// Defaults to the [`EWMAStatistic::Mean`] statistic, `adjust = true`,
    /// `min_periods = 0`, and `ignore_na = false`.
    pub fn new(columns: &[&str], smoothing: EWMASmoothing) -> Self {
        Self {
            fitted: false,
            columns: columns.iter().map(|s| s.to_string()).collect(),
            smoothing,
            statistic: EWMAStatistic::Mean,
            adjust: true,
            min_periods: 0,
            ignore_na: false,
            alpha: 0.0,
        }
    }

    /// Set the statistic to compute (default: [`EWMAStatistic::Mean`]).
    pub fn statistic(mut self, s: EWMAStatistic) -> Self {
        self.statistic = s;
        self.fitted = false;
        self
    }

    /// Set whether the mean uses adjusted (normalized) weights.
    ///
    /// Defaults to `true` (pandas default).
    pub fn adjust(mut self, b: bool) -> Self {
        self.adjust = b;
        self.fitted = false;
        self
    }

    /// Set the minimum number of non-null observations required before a
    /// non-null value is produced (default: `0`).
    pub fn min_periods(mut self, p: usize) -> Self {
        self.min_periods = p;
        self.fitted = false;
        self
    }

    /// Set whether `null` values are skipped rather than propagated.
    ///
    /// Defaults to `false` (a `null` propagates to `null` output from that row
    /// on).
    pub fn ignore_na(mut self, b: bool) -> Self {
        self.ignore_na = b;
        self.fitted = false;
        self
    }

    /// Resolve the configured [`EWMASmoothing`] into an `alpha` in `(0, 1]`,
    /// validating the parameter range.
    fn resolve_alpha(&self) -> Result<f64> {
        let alpha = match self.smoothing {
            EWMASmoothing::Alpha(a) => {
                if a <= 0.0 || a > 1.0 {
                    return Err(Error::InvalidInput(format!(
                        "EWMA: alpha must be in (0, 1], got {}",
                        a
                    )));
                }
                a
            }
            EWMASmoothing::Span(s) => {
                if s < 1.0 {
                    return Err(Error::InvalidInput(format!(
                        "EWMA: span must be >= 1, got {}",
                        s
                    )));
                }
                2.0 / (s + 1.0)
            }
            EWMASmoothing::Com(c) => {
                if c < 0.0 {
                    return Err(Error::InvalidInput(format!(
                        "EWMA: com must be >= 0, got {}",
                        c
                    )));
                }
                1.0 / (1.0 + c)
            }
            EWMASmoothing::HalfLife(h) => {
                if h <= 0.0 {
                    return Err(Error::InvalidInput(format!(
                        "EWMA: half_life must be > 0, got {}",
                        h
                    )));
                }
                // The pandas form `1 - 0.5^(1/h)` loses digits as `0.5^(1/h)`
                // nears 1; below sqrt(EPSILON) the exact `-expm1(-ln 2 / h)`
                // takes over, so every alpha the pandas form gave keeps its value.
                let alpha = 1.0 - (0.5_f64).powf(1.0 / h);
                if alpha >= f64::EPSILON.sqrt() {
                    alpha
                } else {
                    -(-std::f64::consts::LN_2 / h).exp_m1()
                }
            }
        };
        if !alpha.is_finite() {
            return Err(Error::InvalidInput(format!(
                "EWMA: smoothing yields non-finite alpha {}",
                alpha
            )));
        }
        if alpha <= 0.0 || alpha > 1.0 {
            return Err(Error::InvalidInput(format!(
                "EWMA: smoothing yields alpha {} outside (0, 1]",
                alpha
            )));
        }
        Ok(alpha)
    }

    /// The generated output column name for `col`.
    fn output_name(&self, col: &str) -> String {
        let stat = match self.statistic {
            EWMAStatistic::Mean => "mean",
            EWMAStatistic::Std => "std",
            EWMAStatistic::Var => "var",
        };
        format!("{col}_ewm_{stat}_{}", self.alpha)
    }

    /// Compute the EWMA statistic for one column of values.
    fn compute_column(&self, vals: &[Option<f64>]) -> Vec<Option<f64>> {
        let alpha = self.alpha;
        let min_obs = match self.statistic {
            EWMAStatistic::Std | EWMAStatistic::Var => self.min_periods.max(2),
            EWMAStatistic::Mean => self.min_periods,
        };

        let mut out = Vec::with_capacity(vals.len());
        let mut broken = false;
        let mut seen = 0usize;

        // Unadjusted mean state.
        let mut prev: Option<f64> = None;
        // Adjusted mean state (running weighted mean and normalizer).
        let mut wmean = 0.0_f64;
        let mut wnorm = 0.0_f64;
        // Variance state: running EWMA mean and variance. Once the variance
        // recurrence overflows, the standard deviation `esd` carries the state
        // instead, so large deviations are never squared.
        let mut emean = 0.0_f64;
        // The mean is the unevaluated sum `emean + emean_lo`, so the part a large mean
        // rounds away (1e16 + 1, issue #649) still counts in later deviations.
        let mut emean_lo = 0.0_f64;
        let mut evar = 0.0_f64;
        let mut esd: Option<f64> = None;
        let sqrt_keep = (1.0 - alpha).sqrt();
        // One sqrt, not sqrt_keep * sqrt_alpha: at alpha = 0.5 the product is one ulp above 0.5.
        let sqrt_keep_alpha = ((1.0 - alpha) * alpha).sqrt();

        for &v in vals {
            match v {
                None => {
                    if self.ignore_na {
                        out.push(None);
                    } else {
                        broken = true;
                        out.push(None);
                    }
                }
                Some(x) => {
                    if broken {
                        out.push(None);
                        continue;
                    }
                    seen += 1;
                    let value = match self.statistic {
                        EWMAStatistic::Mean => {
                            if self.adjust {
                                // Update the normalized mean itself: a convex combination
                                // of finite values cannot overflow as the raw sum can.
                                // The old weight is kept / wnorm, not 1 - 1 / wnorm, which
                                // rounds to zero when kept is below half an ulp of 1.
                                if wnorm == 0.0 {
                                    wnorm = 1.0;
                                    wmean = x;
                                } else {
                                    let kept = (1.0 - alpha) * wnorm;
                                    wnorm = 1.0 + kept;
                                    let next = (kept / wnorm) * wmean + x / wnorm;
                                    // The exact update is a convex combination; keep it in
                                    // bounds despite each term rounding on its own.
                                    wmean = if wmean.is_finite() && x.is_finite() {
                                        next.clamp(wmean.min(x), wmean.max(x))
                                    } else {
                                        next
                                    };
                                }
                                wmean
                            } else {
                                let y = match prev {
                                    Some(p) => alpha * x + (1.0 - alpha) * p,
                                    None => x,
                                };
                                prev = Some(y);
                                y
                            }
                        }
                        EWMAStatistic::Var | EWMAStatistic::Std => {
                            if seen == 1 {
                                // First sample: seed the mean, variance is
                                // undefined (not emitted because seen < 2).
                                emean = x;
                                emean_lo = 0.0;
                                evar = 0.0;
                                esd = None;
                                0.0
                            } else {
                                let gap = x - emean;
                                let d = if gap.is_finite() { gap - emean_lo } else { gap };
                                if esd.is_none() {
                                    // Same expression as before the fallback existed, bit for bit.
                                    let next = (1.0 - alpha) * (evar + alpha * (d * d));
                                    // A finite variance below f64::MIN_POSITIVE cannot carry a
                                    // positive spread: d * d underflowed (issue #508), or the
                                    // subnormal result lost the bits a representable d still has.
                                    // Keep the standard deviation as the state instead. A true
                                    // zero (constant series) stays on the variance path.
                                    let positive = evar > 0.0 || d != 0.0;
                                    if next.is_finite() && !(positive && next < f64::MIN_POSITIVE) {
                                        evar = next;
                                    } else {
                                        esd = Some(evar.sqrt());
                                    }
                                }
                                if let Some(sd) = esd {
                                    // sqrt of (1-α) * (var + α * d^2), without forming d^2;
                                    // both terms are scaled first so hypot itself cannot overflow.
                                    esd = Some(if sd.is_nan() || d.is_nan() {
                                        // hypot(inf, NaN) and hypot(NaN, inf) are inf; NaN must propagate.
                                        f64::NAN
                                    } else if d.is_finite() {
                                        (sqrt_keep * sd).hypot(sqrt_keep_alpha * d)
                                    } else {
                                        // The deviation itself overflowed: work in halves.
                                        let half = x / 2.0 - emean / 2.0;
                                        (sqrt_keep * (sd / 2.0)).hypot(sqrt_keep_alpha * half) * 2.0
                                    });
                                }
                                // mean += alpha * d, keeping the rounding error in emean_lo.
                                let (sum, err) = two_sum(emean, alpha * d);
                                if d.is_finite() && sum.is_finite() {
                                    (emean, emean_lo) = two_sum(sum, emean_lo + err);
                                } else {
                                    // The deviation overflowed (or is NaN): the absolute update.
                                    emean = alpha * x + (1.0 - alpha) * emean;
                                    emean_lo = 0.0;
                                }
                                match (esd, self.statistic) {
                                    (Some(sd), EWMAStatistic::Var) => sd * sd,
                                    (Some(sd), _) => sd,
                                    (None, EWMAStatistic::Var) => evar,
                                    (None, _) => evar.sqrt(),
                                }
                            }
                        }
                    };
                    if seen < min_obs {
                        out.push(None);
                    } else {
                        out.push(Some(value));
                    }
                }
            }
        }
        out
    }
}

impl Default for ExponentiallyWeightedMovingAverage {
    fn default() -> Self {
        Self::new(&[], EWMASmoothing::Alpha(0.5))
    }
}

impl Fit<DataFrame> for ExponentiallyWeightedMovingAverage {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Reset state at the top so a failed re-fit can't leave stale state.
        self.fitted = false;
        self.alpha = 0.0;

        if x.height() == 0 {
            return Err(Error::InvalidInput(
                "EWMA.fit received a DataFrame with 0 rows. Provide at least one row.".into(),
            ));
        }
        if self.columns.is_empty() {
            return Err(Error::InvalidInput(
                "EWMA: at least one column is required.".into(),
            ));
        }

        let alpha = self.resolve_alpha()?;
        self.alpha = alpha;

        // Every output name has the same suffix, so only repeated sources can collide.
        let mut seen_sources = HashSet::with_capacity(self.columns.len());
        for col in &self.columns {
            let c = x
                .column(col.as_str())
                .map_err(|_| Error::InvalidInput(format!("EWMA: column '{}' not found.", col)))?;
            if c.dtype() != &DataType::Float64 {
                return Err(Error::InvalidInput(format!(
                    "EWMA: column '{}' has dtype {}; expected Float64.",
                    col,
                    c.dtype()
                )));
            }
            let name = self.output_name(col);
            if x.column(name.as_str()).is_ok() {
                return Err(Error::InvalidInput(format!(
                    "EWMA: generated output name '{}' collides with an existing input column.",
                    name
                )));
            }
            if !seen_sources.insert(col.as_str()) {
                return Err(Error::InvalidInput(format!(
                    "EWMA: generated output name '{}' collides with another generated column.",
                    name
                )));
            }
        }

        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for ExponentiallyWeightedMovingAverage {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "ExponentiallyWeightedMovingAverage".into(),
            ));
        }
        // Reject generated names that collide with the transform input so
        // `with_column` never silently overwrites a caller-provided column.
        for col in &self.columns {
            let name = self.output_name(col);
            if x.column(name.as_str()).is_ok() {
                return Err(Error::InvalidInput(format!(
                    "EWMA.transform: generated output name '{}' collides with an existing input column.",
                    name
                )));
            }
        }
        let mut out = x.clone();

        for col in &self.columns {
            let s = x
                .column(col.as_str())
                .map_err(|e| {
                    Error::InvalidInput(format!(
                        "EWMA.transform: column '{}' not found. {}",
                        col, e
                    ))
                })?
                .as_materialized_series()
                .clone();
            let ca = s
                .f64()
                .map_err(|_| Error::InvalidInput("column must be f64".into()))?;
            let vals: Vec<Option<f64>> = ca.iter().collect();
            let computed = self.compute_column(&vals);
            let new_ca: ChunkedArray<Float64Type> = computed.into_iter().collect();
            let name = self.output_name(col);
            let new_series = super::null_unrepresentable(&s, new_ca.into_series(), None, "EWMA")?;
            out.with_column(new_series.with_name(name.as_str().into()).into())
                .map_err(|e| Error::Computation(e.to_string()))?;
        }

        Ok(out)
    }
}

impl FeatureNamesOut for ExponentiallyWeightedMovingAverage {
    /// The input columns plus `{column}_ewm_{statistic}_{alpha}`.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "ExponentiallyWeightedMovingAverage")?;
        ensure_required_present(
            input_columns,
            &self.columns,
            "ExponentiallyWeightedMovingAverage",
        )?;
        let generated: Vec<String> = self
            .columns
            .iter()
            .map(|col| self.output_name(col))
            .collect();
        with_fresh_generated_names(
            input_columns,
            generated,
            "ExponentiallyWeightedMovingAverage",
        )
    }
}

/// `a + b` and its exact rounding error (Knuth's two-sum).
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let b_part = sum - a;
    (sum, (a - (sum - b_part)) + (b - b_part))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn make_df(vals: &[f64]) -> DataFrame {
        let col = Column::from(Series::new("x".into(), vals));
        DataFrame::new(vals.len(), vec![col]).unwrap()
    }

    fn make_nulled_df(vals: &[Option<f64>]) -> DataFrame {
        let col = Column::from(Series::new("x".into(), vals));
        DataFrame::new(vals.len(), vec![col]).unwrap()
    }

    fn output(result: &DataFrame, name: &str) -> Vec<Option<f64>> {
        result.column(name).unwrap().f64().unwrap().iter().collect()
    }

    #[test]
    fn test_mean_alpha_one_equals_input() {
        let df = make_df(&[1.0, 2.0, 3.0, 4.0]);
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(1.0));
        e.fit(df.clone()).unwrap();
        let result = e.transform(df).unwrap();

        assert_eq!(
            output(&result, "x_ewm_mean_1"),
            vec![Some(1.0), Some(2.0), Some(3.0), Some(4.0)]
        );
    }

    #[test]
    fn test_mean_alpha_half_unadjusted_recursive() {
        let df = make_df(&[1.0, 2.0, 3.0]);
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5))
            .adjust(false);
        e.fit(df.clone()).unwrap();
        let result = e.transform(df).unwrap();

        let got = output(&result, "x_ewm_mean_0.5");
        assert_relative_eq!(got[0].unwrap(), 1.0, epsilon = 1e-9);
        assert_relative_eq!(got[1].unwrap(), 1.5, epsilon = 1e-9);
        assert_relative_eq!(got[2].unwrap(), 2.25, epsilon = 1e-9);
    }

    #[test]
    fn test_adjusted_mean_of_large_finite_values_does_not_overflow() {
        let adjusted = |vals: &[f64]| {
            let df = make_df(vals);
            let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5));
            e.fit(df.clone()).unwrap();
            output(&e.transform(df).unwrap(), "x_ewm_mean_0.5")
        };
        // Issue #421: a constant series keeps its value.
        let constant = adjusted(&[1.3e308, 1.3e308, 1.3e308]);
        for v in constant {
            assert_relative_eq!(
                v.unwrap(),
                1.3e308,
                epsilon = 0.0,
                max_relative = 2.0 * f64::EPSILON
            );
        }
        // Weights 0.5 and 1: (0.5 * 1.3e308 - 1.3e308) / 1.5.
        let mixed = adjusted(&[1.3e308, -1.3e308]);
        assert_relative_eq!(
            mixed[1].unwrap(),
            -1.3e308 / 3.0,
            epsilon = 0.0,
            max_relative = 2.0 * f64::EPSILON
        );
        // Ordinary input: weights 0.25, 0.5, 1.
        let ordinary = adjusted(&[1.0, 2.0, 3.0]);
        assert_relative_eq!(
            ordinary[2].unwrap(),
            4.25 / 1.75,
            epsilon = 0.0,
            max_relative = 2.0 * f64::EPSILON
        );
    }

    #[test]
    fn test_adjusted_mean_keeps_a_previous_weight_below_half_an_ulp() {
        // (1 - alpha) * 1 is 2^-53, so 1 + 2^-53 rounds to 1 and 1 - 1 / wnorm is 0.
        let alpha = 0.9999999999999999;
        let adjusted = |vals: &[f64]| {
            let df = make_df(vals);
            let mut e =
                ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(alpha));
            e.fit(df.clone()).unwrap();
            let name = e.output_name("x");
            output(&e.transform(df).unwrap(), &name)
        };
        let kept = 1.0 - alpha;
        assert_eq!(adjusted(&[1e308, 0.0])[1], Some(kept * 1e308));
        assert_eq!(adjusted(&[f64::INFINITY, 0.0])[1], Some(f64::INFINITY));
    }

    #[test]
    fn test_adjusted_mean_stays_between_the_previous_mean_and_the_new_value() {
        let adjusted = |vals: &[f64], alpha: f64| {
            let df = make_df(vals);
            let mut e =
                ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(alpha));
            e.fit(df.clone()).unwrap();
            let name = e.output_name("x");
            output(&e.transform(df).unwrap(), &name)
        };
        // Independent rounding of the two terms used to overflow past f64::MAX.
        assert_eq!(adjusted(&[f64::MAX; 4], 0.5), [Some(f64::MAX); 4]);
        assert_eq!(adjusted(&[f64::MAX; 2], 0.1), [Some(f64::MAX); 2]);
        let near = adjusted(&[1e308, f64::MAX], 0.9999999999999999)[1].unwrap();
        assert!(near.is_finite() && near >= 1e308);
        // ...and to round a constant subnormal series to zero.
        let tiny = f64::from_bits(1);
        assert_eq!(adjusted(&[tiny, tiny], 1e-16), [Some(tiny); 2]);
    }

    #[test]
    fn test_adjusted_and_unadjusted_differ_early_converge_later() {
        let df = make_df(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let mut adj = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5));
        adj.fit(df.clone()).unwrap();
        let adj_out = output(&adj.transform(df.clone()).unwrap(), "x_ewm_mean_0.5");

        let mut unadj = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5))
            .adjust(false);
        unadj.fit(df.clone()).unwrap();
        let unadj_out = output(&unadj.transform(df).unwrap(), "x_ewm_mean_0.5");

        // Early rows differ.
        assert!(adj_out[1].unwrap() != unadj_out[1].unwrap());
        // Later rows converge.
        assert_relative_eq!(adj_out[7].unwrap(), unadj_out[7].unwrap(), epsilon = 0.05);
    }

    #[test]
    fn test_span_matches_equivalent_alpha() {
        // span = 3 => alpha = 2 / (3 + 1) = 0.5.
        let df = make_df(&[1.0, 2.0, 3.0, 4.0]);
        let mut span = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Span(3.0));
        span.fit(df.clone()).unwrap();
        let span_out = output(&span.transform(df.clone()).unwrap(), "x_ewm_mean_0.5");

        let mut alpha = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5));
        alpha.fit(df.clone()).unwrap();
        let alpha_out = output(&alpha.transform(df).unwrap(), "x_ewm_mean_0.5");

        assert_eq!(span_out, alpha_out);
    }

    #[test]
    fn test_com_matches_equivalent_alpha() {
        // com = 1 => alpha = 1 / (1 + 1) = 0.5.
        let df = make_df(&[1.0, 2.0, 3.0]);
        let mut com = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Com(1.0));
        com.fit(df.clone()).unwrap();
        let com_out = output(&com.transform(df.clone()).unwrap(), "x_ewm_mean_0.5");

        let mut alpha = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5));
        alpha.fit(df.clone()).unwrap();
        let alpha_out = output(&alpha.transform(df).unwrap(), "x_ewm_mean_0.5");

        assert_eq!(com_out, alpha_out);
    }

    #[test]
    fn test_half_life_matches_equivalent_alpha() {
        // half_life = 1 => alpha = 1 - 0.5^(1/1) = 0.5.
        let df = make_df(&[1.0, 2.0, 3.0]);
        let mut hl = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::HalfLife(1.0));
        hl.fit(df.clone()).unwrap();
        let hl_out = output(&hl.transform(df.clone()).unwrap(), "x_ewm_mean_0.5");

        let mut alpha = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5));
        alpha.fit(df.clone()).unwrap();
        let alpha_out = output(&alpha.transform(df).unwrap(), "x_ewm_mean_0.5");

        assert_eq!(hl_out, alpha_out);
    }

    #[test]
    fn test_large_finite_half_life_fits_with_a_positive_alpha() {
        let df = make_df(&[1.0, 2.0]);
        for h in [1e9, 1e15, 1e17, 1e300] {
            let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::HalfLife(h));
            e.fit(df.clone()).unwrap();
            let expected = -(-std::f64::consts::LN_2 / h).exp_m1();
            assert_relative_eq!(
                e.alpha,
                expected,
                epsilon = 0.0,
                max_relative = f64::EPSILON
            );
            // Adjusted mean of [1, 2]: (1 * (1 - alpha) + 2) / ((1 - alpha) + 1).
            let result = e.transform(df.clone()).unwrap();
            let got = output(&result, &format!("x_ewm_mean_{}", e.alpha));
            let exact = ((1.0 - expected) + 2.0) / ((1.0 - expected) + 1.0);
            assert_eq!(got[0], Some(1.0));
            assert_relative_eq!(
                got[1].unwrap(),
                exact,
                epsilon = 0.0,
                max_relative = 4.0 * f64::EPSILON
            );
        }
    }

    #[test]
    fn test_half_life_alpha_keeps_the_pandas_value_where_it_is_precise() {
        for h in [0.5, 2.0, 21.0, 252.0, 1e4, 1e7] {
            let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::HalfLife(h));
            e.fit(make_df(&[1.0])).unwrap();
            assert_eq!(e.alpha, 1.0 - 0.5_f64.powf(1.0 / h));
        }
    }

    #[test]
    fn test_invalid_half_lives_are_rejected_with_the_right_reason() {
        let reason = |h: f64| {
            let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::HalfLife(h));
            match e.fit(make_df(&[1.0])).unwrap_err() {
                Error::InvalidInput(message) => message,
                other => panic!("unexpected error {other:?}"),
            }
        };
        assert!(reason(0.0).contains("half_life must be > 0"));
        assert!(reason(-1.0).contains("half_life must be > 0"));
        assert!(reason(f64::INFINITY).contains("alpha 0 outside (0, 1]"));
        assert!(reason(f64::NAN).contains("non-finite alpha NaN"));
    }

    #[test]
    fn test_var_constant_input_is_zero() {
        let df = make_df(&[2.0, 2.0, 2.0, 2.0]);
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5))
            .statistic(EWMAStatistic::Var);
        e.fit(df.clone()).unwrap();
        let result = e.transform(df).unwrap();

        let got = output(&result, "x_ewm_var_0.5");
        assert!(got[0].is_none());
        for v in got.iter().skip(1) {
            assert_relative_eq!(v.unwrap(), 0.0, epsilon = 1e-9);
        }
    }

    #[test]
    fn test_var_increasing_input_monotonic() {
        let df = make_df(&[1.0, 2.0, 3.0, 4.0]);
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5))
            .statistic(EWMAStatistic::Var);
        e.fit(df.clone()).unwrap();
        let result = e.transform(df).unwrap();

        let got = output(&result, "x_ewm_var_0.5");
        assert!(got[0].is_none());
        for i in 1..got.len() - 1 {
            assert!(got[i + 1].unwrap() > got[i].unwrap());
        }
    }

    fn ewm_stat(vals: &[f64], alpha: f64, statistic: EWMAStatistic) -> Vec<Option<f64>> {
        let df = make_df(vals);
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(alpha))
            .statistic(statistic);
        e.fit(df.clone()).unwrap();
        let result = e.transform(df).unwrap();
        result.columns()[1].f64().unwrap().iter().collect()
    }

    #[test]
    fn test_variance_with_full_weight_on_the_latest_value_is_zero() {
        // Issue #422: alpha = 1 used to give NaN once the deviation squared overflowed.
        assert_eq!(
            ewm_stat(&[0.0, 1e200], 1.0, EWMAStatistic::Var)[1],
            Some(0.0)
        );
        assert_eq!(
            ewm_stat(&[0.0, 1e200], 1.0, EWMAStatistic::Std)[1],
            Some(0.0)
        );
    }

    #[test]
    fn test_std_of_large_finite_deviations_stays_finite() {
        let close = |got: Option<f64>, expected: f64| {
            assert_relative_eq!(
                got.unwrap(),
                expected,
                epsilon = 0.0,
                max_relative = 4.0 * f64::EPSILON
            );
        };
        // var = 0.5 * (0 + 0.5 * (2e200)^2) = 1e400, so std = 1e200 (issue #422).
        close(
            ewm_stat(&[1e200, -1e200], 0.5, EWMAStatistic::Std)[1],
            1e200,
        );
        // The deviation itself overflows here: 1.5e308 - (-1.5e308).
        close(
            ewm_stat(&[-1.5e308, 1.5e308], 0.5, EWMAStatistic::Std)[1],
            1.5e308,
        );
        // Ordinary input, step by step: var1 = 0.5 * (0 + 0.5 * (4 - 0)^2) = 4,
        // mean1 = 2; var2 = 0.5 * (4 + 0.5 * (6 - 2)^2) = 6.
        let var = ewm_stat(&[0.0, 4.0, 6.0], 0.5, EWMAStatistic::Var);
        close(var[1], 4.0);
        close(var[2], 0.5 * (4.0 + 0.5 * 16.0));
        // Past the first fallback step: std2 = 1.7e308 and mean2 = 0, so
        // std3 = sqrt(0.5 * (1 + 0.5)) * 1.7e308 and, with mean3 = 0.85e308,
        // std4 = sqrt(0.5 * (0.75 + 0.5 * 0.25)) * 1.7e308.
        let std = ewm_stat(&[-1.7e308, 1.7e308, 1.7e308, 0.0], 0.5, EWMAStatistic::Std);
        close(std[2], 0.75_f64.sqrt() * 1.7e308);
        close(std[3], 0.4375_f64.sqrt() * 1.7e308);
    }

    #[test]
    fn test_variance_beyond_the_f64_range_is_null() {
        // Issue #556: var = 0.5 * 0.5 * (2e200)^2 = 1e400 cannot be represented.
        assert_eq!(
            ewm_stat(&[1e200, -1e200], 0.5, EWMAStatistic::Var),
            vec![None, None]
        );
        assert_eq!(
            ewm_stat(&[-1e300, 1e300, -1e300], 0.5, EWMAStatistic::Var)[1..],
            [None, None]
        );
        // Infinite input is carried through.
        let var = ewm_stat(&[1.0, f64::INFINITY], 0.5, EWMAStatistic::Var);
        assert!(!var[1].unwrap().is_finite());
    }

    #[test]
    fn test_std_of_tiny_distinct_values_does_not_underflow() {
        // Issue #508: (2e-200)^2 underflows to zero, so the variance update
        // returned a finite zero instead of reaching the std fallback.
        for v in [1.0_f64, 1e-200] {
            let std = ewm_stat(&[-v, v], 0.5, EWMAStatistic::Std);
            assert!(std[0].is_none());
            assert_relative_eq!(
                std[1].unwrap(),
                v,
                epsilon = 0.0,
                max_relative = 4.0 * f64::EPSILON
            );
        }
    }

    #[test]
    fn test_std_of_tiny_values_keeps_zero_spread_and_later_spread() {
        // A constant series has zero spread; a single observation is undefined.
        let constant = ewm_stat(&[1e-200, 1e-200, 1e-200], 0.5, EWMAStatistic::Std);
        assert!(constant[0].is_none());
        assert_eq!(constant[1], Some(0.0));
        assert_eq!(constant[2], Some(0.0));
        assert_eq!(ewm_stat(&[1e-200], 0.5, EWMAStatistic::Std), vec![None]);

        // Past the first emitted row: std2 = v and mean2 = 0, so with v = 1e-200,
        // std3 = sqrt(0.75) * v and std4 = sqrt(0.4375) * v.
        let v = 1e-200;
        let std = ewm_stat(&[-v, v, v, 0.0], 0.5, EWMAStatistic::Std);
        assert_relative_eq!(
            std[2].unwrap(),
            0.75_f64.sqrt() * v,
            epsilon = 0.0,
            max_relative = 4.0 * f64::EPSILON
        );
        assert_relative_eq!(
            std[3].unwrap(),
            0.4375_f64.sqrt() * v,
            epsilon = 0.0,
            max_relative = 4.0 * f64::EPSILON
        );
    }

    #[test]
    fn test_finite_variance_keeps_the_original_multiplication_order() {
        // alpha * (d * d) and (alpha * d) * d differ in the last bit here.
        assert_eq!(
            ewm_stat(
                &[0.0, 3.149450053145106],
                0.4745706786885481,
                EWMAStatistic::Var
            )[1],
            Some(2.473344761126443)
        );
    }

    #[test]
    fn test_variance_is_unchanged_by_a_large_constant_shift() {
        // At 1e16 the ulp is 2, so an absolute running mean of 1e16 + 1 rounded back to
        // 1e16 and the last deviation vanished: 0.5 instead of 0.75 (issue #649).
        for stat in [EWMAStatistic::Var, EWMAStatistic::Std] {
            let base = ewm_stat(&[0.0, 2.0, 0.0], 0.5, stat);
            let shifted = ewm_stat(&[1e16, 1e16 + 2.0, 1e16], 0.5, stat);
            assert_eq!(shifted, base);
        }
        assert_eq!(
            ewm_stat(&[0.0, 2.0, 0.0], 0.5, EWMAStatistic::Var)[2],
            Some(0.75)
        );
    }

    #[test]
    fn test_variance_after_a_large_first_value_matches_the_exact_recurrence() {
        // The mean decays from the outlier and later deviations must be measured from it,
        // not from the first value: 1.0 - 1e16 and 0.0 - 1e16 are the same f64.
        // Expected values are the exact rational recurrence, rounded.
        let close = |got: Option<f64>, want: f64| {
            let got = got.unwrap();
            assert!((got - want).abs() <= want * 1e-12, "{got} vs {want}");
        };
        let mut vals = vec![1e16];
        vals.extend([0.0; 128]);
        vals.push(1.0);
        close(
            *ewm_stat(&vals, 0.5, EWMAStatistic::Var).last().unwrap(),
            0.25000014693679384,
        );
        close(
            *ewm_stat(&vals, 0.5, EWMAStatistic::Std).last().unwrap(),
            0.5000001469367723,
        );

        let vals = [2.0_f64.powi(54), 0.0, 0.0, 0.0, 1.0];
        let alpha = 1.0 - 2.0_f64.powi(-40);
        close(
            *ewm_stat(&vals, alpha, EWMAStatistic::Var).last().unwrap(),
            9.09716746377026e-13,
        );
        close(
            *ewm_stat(&vals, alpha, EWMAStatistic::Std).last().unwrap(),
            9.537907246230833e-7,
        );
    }

    #[test]
    fn test_nan_std_stays_nan_after_an_infinite_deviation() {
        // inf - inf leaves esd NaN; hypot(NaN, inf) is inf, so the next -inf deviation
        // must not bring it back.
        for stat in [EWMAStatistic::Var, EWMAStatistic::Std] {
            let out = ewm_stat(&[f64::INFINITY, f64::INFINITY, 1.0], 0.5, stat);
            assert!(out[1].unwrap().is_nan() && out[2].unwrap().is_nan());
        }
    }

    #[test]
    fn test_std_of_opposite_max_values_is_max() {
        // sqrt(0.5) * sqrt(0.5) rounds one ulp above 0.5 and used to overflow here.
        assert_eq!(
            ewm_stat(&[-f64::MAX, f64::MAX], 0.5, EWMAStatistic::Std)[1],
            Some(f64::MAX)
        );
    }

    #[test]
    fn test_nan_after_an_infinite_std_propagates() {
        for stat in [EWMAStatistic::Var, EWMAStatistic::Std] {
            let out = ewm_stat(&[0.0, f64::INFINITY, f64::NAN, 1.0], 0.5, stat);
            assert_eq!(out[1], Some(f64::INFINITY));
            assert!(out[2].unwrap().is_nan() && out[3].unwrap().is_nan());
        }
    }

    #[test]
    fn test_std_is_sqrt_of_var() {
        let df = make_df(&[1.0, 3.0, 5.0, 7.0]);
        let mut var = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5))
            .statistic(EWMAStatistic::Var);
        var.fit(df.clone()).unwrap();
        let var_out = output(&var.transform(df.clone()).unwrap(), "x_ewm_var_0.5");

        let mut std = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5))
            .statistic(EWMAStatistic::Std);
        std.fit(df.clone()).unwrap();
        let std_out = output(&std.transform(df).unwrap(), "x_ewm_std_0.5");

        for i in 1..var_out.len() {
            assert_relative_eq!(
                std_out[i].unwrap(),
                var_out[i].unwrap().sqrt(),
                epsilon = 1e-9
            );
        }
    }

    #[test]
    fn test_ignore_na_false_propagates_null_onward() {
        let df = make_nulled_df(&[Some(1.0), Some(2.0), None, Some(4.0), Some(5.0)]);
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5))
            .adjust(false);
        e.fit(df.clone()).unwrap();
        let result = e.transform(df).unwrap();

        let got = output(&result, "x_ewm_mean_0.5");
        assert_relative_eq!(got[0].unwrap(), 1.0, epsilon = 1e-9);
        assert_relative_eq!(got[1].unwrap(), 1.5, epsilon = 1e-9);
        assert!(got[2].is_none());
        assert!(got[3].is_none());
        assert!(got[4].is_none());
    }

    #[test]
    fn test_ignore_na_true_skips_nulls() {
        let df = make_nulled_df(&[Some(1.0), None, Some(2.0), Some(3.0)]);
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5))
            .adjust(false)
            .ignore_na(true);
        e.fit(df.clone()).unwrap();
        let result = e.transform(df).unwrap();

        let got = output(&result, "x_ewm_mean_0.5");
        assert_relative_eq!(got[0].unwrap(), 1.0, epsilon = 1e-9);
        assert!(got[1].is_none());
        // After skipping the null, the recursion continues from the last value.
        assert_relative_eq!(got[2].unwrap(), 1.5, epsilon = 1e-9);
        assert_relative_eq!(got[3].unwrap(), 2.25, epsilon = 1e-9);
    }

    #[test]
    fn test_min_periods_gating() {
        let df = make_df(&[1.0, 2.0, 3.0]);
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5))
            .adjust(false)
            .min_periods(2);
        e.fit(df.clone()).unwrap();
        let result = e.transform(df).unwrap();

        let got = output(&result, "x_ewm_mean_0.5");
        assert!(got[0].is_none());
        assert_relative_eq!(got[1].unwrap(), 1.5, epsilon = 1e-9);
        assert_relative_eq!(got[2].unwrap(), 2.25, epsilon = 1e-9);
    }

    #[test]
    fn test_transform_before_fit_errors() {
        let df = make_df(&[1.0, 2.0]);
        let e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5));
        let err = e.transform(df).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)));
    }

    #[test]
    fn test_builder_changes_require_refit() {
        let df = make_df(&[1.0, 2.0]);
        let input_names = ["x".to_owned()];
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5));
        let changes: [fn(ExponentiallyWeightedMovingAverage) -> ExponentiallyWeightedMovingAverage;
            4] = [
            |e| e.statistic(EWMAStatistic::Std),
            |e| e.adjust(false),
            |e| e.min_periods(2),
            |e| e.ignore_na(true),
        ];
        for change in changes {
            e.fit(df.clone()).unwrap();
            e = change(e);
            assert!(matches!(e.transform(df.clone()), Err(Error::NotFitted(_))));
            assert!(matches!(
                e.feature_names_out(&input_names),
                Err(Error::NotFitted(_))
            ));
        }

        e.fit(df.clone()).unwrap();
        let result = e.transform(df).unwrap();
        assert_eq!(
            e.feature_names_out(&input_names).unwrap(),
            ["x", "x_ewm_std_0.5"]
        );
        assert_eq!(output(&result, "x_ewm_std_0.5")[0], None);
    }

    #[test]
    fn test_fit_empty_input_errors() {
        let col = Column::from(Series::new("x".into(), Vec::<f64>::new()));
        let df = DataFrame::new(0, vec![col]).unwrap();
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5));
        let err = e.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_fit_empty_columns_errors() {
        let df = make_df(&[1.0, 2.0]);
        let mut e = ExponentiallyWeightedMovingAverage::new(&[], EWMASmoothing::Alpha(0.5));
        let err = e.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_fit_missing_column_errors() {
        let df = make_df(&[1.0, 2.0]);
        let mut e = ExponentiallyWeightedMovingAverage::new(&["nope"], EWMASmoothing::Alpha(0.5));
        let err = e.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_fit_non_f64_column_errors() {
        let col = Column::from(Series::new("x".into(), &["a", "b"]));
        let df = DataFrame::new(2, vec![col]).unwrap();
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5));
        let err = e.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_alpha_out_of_range_errors() {
        let df = make_df(&[1.0, 2.0]);
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.0));
        let err = e.fit(df.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));

        let mut e2 = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(1.5));
        let err2 = e2.fit(df.clone()).unwrap_err();
        assert!(matches!(err2, Error::InvalidInput(_)));
    }

    #[test]
    fn test_span_out_of_range_errors() {
        let df = make_df(&[1.0, 2.0]);
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Span(0.5));
        let err = e.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_generated_name_collision_with_input_errors() {
        let a = Column::from(Series::new("x".into(), &[1.0_f64, 2.0]));
        let b = Column::from(Series::new("x_ewm_mean_0.5".into(), &[10.0_f64, 20.0]));
        let df = DataFrame::new(2, vec![a, b]).unwrap();
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5));
        let err = e.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_transform_time_collision_errors() {
        // The fit input has only "x", so fit succeeds. But the transform input
        // also carries a column named like the generated output; transform must
        // reject it rather than silently overwrite the caller's column.
        let fit_df = make_df(&[1.0, 2.0, 3.0]);
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5));
        e.fit(fit_df).unwrap();

        let a = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0]));
        let b = Column::from(Series::new(
            "x_ewm_mean_0.5".into(),
            &[10.0_f64, 20.0, 30.0],
        ));
        let df = DataFrame::new(3, vec![a, b]).unwrap();
        let err = e.transform(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_generated_name_collision_between_columns_errors() {
        let a = Column::from(Series::new("x".into(), &[1.0_f64, 2.0]));
        let df = DataFrame::new(2, vec![a]).unwrap();
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x", "x"], EWMASmoothing::Alpha(0.5));
        let err = e.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_builder_defaults_and_statistic_option() {
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5));
        // Defaults: Mean, adjust=true.
        assert_eq!(e.statistic, EWMAStatistic::Mean);
        assert!(e.adjust);
        assert_eq!(e.min_periods, 0);
        assert!(!e.ignore_na);
        // Builder options mutate the instance.
        e = e
            .statistic(EWMAStatistic::Std)
            .adjust(false)
            .min_periods(1)
            .ignore_na(true);
        assert_eq!(e.statistic, EWMAStatistic::Std);
        assert!(!e.adjust);
        assert_eq!(e.min_periods, 1);
        assert!(e.ignore_na);
    }

    #[test]
    fn test_nan_propagates_in_mean() {
        let col = Column::from(Series::new(
            "x".into(),
            &[Some(1.0_f64), Some(f64::NAN), Some(3.0)],
        ));
        let df = DataFrame::new(3, vec![col]).unwrap();
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5))
            .adjust(false);
        e.fit(df.clone()).unwrap();
        let result = e.transform(df).unwrap();

        let got = output(&result, "x_ewm_mean_0.5");
        assert_relative_eq!(got[0].unwrap(), 1.0, epsilon = 1e-9);
        assert!(got[1].unwrap().is_nan());
        assert!(got[2].unwrap().is_nan());
    }

    #[test]
    fn test_min_periods_beyond_length_all_none() {
        let df = make_df(&[1.0, 2.0]);
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5))
            .adjust(false)
            .min_periods(5);
        e.fit(df.clone()).unwrap();
        let result = e.transform(df).unwrap();

        let got = output(&result, "x_ewm_mean_0.5");
        assert!(got[0].is_none());
        assert!(got[1].is_none());
    }

    #[test]
    fn test_adjust_does_not_affect_variance() {
        let df = make_df(&[1.0, 3.0, 5.0, 7.0]);
        let mut adj = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5))
            .statistic(EWMAStatistic::Var)
            .adjust(true);
        adj.fit(df.clone()).unwrap();
        let adj_out = output(&adj.transform(df.clone()).unwrap(), "x_ewm_var_0.5");

        let mut unadj = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5))
            .statistic(EWMAStatistic::Var)
            .adjust(false);
        unadj.fit(df.clone()).unwrap();
        let unadj_out = output(&unadj.transform(df).unwrap(), "x_ewm_var_0.5");

        assert_eq!(adj_out, unadj_out);
    }

    #[test]
    fn test_var_ignore_na_true_skips_nulls() {
        let df = make_nulled_df(&[Some(1.0), None, Some(3.0), Some(5.0)]);
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5))
            .statistic(EWMAStatistic::Var)
            .ignore_na(true);
        e.fit(df.clone()).unwrap();
        let result = e.transform(df).unwrap();

        let got = output(&result, "x_ewm_var_0.5");
        assert!(got[0].is_none());
        assert!(got[1].is_none());
        // Two non-null samples seen by row 2, so a value is produced:
        // var = (1-alpha) * (0 + alpha*(3.0 - 1.0)^2) = 0.5 * 0.5 * 4 = 1.0.
        assert_relative_eq!(got[2].unwrap(), 1.0, epsilon = 1e-9);
        assert!(got[3].unwrap() > got[2].unwrap());
    }

    #[test]
    fn test_var_ignore_na_false_propagates_null_onward() {
        let df = make_nulled_df(&[Some(1.0), Some(2.0), None, Some(4.0)]);
        let mut e = ExponentiallyWeightedMovingAverage::new(&["x"], EWMASmoothing::Alpha(0.5))
            .statistic(EWMAStatistic::Var);
        e.fit(df.clone()).unwrap();
        let result = e.transform(df).unwrap();

        let got = output(&result, "x_ewm_var_0.5");
        assert!(got[0].is_none());
        assert_relative_eq!(got[1].unwrap(), 0.25, epsilon = 1e-9);
        assert!(got[2].is_none());
        assert!(got[3].is_none());
    }
}
