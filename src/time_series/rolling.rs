//! Rolling window aggregations.
//!
//! [`RollingAggregator`] computes rolling mean, std, min, max, sum
//! over a fixed window. Analogous to `df.rolling()` in pandas.

use super::statistics::{window_mean, window_std_dev, window_sum};
use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{ensure_fitted, ensure_required_present};
use crate::traits::{Error, Fit, Result, Transform};
use polars::prelude::*;

/// Rolling window function to apply.
#[derive(Clone, Copy)]
pub enum RollingFn {
    /// Rolling mean over the window.
    Mean,
    /// Rolling (population) standard deviation over the window.
    Std,
    /// Rolling minimum over the window.
    Min,
    /// Rolling maximum over the window.
    Max,
    /// Rolling sum over the window.
    Sum,
}

/// Compute rolling window statistics.
///
/// Input nulls retain their row positions. A complete window containing a
/// null produces a null result. `NaN` values are ignored by [`RollingFn::Min`]
/// and [`RollingFn::Max`]; a complete window containing only `NaN` produces
/// `NaN`, matching the other aggregators and [`crate::time_series::expanding`].
/// `NaN` propagates through [`RollingFn::Mean`], [`RollingFn::Sum`], and
/// [`RollingFn::Std`]: a complete window containing a `NaN` produces `NaN`.
/// Every configured column must be [`Float64`](DataType::Float64); `fit`
/// rejects any other dtype with [`Error::InvalidInput`].
///
/// # Example
///
/// ```rust
/// use featrs::time_series::rolling::{RollingAggregator, RollingFn};
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("value".into(), &[1.0_f64, 2.0, 3.0, 4.0, 5.0]));
/// let df = DataFrame::new(5, vec![col])?;
///
/// let mut r = RollingAggregator::new(&["value"], 3, RollingFn::Mean);
/// r.fit(df.clone())?;
/// let rolled = r.transform(df)?;
/// assert_eq!(rolled.height(), 5);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct RollingAggregator {
    fitted: bool,
    columns: Vec<String>,
    window_size: usize,
    function: RollingFn,
}

impl RollingAggregator {
    /// Create a new rolling aggregator for `columns` over a `window_size`-row
    /// window, applying `function` (e.g. [`RollingFn::Mean`]).
    pub fn new(columns: &[&str], window_size: usize, function: RollingFn) -> Self {
        Self {
            fitted: false,
            columns: columns.iter().map(|s| s.to_string()).collect(),
            window_size,
            function,
        }
    }

    fn rolling_series(&self, s: &Series) -> Result<Series> {
        let ca = s
            .f64()
            .map_err(|_| Error::InvalidInput("column must be f64".into()))?;
        let vals: Vec<Option<f64>> = ca.iter().collect();
        let n = vals.len();
        let w = self.window_size;

        let result: Vec<Option<f64>> = (0..n)
            .map(|i| {
                if i < w - 1 {
                    None
                } else {
                    let start = i + 1 - w;
                    let window = &vals[start..=i];
                    if window.iter().any(Option::is_none) {
                        None
                    } else {
                        match self.function {
                            RollingFn::Mean => Some(window_mean(window)),
                            RollingFn::Sum => Some(window_sum(window)),
                            // NaN values are ignored for Min and Max, matching
                            // `ExpandingAggregator`. A window whose values are
                            // all NaN therefore yields NaN, not the former
                            // `INFINITY`/`NEG_INFINITY` fold seed.
                            RollingFn::Min => window.iter().flatten().copied().reduce(f64::min),
                            RollingFn::Max => window.iter().flatten().copied().reduce(f64::max),
                            RollingFn::Std => Some(window_std_dev(window)),
                        }
                    }
                }
            })
            .collect();

        let new_ca: ChunkedArray<Float64Type> = result.into_iter().collect();
        Ok(new_ca.into_series())
    }
}

impl Fit<DataFrame> for RollingAggregator {
    type Output = ();

    /// Validate the input and mark the aggregator fitted. A failed fit leaves it unfitted.
    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.fitted = false;
        if x.height() == 0 {
            return Err(Error::InvalidInput(
                "RollingAggregator.fit received a DataFrame with 0 rows. Provide at least one row."
                    .into(),
            ));
        }
        if self.columns.is_empty() {
            return Err(Error::InvalidInput(
                "RollingAggregator: at least one column is required.".into(),
            ));
        }
        if self.window_size < 2 {
            return Err(Error::InvalidInput(format!(
                "RollingAggregator: window_size must be >= 2, got {}",
                self.window_size
            )));
        }
        for col in &self.columns {
            let c = x.column(col.as_str()).map_err(|_| {
                Error::InvalidInput(format!("RollingAggregator: column '{}' not found.", col))
            })?;
            if c.dtype() != &DataType::Float64 {
                return Err(Error::InvalidInput(format!(
                    "RollingAggregator: column '{}' has dtype {}; expected Float64.",
                    col,
                    c.dtype()
                )));
            }
        }
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for RollingAggregator {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted("RollingAggregator".into()));
        }
        let mut out = x.clone();

        for col in &self.columns {
            let s = out
                .column(col.as_str())
                .map_err(|e| {
                    Error::InvalidInput(format!(
                        "RollingAggregator.transform: column '{}' not found. {}",
                        col, e
                    ))
                })?
                .as_materialized_series()
                .clone();
            let fn_name = match self.function {
                RollingFn::Mean => "mean",
                RollingFn::Std => "std",
                RollingFn::Min => "min",
                RollingFn::Max => "max",
                RollingFn::Sum => "sum",
            };
            let rolled = self.rolling_series(&s)?;
            let rolled_name = format!("{}_{}_{}", col, fn_name, self.window_size);
            out.with_column(rolled.with_name(rolled_name.as_str().into()).into())
                .map_err(|e| Error::Computation(e.to_string()))?;
        }

        Ok(out)
    }
}

impl FeatureNamesOut for RollingAggregator {
    /// The input columns plus `{column}_{function}_{window}`.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "RollingAggregator")?;
        let fn_name = match self.function {
            RollingFn::Mean => "mean",
            RollingFn::Std => "std",
            RollingFn::Min => "min",
            RollingFn::Max => "max",
            RollingFn::Sum => "sum",
        };
        // `transform` reads each source from the growing output frame.
        let mut names = input_columns.to_vec();
        for col in &self.columns {
            ensure_required_present(&names, std::slice::from_ref(col), "RollingAggregator")?;
            let generated = format!("{col}_{fn_name}_{}", self.window_size);
            if !names.contains(&generated) {
                names.push(generated);
            }
        }
        Ok(names)
    }
}

#[cfg(test)]
mod tests {
    proptest::proptest! {
        #[test]
        fn prop_initial_window_is_null(df in crate::property_test_support::any_dataframe(1usize..2, 1usize..30), window in 2usize..30) {
            let mut rolling = RollingAggregator::new(&["x0"], window, RollingFn::Mean);
            rolling.fit(df.clone()).unwrap();
            let out = rolling.transform(df).unwrap();
            let col = out.column(&format!("x0_mean_{window}")).unwrap().f64().unwrap();
            proptest::prop_assert!(col.iter().take(window - 1).all(|v| v.is_none()));
        }
    }

    use super::*;
    use approx::assert_relative_eq;

    fn rolling_mean(vals: &[Option<f64>], window_size: usize) -> Vec<Option<f64>> {
        let col = Column::from(Series::new("x".into(), vals));
        let df = DataFrame::new(vals.len(), vec![col]).unwrap();
        let mut r = RollingAggregator::new(&["x"], window_size, RollingFn::Mean);
        r.fit(df.clone()).unwrap();
        let result = r.transform(df).unwrap();

        result
            .column(&format!("x_mean_{window_size}"))
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .collect()
    }

    #[test]
    fn test_rolling_mean() {
        let vals = Column::from(Series::new("x".into(), &[1.0f64, 2.0, 3.0, 4.0, 5.0]));
        let df = DataFrame::new(5, vec![vals]).unwrap();
        let mut r = RollingAggregator::new(&["x"], 3, RollingFn::Mean);

        r.fit(df.clone()).unwrap();
        let result = r.transform(df).unwrap();

        assert_eq!(result.width(), 2);
        let rolled = result.column("x_mean_3").unwrap().f64().unwrap();
        assert_eq!(
            rolled.iter().collect::<Vec<_>>(),
            vec![None, None, Some(2.0), Some(3.0), Some(4.0)]
        );
    }

    #[test]
    fn test_finite_rolling_mean_with_overflowing_sum() {
        assert_eq!(
            rolling_mean(&[Some(f64::MAX); 4], 3),
            vec![None, None, Some(f64::MAX), Some(f64::MAX)]
        );
        let max = f64::MAX;
        let mixed = rolling_mean(
            &[Some(max), Some(max), Some(1.0), Some(-max), Some(-max)],
            5,
        );
        assert_relative_eq!(mixed[4].unwrap(), 0.2, epsilon = 1e-15);
    }

    #[test]
    fn test_rolling_mean_keeps_the_residual_when_large_values_cancel() {
        // The exact sum of each window is 1.0, whatever the order (issue #419).
        for order in [
            [1e16, 1.0, -1e16],
            [1e16, -1e16, 1.0],
            [1.0, 1e16, -1e16],
            [-1e16, 1.0, 1e16],
        ] {
            let vals: Vec<Option<f64>> = order.iter().copied().map(Some).collect();
            let mean = rolling_mean(&vals, 3)[2].unwrap();
            assert_relative_eq!(mean, 1.0 / 3.0, epsilon = 0.0, max_relative = f64::EPSILON);
        }
    }

    #[test]
    fn test_rolling_mean_at_zero_and_subnormal_scales() {
        assert_eq!(rolling_mean(&[Some(0.0); 3], 3)[2], Some(0.0));
        let tiny = f64::from_bits(1); // smallest subnormal
        assert_eq!(rolling_mean(&[Some(tiny), Some(tiny)], 2)[1], Some(tiny));
        assert_eq!(rolling_mean(&[Some(tiny), Some(-tiny)], 2)[1], Some(0.0));
    }

    #[test]
    fn test_rolling_mean_keeps_a_tiny_residual_next_to_extreme_values() {
        // The plain sum is exact here; the window's large magnitude must not scale it away.
        let vals = vec![Some(1e308), Some(-1e308), Some(1e-16)];
        let mean = rolling_mean(&vals, 3)[2].unwrap();
        assert_relative_eq!(
            mean,
            1e-16 / 3.0,
            epsilon = 0.0,
            max_relative = f64::EPSILON
        );
    }

    #[test]
    fn test_rolling_mean_divides_a_compensated_total_that_would_overflow() {
        // The plain sum rounds to f64::MAX; adding the correction before dividing overflows.
        let max = f64::MAX;
        let small = 2.0_f64.powi(969);
        let vals: Vec<Option<f64>> = [max, -max, max, small, small, small]
            .into_iter()
            .map(Some)
            .collect();
        let mean = rolling_mean(&vals, 6)[5].unwrap();
        assert_relative_eq!(
            mean,
            max / 6.0 + small / 2.0,
            epsilon = 0.0,
            max_relative = f64::EPSILON
        );
    }

    #[test]
    fn test_rolling_mean_propagates_nonfinite_values() {
        let mean = |a: f64, b: f64| rolling_mean(&[Some(a), Some(b)], 2)[1].unwrap();
        assert!(mean(f64::NAN, 1.0).is_nan());
        assert_eq!(mean(f64::INFINITY, 1.0), f64::INFINITY);
        assert_eq!(mean(f64::NEG_INFINITY, 1e300), f64::NEG_INFINITY);
        assert!(mean(f64::INFINITY, f64::NEG_INFINITY).is_nan());
    }

    #[test]
    fn test_rolling_sum_keeps_the_residual_and_survives_overflow() {
        let sum = |vals: &[Option<f64>], window: usize| {
            let col = Column::from(Series::new("x".into(), vals));
            let df = DataFrame::new(vals.len(), vec![col]).unwrap();
            let mut r = RollingAggregator::new(&["x"], window, RollingFn::Sum);
            r.fit(df.clone()).unwrap();
            let out = r.transform(df).unwrap();
            out.column(&format!("x_sum_{window}"))
                .unwrap()
                .f64()
                .unwrap()
                .get(window - 1)
        };
        // The residual survives a full window; the plain sum rounds it away.
        assert_eq!(sum(&[Some(1e16), Some(1.0), Some(-1e16)], 3), Some(1.0));
        // An exact total above f64::MAX is a genuine infinity, not a clamped value.
        let max = f64::MAX;
        assert_eq!(sum(&[Some(max), Some(max)], 2), Some(f64::INFINITY));
        // The rescaling path recovers the finite total of a cancelling window.
        assert_eq!(sum(&[Some(max), Some(max), Some(-max)], 3), Some(max));
        // Non-finite inputs still propagate as a plain sum would.
        assert_eq!(
            sum(&[Some(f64::INFINITY), Some(1.0)], 2),
            Some(f64::INFINITY)
        );
        assert!(
            sum(&[Some(f64::INFINITY), Some(f64::NEG_INFINITY)], 2)
                .unwrap()
                .is_nan()
        );
        assert!(sum(&[Some(f64::NAN), Some(1.0)], 2).unwrap().is_nan());
    }

    #[test]
    fn test_rolling_std_is_invariant_to_a_common_offset() {
        // At 2^52 the two values are exact, but their midpoint isn't (issue #493).
        for base in [0.0_f64, 2.0_f64.powi(52)] {
            let frame = df!("x" => [base, base + 1.0, base]).unwrap();
            let mut aggregator = RollingAggregator::new(&["x"], 2, RollingFn::Std);
            aggregator.fit(frame.clone()).unwrap();
            let output = aggregator.transform(frame).unwrap();
            let std = output.column("x_std_2").unwrap().f64().unwrap();
            assert_eq!(std.get(1), Some(0.5), "ascending, base: {base}");
            assert_eq!(std.get(2), Some(0.5), "descending, base: {base}");
        }
    }

    #[test]
    fn test_finite_rolling_std_at_extreme_scales() {
        let max = f64::MAX;
        let below_max = f64::from_bits(max.to_bits() - 1);
        for (input, expected) in [
            ([max, max], 0.0),
            ([max, -max], max),
            ([max, below_max], (max - below_max) * 0.5),
            ([1e-200, -1e-200], 1e-200),
        ] {
            let frame = df!("x" => input).unwrap();
            let mut aggregator = RollingAggregator::new(&["x"], 2, RollingFn::Std);
            aggregator.fit(frame.clone()).unwrap();
            let output = aggregator.transform(frame).unwrap();
            let std = output.column("x_std_2").unwrap().f64().unwrap();
            assert_eq!(std.get(0), None);
            assert_eq!(std.get(1), Some(expected), "input: {input:?}");
        }
    }

    #[test]
    fn test_rolling_std_propagates_nonfinite_values() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let frame = df!("x" => [value, value, 1.0]).unwrap();
            let mut aggregator = RollingAggregator::new(&["x"], 2, RollingFn::Std);
            aggregator.fit(frame.clone()).unwrap();
            let output = aggregator.transform(frame).unwrap();
            let std = output.column("x_std_2").unwrap().f64().unwrap();
            assert!(std.get(1).unwrap().is_nan());
            assert!(std.get(2).unwrap().is_nan());
        }
    }

    #[test]
    fn test_interior_nulls_invalidate_containing_windows() {
        assert_eq!(
            rolling_mean(&[Some(1.0), None, Some(3.0), Some(4.0)], 2),
            vec![None, None, None, Some(3.5)]
        );
    }

    #[test]
    fn test_leading_and_trailing_nulls_remain_aligned() {
        assert_eq!(
            rolling_mean(&[None, Some(2.0), Some(4.0), None], 2),
            vec![None, None, Some(3.0), None]
        );
    }

    #[test]
    fn test_failed_refit_resets_fitted_state() {
        let good = DataFrame::new(
            3,
            vec![Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0]))],
        )
        .unwrap();
        let bad = DataFrame::new(
            3,
            vec![Column::from(Series::new(
                "missing".into(),
                &[1.0_f64, 2.0, 3.0],
            ))],
        )
        .unwrap();
        let mut r = RollingAggregator::new(&["x"], 2, RollingFn::Mean);

        r.fit(good.clone()).unwrap();
        assert!(r.fit(bad).is_err());
        assert!(matches!(r.transform(good), Err(Error::NotFitted(_))));
    }
}
