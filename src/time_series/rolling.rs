//! Rolling window aggregations.
//!
//! [`RollingAggregator`] computes rolling mean, std, min, max, sum
//! over a fixed window. Analogous to `df.rolling()` in pandas.

use super::statistics::{
    fill_means, fill_std_devs, fill_sums, rolling_windows, window_mean, window_std_dev, window_sum,
};
use crate::traits::FeatureNamesOut;
use crate::traits::output_names::ensure_fitted;
use crate::traits::{Error, Fit, Result, Transform};
use crate::util::{ColumnMap, DEFAULT_MAX_ROLLING_WORK};
use polars::prelude::*;

use super::{OutputNamePlanner, column_names, ensure_new_column, null_unrepresentable};

/// Rolling window function to apply.
#[derive(Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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
/// rejects any other dtype with [`Error::InvalidInput`]. `fit`, `transform`
/// and `feature_names_out` also return [`Error::InvalidInput`] when a
/// generated name already exists, instead of overwriting that column.
///
/// Each `transform` shares a [work budget](Self::max_rolling_work) across
/// columns and returns [`Error::InvalidInput`] if the limit is exceeded.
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
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RollingAggregator {
    fitted: bool,
    columns: Vec<String>,
    window_size: usize,
    function: RollingFn,
    #[cfg_attr(feature = "serde", serde(default = "default_max_rolling_work"))]
    max_rolling_work: usize,
}

#[cfg(feature = "serde")]
fn default_max_rolling_work() -> usize {
    DEFAULT_MAX_ROLLING_WORK
}

/// Local to one transform, including any full-window folds in the deque path.
struct WorkBudget {
    limit: usize,
    remaining: usize,
}

impl WorkBudget {
    fn charge(&mut self, count: usize, cost: usize) -> Result<()> {
        self.remaining = count
            .checked_mul(cost)
            .and_then(|work| self.remaining.checked_sub(work))
            .ok_or_else(|| Error::InvalidInput(format!(
                "RollingAggregator.transform: exceeded the max_rolling_work budget of {}. \
                 Reduce the rows, columns or window size, or raise the limit with .max_rolling_work(n).",
                self.limit
            )))?;
        Ok(())
    }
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
            max_rolling_work: DEFAULT_MAX_ROLLING_WORK,
        }
    }

    /// Set the work limit per transform (default [`DEFAULT_MAX_ROLLING_WORK`]).
    ///
    /// Mean, sum and standard deviation charge the window size once for each
    /// complete, null-free window, even if the statistic takes multiple passes.
    /// Min and max charge one unit per row per column, plus the window size
    /// for each fallback fold (all NaNs, or both signs of zero tied for the
    /// extreme). All configured columns share the limit.
    ///
    /// This clears fitted state. Call `fit` again after changing the limit.
    pub fn max_rolling_work(mut self, n: usize) -> Self {
        self.max_rolling_work = n;
        self.fitted = false;
        self
    }

    fn source<'a>(found: PolarsResult<&'a Column>, col: &str) -> Result<&'a Column> {
        found.map_err(|e| {
            Error::InvalidInput(format!(
                "RollingAggregator.transform: column '{col}' not found. {e}"
            ))
        })
    }

    // Reserve all predictable work before computing the first output column.
    // Only extrema fallback folds depend on the values themselves.
    fn reserve_work(&self, x: &DataFrame) -> Result<WorkBudget> {
        let mut budget = WorkBudget {
            limit: self.max_rolling_work,
            remaining: self.max_rolling_work,
        };
        if matches!(self.function, RollingFn::Min | RollingFn::Max) {
            budget.charge(self.columns.len(), x.height())?;
        } else if x.height() >= self.window_size {
            for name in &self.columns {
                let col = Self::source(x.column(name), name)?;
                let nulls = col.null_count();
                let windows = if nulls == 0 {
                    x.height() - self.window_size + 1
                } else if x.height() - nulls < self.window_size {
                    0
                } else {
                    // A window can end at each row with at least window_size
                    // consecutive non-nulls, including across chunk boundaries.
                    let mut run = 0;
                    col.f64()
                        .map_err(|_| Error::InvalidInput("column must be f64".into()))?
                        .iter()
                        .filter(|value| {
                            run = if value.is_some() { run + 1 } else { 0 };
                            run >= self.window_size
                        })
                        .count()
                };
                budget.charge(windows, self.window_size)?;
            }
        }
        Ok(budget)
    }

    fn rolling_series(&self, s: &Series, budget: &mut WorkBudget) -> Result<Series> {
        let ca = s
            .f64()
            .map_err(|_| Error::InvalidInput("column must be f64".into()))?;
        let vals: Vec<Option<f64>> = ca.iter().collect();
        let w = self.window_size;

        let result: Vec<Option<f64>> = match self.function {
            // NaN values are ignored for Min and Max, matching
            // `ExpandingAggregator`. A window whose values are all NaN
            // therefore yields NaN, not an infinite fold seed.
            RollingFn::Min => rolling_extreme(&vals, w, budget, f64::min, |candidate, kept| {
                candidate < kept
            })?,
            RollingFn::Max => rolling_extreme(&vals, w, budget, f64::max, |candidate, kept| {
                candidate > kept
            })?,
            RollingFn::Mean => rolling_windows(&vals, w, window_mean, fill_means),
            RollingFn::Sum => rolling_windows(&vals, w, window_sum, fill_sums),
            RollingFn::Std => rolling_windows(&vals, w, window_std_dev, fill_std_devs),
        };

        let new_ca: ChunkedArray<Float64Type> = result.into_iter().collect();
        Ok(new_ca.into_series())
    }
}

/// Rolling minimum or maximum with a linear deque pass plus fallback folds.
///
/// `fold` is `f64::min` or `f64::max`, and `better(candidate, kept)` is the
/// matching `<` or `>`.
/// The deque holds the indices of the window's non-`NaN` values whose value
/// can still become the extreme, best first, so each row is pushed and
/// popped at most once. The result matches folding the window with
/// `f64::min` or `f64::max`: `NaN` is skipped and a window holding a null
/// yields null. Two kinds of window fall back to the fold itself, so their
/// bits match exactly: a window of only `NaN` (the fold returns one of them,
/// with its sign and payload), and a window whose extreme is a zero when it
/// holds both `0.0` and `-0.0` (the fold may return either).
fn rolling_extreme(
    vals: &[Option<f64>],
    w: usize,
    budget: &mut WorkBudget,
    fold: fn(f64, f64) -> f64,
    better: impl Fn(f64, f64) -> bool,
) -> Result<Vec<Option<f64>>> {
    let mut deque = std::collections::VecDeque::with_capacity(w.min(vals.len()));
    let mut last_null = None;
    // Zeros of each sign inside the current window.
    let (mut negative_zeros, mut positive_zeros) = (0usize, 0usize);
    let zero_sign = |value: Option<f64>| match value {
        Some(v) if v == 0.0 => Some(v.is_sign_negative()),
        _ => None,
    };

    let mut out = Vec::with_capacity(vals.len());
    for (i, value) in vals.iter().copied().enumerate() {
        match value {
            None => last_null = Some(i),
            Some(v) if !v.is_nan() => {
                while deque.back().is_some_and(|&j: &usize| {
                    vals[j].is_some_and(|kept| better(v, kept) || v == kept)
                }) {
                    deque.pop_back();
                }
                deque.push_back(i);
            }
            Some(_) => {}
        }
        match zero_sign(value) {
            Some(true) => negative_zeros += 1,
            Some(false) => positive_zeros += 1,
            None => {}
        }
        if i >= w {
            match zero_sign(vals[i - w]) {
                Some(true) => negative_zeros -= 1,
                Some(false) => positive_zeros -= 1,
                None => {}
            }
        }
        if i + 1 < w {
            out.push(None);
            continue;
        }
        let start = i + 1 - w;
        while deque.front().is_some_and(|&j| j < start) {
            deque.pop_front();
        }
        if last_null.is_some_and(|null| null >= start) {
            out.push(None);
            continue;
        }
        if let Some(extreme) = deque.front().and_then(|&j| vals[j])
            && !(extreme == 0.0 && negative_zeros > 0 && positive_zeros > 0)
        {
            out.push(Some(extreme));
            continue;
        }
        // Only the fold can choose the exact NaN payload or sign of zero.
        budget.charge(1, w)?;
        out.push(vals[start..=i].iter().flatten().copied().reduce(fold));
    }
    Ok(out)
}

impl RollingAggregator {
    /// The generated column name for `col`.
    fn generated_name(&self, col: &str) -> String {
        let fn_name = match self.function {
            RollingFn::Mean => "mean",
            RollingFn::Std => "std",
            RollingFn::Min => "min",
            RollingFn::Max => "max",
            RollingFn::Sum => "sum",
        };
        format!("{col}_{fn_name}_{}", self.window_size)
    }

    /// The input columns plus each generated column, in `transform` order.
    /// A generated name that already exists is an error.
    fn output_names(&self, input_columns: &[String], phase: &str) -> Result<Vec<String>> {
        // `transform` reads each source from the growing output frame.
        let mut plan = OutputNamePlanner::new(input_columns, "RollingAggregator", phase);
        for col in &self.columns {
            plan.require(col)?;
            plan.push_generated(self.generated_name(col))?;
        }
        Ok(plan.into_names())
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
        self.output_names(&column_names(&x), "fit")?;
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
        let mut budget = self.reserve_work(&x)?;
        let mut out = ColumnMap::new(x);

        for col in &self.columns {
            let s = Self::source(out.column(col), col)?.as_materialized_series();
            let rolled_name = self.generated_name(col);
            ensure_new_column(&out, &rolled_name, "RollingAggregator")?;
            let rolled = self.rolling_series(s, &mut budget)?;
            let rolled =
                null_unrepresentable(s, rolled, Some(self.window_size), "RollingAggregator")?;
            out.with_column(rolled.with_name(rolled_name.as_str().into()).into())
                .map_err(|e| Error::Computation(e.to_string()))?;
        }

        out.finish()
    }
}

impl FeatureNamesOut for RollingAggregator {
    /// The input columns plus `{column}_{function}_{window}`.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "RollingAggregator")?;
        self.output_names(input_columns, "feature_names_out")
    }
}

#[cfg(test)]
mod tests {
    use proptest::strategy::Strategy as _;

    proptest::proptest! {
        /// Every function matches a fold over each whole window, bit for bit,
        /// on values with many ties, `NaN`, nulls and both signed zeros.
        #[test]
        fn prop_matches_whole_window_fold(
            vals in proptest::collection::vec(
                proptest::prop_oneof![
                    proptest::sample::select(vec![
                        0.0,
                        -0.0,
                        1.0,
                        -1.0,
                        2.5,
                        f64::NAN,
                        -f64::NAN,
                        f64::from_bits(0x7FF8_0000_0000_00AB),
                    ])
                    .prop_map(Some),
                    (-4i8..4).prop_map(|v| Some(f64::from(v))),
                    proptest::strategy::Just(None),
                ],
                1..80,
            ),
            window in 2usize..12,
        ) {
            for (function, name) in [
                (RollingFn::Mean, "mean"),
                (RollingFn::Std, "std"),
                (RollingFn::Min, "min"),
                (RollingFn::Max, "max"),
                (RollingFn::Sum, "sum"),
            ] {
                let df = DataFrame::new(
                    vals.len(),
                    vec![Column::from(Series::new("x".into(), &vals))],
                )
                .unwrap();
                let mut rolling = RollingAggregator::new(&["x"], window, function);
                rolling.fit(df.clone()).unwrap();
                let out = rolling.transform(df).unwrap();
                let got: Vec<Option<u64>> = out
                    .column(&format!("x_{name}_{window}"))
                    .unwrap()
                    .f64()
                    .unwrap()
                    .iter()
                    .map(|v| v.map(f64::to_bits))
                    .collect();
                let expected: Vec<Option<u64>> = (0..vals.len())
                    .map(|i| {
                        let start = (i + 1).checked_sub(window)?;
                        let w = &vals[start..=i];
                        if w.iter().any(Option::is_none) {
                            return None;
                        }
                        let values = w.iter().flatten().copied();
                        let value: f64 = match function {
                            RollingFn::Mean => window_mean(w),
                            RollingFn::Std => window_std_dev(w),
                            RollingFn::Sum => values.sum(),
                            RollingFn::Min => values.reduce(f64::min).unwrap(),
                            RollingFn::Max => values.reduce(f64::max).unwrap(),
                        };
                        Some(value.to_bits())
                    })
                    .collect();
                proptest::prop_assert_eq!(got, expected, "function {}", name);
            }
        }
    }

    /// Columns that steer windows of `w` rows into each path of the rolling
    /// kernels, and to the limits between them.
    fn hostile_column(w: usize) -> impl proptest::strategy::Strategy<Value = Vec<Option<f64>>> {
        // Multiples of 1/990 share no binary grid, so sums are inexact.
        let noise = || (-1000i32..1000).prop_map(|v| f64::from(v) / 990.0);
        let huge = 2.0_f64.powi(900);
        let special = proptest::sample::select(vec![
            f64::NAN,
            f64::from_bits(0xFFF8_0000_0000_00AB),
            // A signalling NaN, which any arithmetic turns into a quiet one.
            f64::from_bits(0xFFF0_0000_0000_0001),
            f64::INFINITY,
            f64::NEG_INFINITY,
            huge,
            -huge.next_down(),
            f64::MAX,
            5e-324,
            -1e-310,
        ]);
        let ordinary = proptest::prop_oneof![
            // Zero-mean, one-sided and widely spread values.
            proptest::collection::vec(noise(), 1..400),
            proptest::collection::vec(noise().prop_map(|v| v + 25.0), 1..400),
            proptest::collection::vec(
                (noise(), -300i32..200).prop_map(|(v, e)| v * 10.0_f64.powi(e)),
                1..400
            ),
            // Integers in units of a power of two, down to subnormal ones.
            (
                proptest::collection::vec(-1000i32..1000, 1..400),
                proptest::sample::select(vec![0, -40, 600, -1074]),
            )
                .prop_map(|(v, e)| {
                    let unit = f64::from_bits(1).max(2.0_f64.powi(e));
                    v.into_iter().map(|v| f64::from(v) * unit).collect()
                }),
            // Runs of equal values with both zeros, on a grid and off it.
            (
                proptest::sample::select(vec![1.0, 0.1]),
                proptest::collection::vec(
                    (
                        proptest::sample::select(vec![0.0, -0.0, 1.0, -1.0, 3.0]),
                        1..3 * w
                    ),
                    1..12
                )
            )
                .prop_map(|(scale, runs)| runs
                    .into_iter()
                    .flat_map(|(v, n)| std::iter::repeat_n(v * scale, n))
                    .collect()),
            // One period of `w` values, repeated. Each window has the same
            // values in another order. The last value puts the error bound of
            // `plain_sum` within a few ulps of its limit, so the rounding of
            // each window decides whether the plain or the exact sum is used.
            (proptest::collection::vec(noise(), w - 1), -4i32..5).prop_map(move |(mut v, ulps)| {
                let ratio = w as f64 * f64::EPSILON / 1e-12;
                let sum: f64 = v.iter().sum();
                let abs_sum: f64 = v.iter().map(|v| v.abs()).sum();
                let missing = ratio * abs_sum - sum;
                let last = missing / (1.0 - ratio.copysign(missing));
                v.push(last * (1.0 + f64::from(ulps) * f64::EPSILON));
                v.iter().copied().cycle().take(6 * w).collect()
            }),
        ];
        // Past 4096 windows the kernels start a new chunk.
        let repeat = proptest::prop_oneof![9 => 1usize..3, 1 => 20usize..30];
        let odd = proptest::collection::vec(
            (
                proptest::prelude::any::<proptest::sample::Index>(),
                proptest::option::weighted(0.7, special),
            ),
            0..4,
        );
        (ordinary, repeat, odd).prop_map(|(values, repeat, odd)| {
            let mut column: Vec<Option<f64>> =
                values.repeat(repeat).into_iter().map(Some).collect();
            for (at, value) in odd {
                let at = at.index(column.len());
                column[at] = value;
            }
            column
        })
    }

    proptest::proptest! {
        /// The rolling kernels give the bits of the whole-window functions.
        #[test]
        fn prop_kernels_match_whole_windows(
            (w, column) in proptest::sample::select(vec![2usize, 8, 9, 24, 60, 150])
                .prop_flat_map(|w| (proptest::strategy::Just(w), hostile_column(w))),
        ) {
            type Whole = fn(&[Option<f64>]) -> f64;
            type Fill = fn(&[f64], usize, &mut [Option<f64>]);
            for (name, whole, fill) in [
                ("mean", window_mean as Whole, fill_means as Fill),
                ("sum", window_sum, fill_sums),
                ("std", window_std_dev, fill_std_devs),
            ] {
                let got = rolling_windows(&column, w, whole, fill);
                proptest::prop_assert_eq!(got.len(), column.len());
                for (row, got) in got.into_iter().enumerate() {
                    let expected = (row + 1)
                        .checked_sub(w)
                        .map(|start| &column[start..=row])
                        .filter(|window| window.iter().all(Option::is_some))
                        .map(whole);
                    proptest::prop_assert_eq!(
                        got.map(f64::to_bits),
                        expected.map(f64::to_bits),
                        "{} of {} rows at row {}", name, w, row
                    );
                }
            }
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
    fn output_names_reject_repeated_columns_in_each_phase() {
        let rolling = RollingAggregator::new(&["x", "y", "x"], 2, RollingFn::Mean);
        let input = ["x".to_string(), "y".to_string()];
        for phase in ["fit", "transform", "feature_names_out"] {
            let err = rolling.output_names(&input, phase).unwrap_err();
            assert!(
                matches!(&err, Error::InvalidInput(m)
                    if m.starts_with(&format!("RollingAggregator.{phase}: generated column 'x_mean_2' collides"))),
                "{phase}: {err:?}"
            );
        }
    }

    #[test]
    fn output_names_require_sources_from_the_growing_schema() {
        // A later source may name an earlier generated column, as in `transform`.
        let rolling = RollingAggregator::new(&["x", "x_sum_3", "z", "w"], 3, RollingFn::Sum);
        let err = rolling
            .output_names(&["x".to_string()], "feature_names_out")
            .unwrap_err();
        assert!(
            matches!(&err, Error::InvalidInput(m)
                if m == "RollingAggregator.feature_names_out: column 'z' not found in the input columns."),
            "{err:?}"
        );
        let names = RollingAggregator::new(&["x", "x_sum_3"], 3, RollingFn::Sum)
            .output_names(&["x".to_string()], "feature_names_out")
            .unwrap();
        assert_eq!(names, ["x", "x_sum_3", "x_sum_3_sum_3"]);
    }

    fn assert_work_boundary(df: &DataFrame, function: RollingFn, window: usize, work: usize) {
        let cols: Vec<_> = df
            .get_column_names()
            .into_iter()
            .map(|name| name.as_str())
            .collect();
        let mut rolling = RollingAggregator::new(&cols, window, function).max_rolling_work(work);
        rolling.fit(df.head(Some(1))).unwrap();
        // Work depends on the transform input and resets between calls.
        for _ in 0..2 {
            rolling.transform(df.clone()).unwrap();
        }
        let mut tight = rolling.max_rolling_work(work - 1);
        assert!(matches!(
            tight.transform(df.clone()),
            Err(Error::NotFitted(_))
        ));
        tight.fit(df.clone()).unwrap();
        assert!(matches!(
            tight.transform(df.clone()),
            Err(Error::InvalidInput(msg)) if msg.contains("max_rolling_work")
        ));
    }

    #[test]
    fn work_counts_only_complete_null_free_windows_across_columns() {
        let df = df!(
            "x" => [1.0, 2.0, 3.0, 4.0, 5.0],
            "y" => [Some(1.0), Some(2.0), None, Some(4.0), Some(5.0)],
        )
        .unwrap();
        for function in [RollingFn::Mean, RollingFn::Sum, RollingFn::Std] {
            // Four windows in x and two in y, including both sides of the null.
            assert_work_boundary(&df, function, 2, 12);
            let mut rolling = RollingAggregator::new(&["y"], 3, function).max_rolling_work(0);
            rolling.fit(df.clone()).unwrap();
            rolling.transform(df.clone()).unwrap();
        }
    }

    #[test]
    fn oversized_window_costs_nothing_when_no_window_is_complete() {
        let df = df!("x" => [1.0, 2.0]).unwrap();
        let mut rolling =
            RollingAggregator::new(&["x"], usize::MAX, RollingFn::Sum).max_rolling_work(0);
        rolling.fit(df.clone()).unwrap();
        let out = rolling.transform(df).unwrap();
        assert_eq!(
            out.column(&format!("x_sum_{}", usize::MAX))
                .unwrap()
                .null_count(),
            2
        );
    }

    #[test]
    fn ordinary_extrema_charge_linear_work_even_for_large_windows() {
        let df = df!("x" => vec![1.0; 20_100]).unwrap();
        for (function, name) in [
            (RollingFn::Min, "x_min_10000"),
            (RollingFn::Max, "x_max_10000"),
        ] {
            let mut rolling = RollingAggregator::new(&["x"], 10_000, function);
            rolling.fit(df.clone()).unwrap();
            let out = rolling.transform(df.clone()).unwrap();
            assert_eq!(out.column(name).unwrap().null_count(), 9_999);
            assert_work_boundary(&df, function, 10_000, df.height());
        }
    }

    #[test]
    fn extrema_charge_each_fallback_fold_across_columns() {
        let df = df!("nan" => [f64::NAN; 4], "zeros" => [0.0, -0.0, 0.0, -0.0]).unwrap();
        for function in [RollingFn::Min, RollingFn::Max] {
            // Two traversals of four rows, plus three folds per column.
            assert_work_boundary(&df, function, 2, 8 + 6 * 2);
            // Mixed zeros only require a fold when zero is the extreme.
            let ordinary = df!("x" => [-1.0, 0.0, -0.0, 1.0]).unwrap();
            assert_work_boundary(&ordinary, function, 4, 4);
        }
    }

    #[test]
    fn rolling_work_rejects_overflow_even_at_the_largest_limit() {
        let mut budget = WorkBudget {
            limit: usize::MAX,
            remaining: usize::MAX,
        };
        assert!(matches!(
            budget.charge(usize::MAX, 2),
            Err(Error::InvalidInput(_))
        ));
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
        let max = f64::MAX;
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
    fn test_rolling_sum_beyond_the_f64_range_is_null() {
        // Issue #556: an exact total above f64::MAX is null, not inf, while
        // infinity in the window is carried through.
        let sums = |values: &[f64]| {
            let frame = df!("x" => values).unwrap();
            let mut aggregator = RollingAggregator::new(&["x"], 2, RollingFn::Sum);
            aggregator.fit(frame.clone()).unwrap();
            let output = aggregator.transform(frame).unwrap();
            output
                .column("x_sum_2")
                .unwrap()
                .f64()
                .unwrap()
                .iter()
                .collect::<Vec<_>>()
        };
        let max = f64::MAX;
        assert_eq!(sums(&[1.0, max, max]), vec![None, Some(max), None]);
        assert_eq!(
            sums(&[f64::INFINITY, 1.0, max, max]),
            vec![None, Some(f64::INFINITY), Some(max), None]
        );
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
