//! Differencing and percentage change.
//!
//! [`Difference`] computes `x[t] - x[t - period]` and percentage change.

use crate::traits::FeatureNamesOut;
use crate::traits::output_names::ensure_fitted;
use crate::traits::{Error, Fit, Result, Transform};
use crate::util::ColumnMap;
use polars::prelude::*;

use super::{OutputNamePlanner, column_names, ensure_new_column};

/// Compute differences and percentage changes.
///
/// The period must be positive. `fit` rejects zero and negative periods
/// with [`Error::InvalidInput`] in both modes.
///
/// Every configured column must be [`Float64`](DataType::Float64); `fit`
/// rejects any other dtype with [`Error::InvalidInput`]. `fit`, `transform`
/// and `feature_names_out` also return [`Error::InvalidInput`] when a
/// generated name already exists, instead of overwriting that column.
///
/// # Example
///
/// ```rust
/// use featrs::time_series::diff::Difference;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("value".into(), &[10.0_f64, 20.0, 30.0, 40.0]));
/// let df = DataFrame::new(4, vec![col])?;
///
/// let mut d = Difference::new(&["value"], 1, false);
/// d.fit(df.clone())?;
/// let diffed = d.transform(df)?;
/// assert_eq!(diffed.height(), 4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Difference {
    fitted: bool,
    columns: Vec<String>,
    period: i64,
    pct_change: bool,
}

impl Difference {
    /// Create a new differencer for `columns` over `period` lag.
    /// If `pct_change` is `true`, compute percentage change instead of absolute difference.
    pub fn new(columns: &[&str], period: i64, pct_change: bool) -> Self {
        Self {
            fitted: false,
            columns: columns.iter().map(|s| s.to_string()).collect(),
            period,
            pct_change,
        }
    }

    /// Create a diff transformer (`x[t] - x[t - period]`).
    pub fn diff(columns: &[&str], period: i64) -> Self {
        Self::new(columns, period, false)
    }

    /// Create a pct_change transformer (`(x[t] - x[t - period]) / x[t - period]`).
    ///
    /// A row whose previous value is exactly zero is null. Any nonzero
    /// previous value divides, however small.
    pub fn pct_change(columns: &[&str], period: i64) -> Self {
        Self::new(columns, period, true)
    }
}

impl Difference {
    /// The generated column name for `col`.
    fn generated_name(&self, col: &str) -> String {
        let suffix = if self.pct_change { "pct" } else { "diff" };
        format!("{col}_{suffix}_{}", self.period)
    }

    /// The input columns plus each generated column, in `transform` order.
    /// A generated name that already exists is an error.
    fn output_names(&self, input_columns: &[String], phase: &str) -> Result<Vec<String>> {
        // `transform` reads each source from the growing output frame.
        let mut plan = OutputNamePlanner::new(input_columns, "Difference", phase);
        for col in &self.columns {
            plan.require(col)?;
            plan.push_generated(self.generated_name(col))?;
        }
        Ok(plan.into_names())
    }
}

impl Fit<DataFrame> for Difference {
    type Output = ();

    /// Validate the input and mark the transformer fitted. A failed fit leaves it unfitted.
    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.fitted = false;
        if x.height() == 0 {
            return Err(Error::InvalidInput(
                "Difference.fit received a DataFrame with 0 rows. Provide at least one row.".into(),
            ));
        }
        if self.columns.is_empty() {
            return Err(Error::InvalidInput(
                "Difference: at least one column is required.".into(),
            ));
        }
        if self.period < 1 {
            return Err(Error::InvalidInput(format!(
                "Difference: period {} must be at least 1.",
                self.period
            )));
        }
        for col in &self.columns {
            let c = x.column(col.as_str()).map_err(|_| {
                Error::InvalidInput(format!("Difference: column '{}' not found.", col))
            })?;
            if c.dtype() != &DataType::Float64 {
                return Err(Error::InvalidInput(format!(
                    "Difference: column '{}' has dtype {}; expected Float64.",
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

impl Transform<DataFrame> for Difference {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted("Difference".into()));
        }
        let mut out = ColumnMap::new(x);

        for col in &self.columns {
            let s = out.column(col.as_str()).map_err(|e| {
                Error::InvalidInput(format!(
                    "Difference.transform: column '{}' not found. {}",
                    col, e
                ))
            })?;
            let s = s.clone();

            let col_name = self.generated_name(col);
            ensure_new_column(&out, &col_name, "Difference")?;

            let orig = s.f64().map_err(|_| {
                Error::InvalidInput(format!("Difference: column '{}' is not f64", col))
            })?;
            let shifted = s.shift(self.period);
            let shifted = shifted.f64().map_err(|_| {
                Error::InvalidInput(format!("Difference: column '{}' is not f64", col))
            })?;

            let result: ChunkedArray<Float64Type> = orig
                .iter()
                .zip(shifted.iter())
                .map(|(a, b)| match (a, b) {
                    (Some(va), Some(vb)) => {
                        let finite_input = va.is_finite() && vb.is_finite();
                        // A result beyond the f64 range from finite input is null (#556).
                        let representable = |r: &f64| !(r.is_infinite() && finite_input);
                        if self.pct_change {
                            if vb != 0.0 {
                                let diff = va - vb;
                                // Finite values of opposite sign can overflow the difference;
                                // their ratio cannot cancel, so a / b - 1 is accurate there.
                                if diff.is_infinite() && finite_input {
                                    Some(va / vb - 1.0).filter(representable)
                                } else {
                                    Some(diff / vb).filter(representable)
                                }
                            } else {
                                None
                            }
                        } else {
                            Some(va - vb).filter(representable)
                        }
                    }
                    _ => None,
                })
                .collect();

            out.with_column(
                result
                    .into_series()
                    .with_name(col_name.as_str().into())
                    .into(),
            )
            .map_err(|e| Error::Computation(e.to_string()))?;
        }

        out.finish()
    }
}

impl FeatureNamesOut for Difference {
    /// The input columns plus `{column}_{diff|pct}_{period}`.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "Difference")?;
        self.output_names(input_columns, "feature_names_out")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_diff() {
        let vals = Column::from(Series::new("x".into(), &[10.0f64, 20.0, 30.0, 40.0]));
        let df = DataFrame::new(4, vec![vals]).unwrap();
        let mut d = Difference::diff(&["x"], 1);

        d.fit(df.clone()).unwrap();
        let result = d.transform(df).unwrap();

        let diffed = result.column("x_diff_1").unwrap().f64().unwrap();
        assert!(diffed.get(0).is_none());
        assert_relative_eq!(diffed.get(1).unwrap(), 10.0, epsilon = 1e-6);
        assert_relative_eq!(diffed.get(2).unwrap(), 10.0, epsilon = 1e-6);
    }

    #[test]
    fn test_pct_change() {
        let vals = Column::from(Series::new("x".into(), &[100.0f64, 110.0, 121.0]));
        let df = DataFrame::new(3, vec![vals]).unwrap();
        let mut d = Difference::pct_change(&["x"], 1);

        d.fit(df.clone()).unwrap();
        let result = d.transform(df).unwrap();

        let pct = result.column("x_pct_1").unwrap().f64().unwrap();
        assert!(pct.get(0).is_none());
        assert_relative_eq!(pct.get(1).unwrap(), 0.1, epsilon = 1e-6);
    }

    #[test]
    fn test_results_beyond_the_f64_range_are_null() {
        // Issue #556: finite input whose result cannot be represented gives null;
        // infinite input is carried through.
        let at_row_1 = |mut d: Difference, vals: &[f64], name: &str| {
            let df = DataFrame::new(
                vals.len(),
                vec![Column::from(Series::new("x".into(), vals))],
            )
            .unwrap();
            d.fit(df.clone()).unwrap();
            let out = d.transform(df).unwrap();
            out.column(name).unwrap().f64().unwrap().get(1)
        };
        let diff = || Difference::diff(&["x"], 1);
        let pct = || Difference::pct_change(&["x"], 1);
        assert_eq!(at_row_1(diff(), &[-f64::MAX, f64::MAX], "x_diff_1"), None);
        assert_eq!(at_row_1(pct(), &[1e-10, 1e300], "x_pct_1"), None);
        assert_eq!(at_row_1(pct(), &[-0.5, f64::MAX], "x_pct_1"), None);
        assert_eq!(
            at_row_1(diff(), &[1.0, f64::INFINITY], "x_diff_1"),
            Some(f64::INFINITY)
        );
    }

    #[test]
    fn test_pct_change_of_large_opposite_sign_values_does_not_overflow() {
        let pct = |vals: &[f64]| {
            let df = DataFrame::new(
                vals.len(),
                vec![Column::from(Series::new("x".into(), vals))],
            )
            .unwrap();
            let mut d = Difference::pct_change(&["x"], 1);
            d.fit(df.clone()).unwrap();
            let out = d.transform(df).unwrap();
            out.column("x_pct_1").unwrap().f64().unwrap().get(1)
        };
        // Issue #432: (1e308 - (-1e308)) / -1e308 = -2.
        assert_eq!(pct(&[-1e308, 1e308]), Some(-2.0));
        assert_eq!(pct(&[1e308, -1e308]), Some(-2.0));
        assert_eq!(pct(&[-f64::MAX, f64::MAX]), Some(-2.0));
        // Ordinary and mixed-sign values keep the exact difference.
        assert_eq!(pct(&[4.0, 5.0]), Some(0.25));
        assert_eq!(pct(&[-4.0, 2.0]), Some(-1.5));
        // The zero-denominator and non-finite policies are unchanged.
        assert_eq!(pct(&[0.0, 1.0]), None);
        assert_eq!(pct(&[1.0, f64::INFINITY]), Some(f64::INFINITY));
    }

    #[test]
    fn test_pct_change_of_tiny_values_is_not_null() {
        // A previous value below f64::EPSILON is still a real denominator.
        let vals = Column::from(Series::new("x".into(), &[1e-300_f64, 2e-300, 3e-300]));
        let df = DataFrame::new(3, vec![vals]).unwrap();
        let mut d = Difference::pct_change(&["x"], 1);
        d.fit(df.clone()).unwrap();
        let out = d.transform(df).unwrap();
        let pct = out.column("x_pct_1").unwrap().f64().unwrap();
        assert!(pct.get(0).is_none());
        assert_relative_eq!(pct.get(1).unwrap(), 1.0, max_relative = 1e-12);
        assert_relative_eq!(pct.get(2).unwrap(), 0.5, max_relative = 1e-12);
        let vals = Column::from(Series::new("x".into(), &[1e-17_f64, 3e-17, -0.0, 1.0]));
        let df = DataFrame::new(4, vec![vals]).unwrap();
        d.fit(df.clone()).unwrap();
        let out = d.transform(df).unwrap();
        let pct = out.column("x_pct_1").unwrap().f64().unwrap();
        assert_relative_eq!(pct.get(1).unwrap(), 2.0, max_relative = 1e-12);
        assert_eq!(pct.get(2), Some(-1.0));
        // Negative zero is still zero.
        assert!(pct.get(3).is_none());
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
        let mut d = Difference::diff(&["x"], 1);

        d.fit(good.clone()).unwrap();
        assert!(d.fit(bad).is_err());
        assert!(matches!(d.transform(good), Err(Error::NotFitted(_))));
    }
}
