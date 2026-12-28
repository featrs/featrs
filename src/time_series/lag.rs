//! Lag feature generation.
//!
//! [`Lagger`] creates shifted copies of columns for use as features
//! in forecasting models. Analogous to `df.shift()` in pandas.

use crate::traits::FeatureNamesOut;
use crate::traits::output_names::ensure_fitted;
use crate::traits::{Error, Fit, Result, Transform};
use crate::util::ColumnMap;
use polars::prelude::*;
use std::collections::HashSet;

use super::{OutputNamePlanner, column_names, ensure_new_column};

/// Create lag features by shifting columns.
///
/// Each specified column gets `periods` additional columns, one for each
/// lag value: `col_name_lag_1`, `col_name_lag_2`, etc. `fit`, `transform`
/// and `feature_names_out` return [`Error::InvalidInput`] when a generated
/// name already exists, instead of overwriting that column.
///
/// # Example
///
/// ```rust
/// use featrs::time_series::lag::Lagger;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("value".into(), &[1.0_f64, 2.0, 3.0, 4.0, 5.0]));
/// let df = DataFrame::new(5, vec![col])?;
///
/// let mut lagger = Lagger::new(&["value"], &[1, 3, 7]);
/// lagger.fit(df.clone())?;
/// let lagged = lagger.transform(df)?;
/// assert_eq!(lagged.height(), 5);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Lagger {
    fitted: bool,
    columns: Vec<String>,
    periods: Vec<i64>,
}

impl Lagger {
    /// Create a new `Lagger`.
    ///
    /// * `columns` — names of columns to lag
    /// * `periods` — unique, positive shift amounts (e.g. `[1, 7]` for lag-1 and lag-7).
    ///   `fit` rejects zero and negative periods with [`Error::InvalidInput`].
    pub fn new(columns: &[&str], periods: &[i64]) -> Self {
        Self {
            fitted: false,
            columns: columns.iter().map(|s| s.to_string()).collect(),
            periods: periods.to_vec(),
        }
    }

    /// The input columns plus each generated column, in `transform` order.
    /// A generated name that already exists is an error.
    fn output_names(&self, input_columns: &[String], phase: &str) -> Result<Vec<String>> {
        // `transform` reads each source from the growing output frame, so a
        // source may be satisfied by an earlier generated column. Mirror that
        // order: validate against the evolving name set.
        let mut plan = OutputNamePlanner::new(input_columns, "Lagger", phase);
        for col in &self.columns {
            plan.require(col)?;
            for period in &self.periods {
                plan.push_generated(format!("{col}_lag_{period}"))?;
            }
        }
        Ok(plan.into_names())
    }
}

impl Fit<DataFrame> for Lagger {
    type Output = ();

    /// Validate the input and mark the transformer fitted. A failed fit leaves it unfitted.
    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.fitted = false;
        if x.height() == 0 {
            return Err(Error::InvalidInput(
                "Lagger.fit received a DataFrame with 0 rows. Provide at least one row.".into(),
            ));
        }
        if self.columns.is_empty() {
            return Err(Error::InvalidInput(
                "Lagger: at least one column name is required.".into(),
            ));
        }
        if self.periods.is_empty() {
            return Err(Error::InvalidInput(
                "Lagger: at least one period is required.".into(),
            ));
        }
        for col in &self.columns {
            if x.column(col.as_str()).is_err() {
                return Err(Error::InvalidInput(format!(
                    "Lagger: column '{}' not found in input. Available columns: {:?}",
                    col,
                    x.get_column_names()
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                )));
            }
        }
        let mut seen: HashSet<i64> = HashSet::new();
        for &p in &self.periods {
            if p < 1 {
                return Err(Error::InvalidInput(format!(
                    "Lagger: period {p} must be at least 1."
                )));
            }
            if !seen.insert(p) {
                return Err(Error::InvalidInput(format!(
                    "Lagger: duplicate period {} in periods {:?}. \
                     Each lag period must be unique.",
                    p, self.periods
                )));
            }
        }
        self.output_names(&column_names(&x), "fit")?;
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for Lagger {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted("Lagger has not been fitted.".into()));
        }
        let mut out = ColumnMap::new(x);

        for col in &self.columns {
            let s = out.column(col.as_str()).map_err(|e| {
                Error::InvalidInput(format!(
                    "Lagger.transform: column '{}' not found. {}",
                    col, e
                ))
            })?;
            let s = s.clone();
            for &period in &self.periods {
                let shifted = s.shift(period);
                let lag_name = format!("{}_lag_{}", col, period);
                ensure_new_column(&out, &lag_name, "Lagger")?;
                out.with_column(shifted.with_name(lag_name.as_str().into()))
                    .map_err(|e| Error::Computation(e.to_string()))?;
            }
        }

        out.finish()
    }
}

impl FeatureNamesOut for Lagger {
    /// The input columns plus `{column}_lag_{period}`, in configuration order.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "Lagger")?;
        self.output_names(input_columns, "feature_names_out")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lagger() {
        let vals = Column::from(Series::new("x".into(), &[1.0f64, 2.0, 3.0, 4.0, 5.0]));
        let df = DataFrame::new(5, vec![vals]).unwrap();
        let mut lagger = Lagger::new(&["x"], &[1, 2]);

        lagger.fit(df.clone()).unwrap();
        let result = lagger.transform(df).unwrap();

        let expected = df!(
            "x" => [1.0, 2.0, 3.0, 4.0, 5.0],
            "x_lag_1" => [None, Some(1.0), Some(2.0), Some(3.0), Some(4.0)],
            "x_lag_2" => [None, None, Some(1.0), Some(2.0), Some(3.0)],
        )
        .unwrap();
        assert!(result.equals_missing(&expected), "{result:?}");
    }

    #[test]
    fn output_names_reject_repeated_columns_in_each_phase() {
        let lagger = Lagger::new(&["x", "y", "x"], &[1, 2]);
        let input = ["x".to_string(), "y".to_string()];
        for phase in ["fit", "transform", "feature_names_out"] {
            let err = lagger.output_names(&input, phase).unwrap_err();
            assert!(
                matches!(&err, Error::InvalidInput(m)
                    if m.starts_with(&format!("Lagger.{phase}: generated column 'x_lag_1' collides"))),
                "{phase}: {err:?}"
            );
        }
    }

    #[test]
    fn output_names_require_sources_from_the_growing_schema() {
        // A later source may name an earlier generated column, as in `transform`.
        let lagger = Lagger::new(&["x", "x_lag_1", "z", "w"], &[1]);
        let err = lagger
            .output_names(&["x".to_string()], "feature_names_out")
            .unwrap_err();
        assert!(
            matches!(&err, Error::InvalidInput(m)
                if m == "Lagger.feature_names_out: column 'z' not found in the input columns."),
            "{err:?}"
        );
        let names = Lagger::new(&["x", "x_lag_1"], &[1])
            .output_names(&["x".to_string()], "feature_names_out")
            .unwrap();
        assert_eq!(names, ["x", "x_lag_1", "x_lag_1_lag_1"]);
    }

    #[test]
    fn test_lagger_duplicate_periods_rejected() {
        let vals = Column::from(Series::new("x".into(), &[1.0f64, 2.0, 3.0, 4.0, 5.0]));
        let df = DataFrame::new(5, vec![vals]).unwrap();
        let mut lagger = Lagger::new(&["x"], &[1, 1]);

        let result = lagger.fit(df);
        assert!(
            result.is_err(),
            "duplicate periods should be rejected at fit"
        );
        let err = result.unwrap_err();
        let payload = match err {
            Error::InvalidInput(msg) => msg,
            other => panic!("expected Error::InvalidInput, got {other:?}"),
        };
        assert!(
            payload.contains("duplicate period"),
            "error message should mention 'duplicate period', got: {payload}"
        );
        assert!(
            payload.contains(" 1 ") || payload.contains(" 1,"),
            "error message should contain the duplicate value '1', got: {payload}"
        );
        assert!(
            payload.contains("[1, 1]"),
            "error message should contain the full periods list '[1, 1]', got: {payload}"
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
        let mut lagger = Lagger::new(&["x"], &[1]);

        lagger.fit(good.clone()).unwrap();
        assert!(lagger.fit(bad).is_err());
        assert!(matches!(lagger.transform(good), Err(Error::NotFitted(_))));
    }
}
