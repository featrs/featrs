//! Missing value indicator.
//!
//! [`MissingIndicator`] adds binary columns that mark where values
//! were missing (null / `None`, or `NaN` in a float column) in the
//! original data, matching what the imputers fill. Useful for
//! informing models about missingness patterns.
//!
//! Generated indicator columns are named `{col}_missing`. If any generated
//! column name collides with an existing input column or another generated
//! indicator column, [`Error::InvalidInput`] is returned at `fit` and
//! `transform` to prevent silent column overwrites.

use std::collections::HashSet;

use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{
    ensure_fitted, ensure_required_present, with_fresh_generated_names,
};
use crate::traits::{Error, Fit, Result, Transform};
use polars::prelude::*;

/// Add binary indicator columns for missing values.
///
/// For each specified column, creates `{col_name}_missing` with `1.0`
/// where the original value was null or, in a float column, `NaN`, and `0.0`
/// otherwise. This matches the cells `SimpleImputer` and `AutoImputer` fill.
///
/// If a generated column name collides with an existing column in the input
/// DataFrame or another planned indicator column, `fit` and `transform`
/// return [`Error::InvalidInput`]. Fitting a frame with zero rows also returns
/// [`Error::InvalidInput`].
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::missing_indicator::MissingIndicator;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("x".into(), &[Some(1.0_f64), None, Some(3.0)]));
/// let df = DataFrame::new(3, vec![col])?;
///
/// let mut ind = MissingIndicator::new(&["x"]);
/// ind.fit(df.clone())?;
/// let marked = ind.transform(df)?;
/// assert_eq!(marked.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MissingIndicator {
    fitted: bool,
    columns: Vec<String>,
    /// Include missing indicators for all columns (overrides `columns`).
    all_columns: bool,
}

impl MissingIndicator {
    /// Create a new `MissingIndicator` for the specified columns.
    pub fn new(columns: &[&str]) -> Self {
        Self {
            fitted: false,
            columns: columns.iter().map(|s| s.to_string()).collect(),
            all_columns: false,
        }
    }

    /// Mark missing values for all columns in the DataFrame.
    pub fn all() -> Self {
        Self {
            fitted: false,
            columns: vec![],
            all_columns: true,
        }
    }

    /// The columns that get an indicator, in output order, or `None` before
    /// `fit`.
    pub fn columns(&self) -> Option<&[String]> {
        self.fitted.then_some(self.columns.as_slice())
    }
}

impl Fit<DataFrame> for MissingIndicator {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.fitted = false;
        if x.height() == 0 {
            return Err(Error::InvalidInput(
                "MissingIndicator.fit: input must contain at least one row.".into(),
            ));
        }
        if self.all_columns {
            self.columns = x.get_column_names().iter().map(|s| s.to_string()).collect();
        }
        if self.columns.is_empty() {
            return Err(Error::InvalidInput(
                "MissingIndicator: no columns to check. Provide column names or use .all().".into(),
            ));
        }
        for col in &self.columns {
            if x.column(col.as_str()).is_err() {
                return Err(Error::InvalidInput(format!(
                    "MissingIndicator: column '{}' not found.",
                    col
                )));
            }
        }

        let mut seen: HashSet<String> =
            x.get_column_names().iter().map(|s| s.to_string()).collect();
        for col in &self.columns {
            let ind_name = format!("{col}_missing");
            if !seen.insert(ind_name.clone()) {
                return Err(Error::InvalidInput(format!(
                    "MissingIndicator.fit: generated column '{ind_name}' collides with an \
                     existing input column or another generated column. Rename the \
                     conflicting column."
                )));
            }
        }

        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for MissingIndicator {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted("MissingIndicator".into()));
        }
        let mut out = x;

        let mut seen: HashSet<String> = out
            .get_column_names()
            .iter()
            .map(|s| s.to_string())
            .collect();
        for col in &self.columns {
            let ind_name = format!("{col}_missing");
            if !seen.insert(ind_name.clone()) {
                return Err(Error::InvalidInput(format!(
                    "MissingIndicator.transform: generated column '{ind_name}' collides with an \
                     existing input column or another generated column. Rename the \
                     conflicting column."
                )));
            }
        }

        for col in &self.columns {
            let s = out
                .column(col.as_str())
                .map_err(|e| {
                    Error::InvalidInput(format!(
                        "MissingIndicator.transform: column '{}' not found. {}",
                        col, e
                    ))
                })?
                .as_materialized_series()
                .clone();
            // NaN counts as missing, as in the imputers (issue #690).
            let null_mask = if s.dtype().is_float() {
                let nan_mask = s.is_nan().map_err(|e| Error::Computation(e.to_string()))?;
                s.is_null()
                    | nan_mask
                        .fill_null_with_values(false)
                        .map_err(|e| Error::Computation(e.to_string()))?
            } else {
                s.is_null()
            };
            let indicator_vals: ChunkedArray<Float64Type> = null_mask
                .iter()
                .map(|opt_b| opt_b.map(|b| if b { 1.0 } else { 0.0 }))
                .collect();

            let ind_name = format!("{}_missing", col);
            out.with_column(
                indicator_vals
                    .into_series()
                    .with_name(ind_name.as_str().into())
                    .into(),
            )
            .map_err(|e| Error::Computation(e.to_string()))?;
        }

        Ok(out)
    }
}

impl FeatureNamesOut for MissingIndicator {
    /// The input columns plus `{column}_missing` for every fitted column.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "MissingIndicator")?;
        ensure_required_present(input_columns, &self.columns, "MissingIndicator")?;
        let generated: Vec<String> = self
            .columns
            .iter()
            .map(|col| format!("{col}_missing"))
            .collect();
        with_fresh_generated_names(input_columns, generated, "MissingIndicator")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_indicator_reports_the_columns_it_marks() {
        let a = Column::from(Series::new("a".into(), &[Some(1.0f64), None]));
        let b = Column::from(Series::new("b".into(), &[Some(1.0f64), Some(2.0)]));
        let df = DataFrame::new(2, vec![a, b]).unwrap();
        let mut ind = MissingIndicator::all();
        assert!(ind.columns().is_none());
        ind.fit(df).unwrap();
        assert_eq!(ind.columns().unwrap(), ["a", "b"]);
    }

    #[test]
    fn test_missing_indicator_schema_stability() {
        // Fit on data with nulls, transform on data without nulls.
        // Output should always include indicator columns.
        let with_nulls = Column::from(Series::new("x".into(), &[Some(1.0f64), None, Some(3.0)]));
        let df_nulls = DataFrame::new(3, vec![with_nulls]).unwrap();

        let without_nulls = Column::from(Series::new(
            "x".into(),
            &[Some(4.0f64), Some(5.0), Some(6.0)],
        ));
        let df_no_nulls = DataFrame::new(3, vec![without_nulls]).unwrap();

        let mut ind = MissingIndicator::new(&["x"]);
        ind.fit(df_nulls).unwrap();

        let result = ind.transform(df_no_nulls).unwrap();
        assert_eq!(result.width(), 2); // x, x_missing
        let missing = result.column("x_missing").unwrap().f64().unwrap();
        assert_eq!(missing.get(0).unwrap(), 0.0);
        assert_eq!(missing.get(1).unwrap(), 0.0);
        assert_eq!(missing.get(2).unwrap(), 0.0);
    }

    #[test]
    fn test_missing_indicator() {
        let a = Column::from(Series::new("x".into(), &[Some(1.0f64), None, Some(3.0)]));
        let df = DataFrame::new(3, vec![a]).unwrap();
        let mut ind = MissingIndicator::new(&["x"]);

        ind.fit(df.clone()).unwrap();
        let result = ind.transform(df).unwrap();

        assert_eq!(result.width(), 2); // x, x_missing
        let missing = result.column("x_missing").unwrap().f64().unwrap();
        assert_eq!(missing.get(0).unwrap(), 0.0);
        assert_eq!(missing.get(1).unwrap(), 1.0);
        assert_eq!(missing.get(2).unwrap(), 0.0);
    }

    #[test]
    fn test_missing_indicator_marks_the_nan_cells_simple_imputer_fills() {
        use crate::preprocessing::imputer::{SimpleImputer, Strategy};
        let a = Column::from(Series::new(
            "x".into(),
            &[Some(1.0f64), None, Some(f64::NAN), Some(4.0)],
        ));
        let df = DataFrame::new(4, vec![a]).unwrap();

        let mut ind = MissingIndicator::new(&["x"]);
        ind.fit(df.clone()).unwrap();
        let marked = ind.transform(df.clone()).unwrap();
        let missing: Vec<f64> = marked
            .column("x_missing")
            .unwrap()
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect();

        let mut imp = SimpleImputer::new(Strategy::Mean);
        imp.fit(df.clone()).unwrap();
        let filled = imp.transform(df.clone()).unwrap();
        let before = df.column("x").unwrap().f64().unwrap();
        let after = filled.column("x").unwrap().f64().unwrap();
        let changed: Vec<f64> = before
            .iter()
            .zip(after.iter())
            .map(|(b, a)| {
                if b.map(f64::to_bits) == a.map(f64::to_bits) {
                    0.0
                } else {
                    1.0
                }
            })
            .collect();

        assert_eq!(missing, vec![0.0, 1.0, 1.0, 0.0]);
        assert_eq!(missing, changed);
    }

    #[test]
    fn test_missing_indicator_fit_collision() {
        let x = Column::from(Series::new("x".into(), &[Some(1.0f64), None, Some(3.0)]));
        let x_missing = Column::from(Series::new("x_missing".into(), &[777.0f64, 42.0, 999.0]));
        let df = DataFrame::new(3, vec![x, x_missing]).unwrap();

        let mut ind = MissingIndicator::new(&["x"]);
        let err = ind.fit(df).unwrap_err();
        match err {
            Error::InvalidInput(msg) => {
                assert!(
                    msg.contains("x_missing"),
                    "expected 'x_missing' in error message, got: {msg}"
                );
            }
            other => panic!("expected Error::InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn test_missing_indicator_fit_all_collision() {
        let x = Column::from(Series::new("x".into(), &[Some(1.0f64), None, Some(3.0)]));
        let x_missing = Column::from(Series::new("x_missing".into(), &[777.0f64, 42.0, 999.0]));
        let df = DataFrame::new(3, vec![x, x_missing]).unwrap();

        let mut ind = MissingIndicator::all();
        let err = ind.fit(df).unwrap_err();
        match err {
            Error::InvalidInput(msg) => {
                assert!(
                    msg.contains("x_missing"),
                    "expected 'x_missing' in error message, got: {msg}"
                );
            }
            other => panic!("expected Error::InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn test_missing_indicator_transform_collision() {
        let x_fit = Column::from(Series::new("x".into(), &[Some(1.0f64), None, Some(3.0)]));
        let df_fit = DataFrame::new(3, vec![x_fit]).unwrap();

        let mut ind = MissingIndicator::new(&["x"]);
        ind.fit(df_fit).unwrap();

        let x_trans = Column::from(Series::new("x".into(), &[Some(4.0f64), None, Some(6.0)]));
        let x_missing_trans =
            Column::from(Series::new("x_missing".into(), &[777.0f64, 42.0, 999.0]));
        let df_trans = DataFrame::new(3, vec![x_trans, x_missing_trans]).unwrap();

        let err = ind.transform(df_trans).unwrap_err();
        match err {
            Error::InvalidInput(msg) => {
                assert!(
                    msg.contains("x_missing"),
                    "expected 'x_missing' in error message, got: {msg}"
                );
            }
            other => panic!("expected Error::InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn test_missing_indicator_fit_duplicate_column_collision() {
        let x = Column::from(Series::new("x".into(), &[Some(1.0f64), None, Some(3.0)]));
        let df = DataFrame::new(3, vec![x]).unwrap();

        let mut ind = MissingIndicator::new(&["x", "x"]);
        let err = ind.fit(df).unwrap_err();
        match err {
            Error::InvalidInput(msg) => {
                assert!(
                    msg.contains("x_missing"),
                    "expected 'x_missing' in error message, got: {msg}"
                );
            }
            other => panic!("expected Error::InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn test_missing_indicator_not_fitted() {
        let x = Column::from(Series::new("x".into(), &[Some(1.0f64), None, Some(3.0)]));
        let df = DataFrame::new(3, vec![x]).unwrap();

        let ind = MissingIndicator::new(&["x"]);
        let err = ind.transform(df).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)));
    }

    #[test]
    fn test_missing_indicator_rejects_zero_row_fit() {
        let x = Column::from(Series::new("x".into(), &[Some(1.0_f64), None]));
        let df = DataFrame::new(2, vec![x]).unwrap();

        for mut indicator in [MissingIndicator::new(&["x"]), MissingIndicator::all()] {
            assert!(matches!(
                indicator.fit(df.head(Some(0))),
                Err(Error::InvalidInput(_))
            ));
            assert!(matches!(
                indicator.transform(df.clone()),
                Err(Error::NotFitted(_))
            ));
            indicator.fit(df.clone()).unwrap();
            assert_eq!(indicator.transform(df.clone()).unwrap().width(), 2);
        }
    }

    #[test]
    fn test_missing_indicator_refit_failure_resets_state() {
        let x = Column::from(Series::new("x".into(), &[Some(1.0f64), None, Some(3.0)]));
        let df = DataFrame::new(3, vec![x]).unwrap();

        let mut ind = MissingIndicator::new(&["x"]);
        ind.fit(df.clone()).unwrap();
        assert!(ind.transform(df.clone()).is_ok());

        let empty_df = DataFrame::empty();
        assert!(ind.fit(empty_df).is_err());

        let err = ind.transform(df).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)));
    }
}
