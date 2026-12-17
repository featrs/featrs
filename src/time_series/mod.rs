//! Time-series feature engineering.
//!
//! Provides lag features, rolling window aggregations, differencing,
//! and cyclical encoding for temporal data.

pub mod cyclical;
pub mod diff;
pub mod ewma;
pub mod expanding;
pub mod lag;
pub mod rolling;
mod statistics;

use crate::traits::{Error, Result};
use polars::prelude::DataFrame;

/// Append a generated column name to `names`, the output names so far.
///
/// `transform` adds generated columns with `DataFrame::with_column`, which
/// silently replaces a column that already has the name, so a name that is
/// already present is an [`Error::InvalidInput`].
pub(crate) fn push_generated(
    names: &mut Vec<String>,
    generated: String,
    who: &str,
    phase: &str,
) -> Result<()> {
    if names.contains(&generated) {
        return Err(Error::InvalidInput(format!(
            "{who}.{phase}: generated column '{generated}' collides with an existing column. \
             Rename the input column or remove the repeated configured column."
        )));
    }
    names.push(generated);
    Ok(())
}

/// Reject a generated column that `out` already has, before
/// `DataFrame::with_column` would replace it.
pub(crate) fn ensure_new_column(out: &DataFrame, generated: &str, who: &str) -> Result<()> {
    if out.column(generated).is_ok() {
        return Err(Error::InvalidInput(format!(
            "{who}.transform: generated column '{generated}' collides with an existing column. \
             Rename the input column or remove the repeated configured column."
        )));
    }
    Ok(())
}

/// The names of `x`'s columns.
pub(crate) fn column_names(x: &DataFrame) -> Vec<String> {
    x.get_column_names().iter().map(|s| s.to_string()).collect()
}

#[cfg(test)]
mod tests {
    use super::cyclical::CyclicalEncoder;
    use super::diff::Difference;
    use super::expanding::{ExpandingAggregator, ExpandingFn};
    use super::lag::Lagger;
    use super::rolling::{RollingAggregator, RollingFn};
    use crate::traits::{Error, FeatureNamesOut, Fit, Transform};
    use polars::prelude::*;

    fn frame(extra: Option<&str>) -> DataFrame {
        let mut cols = vec![Column::from(Series::new(
            "x".into(),
            &[1.0_f64, 2.0, 3.0, 4.0],
        ))];
        if let Some(name) = extra {
            cols.push(Column::from(Series::new(
                name.into(),
                &[99.0_f64, 99.0, 99.0, 99.0],
            )));
        }
        DataFrame::new(4, cols).unwrap()
    }

    fn assert_collision<T>(mut t: T, generated: &str)
    where
        T: Fit<DataFrame, Output = ()> + Transform<DataFrame, Output = DataFrame> + FeatureNamesOut,
    {
        let is_collision = |e: &Error| {
            matches!(e, Error::InvalidInput(m)
                if m.contains(&format!("generated column '{generated}' collides")))
        };

        // fit rejects a frame that already has a generated name.
        let err = t.fit(frame(Some(generated))).unwrap_err();
        assert!(is_collision(&err), "fit: {err:?}");

        // Fitted on a clean frame, transform and feature_names_out reject it
        // instead of overwriting the caller's column.
        t.fit(frame(None)).unwrap();
        let err = t.transform(frame(Some(generated))).unwrap_err();
        assert!(is_collision(&err), "transform: {err:?}");
        let names = vec!["x".to_string(), generated.to_string()];
        let err = t.feature_names_out(&names).unwrap_err();
        assert!(is_collision(&err), "feature_names_out: {err:?}");

        // A clean frame still works.
        let out = t.transform(frame(None)).unwrap();
        assert!(out.column(generated).is_ok());
    }

    #[test]
    fn test_generated_name_collisions_are_rejected() {
        assert_collision(Lagger::new(&["x"], &[1]), "x_lag_1");
        assert_collision(Difference::new(&["x"], 1, false), "x_diff_1");
        assert_collision(CyclicalEncoder::new(&["x"], 24), "x_sin");
        assert_collision(CyclicalEncoder::new(&["x"], 24), "x_cos");
        assert_collision(
            ExpandingAggregator::new(&["x"], ExpandingFn::Mean),
            "x_expanding_mean",
        );
        assert_collision(
            RollingAggregator::new(&["x"], 2, RollingFn::Mean),
            "x_mean_2",
        );
    }
}
