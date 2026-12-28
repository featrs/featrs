//! Time-series feature engineering.
//!
//! Provides lag features, rolling window aggregations, differencing,
//! and cyclical encoding for temporal data.
//!
//! A rolling, expanding, EWMA or difference result that is beyond the `f64`
//! range although every input it depends on is finite is `null`, not `±inf`
//! (#556). Infinity or `NaN` in the input is carried through.

pub mod cyclical;
pub mod diff;
pub mod ewma;
pub mod expanding;
pub mod lag;
pub mod rolling;
mod statistics;

use crate::traits::{Error, Result};
use crate::util::ColumnMap;
use polars::prelude::{DataFrame, Float64Chunked, IntoSeries, Series};
use std::collections::HashSet;

/// Plan names in frame order while indexing the growing schema for lookups.
pub(crate) struct OutputNamePlanner<'a> {
    names: Vec<String>,
    present: HashSet<String>,
    who: &'a str,
    phase: &'a str,
}

impl<'a> OutputNamePlanner<'a> {
    pub(crate) fn new(input_columns: &[String], who: &'a str, phase: &'a str) -> Self {
        Self {
            names: input_columns.to_vec(),
            present: input_columns.iter().cloned().collect(),
            who,
            phase,
        }
    }

    /// Require a source in the schema as it stands at this point in the plan.
    pub(crate) fn require(&self, col: &str) -> Result<()> {
        if !self.present.contains(col) {
            return Err(Error::InvalidInput(format!(
                "{}.feature_names_out: column '{col}' not found in the input columns.",
                self.who
            )));
        }
        Ok(())
    }

    pub(crate) fn push_generated(&mut self, generated: String) -> Result<()> {
        if !self.present.insert(generated.clone()) {
            return Err(column_collision(self.who, self.phase, &generated));
        }
        self.names.push(generated);
        Ok(())
    }

    pub(crate) fn into_names(self) -> Vec<String> {
        self.names
    }
}

/// Null each `±inf` cell of `output` whose window of non-null input values is
/// all finite: the true result is outside the `f64` range (#556), and a null
/// keeps the representable cells of the column. `window` is the trailing
/// window length, or `None` when the output depends on every row up to and
/// including its own (expanding statistics, EWMA). Infinity or NaN carried
/// through from the input is kept.
pub(crate) fn null_unrepresentable(
    input: &Series,
    output: Series,
    window: Option<usize>,
    who: &str,
) -> Result<Series> {
    let expected_f64 = |e| Error::Computation(format!("{who}: expected f64 series. {e}"));
    let (input_ca, output_ca) = (
        input.f64().map_err(expected_f64)?,
        output.f64().map_err(expected_f64)?,
    );
    if !output_ca.iter().any(|v| v.is_some_and(f64::is_infinite)) {
        return Ok(output);
    }
    // non_finite[t] counts the non-finite input values in rows 0..t.
    let mut non_finite = Vec::with_capacity(input_ca.len() + 1);
    non_finite.push(0usize);
    for v in input_ca.iter() {
        let last = non_finite[non_finite.len() - 1];
        non_finite.push(last + usize::from(v.is_some_and(|v| !v.is_finite())));
    }
    let nulled: Float64Chunked = output_ca
        .iter()
        .enumerate()
        .map(|(row, value)| {
            let start = window.map_or(0, |w| (row + 1).saturating_sub(w));
            let overflowed = non_finite[row + 1] == non_finite[start];
            value.filter(|v| !(v.is_infinite() && overflowed))
        })
        .collect();
    Ok(nulled.into_series().with_name(output.name().clone()))
}

fn column_collision(who: &str, phase: &str, generated: &str) -> Error {
    Error::InvalidInput(format!(
        "{who}.{phase}: generated column '{generated}' collides with an existing column. \
         Rename the input column or remove the repeated configured column."
    ))
}

/// Reject a generated column that `out` already has, before
/// `ColumnMap::with_column` would replace it.
pub(crate) fn ensure_new_column(out: &ColumnMap, generated: &str, who: &str) -> Result<()> {
    if out.column(generated).is_ok() {
        return Err(column_collision(who, "transform", generated));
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

    #[test]
    fn planner_preserves_input_order_and_indexes_new_names() {
        let input = ["b", "a", "b"].map(str::to_owned);
        let mut plan = super::OutputNamePlanner::new(&input, "Test", "fit");
        plan.push_generated("c".into()).unwrap();
        plan.require("c").unwrap();
        assert!(matches!(
            plan.push_generated("c".into()),
            Err(Error::InvalidInput(_))
        ));
        assert_eq!(plan.into_names(), ["b", "a", "b", "c"]);
    }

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
