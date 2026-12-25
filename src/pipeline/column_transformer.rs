//! Column-wise transformation routing.
//!
//! [`ColumnTransformer`] applies different preprocessing pipelines to
//! different column subsets and combines the results into a single
//! [`DataFrame`].

use crate::pipeline::{DataFrameTransformer, StepTransform, ensure_non_empty_rows};
use crate::traits::FeatureNamesOut;
use crate::traits::output_names::ensure_unique_names;
use crate::traits::{Error, Fit, Result, Transform};
use polars::prelude::*;
use std::collections::{HashMap, HashSet};

/// How to handle columns not specified in any transformer.
pub enum Remainder {
    /// Drop unspecified columns from the output.
    Drop,
    /// Pass unspecified fit-time columns through unchanged, in fit-time order.
    Passthrough,
}

/// Apply different transformers to different subsets of columns.
///
/// Each transformer receives only its designated columns and produces
/// transformed columns. The results are horizontally stacked.
///
/// # Inversion
///
/// `ColumnTransformer` does not implement
/// [`InverseTransform`](crate::traits::InverseTransform). Each transformer is
/// held as a `Box<dyn DataFrameTransformer>`, which has no inverse method, so
/// even a configuration built from invertible transformers cannot be reversed
/// through this type. See the
/// [module docs](crate::pipeline#inversion) for applying the per-step inverses
/// in reverse order by hand.
///
/// # Validation
///
/// A frame with 0 rows is rejected by both `fit` and `transform`, matching
/// [`Pipeline`](crate::pipeline::Pipeline); `fit` additionally rejects a frame
/// with 0 columns. A configuration that cannot produce any output (no
/// transformers and `Remainder::Drop`) is rejected by `fit` rather than by
/// `transform`. `fit` rejects a column claimed by more than one transformer.
/// With `Remainder::Passthrough`, later inputs must include every fitted
/// remainder column. Additional unspecified columns are ignored.
///
/// Every transformer output must keep the input row count; `transform` returns
/// [`Error::InvalidInput`] naming the transformer otherwise. A transformer that
/// returns no columns contributes nothing to the output. A transformer's error
/// keeps its variant ([`Error::InvalidInput`], [`Error::NotFitted`] or
/// [`Error::Computation`]) and gains its name and the failing phase.
///
/// # Output column names
///
/// Transformers preserve their input names or generate new ones, and a
/// remainder passthrough re-emits its columns unchanged. Two sources may
/// therefore agree on a name (e.g. two transformers that both emit `hashed_0`,
/// or a generated `a_missing` next to a passthrough input column of the same
/// name). `transform` detects that before stacking and returns
/// [`Error::InvalidInput`] naming the column and both sources; there is no
/// silent precedence rule.
///
/// # Example
///
/// ```rust
/// use featrs::pipeline::ColumnTransformer;
/// use featrs::pipeline::column_transformer::Remainder;
/// use featrs::preprocessing::scaler::StandardScaler;
///
/// let _ct = ColumnTransformer::new(
///     vec![("scale".into(), Box::new(StandardScaler::new()), vec!["feat_a".into()])],
///     Remainder::Passthrough,
/// );
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct ColumnTransformer {
    transformers: Vec<(String, Box<dyn DataFrameTransformer>, Vec<String>)>,
    remainder: Remainder,
    fitted_remainder: Option<Vec<String>>,
}

impl ColumnTransformer {
    /// Create a new `ColumnTransformer`.
    ///
    /// Each entry in `transformers` is `(name, transformer, columns)`:
    /// - `name`: identifier for debugging
    /// - `transformer`: any [`DataFrameTransformer`]
    /// - `columns`: column names to apply the transformer to
    ///
    /// `remainder` controls how columns not listed in any transformer are handled.
    ///
    /// Configuration is validated by [`Fit::fit`]: a transformer list that can
    /// never produce output (empty with [`Remainder::Drop`]) and a column
    /// claimed by more than one transformer are both rejected there. An empty
    /// list with [`Remainder::Passthrough`] is valid and passes through every
    /// column seen during fit.
    pub fn new(
        transformers: Vec<(String, Box<dyn DataFrameTransformer>, Vec<String>)>,
        remainder: Remainder,
    ) -> Self {
        Self {
            transformers,
            remainder,
            fitted_remainder: None,
        }
    }
}

/// Name the failing child and phase while keeping the child's error variant,
/// as `Pipeline` and `FeatureUnion` do.
fn wrap_child_error(e: Error, t_name: &str, phase: &str) -> Error {
    let msg = format!(
        "ColumnTransformer: transformer '{}' failed during {}: {}",
        t_name, phase, e
    );
    match e {
        Error::NotFitted(_) => Error::NotFitted(msg),
        Error::InvalidInput(_) => Error::InvalidInput(msg),
        Error::Computation(_) => Error::Computation(msg),
    }
}

impl Fit<DataFrame> for ColumnTransformer {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.fitted_remainder = None;
        // Row count first: `DataFrame::empty()` is 0x0, and a 0-row frame built
        // with an empty column list is (0, 0) too, so the width check below
        // cannot distinguish them.
        ensure_non_empty_rows(&x, "ColumnTransformer.fit")?;
        if x.width() == 0 {
            return Err(Error::InvalidInput(
                "ColumnTransformer.fit received a DataFrame with 0 columns.".into(),
            ));
        }
        if self.transformers.is_empty() && matches!(self.remainder, Remainder::Drop) {
            return Err(Error::InvalidInput(
                "ColumnTransformer: no transformers were configured and the remainder is \
                 Remainder::Drop, so the output would have no columns. Provide at least one \
                 transformer or use Remainder::Passthrough."
                    .into(),
            ));
        }

        let mut seen: HashMap<&str, &str> = HashMap::new();
        for (t_name, _, columns) in &self.transformers {
            for c in columns {
                if let Some(prev) = seen.insert(c.as_str(), t_name.as_str()) {
                    return Err(Error::InvalidInput(format!(
                        "ColumnTransformer: column '{}' is specified by more than one \
                         transformer ('{}' and '{}'). Each column \
                         may belong to at most one transformer.",
                        c, prev, t_name
                    )));
                }
            }
        }

        let remainder = match self.remainder {
            Remainder::Drop => Vec::new(),
            Remainder::Passthrough => x
                .get_column_names()
                .into_iter()
                .filter(|name| !seen.contains_key(name.as_str()))
                .map(|name| name.as_str().to_owned())
                .collect(),
        };

        for (t_name, transformer, columns) in &mut self.transformers {
            let col_names = columns.clone();
            let subset = x.select(&col_names).map_err(|e| {
                Error::InvalidInput(format!(
                    "ColumnTransformer: transformer '{}' requested columns {:?} \
                     but one or more don't exist in the input. Available columns: {:?}. {}",
                    t_name,
                    col_names,
                    x.get_column_names()
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>(),
                    e
                ))
            })?;
            transformer
                .fit(subset)
                .map_err(|e| wrap_child_error(e, t_name, "fit"))?;
        }
        self.fitted_remainder = Some(remainder);
        Ok(())
    }
}

impl ColumnTransformer {
    /// Transform every column group through `run` and stack the outputs.
    fn transform_with(&self, x: DataFrame, run: StepTransform) -> Result<DataFrame> {
        let remainder = self.fitted_remainder.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "ColumnTransformer has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            )
        })?;
        ensure_non_empty_rows(&x, "ColumnTransformer.transform")?;
        // Each part carries the label used in collision errors.
        let mut parts: Vec<(String, DataFrame)> = Vec::new();

        for (t_name, transformer, columns) in &self.transformers {
            let subset = x.select(columns).map_err(|e| {
                Error::InvalidInput(format!(
                    "ColumnTransformer: transformer '{}' requested columns {:?} \
                     but one or more don't exist in the input. Available columns: {:?}. {}",
                    t_name,
                    columns,
                    x.get_column_names()
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>(),
                    e
                ))
            })?;
            let transformed = run(&**transformer, subset)
                .map_err(|e| wrap_child_error(e, t_name, "transform"))?;
            // Check the row count first, so a zero-width output cannot skip
            // it: stacking would otherwise truncate or fail on a short part.
            if transformed.height() != x.height() {
                return Err(Error::InvalidInput(format!(
                    "ColumnTransformer: transformer '{}' returned {} rows but the input has {} rows.",
                    t_name,
                    transformed.height(),
                    x.height()
                )));
            }
            if transformed.width() == 0 {
                // A transformer that drops every column contributes nothing.
                continue;
            }
            parts.push((format!("transformer '{}'", t_name), transformed));
        }

        if !remainder.is_empty() {
            let remaining = x.select(remainder).map_err(|e| {
                Error::InvalidInput(format!(
                    "ColumnTransformer: failed to select fitted remainder columns {remainder:?}: {e}"
                ))
            })?;
            parts.push((format!("remainder passthrough {remainder:?}"), remaining));
        }

        if parts.is_empty() {
            return Err(Error::InvalidInput(
                "ColumnTransformer produced no output columns. \
                 Check that at least one transformer has matching input columns \
                 or use Remainder::Passthrough to keep unspecified columns."
                    .into(),
            ));
        }

        // Stacking is the first point where the outgoing names are all known,
        // so the collision check has to happen here. `hstack` would replace the
        // earlier column silently (or fail on the frame construction) and name
        // neither source, which is what this replaces.
        let mut owner: HashMap<&str, &str> = HashMap::new();
        for (label, part) in &parts {
            for name in part.get_column_names() {
                if let Some(prev) = owner.insert(name.as_str(), label.as_str()) {
                    return Err(Error::InvalidInput(format!(
                        "ColumnTransformer: column '{}' is produced by more than one output \
                         source ({} and {}). Rename one of the transformers' output columns \
                         or drop the conflicting column from the passthrough remainder.",
                        name, prev, label
                    )));
                }
            }
        }

        let (_, mut result) = parts.remove(0);
        for (_, other) in parts {
            let cols = other.columns().to_vec();
            result = result.hstack(&cols).map_err(|e| {
                Error::Computation(format!(
                    "ColumnTransformer: failed to stack transformed columns: {}",
                    e
                ))
            })?;
        }

        Ok(result)
    }
}

impl Transform<DataFrame> for ColumnTransformer {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        self.transform_with(x, |step, x| step.transform(x))
    }

    fn transform_batch(&self, x: DataFrame) -> Result<DataFrame> {
        self.transform_with(x, |step, x| step.transform_batch(x))
    }
}

impl FeatureNamesOut for ColumnTransformer {
    /// Each child's plan for its configured columns, then any fitted remainder
    /// columns in their fit-time order.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        let remainder = self.fitted_remainder.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "ColumnTransformer has not been fitted. \
                 Call .fit(dataframe) before .feature_names_out()."
                    .into(),
            )
        })?;
        let input_columns: HashSet<&str> = input_columns.iter().map(String::as_str).collect();
        let mut names = Vec::new();
        for (t_name, transformer, columns) in &self.transformers {
            for column in columns {
                if !input_columns.contains(column.as_str()) {
                    return Err(Error::InvalidInput(format!(
                        "ColumnTransformer: transformer '{}' requests column '{}', which is \
                         not present in the input columns.",
                        t_name, column
                    )));
                }
            }
            names.extend(
                transformer
                    .feature_names_out(columns)
                    .map_err(|e| wrap_child_error(e, t_name, "feature_names_out"))?,
            );
        }
        for name in remainder {
            if !input_columns.contains(name.as_str()) {
                return Err(Error::InvalidInput(format!(
                    "ColumnTransformer: fitted remainder column '{name}' is not present \
                     in the input columns."
                )));
            }
            names.push(name.clone());
        }
        if names.is_empty() {
            return Err(Error::InvalidInput(
                "ColumnTransformer produced no output columns. \
                 Check that at least one transformer has matching input columns \
                 or use Remainder::Passthrough to keep unspecified columns."
                    .into(),
            ));
        }
        ensure_unique_names(&names, "ColumnTransformer")?;
        Ok(names)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preprocessing::feature_hasher::FeatureHasher;
    use crate::preprocessing::missing_indicator::MissingIndicator;
    use crate::preprocessing::scaler::StandardScaler;
    use crate::traits::Transform;

    fn make_test_df() -> DataFrame {
        let a = Column::from(Series::new("a".into(), &[1.0f64, 3.0, 5.0]));
        let b = Column::from(Series::new("b".into(), &[2.0f64, 4.0, 6.0]));
        let c = Column::from(Series::new("c".into(), &[10.0f64, 20.0, 30.0]));
        DataFrame::new(3, vec![a, b, c]).unwrap()
    }

    /// Test-only transformer that keeps only the first row.
    struct RowDropper;

    impl Fit<DataFrame> for RowDropper {
        type Output = ();
        fn fit(&mut self, _x: DataFrame) -> Result<()> {
            Ok(())
        }
    }

    impl Transform<DataFrame> for RowDropper {
        type Output = DataFrame;
        fn transform(&self, x: DataFrame) -> Result<DataFrame> {
            Ok(x.head(Some(1)))
        }
    }

    /// Test-only transformer that drops every column but keeps the rows.
    struct ColumnDropper;

    impl Fit<DataFrame> for ColumnDropper {
        type Output = ();
        fn fit(&mut self, _x: DataFrame) -> Result<()> {
            Ok(())
        }
    }

    impl Transform<DataFrame> for ColumnDropper {
        type Output = DataFrame;
        fn transform(&self, x: DataFrame) -> Result<DataFrame> {
            let none: Vec<&str> = Vec::new();
            x.select(none)
                .map_err(|e| Error::Computation(e.to_string()))
        }
    }

    impl FeatureNamesOut for RowDropper {
        fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
            Ok(input_columns.to_vec())
        }
    }
    impl FeatureNamesOut for ColumnDropper {
        fn feature_names_out(&self, _input_columns: &[String]) -> Result<Vec<String>> {
            Ok(Vec::new())
        }
    }

    fn names(df: &DataFrame) -> Vec<String> {
        df.get_column_names()
            .iter()
            .map(|name| name.to_string())
            .collect()
    }

    /// #232: a delegate that changes the row count is rejected by name.
    #[test]
    fn test_column_transformer_rejects_row_count_change() {
        let mut ct = ColumnTransformer::new(
            vec![("drop_rows".into(), Box::new(RowDropper), vec!["a".into()])],
            Remainder::Passthrough,
        );
        let df = make_test_df();
        ct.fit(df.clone()).unwrap();
        match ct.transform(df).unwrap_err() {
            Error::InvalidInput(msg) => {
                assert!(msg.contains("'drop_rows' returned 1 rows"), "{msg}")
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    /// #232: a zero-width delegate output contributes nothing; with nothing
    /// else to emit, transform reports that no output columns were produced.
    #[test]
    fn test_column_transformer_skips_zero_width_output() {
        let df = make_test_df();
        let mut ct = ColumnTransformer::new(
            vec![
                (
                    "drop_cols".into(),
                    Box::new(ColumnDropper),
                    vec!["a".into()],
                ),
                (
                    "scale_b".into(),
                    Box::new(StandardScaler::new()),
                    vec!["b".into()],
                ),
            ],
            Remainder::Drop,
        );
        ct.fit(df.clone()).unwrap();
        assert_eq!(names(&ct.transform(df.clone()).unwrap()), ["b"]);

        let mut ct = ColumnTransformer::new(
            vec![(
                "drop_cols".into(),
                Box::new(ColumnDropper),
                vec!["a".into()],
            )],
            Remainder::Drop,
        );
        ct.fit(df.clone()).unwrap();
        match ct.transform(df).unwrap_err() {
            Error::InvalidInput(msg) => assert!(msg.contains("no output columns"), "{msg}"),
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    /// #223: a delegate's InvalidInput stays InvalidInput, naming the
    /// transformer and phase.
    #[test]
    fn test_column_transformer_preserves_delegate_error_variant() {
        let df =
            DataFrame::new(2, vec![Column::from(Series::new("s".into(), &["x", "y"]))]).unwrap();
        let mut ct = ColumnTransformer::new(
            vec![(
                "scale".into(),
                Box::new(StandardScaler::new()),
                vec!["s".into()],
            )],
            Remainder::Drop,
        );
        match ct.fit(df).unwrap_err() {
            Error::InvalidInput(msg) => {
                assert!(
                    msg.contains("transformer 'scale' failed during fit"),
                    "{msg}"
                )
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }

        let df = make_test_df();
        let mut ct = ColumnTransformer::new(
            vec![(
                "scale".into(),
                Box::new(StandardScaler::new()),
                vec!["a".into()],
            )],
            Remainder::Drop,
        );
        ct.fit(df.clone()).unwrap();
        let mut renamed = df.select(["a"]).unwrap();
        renamed
            .with_column(Column::from(Series::new("a".into(), &["p", "q", "r"])))
            .unwrap();
        match ct.transform(renamed).unwrap_err() {
            Error::InvalidInput(msg) => assert!(
                msg.contains("transformer 'scale' failed during transform"),
                "{msg}"
            ),
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn test_column_transformer_selective() {
        let scaler = StandardScaler::new();
        let mut ct = ColumnTransformer::new(
            vec![("scale_a".into(), Box::new(scaler), vec!["a".into()])],
            Remainder::Passthrough,
        );
        let df = make_test_df();

        ct.fit(df.clone()).unwrap();
        let result = ct.transform(df).unwrap();
        assert_eq!(result.width(), 3);
    }

    #[test]
    fn test_column_transformer_remainder_keeps_fitted_names_and_order() {
        let mut ct = ColumnTransformer::new(
            vec![(
                "scale_a".into(),
                Box::new(StandardScaler::new()),
                vec!["a".into()],
            )],
            Remainder::Passthrough,
        );
        let df = make_test_df();
        ct.fit(df.clone()).unwrap();

        let mut batch = df.select(["c", "a", "b"]).unwrap();
        batch
            .with_column(Column::from(Series::new("new".into(), [7, 8, 9])))
            .unwrap();
        let incoming_names = names(&batch);
        let output = ct.transform(batch).unwrap();

        assert_eq!(names(&output), ["a", "b", "c"]);
        assert_eq!(output.column("b").unwrap(), df.column("b").unwrap());
        assert_eq!(output.column("c").unwrap(), df.column("c").unwrap());
        assert_eq!(
            ct.feature_names_out(&incoming_names).unwrap(),
            ["a", "b", "c"]
        );
    }

    #[test]
    fn test_column_transformer_remainder_rejects_missing_fit_column() {
        let mut ct = ColumnTransformer::new(
            vec![(
                "scale_a".into(),
                Box::new(StandardScaler::new()),
                vec!["a".into()],
            )],
            Remainder::Passthrough,
        );
        let df = make_test_df();
        ct.fit(df.clone()).unwrap();

        let batch = df.select(["a", "c"]).unwrap();
        let err = ct.transform(batch).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref msg) if msg.contains("\"b\" not found")),
            "{err}"
        );

        let err = ct.feature_names_out(&["a".into(), "c".into()]).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref msg) if msg.contains("'b'")),
            "{err}"
        );
    }

    #[test]
    fn test_column_transformer_remainder_updates_on_refit() {
        let mut ct = ColumnTransformer::new(vec![], Remainder::Passthrough);
        let df = make_test_df();
        ct.fit(df.clone()).unwrap();

        ct.fit(df.select(["c", "b"]).unwrap()).unwrap();

        let input_names = ["a".into(), "b".into(), "c".into()];
        assert_eq!(ct.feature_names_out(&input_names).unwrap(), ["c", "b"]);
        assert_eq!(names(&ct.transform(df).unwrap()), ["c", "b"]);
    }

    #[test]
    fn test_column_transformer_drop_remainder() {
        let scaler = StandardScaler::new();
        let mut ct = ColumnTransformer::new(
            vec![("scale_a".into(), Box::new(scaler), vec!["a".into()])],
            Remainder::Drop,
        );
        let df = make_test_df();

        ct.fit(df.clone()).unwrap();
        let result = ct.transform(df).unwrap();
        // Only the transformed "a" column is kept; b and c are dropped.
        assert_eq!(result.width(), 1);
        assert_eq!(result.height(), 3);
    }

    #[test]
    fn test_column_transformer_multiple() {
        let scaler_a = StandardScaler::new();
        let scaler_b = StandardScaler::new();
        let mut ct = ColumnTransformer::new(
            vec![
                ("scale_a".into(), Box::new(scaler_a), vec!["a".into()]),
                ("scale_b".into(), Box::new(scaler_b), vec!["b".into()]),
            ],
            Remainder::Passthrough,
        );
        let df = make_test_df();

        ct.fit(df.clone()).unwrap();
        let result = ct.transform(df).unwrap();
        // a (scaled) + b (scaled) + c (passthrough) = 3 columns.
        assert_eq!(result.width(), 3);
    }

    #[test]
    fn test_column_transformer_not_fitted() {
        let scaler = StandardScaler::new();
        let ct = ColumnTransformer::new(
            vec![("scale_a".into(), Box::new(scaler), vec!["a".into()])],
            Remainder::Passthrough,
        );
        let df = make_test_df();
        let err = ct.transform(df).unwrap_err();
        assert!(
            matches!(&err, Error::NotFitted(_)),
            "expected NotFitted, got {err:?}",
        );
        assert_eq!(
            err.to_string(),
            "not fitted: ColumnTransformer has not been fitted. \
             Call .fit(dataframe) before .transform()."
        );
    }

    #[test]
    fn test_column_transformer_failed_refit_resets_fitted() {
        let scaler = StandardScaler::new();
        let mut ct = ColumnTransformer::new(
            vec![("scale_a".into(), Box::new(scaler), vec!["a".into()])],
            Remainder::Passthrough,
        );
        let df = make_test_df();

        ct.fit(df.clone()).unwrap();
        assert!(ct.transform(df.clone()).is_ok());

        assert!(ct.fit(DataFrame::empty()).is_err());
        let err = ct.transform(df).unwrap_err();
        assert!(
            matches!(err, Error::NotFitted(_)),
            "expected NotFitted after failed refit, got {err:?}",
        );
    }

    #[test]
    fn test_column_transformer_fit_rejects_zero_row_frame() {
        // A 0-row frame reaches the transformers today and comes back as an
        // opaque `Computation` wrapper from the first step instead of a named
        // empty-input error, unlike `Pipeline::fit`.
        let mut ct = ColumnTransformer::new(
            vec![(
                "scale_a".into(),
                Box::new(StandardScaler::new()),
                vec!["a".into()],
            )],
            Remainder::Passthrough,
        );
        let err = ct.fit(make_test_df().head(Some(0))).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}",
        );
        assert!(err.to_string().contains("0 rows"), "{err}");
    }

    #[test]
    fn test_column_transformer_transform_rejects_zero_row_frame() {
        let mut ct = ColumnTransformer::new(
            vec![(
                "scale_a".into(),
                Box::new(StandardScaler::new()),
                vec!["a".into()],
            )],
            Remainder::Passthrough,
        );
        let df = make_test_df();
        ct.fit(df.clone()).unwrap();

        let err = ct.transform(df.head(Some(0))).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}",
        );
        assert!(err.to_string().contains("0 rows"), "{err}");
    }

    #[test]
    fn test_column_transformer_empty_config_errors_at_fit() {
        // Zero transformers with `Remainder::Drop` can never produce output;
        // today the failure surfaces only at transform time as "produced no
        // output columns".
        let mut ct = ColumnTransformer::new(vec![], Remainder::Drop);
        let err = ct.fit(make_test_df()).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}",
        );
        let msg = err.to_string();
        assert!(msg.contains("no transformers"), "{msg}");
    }

    #[test]
    fn test_column_transformer_output_name_collision_errors_named() {
        // Both hashers emit a column named `hashed_0` from different input
        // columns, so the fit-time duplicate-column check cannot see it; the
        // collision only appears once the transformers have run.
        let a = Column::from(Series::new("a".into(), &["x", "y", "x"]));
        let b = Column::from(Series::new("b".into(), &["p", "q", "p"]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();

        let mut ct = ColumnTransformer::new(
            vec![
                (
                    "hash_a".into(),
                    Box::new(FeatureHasher::new(&["a"], 1)),
                    vec!["a".into()],
                ),
                (
                    "hash_b".into(),
                    Box::new(FeatureHasher::new(&["b"], 1)),
                    vec!["b".into()],
                ),
            ],
            Remainder::Drop,
        );
        ct.fit(df.clone()).unwrap();

        let err = ct.transform(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}",
        );
        let msg = err.to_string();
        assert!(msg.contains("hashed_0"), "{msg}");
        assert!(msg.contains("hash_a") && msg.contains("hash_b"), "{msg}");
    }

    #[test]
    fn test_column_transformer_generated_name_collides_with_remainder() {
        // `MissingIndicator` appends `a_missing` while the input already has a
        // passthrough column of that name, so the outgoing names clash even
        // though no input column is claimed twice.
        let a = Column::from(Series::new("a".into(), &[1.0f64, 2.0, 3.0]));
        let a_missing = Column::from(Series::new("a_missing".into(), &[0.0f64, 1.0, 0.0]));
        let df = DataFrame::new(3, vec![a, a_missing]).unwrap();

        let mut ct = ColumnTransformer::new(
            vec![(
                "ind".into(),
                Box::new(MissingIndicator::new(&["a"])),
                vec!["a".into()],
            )],
            Remainder::Passthrough,
        );
        ct.fit(df.clone()).unwrap();

        let err = ct.transform(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}",
        );
        let msg = err.to_string();
        assert!(msg.contains("a_missing"), "{msg}");
        assert!(msg.contains("remainder"), "{msg}");
    }

    #[test]
    fn test_column_transformer_empty_config_with_passthrough_passes_frame_through() {
        // The counterpart to the zero-transformer rejection: with
        // `Remainder::Passthrough` nothing is claimed, so the whole frame is the
        // remainder and the configuration is valid.
        let mut ct = ColumnTransformer::new(vec![], Remainder::Passthrough);
        let df = make_test_df();
        ct.fit(df.clone()).unwrap();

        let out = ct.transform(df.clone()).unwrap();
        assert_eq!(out.width(), df.width());
        assert_eq!(out.height(), df.height());
    }

    #[test]
    fn test_column_transformer_transform_rejects_zero_column_frame() {
        // The shared row policy does not cover this: a (3, 0) frame has rows,
        // so the transformer's own column selection is what reports it.
        let mut ct = ColumnTransformer::new(
            vec![(
                "scale_a".into(),
                Box::new(StandardScaler::new()),
                vec!["a".into()],
            )],
            Remainder::Passthrough,
        );
        let df = make_test_df();
        ct.fit(df.clone()).unwrap();

        let no_cols = DataFrame::new(3, vec![]).unwrap();
        let err = ct.transform(no_cols).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}",
        );
    }

    #[test]
    fn test_column_transformer_overlapping_columns_errors_at_fit() {
        let scaler_1 = StandardScaler::new();
        let scaler_2 = StandardScaler::new();
        let mut ct = ColumnTransformer::new(
            vec![
                ("s1".into(), Box::new(scaler_1), vec!["a".into()]),
                (
                    "s2".into(),
                    Box::new(scaler_2),
                    vec!["a".into(), "b".into()],
                ),
            ],
            Remainder::Drop,
        );
        let df = make_test_df();

        let err = ct.fit(df).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains('a'));
        assert!(msg.contains("s2"));
    }
}
