//! Feature union: apply several transformers to the same input in parallel.
//!
//! [`FeatureUnion`] mirrors `sklearn.pipeline.FeatureUnion`. Every transformer
//! receives the **full** input DataFrame and their outputs are concatenated
//! horizontally, so independent feature extractors operating on the same
//! columns contribute complementary features side by side.

use crate::pipeline::{DataFrameTransformer, StepTransform, ensure_non_empty_rows};
use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{ensure_fitted, ensure_unique_names};
use crate::traits::{Error, Fit, Result, Transform};
use polars::prelude::*;
use std::collections::{HashMap, HashSet};

/// Apply multiple transformers to the same input and concatenate their outputs.
///
/// Unlike [`ColumnTransformer`](crate::pipeline::ColumnTransformer), which
/// partitions the columns among transformers, `FeatureUnion` hands the whole
/// input to each transformer and stacks the resulting columns horizontally.
///
/// Duplicate output column names are rejected: [`Transform::transform`] fails
/// before stacking, naming the two transformers that produced the same column.
/// Every transformer output must keep the input row count.
///
/// Note that most transformers in this crate preserve their input column names,
/// so two transformers that both receive the full frame will collide on those
/// names. Pair the union with transformers that emit distinct columns — for
/// example a [`ColumnTransformer`](crate::pipeline::ColumnTransformer) that
/// drops the remainder.
///
/// # Inversion
///
/// `FeatureUnion` does not implement
/// [`InverseTransform`](crate::traits::InverseTransform). The transformers are
/// stored as `Box<dyn DataFrameTransformer>`, which carries no inverse method,
/// so the union cannot reverse even an invertible set of them, and the
/// horizontal concatenation has no single input domain to map back to. See the
/// [module docs](crate::pipeline#inversion) for applying the per-step inverses
/// by hand.
///
/// # Validation
///
/// `fit` rejects a frame with 0 rows or 0 columns with
/// [`Error::InvalidInput`], matching `ColumnTransformer`, and `transform`
/// rejects a frame with 0 rows the same way. A successful fit freezes the input
/// column names; `transform` and `feature_names_out` reject missing, unexpected,
/// or reordered columns. Each transformer output must keep the input height.
///
/// # Example
///
/// ```rust
/// use featrs::pipeline::feature_union::FeatureUnion;
/// use featrs::pipeline::ColumnTransformer;
/// use featrs::pipeline::column_transformer::Remainder;
/// use featrs::preprocessing::scaler::StandardScaler;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let a = Column::from(Series::new("a".into(), &[1.0_f64, 2.0, 3.0]));
/// let b = Column::from(Series::new("b".into(), &[4.0_f64, 5.0, 6.0]));
/// let df = DataFrame::new(3, vec![a, b])?;
///
/// let mut union = FeatureUnion::new(vec![
///     (
///         "scaled_a".into(),
///         Box::new(ColumnTransformer::new(
///             vec![("s".into(), Box::new(StandardScaler::new()), vec!["a".into()])],
///             Remainder::Drop,
///         )),
///     ),
///     (
///         "scaled_b".into(),
///         Box::new(ColumnTransformer::new(
///             vec![("s".into(), Box::new(StandardScaler::new()), vec!["b".into()])],
///             Remainder::Drop,
///         )),
///     ),
/// ])?;
/// union.fit(df.clone())?;
/// let out = union.transform(df)?;
/// assert_eq!(out.width(), 2);
/// assert_eq!(out.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct FeatureUnion {
    transformers: Vec<(String, Box<dyn DataFrameTransformer>)>,
    fitted: bool,
    fitted_columns: Vec<String>,
}

impl FeatureUnion {
    /// Create a new feature union from `(name, transformer)` pairs.
    ///
    /// The names are used in error messages. Returns [`Error::InvalidInput`]
    /// if `transformers` is empty.
    pub fn new(transformers: Vec<(String, Box<dyn DataFrameTransformer>)>) -> Result<Self> {
        if transformers.is_empty() {
            return Err(Error::InvalidInput(
                "FeatureUnion::new: at least one transformer is required. \
                 Provide a non-empty Vec of (name, transformer) pairs."
                    .into(),
            ));
        }
        Ok(Self {
            transformers,
            fitted: false,
            fitted_columns: Vec::new(),
        })
    }

    /// Returns a reference to the union's transformers.
    pub fn transformers(&self) -> &[(String, Box<dyn DataFrameTransformer>)] {
        &self.transformers
    }

    /// Number of transformers in the union.
    ///
    /// This counts the configured sub-transformers, not the columns they
    /// produce.
    pub fn n_components(&self) -> usize {
        self.transformers.len()
    }

    fn validate_input_columns(&self, input_columns: &[String], phase: &str) -> Result<()> {
        let expected: HashSet<&str> = self.fitted_columns.iter().map(String::as_str).collect();
        let mut actual = HashSet::new();

        if let Some(name) = input_columns
            .iter()
            .find(|name| !actual.insert(name.as_str()))
        {
            return Err(Error::InvalidInput(format!(
                "FeatureUnion.{phase}: duplicate column '{name}' in the input."
            )));
        }

        if let Some(name) = self
            .fitted_columns
            .iter()
            .find(|name| !actual.contains(name.as_str()))
        {
            return Err(Error::InvalidInput(format!(
                "FeatureUnion.{phase}: fitted column '{name}' is missing from the input."
            )));
        }
        if let Some(name) = input_columns
            .iter()
            .find(|name| !expected.contains(name.as_str()))
        {
            return Err(Error::InvalidInput(format!(
                "FeatureUnion.{phase}: unexpected column '{name}'. The input schema was frozen at fit time."
            )));
        }
        // The sets match and the input has no duplicates, so both lists have
        // the same length and zip covers every position. The comparison finds
        // the first column whose order differs from the fitted layout.
        if let Some((position, (actual_name, fitted_name))) = input_columns
            .iter()
            .zip(&self.fitted_columns)
            .enumerate()
            .find(|(_, (actual_name, fitted_name))| actual_name != fitted_name)
        {
            return Err(Error::InvalidInput(format!(
                "FeatureUnion.{phase}: column order differs from the fitted order. \
                 Position {position} is '{actual_name}' but was '{fitted_name}' at fit time."
            )));
        }
        Ok(())
    }
}

impl Default for FeatureUnion {
    /// Create an empty union with no transformers.
    ///
    /// [`Fit::fit`] returns [`Error::InvalidInput`] for an empty union.
    /// The union remains unfitted, so [`Transform::transform`] returns
    /// [`Error::NotFitted`]. Prefer [`FeatureUnion::new`], which rejects
    /// the empty case up front.
    fn default() -> Self {
        Self {
            transformers: Vec::new(),
            fitted: false,
            fitted_columns: Vec::new(),
        }
    }
}

fn wrap_error(e: Error, name: &str, phase: &str) -> Error {
    let msg = format!(
        "FeatureUnion: transformer '{}' failed during {}: {}",
        name, phase, e
    );
    match e {
        Error::NotFitted(_) => Error::NotFitted(msg),
        Error::InvalidInput(_) => Error::InvalidInput(msg),
        Error::Computation(_) => Error::Computation(msg),
    }
}

impl Fit<DataFrame> for FeatureUnion {
    type Output = ();

    /// Fit every transformer on the full input DataFrame.
    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Reset up front: a failed re-fit must not leave stale state behind.
        self.fitted = false;
        self.fitted_columns.clear();

        if self.transformers.is_empty() {
            return Err(Error::InvalidInput(
                "FeatureUnion.fit: the union has no transformers. \
                 Construct it with FeatureUnion::new and at least one transformer."
                    .into(),
            ));
        }
        // Row count first: `DataFrame::empty()` is 0x0, and a 0-row frame
        // built with an empty column list is (0, 0) too, so the width check
        // below cannot distinguish them.
        ensure_non_empty_rows(&x, "FeatureUnion.fit")?;
        if x.width() == 0 {
            return Err(Error::InvalidInput(
                "FeatureUnion.fit received a DataFrame with 0 columns.".into(),
            ));
        }

        for (name, transformer) in self.transformers.iter_mut() {
            transformer
                .fit(x.clone())
                .map_err(|e| wrap_error(e, name, "fit"))?;
        }
        self.fitted_columns = x
            .get_column_names()
            .iter()
            .map(|name| name.to_string())
            .collect();
        self.fitted = true;
        Ok(())
    }
}

impl FeatureUnion {
    /// Run every transformer through `run` and stack the outputs.
    fn transform_with(&self, x: DataFrame, run: StepTransform) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "FeatureUnion has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            ));
        }
        ensure_non_empty_rows(&x, "FeatureUnion.transform")?;
        let input_columns = x
            .get_column_names()
            .iter()
            .map(|name| name.to_string())
            .collect::<Vec<_>>();
        self.validate_input_columns(&input_columns, "transform")?;

        let mut parts: Vec<(&str, DataFrame)> = Vec::with_capacity(self.transformers.len());

        for (name, transformer) in &self.transformers {
            let out =
                run(&**transformer, x.clone()).map_err(|e| wrap_error(e, name, "transform"))?;
            // Check the row count first: a transformer that drops every column
            // still has to preserve the input height, and a zero-width frame
            // must not be able to skip the check.
            if out.height() != x.height() {
                return Err(Error::InvalidInput(format!(
                    "FeatureUnion: transformer '{}' returned {} rows but the input has {} rows.",
                    name,
                    out.height(),
                    x.height()
                )));
            }
            if out.width() == 0 {
                // A transformer that drops every column contributes nothing.
                continue;
            }
            parts.push((name.as_str(), out));
        }

        if parts.is_empty() {
            return Err(Error::InvalidInput(
                "FeatureUnion produced no output columns. \
                 At least one transformer must return at least one column."
                    .into(),
            ));
        }

        // Detect duplicate output names before stacking: hstack would fail with
        // an opaque error, and the useful information is which transformers clash.
        let mut seen: HashMap<&str, &str> = HashMap::new();
        for (owner, part) in &parts {
            for col in part.get_column_names() {
                if let Some(prev) = seen.insert(col.as_str(), owner) {
                    return Err(Error::InvalidInput(format!(
                        "FeatureUnion: transformers '{}' and '{}' both produce a column \
                         named '{}'. Rename one of the outputs.",
                        prev, owner, col
                    )));
                }
            }
        }

        let mut result = parts.remove(0).1;
        for (_, other) in &parts {
            result = result.hstack(other.columns()).map_err(|e| {
                Error::Computation(format!(
                    "FeatureUnion: failed to stack transformer outputs: {}",
                    e
                ))
            })?;
        }
        Ok(result)
    }
}

impl Transform<DataFrame> for FeatureUnion {
    type Output = DataFrame;

    /// Transform the input with every transformer and stack the outputs.
    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        self.transform_with(x, |step, x| step.transform(x))
    }

    fn transform_batch(&self, x: DataFrame) -> Result<DataFrame> {
        self.transform_with(x, |step, x| step.transform_batch(x))
    }
}

impl FeatureNamesOut for FeatureUnion {
    /// Concatenate every child's output plan for the full input, in order.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "FeatureUnion")?;
        self.validate_input_columns(input_columns, "feature_names_out")?;
        let mut names = Vec::new();
        for (name, transformer) in &self.transformers {
            let part = transformer
                .feature_names_out(input_columns)
                .map_err(|e| wrap_error(e, name, "feature_names_out"))?;
            names.extend(part);
        }
        if names.is_empty() {
            return Err(Error::InvalidInput(
                "FeatureUnion produced no output columns. \
                 At least one transformer must return at least one column."
                    .into(),
            ));
        }
        ensure_unique_names(&names, "FeatureUnion")?;
        Ok(names)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::ColumnTransformer;
    use crate::pipeline::column_transformer::Remainder;
    use crate::preprocessing::binarizer::Binarizer;
    use crate::preprocessing::scaler::StandardScaler;

    /// These test-only transformers have no output plan of their own; their
    /// identity plan is enough for the pipeline validation tests.
    macro_rules! identity_feature_names {
        ($($t:ty),* $(,)?) => {
            $(impl crate::traits::FeatureNamesOut for $t {
                fn feature_names_out(
                    &self,
                    input_columns: &[String],
                ) -> crate::traits::Result<Vec<String>> {
                    Ok(input_columns.to_vec())
                }
            })*
        };
    }
    identity_feature_names!(RowDropper);
    impl crate::traits::FeatureNamesOut for ColumnDropper {
        fn feature_names_out(
            &self,
            _input_columns: &[String],
        ) -> crate::traits::Result<Vec<String>> {
            Ok(Vec::new())
        }
    }
    impl crate::traits::FeatureNamesOut for EmptyFrameDropper {
        fn feature_names_out(
            &self,
            _input_columns: &[String],
        ) -> crate::traits::Result<Vec<String>> {
            Ok(Vec::new())
        }
    }

    /// Test-only transformer that keeps only the first row, so the row-count
    /// validation can be exercised.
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

    /// Test-only transformer that drops every column but keeps the row count.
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

    /// Test-only transformer that returns a completely empty frame, dropping
    /// every column AND every row.
    struct EmptyFrameDropper;

    impl Fit<DataFrame> for EmptyFrameDropper {
        type Output = ();
        fn fit(&mut self, _x: DataFrame) -> Result<()> {
            Ok(())
        }
    }

    impl Transform<DataFrame> for EmptyFrameDropper {
        type Output = DataFrame;
        fn transform(&self, _x: DataFrame) -> Result<DataFrame> {
            Ok(DataFrame::empty())
        }
    }

    fn make_test_df() -> DataFrame {
        let a = Column::from(Series::new("a".into(), &[1.0f64, 3.0, 5.0]));
        let b = Column::from(Series::new("b".into(), &[2.0f64, 4.0, 6.0]));
        DataFrame::new(3, vec![a, b]).unwrap()
    }

    #[test]
    fn test_feature_union_complementary_outputs() {
        // Each column transformer drops the remainder, so the two branches emit
        // disjoint columns (scaling "a" vs binarizing "b") — the classic
        // FeatureUnion use case.
        let mut union = FeatureUnion::new(vec![
            (
                "scale_a".into(),
                Box::new(ColumnTransformer::new(
                    vec![(
                        "s".into(),
                        Box::new(StandardScaler::new()),
                        vec!["a".into()],
                    )],
                    Remainder::Drop,
                )),
            ),
            (
                "binarize_b".into(),
                Box::new(ColumnTransformer::new(
                    vec![("b".into(), Box::new(Binarizer::new(2.0)), vec!["b".into()])],
                    Remainder::Drop,
                )),
            ),
        ])
        .unwrap();
        let df = make_test_df();

        union.fit(df.clone()).unwrap();
        let result = union.transform(df).unwrap();

        assert_eq!(result.width(), 2);
        assert_eq!(result.height(), 3);
        assert_eq!(result.get_column_names(), &["a", "b"]);
        assert_eq!(union.n_components(), 2);
        assert_eq!(union.transformers().len(), 2);
    }

    #[test]
    fn test_feature_union_single_transformer_matches_output() {
        let mut scaler = StandardScaler::new();
        let df = make_test_df();
        scaler.fit(df.clone()).unwrap();
        let expected = scaler.transform(df.clone()).unwrap();

        let mut union =
            FeatureUnion::new(vec![("scale".into(), Box::new(StandardScaler::new()))]).unwrap();
        union.fit(df.clone()).unwrap();
        let result = union.transform(df).unwrap();

        assert_eq!(result.get_column_names(), expected.get_column_names());
        assert_eq!(result.height(), expected.height());
        assert_eq!(
            result.column("a").unwrap().f64().unwrap().get(1),
            expected.column("a").unwrap().f64().unwrap().get(1)
        );
    }

    #[test]
    fn test_feature_union_transform_rejects_input_schema_drift() {
        let mut union =
            FeatureUnion::new(vec![("scale".into(), Box::new(StandardScaler::new()))]).unwrap();
        let df = make_test_df();
        union.fit(df.clone()).unwrap();

        let mut extra = df.clone();
        extra
            .with_column(Column::from(Series::new(
                "c".into(),
                &[10.0_f64, 20.0, 30.0],
            )))
            .unwrap();
        let error = union.transform(extra).unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)));
        assert!(
            error.to_string().contains("unexpected column 'c'"),
            "got {error}"
        );

        let missing = df.select(["a"]).unwrap();
        let error = union.transform(missing).unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)));
        assert!(
            error.to_string().contains("fitted column 'b' is missing"),
            "got {error}"
        );
    }

    #[test]
    fn test_feature_union_feature_names_reject_input_schema_drift() {
        let mut union =
            FeatureUnion::new(vec![("scale".into(), Box::new(StandardScaler::new()))]).unwrap();
        union.fit(make_test_df()).unwrap();

        let error = union
            .feature_names_out(&["a".into(), "b".into(), "c".into()])
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)));
        assert!(
            error.to_string().contains("unexpected column 'c'"),
            "got {error}"
        );

        let error = union.feature_names_out(&["a".into()]).unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)));
        assert!(
            error.to_string().contains("fitted column 'b' is missing"),
            "got {error}"
        );
    }

    #[test]
    fn test_feature_union_duplicate_output_columns_error() {
        let mut union = FeatureUnion::new(vec![
            ("scale".into(), Box::new(StandardScaler::new())),
            ("binarize".into(), Box::new(Binarizer::new(2.0))),
        ])
        .unwrap();
        let df = make_test_df();

        union.fit(df.clone()).unwrap();
        let err = union.transform(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}",
        );
        let msg = err.to_string();
        assert!(
            msg.contains("'scale'"),
            "message should name the transformers: {msg}"
        );
        assert!(
            msg.contains("'binarize'"),
            "message should name the transformers: {msg}"
        );
        assert!(msg.contains("'a'"), "message should name the column: {msg}");
    }

    #[test]
    fn test_feature_union_empty_transformers_error_at_new() {
        let result = FeatureUnion::new(vec![]);
        assert!(
            result.is_err(),
            "FeatureUnion::new must reject an empty transformer list"
        );
        assert!(matches!(result, Err(Error::InvalidInput(_))));
    }

    #[test]
    fn test_feature_union_default_is_empty_and_unusable() {
        let mut union = FeatureUnion::default();
        assert_eq!(union.n_components(), 0);

        let df = make_test_df();
        assert!(matches!(union.fit(df.clone()), Err(Error::InvalidInput(_))));

        // A transform on an unfitted union reports NotFitted, never a panic.
        let err = union.transform(df).unwrap_err();
        assert!(
            matches!(err, Error::NotFitted(_)),
            "expected NotFitted, got {err:?}",
        );
    }

    #[test]
    fn test_feature_union_not_fitted() {
        let union =
            FeatureUnion::new(vec![("scale".into(), Box::new(StandardScaler::new()))]).unwrap();
        let df = make_test_df();
        let err = union.transform(df).unwrap_err();
        assert!(
            matches!(err, Error::NotFitted(_)),
            "expected NotFitted, got {err:?}",
        );
        assert_eq!(
            err.to_string(),
            "not fitted: FeatureUnion has not been fitted. \
             Call .fit(dataframe) before .transform()."
        );
    }

    #[test]
    fn test_feature_union_empty_input_error() {
        // ColumnDropper::fit accepts any frame, so only the union's row guard
        // can reject this input.
        let mut union = FeatureUnion::new(vec![("drop".into(), Box::new(ColumnDropper))]).unwrap();
        let err = union.fit(DataFrame::empty()).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}",
        );
        match err {
            Error::InvalidInput(msg) => assert!(
                msg.starts_with("FeatureUnion.fit received a DataFrame with 0 rows"),
                "got {msg}"
            ),
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn test_feature_union_transform_rejects_zero_row_frame() {
        let mut union = FeatureUnion::new(vec![(
            "scale".into(),
            Box::new(StandardScaler::new()) as Box<dyn DataFrameTransformer>,
        )])
        .unwrap();
        let df = make_test_df();
        union.fit(df.clone()).unwrap();
        let err = union.transform(df.head(Some(0))).unwrap_err();
        match err {
            Error::InvalidInput(msg) => assert!(
                msg.starts_with("FeatureUnion.transform received a DataFrame with 0 rows"),
                "got {msg}"
            ),
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn test_feature_union_fit_rejects_zero_column_frame() {
        // ColumnDropper::fit accepts any frame, so only the union's width
        // guard can reject this input.
        let mut union = FeatureUnion::new(vec![("drop".into(), Box::new(ColumnDropper))]).unwrap();
        let zero_col = DataFrame::new(3, vec![]).unwrap();
        let err = union.fit(zero_col).unwrap_err();
        match err {
            Error::InvalidInput(msg) => assert!(
                msg.starts_with("FeatureUnion.fit received a DataFrame with 0 columns"),
                "got {msg}"
            ),
            other => panic!("expected InvalidInput, got {other:?}"),
        }
        assert!(matches!(
            union.transform(make_test_df()),
            Err(Error::NotFitted(_))
        ));
    }

    #[test]
    fn test_feature_union_failed_refit_resets_fitted() {
        let mut union =
            FeatureUnion::new(vec![("scale".into(), Box::new(StandardScaler::new()))]).unwrap();
        let df = make_test_df();

        union.fit(df.clone()).unwrap();
        assert!(union.transform(df.clone()).is_ok());

        assert!(union.fit(DataFrame::empty()).is_err());
        let err = union.transform(df).unwrap_err();
        assert!(
            matches!(err, Error::NotFitted(_)),
            "expected NotFitted after failed refit, got {err:?}",
        );
    }

    #[test]
    fn test_feature_union_row_count_mismatch_error() {
        let mut union = FeatureUnion::new(vec![
            ("scale".into(), Box::new(StandardScaler::new())),
            ("drop_rows".into(), Box::new(RowDropper)),
        ])
        .unwrap();
        let df = make_test_df();

        union.fit(df.clone()).unwrap();
        let err = union.transform(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}",
        );
        assert!(err.to_string().contains("'drop_rows'"));
    }

    #[test]
    fn test_feature_union_all_transformers_drop_columns_error() {
        let mut union = FeatureUnion::new(vec![("drop".into(), Box::new(ColumnDropper))]).unwrap();
        let df = make_test_df();

        union.fit(df.clone()).unwrap();
        let err = union.transform(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}",
        );
        assert!(err.to_string().contains("produced no output columns"));
    }

    #[test]
    fn test_feature_union_column_dropper_alongside_others_is_skipped() {
        let mut union = FeatureUnion::new(vec![
            ("drop".into(), Box::new(ColumnDropper)),
            ("binarize".into(), Box::new(Binarizer::new(2.0))),
        ])
        .unwrap();
        let df = make_test_df();

        union.fit(df.clone()).unwrap();
        let result = union.transform(df).unwrap();
        assert_eq!(result.width(), 2);
        assert_eq!(result.height(), 3);
    }

    #[test]
    fn test_feature_union_empty_width_output_still_checks_row_count() {
        // Regression guard: a transformer that drops every column must not be
        // able to skip the row-count check by returning a 0x0 frame.
        let mut union = FeatureUnion::new(vec![
            ("scale".into(), Box::new(StandardScaler::new())),
            ("empty".into(), Box::new(EmptyFrameDropper)),
        ])
        .unwrap();
        let df = make_test_df();

        union.fit(df.clone()).unwrap();
        let err = union.transform(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}",
        );
        assert!(err.to_string().contains("'empty'"), "got {err}");
    }

    #[test]
    fn test_feature_union_skips_empty_vocabulary_vectorizer() {
        // An empty vocabulary keeps the input height, so the union takes the
        // zero-width skip path instead of reporting a row-count mismatch.
        use crate::preprocessing::text::count_vectorizer::CountVectorizer;
        let df = DataFrame::new(
            3,
            vec![Column::from(Series::new("text".into(), &["", "  ", "the"]))],
        )
        .unwrap();
        let vectorizer = CountVectorizer::new()
            .column("text")
            .stop_words(vec!["the".to_string()]);
        let mut union = FeatureUnion::new(vec![("vec".into(), Box::new(vectorizer))]).unwrap();

        union.fit(df.clone()).unwrap();
        let err = union.transform(df).unwrap_err();
        assert!(
            err.to_string().contains("produced no output columns"),
            "got {err}"
        );
    }

    #[test]
    fn test_feature_union_fit_error_names_transformer() {
        // StandardScaler rejects a frame without Float64 columns.
        let int_col = Column::from(Series::new("x".into(), &[1_i64, 2, 3]));
        let df_no_f64 = DataFrame::new(3, vec![int_col]).unwrap();
        let mut union =
            FeatureUnion::new(vec![("scale".into(), Box::new(StandardScaler::new()))]).unwrap();

        let err = union.fit(df_no_f64).unwrap_err();
        assert!(err.to_string().contains("'scale'"), "got {err}");
        assert!(matches!(err, Error::InvalidInput(_)));
    }
}
