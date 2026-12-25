//! Missing values: `SimpleImputer`, `AutoImputer`, `MissingIndicator`.

use featrs::preprocessing::auto_imputer::{ImputationStrategy, NullColumnBehavior};
use featrs::{AutoImputer as RsAutoImputer, Strategy};
use pyo3::prelude::*;

use crate::errors::invalid_param;
use crate::native::native_transformer;
use crate::params::{choice, strs};

/// Parse a `SimpleImputer` strategy; `fill_value` is used by `"constant"`
/// only (default `0.0`, as in scikit-learn).
fn strategy(name: &str, fill_value: Option<f64>) -> PyResult<Strategy> {
    let parsed = choice(
        "strategy",
        name,
        &[
            ("mean", Strategy::Mean),
            ("median", Strategy::Median),
            ("most_frequent", Strategy::MostFrequent),
            ("constant", Strategy::Constant(0.0)),
        ],
    )?;
    match (parsed, fill_value) {
        (Strategy::Constant(_), Some(v)) if v.is_nan() => Err(invalid_param(
            "fill_value must not be NaN: it would leave every gap missing",
        )),
        (Strategy::Constant(_), Some(v)) => Ok(Strategy::Constant(v)),
        (s, _) => Ok(s),
    }
}

native_transformer! {
    /// Native `featrs::SimpleImputer`.
    class SimpleImputer(featrs::SimpleImputer) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (strategy = "mean", fill_value = None))]
        fn new(strategy: &str, fill_value: Option<f64>) -> PyResult<featrs::SimpleImputer> {
            Ok(featrs::SimpleImputer::new(self::strategy(strategy, fill_value)?))
        }

        /// `(column, fill value)` pairs, or `None` before fit.
        fn statistics(&self, py: Python<'_>) -> PyResult<Option<Vec<(String, f64)>>> {
            crate::native::with(py, &self.inner, |t| {
                t.statistics()
                    .map(|v| v.into_iter().map(|(n, x)| (n.to_owned(), x)).collect())
            })
        }
    }
}

/// Python spelling of an imputation decision.
fn imputation_name(s: ImputationStrategy) -> &'static str {
    match s {
        ImputationStrategy::Mean => "mean",
        ImputationStrategy::Median => "median",
        ImputationStrategy::MostFrequent => "most_frequent",
        ImputationStrategy::Constant(_) => "constant",
        ImputationStrategy::Skipped => "skipped",
        ImputationStrategy::Dropped => "dropped",
    }
}

native_transformer! {
    /// Native `featrs::AutoImputer`.
    class AutoImputer(RsAutoImputer) {
        kind: unsupervised,
        inverse: no,
        // Holds trait objects (the chosen delegates): never serializable.
        serde: no,
        #[pyo3(signature = (
            strategy = None,
            fill_value = None,
            high_null_threshold = 0.5,
            skew_threshold = Some(1.0),
            null_column_behavior = "drop",
        ))]
        fn new(
            strategy: Option<&str>,
            fill_value: Option<f64>,
            high_null_threshold: f64,
            skew_threshold: Option<f64>,
            null_column_behavior: &str,
        ) -> PyResult<RsAutoImputer> {
            if high_null_threshold.is_nan() || high_null_threshold < 0.0 {
                return Err(invalid_param(format!(
                    "high_null_threshold must be nonnegative, got {high_null_threshold}"
                )));
            }
            let skew = match skew_threshold {
                // NaN disables the skew heuristic in featrs: always the mean.
                None => f64::NAN,
                Some(s) if s.is_finite() && s >= 0.0 => s,
                Some(s) => {
                    return Err(invalid_param(format!(
                        "skew_threshold must be finite and nonnegative, or None, got {s}"
                    )));
                }
            };
            let behavior = choice(
                "null_column_behavior",
                null_column_behavior,
                &[
                    ("drop", NullColumnBehavior::Drop),
                    ("error", NullColumnBehavior::Error),
                    ("fill", NullColumnBehavior::Fill),
                ],
            )?;
            let mut t = RsAutoImputer::new()
                .high_null_threshold(high_null_threshold)
                .skew_threshold(skew)
                .null_column_behavior(behavior);
            if let Some(name) = strategy {
                t = t.force_strategy(self::strategy(name, fill_value)?);
            }
            Ok(t)
        }

        /// Name of the strategy(s) chosen during fit, e.g. `"Mean+Median"`,
        /// or `None`.
        fn chosen_name(&self, py: Python<'_>) -> PyResult<Option<String>> {
            crate::native::with(py, &self.inner, |t| t.chosen_name().map(str::to_owned))
        }

        /// `(column, strategy)` pairs for every column that needed a
        /// decision, or `None` before fit.
        fn column_types(&self, py: Python<'_>) -> PyResult<Option<Vec<(String, String)>>> {
            crate::native::with(py, &self.inner, |t| {
                t.column_types().map(|types| {
                    types
                        .iter()
                        .map(|(c, s)| (c.clone(), imputation_name(*s).to_owned()))
                        .collect()
                })
            })
        }
    }
}

native_transformer! {
    /// Native `featrs::MissingIndicator`.
    class MissingIndicator(featrs::MissingIndicator) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (columns = None))]
        fn new(columns: Option<Vec<String>>) -> PyResult<featrs::MissingIndicator> {
            match columns {
                None => Ok(featrs::MissingIndicator::all()),
                Some(cols) if cols.is_empty() => Err(invalid_param(
                    "columns must name at least one column, or be None to mark every column",
                )),
                Some(cols) => Ok(featrs::MissingIndicator::new(&strs(&cols))),
            }
        }

        /// The columns that get an indicator, in output order, or `None` before fit.
        fn columns(&self, py: Python<'_>) -> PyResult<Option<Vec<String>>> {
            crate::native::with(py, &self.inner, |t| t.columns().map(<[String]>::to_vec))
        }
    }
}

/// Register this module's classes.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SimpleImputer>()?;
    m.add_class::<AutoImputer>()?;
    m.add_class::<MissingIndicator>()?;
    Ok(())
}
