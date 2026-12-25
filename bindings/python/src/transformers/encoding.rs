//! Categorical encoders and string preparation: `OneHotEncoder`,
//! `LabelEncoder`, `OrdinalEncoder`, `CountEncoder`, `FrequencyEncoder`,
//! `BinaryEncoder`, `TargetEncoder`, `LeaveOneOutEncoder`, `FeatureHasher`,
//! `RareCategoryGrouper` and `StringCleaner`.

use featrs::traits::Fit;
use featrs::{HandleUnknown, Threshold};
use polars::prelude::{Column, DataFrame, NamedFrom, Series};
use pyo3::prelude::*;
use pyo3_polars::PyDataFrame;

use crate::errors::{CallError, invalid_param};
use crate::native::native_transformer;
use crate::params::{choice, finite, strs};

const HANDLE_UNKNOWN: &[(&str, HandleUnknown)] = &[
    ("error", HandleUnknown::Error),
    ("ignore", HandleUnknown::Ignore),
];

fn handle_unknown(value: &str) -> PyResult<HandleUnknown> {
    choice("handle_unknown", value, HANDLE_UNKNOWN)
}

/// Require a finite, non-negative smoothing strength.
fn smoothing(param: &str, value: f64) -> PyResult<f64> {
    let value = finite(param, value)?;
    if value < 0.0 {
        return Err(invalid_param(format!("{param} must be >= 0, got {value}")));
    }
    Ok(value)
}

/// Require a cell budget of at least one cell.
fn output_cells(value: usize) -> PyResult<usize> {
    if value == 0 {
        return Err(invalid_param("max_output_cells must be >= 1, got 0"));
    }
    Ok(value)
}

/// A one-row frame with a single `String` column named `x`, used to run the
/// regex validation that featrs performs at fit time while still building the
/// native object.
pub(crate) fn probe_frame() -> PyResult<DataFrame> {
    let column = Column::from(Series::new("x".into(), &["probe"]));
    DataFrame::new(1, vec![column]).map_err(|e| invalid_param(e.to_string()))
}

/// The message of a featrs error, without the variant's `Display` prefix.
pub(crate) fn message(error: featrs::Error) -> String {
    match error {
        featrs::Error::InvalidInput(m)
        | featrs::Error::NotFitted(m)
        | featrs::Error::Computation(m) => m,
    }
}

/// `(column, categories)` pairs of a fitted encoder.
type Categories = Vec<(String, Vec<String>)>;

/// Own the strings of the pairs, for the fitted-attribute getters.
fn owned(pairs: Option<Vec<(&str, Vec<&str>)>>) -> Option<Categories> {
    pairs.map(|v| {
        v.into_iter()
            .map(|(n, cats)| (n.to_owned(), strings(&cats)))
            .collect()
    })
}

fn strings(values: &[&str]) -> Vec<String> {
    values.iter().map(|s| (*s).to_owned()).collect()
}

native_transformer! {
    /// Native `featrs::OneHotEncoder`.
    class OneHotEncoder(featrs::OneHotEncoder) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (handle_unknown = "error".to_owned(), drop_first = false, max_output_cells = None))]
        fn new(
            handle_unknown: String,
            drop_first: bool,
            max_output_cells: Option<usize>,
        ) -> PyResult<featrs::OneHotEncoder> {
            let mut enc = featrs::OneHotEncoder::new()
                .drop_first(drop_first)
                .handle_unknown(self::handle_unknown(&handle_unknown)?);
            if let Some(n) = max_output_cells {
                enc = enc.max_output_cells(output_cells(n)?);
            }
            Ok(enc)
        }

        /// `(column, categories)` pairs, or `None` before fit.
        fn categories(&self, py: Python<'_>) -> PyResult<Option<Categories>> {
            crate::native::with(py, &self.inner, |t| owned(t.categories()))
        }
    }
}

native_transformer! {
    /// Native `featrs::LabelEncoder`.
    class LabelEncoder(featrs::LabelEncoder) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (handle_unknown = "error".to_owned()))]
        fn new(handle_unknown: String) -> PyResult<featrs::LabelEncoder> {
            Ok(featrs::LabelEncoder::new().handle_unknown(self::handle_unknown(&handle_unknown)?))
        }

        /// The classes in code order, or `None` before fit.
        fn classes(&self, py: Python<'_>) -> PyResult<Option<Vec<String>>> {
            crate::native::with(py, &self.inner, |t| t.classes().map(<[String]>::to_vec))
        }
    }
}

native_transformer! {
    /// Native `featrs::OrdinalEncoder`.
    class OrdinalEncoder(featrs::OrdinalEncoder) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (handle_unknown = "error".to_owned()))]
        fn new(handle_unknown: String) -> PyResult<featrs::OrdinalEncoder> {
            Ok(featrs::OrdinalEncoder::new().handle_unknown(self::handle_unknown(&handle_unknown)?))
        }

        /// `(column, categories)` pairs, or `None` before fit.
        fn categories(&self, py: Python<'_>) -> PyResult<Option<Categories>> {
            crate::native::with(py, &self.inner, |t| owned(t.categories()))
        }
    }
}

native_transformer! {
    /// Native `featrs::CountEncoder`.
    class CountEncoder(featrs::CountEncoder) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = ())]
        fn new() -> PyResult<featrs::CountEncoder> {
            Ok(featrs::CountEncoder::new())
        }
    }
}

native_transformer! {
    /// Native `featrs::FrequencyEncoder`.
    class FrequencyEncoder(featrs::FrequencyEncoder) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = ())]
        fn new() -> PyResult<featrs::FrequencyEncoder> {
            Ok(featrs::FrequencyEncoder::new())
        }
    }
}

native_transformer! {
    /// Native `featrs::BinaryEncoder`.
    class BinaryEncoder(featrs::BinaryEncoder) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = ())]
        fn new() -> PyResult<featrs::BinaryEncoder> {
            Ok(featrs::BinaryEncoder::new())
        }
    }
}

native_transformer! {
    /// Native `featrs::TargetEncoder`.
    class TargetEncoder(featrs::TargetEncoder) {
        kind: supervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (smooth = 1.0))]
        fn new(smooth: f64) -> PyResult<featrs::TargetEncoder> {
            Ok(featrs::TargetEncoder::new().alpha(smoothing("smooth", smooth)?))
        }
    }
}

native_transformer! {
    /// Native `featrs::LeaveOneOutEncoder`.
    class LeaveOneOutEncoder(featrs::LeaveOneOutEncoder) {
        kind: supervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (alpha = 0.0))]
        fn new(alpha: f64) -> PyResult<featrs::LeaveOneOutEncoder> {
            Ok(featrs::LeaveOneOutEncoder::new().alpha(smoothing("alpha", alpha)?))
        }

        /// Encode new data with the full-sample per-category means.
        fn transform_unseen(&self, py: Python<'_>, x: PyDataFrame) -> PyResult<PyDataFrame> {
            let out = crate::native::with(py, &self.inner, move |t| t.transform_unseen(x.0))?;
            out.map(PyDataFrame)
                .map_err(|e| CallError::from(e).into_pyerr(py))
        }
    }
}

native_transformer! {
    /// Native `featrs::FeatureHasher`.
    class FeatureHasher(featrs::FeatureHasher) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (columns, n_features = 1024, field_aware = false, max_output_cells = None))]
        fn new(
            columns: Vec<String>,
            n_features: usize,
            field_aware: bool,
            max_output_cells: Option<usize>,
        ) -> PyResult<featrs::FeatureHasher> {
            if n_features == 0 {
                return Err(invalid_param("n_features must be >= 1, got 0"));
            }
            let mut hasher =
                featrs::FeatureHasher::new(&strs(&columns), n_features).field_aware(field_aware);
            if let Some(n) = max_output_cells {
                hasher = hasher.max_output_cells(output_cells(n)?);
            }
            Ok(hasher)
        }
    }
}

native_transformer! {
    /// Native `featrs::RareCategoryGrouper`.
    class RareCategoryGrouper(featrs::RareCategoryGrouper) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (
            columns,
            min_count = None,
            min_frequency = None,
            other_label = "Other".to_owned(),
            treat_null_as_rare = false,
        ))]
        fn new(
            columns: Vec<String>,
            min_count: Option<u32>,
            min_frequency: Option<f64>,
            other_label: String,
            treat_null_as_rare: bool,
        ) -> PyResult<featrs::RareCategoryGrouper> {
            let threshold = match (min_count, min_frequency) {
                (Some(_), Some(_)) => {
                    return Err(invalid_param(
                        "pass either min_count or min_frequency, not both",
                    ));
                }
                (Some(n), None) => Threshold::MinCount(n),
                (None, Some(p)) => {
                    let p = finite("min_frequency", p)?;
                    if !(0.0..=1.0).contains(&p) {
                        return Err(invalid_param(format!(
                            "min_frequency as a fraction must be in [0, 1], got {p}"
                        )));
                    }
                    Threshold::MinFrequency(p)
                }
                (None, None) => Threshold::MinCount(5),
            };
            Ok(featrs::RareCategoryGrouper::new()
                .columns(&strs(&columns))
                .threshold(threshold)
                .other_label(&other_label)
                .treat_null_as_rare(treat_null_as_rare))
        }
    }
}

const CASE_STYLES: &[(&str, featrs::CaseStyle)] = &[
    ("original", featrs::CaseStyle::Original),
    ("lower", featrs::CaseStyle::Lower),
    ("upper", featrs::CaseStyle::Upper),
    ("title", featrs::CaseStyle::Title),
    ("camel", featrs::CaseStyle::Camel),
];

native_transformer! {
    /// Native `featrs::StringCleaner`.
    class StringCleaner(featrs::StringCleaner) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (
            columns,
            trim = false,
            collapse_internal_ws = false,
            case_style = "original".to_owned(),
            replacements = Vec::new(),
            max_replacement_work = None,
        ))]
        fn new(
            columns: Vec<String>,
            trim: bool,
            collapse_internal_ws: bool,
            case_style: String,
            replacements: Vec<(String, String)>,
            max_replacement_work: Option<usize>,
        ) -> PyResult<featrs::StringCleaner> {
            let case_style = choice("case_style", &case_style, CASE_STYLES)?;
            // featrs compiles the patterns and checks their capture references
            // at fit time. Run that check now on a one-row probe so a bad
            // pattern is a parameter error, reported with featrs' message.
            let mut probe = featrs::StringCleaner::new().columns(&["x"]);
            for (pattern, replacement) in &replacements {
                probe = probe.replace(pattern, replacement);
            }
            probe
                .fit(probe_frame()?)
                .map_err(|e| invalid_param(format!("invalid replacements: {}", message(e))))?;

            let mut cleaner = featrs::StringCleaner::new()
                .columns(&strs(&columns))
                .case_style(case_style);
            if trim {
                cleaner = cleaner.trim();
            }
            if collapse_internal_ws {
                cleaner = cleaner.collapse_internal_ws();
            }
            for (pattern, replacement) in &replacements {
                cleaner = cleaner.replace(pattern, replacement);
            }
            if let Some(limit) = max_replacement_work {
                cleaner = cleaner.max_replacement_work(limit);
            }
            Ok(cleaner)
        }
    }
}

/// Register this module's classes.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<OneHotEncoder>()?;
    m.add_class::<LabelEncoder>()?;
    m.add_class::<OrdinalEncoder>()?;
    m.add_class::<CountEncoder>()?;
    m.add_class::<FrequencyEncoder>()?;
    m.add_class::<BinaryEncoder>()?;
    m.add_class::<TargetEncoder>()?;
    m.add_class::<LeaveOneOutEncoder>()?;
    m.add_class::<FeatureHasher>()?;
    m.add_class::<RareCategoryGrouper>()?;
    m.add_class::<StringCleaner>()?;
    Ok(())
}
