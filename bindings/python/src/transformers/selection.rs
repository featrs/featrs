//! Feature selectors: `VarianceThreshold`, `ConstantColumnRemover`,
//! `DuplicateColumnRemover`, `SelectKBest`, `SelectPercentile`,
//! `CorrelationThreshold`, `MutualInformationSelector`.

// `native_transformer!` with `inverse: no` leaves `inverse_transform`'s `py`
// argument unused (native.rs `__inverse!(no, ..)` drops `$py`). Remove once
// the macro discards it.
#![allow(unused_variables)]

use featrs::feature_selection::select_kbest::ScoreFunction;
use featrs::{CorrelationMethod, FClassif, FRegression, MITask};
use pyo3::prelude::*;

use crate::errors::invalid_param;
use crate::native::native_transformer;
use crate::params::{choice, finite};

/// The scoring functions `SelectKBest` and `SelectPercentile` accept.
#[derive(Clone, Copy)]
enum Score {
    Classif,
    Regression,
}

fn score_func(value: &str) -> PyResult<Box<dyn ScoreFunction>> {
    let score = choice(
        "score_func",
        value,
        &[
            ("f_classif", Score::Classif),
            ("f_regression", Score::Regression),
        ],
    )?;
    Ok(match score {
        Score::Classif => Box::new(FClassif::new()),
        Score::Regression => Box::new(FRegression::new()),
    })
}

/// `k` as featrs takes it: `None` ("all") keeps every scored column, which
/// featrs does for any `k` at least the number of scored columns.
fn top_k(k: Option<usize>) -> PyResult<usize> {
    match k {
        None => Ok(usize::MAX),
        Some(0) => Err(invalid_param("k must be >= 1 or 'all', got 0")),
        Some(k) => Ok(k),
    }
}

/// Copy a selector's `(column, score)` list out of the lock.
fn owned_scores(scores: Option<&[(String, f64)]>) -> Option<Vec<(String, f64)>> {
    scores.map(<[(String, f64)]>::to_vec)
}

native_transformer! {
    /// Native `featrs::VarianceThreshold`.
    class VarianceThreshold(featrs::VarianceThreshold) {
        kind: unsupervised,
        inverse: no,
        serde: no, // serde: yes once featrs/serde lands
        #[pyo3(signature = (threshold = 0.0))]
        fn new(threshold: f64) -> PyResult<featrs::VarianceThreshold> {
            let threshold = finite("threshold", threshold)?;
            if threshold < 0.0 {
                return Err(invalid_param(format!("threshold must be >= 0, got {threshold}")));
            }
            Ok(featrs::VarianceThreshold::new(threshold))
        }
    }
}

native_transformer! {
    /// Native `featrs::ConstantColumnRemover`.
    class ConstantColumnRemover(featrs::ConstantColumnRemover) {
        kind: unsupervised,
        inverse: no,
        serde: no, // serde: yes once featrs/serde lands
        #[pyo3(signature = (ignore_nulls = true))]
        fn new(ignore_nulls: bool) -> PyResult<featrs::ConstantColumnRemover> {
            Ok(featrs::ConstantColumnRemover::new().ignore_nulls(ignore_nulls))
        }
    }
}

native_transformer! {
    /// Native `featrs::DuplicateColumnRemover`.
    class DuplicateColumnRemover(featrs::DuplicateColumnRemover) {
        kind: unsupervised,
        inverse: no,
        serde: no, // serde: yes once featrs/serde lands
        #[pyo3(signature = (consider_nulls = false))]
        fn new(consider_nulls: bool) -> PyResult<featrs::DuplicateColumnRemover> {
            Ok(featrs::DuplicateColumnRemover::new().consider_nulls(consider_nulls))
        }
    }
}

native_transformer! {
    /// Native `featrs::SelectKBest`. `k = None` keeps every scored column.
    class SelectKBest(featrs::SelectKBest) {
        kind: supervised,
        inverse: no,
        serde: no, // serde: yes once featrs/serde lands
        #[pyo3(signature = (score_func = "f_classif".to_owned(), k = Some(10)))]
        fn new(score_func: String, k: Option<usize>) -> PyResult<featrs::SelectKBest> {
            let score = self::score_func(&score_func)?;
            Ok(featrs::SelectKBest::new(top_k(k)?, score))
        }

        /// `(column, score)` pairs from the last fit, highest first, or
        /// `None` before fit.
        fn scores(&self, py: Python<'_>) -> PyResult<Option<Vec<(String, f64)>>> {
            crate::native::with(py, &self.inner, |t| owned_scores(t.scores()))
        }
    }
}

native_transformer! {
    /// Native `featrs::SelectPercentile`.
    class SelectPercentile(featrs::SelectPercentile) {
        kind: supervised,
        inverse: no,
        serde: no, // serde: yes once featrs/serde lands
        #[pyo3(signature = (score_func = "f_classif".to_owned(), percentile = 10.0))]
        fn new(score_func: String, percentile: f64) -> PyResult<featrs::SelectPercentile> {
            let score = self::score_func(&score_func)?;
            if !(percentile > 0.0 && percentile <= 100.0) {
                return Err(invalid_param(format!(
                    "percentile must be in (0, 100], got {percentile}"
                )));
            }
            #[allow(clippy::cast_possible_truncation)]
            let percentile = percentile as f32;
            Ok(featrs::SelectPercentile::new()
                .percentile(percentile)
                .score_func(score))
        }

        /// `(column, score)` pairs from the last fit, highest first, or
        /// `None` before fit.
        fn scores(&self, py: Python<'_>) -> PyResult<Option<Vec<(String, f64)>>> {
            crate::native::with(py, &self.inner, |t| owned_scores(t.scores()))
        }
    }
}

native_transformer! {
    /// Native `featrs::CorrelationThreshold`.
    class CorrelationThreshold(featrs::CorrelationThreshold) {
        kind: unsupervised,
        inverse: no,
        serde: no, // serde: yes once featrs/serde lands
        #[pyo3(signature = (threshold = 0.9, method = "pearson".to_owned()))]
        fn new(threshold: f64, method: String) -> PyResult<featrs::CorrelationThreshold> {
            if !(0.0..=1.0).contains(&threshold) {
                return Err(invalid_param(format!(
                    "threshold must be in [0, 1], got {threshold}"
                )));
            }
            let method = choice(
                "method",
                &method,
                &[
                    ("pearson", CorrelationMethod::Pearson),
                    ("spearman", CorrelationMethod::Spearman),
                ],
            )?;
            Ok(featrs::CorrelationThreshold::new()
                .threshold(threshold)
                .method(method))
        }
    }
}

native_transformer! {
    /// Native `featrs::MutualInformationSelector`. `k = None` keeps every
    /// scored column.
    class MutualInformationSelector(featrs::MutualInformationSelector) {
        kind: supervised,
        inverse: no,
        serde: no, // serde: yes once featrs/serde lands
        #[pyo3(signature = (k = Some(10), task = "classification".to_owned(), n_neighbors = 3))]
        fn new(
            k: Option<usize>,
            task: String,
            n_neighbors: usize,
        ) -> PyResult<featrs::MutualInformationSelector> {
            let task = choice(
                "task",
                &task,
                &[
                    ("classification", MITask::Classification),
                    ("regression", MITask::Regression),
                ],
            )?;
            if n_neighbors == 0 {
                return Err(invalid_param("n_neighbors must be >= 1, got 0"));
            }
            Ok(featrs::MutualInformationSelector::new()
                .k(top_k(k)?)
                .task(task)
                .n_neighbors(n_neighbors))
        }

        /// `(column, score)` pairs from the last fit, highest first, or
        /// `None` before fit.
        fn scores(&self, py: Python<'_>) -> PyResult<Option<Vec<(String, f64)>>> {
            crate::native::with(py, &self.inner, |t| owned_scores(t.scores()))
        }
    }
}

/// Register this module's classes.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VarianceThreshold>()?;
    m.add_class::<ConstantColumnRemover>()?;
    m.add_class::<DuplicateColumnRemover>()?;
    m.add_class::<SelectKBest>()?;
    m.add_class::<SelectPercentile>()?;
    m.add_class::<CorrelationThreshold>()?;
    m.add_class::<MutualInformationSelector>()?;
    Ok(())
}
