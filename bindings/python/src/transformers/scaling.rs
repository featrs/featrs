//! Scalers: `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler`.

use pyo3::prelude::*;

use crate::native::native_transformer;

/// `(column, value)` pairs with owned names, for the fitted-attribute getters.
fn owned(pairs: Option<Vec<(&str, f64)>>) -> Option<Vec<(String, f64)>> {
    pairs.map(|v| v.into_iter().map(|(n, x)| (n.to_owned(), x)).collect())
}

native_transformer! {
    /// Native `featrs::StandardScaler`.
    class StandardScaler(featrs::StandardScaler) {
        kind: unsupervised,
        inverse: yes,
        serde: yes,
        #[pyo3(signature = (with_mean = true, with_std = true))]
        fn new(with_mean: bool, with_std: bool) -> PyResult<featrs::StandardScaler> {
            Ok(featrs::StandardScaler::new().with_mean(with_mean).with_std(with_std))
        }

        /// `(column, mean)` pairs, or `None` before fit or with `with_mean=False`.
        fn mean(&self, py: Python<'_>) -> PyResult<Option<Vec<(String, f64)>>> {
            crate::native::with(py, &self.inner, |t| owned(t.mean()))
        }

        /// `(column, std)` pairs, or `None` before fit or with `with_std=False`.
        fn std(&self, py: Python<'_>) -> PyResult<Option<Vec<(String, f64)>>> {
            crate::native::with(py, &self.inner, |t| owned(t.std()))
        }
    }
}

native_transformer! {
    /// Native `featrs::MinMaxScaler`.
    class MinMaxScaler(featrs::MinMaxScaler) {
        kind: unsupervised,
        inverse: yes,
        serde: yes,
        #[pyo3(signature = (feature_range = (0.0, 1.0)))]
        fn new(feature_range: (f64, f64)) -> PyResult<featrs::MinMaxScaler> {
            Ok(featrs::MinMaxScaler::new().feature_range(feature_range))
        }

        /// `(column, min, max)` triples, or `None` before fit.
        fn data_min_max(&self, py: Python<'_>) -> PyResult<Option<Vec<(String, f64, f64)>>> {
            crate::native::with(py, &self.inner, |t| {
                t.data_min_max()
                    .map(|v| v.into_iter().map(|(n, lo, hi)| (n.to_owned(), lo, hi)).collect())
            })
        }

        /// The feature range of the fitted parameters, or `None` before fit.
        fn fitted_feature_range(&self, py: Python<'_>) -> PyResult<Option<(f64, f64)>> {
            crate::native::with(py, &self.inner, |t| t.fitted_feature_range())
        }
    }
}

native_transformer! {
    /// Native `featrs::RobustScaler`.
    class RobustScaler(featrs::RobustScaler) {
        kind: unsupervised,
        inverse: yes,
        serde: yes,
        #[pyo3(signature = (with_centering = true, with_scaling = true))]
        fn new(with_centering: bool, with_scaling: bool) -> PyResult<featrs::RobustScaler> {
            Ok(featrs::RobustScaler::new()
                .with_centering(with_centering)
                .with_scaling(with_scaling))
        }

        /// `(column, median)` pairs, or `None` before fit or with `with_centering=False`.
        fn center(&self, py: Python<'_>) -> PyResult<Option<Vec<(String, f64)>>> {
            crate::native::with(py, &self.inner, |t| owned(t.center()))
        }

        /// `(column, IQR)` pairs, or `None` before fit or with `with_scaling=False`.
        fn scale(&self, py: Python<'_>) -> PyResult<Option<Vec<(String, f64)>>> {
            crate::native::with(py, &self.inner, |t| owned(t.scale()))
        }
    }
}

native_transformer! {
    /// Native `featrs::MaxAbsScaler`.
    class MaxAbsScaler(featrs::MaxAbsScaler) {
        kind: unsupervised,
        inverse: yes,
        serde: yes,
        #[pyo3(signature = ())]
        fn new() -> PyResult<featrs::MaxAbsScaler> {
            Ok(featrs::MaxAbsScaler::new())
        }

        /// `(column, max |x|)` pairs, or `None` before fit.
        fn max_abs(&self, py: Python<'_>) -> PyResult<Option<Vec<(String, f64)>>> {
            crate::native::with(py, &self.inner, |t| owned(t.max_abs()))
        }
    }
}

/// Register this module's classes.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<StandardScaler>()?;
    m.add_class::<MinMaxScaler>()?;
    m.add_class::<RobustScaler>()?;
    m.add_class::<MaxAbsScaler>()?;
    Ok(())
}
