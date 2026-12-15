//! Scalers: `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler`.

use pyo3::prelude::*;

use crate::native::native_transformer;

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
