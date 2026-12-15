//! Feature generation: `PolynomialFeatures`, `InteractionFeatures`,
//! `RatioFeatures`.

// `native_transformer!` with `inverse: no` leaves `inverse_transform`'s `py`
// argument unused (native.rs `__inverse!(no, ..)` drops `$py`). Remove once
// the macro discards it.
#![allow(unused_variables)]

use pyo3::prelude::*;

use crate::errors::invalid_param;
use crate::native::native_transformer;
use crate::params::{finite, strs};

native_transformer! {
    /// Native `featrs::PolynomialFeatures`.
    class PolynomialFeatures(featrs::PolynomialFeatures) {
        kind: unsupervised,
        inverse: no,
        serde: no, // serde: yes once featrs/serde lands
        #[pyo3(signature = (degree = 2, interaction_only = false, include_bias = true))]
        fn new(
            degree: usize,
            interaction_only: bool,
            include_bias: bool,
        ) -> PyResult<featrs::PolynomialFeatures> {
            // featrs names a power `a^` whatever its exponent, so `a^2` and
            // `a^3` would collide: every fit with degree >= 3 and pure powers
            // fails. Say so now instead of at fit time.
            if degree >= 3 && !interaction_only {
                return Err(invalid_param(format!(
                    "degree={degree} requires interaction_only=True: featrs output names do \
                     not encode exponents, so pure powers above 2 would collide"
                )));
            }
            featrs::PolynomialFeatures::new(degree)
                .map(|pf| pf.interaction_only(interaction_only).include_bias(include_bias))
                .map_err(|e| invalid_param(format!("degree must be >= 1, got {degree} ({e})")))
        }
    }
}

native_transformer! {
    /// Native `featrs::InteractionFeatures`. `columns = None` uses every
    /// `Float64` column seen at fit.
    class InteractionFeatures(featrs::InteractionFeatures) {
        kind: unsupervised,
        inverse: no,
        serde: no, // serde: yes once featrs/serde lands
        #[pyo3(signature = (columns = None, include_self_products = false))]
        fn new(
            columns: Option<Vec<String>>,
            include_self_products: bool,
        ) -> PyResult<featrs::InteractionFeatures> {
            let mut builder = featrs::InteractionFeatures::builder()
                .include_self_products(include_self_products);
            if let Some(columns) = columns {
                if columns.is_empty() {
                    return Err(invalid_param("columns must not be empty; pass None for all \
                                              Float64 columns"));
                }
                builder = builder.columns(&strs(&columns));
            }
            Ok(builder.build())
        }
    }
}

native_transformer! {
    /// Native `featrs::RatioFeatures`. `columns = None` uses every `Float64`
    /// column seen at fit.
    class RatioFeatures(featrs::RatioFeatures) {
        kind: unsupervised,
        inverse: no,
        serde: no, // serde: yes once featrs/serde lands
        #[pyo3(signature = (columns = None, include_reciprocal = false, epsilon = 1e-12))]
        fn new(
            columns: Option<Vec<String>>,
            include_reciprocal: bool,
            epsilon: f64,
        ) -> PyResult<featrs::RatioFeatures> {
            let epsilon = finite("epsilon", epsilon)?;
            if epsilon < 0.0 {
                return Err(invalid_param(format!("epsilon must be >= 0, got {epsilon}")));
            }
            let mut rf = featrs::RatioFeatures::new()
                .include_reciprocal(include_reciprocal)
                .epsilon(epsilon);
            if let Some(columns) = columns {
                if columns.is_empty() {
                    return Err(invalid_param("columns must not be empty; pass None for all \
                                              Float64 columns"));
                }
                rf = rf.columns(&strs(&columns));
            }
            Ok(rf)
        }
    }
}

/// Register this module's classes.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PolynomialFeatures>()?;
    m.add_class::<InteractionFeatures>()?;
    m.add_class::<RatioFeatures>()?;
    Ok(())
}
