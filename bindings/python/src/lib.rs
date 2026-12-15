//! Native extension module `featrs._featrs`.
//!
//! This crate is a thin adapter: every class wraps a transformer from the
//! `featrs` crate and forwards `fit`/`transform`/`inverse_transform`/
//! `feature_names_out` to it. No feature-engineering logic lives here or in
//! the Python package; both only convert data, parameters and errors.
//!
//! The scikit-learn-facing API (`get_params`, `set_params`, `set_output`,
//! pickling, NumPy/pandas input) lives in the pure-Python `featrs` package,
//! which builds a fresh native object on every `fit`.

// Helpers become used as transformer families are added.
#![allow(dead_code)]

mod errors;
mod native;
mod params;
mod transformers;

use pyo3::prelude::*;

/// The native half of the `featrs` Python package.
#[pymodule]
fn _featrs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", native::VERSION)?;
    transformers::register(m)?;
    Ok(())
}
