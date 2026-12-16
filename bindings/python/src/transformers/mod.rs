//! Native classes, one module per transformer family.
//!
//! Each module defines its classes with
//! [`native_transformer!`](crate::native::native_transformer) and exposes a
//! `register` function that adds them to the extension module.

use pyo3::prelude::*;

pub mod auto;
pub mod datetime;
pub mod encoding;
pub mod generation;
pub mod imputation;
pub mod scaling;
pub mod selection;
pub mod text;
pub mod time_series;
pub mod transforms;

/// Add every native transformer class to `m`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    auto::register(m)?;
    datetime::register(m)?;
    encoding::register(m)?;
    generation::register(m)?;
    imputation::register(m)?;
    scaling::register(m)?;
    selection::register(m)?;
    text::register(m)?;
    time_series::register(m)?;
    transforms::register(m)?;
    Ok(())
}
