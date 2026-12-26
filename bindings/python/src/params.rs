//! Parsing of constructor parameters that Python passes as strings or
//! numbers into featrs enums and builder arguments.
//!
//! Invalid values raise `ValueError` (re-raised by the Python layer as
//! `featrs.exceptions.InvalidParameterError`), never a panic.

use pyo3::PyResult;

use crate::errors::invalid_param;

/// Look `value` up in `options`, or raise a `ValueError` listing them.
pub fn choice<T: Clone>(param: &str, value: &str, options: &[(&str, T)]) -> PyResult<T> {
    options
        .iter()
        .find(|(name, _)| *name == value)
        .map(|(_, v)| v.clone())
        .ok_or_else(|| {
            let names: Vec<String> = options.iter().map(|(n, _)| format!("'{n}'")).collect();
            invalid_param(format!(
                "{param} must be one of {}, got '{value}'",
                names.join(", ")
            ))
        })
}

/// Borrow a list of owned strings as the `&[&str]` featrs builders take.
pub fn strs(values: &[String]) -> Vec<&str> {
    values.iter().map(String::as_str).collect()
}

/// Require a finite float.
pub fn finite(param: &str, value: f64) -> PyResult<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(invalid_param(format!(
            "{param} must be finite, got {value}"
        )))
    }
}

/// Require a budget of at least one.
pub fn budget(param: &str, value: usize) -> PyResult<usize> {
    if value == 0 {
        return Err(invalid_param(format!("{param} must be >= 1, got 0")));
    }
    Ok(value)
}
