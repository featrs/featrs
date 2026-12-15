//! Error handling across the FFI boundary.
//!
//! Every native call runs its Rust work inside [`guarded`], which catches
//! panics so none unwinds into the interpreter, and returns a [`CallError`].
//! `CallError` holds no Python objects, so it can be built while the GIL is
//! released. It becomes a `PyErr` only after the GIL is re-acquired, using the
//! exception classes in the pure-Python `featrs.exceptions` module (they need
//! multiple inheritance, e.g. `NotFittedError(ValueError, AttributeError)`,
//! which `create_exception!` cannot express).

use std::panic::{AssertUnwindSafe, catch_unwind};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;

/// A failure produced by a native call, built without holding the GIL.
#[derive(Debug)]
pub enum CallError {
    /// An error returned by featrs itself.
    Featrs(featrs::Error),
    /// Fitted state could not be serialized or deserialized.
    Serialization(String),
    /// A Rust panic was caught before it could cross the FFI boundary.
    Panic(String),
}

impl From<featrs::Error> for CallError {
    fn from(e: featrs::Error) -> Self {
        CallError::Featrs(e)
    }
}

/// Result alias for work done while the GIL is released.
pub type CallResult<T> = Result<T, CallError>;

static EXCEPTIONS: PyOnceLock<Py<PyModule>> = PyOnceLock::new();

fn exception(py: Python<'_>, name: &str, message: String) -> PyErr {
    let module =
        EXCEPTIONS.get_or_try_init(py, || py.import("featrs.exceptions").map(Bound::unbind));
    let class = module.and_then(|m| m.bind(py).getattr(name));
    match class {
        Ok(class) => match class.call1((message.clone(),)) {
            Ok(instance) => PyErr::from_value(instance),
            Err(e) => e,
        },
        // `featrs.exceptions` ships with the package; reaching this means the
        // install is broken. Still raise something meaningful.
        Err(_) => PyRuntimeError::new_err(format!("{name}: {message}")),
    }
}

impl CallError {
    /// Convert into the matching `featrs.exceptions` class.
    pub fn into_pyerr(self, py: Python<'_>) -> PyErr {
        match self {
            CallError::Featrs(featrs::Error::InvalidInput(m)) => {
                exception(py, "InvalidInputError", m)
            }
            CallError::Featrs(featrs::Error::NotFitted(m)) => exception(py, "NotFittedError", m),
            CallError::Featrs(featrs::Error::Computation(m)) => {
                exception(py, "ComputationError", m)
            }
            CallError::Serialization(m) => exception(py, "SerializationError", m),
            CallError::Panic(m) => exception(
                py,
                "InternalError",
                format!(
                    "featrs panicked: {m}. This is a bug; please report it at \
                     https://github.com/featrs/featrs/issues"
                ),
            ),
        }
    }
}

/// Run `f`, turning a panic into [`CallError::Panic`].
///
/// featrs denies `unwrap`/`expect` in library code, so a panic here means a
/// bug (or a Polars internal assertion). Catching it keeps the interpreter
/// alive and surfaces it as `featrs.exceptions.InternalError`, a normal
/// `Exception` subclass, instead of pyo3's `PanicException`.
pub fn guarded<T>(f: impl FnOnce() -> CallResult<T>) -> CallResult<T> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(result) => result,
        Err(payload) => {
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic payload".to_owned());
            Err(CallError::Panic(message))
        }
    }
}

/// `ValueError` for an invalid constructor argument.
///
/// Built without the GIL; the Python layer re-raises it as
/// `featrs.exceptions.InvalidParameterError`.
pub fn invalid_param(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}
