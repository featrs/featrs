//! Recovering the concrete type of a built-in step behind
//! [`DataFrameTransformer`].
//!
//! A pipeline stores its steps as trait objects, so that callers can add their
//! own. Code that must treat each built-in transformer differently, such as an
//! exporter, asks [`BuiltinStep::of`] which one it holds.

use crate::pipeline::DataFrameTransformer;
use crate::preprocessing::scaler::StandardScaler;
use std::any::Any;

/// A pipeline step of a type this crate knows. Add a variant when a user of
/// this enum supports another transformer.
pub(crate) enum BuiltinStep<'a> {
    /// A [`StandardScaler`].
    StandardScaler(&'a StandardScaler),
}

impl<'a> BuiltinStep<'a> {
    /// The built-in transformer behind `step`, or `None` for a custom step and
    /// for a built-in one that has no variant yet.
    pub(crate) fn of(step: &'a dyn DataFrameTransformer) -> Option<Self> {
        let step: &dyn Any = step;
        step.downcast_ref().map(Self::StandardScaler)
    }
}
