//! Small transformers shared by the tests of the composition layer.

use crate::traits::{Error, FeatureNamesOut, Fit, Result, Transform};
use polars::prelude::DataFrame;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Implements a `Fit` that learns nothing and a `Transform` that runs `$body`.
macro_rules! stateless_step {
    ($step:ty, |$self:ident, $x:ident| $body:expr) => {
        impl Fit<DataFrame> for $step {
            type Output = ();
            fn fit(&mut self, _x: DataFrame) -> Result<()> {
                Ok(())
            }
        }

        impl Transform<DataFrame> for $step {
            type Output = DataFrame;
            fn transform(&$self, $x: DataFrame) -> Result<DataFrame> {
                $body
            }
        }
    };
}

/// Passes its input through, for rules whose dtype no transformer accepts.
pub(super) struct Passthrough;
stateless_step!(Passthrough, |self, x| Ok(x));
impl FeatureNamesOut for Passthrough {}

/// Keeps only the first row.
pub(super) struct RowDropper;
stateless_step!(RowDropper, |self, x| Ok(x.head(Some(1))));
impl FeatureNamesOut for RowDropper {}

/// Drops every column but keeps the row count.
pub(super) struct ColumnDropper;
stateless_step!(ColumnDropper, |self, x| x
    .select(Vec::<&str>::new())
    .map_err(|e| Error::Computation(e.to_string())));
impl FeatureNamesOut for ColumnDropper {
    fn feature_names_out(&self, _input_columns: &[String]) -> Result<Vec<String>> {
        Ok(Vec::new())
    }
}

/// Fails every transform with a `Computation` error.
pub(super) struct FailingStep;
stateless_step!(FailingStep, |self, _x| Err(Error::Computation(
    "boom".into()
)));
impl FeatureNamesOut for FailingStep {}

/// Passes its input through and counts the transforms that reached it.
pub(super) struct CountingStep(pub(super) Arc<AtomicUsize>);
stateless_step!(CountingStep, |self, x| {
    self.0.fetch_add(1, Ordering::SeqCst);
    Ok(x)
});
impl FeatureNamesOut for CountingStep {}
