//! The `Float64` columns a stream of batches is fitted on.

use crate::traits::{Error, Result};
use crate::util::require_f64_columns;
use polars::prelude::*;
use std::collections::HashSet;

/// The `Float64` columns of the first batch of a stream, in its order. Every
/// later batch must hold the same `Float64` columns; columns of other dtypes
/// are ignored, as `fit` ignores them.
#[derive(Debug, Clone)]
pub(crate) struct BatchColumns {
    names: Vec<String>,
    /// The same names, for the membership check of every later batch.
    lookup: HashSet<String>,
}

impl BatchColumns {
    /// The `Float64` columns of the first batch.
    ///
    /// # Errors
    ///
    /// The error `fit` returns when a frame has no `Float64` column.
    pub(crate) fn from_first_batch(df: &DataFrame, who: &str) -> Result<Self> {
        let names = require_f64_columns(df, who)?;
        let lookup = names.iter().cloned().collect();
        Ok(Self { names, lookup })
    }

    /// The tracked column names, in the order of the first batch.
    pub(crate) fn names(&self) -> &[String] {
        &self.names
    }

    /// Reject a later batch that is missing a tracked column, holds one with
    /// another dtype, or holds an untracked `Float64` column.
    pub(crate) fn check(&self, df: &DataFrame, who: &str) -> Result<()> {
        for name in &self.names {
            match df.column(name) {
                Err(_) => {
                    return Err(Error::InvalidInput(format!(
                        "{who}: column '{name}' from the first batch is missing from this batch."
                    )));
                }
                Ok(c) if c.dtype() != &DataType::Float64 => {
                    return Err(Error::InvalidInput(format!(
                        "{who}: column '{name}' has dtype {} in this batch; expected Float64 \
                         as in the first batch.",
                        c.dtype()
                    )));
                }
                Ok(_) => {}
            }
        }
        if let Some(extra) = df
            .columns()
            .iter()
            .filter(|c| c.dtype() == &DataType::Float64)
            .find(|c| !self.lookup.contains(c.name().as_str()))
        {
            return Err(Error::InvalidInput(format!(
                "{who}: Float64 column '{}' was not in the first batch. Every batch must \
                 hold the same Float64 columns.",
                extra.name()
            )));
        }
        Ok(())
    }
}
