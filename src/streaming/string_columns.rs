//! The `String` columns and the target a stream of supervised batches is fitted on.

use crate::traits::{Error, Result};
use polars::prelude::*;
use std::collections::HashSet;

/// The `String` columns of the first batch of a stream, in its order. Every
/// later batch must hold the same `String` columns; columns of other dtypes
/// are ignored, as `fit` ignores them.
#[derive(Debug, Clone)]
pub(crate) struct StringColumns {
    names: Vec<String>,
    /// The same names, for the membership check of every later batch.
    lookup: HashSet<String>,
}

impl StringColumns {
    /// The `String` columns of the first batch.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] if the batch has no `String` column.
    pub(crate) fn from_first_batch(df: &DataFrame, who: &str) -> Result<Self> {
        let names: Vec<String> = df
            .columns()
            .iter()
            .filter(|c| c.dtype() == &DataType::String)
            .map(|c| c.name().to_string())
            .collect();
        if names.is_empty() {
            let all_types: Vec<String> = df
                .columns()
                .iter()
                .map(|c| format!("'{}' ({})", c.name(), c.dtype()))
                .collect();
            return Err(Error::InvalidInput(format!(
                "{who}: no String columns found. This encoder only operates on String \
                 columns. Available columns: [{}].",
                all_types.join(", ")
            )));
        }
        let lookup = names.iter().cloned().collect();
        Ok(Self { names, lookup })
    }

    /// The tracked column names, in the order of the first batch.
    pub(crate) fn names(&self) -> &[String] {
        &self.names
    }

    /// The tracked columns of a batch, after rejecting a batch that is
    /// missing one, holds it with another dtype, or holds a `String` column
    /// that is not tracked.
    pub(crate) fn select<'a>(
        &self,
        df: &'a DataFrame,
        who: &str,
    ) -> Result<Vec<&'a StringChunked>> {
        let mut columns = Vec::with_capacity(self.names.len());
        for name in &self.names {
            let column = df.column(name).map_err(|_| {
                Error::InvalidInput(format!(
                    "{who}: column '{name}' from the first batch is missing from this batch."
                ))
            })?;
            let ca = column.as_materialized_series().str().map_err(|_| {
                Error::InvalidInput(format!(
                    "{who}: column '{name}' has dtype {} in this batch; expected String \
                     as in the first batch.",
                    column.dtype()
                ))
            })?;
            columns.push(ca);
        }
        if let Some(extra) = df
            .columns()
            .iter()
            .filter(|c| c.dtype() == &DataType::String)
            .find(|c| !self.lookup.contains(c.name().as_str()))
        {
            return Err(Error::InvalidInput(format!(
                "{who}: String column '{}' was not in the first batch. Every batch must \
                 hold the same String columns.",
                extra.name()
            )));
        }
        Ok(columns)
    }
}

/// The `Float64` target of a batch with `rows` feature rows.
///
/// # Errors
///
/// [`Error::InvalidInput`] if the target is not a single `Float64` column
/// with `rows` rows, the errors `fit` returns.
pub(crate) fn target_values<'a>(
    y: &'a DataFrame,
    rows: usize,
    who: &str,
) -> Result<&'a Float64Chunked> {
    if y.width() != 1 {
        return Err(Error::InvalidInput(format!(
            "{who}: target must have exactly 1 column but got {} columns. \
             Select a single target column.",
            y.width()
        )));
    }
    if y.height() != rows {
        return Err(Error::InvalidInput(format!(
            "{who}: feature rows ({rows}) and target rows ({}) don't match.",
            y.height()
        )));
    }
    let column = &y.columns()[0];
    column.as_materialized_series().f64().map_err(|e| {
        Error::InvalidInput(format!(
            "{who}: target column '{}' has dtype {}; expected Float64. {e}",
            column.name(),
            column.dtype()
        ))
    })
}
