//! Helpers shared by the batched fits of the transformers that track a
//! chosen set of `Float64` columns in a [`PerColumnOnlineStatistics`].

use super::online_stats::PerColumnOnlineStatistics;
use crate::traits::{Error, Result};
use polars::prelude::*;

/// The running statistics of a batched fit, or the error for a
/// `finalize_fit` that saw no batch with rows.
pub(crate) fn require_started<'a>(
    partial: Option<&'a PerColumnOnlineStatistics>,
    who: &str,
) -> Result<&'a PerColumnOnlineStatistics> {
    partial.filter(|stats| stats.is_started()).ok_or_else(|| {
        Error::InvalidInput(format!(
            "{who}.finalize_fit: no batch with rows was passed to partial_fit."
        ))
    })
}

/// Add one batch to `partial`, creating the accumulators with `new_stats` on
/// the first batch.
///
/// With `columns` (an explicit column list, as `Winsorizer::columns` takes),
/// only those columns are tracked, in that order: each must exist and be
/// `Float64` in every batch, and other columns are ignored. Without it, every
/// `Float64` column of the first batch is tracked, as `PerColumnOnlineStatistics`
/// does. A rejected batch adds nothing. `who` names the caller in errors, for
/// example `"Winsorizer.partial_fit"`.
pub(crate) fn add_batch(
    partial: &mut Option<PerColumnOnlineStatistics>,
    new_stats: impl FnOnce() -> PerColumnOnlineStatistics,
    x: &DataFrame,
    columns: Option<&[String]>,
    who: &str,
) -> Result<()> {
    let Some(columns) = columns else {
        return partial.get_or_insert_with(new_stats).add_batch(x, who);
    };
    let mut selected: Vec<Column> = Vec::with_capacity(columns.len());
    for name in columns {
        if selected.iter().any(|c| c.name().as_str() == name.as_str()) {
            continue;
        }
        let column = x
            .column(name.as_str())
            .map_err(|e| Error::InvalidInput(format!("{who}: column '{name}' not found. {e}")))?;
        if column.dtype() != &DataType::Float64 {
            return Err(Error::InvalidInput(format!(
                "{who}: column '{name}' has dtype {}; expected Float64.",
                column.dtype()
            )));
        }
        selected.push(column.clone());
    }
    let selected = DataFrame::new(x.height(), selected)
        .map_err(|e| Error::InvalidInput(format!("{who}: cannot select the columns. {e}")))?;
    partial
        .get_or_insert_with(new_stats)
        .add_batch(&selected, who)
}
