//! Feature selection transformers.
//!
//! Analogous to `sklearn.feature_selection`. Reduce the number of features
//! by removing low-variance columns or selecting the top-k features according
//! to a statistical test.

pub mod correlation_threshold;
pub mod mutual_information_selector;
pub mod select_kbest;
pub mod select_percentile;
pub mod variance_threshold;

pub use correlation_threshold::CorrelationThreshold;
pub use mutual_information_selector::{MITask, MutualInformationSelector};
pub use select_kbest::FRegression;
pub use select_kbest::SelectKBest;
pub use select_percentile::SelectPercentile;
pub use variance_threshold::VarianceThreshold;

/// The `selected` column names in the order they appear in `x`.
///
/// Score-based selectors choose by score but emit their columns in input
/// order, so `transform` agrees with a mask over the input (#687). A name that
/// `x` lacks, which only a custom score function can return, is kept at the
/// end so `transform` reports it instead of selecting fewer columns.
pub(crate) fn in_input_order(x: &polars::prelude::DataFrame, selected: &[String]) -> Vec<String> {
    let positions: std::collections::HashMap<&str, usize> = x
        .get_column_names()
        .into_iter()
        .enumerate()
        .map(|(i, name)| (name.as_str(), i))
        .collect();
    let mut ordered = selected.to_vec();
    ordered.sort_by_key(|name| positions.get(name.as_str()).copied().unwrap_or(usize::MAX));
    ordered
}

/// A classification target as `Float64` class indices.
///
/// A `String` or `Categorical` target is mapped to `0.0, 1.0, ...` in order of
/// first appearance, with nulls kept, so the classification scores accept
/// class names (#692). They do not depend on which index a class gets. Any
/// other dtype is returned unchanged.
pub(crate) fn class_indices(
    y: &polars::prelude::Column,
    who: &str,
) -> crate::traits::Result<polars::prelude::Column> {
    use polars::prelude::{Column, DataType};
    if !matches!(y.dtype(), DataType::String | DataType::Categorical(..)) {
        return Ok(y.clone());
    }
    let labels = y.cast(&DataType::String).map_err(|e| {
        crate::traits::Error::InvalidInput(format!(
            "{who}: could not read the class labels of target '{}'. {e}",
            y.name()
        ))
    })?;
    let labels = labels.str().map_err(|e| {
        crate::traits::Error::InvalidInput(format!(
            "{who}: could not read the class labels of target '{}'. {e}",
            y.name()
        ))
    })?;
    let mut index = std::collections::HashMap::new();
    let ids: Vec<Option<f64>> = labels
        .iter()
        .map(|label| {
            label.map(|label| {
                let next = index.len() as f64;
                *index.entry(label).or_insert(next)
            })
        })
        .collect();
    Ok(Column::new(y.name().clone(), ids))
}
