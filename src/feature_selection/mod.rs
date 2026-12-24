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
