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
/// order, so `transform` agrees with a mask over the input (#687).
pub(crate) fn in_input_order(x: &polars::prelude::DataFrame, selected: &[String]) -> Vec<String> {
    let chosen: std::collections::HashSet<&str> = selected.iter().map(String::as_str).collect();
    x.get_column_names()
        .into_iter()
        .filter(|name| chosen.contains(name.as_str()))
        .map(|name| name.to_string())
        .collect()
}
