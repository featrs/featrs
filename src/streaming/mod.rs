//! Statistics and fitting over data that arrives in batches.
//!
//! | Type | Description |
//! |---|---|
//! | [`OnlineStatistics`](online_stats::OnlineStatistics) | Running count, mean, variance, min, max and, with the `quantiles` feature, approximate quantiles of a stream of values, in O(1) memory and mergeable |
//! | [`PerColumnOnlineStatistics`](online_stats::PerColumnOnlineStatistics) | One `OnlineStatistics` per `Float64` column of a stream of `DataFrame` batches |

pub(crate) mod batch_columns;
pub mod online_stats;
pub(crate) mod partial_fit;
pub(crate) mod string_columns;
