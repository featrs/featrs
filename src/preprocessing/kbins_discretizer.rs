//! Discretization of continuous features into bins.
//!
//! [`KBinsDiscretizer`] converts `Float64` columns into `n_bins` discrete bins
//! using one of three strategies — equal-width ([`BinStrategy::Uniform`]),
//! equal-population ([`BinStrategy::Quantile`]), or 1-D k-means
//! ([`BinStrategy::KMeans`]) — and encodes each bin either as an ordinal
//! integer column ([`EncodeMode::Ordinal`]) or as one-hot binary columns
//! ([`EncodeMode::OneHot`] / [`EncodeMode::OneHotDropFirst`]). This is the Rust
//! analogue of `sklearn.preprocessing.KBinsDiscretizer`.
//!
//! The effective number of bins for a column can be **less** than the
//! configured `n_bins`: duplicate bin boundaries (from heavily-tied quantile
//! data, collapsed k-means centers, or a constant column) collapse, so the
//! one-hot output width may be smaller than configured. Use
//! [`KBinsDiscretizer::effective_bins`] to read the actual count per fitted
//! column rather than sizing by `n_bins`.

use crate::streaming::online_stats::{OnlineStatistics, PerColumnOnlineStatistics};
use crate::streaming::partial_fit::require_started;
use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{ensure_consistent, ensure_required_present, fitted_state};
use crate::traits::streaming::FitPartial;
use crate::traits::{Error, Fit, Result, Transform};
use crate::util::{
    DEFAULT_MAX_OUTPUT_CELLS, check_output_cells, f64_column, replace_f64_column,
    require_f64_columns,
};
use polars::prelude::*;
use std::collections::{HashMap, HashSet};

/// Strategy used to choose bin boundaries for each column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BinStrategy {
    /// Equal-width bins spanning the training `[min, max]` range.
    Uniform,
    /// Bins holding (approximately) equal numbers of observations.
    Quantile,
    /// Bins whose boundaries are midpoints between 1-D k-means cluster centers.
    KMeans,
}

/// How each fitted column's bins are encoded in the output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum EncodeMode {
    /// Replace the column with a single `Float64` column of bin indices
    /// `0 .. n_bins-1` (nulls preserved as null).
    Ordinal,
    /// Replace the column with `n_bins` binary columns named
    /// `{column}_bin_{j}` for `j in 0..n_bins`.
    ///
    /// When duplicate bin boundaries collapse the effective bin count may be
    /// **less** than `n_bins` (see [`KBinsDiscretizer::effective_bins`]), so
    /// the number of emitted columns may be smaller than configured.
    OneHot,
    /// Like [`EncodeMode::OneHot`] but the first bin column (`j == 0`) is
    /// dropped, producing `n_bins - 1` columns to avoid multicollinearity.
    ///
    /// As with [`EncodeMode::OneHot`], when duplicate boundaries collapse the
    /// effective bin count (and thus the column count) may be **less** than
    /// `n_bins`; a column that collapses to a single bin is rejected at fit
    /// time because dropping its only bin would remove the feature entirely.
    OneHotDropFirst,
}

/// Per-column bin boundaries captured during [`Fit`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct BinEdges {
    column: String,
    /// Ascending bin boundaries; `edges.len() - 1` is the number of bins.
    /// The bin of a value `v` is the index `b` with
    /// `edges[b] <= v < edges[b + 1]` (the last bin includes its upper edge).
    edges: Vec<f64>,
}

/// Bin continuous features into `n_bins` discrete bins.
///
/// Only `Float64` columns are considered; columns of other dtypes are
/// preserved unchanged in the output. The chosen bin boundaries (`bin_edges`)
/// are learned during [`fit`](Fit::fit) and applied later by
/// [`transform`](Transform::transform). Values seen at transform time that
/// fall outside the fitted range are clipped to the nearest bin. Missing
/// values are handled per output mode: in `Ordinal` mode, `null` stays `null`
/// and non-finite inputs (`NaN`/`±Inf`) are emitted as `NaN`; in one-hot
/// modes (`OneHot` / `OneHotDropFirst`) both `null` and non-finite inputs
/// produce all-zero bin columns.
///
/// The effective number of bins for a column can be **less** than the
/// configured `n_bins` when duplicate bin boundaries collapse (heavily-tied
/// quantile data, collapsed k-means centers, or a constant column). This
/// makes the one-hot output width smaller than configured, so downstream
/// consumers should read [`effective_bins`](Self::effective_bins) per fitted
/// column rather than sizing inputs by `n_bins`.
///
/// One-hot transforms return [`Error::InvalidInput`] before allocating bin
/// columns if their combined size exceeds [`max_output_cells`](Self::max_output_cells).
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::kbins_discretizer::KBinsDiscretizer;
/// use featrs::preprocessing::kbins_discretizer::EncodeMode;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0, 4.0]));
/// let df = DataFrame::new(4, vec![col])?;
///
/// let mut kb = KBinsDiscretizer::new().n_bins(2).encode(EncodeMode::Ordinal);
/// kb.fit(df.clone())?;
/// let out = kb.transform(df)?;
/// // Two equal-width bins over [1, 4]: [1, 2.5) -> 0, [2.5, 4] -> 1.
/// assert_eq!(out.column("x")?.f64()?.get(0).unwrap(), 0.0);
/// assert_eq!(out.column("x")?.f64()?.get(3).unwrap(), 1.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KBinsDiscretizer {
    fitted: bool,
    n_bins: usize,
    strategy: BinStrategy,
    encode: EncodeMode,
    bin_edges: Option<Vec<BinEdges>>,
    /// Last serialized field, so state saved before this budget existed loads
    /// with the default in both map and positional formats.
    #[cfg_attr(feature = "serde", serde(default = "default_max_output_cells"))]
    max_output_cells: usize,
    /// Running statistics of a batched fit ([`FitPartial`]).
    #[cfg_attr(feature = "serde", serde(skip))]
    partial: Option<KBinsPartial>,
}

#[cfg(feature = "serde")]
fn default_max_output_cells() -> usize {
    DEFAULT_MAX_OUTPUT_CELLS
}

/// The running statistics of a batched fit, and the column names of the first
/// batch, which the one-hot name-collision check needs.
struct KBinsPartial {
    stats: PerColumnOnlineStatistics,
    input_names: Vec<String>,
}

impl KBinsDiscretizer {
    /// Largest `n_bins` accepted by [`BinStrategy::Uniform`] and
    /// [`BinStrategy::Quantile`].
    ///
    /// Both strategies allocate `n_bins + 1` edges per column regardless of
    /// the data, so [`fit`](Fit::fit) rejects a larger value with
    /// [`Error::InvalidInput`] before allocating. [`BinStrategy::KMeans`]
    /// produces at most one bin per distinct value and is not limited.
    pub const MAX_N_BINS: usize = 65_536;

    /// Create a new `KBinsDiscretizer`.
    ///
    /// Defaults: `n_bins = 5`, [`BinStrategy::Uniform`],
    /// [`EncodeMode::Ordinal`].
    pub fn new() -> Self {
        Self {
            fitted: false,
            n_bins: 5,
            strategy: BinStrategy::Uniform,
            encode: EncodeMode::Ordinal,
            bin_edges: None,
            max_output_cells: DEFAULT_MAX_OUTPUT_CELLS,
            partial: None,
        }
    }

    /// Set the number of bins (default: `5`).
    ///
    /// Must be at least `2`, and at most [`MAX_N_BINS`](Self::MAX_N_BINS) for
    /// [`BinStrategy::Uniform`] and [`BinStrategy::Quantile`]; an
    /// [`Error::InvalidInput`] is returned from [`fit`](Fit::fit) otherwise.
    ///
    /// Calling this after `fit` clears the fitted state, so the discretizer
    /// must be refit before `transform`, and
    /// [`effective_bins`](Self::effective_bins) returns `None` until then. A
    /// batched fit in progress keeps its batches, and the next `finalize_fit`
    /// uses the new value.
    pub fn n_bins(mut self, k: usize) -> Self {
        self.n_bins = k;
        self.clear_fitted();
        self
    }

    /// Set the bin-boundary strategy (default: [`BinStrategy::Uniform`]).
    ///
    /// Calling this after `fit` clears the fitted state, so the discretizer
    /// must be refit before `transform`, and
    /// [`effective_bins`](Self::effective_bins) returns `None` until then. A
    /// batched fit in progress drops its batches when switching to or from
    /// [`BinStrategy::Quantile`] (which keeps a t-digest per column rather
    /// than only min/max); switching between [`BinStrategy::Uniform`] and
    /// [`BinStrategy::KMeans`] preserves the batches, though `finalize_fit`
    /// still rejects `KMeans`.
    pub fn strategy(mut self, s: BinStrategy) -> Self {
        if (s == BinStrategy::Quantile) != (self.strategy == BinStrategy::Quantile) {
            self.partial = None;
        }
        self.strategy = s;
        self.clear_fitted();
        self
    }

    /// Set how bins are encoded (default: [`EncodeMode::Ordinal`]).
    ///
    /// Calling this after `fit` clears the fitted state, so the discretizer
    /// must be refit before `transform`, and
    /// [`effective_bins`](Self::effective_bins) returns `None` until then:
    /// `fit` checks the edges against the encoding, rejecting a single-bin
    /// column under [`EncodeMode::OneHotDropFirst`] and one-hot names that
    /// collide with a pass-through column. A batched fit in progress keeps its
    /// batches, and the next `finalize_fit` uses the new mode.
    pub fn encode(mut self, e: EncodeMode) -> Self {
        self.encode = e;
        self.clear_fitted();
        self
    }

    /// Set the maximum number of new `Float64` cells a one-hot transform
    /// may allocate (default [`DEFAULT_MAX_OUTPUT_CELLS`]).
    ///
    /// Only emitted bin columns count toward the limit. This applies per
    /// transform call and does not affect fitting or ordinal encoding.
    pub fn max_output_cells(mut self, n: usize) -> Self {
        self.max_output_cells = n;
        self
    }

    /// Discard the bin edges learned by the previous fit.
    fn clear_fitted(&mut self) {
        self.fitted = false;
        self.bin_edges = None;
    }

    /// Reject an `n_bins` that `fit` and a batched fit cannot use. `who` names
    /// the caller in the error.
    fn check_n_bins(&self, who: &str) -> Result<()> {
        if self.n_bins < 2 {
            return Err(Error::InvalidInput(format!(
                "{who}: n_bins must be at least 2, got {}.",
                self.n_bins
            )));
        }
        // Uniform and quantile allocate `n_bins + 1` edges per column no
        // matter how many distinct values there are, so bound them before
        // any edge builder runs. KMeans stops at the distinct-value count.
        if self.strategy != BinStrategy::KMeans && self.n_bins > Self::MAX_N_BINS {
            return Err(Error::InvalidInput(format!(
                "{who}: n_bins must be at most {} for the {:?} strategy, got {}.",
                Self::MAX_N_BINS,
                self.strategy,
                self.n_bins
            )));
        }
        Ok(())
    }

    /// Reject a strategy that cannot be fitted in batches.
    fn check_streamable(&self, who: &str) -> Result<()> {
        match self.strategy {
            BinStrategy::Uniform => Ok(()),
            BinStrategy::Quantile if cfg!(feature = "quantiles") => Ok(()),
            BinStrategy::Quantile => Err(Error::InvalidInput(format!(
                "{who}: BinStrategy::Quantile needs the `quantiles` cargo feature to be fitted \
                 in batches. Enable it, use BinStrategy::Uniform, or fit on the whole DataFrame."
            ))),
            BinStrategy::KMeans => Err(Error::InvalidInput(format!(
                "{who}: BinStrategy::KMeans cannot be fitted in batches: k-means needs every \
                 value in memory to iterate. Use BinStrategy::Uniform or BinStrategy::Quantile, \
                 or fit on the whole DataFrame."
            ))),
        }
    }

    /// The running statistics a batched fit needs for the current strategy.
    fn new_stats(&self) -> PerColumnOnlineStatistics {
        #[cfg(feature = "quantiles")]
        if self.strategy == BinStrategy::Quantile {
            return PerColumnOnlineStatistics::new_with_quantiles();
        }
        PerColumnOnlineStatistics::new()
    }

    /// The raw edges of a column from its values, or `None` when it has no
    /// non-null, finite value.
    fn raw_edges(&self, ca: &Float64Chunked) -> Option<Vec<f64>> {
        // Chunk by chunk: `ca.iter()` takes about twice as long per value.
        let finite = || {
            ca.downcast_iter()
                .flat_map(|chunk| chunk.non_null_values_iter())
                .filter(|v| v.is_finite())
        };
        // In `total_cmp` order, the order the other strategies sort by, so a
        // minimum of zero is `-0.0` when the column holds both zeros.
        let none = (f64::INFINITY, f64::NEG_INFINITY);
        let (min, max) = finite().fold(none, |(min, max), v| {
            (
                if v.total_cmp(&min).is_lt() { v } else { min },
                if v.total_cmp(&max).is_gt() { v } else { max },
            )
        });
        if (min, max) == none {
            return None;
        }
        // A constant column admits only a single bin. Give it a degenerate
        // `[min, min]` edge list so every value maps to bin 0, uniformly
        // across strategies.
        if min == max {
            return Some(vec![min, min]);
        }
        let collect = || {
            let mut values = Vec::with_capacity(ca.len() - ca.null_count());
            finite().for_each(|v| values.push(v));
            values
        };
        let k = self.n_bins;
        Some(match self.strategy {
            BinStrategy::Uniform => uniform_edges_between(min, max, k),
            BinStrategy::Quantile => {
                let mut values = collect();
                if values.len() / k < 128 {
                    // With so few values per bin, a sort is as fast.
                    values.sort_unstable_by(f64::total_cmp);
                } else {
                    let ranks = quantile_ranks(values.len(), k);
                    place_ranks(&mut values, 0, &ranks);
                }
                quantile_edges(&values, k)
            }
            BinStrategy::KMeans => {
                let mut values = collect();
                values.sort_unstable_by(f64::total_cmp);
                kmeans_edges(&values, k, 100)
            }
        })
    }

    /// The raw edges of a column with at least one finite value, from its
    /// running statistics.
    fn raw_edges_from_stats(&self, col: &OnlineStatistics) -> Result<Vec<f64>> {
        let (min, max) = (col.min(), col.max());
        // A constant column admits only a single bin, as in `fit`.
        if min == max {
            return Ok(vec![min, min]);
        }
        match self.strategy {
            BinStrategy::Uniform => Ok(uniform_edges_between(min, max, self.n_bins)),
            #[cfg(feature = "quantiles")]
            BinStrategy::Quantile => {
                let k = self.n_bins;
                let qs: Vec<f64> = (0..=k).map(|i| i as f64 / k as f64).collect();
                let mut edges = col.quantiles(&qs).ok_or_else(|| {
                    Error::Computation("KBinsDiscretizer: no quantile estimate.".into())
                })?;
                // The outer edges are the exact extremes, as in `fit`.
                edges[0] = min;
                edges[k] = max;
                Ok(edges)
            }
            // `check_streamable` rejected every other strategy.
            strategy => Err(Error::InvalidInput(format!(
                "KBinsDiscretizer.finalize_fit: {strategy:?} cannot be fitted in batches."
            ))),
        }
    }

    /// Collapse repeated boundaries of a column's raw edges and check them
    /// against the encoding. `fit` and `finalize_fit` share it.
    fn finish_edges(&self, name: &str, raw: &[f64], who: &str) -> Result<BinEdges> {
        // Collapse repeated boundaries (e.g. duplicate quantile
        // percentiles on skewed data). Kept as adjacent duplicates they
        // would create unreachable bins that leave gaps in the ordinal
        // indices and always-zero one-hot columns.
        let mut edges: Vec<f64> = Vec::with_capacity(raw.len());
        for &e in raw {
            if edges.last().is_none_or(|&l| l != e) {
                edges.push(e);
            }
        }
        // Guarantee at least two edges (one interval) so a fully
        // collapsed column still discretizes into a single bin.
        if edges.len() < 2 {
            let first = edges[0];
            edges.push(first);
        }

        // `OneHotDropFirst` would drop the only bin of a single-bin column,
        // silently removing the feature entirely. Reject that configuration
        // here instead of returning a frame with fewer columns.
        if self.encode == EncodeMode::OneHotDropFirst && edges.len() - 1 < 2 {
            return Err(Error::InvalidInput(format!(
                "{who}: column '{name}' collapses to a single bin; \
                 EncodeMode::OneHotDropFirst would drop its only bin and remove the \
                 feature entirely. Use EncodeMode::OneHot, EncodeMode::Ordinal, or \
                 remove the column."
            )));
        }
        Ok(BinEdges {
            column: name.to_owned(),
            edges,
        })
    }

    /// Check that every fitted column has the edges [`finish_edges`] leaves it:
    /// one bin, or two when the first is dropped.
    ///
    /// [`finish_edges`]: Self::finish_edges
    fn ensure_edges(&self, bins: &[BinEdges]) -> Result<()> {
        let least = if self.encode == EncodeMode::OneHotDropFirst {
            3
        } else {
            2
        };
        ensure_consistent(
            bins.iter().all(|b| b.edges.len() >= least),
            "KBinsDiscretizer",
        )
    }

    /// Reject name collisions up front: in one-hot mode `transform` replaces
    /// each discretized column with `{column}_bin_{j}` columns and passes
    /// every other column through, so a generated name equal to a
    /// pass-through column would only fail later, inside a fitted
    /// pipeline, as an opaque duplicate-column error. (Two generated names
    /// cannot collide: each ends in `_bin_<digits>`.) `input_names` are the
    /// names of every column of the fitted frame.
    fn check_name_collisions<'a>(
        &self,
        bins: &[BinEdges],
        input_names: impl Iterator<Item = &'a str>,
        cols: &[String],
        who: &str,
    ) -> Result<()> {
        if self.encode == EncodeMode::Ordinal {
            return Ok(());
        }
        let start = usize::from(self.encode == EncodeMode::OneHotDropFirst);
        let mut seen: HashSet<String> = input_names
            .filter(|n| !cols.iter().any(|c| c == n))
            .map(str::to_owned)
            .collect();
        for be in bins {
            for j in start..be.edges.len() - 1 {
                let out_name = format!("{}_bin_{j}", be.column);
                if !seen.insert(out_name.clone()) {
                    return Err(Error::InvalidInput(format!(
                        "{who}: generated column '{out_name}' collides with \
                         an input column that is passed through unchanged. Rename the \
                         conflicting input column."
                    )));
                }
            }
        }
        Ok(())
    }

    /// Number of effective bins produced for a fitted discretized column.
    ///
    /// This is `edges.len() - 1` for the column. When duplicate bin
    /// boundaries collapse (e.g. heavily-tied quantile data or collapsed
    /// k-means centers), the effective count can be **less** than the
    /// configured `n_bins`. The one-hot output width is `effective_bins` for
    /// [`EncodeMode::OneHot`] and `effective_bins - 1` for
    /// [`EncodeMode::OneHotDropFirst`] (the first bin is dropped).
    ///
    /// Returns `Some(n)` for a column that was discretized at fit time, and
    /// `None` for a column that was not discretized (non-`Float64` or not
    /// present in the fitted data) or if the transformer has not been fitted
    /// yet. Consumers that size inputs by `n_bins` should use this instead.
    pub fn effective_bins(&self, column: &str) -> Option<usize> {
        self.bin_edges
            .as_ref()?
            .iter()
            .find(|b| b.column == column)
            .and_then(|b| b.edges.len().checked_sub(1))
    }
}

impl Default for KBinsDiscretizer {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute the bin index of a finite `v` given ascending `edges`.
///
/// `edges` has `n_bins + 1` entries. The returned index is in
/// `0 .. n_bins`, with values below the first edge or above the last edge
/// clipped to the nearest bin.
fn bin_index(edges: &[f64], v: f64) -> usize {
    let n_bins = edges.len() - 1;
    let count = edges.partition_point(|&e| e <= v);
    (count.saturating_sub(1)).clamp(0, n_bins - 1)
}

/// Build equal-width bin edges over a column's `min` and `max`.
///
/// `edges[i] = min + (max - min) * i / k`. For a constant column
/// (`min == max`) every edge equals `min`, which yields a single effective
/// bin. The endpoints are pinned to the exact observed `min`/`max`: without
/// it `min + (max - min) * k / k` can round off `max` (e.g. `min=3.0`,
/// `max=6.7`, `k=3` yields `6.700000000000001`), breaking the
/// inclusive-last-bin contract documented on [`BinEdges`].
fn uniform_edges_between(min: f64, max: f64, k: usize) -> Vec<f64> {
    let span = max - min;
    let mut edges: Vec<f64> = (0..=k)
        .map(|i| {
            let t = i as f64 / k as f64;
            if span.is_finite() {
                exact_uniform_edge(min, max, span, i as f64, k as f64).unwrap_or(min + span * t)
            } else {
                // A finite column whose span overflows: the weighted form stays finite.
                min * (1.0 - t) + max * t
            }
        })
        .collect();
    // Pin the endpoints so the last edge is exactly the observed maximum
    // (`span * k / k` does not always round back to `span`).
    edges[0] = min;
    edges[k] = max;
    edges
}

/// `min + (max - min) * i / k`, rounded so that a boundary which is exactly
/// representable comes out exactly (#643). The rounding errors of `max - min`,
/// `span * i` and `/ k` are recovered exactly (two-sum, `mul_add`) and added
/// back before the final rounding; `span * (i / k)` and `(span * i) / k` each
/// round an intermediate and can land one ulp off an exact boundary. `None`
/// when `span * i` overflows.
fn exact_uniform_edge(min: f64, max: f64, span: f64, i: f64, k: f64) -> Option<f64> {
    let product = span * i;
    if !product.is_finite() {
        return None;
    }
    // Fast2Sum ordered by magnitude: the two-sum's `span - max` overflows when `min` is
    // near `-f64::MAX`, this form does not.
    let span_err = if max.abs() >= min.abs() {
        -min - (span - max)
    } else {
        max - (span + min)
    };
    let product_err = span.mul_add(i, -product) + span_err * i;
    let quotient = product / k;
    // Exact: the remainder of a correctly rounded quotient is representable.
    let remainder = (-quotient).mul_add(k, product);
    let correction = (remainder + product_err) / k;
    let head = min + quotient;
    let b = head - min;
    let head_err = (min - (head - b)) + (quotient - b);
    Some(head + (head_err + correction)).filter(|edge| edge.is_finite())
}

/// Where the `i / k` quantile of `n` sorted values falls: `rem / k` of the way
/// from rank `lo` to the next. `(lo, rem)`.
fn quantile_position(i: usize, n: usize, k: usize) -> (usize, usize) {
    let pos = (i as u128) * ((n - 1) as u128);
    ((pos / k as u128) as usize, (pos % k as u128) as usize)
}

/// Every rank that [`quantile_edges`] reads, ascending. Needs `n > k`, which
/// puts neighboring quantiles at least one rank apart.
fn quantile_ranks(n: usize, k: usize) -> Vec<usize> {
    let mut ranks: Vec<usize> = (0..=k)
        .flat_map(|i| {
            let (lo, rem) = quantile_position(i, n, k);
            [lo, lo + usize::from(rem > 0)]
        })
        .collect();
    ranks.dedup();
    ranks
}

/// Reorder `values` so that each of the ascending `ranks` holds what a full
/// sort would put there. `values[0]` has rank `base`.
fn place_ranks(values: &mut [f64], base: usize, ranks: &[usize]) {
    let Some(&rank) = ranks.get(ranks.len() / 2) else {
        return;
    };
    let (below, _, above) = values.select_nth_unstable_by(rank - base, f64::total_cmp);
    place_ranks(below, base, &ranks[..ranks.len() / 2]);
    place_ranks(above, rank + 1, &ranks[ranks.len() / 2 + 1..]);
}

/// Build equal-population bin edges over `values` in which every rank of
/// [`quantile_ranks`] is in its sorted place.
///
/// `edges[i]` is the `i / k` quantile, interpolated between the two nearest
/// elements. The position is computed in integer arithmetic
/// (`i * (n - 1) / k`) so a boundary that falls exactly on an observation is
/// that observation bit-for-bit. Going through a percentage first
/// (`(100 * i / k) / 100 * (n - 1)`) rounds e.g. the 7th of 25 boundaries
/// over 26 points up to `7.000000000000001`, pushing the value 7 into the
/// preceding bin (#494).
fn quantile_edges(sorted: &[f64], k: usize) -> Vec<f64> {
    let n = sorted.len();
    (0..=k)
        .map(|i| {
            let (lo, rem) = quantile_position(i, n, k);
            if rem == 0 {
                sorted[lo]
            } else {
                let frac = rem as f64 / k as f64;
                sorted[lo] * (1.0 - frac) + sorted[lo + 1] * frac
            }
        })
        .collect()
}

/// Turn a set of sorted distinct cluster centers into bin edges.
///
/// The outer edges are the training minimum and maximum (so out-of-range
/// transform values clip to the first/last bin); interior edges are
/// midpoints between adjacent centers.
fn edges_from_centers(values: &[f64], centers: &[f64]) -> Vec<f64> {
    let min = values[0];
    let max = values[values.len() - 1];
    if centers.len() == 1 {
        return vec![min, max];
    }
    let mut edges = Vec::with_capacity(centers.len() + 1);
    edges.push(min);
    for pair in centers.windows(2) {
        let mid = (pair[0] + pair[1]) / 2.0;
        // Halve first when the sum of two finite centers overflows.
        edges.push(if mid.is_finite() {
            mid
        } else {
            pair[0] / 2.0 + pair[1] / 2.0
        });
    }
    edges.push(max);
    edges
}

/// Distance from `v` to center `c`, as k-means ranks it.
///
/// The exact distance when it is finite. When `v - c` overflows, the halved
/// distance, ranked after every finite one (halving would round subnormals,
/// so it is only the fallback). For a fixed `v` the rank never increases as
/// `c` rises toward `v` and never decreases as `c` moves past it, because
/// rounded subtraction and halving are monotone; [`NearestCenter`] relies on
/// that.
fn center_distance(v: f64, c: f64) -> (bool, f64) {
    let full = (v - c).abs();
    if full.is_finite() {
        (false, full)
    } else {
        (true, (v / 2.0 - c / 2.0).abs())
    }
}

/// Nearest-center lookup for one Lloyd iteration in `O(log k)` per value.
///
/// It returns what a scan of every center in index order with a strict `<`
/// returns: the lowest-index center among those at the smallest
/// [`center_distance`]. The centers are searched in ascending order. The
/// smallest distance is at the last center below `v` or the first one at or
/// above it, and every center tied with it sits in one contiguous run of the
/// ascending order, found by binary search. Lloyd updates usually keep the
/// centers ascending, so the run's first position is the answer. Rounded means
/// can still leave a center past its neighbor (many copies of `0.1` average to
/// a few ulps above a neighboring singleton `0.1 + 1 ulp`), and then a
/// min-index segment tree over the sort order finds the lowest index in the run.
struct NearestCenter {
    /// Center values, ascending.
    sorted: Vec<f64>,
    /// Bottom-up segment tree of the minimum original center index over
    /// positions of `sorted`: leaves at `k..2k`. Empty when the centers were
    /// already ascending, so position and index agree.
    min_index: Vec<usize>,
}

impl NearestCenter {
    fn new(centers: &[f64]) -> Self {
        if centers.windows(2).all(|w| w[0] <= w[1]) {
            return Self {
                sorted: centers.to_vec(),
                min_index: Vec::new(),
            };
        }
        let k = centers.len();
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by(|&a, &b| centers[a].total_cmp(&centers[b]));
        let mut min_index = vec![0; 2 * k];
        min_index[k..].copy_from_slice(&order);
        for p in (1..k).rev() {
            min_index[p] = min_index[2 * p].min(min_index[2 * p + 1]);
        }
        Self {
            sorted: order.iter().map(|&i| centers[i]).collect(),
            min_index,
        }
    }

    /// Index of the center nearest to `v`, ties to the lowest index.
    fn nearest(&self, v: f64) -> usize {
        let sorted = &self.sorted;
        // Distances fall over `sorted[..split]` and rise over `sorted[split..]`.
        let split = sorted.partition_point(|&c| c < v);
        let below = split.checked_sub(1).map(|p| center_distance(v, sorted[p]));
        let above = sorted.get(split).map(|&c| center_distance(v, c));
        let best = match (below, above) {
            (Some(b), Some(a)) => {
                if a < b {
                    a
                } else {
                    b
                }
            }
            (Some(d), None) | (None, Some(d)) => d,
            // `NearestCenter` is never built without centers.
            (None, None) => return 0,
        };
        let first = if below == Some(best) {
            sorted[..split].partition_point(|&c| center_distance(v, c) > best)
        } else {
            split
        };
        if self.min_index.is_empty() {
            return first;
        }
        let end = if above == Some(best) {
            split + sorted[split..].partition_point(|&c| center_distance(v, c) <= best)
        } else {
            split
        };
        self.min_index_in(first, end)
    }

    /// Lowest original index over sorted positions `lo..hi` (non-empty).
    fn min_index_in(&self, lo: usize, hi: usize) -> usize {
        let k = self.sorted.len();
        let (mut lo, mut hi) = (lo + k, hi + k);
        let mut best = usize::MAX;
        while lo < hi {
            if lo & 1 == 1 {
                best = best.min(self.min_index[lo]);
                lo += 1;
            }
            if hi & 1 == 1 {
                hi -= 1;
                best = best.min(self.min_index[hi]);
            }
            lo /= 2;
            hi /= 2;
        }
        best
    }
}

/// Run 1-D Lloyd k-means over sorted `values` and return the resulting bin
/// edges.
///
/// If the data has fewer distinct values than `k` requested centers, one bin
/// per distinct value is produced, so the iteration only runs with fewer
/// centers than values and allocates nothing larger than `values`.
/// Convergence is bounded by `max_iter` iterations, each `O(n + k log n)` in
/// [`lloyd_ranges`] or, when that does not apply, `O(n log k)` in
/// [`lloyd_scan`]; centers that collapse together (possible when values
/// are tightly clustered) are merged via deduplication of the final sorted
/// centers, so the effective number of bins may be less than `k`.
fn kmeans_edges(values: &[f64], k: usize, max_iter: usize) -> Vec<f64> {
    let mut distinct = values.to_vec();
    distinct.dedup();
    let nd = distinct.len();

    // Fewer distinct training values than requested centers: one bin per
    // distinct value.
    if nd <= k {
        return edges_from_centers(values, &distinct);
    }

    // Seed centers at evenly spaced ranks within the distinct values. The rank
    // is computed in `u128` so `i * (nd - 1)` cannot overflow.
    let seeds: Vec<f64> = (0..k)
        .map(|i| distinct[((i as u128 * (nd - 1) as u128) / (k - 1) as u128) as usize])
        .collect();
    drop(distinct);

    let mut centers = lloyd_ranges(values, &seeds, max_iter)
        .unwrap_or_else(|| lloyd_scan(values, seeds, max_iter));
    centers.sort_by(|a, b| a.total_cmp(b));
    centers.dedup();
    edges_from_centers(values, &centers)
}

/// Lloyd iterations that keep each cluster as one range of the sorted
/// `values`, with the same centers, bit for bit, as [`lloyd_scan`].
///
/// While the centers ascend, each further from the next than the rounding of
/// any distance, the values nearest to center `c` or a lower one are a prefix
/// of `values`, and comparing `c` with its upper neighbor finds the end of it.
/// `None` when the centers come closer than that or something overflows.
fn lloyd_ranges(values: &[f64], seeds: &[f64], max_iter: usize) -> Option<Vec<f64>> {
    let (min, max) = (values[0], values[values.len() - 1]);
    let mut centers = seeds.to_vec();
    // Cluster `c` is `values[ends[c - 1]..ends[c]]`.
    let mut ends: Vec<usize> = Vec::new();
    for _ in 0..max_iter {
        // No distance exceeds `reach`, so each rounds by at most `EPSILON / 2`
        // of it. A rounded mean can lie just outside `min..=max`.
        let reach = max.max(centers[centers.len() - 1]) - min.min(centers[0]);
        let gap = 4.0 * f64::EPSILON * reach;
        if !reach.is_finite() || !centers.windows(2).all(|c| c[1] - c[0] > gap) {
            return None;
        }

        let mut next = Vec::with_capacity(centers.len());
        let mut start = 0;
        for c in centers.windows(2) {
            // A tie goes to the lower center.
            start += values[start..].partition_point(|v| (v - c[0]).abs() <= (v - c[1]).abs());
            next.push(start);
        }
        next.push(values.len());
        if next == ends {
            break;
        }
        ends = next;

        let mut start = 0;
        for (center, &end) in centers.iter_mut().zip(&ends) {
            let cluster = &values[start..end];
            start = end;
            // An empty cluster keeps its center.
            if cluster.is_empty() {
                continue;
            }
            // From the first value up, as `update_centers` adds them. Taking
            // the difference of two prefix sums would round differently.
            *center = cluster.iter().fold(0.0, |sum, v| sum + v) / cluster.len() as f64;
            if !center.is_finite() {
                return None;
            }
        }
    }
    Some(centers)
}

/// Lloyd iterations that look up the nearest center of every value. Correct
/// for any finite centers, in any order.
fn lloyd_scan(values: &[f64], mut centers: Vec<f64>, max_iter: usize) -> Vec<f64> {
    let mut assignment: Vec<usize> = Vec::new();
    for iter in 0..max_iter {
        let nearest = NearestCenter::new(&centers);
        let next: Vec<usize> = values.iter().map(|&v| nearest.nearest(v)).collect();
        // The initial `assignment` is empty; the first iteration must always
        // be treated as a change (otherwise an all-center-0 first pass would
        // look "converged" and skip the center update entirely).
        let changed = iter == 0 || next != assignment;
        assignment = next;
        if !changed {
            break;
        }
        update_centers(values, &assignment, &mut centers);
    }
    centers
}

/// Move each non-empty cluster's center to the mean of its values; an empty
/// cluster keeps its center. `O(n + k)`.
fn update_centers(values: &[f64], assignment: &[usize], centers: &mut [f64]) {
    let k = centers.len();
    let mut sums = vec![0.0f64; k];
    let mut counts = vec![0usize; k];
    for (&v, &ci) in values.iter().zip(assignment) {
        sums[ci] += v;
        counts[ci] += 1;
    }
    let mut overflowed = vec![false; k];
    let mut any_overflowed = false;
    for (ci, c) in centers.iter_mut().enumerate() {
        if counts[ci] == 0 {
            continue;
        }
        *c = sums[ci] / counts[ci] as f64;
        if !c.is_finite() {
            overflowed[ci] = true;
            any_overflowed = true;
        }
    }
    if !any_overflowed {
        return;
    }
    // The sum of finite values overflowed: take the mean as a running convex
    // combination, which stays finite. One pass serves every such cluster.
    let mut running = vec![(0.0f64, 0.0f64); k];
    for (&v, &ci) in values.iter().zip(assignment) {
        if overflowed[ci] {
            let (mean, n) = &mut running[ci];
            *n += 1.0;
            *mean = *mean * ((*n - 1.0) / *n) + v / *n;
        }
    }
    for (ci, c) in centers.iter_mut().enumerate() {
        if overflowed[ci] {
            *c = running[ci].0;
        }
    }
}

impl Fit<DataFrame> for KBinsDiscretizer {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Reset at the top so a failed re-fit cannot leave stale state.
        self.fitted = false;
        self.bin_edges = None;
        self.partial = None;

        if x.height() == 0 || x.width() == 0 {
            return Err(Error::InvalidInput(
                "KBinsDiscretizer.fit received an empty DataFrame (0 rows or 0 columns). \
                 Provide at least 1 row and 1 column."
                    .into(),
            ));
        }
        self.check_n_bins("KBinsDiscretizer.fit")?;

        let cols = require_f64_columns(&x, "KBinsDiscretizer")?;
        let mut bins = Vec::with_capacity(cols.len());

        for name in &cols {
            let ca = f64_column(&x, name, "KBinsDiscretizer", "fit")?;
            let raw = self.raw_edges(ca).ok_or_else(|| {
                Error::Computation(format!(
                    "KBinsDiscretizer.fit: column '{name}' has no non-null, finite values. \
                     Cannot discretize an all-null or all-NaN column. Impute first or drop the column."
                ))
            })?;
            bins.push(self.finish_edges(name, &raw, "KBinsDiscretizer.fit")?);
        }

        self.check_name_collisions(
            &bins,
            x.get_column_names().iter().map(|n| n.as_str()),
            &cols,
            "KBinsDiscretizer.fit",
        )?;

        self.bin_edges = Some(bins);
        self.fitted = true;
        Ok(())
    }
}

/// Batched fit. With [`BinStrategy::Uniform`] the edges come from the exact
/// minimum and maximum over every batch, so they are bit for bit those of
/// `fit` on the concatenated batches. With [`BinStrategy::Quantile`] the edges
/// come from a
/// [t-digest](https://github.com/tdunning/t-digest)
/// per column and need the `quantiles` cargo feature. Quantile estimates are
/// approximate: the error is smallest near the tails, and typically within
/// about one percent of the rank in the middle of the distribution, so each
/// interior edge is the value at a rank within about 1% of the exact one and
/// each bin holds about `1 / n_bins` of the rows, plus or minus that rank
/// error at both of its edges. The outer edges are the exact minimum and
/// maximum. Every other rule of `fit` applies: `n_bins` is validated before
/// any batch is read, a constant column gets a single bin, repeated edges are
/// collapsed, `OneHotDropFirst` rejects a column that collapses to one bin,
/// and a column with no finite value is an error. Differences from `fit`:
///
/// * [`BinStrategy::KMeans`] is rejected with [`Error::InvalidInput`]:
///   k-means iterates over every value, which a stream does not keep.
/// * Without the `quantiles` feature [`BinStrategy::Quantile`] is rejected
///   with [`Error::InvalidInput`] as well.
/// * The quantile edges depend on the order of the batches.
/// * They differ from `fit` even for one batch: the digest places each value at the middle of
///   its rank interval where `fit` interpolates between order statistics, so on a column of up
///   to about fifty values an edge can be off by up to `0.5 / n` in rank for `n` values (the
///   quartiles of `1..=5` are `1.75` and `4.25`, where `fit` gives `2` and `4`). From about a
///   hundred values the digest compresses and the error is the one stated above.
/// * The digest keeps about 100 centroids, so with `n_bins` near or above that
///   the edges between centroids are interpolated and lose resolution. On
///   heavily tied data an estimated edge can fall just off a tied value where
///   `fit`'s lands on it, so [`effective_bins`](KBinsDiscretizer::effective_bins)
///   can differ from `fit`'s.
/// * In the one-hot encodings the name-collision check reads the column names
///   of the first batch; a pass-through column that only a later batch holds
///   is not checked.
/// * Memory is bounded: O(1) per column for `Uniform`, and about 100 centroids
///   and a buffer of 500 values per column for `Quantile`.
///
/// ```rust
/// use featrs::prelude::*;
/// use polars::prelude::*;
///
/// let mut kb = KBinsDiscretizer::new().n_bins(2);
/// kb.partial_fit(df!("x" => [1.0, 2.0])?)?;
/// kb.partial_fit(df!("x" => [3.0, 4.0])?)?;
/// kb.finalize_fit()?;
/// // Two equal-width bins over [1, 4]: [1, 2.5) -> 0, [2.5, 4] -> 1.
/// let out = kb.transform(df!("x" => [2.0, 3.0])?)?;
/// assert_eq!(out.column("x")?.f64()?.get(0), Some(0.0));
/// assert_eq!(out.column("x")?.f64()?.get(1), Some(1.0));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
impl FitPartial<DataFrame> for KBinsDiscretizer {
    fn partial_fit(&mut self, x: DataFrame) -> Result<()> {
        const WHO: &str = "KBinsDiscretizer.partial_fit";
        if x.height() == 0 {
            return Ok(());
        }
        self.check_n_bins(WHO)?;
        self.check_streamable(WHO)?;
        match &mut self.partial {
            Some(partial) => partial.stats.add_batch(&x, WHO)?,
            None => {
                let mut stats = self.new_stats();
                stats.add_batch(&x, WHO)?;
                let input_names = x
                    .get_column_names()
                    .iter()
                    .map(|n| n.as_str().to_owned())
                    .collect();
                self.partial = Some(KBinsPartial { stats, input_names });
            }
        }
        self.fitted = false;
        self.bin_edges = None;
        Ok(())
    }

    fn finalize_fit(&mut self) -> Result<()> {
        const WHO: &str = "KBinsDiscretizer.finalize_fit";
        self.fitted = false;
        self.bin_edges = None;
        let stats = require_started(self.partial.as_ref().map(|p| &p.stats), "KBinsDiscretizer")?;
        self.check_n_bins(WHO)?;
        self.check_streamable(WHO)?;

        let mut cols = Vec::with_capacity(stats.iter().count());
        let mut bins = Vec::with_capacity(cols.capacity());
        for (name, col) in stats.iter() {
            if col.count() == 0 {
                return Err(Error::Computation(format!(
                    "{WHO}: column '{name}' has no non-null, finite values. \
                     Cannot discretize an all-null or all-NaN column. Impute first or drop the column."
                )));
            }
            let raw = self.raw_edges_from_stats(col)?;
            bins.push(self.finish_edges(name, &raw, WHO)?);
            cols.push(name.to_owned());
        }
        if let Some(partial) = &self.partial {
            self.check_name_collisions(
                &bins,
                partial.input_names.iter().map(String::as_str),
                &cols,
                WHO,
            )?;
        }

        self.bin_edges = Some(bins);
        self.fitted = true;
        Ok(())
    }

    fn reset_partial_fit(&mut self) {
        self.fitted = false;
        self.bin_edges = None;
        self.partial = None;
    }
}

impl Transform<DataFrame> for KBinsDiscretizer {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        let bins = fitted_state(
            self.fitted,
            self.bin_edges.as_ref(),
            "KBinsDiscretizer",
            "transform",
        )?;
        self.ensure_edges(bins)?;
        // The one-hot modes walk the input columns, so a fitted column that is
        // absent would never be visited and would vanish from the output.
        // Reject it up front in every mode, as Ordinal already did.
        if let Some(missing) = bins.iter().find(|b| x.column(&b.column).is_err()) {
            return Err(Error::InvalidInput(format!(
                "KBinsDiscretizer.transform: column '{}' not found",
                missing.column
            )));
        }

        match self.encode {
            EncodeMode::Ordinal => {
                let mut out = x;
                for be in bins {
                    let edges = be.edges.clone();
                    replace_f64_column(
                        &mut out,
                        &be.column,
                        "KBinsDiscretizer",
                        "transform",
                        |v| {
                            if v.is_finite() {
                                bin_index(&edges, v) as f64
                            } else {
                                f64::NAN
                            }
                        },
                    )?;
                }
                Ok(out)
            }
            EncodeMode::OneHot | EncodeMode::OneHotDropFirst => {
                let by_name: HashMap<&str, &BinEdges> =
                    bins.iter().map(|b| (b.column.as_str(), b)).collect();
                let start = usize::from(self.encode == EncodeMode::OneHotDropFirst);
                // Every fitted column is present (checked above), so the
                // emitted width follows from the fitted edges alone.
                let width = bins
                    .iter()
                    .try_fold(0usize, |width, be| {
                        width.checked_add(be.edges.len().saturating_sub(1 + start))
                    })
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "KBinsDiscretizer: one-hot output column count overflows.".into(),
                        )
                    })?;
                check_output_cells("KBinsDiscretizer", x.height(), width, self.max_output_cells)?;
                let mut out_cols: Vec<Column> = Vec::new();

                for col in x.columns() {
                    let name = col.name();
                    let Some(be) = by_name.get(name.as_str()) else {
                        // Non-discretized column: pass through unchanged.
                        out_cols.push(col.clone());
                        continue;
                    };
                    let ca = col.as_materialized_series().f64().map_err(|e| {
                        Error::InvalidInput(format!(
                            "KBinsDiscretizer.transform: column '{name}' has dtype {}; expected Float64. {e}",
                            col.dtype()
                        ))
                    })?;
                    let n_bins = be.edges.len() - 1;
                    // Bin each row once and set its indicator, instead of
                    // one binary search per row for every output bin.
                    let mut indicators = vec![vec![0.0f64; ca.len()]; n_bins.saturating_sub(start)];
                    for (i, value) in ca.iter().enumerate() {
                        if let Some(v) = value
                            && v.is_finite()
                        {
                            let j = bin_index(&be.edges, v);
                            if j >= start {
                                indicators[j - start][i] = 1.0;
                            }
                        }
                    }
                    for (j, values) in (start..n_bins).zip(indicators) {
                        let col_name = format!("{name}_bin_{j}");
                        out_cols
                            .push(Float64Chunked::from_vec(col_name.into(), values).into_column());
                    }
                }

                DataFrame::new(x.height(), out_cols).map_err(|e| Error::Computation(e.to_string()))
            }
        }
    }
}

impl FeatureNamesOut for KBinsDiscretizer {
    /// Ordinal mode keeps the input names; one-hot modes replace each fitted
    /// column in place with `{column}_bin_{j}` and pass the rest through.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        let bins = fitted_state(
            self.fitted,
            self.bin_edges.as_ref(),
            "KBinsDiscretizer",
            "feature_names_out",
        )?;
        self.ensure_edges(bins)?;
        // `transform` errors in every mode when a fitted column is missing.
        let required: Vec<String> = bins.iter().map(|b| b.column.clone()).collect();
        ensure_required_present(input_columns, &required, "KBinsDiscretizer")?;
        match self.encode {
            EncodeMode::Ordinal => Ok(input_columns.to_vec()),
            EncodeMode::OneHot | EncodeMode::OneHotDropFirst => {
                let by_name: HashMap<&str, &BinEdges> =
                    bins.iter().map(|b| (b.column.as_str(), b)).collect();
                let start = usize::from(self.encode == EncodeMode::OneHotDropFirst);
                let mut out = Vec::with_capacity(input_columns.len());
                for name in input_columns {
                    match by_name.get(name.as_str()) {
                        Some(be) => {
                            for j in start..be.edges.len() - 1 {
                                out.push(format!("{name}_bin_{j}"));
                            }
                        }
                        None => out.push(name.clone()),
                    }
                }
                Ok(out)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    proptest::proptest! {
        /// Each one-hot row sets exactly the indicator of the bin that
        /// ordinal mode assigns, and no indicator for a null or a non-finite
        /// value.
        #[test]
        fn prop_onehot_agrees_with_ordinal(
            df in crate::property_test_support::any_dataframe(1usize..3, 2usize..40),
            n_bins in 2usize..6,
            drop_first in proptest::bool::ANY,
        ) {
            let mut ordinal = KBinsDiscretizer::new().n_bins(n_bins);
            if ordinal.fit(df.clone()).is_err() {
                return Ok(());
            }
            let mode = if drop_first { EncodeMode::OneHotDropFirst } else { EncodeMode::OneHot };
            let mut onehot = KBinsDiscretizer::new().n_bins(n_bins).encode(mode);
            let Ok(()) = onehot.fit(df.clone()) else {
                return Ok(());
            };
            let ordinal_out = ordinal.transform(df.clone()).unwrap();
            let onehot_out = onehot.transform(df.clone()).unwrap();
            let start = usize::from(drop_first);
            for name in df.get_column_names() {
                let bins = ordinal_out.column(name).unwrap().f64().unwrap();
                let indicators: Vec<(usize, Vec<Option<f64>>)> = onehot_out
                    .columns()
                    .iter()
                    .filter_map(|c| {
                        let j = c.name().strip_prefix(&format!("{name}_bin_"))?.parse().ok()?;
                        Some((j, c.f64().unwrap().iter().collect()))
                    })
                    .collect();
                proptest::prop_assert!(indicators.iter().all(|(j, _)| *j >= start));
                for (i, bin) in bins.iter().enumerate() {
                    for (j, values) in &indicators {
                        let hot = bin.is_some_and(|b| b.is_finite() && b as usize == *j);
                        proptest::prop_assert_eq!(values[i], Some(if hot { 1.0 } else { 0.0 }));
                    }
                }
            }
        }
    }

    #[test]
    fn test_uniform_edges_stay_ascending_when_the_scaled_span_overflows() {
        let edges = uniform_edges_between(0.0, 1e308, 5);
        assert!(edges.iter().all(|e| e.is_finite()), "{edges:?}");
        assert!(edges.windows(2).all(|w| w[0] < w[1]), "{edges:?}");
        assert_eq!(edges[0], 0.0);
        assert_eq!(edges[5], 1e308);
    }

    fn make_df(values: &[f64]) -> DataFrame {
        let col = Column::from(Series::new("x".into(), values));
        DataFrame::new(values.len(), vec![col]).unwrap()
    }

    fn col_vals(df: &DataFrame, name: &str) -> Vec<Option<f64>> {
        df.column(name).unwrap().f64().unwrap().iter().collect()
    }

    /// #222: every encode mode rejects a frame missing a fitted column.
    #[test]
    fn test_transform_rejects_missing_fitted_column_in_every_mode() {
        let df = DataFrame::new(
            4,
            vec![
                Column::from(Series::new("x".into(), &[0.0f64, 1.0, 2.0, 3.0])),
                Column::from(Series::new("y".into(), &[5.0f64, 6.0, 7.0, 8.0])),
            ],
        )
        .unwrap();
        for mode in [
            EncodeMode::Ordinal,
            EncodeMode::OneHot,
            EncodeMode::OneHotDropFirst,
        ] {
            let mut kb = KBinsDiscretizer::new().n_bins(2).encode(mode);
            kb.fit(df.clone()).unwrap();
            match kb.transform(df.select(["y"]).unwrap()).unwrap_err() {
                Error::InvalidInput(msg) => assert!(msg.contains("'x' not found"), "{msg}"),
                other => panic!("expected InvalidInput for {mode:?}, got {other:?}"),
            }
            assert!(matches!(
                kb.feature_names_out(&["y".to_string()]),
                Err(Error::InvalidInput(_))
            ));
        }
    }

    fn onehot_kb() -> KBinsDiscretizer {
        KBinsDiscretizer::new()
            .n_bins(2)
            .strategy(BinStrategy::Uniform)
            .encode(EncodeMode::OneHot)
    }

    #[test]
    fn test_onehot_rejects_generated_name_colliding_with_passthrough_column() {
        let x = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0, 4.0]));
        let passthrough = Column::from(Series::new("x_bin_0".into(), &["a", "b", "c", "d"]));
        let df = DataFrame::new(4, vec![x, passthrough]).unwrap();
        let mut kb = onehot_kb();
        let err = kb.fit(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref m) if m.contains("'x_bin_0'")),
            "{err}"
        );
        assert!(!kb.fitted);
    }

    #[test]
    fn test_onehot_drop_first_skips_the_dropped_name() {
        // `x_bin_0` is dropped under OneHotDropFirst, so a pass-through column
        // with that name does not collide.
        let x = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0, 4.0]));
        let passthrough = Column::from(Series::new("x_bin_0".into(), &["a", "b", "c", "d"]));
        let df = DataFrame::new(4, vec![x, passthrough]).unwrap();
        let mut kb = onehot_kb().encode(EncodeMode::OneHotDropFirst);
        kb.fit(df.clone()).unwrap();
        let out = kb.transform(df).unwrap();
        assert!(out.column("x_bin_1").is_ok());
        assert!(out.column("x_bin_0").is_ok());
    }

    #[test]
    fn test_onehot_discretized_column_named_like_a_bin_does_not_collide() {
        // Both columns are discretized and replaced by their own bins, so the
        // input `x_bin_0` is not in the output and nothing collides.
        let x = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0, 4.0]));
        let y = Column::from(Series::new("x_bin_0".into(), &[1.0_f64, 2.0, 3.0, 4.0]));
        let df = DataFrame::new(4, vec![x, y]).unwrap();
        let mut kb = onehot_kb();
        kb.fit(df.clone()).unwrap();
        let out = kb.transform(df).unwrap();
        assert_eq!(out.width(), 4);
    }

    #[test]
    fn test_uniform_ordinal_two_bins() {
        let df = make_df(&[1.0, 2.0, 3.0, 4.0]);
        let mut kb = KBinsDiscretizer::new()
            .n_bins(2)
            .strategy(BinStrategy::Uniform)
            .encode(EncodeMode::Ordinal);
        kb.fit(df.clone()).unwrap();
        let out = kb.transform(df).unwrap();
        // edges: [1.0, 2.5, 4.0] -> [0, 0, 1, 1]
        assert_eq!(
            col_vals(&out, "x"),
            vec![Some(0.0), Some(0.0), Some(1.0), Some(1.0)]
        );
    }

    #[test]
    fn test_uniform_ordinal_out_of_range_clips() {
        let mut kb = KBinsDiscretizer::new()
            .n_bins(2)
            .encode(EncodeMode::Ordinal);
        kb.fit(make_df(&[1.0, 2.0, 3.0, 4.0])).unwrap();
        // Transform values outside the fitted [1, 4] range clip to nearest bin.
        let out = kb.transform(make_df(&[0.0, 1.5, 3.5, 100.0])).unwrap();
        assert_eq!(
            col_vals(&out, "x"),
            vec![Some(0.0), Some(0.0), Some(1.0), Some(1.0)]
        );
    }

    #[test]
    fn test_quantile_ordinal_equal_population() {
        let df = make_df(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let mut kb = KBinsDiscretizer::new()
            .n_bins(3)
            .strategy(BinStrategy::Quantile)
            .encode(EncodeMode::Ordinal);
        kb.fit(df.clone()).unwrap();
        let out = kb.transform(df).unwrap();
        // Equal-population bins over 6 points -> 2 per bin.
        assert_eq!(
            col_vals(&out, "x"),
            vec![
                Some(0.0),
                Some(0.0),
                Some(1.0),
                Some(1.0),
                Some(2.0),
                Some(2.0)
            ]
        );
    }

    #[test]
    fn test_quantile_skewed_duplicate_edges_collapse() {
        // Heavily skewed data: many zeros make repeated (duplicate) quantile
        // boundaries. These must collapse so no bin is unreachable and the
        // ordinal indices stay contiguous.
        let df = make_df(&[0.0, 0.0, 0.0, 0.0, 1.0, 2.0]);
        let mut kb = KBinsDiscretizer::new()
            .n_bins(3)
            .strategy(BinStrategy::Quantile)
            .encode(EncodeMode::Ordinal);
        kb.fit(df.clone()).unwrap();
        let out = kb.transform(df).unwrap();
        // Duplicate edges collapse to 2 effective bins: zeros -> 0, 1/2 -> 1.
        assert_eq!(
            col_vals(&out, "x"),
            vec![
                Some(0.0),
                Some(0.0),
                Some(0.0),
                Some(0.0),
                Some(1.0),
                Some(1.0)
            ]
        );
    }

    #[test]
    fn test_kmeans_ordinal_two_clusters() {
        let df = make_df(&[0.0, 0.0, 1.0, 10.0, 10.0, 11.0]);
        let mut kb = KBinsDiscretizer::new()
            .n_bins(2)
            .strategy(BinStrategy::KMeans)
            .encode(EncodeMode::Ordinal);
        kb.fit(df.clone()).unwrap();
        let out = kb.transform(df).unwrap();
        // Two tight clusters separate cleanly into the two bins.
        assert_eq!(
            col_vals(&out, "x"),
            vec![
                Some(0.0),
                Some(0.0),
                Some(0.0),
                Some(1.0),
                Some(1.0),
                Some(1.0)
            ]
        );
    }

    #[test]
    fn test_onehot_creates_bin_columns() {
        let col = Column::from(Series::new("x".into(), &[1.0_f64, 3.0, 5.0]));
        let df = DataFrame::new(3, vec![col]).unwrap();
        let mut kb = KBinsDiscretizer::new()
            .n_bins(3)
            .strategy(BinStrategy::Uniform)
            .encode(EncodeMode::OneHot);
        kb.fit(df.clone()).unwrap();
        let out = kb.transform(df).unwrap();
        // 1 -> bin 0 (x_bin_0 = 1, others 0), etc.
        assert_eq!(out.width(), 3);
        assert_eq!(
            col_vals(&out, "x_bin_0"),
            vec![Some(1.0), Some(0.0), Some(0.0)]
        );
        assert_eq!(
            col_vals(&out, "x_bin_1"),
            vec![Some(0.0), Some(1.0), Some(0.0)]
        );
        assert_eq!(
            col_vals(&out, "x_bin_2"),
            vec![Some(0.0), Some(0.0), Some(1.0)]
        );
        assert!(out.column("x").is_err()); // original replaced
    }

    #[test]
    fn test_onehot_drop_first() {
        let col = Column::from(Series::new("x".into(), &[1.0_f64, 3.0, 5.0]));
        let df = DataFrame::new(3, vec![col]).unwrap();
        let mut kb = KBinsDiscretizer::new()
            .n_bins(3)
            .encode(EncodeMode::OneHotDropFirst);
        kb.fit(df.clone()).unwrap();
        let out = kb.transform(df).unwrap();
        assert_eq!(out.width(), 2);
        assert!(out.column("x_bin_0").is_err()); // first bin dropped
        assert!(out.column("x_bin_1").is_ok());
        assert!(out.column("x_bin_2").is_ok());
    }

    #[test]
    fn test_onehot_budget_counts_all_emitted_bins() {
        let train = df!("x" => [0.0, 1.0], "y" => [0.0, 1.0]).unwrap();
        let input = df!(
            "x" => [0.0, 0.5, 1.0],
            "y" => [0.0, 0.5, 1.0],
            "label" => ["a", "b", "c"],
        )
        .unwrap();

        for (mode, emitted_per_column) in
            [(EncodeMode::OneHot, 3), (EncodeMode::OneHotDropFirst, 2)]
        {
            let cells = input.height() * 2 * emitted_per_column;
            let mut kb = KBinsDiscretizer::new()
                .n_bins(3)
                .encode(mode)
                .max_output_cells(cells - 1);
            kb.fit(train.clone()).unwrap();
            assert!(matches!(
                kb.transform(input.clone()),
                Err(Error::InvalidInput(msg)) if msg.contains("max_output_cells")
            ));

            let kb = kb.max_output_cells(cells);
            assert_eq!(
                kb.transform(input.clone()).unwrap().width(),
                2 * emitted_per_column + 1
            );
        }
    }

    /// State serialized before `max_output_cells` existed still loads, with
    /// the default budget, from both map and positional MessagePack.
    #[cfg(feature = "serde")]
    #[test]
    fn test_legacy_state_without_max_output_cells_loads_default() {
        #[derive(serde::Serialize)]
        struct Legacy<'a> {
            fitted: bool,
            n_bins: usize,
            strategy: BinStrategy,
            encode: EncodeMode,
            bin_edges: &'a Option<Vec<BinEdges>>,
        }

        let df = df!("x" => [0.0, 0.5, 1.0]).unwrap();
        let mut kb = KBinsDiscretizer::new().n_bins(3).encode(EncodeMode::OneHot);
        kb.fit(df.clone()).unwrap();
        let legacy = Legacy {
            fitted: kb.fitted,
            n_bins: kb.n_bins,
            strategy: kb.strategy,
            encode: kb.encode,
            bin_edges: &kb.bin_edges,
        };
        for bytes in [
            rmp_serde::to_vec_named(&legacy).unwrap(),
            rmp_serde::to_vec(&legacy).unwrap(),
        ] {
            let loaded: KBinsDiscretizer = rmp_serde::from_slice(&bytes).unwrap();
            assert_eq!(loaded.max_output_cells, DEFAULT_MAX_OUTPUT_CELLS);
            assert!(
                loaded
                    .transform(df.clone())
                    .unwrap()
                    .equals(&kb.transform(df.clone()).unwrap())
            );
        }
    }

    #[test]
    fn test_onehot_passes_through_non_f64_column() {
        let x = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0]));
        let cat = Column::from(Series::new("cat".into(), &["a", "b", "c"]));
        let df = DataFrame::new(3, vec![x, cat]).unwrap();
        let mut kb = KBinsDiscretizer::new().n_bins(2).encode(EncodeMode::OneHot);
        kb.fit(df.clone()).unwrap();
        let out = kb.transform(df).unwrap();
        // x -> 2 bin columns; cat passed through unchanged.
        assert_eq!(out.width(), 3);
        assert_eq!(out.column("cat").unwrap().dtype(), &DataType::String);
        assert_eq!(
            out.column("cat").unwrap().str().unwrap().get(0).unwrap(),
            "a"
        );
    }

    #[test]
    fn test_null_preservation_ordinal() {
        let col = Column::from(Series::new(
            "x".into(),
            &[Some(1.0_f64), None, Some(4.0), Some(f64::NAN)],
        ));
        let df = DataFrame::new(4, vec![col]).unwrap();
        let mut kb = KBinsDiscretizer::new()
            .n_bins(2)
            .encode(EncodeMode::Ordinal);
        kb.fit(df.clone()).unwrap();
        let out = kb.transform(df).unwrap();
        let vals = col_vals(&out, "x");
        assert_eq!(vals[0], Some(0.0));
        assert!(vals[1].is_none()); // null preserved
        assert_eq!(vals[2], Some(1.0));
        assert!(vals[3].unwrap().is_nan()); // NaN preserved
    }

    #[test]
    fn test_constant_column_single_bin() {
        let df = make_df(&[5.0, 5.0, 5.0, 5.0]);
        let mut kb = KBinsDiscretizer::new()
            .n_bins(3)
            .encode(EncodeMode::Ordinal);
        kb.fit(df.clone()).unwrap();
        let out = kb.transform(df).unwrap();
        // All identical values collapse to a single bin (index 0).
        assert_eq!(col_vals(&out, "x"), vec![Some(0.0); 4]);
    }

    #[test]
    fn test_onehot_drop_first_constant_column_rejected() {
        let df = make_df(&[5.0, 5.0, 5.0, 5.0]);
        let mut kb = KBinsDiscretizer::new()
            .n_bins(3)
            .encode(EncodeMode::OneHotDropFirst);
        let err = kb.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_transform_before_fit_not_fitted() {
        let df = make_df(&[1.0, 2.0, 3.0]);
        let kb = KBinsDiscretizer::new();
        let err = kb.transform(df).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)));
    }

    #[test]
    fn test_empty_input_rejected() {
        let mut kb = KBinsDiscretizer::new();
        let err = kb.fit(DataFrame::empty()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_n_bins_below_two_rejected() {
        let df = make_df(&[1.0, 2.0, 3.0]);
        let mut kb = KBinsDiscretizer::new().n_bins(1);
        let err = kb.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    fn grid_strategies() -> [BinStrategy; 2] {
        [BinStrategy::Uniform, BinStrategy::Quantile]
    }

    #[test]
    fn test_n_bins_usize_max_rejected_for_grid_strategies() {
        for strategy in grid_strategies() {
            let mut kb = KBinsDiscretizer::new()
                .n_bins(usize::MAX)
                .strategy(strategy);
            // A nonconstant column so the constant-column shortcut cannot
            // skip the edge builders (#393).
            let err = kb.fit(make_df(&[0.0, 1.0])).unwrap_err();
            assert!(
                matches!(err, Error::InvalidInput(ref m) if m.contains("at most")),
                "{strategy:?}: {err}"
            );
        }
    }

    #[test]
    fn test_n_bins_above_max_rejected_for_grid_strategies() {
        for strategy in grid_strategies() {
            let mut kb = KBinsDiscretizer::new()
                .n_bins(KBinsDiscretizer::MAX_N_BINS + 1)
                .strategy(strategy);
            let err = kb.fit(make_df(&[0.0, 1.0])).unwrap_err();
            assert!(
                matches!(err, Error::InvalidInput(ref m) if m.contains("at most")),
                "{strategy:?}: {err}"
            );
            assert!(kb.effective_bins("x").is_none());
        }
    }

    #[test]
    fn test_n_bins_at_max_accepted_for_grid_strategies() {
        for strategy in grid_strategies() {
            let mut kb = KBinsDiscretizer::new()
                .n_bins(KBinsDiscretizer::MAX_N_BINS)
                .strategy(strategy);
            kb.fit(make_df(&[0.0, 1.0])).unwrap();
            assert_eq!(
                kb.effective_bins("x"),
                Some(KBinsDiscretizer::MAX_N_BINS),
                "{strategy:?}"
            );
        }
    }

    #[test]
    fn test_kmeans_n_bins_above_max_still_fits() {
        // KMeans caps its centers at the distinct-value count, so a large
        // n_bins never allocates beyond the data and stays accepted.
        let mut kb = KBinsDiscretizer::new()
            .n_bins(usize::MAX)
            .strategy(BinStrategy::KMeans);
        kb.fit(make_df(&[0.0, 1.0])).unwrap();
        assert_eq!(kb.effective_bins("x"), Some(2));
    }

    #[test]
    fn test_all_null_column_computation_error() {
        let col = Column::from(Series::new("x".into(), &[None::<f64>, None, None]));
        let df = DataFrame::new(3, vec![col]).unwrap();
        let mut kb = KBinsDiscretizer::new();
        let err = kb.fit(df).unwrap_err();
        assert!(matches!(err, Error::Computation(_)));
    }

    #[test]
    fn test_missing_f64_columns_error() {
        let cat = Column::from(Series::new("cat".into(), &["a", "b", "c"]));
        let df = DataFrame::new(3, vec![cat]).unwrap();
        let mut kb = KBinsDiscretizer::new();
        let err = kb.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_uniform_max_falls_in_last_bin() {
        // The documented inclusive-last-bin contract: the observed maximum maps
        // to the LAST bin (index n_bins-1), and the final edge is exactly the
        // observed max. The [3.0, 6.7] span is adversarial — `span * k / k` does
        // not round back to `span` for several k (e.g. k=3 yields
        // 6.700000000000001), so without pinning the final edge drifts off the
        // max and the contract is broken even though `bin_index` clamps the
        // value into the last bin.
        for k in 2..=50usize {
            let mut vals: Vec<f64> = (0..=k).map(|i| 3.0 + 3.7 * i as f64 / k as f64).collect();
            vals[k] = 6.7; // observed maximum, pinned explicitly
            vals.sort_by(|a, b| a.total_cmp(b));

            let edges = uniform_edges_between(vals[0], vals[vals.len() - 1], k);
            assert_eq!(edges[0], vals[0]);
            assert_eq!(edges[k], vals[k]); // final edge == observed max exactly

            let df = make_df(&vals);
            let mut kb = KBinsDiscretizer::new()
                .n_bins(k)
                .strategy(BinStrategy::Uniform)
                .encode(EncodeMode::Ordinal);
            kb.fit(df.clone()).unwrap();
            let out = kb.transform(df).unwrap();
            let col = out.column("x").unwrap().f64().unwrap();
            let last = col.get(col.len() - 1).unwrap();
            assert_relative_eq!(last, (k - 1) as f64); // max -> last bin
        }
    }

    #[test]
    fn test_quantile_exact_boundaries_land_on_their_observation() {
        // With `k + 1` consecutive integers and `k` quantile bins every
        // interior boundary falls exactly on an observation, so value `i`
        // must map to bin `i` and the maximum must map to the last bin
        // (#494: the 7th boundary over 0..=25 used to round just above 7).
        for k in [3usize, 10, 11, 25] {
            let values: Vec<f64> = (0..=k).map(|i| i as f64).collect();
            let df = make_df(&values);
            let mut kb = KBinsDiscretizer::new()
                .n_bins(k)
                .strategy(BinStrategy::Quantile)
                .encode(EncodeMode::Ordinal);
            kb.fit(df.clone()).unwrap();
            let out = kb.transform(df).unwrap();
            let got = col_vals(&out, "x");
            for (i, v) in got.iter().enumerate().take(k) {
                assert_eq!(*v, Some(i as f64), "k={k}, value={i}");
            }
            assert_eq!(got[k], Some((k - 1) as f64), "k={k}, value={k}");
        }
    }

    #[test]
    fn test_quantile_interpolates_between_observations() {
        // 6 points into 3 bins: the interior boundaries (8/3 and 13/3) fall
        // between observations and must be linearly interpolated.
        let df = make_df(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let mut kb = KBinsDiscretizer::new()
            .n_bins(3)
            .strategy(BinStrategy::Quantile)
            .encode(EncodeMode::Ordinal);
        kb.fit(df.clone()).unwrap();

        let edges: Vec<f64> = kb.bin_edges.as_ref().unwrap()[0].edges.clone();
        assert_relative_eq!(edges[0], 1.0);
        assert_relative_eq!(edges[1], 8.0 / 3.0);
        assert_relative_eq!(edges[2], 13.0 / 3.0);
        assert_relative_eq!(edges[3], 6.0);

        let out = kb.transform(df).unwrap();
        assert_eq!(
            col_vals(&out, "x"),
            vec![
                Some(0.0),
                Some(0.0),
                Some(1.0),
                Some(1.0),
                Some(2.0),
                Some(2.0)
            ]
        );
    }

    #[test]
    fn test_quantile_effective_bins_exposed() {
        // Heavily-tied quantile data: duplicate boundaries collapse, so the
        // effective bin count (2) is LESS than the configured n_bins (3), and
        // the one-hot output width matches the effective count, not n_bins.
        let df = make_df(&[0.0, 0.0, 0.0, 0.0, 1.0, 2.0]);
        let mut kb = KBinsDiscretizer::new()
            .n_bins(3)
            .strategy(BinStrategy::Quantile)
            .encode(EncodeMode::OneHot);
        kb.fit(df.clone()).unwrap();
        assert_eq!(kb.effective_bins("x"), Some(2));

        let out = kb.transform(df).unwrap();
        assert_eq!(out.width(), 2); // one-hot width == effective bins

        // Unknown / non-discretized column -> None.
        assert_eq!(kb.effective_bins("nonexistent"), None);
    }

    #[test]
    fn test_effective_bins_none_before_fit() {
        let kb = KBinsDiscretizer::new().n_bins(3);
        assert_eq!(kb.effective_bins("x"), None);
    }

    #[test]
    fn test_uniform_edges_land_on_exact_integer_boundaries() {
        // 25 * (7 / 25) is 7.000000000000001, which put 7 in bin 6 (issue #643).
        let vals: Vec<f64> = (0..=25).map(f64::from).collect();
        let x = make_df(&vals);
        let mut bins = KBinsDiscretizer::new()
            .n_bins(25)
            .encode(EncodeMode::Ordinal);
        bins.fit(x.clone()).unwrap();
        let mut expected: Vec<Option<f64>> = (0..25).map(|b| Some(f64::from(b))).collect();
        expected.push(Some(24.0));
        assert_eq!(col_vals(&bins.transform(x.clone()).unwrap(), "x"), expected);

        // The streaming path builds its edges the same way.
        let mut streamed = KBinsDiscretizer::new()
            .n_bins(25)
            .encode(EncodeMode::Ordinal);
        streamed.partial_fit(make_df(&vals[..13])).unwrap();
        streamed.partial_fit(make_df(&vals[13..])).unwrap();
        streamed.finalize_fit().unwrap();
        assert_eq!(col_vals(&streamed.transform(x).unwrap(), "x"), expected);
    }

    #[test]
    fn test_uniform_edges_keep_exact_boundaries_that_need_more_than_one_rounding() {
        // 2.7 * 3 / 5 is exactly the stored 1.62, but (2.7 * 3) / 5 rounds the product and
        // gave 1.6200000000000003, putting 1.62 in bin 2. Likewise for the integer case.
        for vals in [
            [0.0, 1.62, 2.7],
            [0.0, 1801439850948207.0, 3002399751580345.0],
        ] {
            let expected = [Some(0.0), Some(3.0), Some(4.0)];
            let mut bins = KBinsDiscretizer::new()
                .n_bins(5)
                .encode(EncodeMode::Ordinal);
            bins.fit(make_df(&vals)).unwrap();
            assert_eq!(
                col_vals(&bins.transform(make_df(&vals)).unwrap(), "x"),
                expected
            );

            let mut streamed = KBinsDiscretizer::new()
                .n_bins(5)
                .encode(EncodeMode::Ordinal);
            streamed.partial_fit(make_df(&vals[..1])).unwrap();
            streamed.partial_fit(make_df(&vals[1..])).unwrap();
            streamed.finalize_fit().unwrap();
            assert_eq!(
                col_vals(&streamed.transform(make_df(&vals)).unwrap(), "x"),
                expected
            );
        }
    }

    #[test]
    fn test_uniform_edges_are_finite_for_a_minimum_near_minus_f64_max() {
        // The two-sum of max - min overflowed here and left a NaN interior edge.
        for (max, k) in [(-2.9937604643020797e292, 2), (-6.942564059100029e307, 10)] {
            let edges = uniform_edges_between(-f64::MAX, max, k);
            assert!(edges.iter().all(|e| e.is_finite()), "{edges:?}");
            assert!(edges.windows(2).all(|w| w[0] <= w[1]), "{edges:?}");
        }
    }

    #[test]
    fn test_uniform_edges_for_a_finite_span_near_f64_max() {
        // span * i overflows for i >= 2 here, while every edge is finite.
        let x = make_df(&[0.0, 0.5e308, 1e308, 1.7e308]);
        let mut bins = KBinsDiscretizer::new()
            .n_bins(4)
            .encode(EncodeMode::Ordinal);
        bins.fit(x.clone()).unwrap();
        let out = bins.transform(x).unwrap();
        assert_eq!(
            col_vals(&out, "x"),
            [Some(0.0), Some(1.0), Some(2.0), Some(3.0)]
        );
    }

    #[test]
    fn test_uniform_edges_for_a_span_beyond_f64_max() {
        // Issue #285: max - min overflowed, every interior edge was NaN and every value fell
        // in bin 0. Edges are now -1.5e308, -0.9e308, -0.3e308, 0.3e308, 0.9e308, 1.5e308.
        let x = make_df(&[-1.5e308, -0.5e308, 0.0, 1e308, 1.5e308]);
        let mut bins = KBinsDiscretizer::new().encode(EncodeMode::Ordinal);
        bins.fit(x.clone()).unwrap();
        let out = bins.transform(x).unwrap();
        assert_eq!(
            col_vals(&out, "x"),
            [Some(0.0), Some(1.0), Some(2.0), Some(4.0), Some(4.0)]
        );
        assert_eq!(bins.effective_bins("x"), Some(5));
    }

    #[test]
    fn test_kmeans_compares_subnormal_distances_without_halving() {
        // Halving 2^-1074-scale values rounds them; the edge between centers 0 and
        // (bits 2 + bits 3) / 2 must stay at bits 1, so a value with bits 1 is in bin 1.
        let bits = |b: &[u64]| make_df(&b.iter().map(|&b| f64::from_bits(b)).collect::<Vec<_>>());
        let mut bins = KBinsDiscretizer::new()
            .n_bins(2)
            .strategy(BinStrategy::KMeans)
            .encode(EncodeMode::Ordinal);
        bins.fit(bits(&[0, 2, 3])).unwrap();
        let out = bins.transform(bits(&[0, 1, 3])).unwrap();
        assert_eq!(col_vals(&out, "x"), [Some(0.0), Some(1.0), Some(1.0)]);
    }

    #[test]
    fn test_kmeans_separates_clusters_beyond_f64_max() {
        // Issue #285: centroid sums and distances overflowed and every value fell in bin 0.
        let x = make_df(&[-1.5e308, -1.4e308, -1.3e308, 1.3e308, 1.4e308, 1.5e308]);
        let mut bins = KBinsDiscretizer::new()
            .n_bins(2)
            .strategy(BinStrategy::KMeans)
            .encode(EncodeMode::Ordinal);
        bins.fit(x.clone()).unwrap();
        let out = bins.transform(x).unwrap();
        let zero_one = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0].map(Some);
        assert_eq!(col_vals(&out, "x"), zero_one);
        // Centers -1.4e308 and 1.4e308 meet at a finite midpoint, so 0 is in the upper bin.
        let probe = bins.transform(make_df(&[-1.0, 0.0])).unwrap();
        assert_eq!(col_vals(&probe, "x"), [Some(0.0), Some(1.0)]);
    }

    /// `kmeans_edges` as it was before the `O(n log k)` assignment: every value
    /// scans every center, and an overflowed mean rescans every value.
    fn kmeans_edges_reference(values: &[f64], k: usize, max_iter: usize) -> Vec<f64> {
        let mut distinct: Vec<f64> = Vec::new();
        for &v in values {
            if distinct.last().is_none_or(|&l| l != v) {
                distinct.push(v);
            }
        }
        let nd = distinct.len();
        if nd <= k {
            return edges_from_centers(values, &distinct);
        }
        let mut centers: Vec<f64> = (0..k).map(|i| distinct[(i * (nd - 1)) / (k - 1)]).collect();
        let mut assignment: Vec<usize> = Vec::new();
        for iter in 0..max_iter {
            let next: Vec<usize> = values
                .iter()
                .map(|&v| nearest_reference(&centers, v))
                .collect();
            let changed = iter == 0 || next != assignment;
            assignment = next;
            if !changed {
                break;
            }
            let mut sums = vec![0.0f64; k];
            let mut counts = vec![0usize; k];
            for (i, &v) in values.iter().enumerate() {
                sums[assignment[i]] += v;
                counts[assignment[i]] += 1;
            }
            for (ci, c) in centers.iter_mut().enumerate() {
                if counts[ci] == 0 {
                    continue;
                }
                *c = sums[ci] / counts[ci] as f64;
                if !c.is_finite() {
                    let mut mean = 0.0;
                    let mut n = 0.0;
                    for (i, &v) in values.iter().enumerate() {
                        if assignment[i] == ci {
                            n += 1.0;
                            mean = mean * ((n - 1.0) / n) + v / n;
                        }
                    }
                    *c = mean;
                }
            }
        }
        let mut sorted = centers.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let mut final_centers: Vec<f64> = Vec::new();
        for &c in &sorted {
            if final_centers.last().is_none_or(|&l| l != c) {
                final_centers.push(c);
            }
        }
        edges_from_centers(values, &final_centers)
    }

    /// Scan every center in index order; strict `<` keeps the lowest index.
    fn nearest_reference(centers: &[f64], v: f64) -> usize {
        let mut best = 0;
        let mut best_d = (true, f64::INFINITY);
        for (ci, &c) in centers.iter().enumerate() {
            let d = center_distance(v, c);
            if d < best_d {
                best_d = d;
                best = ci;
            }
        }
        best
    }

    /// SplitMix64, so the randomized tests are reproducible without a dependency.
    struct SplitMix(u64);

    impl SplitMix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        /// A finite value from a mix of scales: small integers (many ties),
        /// signed zeros, subnormals, neighbors of `0.1`, values whose
        /// differences round together, and values whose differences overflow.
        fn value(&mut self) -> f64 {
            let tiny = f64::from_bits(1);
            match self.below(10) {
                0 => self.below(7) as f64 - 3.0,
                1 => [0.0, -0.0][self.below(2)],
                2 => f64::from_bits(self.below(8) as u64) * [1.0, -1.0][self.below(2)],
                3 => f64::from_bits(0.1f64.to_bits() + self.below(4) as u64),
                4 => 1e20 + self.below(5) as f64 * 1e4,
                5 => [f64::MAX, -f64::MAX, f64::MIN_POSITIVE, tiny][self.below(4)],
                6 => (self.below(9) as f64 - 4.0) * 0.25e308,
                7 => f64::from_bits(f64::MAX.to_bits() - self.below(3) as u64),
                _ => (self.next() >> 11) as f64 / (1u64 << 53) as f64 * 200.0 - 100.0,
            }
        }
    }

    #[test]
    fn test_nearest_center_matches_full_scan() {
        let mut rng = SplitMix(0x5EED);
        for round in 0..3000 {
            let k = 1 + rng.below(if round % 10 == 0 { 64 } else { 8 });
            let mut centers: Vec<f64> = (0..k).map(|_| rng.value()).collect();
            match round % 4 {
                // Ascending, as Lloyd updates usually leave them, with duplicates.
                0 => centers.sort_by(|a, b| a.total_cmp(b)),
                1 => {
                    centers.sort_by(|a, b| a.total_cmp(b));
                    let i = rng.below(k);
                    let j = rng.below(k);
                    centers[i.max(j)] = centers[i.min(j)];
                    centers.sort_by(|a, b| a.total_cmp(b));
                }
                // Out of order, including duplicates out of order.
                _ => {
                    if k > 1 {
                        let i = rng.below(k);
                        centers[i] = centers[rng.below(k)];
                    }
                }
            }
            let fast = NearestCenter::new(&centers);
            for _ in 0..40 {
                let v = if rng.below(4) == 0 {
                    // Exactly at, or midway between, two centers.
                    let a = centers[rng.below(k)];
                    let b = centers[rng.below(k)];
                    [
                        a,
                        edges_from_centers(&[a.min(b), a.max(b)], &[a.min(b), a.max(b)])[1],
                    ][rng.below(2)]
                } else {
                    rng.value()
                };
                assert_eq!(
                    fast.nearest(v),
                    nearest_reference(&centers, v),
                    "v = {v:e} ({:#x}), centers = {centers:?}",
                    v.to_bits()
                );
            }
        }
    }

    #[test]
    fn test_nearest_center_ties_go_to_the_lowest_index() {
        // Equal distances on both sides, and duplicates in and out of order.
        for (centers, v, want) in [
            (vec![0.0, 2.0], 1.0, 0),
            (vec![2.0, 0.0], 1.0, 0),
            (vec![1.0, 1.0, 1.0], 1.0, 0),
            (vec![0.0, 1.0, 1.0, 2.0], 1.4, 1),
            (vec![3.0, 1.0, 1.0, 0.0], 1.4, 1),
            (vec![5.0, -0.0, 0.0], 0.0, 1),
            (vec![5.0, 0.0, -0.0], -0.0, 1),
            // `1e20 - 1` and `1e20 - 2` both round to `1e20`.
            (vec![9.0, 1.0, 2.0], 1e20, 0),
            (vec![1.0, 2.0, 9.0], 1e20, 0),
            // Both differences overflow; the halved ones tie.
            (vec![-f64::MAX, f64::MAX], 0.0, 0),
            (vec![f64::MAX, -f64::MAX], 0.0, 0),
        ] {
            assert_eq!(
                NearestCenter::new(&centers).nearest(v),
                want,
                "{centers:?} {v}"
            );
            assert_eq!(nearest_reference(&centers, v), want, "{centers:?} {v}");
        }
    }

    #[test]
    fn test_kmeans_edges_match_full_scan_reference() {
        let mut rng = SplitMix(0xC0FFEE);
        let mut cases: Vec<(Vec<f64>, usize)> = Vec::new();
        for round in 0..400 {
            let n = 2 + rng.below(if round % 8 == 0 { 400 } else { 40 });
            let k = 2 + rng.below(n.min(30));
            cases.push(((0..n).map(|_| rng.value()).collect(), k));
        }
        // Rounded means can overtake a neighboring center: many copies of 0.1
        // average above `0.1 + 1 ulp`.
        let tenth = 0.1f64;
        let next = f64::from_bits(tenth.to_bits() + 1);
        for copies in [3, 7, 17, 40, 333] {
            let mut v = vec![tenth; copies];
            v.extend([next, 5.0, 5.0 + 1e-9, 6.0]);
            for k in 2..5 {
                cases.push((v.clone(), k));
            }
        }
        // Large k against n, with many empty clusters.
        cases.push(((0..2000).map(|_| rng.value()).collect(), 500));
        cases.push(((0..2000).map(|i| (i % 700) as f64).collect(), 500));
        // Clusters whose sums overflow.
        cases.push((
            (0..300)
                .map(|i| f64::MAX * (1.0 - (i % 50) as f64 * 1e-3) * [1.0, -1.0][i % 2])
                .collect(),
            40,
        ));
        for (mut values, k) in cases {
            values.sort_by(|a, b| a.total_cmp(b));
            if values.first() == values.last() {
                continue;
            }
            let fast = kmeans_edges(&values, k, 100);
            let reference = kmeans_edges_reference(&values, k, 100);
            let bits = |e: &[f64]| e.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&fast),
                bits(&reference),
                "k = {k}, values = {values:?}"
            );
        }
    }

    #[test]
    fn test_kmeans_ranges_match_the_scan() {
        let mut rng = SplitMix(0xFA57);
        let bits = |e: &[f64]| e.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for round in 0..200 {
            let k = 2 + rng.below(12);
            let n = k + 1 + rng.below(500);
            // Uniform, skewed, heavily tied, and far from zero, where sums round most.
            let mut values: Vec<f64> = (0..n)
                .map(|_| rng.below(1 << 30) as f64 / f64::from(1 << 30))
                .map(|u| match round % 4 {
                    0 => u - 0.5,
                    1 => (8.0 * u).exp(),
                    2 => (40.0 * u).floor() * 0.1,
                    _ => 1e9 + u,
                })
                .collect();
            values.sort_by(f64::total_cmp);
            // Evenly spaced seeds, so that some clusters start empty.
            let (min, max) = (values[0], values[n - 1]);
            let seeds: Vec<f64> = (0..k)
                .map(|i| min + (max - min) * i as f64 / (k - 1) as f64)
                .collect();
            let ranges = lloyd_ranges(&values, &seeds, 100).expect("well separated centers");
            assert_eq!(bits(&ranges), bits(&lloyd_scan(&values, seeds, 100)));
        }
    }

    #[test]
    fn test_kmeans_ranges_refuse_centers_that_rounding_can_tie() {
        // From 1e20, centers 1 and 2 are equally far, so a value beyond both
        // goes to the lower one and the clusters are not the ranges around it.
        assert_eq!(lloyd_ranges(&[1.0, 2.0, 1e20], &[1.0, 2.0], 100), None);
        // Out of order, a distance that overflows, and a sum that does.
        assert_eq!(lloyd_ranges(&[1.0, 2.0, 3.0], &[3.0, 1.0], 100), None);
        let max = f64::MAX;
        assert_eq!(lloyd_ranges(&[-max, 0.0, max], &[-max, max], 100), None);
        // One iteration, so that no later one can notice the overflowed mean.
        assert_eq!(lloyd_ranges(&[0.0, max, max], &[0.0, max], 1), None);
    }

    #[test]
    fn test_uniform_outer_edges_order_signed_zeros() {
        for values in [[0.0, -0.0, 1.0], [-1.0, -0.0, 0.0]] {
            let mut kb = KBinsDiscretizer::new().n_bins(2);
            kb.fit(make_df(&values)).unwrap();
            let edges = &kb.bin_edges.as_ref().unwrap()[0].edges;
            let mut sorted = values;
            sorted.sort_by(f64::total_cmp);
            assert_eq!(edges[0].to_bits(), sorted[0].to_bits());
            assert_eq!(edges[2].to_bits(), sorted[2].to_bits());
        }
    }

    #[test]
    fn test_fit_matches_edges_of_the_sorted_values() {
        let mut rng = SplitMix(0x50F7);
        for round in 0..300 {
            // The larger sizes select ranks, the smaller ones sort.
            let n = [3, 50, 700, 4000][round % 4];
            let k = 2 + rng.below(9);
            let mut values: Vec<f64> = (0..n).map(|_| rng.value()).collect();
            let df = make_df(&values);
            values.sort_by(f64::total_cmp);
            let (min, max) = (values[0], values[n - 1]);
            if min == max {
                continue;
            }
            for (strategy, raw) in [
                (BinStrategy::Uniform, uniform_edges_between(min, max, k)),
                (BinStrategy::Quantile, quantile_edges(&values, k)),
            ] {
                let mut kb = KBinsDiscretizer::new().n_bins(k).strategy(strategy);
                let want = kb.finish_edges("x", &raw, "test").unwrap().edges;
                kb.fit(df.clone()).unwrap();
                let got = &kb.bin_edges.as_ref().unwrap()[0].edges;
                let bits = |e: &[f64]| e.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(got), bits(&want), "{strategy:?} n = {n} k = {k}");
            }
        }
    }

    #[test]
    fn test_kmeans_fits_300k_rows_with_default_n_bins() {
        // A per-fit budget of `2 * n * k * 100` comparisons against 2^28 used
        // to reject any column of more than about 268k rows at n_bins = 5.
        let values: Vec<f64> = (0..300_000u32)
            .map(|i| (i % 1000) as f64 + (i / 1000) as f64 * 1e-3)
            .collect();
        let mut kb = KBinsDiscretizer::new().strategy(BinStrategy::KMeans);
        kb.fit(make_df(&values)).unwrap();
        assert_eq!(kb.effective_bins("x"), Some(5));
    }

    #[test]
    fn test_kmeans_large_n_bins_is_not_quadratic() {
        // A full scan of the centers costs n * k per iteration: 4e6 here and
        // 1e10 for the second column, for up to 100 iterations.
        for (n, k) in [(4_000u32, 1_000), (200_000, 50_000)] {
            let values: Vec<f64> = (0..n).map(|i| f64::from(i).powf(1.5)).collect();
            let mut kb = KBinsDiscretizer::new()
                .n_bins(k)
                .strategy(BinStrategy::KMeans);
            kb.fit(make_df(&values)).unwrap();
            let bins = kb.effective_bins("x").unwrap();
            assert!(bins > 1 && bins <= k, "{bins}");
        }
    }

    #[test]
    fn test_kmeans_overflowed_means_are_one_pass() {
        // Every cluster's sum overflows; recomputing each one's mean with its
        // own pass over the values would be n * k per iteration.
        let values: Vec<f64> = (0..100_000u32)
            .map(|i| f64::MAX * (0.5 + f64::from(i) / 200_000.0))
            .collect();
        let mut kb = KBinsDiscretizer::new()
            .n_bins(10_000)
            .strategy(BinStrategy::KMeans);
        kb.fit(make_df(&values)).unwrap();
        let edges = &kb.bin_edges.as_ref().unwrap()[0].edges;
        assert!(edges.iter().all(|e| e.is_finite()), "{edges:?}");
        assert!(edges.windows(2).all(|w| w[0] < w[1]));
    }

    #[track_caller]
    fn assert_unfitted(kb: &KBinsDiscretizer, df: &DataFrame) {
        let err = kb.transform(df.clone()).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "{err}");
        let names: Vec<String> = df
            .get_column_names()
            .iter()
            .map(|n| n.to_string())
            .collect();
        let err = kb.feature_names_out(&names).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "{err}");
        assert_eq!(kb.effective_bins("x"), None);
    }

    /// #266: a builder call after `fit` must drop the edges learned for the
    /// old configuration, including a strategy that keeps the same
    /// batched-fit statistics and an encoding change, and a refit matches a
    /// freshly built discretizer.
    #[test]
    fn test_builders_after_fit_clear_fitted_state() {
        let df = make_df(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 20.0]);
        let make = || KBinsDiscretizer::new().n_bins(2);
        type Builder = fn(KBinsDiscretizer) -> KBinsDiscretizer;
        let builders: [Builder; 6] = [
            |kb| kb.n_bins(3),
            |kb| kb.strategy(BinStrategy::KMeans),
            |kb| kb.strategy(BinStrategy::Quantile),
            |kb| kb.encode(EncodeMode::OneHot),
            |kb| kb.encode(EncodeMode::OneHotDropFirst),
            |kb| kb.encode(EncodeMode::Ordinal),
        ];
        for builder in builders {
            let mut kb = make();
            kb.fit(df.clone()).unwrap();
            let mut kb = builder(kb);
            assert_unfitted(&kb, &df);

            kb.fit(df.clone()).unwrap();
            let mut fresh = builder(make());
            fresh.fit(df.clone()).unwrap();
            assert!(
                kb.transform(df.clone())
                    .unwrap()
                    .equals(&fresh.transform(df.clone()).unwrap())
            );
            assert_eq!(kb.effective_bins("x"), fresh.effective_bins("x"));
        }
    }

    /// #266: `fit` checks the edges against the encoding, so switching to a
    /// one-hot mode after an `Ordinal` fit must not skip those checks; the
    /// failed refit leaves the discretizer unfitted.
    #[test]
    fn test_encode_after_fit_rechecks_the_new_encoding() {
        // A constant column has a single bin, which OneHotDropFirst rejects.
        let constant = make_df(&[3.0, 3.0, 3.0]);
        let mut kb = KBinsDiscretizer::new();
        kb.fit(constant.clone()).unwrap();
        let mut kb = kb.encode(EncodeMode::OneHotDropFirst);
        assert_unfitted(&kb, &constant);
        let err = kb.fit(constant.clone()).unwrap_err();
        assert!(err.to_string().contains("single bin"), "{err}");
        assert_unfitted(&kb, &constant);

        // `x_bin_0` is passed through, so the one-hot output would repeat it.
        let x = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0, 4.0]));
        let passthrough = Column::from(Series::new("x_bin_0".into(), &["a", "b", "c", "d"]));
        let df = DataFrame::new(4, vec![x, passthrough]).unwrap();
        let mut kb = KBinsDiscretizer::new().n_bins(2);
        kb.fit(df.clone()).unwrap();
        let mut kb = kb.encode(EncodeMode::OneHot);
        assert_unfitted(&kb, &df);
        let err = kb.fit(df.clone()).unwrap_err();
        assert!(err.to_string().contains("collides"), "{err}");
        assert_unfitted(&kb, &df);

        let mut kb = kb.encode(EncodeMode::Ordinal);
        kb.fit(df).unwrap();
        assert_eq!(kb.effective_bins("x"), Some(2));
    }

    /// #266: a builder call after `finalize_fit` clears the fit until the next
    /// `finalize_fit`, which uses the new configuration from the retained
    /// batches.
    #[test]
    fn test_builders_after_finalize_fit_require_refinalize() {
        let parts = [
            make_df(&[0.0, 1.0, 2.0, 3.0]),
            make_df(&[4.0, 5.0, 6.0, 7.0]),
        ];
        let whole = make_df(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let mut want = KBinsDiscretizer::new().n_bins(4).encode(EncodeMode::OneHot);
        want.fit(whole.clone()).unwrap();
        let want = want.transform(whole.clone()).unwrap();

        let mut kb = KBinsDiscretizer::new().n_bins(2);
        kb.fit_batches(parts).unwrap();
        let mut kb = kb.n_bins(4);
        assert_unfitted(&kb, &whole);
        kb.finalize_fit().unwrap();
        let mut kb = kb.encode(EncodeMode::OneHot);
        assert_unfitted(&kb, &whole);
        kb.finalize_fit().unwrap();
        assert!(kb.transform(whole.clone()).unwrap().equals(&want));

        // Switching to `KMeans` clears the fit while keeping the batches;
        // `finalize_fit` rejects `KMeans`, and switching back finalizes them.
        let mut kb = kb.strategy(BinStrategy::KMeans);
        assert_unfitted(&kb, &whole);
        let err = kb.finalize_fit().unwrap_err();
        assert!(err.to_string().contains("KMeans"), "{err}");
        assert_unfitted(&kb, &whole);
        let mut kb = kb.strategy(BinStrategy::Uniform);
        kb.finalize_fit().unwrap();
        assert!(kb.transform(whole).unwrap().equals(&want));
    }
}
