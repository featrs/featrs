//! Data-quality diagnostics for a [`DataFrame`].
//!
//! [`DataQualityReport`] summarises a frame before modelling: missing values,
//! per-column statistics and outliers, cardinality, duplicated rows and
//! columns, constant columns, and the preprocessing steps it recommends.
//! It is a diagnostic, not a transformer: it holds no fitted state and does
//! not modify the frame it inspects.
//!
//! ```rust
//! use featrs::automation::data_quality_report::DataQualityReport;
//! use polars::prelude::{Column, DataFrame, NamedFrom, Series};
//!
//! let x = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0]));
//! let df = DataFrame::new(3, vec![x])?;
//!
//! let report = DataQualityReport::from_dataframe(&df)?;
//! assert_eq!(report.columns.len(), 1);
//! assert_eq!(report.overall.duplicated_rows, 0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::collections::HashMap;

use polars::prelude::*;

use crate::preprocessing::imputer::{compensated_mean, median_of_sorted};
use crate::preprocessing::max_abs_scaler::MaxAbsScaler;
use crate::preprocessing::power_transformer::PowerTransformer;
use crate::preprocessing::scaler::{MinMaxScaler, RobustScaler, StandardScaler, percentile_sorted};
use crate::traits::{Error, Fit, Result};
use crate::util::{f64_values, str_values};

/// Cardinality bucket of a column, from its count of distinct non-null values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cardinality {
    /// Fewer than 20 distinct non-null values.
    Low,
    /// Between 20 and 999 distinct non-null values.
    Medium,
    /// 1000 or more distinct non-null values.
    High,
}

/// Summary statistics of a `Float64` column.
///
/// Computed over the column's non-null, **finite** values only: `NaN` and
/// `±Inf` are excluded, matching the convention used by the crate's fitted
/// transformers. `mean` and `std` are finite whenever they are representable,
/// even when a direct sum of the values or of their squared deviations would
/// overflow. `skew` and `kurtosis` are `NaN` when the variance is zero or its
/// direct computation overflows (a constant column, or magnitudes large
/// enough to overflow the second moment), as in
/// [`AutoScaler`](crate::preprocessing::auto_scaler::AutoScaler).
/// `kurtosis` is the raw (non-excess) fourth standardized moment: `3.0` for a
/// Gaussian, as in [`AutoScaler`](crate::preprocessing::auto_scaler::AutoScaler).
///
/// Equality treats two `NaN` fields as equal, so a summary with undefined
/// moments still compares equal to itself and to an identical summary.
#[derive(Debug, Clone)]
pub struct NumericStats {
    /// Arithmetic mean of the finite values.
    pub mean: f64,
    /// Population standard deviation (denominator `n`).
    pub std: f64,
    /// Smallest finite value.
    pub min: f64,
    /// Largest finite value.
    pub max: f64,
    /// Linear-interpolated median.
    pub median: f64,
    /// Third standardized moment, or `NaN` when undefined.
    pub skew: f64,
    /// Raw (non-excess) fourth standardized moment, or `NaN` when undefined.
    pub kurtosis: f64,
}

impl PartialEq for NumericStats {
    fn eq(&self, other: &Self) -> bool {
        fn same(a: f64, b: f64) -> bool {
            a == b || (a.is_nan() && b.is_nan())
        }
        same(self.mean, other.mean)
            && same(self.std, other.std)
            && same(self.min, other.min)
            && same(self.max, other.max)
            && same(self.median, other.median)
            && same(self.skew, other.skew)
            && same(self.kurtosis, other.kurtosis)
    }
}

/// Outlier counts for a `Float64` column under the three rules
/// [`OutlierClipper`](crate::preprocessing::outlier_clipper::OutlierClipper)
/// applies, each with its default multiplier.
///
/// Counts are over the column's non-null, finite values; `NaN` and `±Inf` are
/// ignored. A rule whose spread is zero has no meaningful fence, so it reports
/// no outliers rather than flagging every value.
#[derive(Debug, Clone, PartialEq)]
pub struct OutlierInfo {
    /// Lower Tukey fence, `Q1 - 1.5 · IQR`; `-Inf` when the IQR is zero, so a
    /// degenerate spread flags no value.
    pub iqr_low_fence: f64,
    /// Upper Tukey fence, `Q3 + 1.5 · IQR`; `+Inf` when the IQR is zero, so a
    /// degenerate spread flags no value.
    pub iqr_high_fence: f64,
    /// Values outside the Tukey fences.
    pub iqr_outlier_count: usize,
    /// Values more than 3 population standard deviations from the mean.
    pub zscore_outlier_count: usize,
    /// Values more than `3 · 1.4826 · MAD` from the median.
    pub mad_outlier_count: usize,
}

/// Summary statistics of a `String` column.
///
/// Computed over the column's non-null values; lengths are in UTF-8 bytes,
/// the unit Polars' string length kernel uses.
#[derive(Debug, Clone, PartialEq)]
pub struct StringStats {
    /// Most frequent value and its count, or `None` for an empty column.
    ///
    /// Ties are broken by first appearance in the column.
    pub most_frequent: Option<(String, usize)>,
    /// Mean byte length of the non-null values (`0.0` when there are none).
    pub mean_length: f64,
    /// Longest non-null value in bytes (`0` when there are none).
    pub max_length: usize,
}

/// Quality summary of a single column.
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnQualityReport {
    /// Column name.
    pub name: String,
    /// Column dtype as Polars reports it.
    pub dtype: DataType,
    /// Number of non-null values. `NaN` counts as non-null, as in Polars.
    pub non_null_count: u64,
    /// Number of null values. `NaN` is **not** counted here.
    pub null_count: u64,
    /// `null_count / row count`, in `[0, 1]`.
    pub null_fraction: f64,
    /// Number of `NaN` values; always `0` for non-float columns.
    ///
    /// Kept separately from [`null_count`](Self::null_count) because Polars
    /// treats `NaN` as a present value: an all-`NaN` column has
    /// `null_fraction == 0.0` yet holds no usable number.
    pub nan_count: u64,
    /// Number of `±Inf` values; always `0` for non-float columns.
    ///
    /// Like `NaN`, an infinity is a present value in Polars, so it counts
    /// toward [`non_null_count`](Self::non_null_count) and is excluded from the
    /// moments. It is reported on its own because an infinity collapses a
    /// fitted range: a column holding one cannot be scaled by
    /// `MinMaxScaler`, so the report never offers that scaler for it.
    pub inf_count: u64,
    /// Distinct **non-null** values.
    ///
    /// Polars counts null as one distinct value, so this subtracts it when the
    /// column has nulls; a constant column therefore has `unique_count <= 1`.
    pub unique_count: usize,
    /// Bucket derived from [`unique_count`](Self::unique_count).
    pub cardinality: Cardinality,
    /// Numeric summary, for `Float64` columns with at least one finite value.
    pub statistics: Option<NumericStats>,
    /// Outlier counts, for `Float64` columns with at least one finite value.
    pub outliers: Option<OutlierInfo>,
    /// String summary, for `String` columns.
    pub string_stats: Option<StringStats>,
}

/// Frame-level quality summary.
#[derive(Debug, Clone, PartialEq)]
pub struct OverallQuality {
    /// `rows × columns`.
    pub total_cells: u64,
    /// Sum of the per-column null counts.
    pub total_nulls: u64,
    /// `total_nulls / total_cells`, in `[0, 1]`.
    pub overall_null_fraction: f64,
    /// Rows that repeat another row, as Polars' `is_duplicated` marks them:
    /// **every** member of a duplicate group counts, so a group of three
    /// identical rows contributes three. Nulls and `NaN` compare equal here, so
    /// two rows that are null (or `NaN`) in the same cells are duplicates.
    pub duplicated_rows: u64,
    /// Columns whose values repeat an earlier column's, by name. The earlier
    /// (kept) column is not listed.
    pub duplicate_columns: Vec<String>,
    /// Columns with at most one distinct non-null value, including all-null
    /// columns.
    pub constant_columns: Vec<String>,
}

/// A preprocessing step the report suggests for a column or the frame.
///
/// Names are the crate's own type names, so a caller can map a variant to a
/// transformer without re-deriving the heuristic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Recommendation {
    /// Drop the column: it carries no information.
    DropColumn {
        /// Column name.
        name: String,
        /// Why the column is droppable.
        reason: String,
    },
    /// Impute missing values in the column.
    ImputeColumn {
        /// Column name.
        name: String,
        /// Suggested [`SimpleImputer`](crate::preprocessing::imputer::SimpleImputer)
        /// strategy, e.g. `"Median"`.
        suggested_strategy: String,
    },
    /// Scale the column.
    ScaleColumn {
        /// Column name.
        name: String,
        /// Suggested scaler, e.g. `"RobustScaler"`. Its default `fit`
        /// accepts the inspected column.
        suggested_scaler: String,
    },
    /// Encode the column's categories as numbers.
    EncodeColumn {
        /// Column name.
        name: String,
        /// Suggested encoder, e.g. `"OneHotEncoder"`.
        suggested_encoder: String,
    },
    /// Normalize the column's strings (trim, case, replacements).
    ///
    /// Reserved for a later revision: the report does not yet inspect string
    /// content, so this variant is never emitted. Callers should treat it as a
    /// future addition rather than a reachable recommendation.
    CleanStrings {
        /// Column name.
        name: String,
    },
    /// Remove duplicated rows or columns from the frame.
    RemoveDuplicates {
        /// One entry per reason, e.g. `"3 duplicated rows"`.
        reasons: Vec<String>,
    },
}

/// Structured quality report for a [`DataFrame`].
///
/// Built by [`from_dataframe`](Self::from_dataframe), which walks the frame
/// once per column plus a `group_by` for the duplicated-row count. Cost is
/// `O(rows × columns)` plus the pairwise duplicate-column comparison, which is
/// `O(rows × columns²)` — fine for typical column counts, and the same bound
/// [`DuplicateColumnRemover`](crate::preprocessing::duplicate_column_remover::DuplicateColumnRemover)
/// uses.
///
/// # Nulls, `NaN` and `±Inf`
///
/// `NaN` is a *present* value in Polars, so it counts toward `non_null_count`
/// but not toward `null_count`; [`ColumnQualityReport::nan_count`] reports it
/// separately, and [`ColumnQualityReport::inf_count`] does the same for `±Inf`.
/// `NaN` and `±Inf` are left out of [`NumericStats`] and [`OutlierInfo`], and a
/// column holding an infinity is never offered `MinMaxScaler`.
///
/// Numeric summaries are built for `Float64` columns only, matching
/// [`SimpleImputer`](crate::preprocessing::imputer::SimpleImputer) and
/// [`AutoScaler`](crate::preprocessing::auto_scaler::AutoScaler). A `Float32`
/// or integer column keeps null/unique/cardinality counts but reports no
/// `statistics`, no `outliers` and `nan_count == 0`, so a `NaN` in a `Float32`
/// column is not counted. `String` columns additionally get
/// [`ColumnQualityReport::string_stats`]; every other dtype is summarised by
/// the null and cardinality counts alone.
///
/// # Deferred
///
/// Correlations, dtype-mismatch detection, `Datetime`/`Binary` breakdowns and
/// `to_json` are out of scope: they add disproportionate code for a first
/// diagnostic (see issue #28). Imputation advice covers `Float64` columns with null or `NaN`
/// values and a usable numeric summary, provided the suggested fill is finite
/// under [`SimpleImputer`](crate::preprocessing::imputer::SimpleImputer).
/// Scaler advice reads the distribution shape only, so a sparse column (more than half
/// exact zeros) is offered `StandardScaler` where
/// [`AutoScaler`](crate::preprocessing::auto_scaler::AutoScaler) would pick
/// `MaxAbsScaler`.
///
/// # Example
///
/// ```rust
/// use featrs::automation::data_quality_report::DataQualityReport;
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let x = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0]));
/// let df = DataFrame::new(3, vec![x])?;
///
/// let report = DataQualityReport::from_dataframe(&df)?;
/// assert_eq!(report.overall.duplicated_rows, 0);
/// assert!(report.to_markdown().contains("| x |"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct DataQualityReport {
    /// Per-column summaries, in frame order.
    pub columns: Vec<ColumnQualityReport>,
    /// Frame-level summary.
    pub overall: OverallQuality,
    /// Suggested preprocessing steps, in a stable order: drops, imputes,
    /// scales, encodes, then frame-level duplicate removal.
    pub recommendations: Vec<Recommendation>,
}

impl DataQualityReport {
    /// Inspect `df` and build the report.
    ///
    /// Returns [`Error::InvalidInput`] for a frame with no rows or no columns:
    /// the report is not defined without at least one cell.
    ///
    /// Each [`Recommendation::ScaleColumn`] is checked by fitting the
    /// suggested scaler on the column. For a skewed `Float64` column that
    /// means one `PowerTransformer` fit, which dominates the cost of the
    /// report on a large frame.
    pub fn from_dataframe(df: &DataFrame) -> Result<Self> {
        if df.height() == 0 || df.width() == 0 {
            return Err(Error::InvalidInput(
                "DataQualityReport::from_dataframe received an empty DataFrame \
                 (0 rows or 0 columns). Provide data with at least 1 row and 1 column."
                    .into(),
            ));
        }

        let mut columns = Vec::with_capacity(df.width());
        let mut imputation_strategies = Vec::with_capacity(df.width());
        for col in df.columns() {
            let (column, strategy) = inspect_column(col, df.height())?;
            columns.push(column);
            imputation_strategies.push(strategy);
        }

        let total_cells = (df.height() as u64) * (df.width() as u64);
        let total_nulls: u64 = columns.iter().map(|c| c.null_count).sum();

        let duplicated_rows = df
            .is_duplicated()
            .map_err(|e| {
                Error::Computation(format!(
                    "DataQualityReport: could not detect duplicated rows. {e}"
                ))
            })?
            .iter()
            .flatten()
            .filter(|dup| *dup)
            .count() as u64;

        let duplicate_columns = duplicate_columns(df.columns());

        let constant_columns = columns
            .iter()
            .filter(|c| c.unique_count <= 1)
            .map(|c| c.name.clone())
            .collect();

        let recommendations = build_recommendations(
            df,
            &columns,
            &imputation_strategies,
            duplicated_rows,
            &duplicate_columns,
        );

        Ok(Self {
            columns,
            overall: OverallQuality {
                total_cells,
                total_nulls,
                overall_null_fraction: total_nulls as f64 / total_cells as f64,
                duplicated_rows,
                duplicate_columns,
                constant_columns,
            },
            recommendations,
        })
    }

    /// Print the report to stdout.
    pub fn print_summary(&self) {
        println!("{}", self.to_markdown());
    }

    /// Render the report as GitHub-flavoured markdown.
    ///
    /// Intended for issue trackers, PR descriptions and monitoring logs.
    pub fn to_markdown(&self) -> String {
        let mut out = String::from("# Data quality report\n\n## Columns\n\n");
        out.push_str(
            "| Column | Dtype | Non-null | Nulls | Null % | Unique | Cardinality | Statistics |\n",
        );
        out.push_str("|---|---|---|---|---|---|---|---|\n");

        for c in &self.columns {
            out.push_str(&format!(
                "| {} | {} | {} | {} | {:.1}% | {} | {:?} | {} |\n",
                md_cell(&c.name),
                c.dtype,
                c.non_null_count,
                c.null_count,
                c.null_fraction * 100.0,
                c.unique_count,
                c.cardinality,
                md_cell(&describe_statistics(c)),
            ));
        }

        out.push_str("\n## Overall\n\n");
        out.push_str(&format!("- Total cells: {}\n", self.overall.total_cells));
        out.push_str(&format!(
            "- Total nulls: {} ({:.1}%)\n",
            self.overall.total_nulls,
            self.overall.overall_null_fraction * 100.0
        ));
        out.push_str(&format!(
            "- Duplicated rows: {}\n",
            self.overall.duplicated_rows
        ));
        out.push_str(&format!(
            "- Duplicate columns: {}\n",
            list_or_none(&self.overall.duplicate_columns)
        ));
        out.push_str(&format!(
            "- Constant columns: {}\n",
            list_or_none(&self.overall.constant_columns)
        ));

        out.push_str("\n## Recommendations\n\n");
        if self.recommendations.is_empty() {
            out.push_str("None.\n");
        } else {
            out.push_str("| Recommendation | Column | Detail |\n|---|---|---|\n");
            for r in &self.recommendations {
                let (kind, column, detail): (&str, &str, String) = match r {
                    Recommendation::DropColumn { name, reason } => {
                        ("DropColumn", name, reason.clone())
                    }
                    Recommendation::ImputeColumn {
                        name,
                        suggested_strategy,
                    } => ("ImputeColumn", name, suggested_strategy.clone()),
                    Recommendation::ScaleColumn {
                        name,
                        suggested_scaler,
                    } => ("ScaleColumn", name, suggested_scaler.clone()),
                    Recommendation::EncodeColumn {
                        name,
                        suggested_encoder,
                    } => ("EncodeColumn", name, suggested_encoder.clone()),
                    Recommendation::CleanStrings { name } => {
                        ("CleanStrings", name, "clean string values".into())
                    }
                    Recommendation::RemoveDuplicates { reasons } => {
                        ("RemoveDuplicates", "-", reasons.join("; "))
                    }
                };
                out.push_str(&format!(
                    "| {} | {} | {} |\n",
                    md_cell(kind),
                    md_cell(column),
                    md_cell(&detail)
                ));
            }
        }

        out
    }
}

/// Escape a value for a GitHub-flavoured markdown table cell.
///
/// A `|` in a column name or a modal string value would otherwise split the
/// cell in two and break the table; a line break would end the row.
fn md_cell(value: &str) -> String {
    single_line(&value.replace('|', "\\|"))
}

/// Replace carriage returns and newlines with spaces for display.
fn single_line(value: &str) -> String {
    value.replace(['\n', '\r'], " ")
}

/// Build the per-column report and identify any usable imputation strategy.
fn inspect_column(
    col: &Column,
    height: usize,
) -> Result<(ColumnQualityReport, Option<&'static str>)> {
    let name = col.name().to_string();
    let dtype = col.dtype().clone();
    let null_count = col.null_count() as u64;

    // `n_unique` counts null as one distinct value, so remove it to get the
    // count of distinct non-null values.
    let n_unique = col.n_unique().map_err(|e| {
        Error::Computation(format!(
            "DataQualityReport: could not count unique values for column '{name}'. {e}"
        ))
    })?;
    let unique_count = if null_count > 0 {
        n_unique.saturating_sub(1)
    } else {
        n_unique
    };

    let mut report = ColumnQualityReport {
        name,
        dtype,
        non_null_count: height as u64 - null_count,
        null_count,
        null_fraction: null_count as f64 / height as f64,
        nan_count: 0,
        inf_count: 0,
        unique_count,
        cardinality: cardinality_of(unique_count),
        statistics: None,
        outliers: None,
        string_stats: None,
    };
    let mut imputation = None;

    if let Some(ca) = f64_values(col) {
        let mut vals: Vec<f64> = Vec::with_capacity(ca.len());
        let mut nan_count = 0u64;
        let mut inf_count = 0;
        let mut negative_inf_count = 0;
        for v in ca.iter().flatten() {
            if v.is_nan() {
                nan_count += 1;
            } else if v.is_infinite() {
                inf_count += 1;
                negative_inf_count += usize::from(v.is_sign_negative());
            } else {
                vals.push(v);
            }
        }
        report.nan_count = nan_count;
        report.inf_count = inf_count as u64;

        if !vals.is_empty() {
            let mut sorted = vals.clone();
            sorted.sort_by(f64::total_cmp);
            let statistics = numeric_stats(&vals, &sorted);
            if null_count > 0 || nan_count > 0 {
                imputation =
                    imputation_advice(&statistics, &vals, &sorted, inf_count, negative_inf_count);
            }
            report.statistics = Some(statistics);
            report.outliers = Some(outlier_info(&vals, &sorted));
        }
    } else if let Some(ca) = str_values(col) {
        report.string_stats = Some(string_stats(ca));
    }

    Ok((report, imputation))
}

/// Cardinality bucket for a distinct-value count.
fn cardinality_of(unique_count: usize) -> Cardinality {
    if unique_count < 20 {
        Cardinality::Low
    } else if unique_count < 1000 {
        Cardinality::Medium
    } else {
        Cardinality::High
    }
}

/// Mean, population variance and population standard deviation of the
/// finite values.
///
/// The mean and variance are computed directly. When either overflows (a sum
/// near `f64::MAX`, or squared deviations past it), the mean and standard
/// deviation are recomputed on the values divided by their largest magnitude
/// and scaled back, so they stay finite whenever they are representable. The
/// variance stays as computed: it is `Inf` exactly when the second moment
/// overflows.
///
/// `vals` must be non-empty and hold only finite values.
fn mean_and_spread(vals: &[f64]) -> (f64, f64, f64) {
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let variance = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    // A variance below the normal range may have lost squared deviations to
    // underflow (eleven zeros and one 1e-200 give 0.0), so rescale it too.
    if mean.is_finite() && variance.is_finite() && variance >= f64::MIN_POSITIVE {
        return (mean, variance, variance.sqrt());
    }
    let scale = vals.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if scale == 0.0 {
        return (mean, variance, 0.0);
    }
    // Keep a finite direct mean: recomputing it at the reduced scale would
    // drop contributions far below `scale` (e.g. the 1e-16 in
    // `[1e308, -1e308, 1e-16]`).
    let (mean, scaled_mean) = if mean.is_finite() {
        (mean, mean / scale)
    } else {
        let scaled_mean = vals.iter().map(|v| v / scale).sum::<f64>() / n;
        (scaled_mean * scale, scaled_mean)
    };
    // The scaled values lie in [-1, 1], so their variance is at most 1. Cap
    // the rounding excess, or the rescaled standard deviation could overflow.
    let scaled_variance = (vals
        .iter()
        .map(|v| {
            // Subtract first: a small spread next to a large mean would be
            // lost once both are scaled close to 1.
            let deviation = v - mean;
            if deviation.is_finite() {
                (deviation / scale).powi(2)
            } else {
                (v / scale - scaled_mean).powi(2)
            }
        })
        .sum::<f64>()
        / n)
        .min(1.0);
    (mean, variance, scaled_variance.sqrt() * scale)
}

/// Mean, spread and standardized moments of the finite values.
///
/// `vals` must be non-empty and hold only finite values. `sorted` is a sorted
/// copy of `vals`.
fn numeric_stats(vals: &[f64], sorted: &[f64]) -> NumericStats {
    let n = vals.len() as f64;
    // Equal endpoints identify a constant column. Averaging can round away
    // from the common value (e.g. three copies of 0.1), creating a false spread.
    let (mean, variance, std) = if sorted[0] == sorted[sorted.len() - 1] {
        (sorted[0], 0.0, 0.0)
    } else {
        mean_and_spread(vals)
    };

    // The standardized moments divide by a power of the standard deviation, so
    // they are undefined for a constant column (and for magnitudes that
    // overflow the second moment) — report NaN rather than a fake 0.
    //
    // Each deviation is divided by the standard deviation before being raised
    // to its power, the same way `AutoImputer::skewness` does it: the raw third
    // and fourth moments overflow to `Inf` for large-but-finite values, and
    // `Inf / Inf` would collapse a perfectly measurable skew to `NaN`.
    let (skew, kurtosis) = if variance > 0.0 && variance.is_finite() {
        let sd = variance.sqrt();
        let skew = vals.iter().map(|v| ((v - mean) / sd).powi(3)).sum::<f64>() / n;
        let kurtosis = vals.iter().map(|v| ((v - mean) / sd).powi(4)).sum::<f64>() / n;
        (skew, kurtosis)
    } else {
        (f64::NAN, f64::NAN)
    };

    NumericStats {
        mean,
        std,
        min: sorted[0],
        max: sorted[sorted.len() - 1],
        median: percentile_sorted(sorted, 50.0),
        skew,
        kurtosis,
    }
}

/// Outlier counts under the IQR, z-score and MAD rules.
///
/// `vals` must be non-empty and hold only finite values. `sorted` is a sorted
/// copy of `vals`. Each rule degrades to "no outliers" when its spread is zero,
/// because a point-sized fence would flag every remaining value.
fn outlier_info(vals: &[f64], sorted: &[f64]) -> OutlierInfo {
    let q1 = percentile_sorted(sorted, 25.0);
    let q3 = percentile_sorted(sorted, 75.0);
    let iqr = q3 - q1;
    let (iqr_lo, iqr_hi) = if iqr > 0.0 {
        (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    } else {
        (f64::NEG_INFINITY, f64::INFINITY)
    };
    let iqr_outlier_count = vals.iter().filter(|v| **v < iqr_lo || **v > iqr_hi).count();

    let (mean, _, std) = mean_and_spread(vals);
    // A deviation past `f64::MAX` is compared at half scale, where it cannot
    // overflow. Halving is exact, so both forms agree whenever both are finite.
    let beyond_three_sd = |v: f64| {
        let dev = v - mean;
        if dev.is_finite() {
            dev.abs() > 3.0 * std
        } else {
            (v / 2.0 - mean / 2.0).abs() > 1.5 * std
        }
    };
    let zscore_outlier_count = if std > 0.0 && std.is_finite() {
        vals.iter().filter(|v| beyond_three_sd(**v)).count()
    } else {
        0
    };

    let median = percentile_sorted(sorted, 50.0);
    let mut devs: Vec<f64> = vals.iter().map(|v| (v - median).abs()).collect();
    // A deviation past `f64::MAX` makes `inf > inf` false. Measure every
    // deviation at half scale then, where none can overflow.
    if devs.iter().any(|d| d.is_infinite()) {
        devs = vals
            .iter()
            .map(|v| (v / 2.0 - median / 2.0).abs())
            .collect();
    }
    let mut sorted_devs = devs.clone();
    sorted_devs.sort_by(|a, b| a.total_cmp(b));
    let mad = percentile_sorted(&sorted_devs, 50.0);
    let spread = 1.4826 * mad;
    let mad_outlier_count = if spread > 0.0 {
        devs.iter().filter(|d| **d > 3.0 * spread).count()
    } else {
        0
    };

    OutlierInfo {
        iqr_low_fence: iqr_lo,
        iqr_high_fence: iqr_hi,
        iqr_outlier_count,
        zscore_outlier_count,
        mad_outlier_count,
    }
}

/// Mode, mean length and max length of the non-null strings.
fn string_stats(ca: &StringChunked) -> StringStats {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    let mut total_len = 0usize;
    let mut max_length = 0usize;
    let mut n = 0usize;

    for v in ca.iter().flatten() {
        n += 1;
        total_len += v.len();
        max_length = max_length.max(v.len());
        *counts.entry(v).or_insert(0) += 1;
    }

    // Ties go to the value seen first, so scan the column in order for the
    // first value whose count reaches the maximum.
    let max_count = counts.values().copied().max().unwrap_or(0);
    let most_frequent = ca
        .iter()
        .flatten()
        .find(|v| counts.get(v) == Some(&max_count))
        .map(|v| (v.to_string(), max_count));

    StringStats {
        most_frequent,
        mean_length: if n == 0 {
            0.0
        } else {
            total_len as f64 / n as f64
        },
        max_length,
    }
}

/// Whether two columns hold the same values, nulls included.
///
/// Different dtypes are never duplicates, and a comparison Polars rejects
/// (e.g. categoricals with distinct category objects) is treated as "not
/// duplicates" rather than failing the report.
fn is_duplicate_of(a: &Column, b: &Column) -> bool {
    a.dtype() == b.dtype() && a.equals_missing(b)
}

/// How many rows [`content_hash`] hashes at a time, which bounds its buffer.
const HASH_BLOCK_ROWS: usize = 1 << 16;

/// Hash of all rows of `col`, equal for any two columns that
/// [`is_duplicate_of`] accepts.
///
/// It is built from Polars' row hashes, which follow the same equality: all
/// `NaN` payloads are one value, and so are both zeros. Chunk borders do not
/// matter. `None` for a dtype that does not store one plain value per row,
/// where that match is not guaranteed.
fn content_hash(col: &Column) -> Option<u64> {
    let dtype = col.dtype();
    let flat = dtype.is_primitive()
        || dtype.is_decimal()
        || dtype.is_temporal()
        || dtype.is_categorical()
        || dtype.is_enum();
    if !flat {
        return None;
    }
    let mut digest = 0u64;
    let mut row_hashes = Vec::new();
    for start in (0..col.len()).step_by(HASH_BLOCK_ROWS) {
        col.slice(start as i64, HASH_BLOCK_ROWS)
            .vec_hash(PlSeedableRandomStateQuality::fixed(), &mut row_hashes)
            .ok()?;
        digest = row_hashes.iter().fold(digest, |digest, hash| {
            digest
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(*hash)
        });
    }
    Some(digest)
}

/// How many leading columns each column is compared with before it is hashed.
/// That settles narrow and all-identical frames, where hashing gains nothing.
const DIRECT_COMPARISONS: usize = 4;

/// Names of the columns that duplicate an earlier one, in frame order.
///
/// Past the first [`DIRECT_COMPARISONS`] columns, only columns with the same
/// [`content_hash`] are compared, so the cost grows with the number of columns
/// and not with its square. Columns without a hash share one group and are
/// still compared pair by pair.
fn duplicate_columns(cols: &[Column]) -> Vec<String> {
    let mut groups: HashMap<Option<u64>, Vec<&Column>> = HashMap::new();
    let mut duplicates = Vec::new();
    for (i, col) in cols.iter().enumerate() {
        let leading = &cols[..i.min(DIRECT_COMPARISONS)];
        let mut found = leading.iter().any(|earlier| is_duplicate_of(col, earlier));
        // A duplicate of a leading column needs no group: strict equality is
        // transitive, so a later copy of it matches that leading column too.
        if !found && i >= DIRECT_COMPARISONS {
            let group = groups.entry(content_hash(col)).or_default();
            found = group.iter().any(|earlier| is_duplicate_of(col, earlier));
            group.push(col);
        }
        if found {
            duplicates.push(col.name().to_string());
        }
    }
    duplicates
}

/// Suggested preprocessing steps, grouped: drops, imputes, scales, encodes,
/// then frame-level duplicate removal.
fn build_recommendations(
    df: &DataFrame,
    columns: &[ColumnQualityReport],
    imputation_strategies: &[Option<&str>],
    duplicated_rows: u64,
    duplicate_columns: &[String],
) -> Vec<Recommendation> {
    let mut out = Vec::new();

    // Drop advice first: a dropped column needs no impute/scale/encode step.
    let mut dropped: Vec<&str> = Vec::new();
    for c in columns {
        let reason = if c.non_null_count == 0 {
            Some("100% null")
        } else if c.unique_count <= 1 {
            Some("constant column (single distinct value)")
        } else {
            None
        };
        if let Some(reason) = reason {
            dropped.push(&c.name);
            out.push(Recommendation::DropColumn {
                name: c.name.clone(),
                reason: reason.into(),
            });
        }
    }

    for (c, strategy) in columns.iter().zip(imputation_strategies.iter().copied()) {
        if dropped.contains(&c.name.as_str()) {
            continue;
        }
        let Some(strategy) = strategy else {
            continue;
        };
        out.push(Recommendation::ImputeColumn {
            name: c.name.clone(),
            suggested_strategy: strategy.into(),
        });
    }

    // `columns` is in frame order, so each summary pairs with its own column.
    for (c, col) in columns.iter().zip(df.columns()) {
        if dropped.contains(&c.name.as_str()) {
            continue;
        }
        if let Some(scaler) = scaling_advice(c, col) {
            out.push(Recommendation::ScaleColumn {
                name: c.name.clone(),
                suggested_scaler: scaler.into(),
            });
        }
    }

    for c in columns {
        if dropped.contains(&c.name.as_str()) || c.dtype != DataType::String {
            continue;
        }
        // A high-cardinality string is hashed by this crate's own detector
        // (`AutoTypeDetector` maps `HighCardinality` to `FeatureHasher`); a
        // label encoding would just print an integer per distinct value.
        let encoder = if c.cardinality == Cardinality::Low {
            "OneHotEncoder"
        } else {
            "FeatureHasher"
        };
        out.push(Recommendation::EncodeColumn {
            name: c.name.clone(),
            suggested_encoder: encoder.into(),
        });
    }

    let mut reasons = Vec::new();
    if duplicated_rows > 0 {
        reasons.push(format!("{duplicated_rows} duplicated rows"));
    }
    if !duplicate_columns.is_empty() {
        reasons.push(format!(
            "duplicate columns: {}",
            duplicate_columns.join(", ")
        ));
    }
    if !reasons.is_empty() {
        out.push(Recommendation::RemoveDuplicates { reasons });
    }

    out
}

/// Return the preferred strategy when its actual fill value is finite.
///
/// `vals` holds the finite values and `sorted` a sorted copy. The `Mean` fill
/// is the mean `SimpleImputer` computes; it is finite unless an infinity is
/// among the values.
fn imputation_advice(
    stats: &NumericStats,
    vals: &[f64],
    sorted: &[f64],
    inf_count: usize,
    negative_inf_count: usize,
) -> Option<&'static str> {
    if stats.skew.abs() > 1.0 {
        // SimpleImputer retains infinities. Negative infinities precede the
        // finite slice, so shift the middle positions by their count.
        let non_missing = sorted.len() + inf_count;
        let left = ((non_missing - 1) / 2).checked_sub(negative_inf_count)?;
        let right = (non_missing / 2).checked_sub(negative_inf_count)?;
        let middle = sorted.get(left..=right)?;
        median_of_sorted(middle).is_finite().then_some("Median")
    } else {
        let mean_fill = compensated_mean(vals);
        (inf_count == 0 && mean_fill.is_finite()).then_some("Mean")
    }
}

/// Scaler candidates for a numeric column, best first, following the same
/// "inspect the distribution, then pick" order as
/// [`AutoScaler`](crate::preprocessing::auto_scaler::AutoScaler).
///
/// Empty for columns with no usable numeric summary: non-`Float64` columns
/// and `Float64` columns holding no finite value.
///
/// A heavy tail is judged from the IQR and z-score outlier counts only. The
/// MAD rule uses the `1.4826` consistency factor, which on a smooth skewed
/// column (e.g. `x³`) flags values the other two rules call in-range; those
/// columns are better served by `PowerTransformer` than by a robust scaler.
///
/// Magnitudes large enough to overflow the second moment leave `skew` and
/// `kurtosis` as `NaN`; every comparison against `NaN` is false, so those
/// columns fall through both shape tests and are offered `MaxAbsScaler`, the
/// one delegate that only divides by `max|x|`.
///
/// The first candidate is the preferred scaler. The ones after it are the
/// fallbacks [`scaling_advice`] tries, in order, when a scaler's default `fit`
/// rejects the column: `RobustScaler` on a column with zero IQR, and
/// `PowerTransformer` on a column the power transform collapses to a constant
/// (re-delegated to `RobustScaler`, then `StandardScaler`, as `AutoScaler`
/// does). `MaxAbsScaler` is the last resort.
fn scaling_candidates(c: &ColumnQualityReport) -> Vec<&'static str> {
    let (Some(stats), Some(outliers)) = (c.statistics.as_ref(), c.outliers.as_ref()) else {
        return Vec::new();
    };

    let mut out = Vec::new();
    // When the second moment overflows (`skew` is NaN), the z-score count is
    // still reported but does not steer the choice: those columns go to
    // `MaxAbsScaler`, as in `AutoScaler`, because centring them on the
    // median can overflow a finite value to `Inf`.
    let zscore_outliers = outliers.zscore_outlier_count > 0 && !stats.skew.is_nan();
    if outliers.iqr_outlier_count > 0 || zscore_outliers {
        out.push("RobustScaler");
    }
    if stats.skew.is_nan() || stats.kurtosis.is_nan() {
        out.push("MaxAbsScaler");
    } else if stats.skew.abs() > 1.0 {
        out.extend(["PowerTransformer", "RobustScaler", "StandardScaler"]);
    } else {
        // `MinMaxScaler` fits its range on every non-`NaN` value, so a single
        // `±Inf` collapses the range and maps the whole column to `NaN`. No
        // other scaler has that weakness, so a column holding an infinity
        // never gets it.
        if stats.kurtosis < 2.0 && c.inf_count == 0 {
            out.push("MinMaxScaler");
        }
        out.push("StandardScaler");
    }
    out.push("MaxAbsScaler");

    // A scaler can be listed twice (an outlier column that is also skewed
    // lists `RobustScaler` again as a fallback); keep its first position.
    let mut candidates = Vec::with_capacity(out.len());
    for name in out {
        if !candidates.contains(&name) {
            candidates.push(name);
        }
    }
    candidates
}

/// Scaler suggestion for a numeric column: the first of
/// [`scaling_candidates`] whose default `fit` accepts `col`, the column `c`
/// summarises, so the suggested scaler can always be applied to the inspected
/// column.
///
/// The candidates are fitted on the column as it is, nulls, `NaN` and `±Inf`
/// included; every scaler here fits on the finite values only. Fitting stops
/// at the first candidate that accepts the column, so the usual cost is one
/// `fit` of the preferred scaler. `PowerTransformer` is the expensive one (it
/// searches for its lambda), and it is only fitted for a skewed column, where
/// no cheaper test predicts whether the transform collapses.
///
/// `None` when the column has no usable numeric summary. `MaxAbsScaler`, the
/// last candidate, accepts every column that holds a finite value, so a
/// column with a summary always gets a suggestion.
fn scaling_advice(c: &ColumnQualityReport, col: &Column) -> Option<&'static str> {
    let candidates = scaling_candidates(c);
    if candidates.is_empty() {
        return None;
    }
    let x = col.clone().into_frame();
    candidates
        .into_iter()
        .find(|name| default_scaler_fits(name, &x))
}

/// Whether the scaler named `name`, with its default settings, fits `x`.
fn default_scaler_fits(name: &str, x: &DataFrame) -> bool {
    let x = x.clone();
    match name {
        "RobustScaler" => RobustScaler::new().fit(x).is_ok(),
        "PowerTransformer" => PowerTransformer::new().fit(x).is_ok(),
        "MinMaxScaler" => MinMaxScaler::new().fit(x).is_ok(),
        "StandardScaler" => StandardScaler::new().fit(x).is_ok(),
        "MaxAbsScaler" => MaxAbsScaler::new().fit(x).is_ok(),
        _ => false,
    }
}

/// One-line statistics cell for the markdown table.
fn describe_statistics(c: &ColumnQualityReport) -> String {
    let mut parts = Vec::new();
    if let Some(s) = &c.statistics {
        parts.push(format!(
            "mean={:.3}, std={:.3}, min={:.3}, max={:.3}, median={:.3}, skew={:.3}, kurtosis={:.3}",
            s.mean, s.std, s.min, s.max, s.median, s.skew, s.kurtosis
        ));
    }
    if let Some(o) = &c.outliers {
        parts.push(format!(
            "IQR outliers={} (fences {:.3}..{:.3}), z-score={}, MAD={}",
            o.iqr_outlier_count,
            o.iqr_low_fence,
            o.iqr_high_fence,
            o.zscore_outlier_count,
            o.mad_outlier_count
        ));
    }
    if let Some(s) = &c.string_stats {
        let mode = match &s.most_frequent {
            Some((v, count)) => format!("mode={v} ({count})"),
            None => "mode=-".into(),
        };
        parts.push(format!(
            "{mode}, mean length={:.1}, max length={}",
            s.mean_length, s.max_length
        ));
    }
    if c.nan_count > 0 {
        parts.push(format!("NaN={}", c.nan_count));
    }
    if c.inf_count > 0 {
        parts.push(format!("Inf={}", c.inf_count));
    }
    parts.join("; ")
}

/// Comma-separated list on one report line, or `none` when empty.
fn list_or_none(items: &[String]) -> String {
    if items.is_empty() {
        "none".into()
    } else {
        items
            .iter()
            .map(|item| single_line(item))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preprocessing::imputer::SimpleImputer;
    use crate::traits::{Fit, Transform};
    use approx::assert_relative_eq;

    fn col(name: &str, vals: &[f64]) -> Column {
        Column::from(Series::new(name.into(), vals))
    }

    fn scol(name: &str, vals: &[&str]) -> Column {
        Column::from(Series::new(name.into(), vals))
    }

    fn df(cols: Vec<Column>) -> DataFrame {
        let n = cols[0].len();
        DataFrame::new(n, cols).unwrap()
    }

    fn report(df: &DataFrame) -> DataQualityReport {
        DataQualityReport::from_dataframe(df).unwrap()
    }

    fn column<'a>(r: &'a DataQualityReport, name: &str) -> &'a ColumnQualityReport {
        r.columns.iter().find(|c| c.name == name).unwrap()
    }

    /// Cells that Polars compares as equal in several bit patterns, plus nulls.
    fn cell() -> impl proptest::strategy::Strategy<Value = Option<f64>> {
        let other_nan = f64::from_bits(0xfff8_0000_0000_1234);
        proptest::sample::select(vec![
            None,
            Some(0.0),
            Some(-0.0),
            Some(f64::NAN),
            Some(other_nan),
            Some(1.0),
        ])
    }

    proptest::proptest! {
        /// Grouping by hash must report what comparing every pair of columns
        /// reports. Every column is `base` with up to two cells replaced, in
        /// one of several dtypes, and is split into chunks at its own row.
        #[test]
        fn prop_duplicate_columns_match_pairwise_comparison(
            base in proptest::collection::vec(cell(), 20),
            edits in proptest::collection::vec(
                (proptest::collection::vec((0usize..20, cell()), 0..3), 0usize..20),
                2..16,
            ),
        ) {
            let cols: Vec<Column> = edits
                .iter()
                .enumerate()
                .map(|(i, (edits, split))| {
                    let mut values = base.clone();
                    for &(row, value) in edits {
                        values[row] = value;
                    }
                    let s = Series::new(format!("c{i}").into(), values);
                    let s = match i % 5 {
                        2 => s.cast(&DataType::Float32).unwrap(),
                        3 => s.cast(&DataType::String).unwrap(),
                        // Not hashed.
                        4 => s
                            .f64()
                            .unwrap()
                            .iter()
                            .map(|v| v.map(|v| Series::new("".into(), [v])))
                            .collect::<ListChunked>()
                            .with_name(s.name().clone())
                            .into_series(),
                        _ => s,
                    };
                    let mut chunked = s.slice(0, *split);
                    chunked.append(&s.slice(*split as i64, 20)).unwrap();
                    chunked.into()
                })
                .collect();
            let expected: Vec<String> = cols
                .iter()
                .enumerate()
                .filter(|&(i, col)| cols[..i].iter().any(|c| is_duplicate_of(col, c)))
                .map(|(_, col)| col.name().to_string())
                .collect();
            proptest::prop_assert_eq!(duplicate_columns(&cols), expected);
        }
    }

    #[test]
    fn test_numeric_stats_with_nan_moments_equals_itself() {
        let s = NumericStats {
            mean: 1.0,
            std: 0.0,
            min: 1.0,
            max: 1.0,
            median: 1.0,
            skew: f64::NAN,
            kurtosis: f64::NAN,
        };
        assert_eq!(s, s.clone());
        let other = NumericStats { mean: 2.0, ..s };
        assert_ne!(s, other);
        let finite_skew = NumericStats { skew: 0.0, ..s };
        assert_ne!(s, finite_skew);
    }

    #[test]
    fn test_reports_with_constant_column_compare_equal() {
        let frame = df(vec![col("c", &[4.0, 4.0, 4.0]), col("x", &[1.0, 2.0, 3.0])]);
        let a = report(&frame);
        let b = report(&frame);
        assert!(column(&a, "c").statistics.as_ref().unwrap().skew.is_nan());
        assert_eq!(a, b);
    }

    #[test]
    fn test_empty_dataframe_errors() {
        let empty = DataFrame::empty();
        assert!(matches!(
            DataQualityReport::from_dataframe(&empty),
            Err(Error::InvalidInput(_))
        ));
        // A DataFrame::new(rows, vec![]) is (rows, 0) — no columns either.
        let zero_width = DataFrame::new(3, vec![]).unwrap();
        assert!(matches!(
            DataQualityReport::from_dataframe(&zero_width),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn test_column_report_fields_match_expected() {
        let x = Column::from(Series::new(
            "x".into(),
            &[Some(1.0_f64), None, Some(3.0), Some(5.0)],
        ));
        let r = report(&df(vec![x]));
        let c = column(&r, "x");

        assert_eq!(c.dtype, DataType::Float64);
        assert_eq!(c.null_count, 1);
        assert_eq!(c.non_null_count, 3);
        assert_relative_eq!(c.null_fraction, 0.25);
        assert_eq!(c.unique_count, 3);
        assert_eq!(c.cardinality, Cardinality::Low);
        assert_eq!(c.nan_count, 0);

        let s = c.statistics.as_ref().unwrap();
        assert_relative_eq!(s.mean, 3.0);
        assert_relative_eq!(s.min, 1.0);
        assert_relative_eq!(s.max, 5.0);
        assert_relative_eq!(s.median, 3.0);
    }

    #[test]
    fn test_overall_fields_match_expected() {
        let r = report(&df(vec![
            col("a", &[1.0, 2.0, 3.0]),
            col("b", &[4.0, 5.0, 6.0]),
        ]));
        assert_eq!(r.overall.total_cells, 6);
        assert_eq!(r.overall.total_nulls, 0);
        assert_relative_eq!(r.overall.overall_null_fraction, 0.0);
    }

    #[test]
    fn test_duplicated_rows_counted() {
        // Polars marks every member of a duplicate group, so `[1, 1, 2]`
        // reports two duplicated rows, not one.
        let r = report(&df(vec![col("a", &[1.0, 1.0, 2.0])]));
        assert_eq!(r.overall.duplicated_rows, 2);
        assert!(matches!(
            r.recommendations
                .iter()
                .find(|x| matches!(x, Recommendation::RemoveDuplicates { .. })),
            Some(Recommendation::RemoveDuplicates { .. })
        ));
    }

    #[test]
    fn test_no_duplicated_rows_recommendation_when_unique() {
        let r = report(&df(vec![col("a", &[1.0, 2.0, 3.0])]));
        assert_eq!(r.overall.duplicated_rows, 0);
        assert!(
            !r.recommendations
                .iter()
                .any(|x| matches!(x, Recommendation::RemoveDuplicates { .. }))
        );
    }

    #[test]
    fn test_constant_column_listed_and_dropped() {
        let r = report(&df(vec![
            col("k", &[7.0, 7.0, 7.0]),
            col("v", &[1.0, 2.0, 3.0]),
        ]));
        assert_eq!(r.overall.constant_columns, vec!["k".to_string()]);
        assert!(r.recommendations.iter().any(|x| matches!(
            x,
            Recommendation::DropColumn { name, .. } if name == "k"
        )));
    }

    #[test]
    fn test_constant_string_column_listed() {
        let r = report(&df(vec![scol("s", &["a", "a", "a"])]));
        assert_eq!(r.overall.constant_columns, vec!["s".to_string()]);
    }

    #[test]
    fn test_near_duplicate_columns_not_listed() {
        let r = report(&df(vec![
            col("a", &[1.0, 2.0, 3.0]),
            col("b", &[1.0, 2.0, 3.5]),
        ]));
        assert!(r.overall.duplicate_columns.is_empty());
    }

    #[test]
    fn test_all_null_column_reports_drop_and_no_stats() {
        let x = Column::from(Series::new("n".into(), &[None::<f64>, None, None]));
        let r = report(&df(vec![x]));
        let c = column(&r, "n");
        assert_eq!(c.null_count, 3);
        assert_eq!(c.unique_count, 0);
        assert!(c.statistics.is_none());
        assert!(c.outliers.is_none());
        assert_relative_eq!(c.null_fraction, 1.0);
        assert!(r.recommendations.iter().any(|x| matches!(
            x,
            Recommendation::DropColumn { name, reason } if name == "n" && reason.contains("null")
        )));
    }

    #[test]
    fn test_all_null_column_is_constant() {
        let x = Column::from(Series::new("n".into(), &[None::<f64>, None]));
        let r = report(&df(vec![x]));
        assert_eq!(r.overall.constant_columns, vec!["n".to_string()]);
    }

    #[test]
    fn test_nan_is_non_null_and_counted_separately() {
        let x = Column::from(Series::new("x".into(), &[f64::NAN, f64::NAN, 2.0]));
        let r = report(&df(vec![x]));
        let c = column(&r, "x");
        assert_eq!(c.null_count, 0);
        assert_eq!(c.nan_count, 2);
        assert_eq!(c.non_null_count, 3);
        // Only the finite value feeds the statistics.
        assert_relative_eq!(c.statistics.as_ref().unwrap().mean, 2.0);
    }

    #[test]
    fn test_infinite_values_are_counted_separately() {
        let x = Column::from(Series::new(
            "x".into(),
            &[
                Some(1.0_f64),
                Some(f64::INFINITY),
                Some(f64::NEG_INFINITY),
                None,
            ],
        ));
        let r = report(&df(vec![x]));
        let c = column(&r, "x");
        assert_eq!(c.null_count, 1);
        assert_eq!(c.nan_count, 0);
        assert_eq!(c.inf_count, 2);
        // Only the finite value feeds the moments.
        assert_eq!(c.statistics.as_ref().unwrap().mean, 1.0);
    }

    #[test]
    fn test_all_infinite_column_reports_no_statistics() {
        let x = Column::from(Series::new("x".into(), &[f64::INFINITY, f64::NEG_INFINITY]));
        let r = report(&df(vec![x]));
        let c = column(&r, "x");
        assert_eq!(c.inf_count, 2);
        assert!(c.statistics.is_none());
        assert!(c.outliers.is_none());
    }

    #[test]
    fn test_infinite_column_is_not_offered_minmax_scaler() {
        // `MinMaxScaler` fits its range on non-NaN values, so an infinity
        // collapses the range and maps every value to NaN.
        let vals = [1.0_f64, 2.0, 3.0, 4.0, f64::INFINITY];
        let r = report(&df(vec![col("x", &vals)]));
        assert!(!r.recommendations.iter().any(|x| matches!(
            x,
            Recommendation::ScaleColumn { suggested_scaler, .. } if suggested_scaler == "MinMaxScaler"
        )));
    }

    #[test]
    fn test_overflowing_third_moment_still_yields_finite_skew() {
        // |x| ~ 1e150 keeps the variance finite but overflows the raw third
        // moment to inf; dividing by the standard deviation before cubing keeps
        // the moment exact.
        let vals = [1e150_f64, 2e150, 3e150, 4e150, 5e150, 6e150];
        let r = report(&df(vec![col("x", &vals)]));
        let c = column(&r, "x");
        let s = c.statistics.as_ref().unwrap();
        assert!(s.skew.is_finite());
        assert!(s.kurtosis.is_finite());
        // The moments are usable, so the shape tests run: an overflowing but
        // finite column must not fall through to the overflow sentinel.
        assert!(
            !r.recommendations.iter().any(|x| matches!(
                x,
                Recommendation::ScaleColumn { suggested_scaler, .. }
                    if suggested_scaler == "MaxAbsScaler"
            )),
            "a finite column with usable moments must not fall through to MaxAbsScaler"
        );
    }

    #[test]
    fn test_skewed_column_with_overflowing_moment_advises_median() {
        // Mostly one value with a single large one: right-skewed (skew > 1) and
        // large enough that the raw third moment overflows.
        let mut vals: Vec<Option<f64>> = [1e150_f64, 1e150, 1e150, 1e150, 1e150, 1e151]
            .into_iter()
            .map(Some)
            .collect();
        vals.push(None);
        let x = Column::from(Series::new("x".into(), vals));
        let r = report(&df(vec![x]));
        let s = column(&r, "x").statistics.as_ref().unwrap();
        assert!(s.skew.abs() > 1.0, "skew should be measurable: {}", s.skew);
        assert!(r.recommendations.iter().any(|x| matches!(
            x,
            Recommendation::ImputeColumn { suggested_strategy, .. } if suggested_strategy == "Median"
        )));
    }

    #[test]
    fn test_all_nan_column_has_no_statistics() {
        let x = Column::from(Series::new("x".into(), &[f64::NAN, f64::NAN]));
        let r = report(&df(vec![x]));
        let c = column(&r, "x");
        assert_eq!(c.nan_count, 2);
        assert_relative_eq!(c.null_fraction, 0.0);
        assert!(c.statistics.is_none());
        assert!(
            !r.recommendations
                .iter()
                .any(|x| matches!(x, Recommendation::ImputeColumn { .. }))
        );
    }

    #[test]
    fn test_null_adjusted_unique_count_ignores_null() {
        let x = Column::from(Series::new("x".into(), &[Some(1.0_f64), None, Some(1.0)]));
        let r = report(&df(vec![x]));
        assert_eq!(column(&r, "x").unique_count, 1);
        assert_eq!(r.overall.constant_columns, vec!["x".to_string()]);
    }

    #[test]
    fn test_single_row_degenerate_stats() {
        let r = report(&df(vec![col("x", &[4.0])]));
        let s = column(&r, "x").statistics.as_ref().unwrap();
        assert_relative_eq!(s.mean, 4.0);
        assert_relative_eq!(s.min, 4.0);
        assert_relative_eq!(s.max, 4.0);
        assert_relative_eq!(s.median, 4.0);
        assert_relative_eq!(s.std, 0.0);
        assert!(s.skew.is_nan());
        assert!(s.kurtosis.is_nan());
    }

    #[test]
    fn test_fractional_constant_column_has_no_rounding_spread() {
        // `sum() / n` rounds three copies of `0.1` to `0.10000000000000002`,
        // which used to leave a non-zero variance and a skew of -1 (#497).
        for n in [2, 3, 5] {
            let vals = vec![0.1_f64; n];
            let r = report(&df(vec![col("k", &vals)]));
            let s = column(&r, "k").statistics.as_ref().unwrap();
            assert_eq!(s.mean, 0.1, "n={n}");
            assert_eq!(s.std, 0.0, "n={n}");
            assert!(s.skew.is_nan(), "n={n}");
            assert!(s.kurtosis.is_nan(), "n={n}");
        }
    }

    #[test]
    fn test_cardinality_buckets() {
        let low: Vec<f64> = (0..19).map(|v| v as f64).collect();
        let medium: Vec<f64> = (0..20).map(|v| v as f64).collect();
        let edge: Vec<f64> = (0..1000).map(|v| v as f64).collect();
        let mut frames = vec![low, medium, edge];
        frames.push((0..1001).map(|v| v as f64).collect());

        let mut out = Vec::new();
        for vals in frames {
            let r = report(&df(vec![col("x", &vals)]));
            out.push(column(&r, "x").cardinality);
        }
        assert_eq!(
            out,
            vec![
                Cardinality::Low,
                Cardinality::Medium,
                Cardinality::High,
                Cardinality::High
            ]
        );
    }

    #[test]
    fn test_outlier_counts() {
        // One planted extreme value in an otherwise uniform spread.
        let mut vals: Vec<f64> = (0..21).map(|v| v as f64).collect();
        vals.push(1000.0);
        let r = report(&df(vec![col("x", &vals)]));
        let o = column(&r, "x").outliers.as_ref().unwrap();
        assert!(o.iqr_high_fence < 1000.0);
        assert_eq!(o.iqr_outlier_count, 1);
        assert_eq!(o.zscore_outlier_count, 1);
        assert_eq!(o.mad_outlier_count, 1);
    }

    #[test]
    fn test_no_outliers_on_tight_spread() {
        let vals: Vec<f64> = (0..30).map(|v| v as f64).collect();
        let r = report(&df(vec![col("x", &vals)]));
        let o = column(&r, "x").outliers.as_ref().unwrap();
        assert_eq!(o.iqr_outlier_count, 0);
        assert_eq!(o.zscore_outlier_count, 0);
        assert_eq!(o.mad_outlier_count, 0);
    }

    #[test]
    fn test_zero_spread_reports_no_outliers() {
        let r = report(&df(vec![col("k", &[3.0, 3.0, 3.0, 3.0])]));
        let o = column(&r, "k").outliers.as_ref().unwrap();
        assert_eq!(o.iqr_outlier_count, 0);
        assert_eq!(o.zscore_outlier_count, 0);
        assert_eq!(o.mad_outlier_count, 0);
    }

    #[test]
    fn test_string_stats() {
        let r = report(&df(vec![scol("s", &["aa", "bbb", "aa", "c"])]));
        let c = column(&r, "s");
        let s = c.string_stats.as_ref().unwrap();
        assert_eq!(s.most_frequent, Some(("aa".to_string(), 2)));
        assert_relative_eq!(s.mean_length, (2.0 + 3.0 + 2.0 + 1.0) / 4.0);
        assert_eq!(s.max_length, 3);
        assert_eq!(c.unique_count, 3);
        assert_eq!(c.cardinality, Cardinality::Low);
        assert!(c.statistics.is_none());
        assert!(c.outliers.is_none());
    }

    #[test]
    fn test_string_most_frequent_tie_breaks_on_first_appearance() {
        let r = report(&df(vec![scol("s", &["b", "a"])]));
        let s = column(&r, "s").string_stats.as_ref().unwrap();
        assert_eq!(s.most_frequent, Some(("b".to_string(), 1)));
    }

    #[test]
    fn test_string_most_frequent_tie_on_max_count_follows_first_appearance() {
        // Both values reach count 2, but "b" appeared first, so it is the mode.
        let r = report(&df(vec![scol("s", &["b", "a", "a", "b"])]));
        let s = column(&r, "s").string_stats.as_ref().unwrap();
        assert_eq!(s.most_frequent, Some(("b".to_string(), 2)));
    }

    #[test]
    fn test_string_column_with_null_ignores_null_in_mode() {
        let x = Column::from(Series::new("s".into(), &[Some("a"), None, Some("a")]));
        let r = report(&df(vec![x]));
        let c = column(&r, "s");
        assert_eq!(c.null_count, 1);
        assert_eq!(c.unique_count, 1);
        let s = c.string_stats.as_ref().unwrap();
        assert_eq!(s.most_frequent, Some(("a".to_string(), 2)));
        assert_relative_eq!(s.mean_length, 1.0);
        assert_eq!(s.max_length, 1);
    }

    #[test]
    fn test_recommendations_cover_impute_drop_encode_scale() {
        let x = Column::from(Series::new(
            "num".into(),
            &[Some(1.0_f64), None, Some(3.0), Some(4.0)],
        ));
        let r = report(&df(vec![
            x,
            scol("cat", &["a", "b", "a", "b"]),
            col("k", &[5.0, 5.0, 5.0, 5.0]),
        ]));

        assert!(r.recommendations.iter().any(|x| matches!(
            x,
            Recommendation::ImputeColumn { name, suggested_strategy }
                if name == "num" && suggested_strategy == "Mean"
        )));
        assert!(r.recommendations.iter().any(|x| matches!(
            x,
            Recommendation::ScaleColumn { name, .. } if name == "num"
        )));
        assert!(r.recommendations.iter().any(|x| matches!(
            x,
            Recommendation::EncodeColumn { name, .. } if name == "cat"
        )));
        assert!(r.recommendations.iter().any(|x| matches!(
            x,
            Recommendation::DropColumn { name, .. } if name == "k"
        )));
    }

    #[test]
    fn test_nan_only_missing_values_get_imputation_before_scaling() {
        let frame = df(vec![col("num", &[1.0, 2.0, 3.0, f64::NAN, 5.0, 6.0])]);
        let r = report(&frame);
        let c = column(&r, "num");
        assert_eq!(c.null_count, 0);
        assert_eq!(c.nan_count, 1);
        assert!(matches!(
            r.recommendations.as_slice(),
            [
                Recommendation::ImputeColumn { name, suggested_strategy },
                Recommendation::ScaleColumn { name: scaled, .. },
            ] if name == "num" && suggested_strategy == "Mean" && scaled == "num"
        ));
    }

    /// #652: the Mean fill of extreme finite values is finite, so
    /// `SimpleImputer::mean` fits and the report recommends it.
    #[test]
    fn test_extreme_finite_values_get_a_mean_fill() {
        for value in [f64::MAX, -f64::MAX] {
            let values = [Some(value), Some(value), Some(f64::NAN), None];
            let frame = df(vec![Column::from(Series::new("num".into(), &values))]);
            let r = report(&frame);
            let stats = column(&r, "num").statistics.as_ref().unwrap();
            assert_eq!(stats.mean, value);
            assert_eq!(stats.std, 0.0);
            assert!(stats.skew.is_nan());
            assert!(stats.kurtosis.is_nan());

            SimpleImputer::mean().fit(frame).unwrap();
            assert!(r.recommendations.iter().any(|rec| matches!(
                rec,
                Recommendation::ImputeColumn { suggested_strategy, .. }
                    if suggested_strategy == "Mean"
            )));
        }
        let values = [Some(f64::MAX), Some(f64::MAX), Some(-f64::MAX), None];
        let frame = df(vec![Column::from(Series::new("num".into(), &values))]);
        SimpleImputer::mean().fit(frame).unwrap();
    }

    #[test]
    fn test_report_omits_nonfinite_mean_fills() {
        for values in [
            &[1.0, 2.0, 3.0, f64::INFINITY][..],
            &[1.0, 2.0, 3.0, f64::NEG_INFINITY],
            &[1.0, 2.0, 3.0, f64::NEG_INFINITY, f64::INFINITY],
        ] {
            for missing in [Some(f64::NAN), None] {
                let values: Vec<_> = values.iter().copied().map(Some).chain([missing]).collect();
                let frame = df(vec![Column::from(Series::new("num".into(), &values))]);
                let err = SimpleImputer::mean().fit(frame.clone()).unwrap_err();
                assert!(matches!(err, Error::InvalidInput(_)));

                let r = report(&frame);
                assert!(
                    !r.recommendations
                        .iter()
                        .any(|x| matches!(x, Recommendation::ImputeColumn { .. })),
                    "reported {:?} for {values:?}, but fit returned {err}",
                    r.recommendations
                );
            }
        }
    }

    #[test]
    fn test_report_recommends_finite_median_with_infinities() {
        for (infinities, fill) in [
            (
                &[f64::NEG_INFINITY, f64::NEG_INFINITY, f64::INFINITY][..],
                2.0,
            ),
            (
                &[
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                ][..],
                1.5,
            ),
        ] {
            let mut vals = vec![0.0, 1.0, 2.0, 3.0, 4.0, 100.0];
            vals.extend_from_slice(infinities);
            vals.push(f64::NAN);
            let frame = df(vec![col("num", &vals)]);
            let r = report(&frame);
            assert!(r.recommendations.iter().any(|x| matches!(
                x,
                Recommendation::ImputeColumn { suggested_strategy, .. } if suggested_strategy == "Median"
            )));

            let mut imputer = SimpleImputer::median();
            imputer.fit(frame.clone()).unwrap();
            let filled = imputer.transform(frame).unwrap();
            assert_eq!(
                filled
                    .column("num")
                    .unwrap()
                    .f64()
                    .unwrap()
                    .get(vals.len() - 1),
                Some(fill)
            );
        }
    }

    #[test]
    fn test_report_omits_median_fills_with_infinite_middle_values() {
        for inf in [f64::NEG_INFINITY, f64::INFINITY] {
            let mut vals = vec![0.0, 1.0, 2.0, 3.0, 4.0, 100.0];
            vals.extend([inf; 6]);
            vals.push(f64::NAN);
            let frame = df(vec![col("num", &vals)]);
            let err = SimpleImputer::median().fit(frame.clone()).unwrap_err();
            assert!(matches!(err, Error::InvalidInput(_)));

            let r = report(&frame);
            assert!(
                !r.recommendations
                    .iter()
                    .any(|x| matches!(x, Recommendation::ImputeColumn { .. })),
                "reported {:?} for {vals:?}, but fit returned {err}",
                r.recommendations
            );
        }
    }

    /// The scaler a report suggests for `name`, if any.
    fn suggested_scaler(r: &DataQualityReport, name: &str) -> Option<String> {
        r.recommendations.iter().find_map(|x| match x {
            Recommendation::ScaleColumn {
                name: n,
                suggested_scaler,
            } if n == name => Some(suggested_scaler.clone()),
            _ => None,
        })
    }

    #[test]
    fn test_zero_iqr_outlier_column_does_not_recommend_robust() {
        // 99 equal values and one outlier: the outlier rules fire, but the IQR
        // is zero, so `RobustScaler::fit` rejects the column (#305).
        let frame = df(vec![col("x", &zero_iqr_values())]);
        assert!(RobustScaler::new().fit(frame.clone()).is_err());
        assert_ne!(fitting_scaler(&frame, "x"), "RobustScaler");
    }

    #[test]
    fn test_collapsing_power_column_falls_back_like_auto_scaler() {
        // Right-skewed and near-constant: the power transform collapses it
        // and the IQR is zero, so `AutoScaler` lands on `StandardScaler`.
        let frame = df(vec![col("x", &[1000.0, 1000.0, 1000.0, 1000.0, 1262.0])]);
        assert!(PowerTransformer::new().fit(frame.clone()).is_err());

        assert_eq!(
            suggested_scaler(&report(&frame), "x").as_deref(),
            Some("StandardScaler")
        );
        let mut auto = crate::preprocessing::auto_scaler::AutoScaler::new();
        auto.fit(frame).unwrap();
        assert_eq!(auto.chosen_name(), Some("StandardScaler"));
    }

    #[test]
    fn test_spread_outlier_column_still_recommends_robust() {
        // A real spread with one far outlier keeps the robust suggestion.
        let mut vals: Vec<f64> = (0..99).map(f64::from).collect();
        vals.push(10_000.0);
        let frame = df(vec![col("x", &vals)]);
        assert_eq!(
            suggested_scaler(&report(&frame), "x").as_deref(),
            Some("RobustScaler")
        );
    }

    /// The scaler suggested for `name`, which must exist and must fit the
    /// column as it is in `frame`.
    fn fitting_scaler(frame: &DataFrame, name: &str) -> String {
        let scaler = suggested_scaler(&report(frame), name)
            .unwrap_or_else(|| panic!("no scaler suggested for {name:?}"));
        let column = frame.column(name).unwrap().clone().into_frame();
        assert!(
            default_scaler_fits(&scaler, &column),
            "suggested {scaler} for {name:?}, which rejects the column"
        );
        scaler
    }

    /// 99 equal values and one far outlier: the issue's zero-IQR column.
    fn zero_iqr_values() -> Vec<f64> {
        let mut vals = vec![5.0; 99];
        vals.push(1005.0);
        vals
    }

    #[test]
    fn test_constant_finite_part_falls_back_to_max_abs() {
        // Finite values are all equal, but NaN and Inf keep the column from
        // counting as constant: only `MaxAbsScaler` accepts it.
        let frame = df(vec![col("x", &[5.0, 5.0, 5.0, f64::NAN, f64::INFINITY])]);
        assert!(StandardScaler::new().fit(frame.clone()).is_err());
        assert_eq!(fitting_scaler(&frame, "x"), "MaxAbsScaler");
    }

    #[test]
    fn test_small_range_column_gets_min_max() {
        // A range far below `f64::EPSILON` is still a range: the shape tests
        // pick `MinMaxScaler`, and it now fits the column (#558) instead of
        // rejecting it as constant and falling back.
        let frame = df(vec![col("x", &[1e-160, 2e-160, 3e-160, 4e-160, 5e-160])]);
        assert!(MinMaxScaler::new().fit(frame.clone()).is_ok());
        assert_eq!(fitting_scaler(&frame, "x"), "MinMaxScaler");
    }

    #[test]
    fn test_suggested_scaler_always_fits_the_column() {
        let nan = f64::NAN;
        let inf = f64::INFINITY;
        let shapes: Vec<Vec<f64>> = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            (1..=50).map(|i| f64::from(i).powi(3)).collect(),
            (1..=50).map(|i| -f64::from(i).powi(3)).collect(),
            vec![0.0, 0.0, 0.0, 0.0, 1.0],
            vec![-3.0, -3.0, -3.0, 7.0, -3.0, -3.0],
            vec![-1000.0, -1000.0, -1000.0, -1000.0, -1262.0],
            // Huge and tiny magnitudes.
            vec![1e300, -1e300, 1e300, -1e300, 0.5],
            vec![f64::MAX, -f64::MAX, 1.0, 2.0, 3.0],
            vec![1e308, 1.7e308, 1.2e308, 1.5e308, 1.1e308],
            vec![1e-300, 2e-300, 3e-300, 4e-300, 5e-300],
            // Near-constant.
            vec![1.0, 1.0 + 1e-15, 1.0, 1.0 + 2e-15, 1.0],
            vec![1e9, 1e9 + 1e-6, 1e9, 1e9 + 2e-6, 1e9, 1e9],
            vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 400.0],
            // NaN and Inf beside the finite values.
            vec![2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 9.0, nan],
            vec![1.0, 2.0, 3.0, 4.0, 5.0, inf],
            vec![1.0, 2.0, 3.0, 4.0, 5.0, -inf],
            vec![0.0, 0.0, 0.0, nan],
            vec![0.0, 0.0, 0.0, inf],
            vec![3.0, nan],
            vec![1.0, 8.0, 27.0, 64.0, 125.0, 216.0, 343.0, 512.0, nan, inf],
        ];
        for vals in shapes {
            let frame = df(vec![col("x", &vals)]);
            let scaler = suggested_scaler(&report(&frame), "x")
                .unwrap_or_else(|| panic!("no scaler suggested for {vals:?}"));
            assert!(
                default_scaler_fits(&scaler, &frame),
                "suggested {scaler} for {vals:?}, which rejects the column"
            );
        }
    }

    #[test]
    fn test_suggested_scaler_fits_a_column_with_nulls() {
        // Nulls do not change the advice: every scaler fits on the finite
        // values, so the zero-IQR column still moves off `RobustScaler` and a
        // skewed column keeps `PowerTransformer`.
        let mut zero_iqr: Vec<Option<f64>> = zero_iqr_values().into_iter().map(Some).collect();
        zero_iqr.push(None);
        let skewed: Vec<Option<f64>> = (1..=101)
            .map(|i| (i != 7).then(|| f64::from(i).powi(3)))
            .collect();
        let frame = df(vec![
            Column::from(Series::new("zero_iqr".into(), &zero_iqr)),
            Column::from(Series::new("skewed".into(), &skewed)),
        ]);
        assert_ne!(fitting_scaler(&frame, "zero_iqr"), "RobustScaler");
        assert_eq!(fitting_scaler(&frame, "skewed"), "PowerTransformer");
    }

    #[test]
    fn test_scaling_advice_does_not_depend_on_the_column_name() {
        // The check runs on the column itself, never on a name lookup, so
        // names that look like a regex or a selector get the same advice.
        let vals = zero_iqr_values();
        let expected = fitting_scaler(&df(vec![col("x", &vals)]), "x");
        for name in [
            "",
            "a b",
            "^.*$",
            "*",
            "a|b",
            "a,b",
            "`q`",
            "x\ny",
            "naïve ☃",
        ] {
            let frame = df(vec![col(name, &vals), col("other", &[1.0; 100])]);
            assert_eq!(fitting_scaler(&frame, name), expected, "column {name:?}");
        }
    }

    #[test]
    fn test_scaling_advice_is_per_column_in_a_mixed_frame() {
        // Each column gets the advice it gets alone; a column that needs a
        // fallback does not move its neighbours, and columns that are not
        // `Float64`, or are dropped, get no scaler.
        let ramp: Vec<f64> = (0..100).map(f64::from).collect();
        let mut spread = ramp[..99].to_vec();
        spread.push(10_000.0);
        let cubic: Vec<f64> = (1..=100).map(|i| f64::from(i).powi(3)).collect();
        let labels: Vec<String> = (0..100).map(|i| format!("v{}", i % 3)).collect();
        let frame = df(vec![
            col("zero_iqr", &zero_iqr_values()),
            col("spread", &spread),
            col("^.*$", &ramp),
            Column::from(Series::new("int".into(), (0..100i64).collect::<Vec<_>>())),
            Column::from(Series::new("label".into(), labels)),
            col("constant", &[2.0; 100]),
            col("cubic", &cubic),
        ]);
        let r = report(&frame);
        for name in ["zero_iqr", "spread", "^.*$", "cubic"] {
            let alone = df(vec![frame.column(name).unwrap().clone()]);
            assert_eq!(
                fitting_scaler(&frame, name),
                fitting_scaler(&alone, name),
                "column {name:?}"
            );
        }
        assert_eq!(fitting_scaler(&frame, "spread"), "RobustScaler");
        assert_eq!(fitting_scaler(&frame, "^.*$"), "MinMaxScaler");
        assert_eq!(fitting_scaler(&frame, "cubic"), "PowerTransformer");
        for name in ["int", "label", "constant"] {
            assert_eq!(suggested_scaler(&r, name), None, "column {name:?}");
        }
    }

    #[test]
    fn test_low_cardinality_string_recommends_one_hot() {
        let r = report(&df(vec![scol("cat", &["a", "b", "a"])]));
        assert!(r.recommendations.iter().any(|x| matches!(
            x,
            Recommendation::EncodeColumn { suggested_encoder, .. } if suggested_encoder == "OneHotEncoder"
        )));
    }

    #[test]
    fn test_high_cardinality_string_recommends_feature_hasher() {
        let vals: Vec<String> = (0..1000).map(|v| format!("c{v}")).collect();
        let refs: Vec<&str> = vals.iter().map(|s| s.as_str()).collect();
        let r = report(&df(vec![scol("cat", &refs)]));
        assert!(r.recommendations.iter().any(|x| matches!(
            x,
            Recommendation::EncodeColumn { suggested_encoder, .. } if suggested_encoder == "FeatureHasher"
        )));
    }

    #[test]
    fn test_skewed_column_recommends_power_transformer() {
        // Cubed values: right-skewed (skew > 1) but with no IQR/z-score/MAD
        // outlier, so the scaler advice falls through to the skew test.
        let vals: Vec<f64> = (1..=30).map(|v| (v * v * v) as f64).collect();
        let r = report(&df(vec![col("x", &vals)]));
        assert!(r.recommendations.iter().any(|x| matches!(
            x,
            Recommendation::ScaleColumn { suggested_scaler, .. } if suggested_scaler == "PowerTransformer"
        )));
    }

    #[test]
    fn test_clean_frame_has_only_scale_recommendation() {
        let vals: Vec<f64> = (0..12).map(|v| f64::from(v) * 0.5).collect();
        let r = report(&df(vec![col("x", &vals)]));
        assert!(
            r.recommendations
                .iter()
                .all(|x| matches!(x, Recommendation::ScaleColumn { .. }))
        );
        assert_eq!(r.recommendations.len(), 1);
    }

    #[test]
    fn test_recommendation_order_is_stable() {
        let x = Column::from(Series::new("num".into(), &[Some(1.0_f64), None, Some(3.0)]));
        let r = report(&df(vec![
            x,
            scol("cat", &["a", "b", "a"]),
            col("k", &[1.0, 1.0, 1.0]),
        ]));
        let kinds: Vec<&str> = r
            .recommendations
            .iter()
            .map(|x| match x {
                Recommendation::DropColumn { .. } => "drop",
                Recommendation::ImputeColumn { .. } => "impute",
                Recommendation::ScaleColumn { .. } => "scale",
                Recommendation::EncodeColumn { .. } => "encode",
                Recommendation::CleanStrings { .. } => "clean",
                Recommendation::RemoveDuplicates { .. } => "dedup",
            })
            .collect();
        assert_eq!(kinds, vec!["drop", "impute", "scale", "encode"]);
    }

    #[test]
    fn test_to_markdown_escapes_pipe_in_cell() {
        let r = report(&df(vec![
            scol("a|b", &["x|y", "x|y", "z"]),
            col("n", &[1.0, 2.0, 3.0]),
        ]));
        let md = r.to_markdown();

        assert!(
            md.contains("a\\|b"),
            "column name pipe must be escaped: {md}"
        );
        assert!(
            md.contains("x\\|y"),
            "modal value pipe must be escaped: {md}"
        );
        // The escaped pipes must not add cells: with the escapes removed, the
        // columns-table row still has the header's 9 pipes.
        for line in md
            .lines()
            .filter(|l| l.contains("a\\|b") && l.contains("| str |"))
        {
            let plain = line.replace("\\|", "");
            assert_eq!(
                plain.matches('|').count(),
                9,
                "row gained/lost a cell: {line}"
            );
        }
    }

    #[test]
    fn test_extreme_finite_columns_have_finite_mean_and_std() {
        // Summing 3 * 1e308 or squaring 1e308 deviations overflows, but the
        // mean and standard deviation themselves are representable.
        let r = report(&df(vec![
            col("constant", &[1e308, 1e308, 1e308, 1e308]),
            col("mixed", &[1e308, -1e308, 1e308, -1e308]),
        ]));
        let constant = column(&r, "constant");
        let stats = constant.statistics.as_ref().unwrap();
        assert_eq!(constant.inf_count, 0);
        assert_eq!(stats.mean, 1e308);
        assert_eq!(stats.std, 0.0);
        assert!(stats.skew.is_nan() && stats.kurtosis.is_nan());

        let mixed = column(&r, "mixed");
        let stats = mixed.statistics.as_ref().unwrap();
        assert_eq!(mixed.inf_count, 0);
        assert_eq!(stats.mean, 0.0);
        assert_eq!(stats.std, 1e308);
        // The second moment still overflows, so the shape stays undefined.
        assert!(stats.skew.is_nan() && stats.kurtosis.is_nan());
        assert_eq!(mixed.outliers.as_ref().unwrap().zscore_outlier_count, 0);
    }

    /// A z-score outlier in a column whose second moment overflows does not
    /// promote `RobustScaler`: centring on the median would turn the finite
    /// `1e308` into `Inf`, so the column keeps `MaxAbsScaler`.
    #[test]
    fn test_overflowing_column_with_zscore_outlier_keeps_max_abs_scaler() {
        let mut vals = vec![-1.5e308_f64; 26];
        vals.extend([-0.5e308; 26]);
        vals.extend([-1e308; 48]);
        vals.push(1e308);
        let r = report(&df(vec![col("x", &vals)]));
        let outliers = column(&r, "x").outliers.as_ref().unwrap();
        assert_eq!(outliers.iqr_outlier_count, 0);
        assert_eq!(outliers.zscore_outlier_count, 1);
        let scalers: Vec<&str> = r
            .recommendations
            .iter()
            .filter_map(|x| match x {
                Recommendation::ScaleColumn {
                    suggested_scaler, ..
                } => Some(suggested_scaler.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(scalers, ["MaxAbsScaler"]);
    }

    /// Only the variance overflows here, so the exact direct mean is kept
    /// rather than recomputed at a scale that loses the `1e-16`.
    #[test]
    fn test_finite_direct_mean_is_kept_when_only_variance_overflows() {
        let vals = [1e308_f64, -1e308, 1e-16];
        let direct = vals.iter().sum::<f64>() / 3.0;
        assert!(direct > 0.0);
        let r = report(&df(vec![col("x", &vals)]));
        let stats = column(&r, "x").statistics.as_ref().unwrap();
        assert_eq!(stats.mean, direct);
        assert!(stats.std.is_finite());
    }

    /// Rounding can push the scaled variance of values at `±f64::MAX` past 1;
    /// the cap keeps the rescaled standard deviation finite.
    #[test]
    fn test_scaled_std_at_f64_max_stays_finite() {
        let mut vals = vec![f64::MAX; 500_001];
        vals.extend(std::iter::repeat_n(-f64::MAX, 499_999));
        let r = report(&df(vec![col("x", &vals)]));
        let stats = column(&r, "x").statistics.as_ref().unwrap();
        assert!(
            stats.std.is_finite() && stats.std <= f64::MAX,
            "{}",
            stats.std
        );
        assert!(stats.mean.is_finite());
    }

    #[test]
    fn test_zscore_outlier_past_f64_max_deviation_is_counted() {
        // The outlier's deviation from the mean exceeds f64::MAX, but it lies
        // far more than three standard deviations out.
        let mut vals = vec![-1e308_f64; 99];
        vals.push(1.5e308);
        let r = report(&df(vec![col("x", &vals)]));
        let c = column(&r, "x");
        let stats = c.statistics.as_ref().unwrap();
        assert!(stats.mean.is_finite() && stats.std.is_finite());
        assert_eq!(c.outliers.as_ref().unwrap().zscore_outlier_count, 1);
    }

    #[test]
    fn test_zscore_outlier_is_counted_when_the_variance_underflows() {
        // The squared deviations underflow to 0, but std = sqrt(11) * 1e-200
        // / 12 is representable and the last value lies sqrt(11) > 3 sds out.
        let mut vals = vec![0.0_f64; 11];
        vals.push(1e-200);
        let r = report(&df(vec![col("x", &vals)]));
        let c = column(&r, "x");
        let std = c.statistics.as_ref().unwrap().std;
        let expected = 11.0_f64.sqrt() * 1e-200 / 12.0;
        assert!((std - expected).abs() <= 1e-15 * expected, "{std:e}");
        assert_eq!(c.outliers.as_ref().unwrap().zscore_outlier_count, 1);
    }

    #[test]
    fn test_zscore_outlier_is_counted_when_the_variance_is_subnormal() {
        // The spread is 6 units in the last places of a mean near 3.5e-142.
        let mut vals = vec![3.542629978599832e-142_f64; 10];
        vals.push(3.542629978599838e-142);
        let r = report(&df(vec![col("x", &vals)]));
        let c = column(&r, "x");
        assert_eq!(c.outliers.as_ref().unwrap().zscore_outlier_count, 1);
    }

    #[test]
    fn test_mad_outlier_past_f64_max_deviation_is_counted() {
        // Median 1e308, MAD 4.5e307: -1.7e308 is 2.7e308 from the median,
        // past the 2.0e308 fence, and both sides overflow when unscaled.
        let vals = [-1.7e308_f64, 5.5e307, 1e308, 1.45e308, 1.5e308];
        let r = report(&df(vec![col("x", &vals)]));
        let o = column(&r, "x").outliers.as_ref().unwrap();
        assert_eq!(o.mad_outlier_count, 1);
    }

    #[test]
    fn test_overflowing_moments_recommend_max_abs_scaler() {
        // |x| around 1e200 squares to inf, so skew and kurtosis come out NaN
        // and the shape tests cannot fire.
        let vals = [1e200_f64, -1e200, 1e200, -1e200, 5e199, -5e199];
        let r = report(&df(vec![col("x", &vals)]));
        let c = column(&r, "x");
        assert!(c.statistics.as_ref().unwrap().skew.is_nan());
        assert!(r.recommendations.iter().any(|x| matches!(
            x,
            Recommendation::ScaleColumn { suggested_scaler, .. } if suggested_scaler == "MaxAbsScaler"
        )));
    }

    #[test]
    fn test_to_markdown_contains_columns_and_overall() {
        let x = Column::from(Series::new("num".into(), &[Some(1.0_f64), None, Some(3.0)]));
        let r = report(&df(vec![x, scol("cat", &["a", "b", "c"])]));
        let md = r.to_markdown();

        assert!(md.contains("| num |"));
        assert!(md.contains("| cat |"));
        assert!(md.contains("Duplicated rows"));
        assert!(md.contains("Recommendations"));
        assert!(md.contains("ImputeColumn"));
        assert!(md.contains("null"));
    }

    #[test]
    fn test_markdown_overall_column_names_stay_on_one_line() {
        let r = report(&df(vec![
            col("original", &[1.0, 2.0]),
            col("duplicate\nname", &[1.0, 2.0]),
            col("constant\rname", &[3.0, 3.0]),
            col("plain", &[4.0, 4.0]),
        ]));

        assert_eq!(r.overall.duplicate_columns, ["duplicate\nname"]);
        assert_eq!(r.overall.constant_columns, ["constant\rname", "plain"]);

        let md = r.to_markdown();
        assert!(md.contains("\n- Duplicate columns: duplicate name\n"));
        assert!(md.contains("\n- Constant columns: constant name, plain\n"));
        assert!(!md.contains('\r'));
    }

    #[test]
    fn test_markdown_is_well_formed_gfm_table() {
        let r = report(&df(vec![
            col("x", &[1.0, 2.0, 3.0]),
            scol("s", &["a", "b", "a"]),
        ]));
        let md = r.to_markdown();

        // Split the markdown into runs of consecutive table lines; each run is
        // one table (header, separator, data rows) with a uniform cell count.
        let mut tables: Vec<Vec<&str>> = Vec::new();
        for line in md.lines() {
            if line.starts_with('|') {
                if tables.is_empty() {
                    tables.push(Vec::new());
                }
                tables.last_mut().unwrap().push(line);
            } else if !tables.is_empty() && !tables.last().unwrap().is_empty() {
                tables.push(Vec::new());
            }
        }
        tables.retain(|t| !t.is_empty());

        assert_eq!(
            tables.len(),
            2,
            "expected a columns table and a recommendations table, got {tables:?}"
        );
        for table in &tables {
            assert!(table.len() >= 3, "table needs header, separator and a row");
            let cells = |l: &str| l.matches('|').count();
            let header = cells(table[0]);
            for row in table {
                assert_eq!(cells(row), header, "row `{row}` has a different cell count");
            }
            assert!(table[1].contains("---"), "second row must be the separator");
        }
    }

    #[test]
    fn test_non_float_non_string_column_has_no_stats() {
        let b = Column::from(Series::new("flag".into(), &[true, false, true]));
        let r = report(&df(vec![b, col("x", &[1.0, 2.0, 3.0])]));
        let c = column(&r, "flag");
        assert_eq!(c.dtype, DataType::Boolean);
        assert_eq!(c.unique_count, 2);
        assert!(c.statistics.is_none());
        assert!(c.string_stats.is_none());
        assert_eq!(c.nan_count, 0);
    }

    #[test]
    fn test_duplicate_columns_compared_against_all_earlier_columns() {
        // a, a_copy and a_copy2 all hold the same values: both later columns
        // are redundant, not just the second one.
        let r = report(&df(vec![
            col("a", &[1.0, 2.0, 3.0]),
            col("a_copy", &[1.0, 2.0, 3.0]),
            col("a_copy2", &[1.0, 2.0, 3.0]),
        ]));
        assert_eq!(
            r.overall.duplicate_columns,
            vec!["a_copy".to_string(), "a_copy2".to_string()]
        );
    }

    #[test]
    fn test_different_dtypes_are_not_duplicates() {
        let ints = Column::from(Series::new("i".into(), &[1_i32, 2, 3]));
        let floats = col("f", &[1.0, 2.0, 3.0]);
        let r = report(&df(vec![ints, floats]));
        assert!(r.overall.duplicate_columns.is_empty());
    }

    #[test]
    fn test_print_summary_does_not_panic() {
        let r = report(&df(vec![col("x", &[1.0, 2.0, 3.0])]));
        r.print_summary();
    }
}
