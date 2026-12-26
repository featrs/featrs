//! Feature distribution drift between two datasets.
//!
//! [`DriftDetector`] is fitted on a reference frame, usually the training
//! data, and compares later frames with it column by column. The
//! [`DriftReport`] it returns says which features shifted, by how much, and
//! which statistical test found it. It is a diagnostic, not a transformer: it
//! never modifies the frame it inspects.
//!
//! **Experimental**: the API and the default thresholds may change in a minor
//! release.
//!
//! ```rust
//! use featrs::automation::drift_detector::DriftDetector;
//! use featrs::traits::Fit;
//! use polars::prelude::{Column, DataFrame, NamedFrom, Series};
//!
//! let frame = |offset: f64| {
//!     let values: Vec<f64> = (0..200).map(|i| offset + f64::from(i) / 200.0).collect();
//!     DataFrame::new(200, vec![Column::from(Series::new("x".into(), values))])
//! };
//!
//! let mut detector = DriftDetector::default();
//! detector.fit(frame(0.0)?)?;
//!
//! assert!(detector.detect(&frame(0.0)?)?.drifted_columns.is_empty());
//! assert_eq!(detector.detect(&frame(0.5)?)?.drifted_columns, ["x"]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Tests
//!
//! | Test | Columns | `statistic` | Drifted when |
//! |---|---|---|---|
//! | [`KSTest`](DriftStatTest::KSTest) | numeric | largest gap between the two empirical CDFs | p-value < `alpha` |
//! | [`ChiSquare`](DriftStatTest::ChiSquare) | categorical | chi-squared statistic | p-value < `alpha` |
//! | [`PSI`](DriftStatTest::PSI) | both | population stability index | value > `psi_threshold` |
//! | [`JS`](DriftStatTest::JS) | both | Jensen-Shannon divergence, 0 to 1 | value > `js_threshold` |
//! | [`WassDistance`](DriftStatTest::WassDistance) | numeric | Wasserstein distance in reference standard deviations | value > `wasserstein_threshold` |
//!
//! [`Auto`](DriftStatTest::Auto) uses the Kolmogorov–Smirnov test for numeric
//! columns and the chi-squared test for categorical ones. Integer and float
//! columns are numeric; `String`, `Categorical`, `Enum` and `Boolean` columns
//! are categorical. Numbers are compared as `f64`, so integers beyond 2^53 are
//! rounded. Columns of any other dtype, such as dates and lists, are
//! reported as [`DriftStatus::NotApplicable`].
//!
//! # Missing values
//!
//! Nulls, `NaN` and `±Inf` are left out of every test, so a change in the
//! share of missing values is not drift here. Use
//! [`DataQualityReport`](crate::automation::data_quality_report::DataQualityReport)
//! to look for that.
//!
//! # Choosing a test
//!
//! The p-value tests answer whether the samples differ at all. With many rows
//! they flag shifts too small to matter, and with `alpha = 0.05` about one
//! stable column in twenty is flagged by chance. When the two sides differ
//! much in size, the smaller one limits what they can detect: a million
//! reference rows against 100 current rows are about as sensitive as 100 rows
//! against a known distribution.
//!
//! The other tests answer how large the shift is, but sampling noise alone
//! raises them on small samples. Share of stable, normally distributed columns
//! flagged with the default thresholds, by rows on each side:
//!
//! | Rows | PSI | JS | Wasserstein |
//! |---|---|---|---|
//! | 50 | 78% | 69% | 100% |
//! | 100 | 23% | 15% | 94% |
//! | 200 | <1% | 0% | 69% |
//! | 500 | 0% | 0% | 20% |
//! | 1000 | 0% | 0% | 4% |
//!
//! Raise the threshold or `min_samples`, or use fewer bins, for small batches.
//!
//! PSI and JS compare bin counts, so they don't see a shift that stays inside
//! one bin. The outer bins are open: a column of zeros and ones whose ones
//! all become 1000 has a PSI of 0. The Kolmogorov–Smirnov and Wasserstein
//! tests do see it.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::f64::consts::PI;

use polars::prelude::*;
use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::traits::{Error, Fit, Result};
use crate::util::finite_f64_values;

/// Share given to an empty bin or an unseen category in the PSI, whose
/// logarithm is undefined at zero.
const PSI_EPSILON: f64 = 1e-4;

/// Statistical test used to compare a column with its reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriftStatTest {
    /// Two-sample Kolmogorov–Smirnov test, for numeric columns.
    ///
    /// The p-value is the asymptotic one with Stephens' small-sample
    /// correction. It is conservative for a column with many ties.
    KSTest,
    /// Chi-squared test of homogeneity, for categorical columns.
    ///
    /// Expected counts come from both samples together, so the sampling noise
    /// of the reference is accounted for and a category that is new in the
    /// current data needs no special case. Like every chi-squared test it is
    /// unreliable when most categories have fewer than about five rows.
    ChiSquare,
    /// Population stability index.
    ///
    /// Numeric columns are cut at the reference quantiles. An empty bin or an
    /// unseen category counts as a share of `0.0001` to keep the logarithm
    /// finite. An unseen category that holds about 4% of the current rows is
    /// then enough to reach the default threshold.
    PSI,
    /// Jensen-Shannon divergence with base-2 logarithms, on the same bins as
    /// [`PSI`](DriftStatTest::PSI). `0` means equal and `1` means disjoint.
    JS,
    /// First Wasserstein (earth mover's) distance, for numeric columns.
    WassDistance,
    /// [`KSTest`](DriftStatTest::KSTest) for numeric columns and
    /// [`ChiSquare`](DriftStatTest::ChiSquare) for categorical ones.
    Auto,
}

/// Settings of a [`DriftDetector`].
///
/// The values are checked by [`fit`](DriftDetector::fit), which returns
/// [`Error::InvalidInput`] for one it can't use.
#[derive(Debug, Clone, PartialEq)]
pub struct DriftConfig {
    /// Test to apply to every column. A column the test can't handle is
    /// reported as [`DriftStatus::NotApplicable`]. Default: `Auto`.
    pub test: DriftStatTest,
    /// Significance level of the tests with a p-value, between 0 and 1.
    /// Default: `0.05`.
    pub alpha: f64,
    /// PSI above which a column has drifted. Default: `0.25`.
    pub psi_threshold: f64,
    /// Jensen-Shannon divergence above which a column has drifted.
    /// Default: `0.05`, close to where a moderate shift has a PSI of `0.25`.
    pub js_threshold: f64,
    /// Wasserstein distance above which a column has drifted, in standard
    /// deviations of the reference column. Default: `0.1`.
    pub wasserstein_threshold: f64,
    /// Usable values a column needs on each side to be tested. Default: `50`.
    pub min_samples: usize,
    /// Quantile bins a numeric column is cut into for
    /// [`PSI`](DriftStatTest::PSI) and [`JS`](DriftStatTest::JS). Repeated
    /// values can make it fewer. A value common enough to fill a bin gets one
    /// of its own, which can make it more, but never twice as many.
    /// Default: `10`.
    pub bins_for_psi: usize,
    /// Reference values kept per column for
    /// [`KSTest`](DriftStatTest::KSTest) and
    /// [`WassDistance`](DriftStatTest::WassDistance), or `None` to keep all.
    /// A longer column is reduced to that many evenly spaced order
    /// statistics, and the Kolmogorov–Smirnov p-value then counts only the
    /// values kept. The Wasserstein statistic can be off by up to about
    /// `1 / sqrt(max_samples)`, most of all when a few rows lie far out, so a
    /// cap under 100 can flag unchanged data. Default: `None`.
    pub max_samples: Option<usize>,
}

impl Default for DriftConfig {
    fn default() -> Self {
        Self {
            test: DriftStatTest::Auto,
            alpha: 0.05,
            psi_threshold: 0.25,
            js_threshold: 0.05,
            wasserstein_threshold: 0.1,
            min_samples: 50,
            bins_for_psi: 10,
            max_samples: None,
        }
    }
}

impl DriftConfig {
    fn validate(&self) -> Result<()> {
        let invalid =
            |message: String| Err(Error::InvalidInput(format!("DriftDetector: {message}")));
        if !(self.alpha > 0.0 && self.alpha < 1.0) {
            return invalid(format!(
                "alpha must be between 0 and 1, got {}.",
                self.alpha
            ));
        }
        for (name, value) in [
            ("psi_threshold", self.psi_threshold),
            ("js_threshold", self.js_threshold),
            ("wasserstein_threshold", self.wasserstein_threshold),
        ] {
            if !(value.is_finite() && value >= 0.0) {
                return invalid(format!(
                    "{name} must be finite and not negative, got {value}."
                ));
            }
        }
        if self.min_samples == 0 {
            return invalid("min_samples must be at least 1.".into());
        }
        if self.bins_for_psi < 2 {
            return invalid(format!(
                "bins_for_psi must be at least 2, got {}.",
                self.bins_for_psi
            ));
        }
        if let Some(max) = self.max_samples
            && max < self.min_samples.max(2)
        {
            return invalid(format!(
                "max_samples must be at least 2 and at least min_samples ({}), got {max}.",
                self.min_samples
            ));
        }
        Ok(())
    }
}

/// Whether a column was tested, and why not when it wasn't.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DriftStatus {
    /// The column was compared with its reference.
    Tested,
    /// The column has too few usable values on one side.
    Skipped {
        /// What was missing, for example
        /// `"insufficient_samples: 12 current values, 50 required"`.
        reason: String,
    },
    /// The configured test has no meaning for the column: its dtype doesn't
    /// fit, or a numeric reference column is constant. A constant column that
    /// starts to vary is therefore reported here and not as drifted.
    NotApplicable {
        /// Why the test doesn't apply.
        reason: String,
    },
    /// The column is not in the reference frame.
    SchemaAdded,
}

/// Result for one column of a [`DriftReport`].
#[derive(Debug, Clone)]
pub struct ColumnDriftInfo {
    /// Column name.
    pub column: String,
    /// Column dtype.
    pub dtype: DataType,
    /// Test applied to the column. `Auto` is replaced by the test it picked,
    /// and stays only where it could not pick one.
    pub test: DriftStatTest,
    /// Whether the column was tested.
    pub status: DriftStatus,
    /// Value of the test statistic, or `NaN` when the column was not tested.
    /// The Wasserstein one is infinite when it is too large for `f64`.
    pub statistic: f64,
    /// p-value, for the tests that have one.
    pub p_value: Option<f64>,
    /// Whether the column drifted. Always `false` when it was not tested.
    pub is_drifted: bool,
    /// The divergence or distance, for `PSI`, `JS` and `WassDistance`. The
    /// Wasserstein distance is in the units of the column here, and in
    /// reference standard deviations in `statistic`. It is infinite when it
    /// is too large for `f64`.
    pub distribution_diff: Option<f64>,
}

/// Result of [`DriftDetector::detect`].
#[derive(Debug, Clone)]
pub struct DriftReport {
    /// One entry per column of the inspected frame, in frame order.
    pub per_column: Vec<ColumnDriftInfo>,
    /// Mean `statistic` of the tested columns, or `NaN` when none was tested.
    ///
    /// Statistics of different tests are not on one scale. In particular the
    /// chi-squared statistic grows with the number of rows, so with `Auto` on
    /// a frame that mixes numeric and categorical columns it dominates the
    /// mean. Compare scores only between runs with the same configuration,
    /// columns and row counts.
    pub overall_drift_score: f64,
    /// Names of the drifted columns, in frame order.
    pub drifted_columns: Vec<String>,
    /// Settings the detector was fitted with.
    pub config: DriftConfig,
}

/// What `fit` keeps of a reference column.
#[derive(Debug, Clone)]
enum Reference {
    /// Sorted values and the standard deviation of the full column.
    Sorted { values: Vec<f64>, std: f64 },
    /// Upper bin edges, the last bin being open, and the count of each bin.
    Binned { edges: Vec<f64>, counts: Vec<usize> },
    /// Count of each category.
    Categories(BTreeMap<String, usize>),
    /// The column can't be tested, whatever the current data holds.
    Untestable(DriftStatus),
}

#[derive(Debug, Clone)]
struct ReferenceColumn {
    name: String,
    dtype: DataType,
    test: DriftStatTest,
    data: Reference,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Numeric,
    Categorical,
}

/// Outcome of one test before the drift decision is packed into the report.
struct Outcome {
    statistic: f64,
    p_value: Option<f64>,
    distribution_diff: Option<f64>,
    is_drifted: bool,
}

/// Compares the columns of later frames with a reference frame.
///
/// [`fit`](DriftDetector::fit) keeps what the configured test needs of every
/// reference column: sorted values, bin counts or category counts, not the
/// frame itself. [`detect`](DriftDetector::detect) can then be called for any
/// number of frames. See the [module docs](self) for the tests.
///
/// **Experimental**: the API and the default thresholds may change in a minor
/// release.
#[derive(Debug, Clone, Default)]
pub struct DriftDetector {
    fitted: bool,
    reference: Vec<ReferenceColumn>,
    config: DriftConfig,
}

impl DriftDetector {
    /// Create a detector with the given settings.
    pub fn new(config: DriftConfig) -> Self {
        Self {
            fitted: false,
            reference: Vec::new(),
            config,
        }
    }

    /// Compare `current` with the reference frame.
    ///
    /// A column that is not in the reference is reported as
    /// [`DriftStatus::SchemaAdded`]. A column with fewer than `min_samples`
    /// usable values is reported as [`DriftStatus::Skipped`], so an empty
    /// batch gives a report without any tested column.
    ///
    /// # Errors
    ///
    /// - [`Error::NotFitted`] before a successful `fit`.
    /// - [`Error::InvalidInput`] when a reference column is missing, or when a
    ///   column has another dtype than in the reference (cast it first).
    pub fn detect(&self, current: &DataFrame) -> Result<DriftReport> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "DriftDetector has not been fitted. Call .fit(reference) before .detect().".into(),
            ));
        }
        self.check_schema(current)?;

        let reference: HashMap<&str, &ReferenceColumn> = self
            .reference
            .iter()
            .map(|r| (r.name.as_str(), r))
            .collect();
        let per_column = current
            .columns()
            .iter()
            .map(|col| match reference.get(col.name().as_str()) {
                Some(r) => self.compare(r, col),
                None => Ok(untested(col, self.config.test, DriftStatus::SchemaAdded)),
            })
            .collect::<Result<Vec<_>>>()?;

        let tested: Vec<f64> = per_column
            .iter()
            .filter(|c| c.status == DriftStatus::Tested)
            .map(|c| c.statistic)
            .collect();
        let drifted_columns = per_column
            .iter()
            .filter(|c| c.is_drifted)
            .map(|c| c.column.clone())
            .collect();
        Ok(DriftReport {
            per_column,
            overall_drift_score: mean(&tested),
            drifted_columns,
            config: self.config.clone(),
        })
    }

    fn check_schema(&self, current: &DataFrame) -> Result<()> {
        let mut missing = Vec::new();
        let mut retyped = Vec::new();
        for r in &self.reference {
            match current.column(&r.name) {
                Err(_) => missing.push(format!("'{}'", r.name)),
                Ok(col) if col.dtype() != &r.dtype => {
                    let (reference, current) = (r.dtype.to_string(), col.dtype().to_string());
                    // Nested dtypes and enums can print alike and still differ.
                    let detail = if reference == current {
                        format!("both {reference}, but not the same categories or fields")
                    } else {
                        format!("reference {reference}, current {current}")
                    };
                    retyped.push(format!("'{}' ({detail})", r.name));
                }
                Ok(_) => {}
            }
        }
        let mut problems = Vec::new();
        if !missing.is_empty() {
            problems.push(format!("missing columns: [{}].", missing.join(", ")));
        }
        if !retyped.is_empty() {
            problems.push(format!(
                "columns with another dtype than the reference: [{}]. Cast them first.",
                retyped.join(", ")
            ));
        }
        if problems.is_empty() {
            Ok(())
        } else {
            Err(Error::InvalidInput(format!(
                "DriftDetector.detect: {}",
                problems.join(" ")
            )))
        }
    }

    fn compare(&self, reference: &ReferenceColumn, col: &Column) -> Result<ColumnDriftInfo> {
        let min = self.config.min_samples;
        let outcome = match &reference.data {
            Reference::Untestable(status) => {
                return Ok(untested(col, reference.test, status.clone()));
            }
            Reference::Categories(counts) => {
                let current = category_counts(col)?;
                let n = current.values().sum();
                if n < min {
                    return Ok(untested(col, reference.test, too_few("current", n, min)));
                }
                self.compare_categories(reference.test, counts, &current)?
            }
            Reference::Sorted { values, std } => {
                let current = sorted_values(col)?;
                if current.len() < min {
                    let status = too_few("current", current.len(), min);
                    return Ok(untested(col, reference.test, status));
                }
                self.compare_sorted(reference, values, *std, &current)?
            }
            Reference::Binned { edges, counts } => {
                let current = sorted_values(col)?;
                if current.len() < min {
                    let status = too_few("current", current.len(), min);
                    return Ok(untested(col, reference.test, status));
                }
                self.divergence(reference.test, counts, &bin_counts(&current, edges))
            }
        };
        Ok(ColumnDriftInfo {
            column: reference.name.clone(),
            dtype: reference.dtype.clone(),
            test: reference.test,
            status: DriftStatus::Tested,
            statistic: outcome.statistic,
            p_value: outcome.p_value,
            is_drifted: outcome.is_drifted,
            distribution_diff: outcome.distribution_diff,
        })
    }

    fn compare_categories(
        &self,
        test: DriftStatTest,
        reference: &BTreeMap<String, usize>,
        current: &BTreeMap<String, usize>,
    ) -> Result<Outcome> {
        let names: BTreeSet<&String> = reference.keys().chain(current.keys()).collect();
        let counts = |side: &BTreeMap<String, usize>| -> Vec<usize> {
            names
                .iter()
                .map(|name| side.get(*name).copied().unwrap_or(0))
                .collect()
        };
        let (reference, current) = (counts(reference), counts(current));
        if test == DriftStatTest::ChiSquare {
            let (statistic, p) = chi_square(&reference, &current)?;
            Ok(self.significance(statistic, p))
        } else {
            Ok(self.divergence(test, &reference, &current))
        }
    }

    fn compare_sorted(
        &self,
        reference: &ReferenceColumn,
        values: &[f64],
        std: f64,
        current: &[f64],
    ) -> Result<Outcome> {
        if reference.test == DriftStatTest::KSTest {
            let statistic = ks_statistic(values, current);
            let p = ks_p_value(statistic, values.len(), current.len());
            return Ok(self.significance(statistic, p));
        }
        let distance = wasserstein(values, current, 1.0);
        let statistic = wasserstein(values, current, std);
        Ok(Outcome {
            statistic,
            p_value: None,
            distribution_diff: Some(distance),
            is_drifted: statistic > self.config.wasserstein_threshold,
        })
    }

    fn significance(&self, statistic: f64, p_value: f64) -> Outcome {
        Outcome {
            statistic,
            p_value: Some(p_value),
            distribution_diff: None,
            is_drifted: p_value < self.config.alpha,
        }
    }

    /// PSI or Jensen-Shannon divergence of two aligned lists of counts.
    fn divergence(&self, test: DriftStatTest, reference: &[usize], current: &[usize]) -> Outcome {
        let (value, threshold) = if test == DriftStatTest::PSI {
            (psi(reference, current), self.config.psi_threshold)
        } else {
            (jensen_shannon(reference, current), self.config.js_threshold)
        };
        Outcome {
            statistic: value,
            p_value: None,
            distribution_diff: Some(value),
            is_drifted: value > threshold,
        }
    }

    fn learn_frame(&self, x: &DataFrame) -> Result<Vec<ReferenceColumn>> {
        self.config.validate()?;
        if x.width() == 0 || x.height() < self.config.min_samples {
            return Err(Error::InvalidInput(format!(
                "DriftDetector.fit: the reference has {} rows and {} columns; \
                 at least {} rows (min_samples) and 1 column are required.",
                x.height(),
                x.width(),
                self.config.min_samples
            )));
        }
        x.columns().iter().map(|col| self.learn(col)).collect()
    }

    fn learn(&self, col: &Column) -> Result<ReferenceColumn> {
        let kind = kind_of(col.dtype());
        let test = resolve(self.config.test, kind);
        let data = match kind {
            None => not_applicable(format!("dtype {} is not supported", col.dtype())),
            Some(kind) if !handles(test, kind) => {
                not_applicable(format!("{test:?} doesn't apply to dtype {}", col.dtype()))
            }
            Some(Kind::Categorical) => self.learn_categories(col)?,
            Some(Kind::Numeric) => self.learn_values(col, test)?,
        };
        Ok(ReferenceColumn {
            name: col.name().to_string(),
            dtype: col.dtype().clone(),
            test,
            data,
        })
    }

    fn learn_categories(&self, col: &Column) -> Result<Reference> {
        let counts = category_counts(col)?;
        let n = counts.values().sum();
        Ok(if n < self.config.min_samples {
            Reference::Untestable(too_few("reference", n, self.config.min_samples))
        } else {
            Reference::Categories(counts)
        })
    }

    fn learn_values(&self, col: &Column, test: DriftStatTest) -> Result<Reference> {
        let values = sorted_values(col)?;
        let n = values.len();
        if n < self.config.min_samples {
            return Ok(Reference::Untestable(too_few(
                "reference",
                n,
                self.config.min_samples,
            )));
        }
        // A subnormal range is noise whose standard deviation can round to 0.
        if values[n - 1] - values[0] < f64::MIN_POSITIVE {
            return Ok(not_applicable("the reference column is constant".into()));
        }
        Ok(if matches!(test, DriftStatTest::PSI | DriftStatTest::JS) {
            let edges = quantile_edges(&values, self.config.bins_for_psi);
            let counts = bin_counts(&values, &edges);
            Reference::Binned { edges, counts }
        } else {
            Reference::Sorted {
                std: std_of_sorted(&values),
                values: match self.config.max_samples {
                    Some(max) if max < n => thin(&values, max),
                    _ => values,
                },
            }
        })
    }
}

impl Fit<DataFrame> for DriftDetector {
    type Output = ();

    /// Learn the reference distribution of every column.
    ///
    /// Returns [`Error::InvalidInput`] for an unusable [`DriftConfig`], and
    /// for a frame without columns or with fewer than `min_samples` rows. A
    /// single column with too few usable values is not an error: `detect`
    /// reports it as [`DriftStatus::Skipped`].
    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Nothing changes until all of `x` is checked and learned. A failed
        // refit then leaves the detector unfitted.
        let learned = self.learn_frame(&x);
        self.fitted = learned.is_ok();
        self.reference = learned?;
        Ok(())
    }
}

fn kind_of(dtype: &DataType) -> Option<Kind> {
    match dtype {
        DataType::String | DataType::Boolean | DataType::Categorical(..) | DataType::Enum(..) => {
            Some(Kind::Categorical)
        }
        dtype if dtype.is_primitive_numeric() => Some(Kind::Numeric),
        _ => None,
    }
}

fn resolve(test: DriftStatTest, kind: Option<Kind>) -> DriftStatTest {
    match (test, kind) {
        (DriftStatTest::Auto, Some(Kind::Numeric)) => DriftStatTest::KSTest,
        (DriftStatTest::Auto, Some(Kind::Categorical)) => DriftStatTest::ChiSquare,
        (test, _) => test,
    }
}

fn handles(test: DriftStatTest, kind: Kind) -> bool {
    match test {
        DriftStatTest::KSTest | DriftStatTest::WassDistance => kind == Kind::Numeric,
        DriftStatTest::ChiSquare => kind == Kind::Categorical,
        DriftStatTest::PSI | DriftStatTest::JS | DriftStatTest::Auto => true,
    }
}

fn not_applicable(reason: String) -> Reference {
    Reference::Untestable(DriftStatus::NotApplicable { reason })
}

fn too_few(side: &str, n: usize, min: usize) -> DriftStatus {
    DriftStatus::Skipped {
        reason: format!("insufficient_samples: {n} {side} values, {min} required"),
    }
}

fn untested(col: &Column, test: DriftStatTest, status: DriftStatus) -> ColumnDriftInfo {
    ColumnDriftInfo {
        column: col.name().to_string(),
        dtype: col.dtype().clone(),
        test,
        status,
        statistic: f64::NAN,
        p_value: None,
        is_drifted: false,
        distribution_diff: None,
    }
}

fn cast(col: &Column, dtype: &DataType) -> Result<Column> {
    col.cast(dtype).map_err(|e| {
        Error::Computation(format!(
            "DriftDetector: could not read column '{}' as {dtype}. {e}",
            col.name()
        ))
    })
}

/// The finite values of a numeric column, in ascending order.
fn sorted_values(col: &Column) -> Result<Vec<f64>> {
    let col = cast(col, &DataType::Float64)?;
    let ca = col
        .f64()
        .map_err(|e| Error::Computation(format!("DriftDetector: {e}")))?;
    let mut values: Vec<f64> = finite_f64_values(ca, "DriftDetector")?
        .iter()
        .flatten()
        .collect();
    values.sort_unstable_by(f64::total_cmp);
    Ok(values)
}

/// Count of each non-null category.
fn category_counts(col: &Column) -> Result<BTreeMap<String, usize>> {
    let col = cast(col, &DataType::String)?;
    let ca = col
        .str()
        .map_err(|e| Error::Computation(format!("DriftDetector: {e}")))?;
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for value in ca.iter().flatten() {
        *counts.entry(value).or_default() += 1;
    }
    Ok(counts.into_iter().map(|(k, n)| (k.to_owned(), n)).collect())
}

/// Mean of `values`, or NaN without any. Dividing first keeps the sum of
/// large values from overflowing.
fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.iter().map(|v| v / values.len() as f64).sum()
}

/// Reduce sorted `values` to `keep` order statistics: the middle one of each
/// of `keep` equal shares of the rows. Every value kept then stands for the
/// same number of rows, so a single outlier isn't counted as a whole share.
fn thin(values: &[f64], keep: usize) -> Vec<f64> {
    let (n, keep) = (values.len() as u128, keep as u128);
    (0..keep)
        .map(|i| values[((2 * i + 1) * n / (2 * keep)) as usize])
        .collect()
}

/// Population standard deviation of sorted, not all equal values.
///
/// Centring and scaling first keeps a large offset or a large magnitude from
/// losing the spread or overflowing its square.
fn std_of_sorted(sorted: &[f64]) -> f64 {
    let n = sorted.len() as f64;
    let (min, max) = (sorted[0], sorted[sorted.len() - 1]);
    // Halve the values when their range alone would overflow.
    let half = if (max - min).is_finite() { 1.0 } else { 0.5 };
    let center = sorted[sorted.len() / 2] * half;
    let scale = (max * half - center).max(center - min * half);
    let unit = |v: &f64| (v * half - center) / scale;
    let mean = sorted.iter().map(unit).sum::<f64>() / n;
    let variance = sorted.iter().map(|v| (unit(v) - mean).powi(2)).sum::<f64>() / n;
    variance.sqrt() * scale / half
}

/// Upper edges that cut sorted, not all equal values into about `bins` bins of
/// similar size, and always fewer than `2 * bins`. A value belongs to the
/// first bin whose edge is not below it, and values above the last edge go to
/// a final open bin.
///
/// A value common enough to fill a bin by itself gets its own bin, so a shift
/// between it and the values next to it is not hidden inside one bin.
fn quantile_edges(sorted: &[f64], bins: usize) -> Vec<f64> {
    let n = sorted.len();
    let max = sorted[n - 1];
    let bins = bins.min(n);
    let mut edges = Vec::with_capacity(bins);
    for i in 1..bins {
        let value = sorted[(i as u128 * n as u128).div_ceil(bins as u128) as usize - 1];
        let first = sorted.partition_point(|v| *v < value);
        let count = sorted[first..].partition_point(|v| *v == value);
        if first > 0 && count >= n.div_ceil(bins) {
            edges.push(sorted[first - 1]);
        }
        if value != max {
            edges.push(value);
        }
    }
    edges.sort_unstable_by(f64::total_cmp);
    edges.dedup();
    edges
}

/// Number of sorted values in each of the `edges.len() + 1` bins.
fn bin_counts(sorted: &[f64], edges: &[f64]) -> Vec<usize> {
    let mut start = 0;
    let mut counts: Vec<usize> = edges
        .iter()
        .map(|edge| {
            let end = sorted.partition_point(|v| v <= edge);
            let count = end - start;
            start = end;
            count
        })
        .collect();
    counts.push(sorted.len() - start);
    counts
}

/// Call `visit(value, next, cdf_a, cdf_b)` for every distinct value of the two
/// sorted samples, with both empirical CDFs after that value. `next` is the
/// following distinct value, or `None` after the last one.
fn walk_cdfs(a: &[f64], b: &[f64], mut visit: impl FnMut(f64, Option<f64>, f64, f64)) {
    let next = |i: usize, j: usize| match (a.get(i), b.get(j)) {
        (Some(x), Some(y)) => Some(x.min(*y)),
        (x, y) => x.or(y).copied(),
    };
    let (mut i, mut j) = (0, 0);
    while let Some(value) = next(i, j) {
        while a.get(i).is_some_and(|v| *v == value) {
            i += 1;
        }
        while b.get(j).is_some_and(|v| *v == value) {
            j += 1;
        }
        let (cdf_a, cdf_b) = (i as f64 / a.len() as f64, j as f64 / b.len() as f64);
        visit(value, next(i, j), cdf_a, cdf_b);
    }
}

/// Largest gap between the empirical CDFs of two sorted samples.
fn ks_statistic(a: &[f64], b: &[f64]) -> f64 {
    let mut largest = 0.0_f64;
    walk_cdfs(a, b, |_, _, x, y| largest = largest.max((x - y).abs()));
    largest
}

/// Asymptotic two-sided p-value of the two-sample Kolmogorov–Smirnov
/// statistic, with Stephens' correction for small samples.
fn ks_p_value(statistic: f64, n: usize, m: usize) -> f64 {
    let (n, m) = (n as f64, m as f64);
    let root = (n / (n + m) * m).sqrt();
    let lambda = (root + 0.12 + 0.11 / root) * statistic;
    if lambda < 0.2 {
        // The exact value differs from 1 by less than 1e-11.
        return 1.0;
    }
    // Two forms of the Kolmogorov distribution, each used where a few terms
    // reach full precision.
    let p = if lambda < 1.18 {
        let sum: f64 = (1..=4)
            .map(|k| (-(f64::from(2 * k - 1) * PI / lambda).powi(2) / 8.0).exp())
            .sum();
        1.0 - (2.0 * PI).sqrt() / lambda * sum
    } else {
        let term = |k: i32| (-2.0 * (f64::from(k) * lambda).powi(2)).exp();
        2.0 * (term(1) - term(2) + term(3) - term(4))
    };
    p.clamp(0.0, 1.0)
}

/// First Wasserstein distance of two sorted samples, in units of `unit`: the
/// area between their empirical CDFs.
///
/// Each step is divided by `unit` before it is added, because the plain
/// distance can overflow where the scaled one doesn't.
fn wasserstein(a: &[f64], b: &[f64], unit: f64) -> f64 {
    let mut area = 0.0;
    walk_cdfs(a, b, |value, next, x, y| {
        if let Some(next) = next
            && x != y
        {
            let (share, gap) = ((x - y).abs(), next - value);
            // The gap alone can overflow where its share of the area doesn't.
            area += if gap.is_finite() {
                share * gap / unit
            } else {
                share * next / unit - share * value / unit
            };
        }
    });
    area
}

/// Chi-squared statistic and p-value for two aligned lists of counts drawn
/// from one distribution. Every category must occur on at least one side.
fn chi_square(reference: &[usize], current: &[usize]) -> Result<(f64, f64)> {
    let n: usize = reference.iter().sum();
    let m: usize = current.iter().sum();
    if reference.len() < 2 {
        return Ok((0.0, 1.0));
    }
    let total = (n + m) as f64;
    let term = |observed: usize, expected: f64| (observed as f64 - expected).powi(2) / expected;
    let statistic: f64 = reference
        .iter()
        .zip(current)
        .map(|(&r, &c)| {
            let share = (r + c) as f64 / total;
            term(r, share * n as f64) + term(c, share * m as f64)
        })
        .sum();
    let distribution = ChiSquared::new((reference.len() - 1) as f64)
        .map_err(|e| Error::Computation(format!("DriftDetector: chi-squared p-value. {e}")))?;
    Ok((statistic, distribution.sf(statistic)))
}

/// Shares of two aligned lists of counts, pairwise.
fn shares<'a>(a: &'a [usize], b: &'a [usize]) -> impl Iterator<Item = (f64, f64)> + 'a {
    let n = a.iter().sum::<usize>() as f64;
    let m = b.iter().sum::<usize>() as f64;
    a.iter()
        .zip(b)
        .map(move |(&x, &y)| (x as f64 / n, y as f64 / m))
}

/// Population stability index of two aligned lists of counts.
fn psi(reference: &[usize], current: &[usize]) -> f64 {
    let lift = |share: f64| if share > 0.0 { share } else { PSI_EPSILON };
    shares(reference, current)
        .map(|(r, c)| (lift(r), lift(c)))
        .map(|(r, c)| (c - r) * (c / r).ln())
        .sum()
}

/// Jensen-Shannon divergence, in bits, of two aligned lists of counts.
fn jensen_shannon(reference: &[usize], current: &[usize]) -> f64 {
    let part = |share: f64, mid: f64| {
        if share > 0.0 {
            share * (share / mid).log2()
        } else {
            0.0
        }
    };
    let sum: f64 = shares(reference, current)
        .map(|(r, c)| {
            let mid = (r + c) / 2.0;
            part(r, mid) + part(c, mid)
        })
        .sum();
    (sum / 2.0).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn frame(columns: Vec<Column>) -> DataFrame {
        DataFrame::new(columns[0].len(), columns).unwrap()
    }

    fn numbers(name: &str, values: Vec<f64>) -> Column {
        Column::from(Series::new(name.into(), values))
    }

    /// `n` evenly spread values in `[offset, offset + 1)`, in scrambled order.
    fn uniform(n: u32, offset: f64) -> Vec<f64> {
        (0..n)
            .map(|i| offset + f64::from(i * 7919 % n) / f64::from(n))
            .collect()
    }

    /// A string column holding each category as often as its count says.
    fn labels(name: &str, counts: &[(&str, usize)]) -> Column {
        let values: Vec<&str> = counts
            .iter()
            .flat_map(|(label, n)| std::iter::repeat_n(*label, *n))
            .collect();
        Column::from(Series::new(name.into(), values))
    }

    fn config(test: DriftStatTest) -> DriftConfig {
        DriftConfig {
            test,
            ..DriftConfig::default()
        }
    }

    fn run(config: DriftConfig, reference: Column, current: Column) -> ColumnDriftInfo {
        let mut detector = DriftDetector::new(config);
        detector.fit(frame(vec![reference])).unwrap();
        let mut report = detector.detect(&frame(vec![current])).unwrap();
        assert_eq!(report.per_column.len(), 1);
        report.per_column.remove(0)
    }

    const ALL: [DriftStatTest; 6] = [
        DriftStatTest::KSTest,
        DriftStatTest::ChiSquare,
        DriftStatTest::PSI,
        DriftStatTest::JS,
        DriftStatTest::WassDistance,
        DriftStatTest::Auto,
    ];

    #[test]
    fn similar_data_has_no_drift_and_shifted_data_does() {
        for test in ALL {
            let numeric = |n, offset| numbers("x", uniform(n, offset));
            let text = |a, b| labels("c", &[("a", a), ("b", b)]);
            for (reference, similar, shifted) in [
                (numeric(500, 0.0), numeric(400, 0.0), numeric(400, 0.5)),
                (text(250, 250), text(205, 195), text(360, 40)),
            ] {
                let mut detector = DriftDetector::new(config(test));
                detector.fit(frame(vec![reference])).unwrap();
                if matches!(
                    detector.reference[0].data,
                    Reference::Untestable(DriftStatus::NotApplicable { .. })
                ) {
                    continue;
                }
                let same = detector.detect(&frame(vec![similar])).unwrap();
                assert!(same.drifted_columns.is_empty(), "{same:?}");
                assert_eq!(same.per_column[0].status, DriftStatus::Tested);
                let moved = detector.detect(&frame(vec![shifted])).unwrap();
                assert_eq!(moved.drifted_columns.len(), 1, "{moved:?}");
            }
        }
    }

    #[test]
    fn auto_picks_a_test_by_dtype() {
        let bools: Vec<bool> = (0..100).map(|i| i % 2 == 0).collect();
        let ints: Vec<i32> = (0..100).collect();
        let text = labels("s", &[("a", 50), ("b", 50)]);
        let categorical = text
            .cast(&DataType::from_categories(Categories::global()))
            .unwrap()
            .with_name("cat".into());
        let df = frame(vec![
            numbers("f", uniform(100, 0.0)),
            Column::from(Series::new("i".into(), ints)),
            text,
            categorical,
            Column::from(Series::new("b".into(), bools)),
        ]);
        let mut detector = DriftDetector::default();
        detector.fit(df.clone()).unwrap();
        let report = detector.detect(&df).unwrap();
        let tests: Vec<_> = report.per_column.iter().map(|c| c.test).collect();
        use DriftStatTest::{ChiSquare, KSTest};
        assert_eq!(tests, [KSTest, KSTest, ChiSquare, ChiSquare, ChiSquare]);
        for c in &report.per_column {
            assert_eq!(c.status, DriftStatus::Tested, "{c:?}");
            assert_eq!((c.statistic, c.p_value), (0.0, Some(1.0)), "{c:?}");
        }
    }

    // Expected values below come from SciPy 1.x: `ks_2samp`,
    // `wasserstein_distance`, `chi2_contingency(correction=False)`,
    // `jensenshannon(base=2) ** 2` and `kstwobign.sf`.

    fn scipy_samples() -> (Vec<f64>, Vec<f64>) {
        let a = (0..120)
            .map(|i| f64::from(i * 7919 % 1000) / 100.0)
            .collect();
        let b = (0..80)
            .map(|i| f64::from(i * 6101 % 1000) / 100.0 + 1.5)
            .collect();
        (a, b)
    }

    #[test]
    fn ks_matches_scipy() {
        let (a, b) = scipy_samples();
        let c = run(
            config(DriftStatTest::KSTest),
            numbers("x", a),
            numbers("x", b),
        );
        assert_relative_eq!(c.statistic, 0.17499999999999993, epsilon = 1e-12);
        // The exact p-value; the asymptotic one is close to it.
        assert_relative_eq!(c.p_value.unwrap(), 0.09731613246628436, max_relative = 0.1);
        assert_eq!(c.distribution_diff, None);
    }

    #[test]
    fn ks_p_value_matches_scipy_in_both_forms() {
        for (d, n, m, expected) in [
            (0.1, 100, 100, 0.676620149700246),
            (0.2, 100, 100, 0.03137665215307253),
            (0.15, 1000, 100, 0.029854557098837563),
            (0.03, 5000, 5000, 0.021734009616853123),
            (0.3, 50, 60, 0.011279928757285923),
        ] {
            assert_relative_eq!(ks_p_value(d, n, m), expected, max_relative = 1e-9);
        }
        assert_eq!(ks_p_value(0.0, 50, 50), 1.0);
        assert!(ks_p_value(1.0, 1000, 1000) < 1e-300);
    }

    #[test]
    fn wasserstein_matches_scipy_and_is_scaled_by_the_reference() {
        let (a, b) = scipy_samples();
        let c = run(
            config(DriftStatTest::WassDistance),
            numbers("x", a),
            numbers("x", b),
        );
        assert_relative_eq!(
            c.distribution_diff.unwrap(),
            1.4233333333333331,
            epsilon = 1e-12
        );
        assert_relative_eq!(
            c.statistic,
            1.4233333333333331 / 2.8762036127893,
            epsilon = 1e-12
        );
        assert_eq!(c.p_value, None);
        assert!(c.is_drifted);
    }

    #[test]
    fn wasserstein_grows_with_the_shift_and_ignores_units() {
        let distance = |shift: f64, unit: f64| {
            let scaled = |offset| uniform(200, offset).iter().map(|v| v * unit).collect();
            run(
                config(DriftStatTest::WassDistance),
                numbers("x", scaled(0.0)),
                numbers("x", scaled(shift)),
            )
        };
        let mut previous = -1.0;
        for shift in [0.0, 0.01, 0.1, 0.5, 1.0, 5.0] {
            let c = distance(shift, 1.0);
            assert_relative_eq!(c.distribution_diff.unwrap(), shift, epsilon = 1e-9);
            assert!(c.statistic > previous);
            previous = c.statistic;
        }
        for unit in [1e-150, 1e200, 1e300] {
            assert_relative_eq!(
                distance(0.5, unit).statistic,
                distance(0.5, 1.0).statistic,
                max_relative = 1e-9
            );
        }
    }

    #[test]
    fn categorical_statistics_match_scipy() {
        let reference = labels("c", &[("a", 50), ("b", 30), ("c", 20)]);
        let current = labels("c", &[("d", 10), ("a", 30), ("b", 30), ("c", 30)]);
        let stat = |test| run(config(test), reference.clone(), current.clone());
        let chi = stat(DriftStatTest::ChiSquare);
        assert_relative_eq!(chi.statistic, 17.0, epsilon = 1e-9);
        assert_relative_eq!(chi.p_value.unwrap(), 0.0007067423923370282, epsilon = 1e-9);
        assert_relative_eq!(
            stat(DriftStatTest::JS).statistic,
            0.07548875021634686,
            epsilon = 1e-9
        );
        // The unseen "d" counts as a share of 0.0001 in the reference.
        assert_relative_eq!(
            stat(DriftStatTest::PSI).statistic,
            0.8327963879343301,
            epsilon = 1e-9
        );
    }

    #[test]
    fn thresholds_decide_drift() {
        let reference = labels("c", &[("a", 50), ("b", 50)]);
        let current = labels("c", &[("a", 65), ("b", 35)]);
        let drifted = |config| run(config, reference.clone(), current.clone()).is_drifted;
        // PSI 0.0929, JS 0.0166, chi-squared p-value 0.032.
        let psi = config(DriftStatTest::PSI);
        assert!(!drifted(psi.clone()));
        assert!(drifted(DriftConfig {
            psi_threshold: 0.09,
            ..psi
        }));
        let js = config(DriftStatTest::JS);
        assert!(!drifted(js.clone()));
        assert!(drifted(DriftConfig {
            js_threshold: 0.01,
            ..js
        }));
        let chi = config(DriftStatTest::ChiSquare);
        assert!(drifted(chi.clone()));
        assert!(!drifted(DriftConfig { alpha: 0.01, ..chi }));
    }

    #[test]
    fn a_common_value_gets_its_own_bin() {
        // 90 zeros between 5 lower and 5 higher values: every decile but the
        // outer ones is 0.
        let mut values = vec![0.0; 90];
        values.extend((1..=5).map(|i| -f64::from(i)));
        values.extend((1..=5).map(f64::from));
        let mut lower = vec![0.0; 50];
        lower.extend(vec![-3.0; 50]);
        for test in [DriftStatTest::PSI, DriftStatTest::JS] {
            let c = run(
                config(test),
                numbers("x", values.clone()),
                numbers("x", lower.clone()),
            );
            assert!(c.is_drifted, "{c:?}");
        }
    }

    #[test]
    fn a_value_on_one_quantile_gets_its_own_bin() {
        // 3 holds 10.5% of the rows but only one decile, next to a rarer 2.
        let levels = |counts: [usize; 5]| {
            let values = (1..).zip(counts);
            numbers(
                "x",
                values.flat_map(|(v, n)| vec![f64::from(v); n]).collect(),
            )
        };
        let reference = levels([120, 70, 105, 400, 305]);
        let current = levels([120, 175, 0, 400, 305]);
        for (test, expected) in [
            (DriftStatTest::PSI, 0.8259521438333858),
            (DriftStatTest::JS, 0.0692677303505877),
        ] {
            let c = run(config(test), reference.clone(), current.clone());
            assert_relative_eq!(c.statistic, expected, epsilon = 1e-9);
            assert!(c.is_drifted);
        }
    }

    #[test]
    fn common_values_never_double_the_bins() {
        // Nine common values with a rare one below each.
        let mut values: Vec<f64> = (0..9).map(|i| f64::from(i) - 0.5).collect();
        values.extend((0..9).flat_map(|i| vec![f64::from(i); 110]));
        values.sort_unstable_by(f64::total_cmp);
        let edges = quantile_edges(&values, 10);
        assert_eq!(edges.len(), 17);
        assert!(bin_counts(&values, &edges).iter().all(|n| *n > 0));
    }

    #[test]
    fn quantile_edges_cut_the_reference_into_equal_bins() {
        let mut values = uniform(1000, 0.0);
        values.sort_unstable_by(f64::total_cmp);
        let edges = quantile_edges(&values, 10);
        assert_eq!(bin_counts(&values, &edges), [100; 10]);
        // Two distinct values, whichever is the rare one.
        for ones in [1, 50, 99] {
            let mut flags = vec![0.0; 100 - ones];
            flags.extend(vec![1.0; ones]);
            let edges = quantile_edges(&flags, 10);
            assert!(edges.len() <= 1, "{edges:?}");
            if ones > 9 {
                assert_eq!(bin_counts(&flags, &edges), [100 - ones, ones]);
            }
        }
        // More bins than values.
        assert_eq!(quantile_edges(&[1.0, 2.0, 3.0], usize::MAX), [1.0, 2.0]);
    }

    #[test]
    fn missing_values_are_left_out() {
        let clean = uniform(100, 0.0);
        let mut dirty: Vec<Option<f64>> = clean.iter().copied().map(Some).collect();
        dirty.extend([
            None,
            Some(f64::NAN),
            Some(f64::INFINITY),
            Some(-f64::INFINITY),
        ]);
        let dirty = Column::from(Series::new("x".into(), dirty));
        for test in ALL {
            if test == DriftStatTest::ChiSquare {
                continue;
            }
            let c = run(config(test), numbers("x", clean.clone()), dirty.clone());
            assert_relative_eq!(c.statistic, 0.0);
            let c = run(config(test), dirty.clone(), numbers("x", clean.clone()));
            assert_relative_eq!(c.statistic, 0.0);
        }
        let with_null = Column::from(Series::new("c".into(), [Some("a"), None].repeat(50)));
        let c = run(config(DriftStatTest::PSI), with_null.clone(), with_null);
        assert_eq!(c.statistic, 0.0);
    }

    #[test]
    fn too_few_values_are_skipped() {
        let mostly_null: Vec<Option<f64>> =
            (0..60).map(|i| (i < 12).then(|| f64::from(i))).collect();
        let sparse = Column::from(Series::new("x".into(), mostly_null));
        let full = numbers("x", uniform(60, 0.0));
        for (reference, current, side) in [
            (full.clone(), sparse.clone(), "current"),
            (sparse, full.clone(), "reference"),
        ] {
            for test in [
                DriftStatTest::Auto,
                DriftStatTest::PSI,
                DriftStatTest::WassDistance,
            ] {
                let c = run(config(test), reference.clone(), current.clone());
                let reason = format!("insufficient_samples: 12 {side} values, 50 required");
                assert_eq!(c.status, DriftStatus::Skipped { reason });
                assert!(c.statistic.is_nan() && c.p_value.is_none() && !c.is_drifted);
            }
        }

        // An empty batch is a report with nothing tested.
        let text = labels("c", &[("a", 60)]);
        let mut detector = DriftDetector::default();
        let reference = frame(vec![full, text]);
        detector.fit(reference.clone()).unwrap();
        let report = detector.detect(&reference.clear()).unwrap();
        assert!(report.overall_drift_score.is_nan());
        assert!(report.drifted_columns.is_empty());
        assert!(
            report
                .per_column
                .iter()
                .all(|c| matches!(c.status, DriftStatus::Skipped { .. }))
        );
    }

    #[test]
    fn columns_a_test_cannot_handle_are_reported() {
        let reason = |c: ColumnDriftInfo| match c.status {
            DriftStatus::NotApplicable { reason } if !c.is_drifted => reason,
            _ => panic!("expected NotApplicable, got {c:?}"),
        };
        let constant = numbers("x", vec![3.0; 60]);
        let varied = numbers("x", uniform(60, 0.0));
        let text = labels("c", &[("a", 60)]);
        let c = run(DriftConfig::default(), constant, varied.clone());
        assert_eq!(reason(c), "the reference column is constant");
        let c = run(config(DriftStatTest::ChiSquare), varied.clone(), varied);
        assert_eq!(reason(c), "ChiSquare doesn't apply to dtype f64");
        let c = run(config(DriftStatTest::KSTest), text.clone(), text);
        assert_eq!(reason(c), "KSTest doesn't apply to dtype str");
        let dates = Column::from(Series::new("d".into(), (0..60).collect::<Vec<i32>>()))
            .cast(&DataType::Date)
            .unwrap();
        let c = run(DriftConfig::default(), dates.clone(), dates);
        assert_eq!(reason(c), "dtype date is not supported");
    }

    #[test]
    fn a_single_category_is_comparable() {
        let one = labels("c", &[("a", 60)]);
        let c = run(DriftConfig::default(), one.clone(), one.clone());
        assert_eq!((c.statistic, c.p_value), (0.0, Some(1.0)));
        let c = run(DriftConfig::default(), one, labels("c", &[("b", 60)]));
        assert!(c.is_drifted);
    }

    #[test]
    fn schema_changes() {
        let mut detector = DriftDetector::default();
        let x = numbers("x", uniform(60, 0.0));
        let y = numbers("y", uniform(60, 0.0));
        detector.fit(frame(vec![x.clone(), y.clone()])).unwrap();

        let message = |current: DataFrame| match detector.detect(&current) {
            Err(Error::InvalidInput(message)) => message,
            other => panic!("expected InvalidInput, got {other:?}"),
        };
        let z = numbers("z", uniform(60, 0.0));
        assert!(message(frame(vec![z.clone()])).contains("missing columns: ['x', 'y']"));
        let retyped = y.cast(&DataType::Int32).unwrap();
        assert!(
            message(frame(vec![x.clone(), retyped])).contains("'y' (reference f64, current i32)")
        );

        let level = |other: &str| {
            let categories = FrozenCategories::new(["a", other]).unwrap();
            let col = labels("e", &[("a", 60)]);
            frame(vec![
                col.cast(&DataType::from_frozen_categories(categories))
                    .unwrap(),
            ])
        };
        let mut enums = DriftDetector::default();
        enums.fit(level("b")).unwrap();
        let error = enums.detect(&level("c")).unwrap_err().to_string();
        assert!(
            error.contains("'e' (both enum, but not the same categories or fields)"),
            "{error}"
        );

        // Column order doesn't matter, and a new column is not drift.
        let report = detector.detect(&frame(vec![z, y, x])).unwrap();
        let names: Vec<_> = report
            .per_column
            .iter()
            .map(|c| c.column.as_str())
            .collect();
        assert_eq!(names, ["z", "y", "x"]);
        assert_eq!(report.per_column[0].status, DriftStatus::SchemaAdded);
        assert!(report.drifted_columns.is_empty());
        assert_eq!(report.overall_drift_score, 0.0);
    }

    #[test]
    fn the_overall_score_averages_the_tested_columns() {
        let frame_at = |a, b| {
            frame(vec![
                numbers("a", uniform(128, a)),
                numbers("b", uniform(128, b)),
                numbers("constant", vec![1.0; 128]),
            ])
        };
        let mut detector = DriftDetector::default();
        detector.fit(frame_at(0.0, 0.0)).unwrap();
        let report = detector.detect(&frame_at(0.25, 0.75)).unwrap();
        assert_relative_eq!(report.per_column[0].statistic, 0.25, epsilon = 1e-12);
        assert_relative_eq!(report.per_column[1].statistic, 0.75, epsilon = 1e-12);
        assert_relative_eq!(report.overall_drift_score, 0.5, epsilon = 1e-12);
        assert_eq!(report.drifted_columns, ["a", "b"]);
        assert_eq!(report.config, DriftConfig::default());
    }

    #[test]
    fn max_samples_caps_what_is_kept() {
        let mut detector = DriftDetector::new(DriftConfig {
            max_samples: Some(101),
            ..DriftConfig::default()
        });
        let reference = frame(vec![numbers("x", uniform(5000, 0.0))]);
        detector.fit(reference.clone()).unwrap();
        let Reference::Sorted { values, .. } = &detector.reference[0].data else {
            panic!("expected sorted values");
        };
        assert_eq!(values.len(), 101);
        // The middle rows of the first and the last of 101 equal shares.
        assert_eq!((values[0], values[100]), (0.0048, 0.995));
        let same = detector.detect(&reference).unwrap();
        assert!(same.drifted_columns.is_empty() && same.overall_drift_score < 0.02);
        let moved = frame(vec![numbers("x", uniform(5000, 0.5))]);
        assert_eq!(detector.detect(&moved).unwrap().drifted_columns, ["x"]);
    }

    #[test]
    fn a_rare_value_keeps_its_weight_under_max_samples() {
        // One row in 5,000 lies far out, over a repeated or a spread-out bulk.
        for bulk in [vec![0.0; 4999], uniform(4999, 0.0)] {
            let mut values = bulk;
            values.push(1000.0);
            let capped = DriftConfig {
                max_samples: Some(50),
                ..config(DriftStatTest::WassDistance)
            };
            let c = run(capped, numbers("x", values.clone()), numbers("x", values));
            assert!(!c.is_drifted && c.statistic < 0.02, "{}", c.statistic);
        }
    }

    #[test]
    fn the_overall_score_does_not_overflow() {
        let two =
            |values: Vec<f64>| frame(vec![numbers("a", values.clone()), numbers("b", values)]);
        let mut detector = DriftDetector::new(config(DriftStatTest::WassDistance));
        let reference = (0..60).map(|i| f64::from(i % 2) * 2.0 - 1.0).collect();
        detector.fit(two(reference)).unwrap();
        let report = detector.detect(&two(vec![1e308; 60])).unwrap();
        assert_relative_eq!(report.overall_drift_score, 1e308, max_relative = 1e-9);
    }

    #[test]
    fn extreme_values_do_not_break_the_distance() {
        let wide = |sign: f64| -> Vec<f64> { (0..60).map(|i| sign * f64::from(i % 2)).collect() };
        // The spread survives a large offset, and a range above f64::MAX.
        let std = |mut v: Vec<f64>| {
            v.sort_unstable_by(f64::total_cmp);
            std_of_sorted(&v)
        };
        assert_eq!(std(wide(1.0).iter().map(|v| v + 1e15).collect()), 0.5);
        assert_eq!(
            std(wide(1.0)
                .iter()
                .map(|v| (v * 2.0 - 1.0) * 1.5e308)
                .collect()),
            1.5e308
        );

        let wass = || config(DriftStatTest::WassDistance);
        // A gap above f64::MAX that only a tenth of the rows cross.
        let ends = |low: usize| {
            let mut v = vec![-1e308; low];
            v.extend(vec![1e308; 60 - low]);
            numbers("x", v)
        };
        let c = run(wass(), ends(30), ends(24));
        assert_relative_eq!(c.distribution_diff.unwrap(), 2e307, max_relative = 1e-9);
        assert_relative_eq!(c.statistic, 0.2, max_relative = 1e-9);
        // A distance that doesn't fit is infinite, and drift.
        let low = numbers("x", wide(-1.0).iter().map(|v| v * 1e308 - 7e307).collect());
        let c = run(wass(), low, numbers("x", vec![1.7e308; 60]));
        assert_eq!(c.distribution_diff, Some(f64::INFINITY));
        // In standard deviations it still fits.
        assert_relative_eq!(c.statistic, 5.8, max_relative = 1e-9);
        assert!(c.is_drifted);
        // A spread too small for f64 counts as constant.
        let mut tiny = vec![0.0; 59];
        tiny.push(5e-324);
        let c = run(wass(), numbers("x", tiny.clone()), numbers("x", tiny));
        assert!(matches!(c.status, DriftStatus::NotApplicable { .. }));
    }

    #[test]
    fn invalid_settings_and_references_are_refused() {
        let base = DriftConfig::default;
        let good = frame(vec![numbers("x", uniform(60, 0.0))]);
        for bad in [
            DriftConfig {
                alpha: 0.0,
                ..base()
            },
            DriftConfig {
                alpha: 1.0,
                ..base()
            },
            DriftConfig {
                alpha: f64::NAN,
                ..base()
            },
            DriftConfig {
                psi_threshold: -0.1,
                ..base()
            },
            DriftConfig {
                js_threshold: f64::NAN,
                ..base()
            },
            DriftConfig {
                wasserstein_threshold: f64::INFINITY,
                ..base()
            },
            DriftConfig {
                min_samples: 0,
                ..base()
            },
            DriftConfig {
                bins_for_psi: 1,
                ..base()
            },
            DriftConfig {
                max_samples: Some(49),
                ..base()
            },
            DriftConfig {
                min_samples: 1,
                max_samples: Some(1),
                ..base()
            },
        ] {
            let mut detector = DriftDetector::new(bad.clone());
            let result = detector.fit(good.clone());
            assert!(matches!(result, Err(Error::InvalidInput(_))), "{bad:?}");
        }
        for bad in [DataFrame::empty(), good.clear(), good.head(Some(49))] {
            let result = DriftDetector::default().fit(bad);
            assert!(matches!(result, Err(Error::InvalidInput(_))));
        }
    }

    #[test]
    fn unfitted_and_failed_refit() {
        let good = frame(vec![numbers("x", uniform(60, 0.0))]);
        let mut detector = DriftDetector::default();
        assert!(matches!(detector.detect(&good), Err(Error::NotFitted(_))));
        detector.fit(good.clone()).unwrap();
        assert!(detector.fit(good.clear()).is_err());
        assert!(matches!(detector.detect(&good), Err(Error::NotFitted(_))));
        // A refit replaces the reference.
        detector.fit(good).unwrap();
        let other = frame(vec![numbers("y", uniform(60, 0.0))]);
        detector.fit(other.clone()).unwrap();
        assert_eq!(detector.detect(&other).unwrap().per_column.len(), 1);
    }
}
