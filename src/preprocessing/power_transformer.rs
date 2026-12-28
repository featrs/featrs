//! Power transformations for Gaussian-like feature distributions.
//!
//! Analogous to `sklearn.preprocessing.PowerTransformer`. Supports Yeo-Johnson
//! (any real value) and Box-Cox (strictly positive values only). Per-column
//! optimal lambda is estimated via maximum likelihood (golden-section search),
//! then applied and optionally standardized.
//!
//! # Example
//!
//! ```rust
//! use featrs::preprocessing::power_transformer::{PowerMethod, PowerTransformer};
//! use featrs::traits::{Fit, Transform};
//! use polars::prelude::{Column, DataFrame, NamedFrom, Series};
//!
//! let col = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0, 10.0, 50.0]));
//! let df = DataFrame::new(5, vec![col])?;
//!
//! let mut transformer = PowerTransformer::new().method(PowerMethod::YeoJohnson);
//! transformer.fit(df.clone())?;
//! let result = transformer.transform(df)?;
//! assert_eq!(result.height(), 5);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use crate::traits::output_names::{ensure_required_present, fitted_state, identity_names};
use crate::util::{f64_column, replace_f64_column, require_f64_columns};
use polars::prelude::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;
#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::traits::FeatureNamesOut;
use crate::traits::inverse::{HasInverse, InverseTransform};
use crate::traits::{Error, Fit, Result, Transform};

/// The power transformation method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PowerMethod {
    /// Yeo-Johnson: works on positive and negative values.
    YeoJohnson,
    /// Box-Cox: requires strictly positive values.
    BoxCox,
}

/// Lower/upper bounds for the golden-section search over lambda.
const LAMBDA_MIN: f64 = -5.0;
const LAMBDA_MAX: f64 = 5.0;
/// Golden-section search iterations; comfortably converges well past f64
/// precision needs for lambda in `[-5, 5]`.
const GOLDEN_ITERS: usize = 100;

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct PowerParam {
    name: String,
    lambda: f64,
    mean: f64,
    std: f64,
}

/// The rows of a column one parallel task transforms.
#[cfg(feature = "parallel")]
const SPLIT_ROWS: usize = 8192;
/// Fewest cells worth fitting on the rayon pool.
#[cfg(feature = "parallel")]
const MIN_PARALLEL_CELLS: usize = 1024;
/// Above this height the columns are fitted one at a time, each split by rows,
/// so that `fit` holds the scratch of one column rather than one per thread.
#[cfg(feature = "parallel")]
const TALL_ROWS: usize = 1 << 20;

/// Apply a power transformation to make data more Gaussian-like.
///
/// For each `Float64` column, estimates the optimal transformation parameter
/// `lambda` via maximum likelihood, applies the Yeo-Johnson or Box-Cox
/// transform, then optionally standardizes the result (zero mean, unit
/// variance), mirroring scikit-learn's default behaviour.
///
/// With the `parallel` cargo feature, `fit` searches the columns, and splits
/// tall ones, on the rayon thread pool. The fitted parameters are identical to
/// the sequential build.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::power_transformer::PowerTransformer;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0, 10.0, 50.0]));
/// let df = DataFrame::new(5, vec![col])?;
///
/// let mut transformer = PowerTransformer::new();
/// transformer.fit(df.clone())?;
/// let result = transformer.transform(df)?;
/// assert_eq!(result.height(), 5);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PowerTransformer {
    fitted: bool,
    method: PowerMethod,
    standardize: bool,
    params: Option<Vec<PowerParam>>,
}

impl PowerTransformer {
    /// Create a new `PowerTransformer` with `YeoJohnson` method and
    /// standardization enabled.
    pub fn new() -> Self {
        Self {
            fitted: false,
            method: PowerMethod::YeoJohnson,
            standardize: true,
            params: None,
        }
    }

    /// Append the columns `other` was fitted on, as if this transformer had
    /// been fitted on them too. Both must have the same settings.
    pub(crate) fn absorb(&mut self, other: Self) {
        let params = other.params.unwrap_or_default();
        self.params.get_or_insert_default().extend(params);
        self.fitted = true;
    }

    /// Set the power transformation method (default: [`PowerMethod::YeoJohnson`]).
    pub fn method(mut self, m: PowerMethod) -> Self {
        self.method = m;
        self.fitted = false;
        self.params = None;
        self
    }

    /// Whether to standardize (zero mean, unit variance) after transforming
    /// (default: `true`).
    pub fn standardize(mut self, b: bool) -> Self {
        self.standardize = b;
        self.fitted = false;
        self.params = None;
        self
    }

    /// The fitted `lambda` of each transformed column, in fit order, or `None`
    /// before `fit`.
    pub fn lambdas(&self) -> Option<Vec<(&str, f64)>> {
        let params = self.params.as_ref()?;
        Some(params.iter().map(|p| (p.name.as_str(), p.lambda)).collect())
    }

    /// Fit every column, or return the error of the first one rejected.
    fn fit_columns(&self, x: &DataFrame, names: &[String]) -> Result<Vec<PowerParam>> {
        #[cfg(feature = "parallel")]
        if x.height() * names.len() >= MIN_PARALLEL_CELLS {
            // Enough columns keep every thread busy without splitting them.
            let split = x.height() > TALL_ROWS || names.len() < rayon::current_num_threads();
            if x.height() <= TALL_ROWS && names.len() > 1 {
                return self.fit_columns_in_parallel(x, names, split);
            }
            return names
                .iter()
                .map(|name| self.fit_column(x, name, split))
                .collect();
        }
        names
            .iter()
            .map(|name| self.fit_column(x, name, false))
            .collect()
    }

    /// [`Self::fit_columns`] with one rayon task per column.
    #[cfg(feature = "parallel")]
    fn fit_columns_in_parallel(
        &self,
        x: &DataFrame,
        names: &[String],
        split: bool,
    ) -> Result<Vec<PowerParam>> {
        // No column after the first rejected one is needed. Most rejections
        // are cheap to find before any search starts.
        let valid = names
            .iter()
            .take_while(|name| self.finite_values(x, name).is_ok())
            .count();
        let needed = &names[..names.len().min(valid + 1)];
        let first_rejected = AtomicUsize::new(usize::MAX);
        let fitted: Vec<Option<Result<PowerParam>>> = needed
            .par_iter()
            .enumerate()
            .map(|(i, name)| {
                if first_rejected.load(Ordering::Relaxed) < i {
                    return None;
                }
                let param = self.fit_column(x, name, split);
                if param.is_err() {
                    first_rejected.fetch_min(i, Ordering::Relaxed);
                }
                Some(param)
            })
            .collect();
        // A skipped column always follows a rejected one, whose error ends
        // this `collect` first.
        fitted.into_iter().flatten().collect()
    }

    /// The finite values of a column, once `fit` can accept them.
    fn finite_values<'a>(&self, x: &'a DataFrame, name: &str) -> Result<Cow<'a, [f64]>> {
        let ca = f64_column(x, name, "PowerTransformer", "fit")?;
        let vals = match ca.cont_slice() {
            Ok(vals) if vals.iter().all(|v| v.is_finite()) => Cow::Borrowed(vals),
            _ => Cow::Owned(ca.iter().flatten().filter(|v| v.is_finite()).collect()),
        };

        if vals.is_empty() {
            return Err(Error::Computation(format!(
                "PowerTransformer: column '{name}' has no non-null, finite values. \
                 Cannot fit an all-null or all-NaN column. Impute first or drop the column."
            )));
        }

        if self.method == PowerMethod::BoxCox {
            // Check every non-null value, not only the finite ones fitted
            // below: transform rejects -inf as well, so fit must too.
            let bad_vals: Vec<f64> = ca.iter().flatten().filter(|v| *v <= 0.0).collect();
            if !bad_vals.is_empty() {
                let show: Vec<String> = bad_vals.iter().take(5).map(|v| format!("{v}")).collect();
                let extra = bad_vals.len().saturating_sub(5);
                return Err(Error::InvalidInput(format!(
                    "PowerTransformer: Box-Cox requires strictly positive values, but \
                     column '{name}' contains {} value(s) <= 0: [{}]{}. \
                     Use PowerMethod::YeoJohnson instead, which supports non-positive values.",
                    bad_vals.len(),
                    show.join(", "),
                    if extra > 0 {
                        format!(" ... and {extra} more")
                    } else {
                        String::new()
                    },
                )));
            }
        }
        Ok(vals)
    }

    /// Search one column's lambda, and the mean and standard deviation of its
    /// transformed values.
    fn fit_column(&self, x: &DataFrame, name: &str, split: bool) -> Result<PowerParam> {
        let mut column = PowerColumn::new(self.finite_values(x, name)?, self.method, split);
        let lambda = optimal_lambda(&mut column);
        let transformed = column.transform(lambda);
        let (mean, std) = if self.standardize {
            let (mean, std, _) = mean_std_ln_var(transformed);
            if !mean.is_finite() || !std.is_finite() {
                return Err(Error::Computation(format!(
                    "PowerTransformer: column '{name}' has non-finite mean or standard \
                     deviation after the power transform (lambda={lambda})."
                )));
            }
            let is_constant = transformed
                .first()
                .is_some_and(|&first| transformed.iter().all(|&v| v == first));
            // The transform can also collapse a varying column to values a
            // few ulps apart, such as four `1000`s and a `1262`. Judge that
            // against their magnitude, so a small-scale column such as
            // `[1e-20, 2e-20, 3e-20]` keeps its usable deviation (#641).
            let max_abs = transformed.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let rounding_noise = f64::EPSILON * (4.0 * max_abs).min(1.0);
            if is_constant || std <= rounding_noise {
                return Err(Error::Computation(format!(
                    "PowerTransformer: column '{name}' has zero variance after the power \
                     transform (lambda={lambda}). Cannot standardize a constant column. \
                     Try standardize(false)."
                )));
            }
            (mean, std)
        } else {
            if transformed.iter().any(|value| !value.is_finite()) {
                return Err(Error::Computation(format!(
                    "PowerTransformer: column '{name}' has non-finite values after the power \
                     transform (lambda={lambda})."
                )));
            }
            (0.0, 1.0)
        };
        Ok(PowerParam {
            name: name.to_string(),
            lambda,
            mean,
            std,
        })
    }
}

impl Default for PowerTransformer {
    fn default() -> Self {
        Self::new()
    }
}

/// Box-Cox transform of a single strictly-positive value.
fn box_cox(x: f64, lambda: f64) -> f64 {
    if lambda.abs() < 1e-10 {
        x.ln()
    } else {
        (x.powf(lambda) - 1.0) / lambda
    }
}

/// Yeo-Johnson transform of a single value (any sign).
///
/// Written with `ln_1p`/`exp_m1` so that `1 + |x|` and the following power do
/// not round away the magnitude of small inputs: for `|x|` below machine
/// epsilon, `1.0 + x == 1.0`, which would collapse the result to zero.
fn yeo_johnson(x: f64, lambda: f64) -> f64 {
    yeo_johnson_with(x, lambda, f64::ln_1p)
}

/// [`yeo_johnson`] with `ln_1p` as a parameter, so that the search for `lambda`
/// can pass the logarithm it already has.
#[inline]
fn yeo_johnson_with(x: f64, lambda: f64, ln_1p: impl Fn(f64) -> f64) -> f64 {
    // For subnormal `|x|` the product `lambda * ln_1p(|x|)` can round to zero
    // and collapse the result to `±0.0`, losing sign and magnitude. Both
    // branches are the identity to first order near zero, so return them
    // unchanged instead.
    if x.is_subnormal() {
        return x;
    }
    if x >= 0.0 {
        if lambda.abs() < 1e-10 {
            ln_1p(x)
        } else {
            let scaled = lambda * ln_1p(x);
            // A normal `x` can still make the intermediate product subnormal or
            // zero; dividing by `lambda` then amplifies that error enough to
            // reorder adjacent inputs across the subnormal boundary. The
            // transform is the identity to first order here, so return `x`
            // unchanged.
            if scaled.is_subnormal() || scaled == 0.0 {
                return x;
            }
            scaled.exp_m1() / lambda
        }
    } else if (lambda - 2.0).abs() < 1e-10 {
        -ln_1p(-x)
    } else {
        let two_minus_lambda = 2.0 - lambda;
        let scaled = two_minus_lambda * ln_1p(-x);
        if scaled.is_subnormal() || scaled == 0.0 {
            return x;
        }
        -(scaled.exp_m1()) / two_minus_lambda
    }
}

/// Box-Cox inverse of a single value, or `None` when the shifted value would
/// need a non-positive base (`y * lambda + 1 <= 0`).
fn box_cox_inverse(y: f64, lambda: f64) -> Option<f64> {
    if lambda.abs() < 1e-10 {
        return Some(y.exp());
    }
    let base = y * lambda + 1.0;
    (base > 0.0).then(|| base.powf(1.0 / lambda))
}

/// Yeo-Johnson inverse of a single value, or `None` when the shifted value
/// would need a non-positive base. The sign of `y` selects the branch the
/// forward transform used: `x >= 0` always maps to `y >= 0`, and `x < 0`
/// always maps to `y < 0`.
fn yeo_johnson_inverse(y: f64, lambda: f64) -> Option<f64> {
    // Mirror of `yeo_johnson`: a subnormal `y` would underflow when
    // multiplied by `lambda`, so return it unchanged (the inverse is the
    // identity to first order near zero).
    if y.is_subnormal() {
        return Some(y);
    }
    if y >= 0.0 {
        if lambda.abs() < 1e-10 {
            return Some(y.exp_m1());
        }
        let scaled = y * lambda;
        // Mirror of the forward guard: a normal `y` can still make the
        // intermediate product subnormal or zero, losing enough precision to
        // reorder adjacent inputs across the boundary once divided by `lambda`.
        if scaled.is_subnormal() || scaled == 0.0 {
            return Some(y);
        }
        let base = scaled + 1.0;
        (base > 0.0).then(|| (scaled.ln_1p() / lambda).exp_m1())
    } else {
        let two_minus_lambda = 2.0 - lambda;
        if two_minus_lambda.abs() < 1e-10 {
            return Some(-(-y).exp_m1());
        }
        // Forward: y = -(((1 - x)^(2-λ) - 1) / (2-λ)), so the base to invert is
        // `1 - y * (2-λ)`.
        let scaled = -y * two_minus_lambda;
        if scaled.is_subnormal() || scaled == 0.0 {
            return Some(y);
        }
        let base = 1.0 - y * two_minus_lambda;
        (base > 0.0).then(|| -((scaled.ln_1p()) / two_minus_lambda).exp_m1())
    }
}

/// Mean, population standard deviation and log of the population variance.
///
/// Squared deviations below about `1e-154` are subnormal or zero, so they are
/// taken relative to the largest deviation there.
fn mean_std_ln_var(values: &[f64]) -> (f64, f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let mean_square = |scale: f64| {
        let square = |v: &f64| ((v - mean) / scale).powi(2);
        values.iter().map(square).sum::<f64>() / n
    };
    let var = mean_square(1.0);
    if var >= f64::MIN_POSITIVE || var.is_nan() {
        return (mean, var.sqrt(), var.ln());
    }
    let scale = values.iter().fold(0.0_f64, |m, v| m.max((v - mean).abs()));
    if scale == 0.0 {
        return (mean, 0.0, f64::NEG_INFINITY);
    }
    let scaled = mean_square(scale);
    (mean, scaled.sqrt() * scale, scaled.ln() + 2.0 * scale.ln())
}

/// Power transform of a single value, dispatching on the method.
fn forward_power(v: f64, method: PowerMethod, lambda: f64) -> f64 {
    match method {
        PowerMethod::BoxCox => box_cox(v, lambda),
        PowerMethod::YeoJohnson => yeo_johnson(v, lambda),
    }
}

/// Most distinct values a column may hold to be fitted through them.
const MAX_DISTINCT: usize = 1 << 16;

/// The distinct values of `vals`, and the index of each row's value among them.
/// `None` when there are more than [`MAX_DISTINCT`], or one per four rows: then
/// looking them up gains little.
fn distinct_values(vals: &[f64]) -> Option<(Vec<f64>, Vec<u32>)> {
    let max_distinct = MAX_DISTINCT.min(vals.len() / 4);
    let mut index = HashMap::new();
    let mut distinct = Vec::new();
    let mut rows = Vec::new();
    for &v in vals {
        let row = *index.entry(v.to_bits()).or_insert_with(|| {
            distinct.push(v);
            distinct.len() as u32 - 1
        });
        if distinct.len() > max_distinct {
            return None;
        }
        rows.push(row);
    }
    Some((distinct, rows))
}

/// Set every `out[i]` to `f(i)`. With the `parallel` feature and `split` set,
/// a long `out` is filled on the rayon pool.
fn fill(out: &mut [f64], split: bool, f: impl Fn(usize) -> f64 + Sync) {
    #[cfg(feature = "parallel")]
    if split && out.len() > SPLIT_ROWS {
        out.par_chunks_mut(SPLIT_ROWS)
            .enumerate()
            .for_each(|(block, out)| {
                for (i, y) in out.iter_mut().enumerate() {
                    *y = f(block * SPLIT_ROWS + i);
                }
            });
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = split;
    for (i, y) in out.iter_mut().enumerate() {
        *y = f(i);
    }
}

/// One column during the search for its lambda: its values, and everything
/// about them that is the same for each lambda tried.
struct PowerColumn<'a> {
    method: PowerMethod,
    /// The values to transform: one per row, or the distinct ones when `rows`
    /// is set.
    vals: Cow<'a, [f64]>,
    /// The index in `vals` of each row's value.
    rows: Option<Vec<u32>>,
    /// `ln_1p(|v|)` of each of `vals`, `-0.0` for `-0.0`; empty for Box-Cox.
    logs: Vec<f64>,
    /// The sum over the rows that the likelihood multiplies by `lambda - 1`.
    log_terms: f64,
    /// The last transform of `vals`.
    transformed: Vec<f64>,
    /// `transformed` for every row; empty unless `rows` is set.
    row_transformed: Vec<f64>,
    /// Whether [`fill`] may use the rayon pool.
    split: bool,
}

impl<'a> PowerColumn<'a> {
    fn new(vals: Cow<'a, [f64]>, method: PowerMethod, split: bool) -> Self {
        let n_rows = vals.len();
        let (vals, rows) = match distinct_values(&vals) {
            Some((distinct, rows)) => (Cow::Owned(distinct), Some(rows)),
            None => (vals, None),
        };

        let mut transformed = vec![0.0; vals.len()];
        let mut logs = Vec::new();
        match method {
            PowerMethod::BoxCox => fill(&mut transformed, split, |i| vals[i].ln()),
            // `ln_1p(|v|)` rather than `ln(|v| + 1)`: for tiny `|v|` the sum
            // rounds to exactly 1.0 and the term collapses to 0 (see `yeo_johnson`).
            PowerMethod::YeoJohnson => {
                logs = vec![0.0; vals.len()];
                fill(&mut logs, split, |i| {
                    if vals[i] >= 0.0 {
                        vals[i].ln_1p()
                    } else {
                        (-vals[i]).ln_1p()
                    }
                });
                fill(&mut transformed, false, |i| {
                    vals[i].signum() * logs[i].abs()
                });
            }
        }
        let row_transformed = vec![0.0; if rows.is_some() { n_rows } else { 0 }];
        let mut column = Self {
            method,
            vals,
            rows,
            logs,
            log_terms: 0.0,
            transformed,
            row_transformed,
            split,
        };
        column.log_terms = column.gather().iter().sum();
        column
    }

    /// `transformed` with one value per row.
    fn gather(&mut self) -> &[f64] {
        let Some(rows) = &self.rows else {
            return &self.transformed;
        };
        for (y, &row) in self.row_transformed.iter_mut().zip(rows) {
            *y = self.transformed[row as usize];
        }
        &self.row_transformed
    }

    /// The power transform of every row.
    fn transform(&mut self, lambda: f64) -> &[f64] {
        let (vals, logs) = (&self.vals, &self.logs);
        match self.method {
            PowerMethod::BoxCox => {
                fill(&mut self.transformed, self.split, |i| {
                    box_cox(vals[i], lambda)
                });
            }
            PowerMethod::YeoJohnson => fill(&mut self.transformed, self.split, |i| {
                yeo_johnson_with(vals[i], lambda, |_| logs[i])
            }),
        }
        self.gather()
    }

    /// Log-likelihood `lambda` under MLE criterion scikit-learn uses:
    /// maximize `-n/2 * ln(var(y)) + (lambda - 1) * sum(log_terms)`.
    fn log_likelihood(&mut self, lambda: f64) -> f64 {
        let transformed = self.transform(lambda);
        let n = transformed.len() as f64;
        let (_, _, ln_var) = mean_std_ln_var(transformed);
        if !ln_var.is_finite() {
            return f64::NEG_INFINITY;
        }

        let ll = -0.5 * n * ln_var + (lambda - 1.0) * self.log_terms;
        if ll.is_nan() { f64::NEG_INFINITY } else { ll }
    }
}

/// Golden-section search for the lambda in `[LAMBDA_MIN, LAMBDA_MAX]` that
/// maximizes the log-likelihood.
fn optimal_lambda(column: &mut PowerColumn) -> f64 {
    // The interval shrinks to neighboring floats before the last iteration, so
    // the later ones try the same few lambdas again.
    let mut tried: Vec<(f64, f64)> = Vec::with_capacity(GOLDEN_ITERS + 2);
    let mut log_likelihood = |lambda: f64| {
        let seen = tried
            .iter()
            .rev()
            .find(|(l, _)| l.to_bits() == lambda.to_bits());
        if let Some(&(_, ll)) = seen {
            return ll;
        }
        let ll = column.log_likelihood(lambda);
        tried.push((lambda, ll));
        ll
    };

    let gr: f64 = (5.0_f64.sqrt() - 1.0) / 2.0; // ~0.618

    let mut a = LAMBDA_MIN;
    let mut b = LAMBDA_MAX;
    let mut c = b - gr * (b - a);
    let mut d = a + gr * (b - a);
    let mut fc = log_likelihood(c);
    let mut fd = log_likelihood(d);

    for _ in 0..GOLDEN_ITERS {
        if fc > fd {
            b = d;
            d = c;
            fd = fc;
            c = b - gr * (b - a);
            fc = log_likelihood(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + gr * (b - a);
            fd = log_likelihood(d);
        }
    }

    (a + b) / 2.0
}

impl Fit<DataFrame> for PowerTransformer {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.fitted = false;
        self.params = None;

        if x.height() == 0 || x.width() == 0 {
            return Err(Error::InvalidInput(
                "PowerTransformer.fit received an empty DataFrame (0 rows or 0 columns). \
                 Provide data with at least 1 row and 1 column."
                    .into(),
            ));
        }

        let col_names = require_f64_columns(&x, "PowerTransformer")?;
        self.params = Some(self.fit_columns(&x, &col_names)?);
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for PowerTransformer {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<Self::Output> {
        let params = fitted_state(
            self.fitted,
            self.params.as_ref(),
            "PowerTransformer",
            "transform",
        )?;

        let mut out = x;

        for p in params {
            let lambda = p.lambda;
            let mean = p.mean;
            let std = p.std;
            let method = self.method;

            if method == PowerMethod::BoxCox {
                let ca = f64_column(&out, &p.name, "PowerTransformer", "transform")?;
                let bad = ca.iter().flatten().filter(|v| *v <= 0.0).count();
                if bad > 0 {
                    return Err(Error::InvalidInput(format!(
                        "PowerTransformer.transform: Box-Cox requires strictly positive values, \
                         but column '{}' contains {bad} value(s) <= 0.",
                        p.name
                    )));
                }
            }

            replace_f64_column(
                &mut out,
                &p.name,
                "PowerTransformer",
                "transform",
                move |v| (forward_power(v, method, lambda) - mean) / std,
            )?;
        }

        Ok(out)
    }
}

/// Inverse of a single power-transformed value, dispatching on the method.
fn inverse_power(y: f64, method: PowerMethod, lambda: f64) -> Option<f64> {
    match method {
        PowerMethod::BoxCox => box_cox_inverse(y, lambda),
        PowerMethod::YeoJohnson => yeo_johnson_inverse(y, lambda),
    }
}

impl InverseTransform<DataFrame> for PowerTransformer {
    type Output = DataFrame;

    /// Undo the power transform, and the standardization when it was enabled:
    /// `x = T⁻¹(y * std + mean)` per column.
    ///
    /// Returns [`Error::InvalidInput`] for a value outside the range the
    /// forward transform can produce, i.e. one whose inverse base would be
    /// non-positive.
    fn inverse_transform(&self, x: DataFrame) -> Result<Self::Output> {
        let params = self.params.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "PowerTransformer has not been fitted. \
                 Call .fit(dataframe) before .inverse_transform()."
                    .into(),
            )
        })?;
        let method = self.method;
        let mut out = x;

        for p in params {
            let lambda = p.lambda;
            let mean = p.mean;
            let std = p.std;

            let bad = {
                let ca = f64_column(&out, &p.name, "PowerTransformer", "inverse_transform")?;
                ca.iter()
                    .flatten()
                    .map(|v| v * std + mean)
                    .find(|t| !t.is_nan() && inverse_power(*t, method, lambda).is_none())
            };

            if let Some(bad) = bad {
                return Err(Error::InvalidInput(format!(
                    "PowerTransformer.inverse_transform: value {bad} in column '{}' is outside \
                     the range of the fitted transform (lambda={lambda}); its inverse is undefined.",
                    p.name
                )));
            }

            replace_f64_column(
                &mut out,
                &p.name,
                "PowerTransformer",
                "inverse_transform",
                move |v| inverse_power(v * std + mean, method, lambda).unwrap_or(f64::NAN),
            )?;
        }

        Ok(out)
    }
}

impl HasInverse for PowerTransformer {}

impl FeatureNamesOut for PowerTransformer {
    /// Output names are the input names: `transform` rewrites columns in place.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        let names = identity_names(self.fitted, "PowerTransformer", input_columns)?;
        if let Some(params) = &self.params {
            let required: Vec<String> = params.iter().map(|p| p.name.clone()).collect();
            ensure_required_present(input_columns, &required, "PowerTransformer")?;
        }
        Ok(names)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use proptest::prelude::*;

    fn skewed_positive_df() -> DataFrame {
        let vals: Vec<f64> = (1..=30).map(|i| (i as f64).powi(3)).collect();
        let col = Column::from(Series::new("x".into(), &vals));
        DataFrame::new(vals.len(), vec![col]).unwrap()
    }

    /// The search as first written: every likelihood starts from the raw
    /// values and nothing is remembered between them.
    fn reference_lambda(vals: &[f64], method: PowerMethod) -> f64 {
        let log_likelihood = |lambda: f64| {
            let n = vals.len() as f64;
            let transformed: Vec<f64> = vals
                .iter()
                .map(|&v| forward_power(v, method, lambda))
                .collect();
            let (_, _, ln_var) = mean_std_ln_var(&transformed);
            if !ln_var.is_finite() {
                return f64::NEG_INFINITY;
            }
            let log_terms: f64 = match method {
                PowerMethod::BoxCox => vals.iter().map(|v| v.ln()).sum(),
                PowerMethod::YeoJohnson => vals.iter().map(|v| v.signum() * v.abs().ln_1p()).sum(),
            };
            let ll = -0.5 * n * ln_var + (lambda - 1.0) * log_terms;
            if ll.is_nan() { f64::NEG_INFINITY } else { ll }
        };
        let gr: f64 = (5.0_f64.sqrt() - 1.0) / 2.0;
        let (mut a, mut b) = (LAMBDA_MIN, LAMBDA_MAX);
        let mut c = b - gr * (b - a);
        let mut d = a + gr * (b - a);
        let (mut fc, mut fd) = (log_likelihood(c), log_likelihood(d));
        for _ in 0..GOLDEN_ITERS {
            if fc > fd {
                b = d;
                d = c;
                fd = fc;
                c = b - gr * (b - a);
                fc = log_likelihood(c);
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + gr * (b - a);
                fd = log_likelihood(d);
            }
        }
        (a + b) / 2.0
    }

    /// Compare a column's search and transforms, bit for bit, with the
    /// reference search and the transform of each value on its own.
    fn assert_matches_reference(vals: &[f64], method: PowerMethod) {
        let bits = |vals: &[f64]| vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let mut column = PowerColumn::new(Cow::Borrowed(vals), method, true);
        let lambda = optimal_lambda(&mut column);
        let expected = reference_lambda(vals, method);
        assert_eq!(lambda.to_bits(), expected.to_bits(), "{method:?} {vals:?}");
        for lambda in [lambda, 0.0, 1e-11, 1.0, 2.0, 2.0 - 1e-11] {
            let each: Vec<f64> = vals
                .iter()
                .map(|&v| forward_power(v, method, lambda))
                .collect();
            assert_eq!(bits(column.transform(lambda)), bits(&each), "{lambda}");
        }
    }

    proptest! {
        #[test]
        fn property_search_matches_uncached_reference(
            values in prop::collection::vec(
                prop_oneof![
                    4 => -50.0..50.0_f64,
                    2 => prop::num::f64::NORMAL,
                    1 => prop::num::f64::SUBNORMAL,
                    1 => prop::sample::select(vec![0.0, -0.0, 1.0, 1e-160, f64::MAX]),
                ],
                1..40,
            ),
            // Repeating the values this often fits them through the distinct ones.
            repeats in prop::sample::select(vec![1_usize, 5]),
        ) {
            let vals = values.repeat(repeats);
            assert_matches_reference(&vals, PowerMethod::YeoJohnson);
            let positive: Vec<f64> = vals.iter().map(|v| v.abs().max(1e-300)).collect();
            assert_matches_reference(&positive, PowerMethod::BoxCox);
        }
    }

    /// Long enough for the `parallel` build to split it into uneven blocks.
    #[test]
    fn search_of_a_long_column_matches_reference() {
        let vals: Vec<f64> = (0..20_000_u32)
            .map(|i| f64::from(i.wrapping_mul(2_654_435_761) >> 8) / 1e6 - 3.0)
            .collect();
        assert!(distinct_values(&vals).is_none());
        assert_matches_reference(&vals, PowerMethod::YeoJohnson);
    }

    #[test]
    fn repeated_values_are_fitted_through_the_distinct_ones() {
        let vals = [2.0, 0.0, -0.0, 2.0].repeat(4);
        let (distinct, rows) = distinct_values(&vals).unwrap();
        assert_eq!(distinct.len(), 3, "-0.0 and 0.0 stay apart");
        assert_eq!(rows[..4], [0, 1, 2, 0]);
        assert!(distinct_values(&[1.0, 2.0, 1.0, 1.0]).is_none());
    }

    /// Wide enough for the `parallel` build to fit columns at once. The second
    /// rejected column opens the half that another thread takes, so it is
    /// usually rejected before the first one is reached.
    #[test]
    fn fit_reports_the_first_rejected_column() {
        let fit_error = |first: &[Option<f64>], second: &[Option<f64>]| {
            let mut columns: Vec<Column> = (0..300)
                .map(|i| {
                    let vals = [1.0, 2.0, 4.0, 5.0, 10.0 + f64::from(i)];
                    Column::new(format!("good{i}").into(), vals)
                })
                .collect();
            columns[149] = Column::new("first".into(), first);
            columns[150] = Column::new("second".into(), second);
            let mut pt = PowerTransformer::new();
            let error = pt.fit(DataFrame::new(5, columns).unwrap()).unwrap_err();
            assert!(pt.lambdas().is_none());
            error.to_string()
        };
        // Overflows once transformed, which only shows after its search.
        let huge = [-1e150, -1e150, -1e150, -1e150, 1e150].map(Some);
        // Which columns run first varies, so try each case a few times.
        for second in [[Some(3.0); 5], [None; 5]].repeat(15) {
            let error = fit_error(&huge, &second);
            assert!(error.contains("'first' has non-finite"), "{error}");
            let error = fit_error(&[None; 5], &second);
            assert!(error.contains("'first' has no non-null"), "{error}");
        }
    }

    #[test]
    fn power_transformer_reports_its_fitted_lambdas() {
        let mut pt = PowerTransformer::new().method(PowerMethod::BoxCox);
        assert!(pt.lambdas().is_none());
        pt.fit(skewed_positive_df()).unwrap();
        let lambdas = pt.lambdas().unwrap();
        assert_eq!(lambdas.len(), 1);
        assert_eq!(lambdas[0].0, "x");
        assert!(lambdas[0].1 > 0.0 && lambdas[0].1 < 1.0, "{lambdas:?}");
    }

    #[test]
    fn test_yeo_johnson_reduces_skew_and_standardizes() {
        let df = skewed_positive_df();
        let mut t = PowerTransformer::new().method(PowerMethod::YeoJohnson);
        t.fit(df.clone()).unwrap();
        let out = t.transform(df).unwrap();

        let ca = out.column("x").unwrap().f64().unwrap();
        let vals: Vec<f64> = ca.iter().flatten().collect();
        let n = vals.len() as f64;
        let mean = vals.iter().sum::<f64>() / n;
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;

        assert_relative_eq!(mean, 0.0, epsilon = 1e-8);
        assert_relative_eq!(var, 1.0, epsilon = 1e-8);
    }

    #[test]
    fn test_box_cox_rejects_non_positive() {
        let col = Column::from(Series::new("x".into(), &[1.0f64, -2.0, 3.0]));
        let df = DataFrame::new(3, vec![col]).unwrap();

        let mut t = PowerTransformer::new().method(PowerMethod::BoxCox);
        let result = t.fit(df);
        assert!(result.is_err(), "Box-Cox must reject non-positive values");
        let err = result.unwrap_err().to_string();
        assert!(err.contains("x"));
    }

    /// #239: `-inf` is non-positive, so Box-Cox fit rejects it as transform
    /// does, instead of skipping it with the other non-finite values.
    #[test]
    fn test_box_cox_fit_rejects_negative_infinity() {
        let col = Column::from(Series::new("x".into(), &[1.0f64, f64::NEG_INFINITY, 3.0]));
        let df = DataFrame::new(3, vec![col]).unwrap();
        let mut t = PowerTransformer::new().method(PowerMethod::BoxCox);
        let err = t.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        assert!(err.to_string().contains("-inf"), "{err}");
    }

    /// #239: `+inf` is positive, so Box-Cox fit and transform both accept it.
    /// The lambda is fitted on the finite values.
    #[test]
    fn test_box_cox_accepts_positive_infinity_in_fit_and_transform() {
        let col = Column::from(Series::new("x".into(), &[1.0f64, f64::INFINITY, 3.0, 4.0]));
        let df = DataFrame::new(4, vec![col]).unwrap();
        let mut t = PowerTransformer::new().method(PowerMethod::BoxCox);
        t.fit(df.clone()).unwrap();
        assert_eq!(t.transform(df).unwrap().height(), 4);
    }

    #[test]
    fn test_yeo_johnson_preserves_small_values_without_standardization() {
        let train = DataFrame::new(
            3,
            vec![Column::from(Series::new("x".into(), &[-1.0f64, 0.0, 1.0]))],
        )
        .unwrap();
        let mut t = PowerTransformer::new().standardize(false);
        t.fit(train).unwrap();

        for v in [0.25, 1e-18] {
            let x = DataFrame::new(
                3,
                vec![Column::from(Series::new("x".into(), &[-v, 0.0, v]))],
            )
            .unwrap();
            let out = t.transform(x).unwrap();
            let y = column_values(&out, "x");

            assert_eq!(y[1], 0.0, "exact zero must map to exact zero: {y:?}");
            assert!(y[0] < 0.0 && y[2] > 0.0, "signs lost for v={v}: {y:?}");
            assert!(y[0] < y[1] && y[1] < y[2], "ordering lost for v={v}: {y:?}");
            if v < 1e-12 {
                assert!(
                    ((y[0] + v) / v).abs() < 1e-9,
                    "negative value not preserved in relative terms: {y:?}"
                );
                assert!(
                    ((y[2] - v) / v).abs() < 1e-9,
                    "positive value not preserved in relative terms: {y:?}"
                );
            }
        }
    }

    #[test]
    fn test_yeo_johnson_preserves_subnormal_values() {
        // Regression for #501: with a negative lambda the product
        // `lambda * ln_1p(x)` underflows to zero for subnormal `x`, which used
        // to lose the sign and magnitude of the input.
        let train = DataFrame::new(
            5,
            vec![Column::from(Series::new(
                "x".into(),
                &[1.0f64, 2.0, 3.0, 10.0, 50.0],
            ))],
        )
        .unwrap();
        let mut t = PowerTransformer::new().standardize(false);
        t.fit(train).unwrap();

        let tiny = f64::from_bits(1);
        for v in [tiny, -tiny] {
            let x = DataFrame::new(1, vec![Column::from(Series::new("x".into(), &[v]))]).unwrap();
            let out = t.transform(x).unwrap();
            let y = column_values(&out, "x")[0];
            assert_eq!(
                y.to_bits(),
                v.to_bits(),
                "subnormal {v:e} must pass through unchanged, got {y:e}"
            );
        }
    }

    #[test]
    fn test_yeo_johnson_preserves_ordering_at_subnormal_boundary() {
        // Regression for #501: with lambda ~ -1.86e-8 the intermediate product
        // `lambda * ln_1p(x)` is subnormal for normal `x` near `f64::MIN_POSITIVE`,
        // and the rounded product used to map it below the largest subnormal.
        let train = DataFrame::new(
            4,
            vec![Column::from(Series::new(
                "x".into(),
                &[0.0f64, 1.0, 2.0, 5.0],
            ))],
        )
        .unwrap();
        let mut t = PowerTransformer::new().standardize(false);
        t.fit(train).unwrap();

        let largest_subnormal = f64::from_bits(0x000f_ffff_ffff_ffff);
        let smallest_normal = f64::MIN_POSITIVE;
        for (lo, hi) in [
            (largest_subnormal, smallest_normal),
            (-smallest_normal, -largest_subnormal),
        ] {
            let x =
                DataFrame::new(2, vec![Column::from(Series::new("x".into(), &[lo, hi]))]).unwrap();
            let out = t.transform(x).unwrap();
            let y = column_values(&out, "x");
            assert!(
                y[0] < y[1],
                "transform reversed adjacent inputs {lo:e} < {hi:e}: {y:?}"
            );
        }
    }

    #[test]
    fn test_yeo_johnson_inverse_preserves_ordering_at_subnormal_boundary() {
        // Regression for #501: the inverse has the same boundary reversal when
        // `y * lambda` underflows for normal `y`.
        let train = DataFrame::new(
            4,
            vec![Column::from(Series::new(
                "x".into(),
                &[0.0f64, 1.0, 2.0, 5.0],
            ))],
        )
        .unwrap();
        let mut t = PowerTransformer::new().standardize(false);
        t.fit(train).unwrap();

        let largest_subnormal = f64::from_bits(0x000f_ffff_ffff_ffff);
        let smallest_normal = f64::MIN_POSITIVE;
        for (lo, hi) in [
            (largest_subnormal, smallest_normal),
            (-smallest_normal, -largest_subnormal),
        ] {
            let y =
                DataFrame::new(2, vec![Column::from(Series::new("x".into(), &[lo, hi]))]).unwrap();
            let out = t.inverse_transform(y).unwrap();
            let x = column_values(&out, "x");
            assert!(
                x[0] < x[1],
                "inverse reversed adjacent inputs {lo:e} < {hi:e}: {x:?}"
            );
        }
    }

    #[test]
    fn test_yeo_johnson_preserves_ordering_at_tiny_product_boundary() {
        // Regression for #501: with lambda ~ -1.86e-8 the intermediate product
        // `lambda * ln_1p(x)` can underflow to zero for normal `x` near
        // `f64::MIN_POSITIVE`, which used to lose the sign and magnitude of
        // the input and reverse ordering.
        let train = DataFrame::new(
            4,
            vec![Column::from(Series::new(
                "x".into(),
                &[0.0f64, 1.0, 2.0, 5.0],
            ))],
        )
        .unwrap();
        let mut t = PowerTransformer::new().standardize(false);
        t.fit(train).unwrap();

        let smallest_normal = f64::MIN_POSITIVE;
        for (lo, hi) in [
            (smallest_normal, smallest_normal * 2.0),
            (-smallest_normal * 2.0, -smallest_normal),
        ] {
            let x =
                DataFrame::new(2, vec![Column::from(Series::new("x".into(), &[lo, hi]))]).unwrap();
            let out = t.transform(x).unwrap();
            let y = column_values(&out, "x");
            assert!(
                y[0] < y[1],
                "transform reversed adjacent inputs {lo:e} < {hi:e}: {y:?}"
            );
        }
    }

    #[test]
    fn test_yeo_johnson_inverse_preserves_ordering_at_tiny_product_boundary() {
        // Regression for #501: the inverse has the same boundary reversal when
        // `y * lambda` underflows for normal `y`.
        let train = DataFrame::new(
            4,
            vec![Column::from(Series::new(
                "x".into(),
                &[0.0f64, 1.0, 2.0, 5.0],
            ))],
        )
        .unwrap();
        let mut t = PowerTransformer::new().standardize(false);
        t.fit(train).unwrap();

        let smallest_normal = f64::MIN_POSITIVE;
        for (lo, hi) in [
            (smallest_normal, smallest_normal * 2.0),
            (-smallest_normal * 2.0, -smallest_normal),
        ] {
            let y =
                DataFrame::new(2, vec![Column::from(Series::new("x".into(), &[lo, hi]))]).unwrap();
            let out = t.inverse_transform(y).unwrap();
            let x = column_values(&out, "x");
            assert!(
                x[0] < x[1],
                "inverse reversed adjacent inputs {lo:e} < {hi:e}: {x:?}"
            );
        }
    }

    #[test]
    fn test_yeo_johnson_inverse_preserves_subnormal_values() {
        // Regression for #501: `y * lambda` underflows for subnormal `y`, so
        // the inverse used to return `±0.0` instead of the input.
        let train = DataFrame::new(
            5,
            vec![Column::from(Series::new(
                "x".into(),
                &[1.0f64, 2.0, 3.0, 10.0, 50.0],
            ))],
        )
        .unwrap();
        let mut t = PowerTransformer::new().standardize(false);
        t.fit(train).unwrap();

        let tiny = f64::from_bits(1);
        for v in [tiny, -tiny] {
            let y = DataFrame::new(1, vec![Column::from(Series::new("x".into(), &[v]))]).unwrap();
            let out = t.inverse_transform(y).unwrap();
            let got = column_values(&out, "x")[0];
            assert_eq!(
                got.to_bits(),
                v.to_bits(),
                "subnormal {v:e} must invert to itself, got {got:e}"
            );
        }
    }

    #[test]
    fn test_yeo_johnson_inverse_roundtrip_small_values() {
        let vals = [-1e-12, -1e-18, 0.0, 1e-18, 1e-12];
        let df = DataFrame::new(
            vals.len(),
            vec![Column::from(Series::new("x".into(), &vals))],
        )
        .unwrap();

        assert_roundtrip(&df, PowerMethod::YeoJohnson, false, 1e-24);
    }

    #[test]
    fn test_no_standardize() {
        let df = skewed_positive_df();
        let mut t = PowerTransformer::new()
            .method(PowerMethod::BoxCox)
            .standardize(false);
        t.fit(df.clone()).unwrap();
        let out = t.transform(df).unwrap();

        let params = t.params.as_ref().unwrap();
        assert_relative_eq!(params[0].mean, 0.0);
        assert_relative_eq!(params[0].std, 1.0);
        assert_eq!(out.height(), 30);
    }

    #[test]
    fn test_lambda_one_is_near_identity_shift() {
        // Roughly linear data should push lambda close to 1 for Box-Cox,
        // i.e. y ≈ x - 1 (identity up to the -1/lambda offset).
        let vals: Vec<f64> = (1..=50).map(|i| i as f64).collect();
        let col = Column::from(Series::new("x".into(), &vals));
        let df = DataFrame::new(vals.len(), vec![col]).unwrap();

        let mut t = PowerTransformer::new()
            .method(PowerMethod::BoxCox)
            .standardize(false);
        t.fit(df).unwrap();
        let lambda = t.params.as_ref().unwrap()[0].lambda;
        assert!(
            (0.0..=2.5).contains(&lambda),
            "expected lambda in a sane range for near-linear data, got {lambda}"
        );
    }

    #[test]
    fn test_box_cox_transform_rejects_non_positive() {
        let df = skewed_positive_df();
        let mut t = PowerTransformer::new()
            .method(PowerMethod::BoxCox)
            .standardize(false);
        t.fit(df).unwrap();

        let bad = Column::from(Series::new("x".into(), &[1.0f64, -2.0, 3.0]));
        let bad_df = DataFrame::new(3, vec![bad]).unwrap();
        let result = t.transform(bad_df);
        assert!(
            result.is_err(),
            "transform must reject non-positive Box-Cox input, not silently emit NaN/-Inf"
        );
    }

    #[test]
    fn test_reconfiguring_after_fit_clears_fitted_state() {
        let df = skewed_positive_df();
        let mut t = PowerTransformer::new().method(PowerMethod::YeoJohnson);
        t.fit(df.clone()).unwrap();

        let t2 = t.method(PowerMethod::BoxCox);
        let result = t2.transform(df);
        assert!(
            result.is_err(),
            "rebinding method() after fit must invalidate fitted state"
        );
    }

    #[test]
    fn test_null_preservation() {
        let x = Column::from(Series::new(
            "x".into(),
            &[Some(1.0f64), None, Some(2.0), Some(3.0), Some(4.0)],
        ));
        let df = DataFrame::new(5, vec![x]).unwrap();

        let mut t = PowerTransformer::new().method(PowerMethod::BoxCox);
        t.fit(df.clone()).unwrap();
        let out = t.transform(df).unwrap();

        let ca = out.column("x").unwrap().f64().unwrap();
        let vals: Vec<Option<f64>> = ca.iter().collect();
        assert!(
            vals[1].is_none(),
            "null input must stay null through transform"
        );
    }

    #[test]
    fn test_not_fitted_error() {
        let t = PowerTransformer::new();
        let col = Column::from(Series::new("x".into(), &[1.0f64, 2.0]));
        let df = DataFrame::new(2, vec![col]).unwrap();
        let result = t.transform(df);
        assert!(result.is_err());
    }

    #[test]
    fn test_empty_dataframe_error() {
        let df = DataFrame::empty();
        let mut t = PowerTransformer::new();
        let result = t.fit(df);
        assert!(result.is_err());
    }

    #[test]
    fn test_all_null_column_error() {
        let x = Column::from(Series::new("x".into(), &[None::<f64>, None, None]));
        let df = DataFrame::new(3, vec![x]).unwrap();
        let mut t = PowerTransformer::new();
        let result = t.fit(df);
        assert!(result.is_err());
    }

    #[test]
    fn test_no_float64_columns_error() {
        let a = Column::from(Series::new("a".into(), &[1i64, 2, 3]));
        let df = DataFrame::new(3, vec![a]).unwrap();
        let mut t = PowerTransformer::new();
        let result = t.fit(df);
        assert!(result.is_err());
    }

    #[test]
    fn test_default_is_yeo_johnson_standardized() {
        let t = PowerTransformer::default();
        assert_eq!(t.method, PowerMethod::YeoJohnson);
        assert!(t.standardize);
    }

    #[test]
    fn test_constant_column_errors_when_standardized() {
        let col = Column::from(Series::new("x".into(), &[5.0f64, 5.0, 5.0]));
        let df = DataFrame::new(3, vec![col]).unwrap();
        let mut t = PowerTransformer::new().method(PowerMethod::BoxCox);
        let result = t.fit(df);
        assert!(
            result.is_err(),
            "constant column must error when standardize=true (zero variance)"
        );

        let yj_df = df!("a" => [3.0f64, 3.0, 3.0]).unwrap();
        let mut yj = PowerTransformer::new();
        let yj_err = yj.fit(yj_df).unwrap_err();
        assert!(
            matches!(yj_err, Error::Computation(ref msg) if msg.contains("zero variance")),
            "expected zero variance Computation error for constant Yeo-Johnson column, got {yj_err:?}"
        );
    }

    #[test]
    fn test_constant_columns_error_and_small_scale_columns_fit() {
        for values in [
            vec![3.0f64; 3],
            vec![5.0; 3],
            vec![3.0; 5],
            vec![3.0; 7],
            vec![1e6; 3],
        ] {
            let df = df!("x" => values.clone()).unwrap();
            let err = PowerTransformer::new().fit(df).unwrap_err();
            assert!(
                matches!(err, Error::Computation(ref msg) if msg.contains("zero variance")),
                "constant {values:?} must be rejected, got {err:?}"
            );
        }

        // Varying values far below f64::EPSILON in scale (#641), including
        // where the squared deviations underflow.
        for scale in [1e-20f64, 1e-162, 1e-200, 1e-300] {
            let df = df!("x" => [1.0, 2.0, 3.0, 5.0, 8.0].map(|v| v * scale)).unwrap();
            let mut t = PowerTransformer::new();
            t.fit(df.clone()).unwrap();
            let out = t.transform(df).unwrap();
            let vals: Vec<f64> = out
                .column("x")
                .unwrap()
                .f64()
                .unwrap()
                .into_no_null_iter()
                .collect();
            assert!(vals.iter().all(|v| v.is_finite()));
            assert!(vals.windows(2).all(|w| w[0] < w[1]), "order kept: {vals:?}");
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64;
            assert_relative_eq!(var, 1.0, epsilon = 1e-9);
        }
    }

    #[test]
    fn test_fit_rejects_non_finite_standardization_statistics() {
        let df = df!("x" => [-1e150, -1e150, -1e150, -1e150, 1e150]).unwrap();
        let mut transformer = PowerTransformer::new();

        let err = transformer.fit(df.clone()).unwrap_err();
        assert!(matches!(err, Error::Computation(ref message)
            if message.contains("column 'x'") && message.contains("non-finite")));
        assert!(matches!(
            transformer.transform(df),
            Err(Error::NotFitted(_))
        ));
    }

    #[test]
    fn test_fit_rejects_non_finite_power_values_with_or_without_standardization() {
        let df = df!("x" => [1e300, 2e300, 3e300, 4e300, 5e300]).unwrap();

        for standardize in [false, true] {
            let mut transformer = PowerTransformer::new().standardize(standardize);
            let err = transformer.fit(df.clone()).unwrap_err();
            assert!(matches!(err, Error::Computation(ref message)
                if message.contains("column 'x'") && message.contains("non-finite")));
            assert!(matches!(
                transformer.transform(df.clone()),
                Err(Error::NotFitted(_))
            ));
        }
    }

    #[test]
    fn test_multiple_columns_independent_lambdas() {
        let a = Column::from(Series::new(
            "a".into(),
            &(1..=20).map(|i| (i as f64).powi(2)).collect::<Vec<_>>(),
        ));
        let b = Column::from(Series::new(
            "b".into(),
            &(1..=20).map(|i| i as f64).collect::<Vec<_>>(),
        ));
        let df = DataFrame::new(20, vec![a, b]).unwrap();

        let mut t = PowerTransformer::new().method(PowerMethod::BoxCox);
        t.fit(df.clone()).unwrap();
        let out = t.transform(df).unwrap();
        assert_eq!(out.width(), 2);

        let params = t.params.as_ref().unwrap();
        assert_ne!(
            params[0].lambda, params[1].lambda,
            "different distributions should generally yield different lambdas"
        );
    }

    fn column_values(df: &DataFrame, name: &str) -> Vec<f64> {
        df.column(name)
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect()
    }

    fn assert_roundtrip(df: &DataFrame, method: PowerMethod, standardize: bool, eps: f64) {
        let mut t = PowerTransformer::new()
            .method(method)
            .standardize(standardize);
        t.fit(df.clone()).unwrap();
        let transformed = t.transform(df.clone()).unwrap();
        let restored = t.inverse_transform(transformed).unwrap();

        let want = column_values(df, "x");
        let got = column_values(&restored, "x");
        assert_eq!(want.len(), got.len());
        for (w, g) in want.iter().zip(&got) {
            assert_relative_eq!(*w, *g, epsilon = eps);
        }
    }

    #[test]
    fn test_box_cox_inverse_roundtrip() {
        assert_roundtrip(&skewed_positive_df(), PowerMethod::BoxCox, true, 1e-8);
    }

    #[test]
    fn test_yeo_johnson_inverse_roundtrip() {
        assert_roundtrip(&skewed_positive_df(), PowerMethod::YeoJohnson, true, 1e-8);
    }

    #[test]
    fn test_power_inverse_roundtrip_without_standardize() {
        assert_roundtrip(&skewed_positive_df(), PowerMethod::YeoJohnson, false, 1e-8);
    }

    #[test]
    fn test_yeo_johnson_inverse_roundtrip_negative_values() {
        let vals: Vec<f64> = (-15..15).map(|i| i as f64).collect();
        let col = Column::from(Series::new("x".into(), &vals));
        let df = DataFrame::new(vals.len(), vec![col]).unwrap();

        assert_roundtrip(&df, PowerMethod::YeoJohnson, true, 1e-8);
    }

    #[test]
    fn test_inverse_rejects_out_of_range_value() {
        let df = skewed_positive_df();
        let mut t = PowerTransformer::new().method(PowerMethod::BoxCox);
        t.fit(df).unwrap();

        // Far outside the Box-Cox output range: the inverse base becomes
        // non-positive, which is undefined.
        let bad = Column::from(Series::new("x".into(), &[-1e6f64]));
        let out = DataFrame::new(1, vec![bad]).unwrap();

        let err = t.inverse_transform(out).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "error: {err}");
    }

    #[test]
    fn test_inverse_before_fit_is_not_fitted() {
        let err = PowerTransformer::new()
            .inverse_transform(skewed_positive_df())
            .unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)), "error: {err}");
    }

    #[test]
    fn test_reports_invertible() {
        assert!(PowerTransformer::new().is_invertible());
    }
}
