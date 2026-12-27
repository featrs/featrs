//! Distribution transforms, discretization and outlier handling:
//! `LogTransformer`, `PowerTransformer`, `QuantileTransformer`, `Normalizer`,
//! `Binarizer`, `KBinsDiscretizer`, `Winsorizer`, `OutlierClipper` and
//! `AutoScaler`.

use featrs::{
    AutoScaler as RsAutoScaler, BinStrategy, ClipMethod, EncodeMode, LogMethod, Norm,
    OutputDistribution, PowerMethod, ScalingStrategy,
};
use pyo3::prelude::*;

use crate::errors::invalid_param;
use crate::native::native_transformer;
use crate::params::{choice, finite, strs};

/// Reject an explicit, empty column list (the Rust builders only report it at
/// fit time, as an input error).
fn non_empty(param: &str, columns: Option<Vec<String>>) -> PyResult<Option<Vec<String>>> {
    match columns {
        Some(cols) if cols.is_empty() => Err(invalid_param(format!(
            "{param} must name at least one column, or be None to use every Float64 column"
        ))),
        other => Ok(other),
    }
}

native_transformer! {
    /// Native `featrs::LogTransformer`.
    class LogTransformer(featrs::LogTransformer) {
        kind: unsupervised,
        inverse: yes,
        serde: yes,
        #[pyo3(signature = (method = "log1p", base = None, check_positive = true, columns = None))]
        fn new(
            method: &str,
            base: Option<f64>,
            check_positive: bool,
            columns: Option<Vec<String>>,
        ) -> PyResult<featrs::LogTransformer> {
            let method = choice(
                "method",
                method,
                &[
                    ("log", LogMethod::Ln),
                    ("log1p", LogMethod::Log1p),
                    ("log2", LogMethod::Log2),
                    ("log10", LogMethod::Log10),
                ],
            )?;
            let method = match (method, base) {
                (_, None) => method,
                (LogMethod::Ln, Some(b)) => {
                    if !b.is_finite() || b <= 0.0 || b == 1.0 {
                        return Err(invalid_param(format!(
                            "base must be finite, positive and not equal to 1, got {b}"
                        )));
                    }
                    LogMethod::LogBase(b)
                }
                (_, Some(_)) => {
                    return Err(invalid_param(
                        "base can only be set with method='log' \
                         (log2, log10 and log1p have a fixed base)",
                    ));
                }
            };
            let mut t = featrs::LogTransformer::new()
                .method(method)
                .check_positive(check_positive);
            if let Some(cols) = non_empty("columns", columns)? {
                t = t.columns(&strs(&cols));
            }
            Ok(t)
        }
    }
}

/// `(column, quantiles)` pairs of a fitted `QuantileTransformer`.
type Quantiles = Vec<(String, Vec<f64>)>;

native_transformer! {
    /// Native `featrs::PowerTransformer`.
    class PowerTransformer(featrs::PowerTransformer) {
        kind: unsupervised,
        inverse: yes,
        serde: yes,
        #[pyo3(signature = (method = "yeo-johnson", standardize = true))]
        fn new(method: &str, standardize: bool) -> PyResult<featrs::PowerTransformer> {
            let method = choice(
                "method",
                method,
                &[("yeo-johnson", PowerMethod::YeoJohnson), ("box-cox", PowerMethod::BoxCox)],
            )?;
            Ok(featrs::PowerTransformer::new().method(method).standardize(standardize))
        }

        /// `(column, lambda)` pairs, or `None` before fit.
        fn lambdas(&self, py: Python<'_>) -> PyResult<Option<Vec<(String, f64)>>> {
            crate::native::with(py, &self.inner, |t| {
                t.lambdas()
                    .map(|v| v.into_iter().map(|(n, x)| (n.to_owned(), x)).collect())
            })
        }
    }
}

native_transformer! {
    /// Native `featrs::QuantileTransformer`.
    class QuantileTransformer(featrs::QuantileTransformer) {
        kind: unsupervised,
        inverse: yes,
        serde: yes,
        #[pyo3(signature = (n_quantiles = 1000, output_distribution = "uniform"))]
        fn new(n_quantiles: usize, output_distribution: &str) -> PyResult<featrs::QuantileTransformer> {
            if n_quantiles == 0 {
                return Err(invalid_param("n_quantiles must be at least 1, got 0"));
            }
            let dist = choice(
                "output_distribution",
                output_distribution,
                &[("uniform", OutputDistribution::Uniform), ("normal", OutputDistribution::Normal)],
            )?;
            Ok(featrs::QuantileTransformer::new()
                .n_quantiles(n_quantiles)
                .output_distribution(dist))
        }

        /// `(column, quantiles)` pairs, or `None` before fit.
        fn quantiles(&self, py: Python<'_>) -> PyResult<Option<Quantiles>> {
            crate::native::with(py, &self.inner, |t| {
                t.quantiles()
                    .map(|v| v.into_iter().map(|(n, q)| (n.to_owned(), q.to_vec())).collect())
            })
        }
    }
}

native_transformer! {
    /// Native `featrs::Normalizer`.
    class Normalizer(featrs::Normalizer) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (norm = "l2"))]
        fn new(norm: &str) -> PyResult<featrs::Normalizer> {
            let norm = choice("norm", norm, &[("l1", Norm::L1), ("l2", Norm::L2), ("max", Norm::Max)])?;
            Ok(featrs::Normalizer::new(norm))
        }
    }
}

native_transformer! {
    /// Native `featrs::Binarizer`.
    class Binarizer(featrs::Binarizer) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (threshold = 0.0))]
        fn new(threshold: f64) -> PyResult<featrs::Binarizer> {
            Ok(featrs::Binarizer::new(finite("threshold", threshold)?))
        }
    }
}

native_transformer! {
    /// Native `featrs::KBinsDiscretizer`.
    class KBinsDiscretizer(featrs::KBinsDiscretizer) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (n_bins = 5, strategy = "uniform", encode = "ordinal"))]
        fn new(n_bins: usize, strategy: &str, encode: &str) -> PyResult<featrs::KBinsDiscretizer> {
            let strategy = choice(
                "strategy",
                strategy,
                &[
                    ("uniform", BinStrategy::Uniform),
                    ("quantile", BinStrategy::Quantile),
                    ("kmeans", BinStrategy::KMeans),
                ],
            )?;
            let encode = choice(
                "encode",
                encode,
                &[
                    ("ordinal", EncodeMode::Ordinal),
                    ("onehot-dense", EncodeMode::OneHot),
                    ("onehot", EncodeMode::OneHot),
                    ("onehot-dense-drop-first", EncodeMode::OneHotDropFirst),
                ],
            )?;
            if n_bins < 2 {
                return Err(invalid_param(format!("n_bins must be at least 2, got {n_bins}")));
            }
            let max = featrs::KBinsDiscretizer::MAX_N_BINS;
            if strategy != BinStrategy::KMeans && n_bins > max {
                return Err(invalid_param(format!(
                    "n_bins must be at most {max} for the uniform and quantile strategies, \
                     got {n_bins}"
                )));
            }
            Ok(featrs::KBinsDiscretizer::new()
                .n_bins(n_bins)
                .strategy(strategy)
                .encode(encode))
        }

        /// Effective number of bins of each named column (`None` for a
        /// column that was not discretized).
        fn effective_bins(&self, py: Python<'_>, columns: Vec<String>) -> PyResult<Vec<Option<usize>>> {
            crate::native::with(py, &self.inner, |t| {
                columns.iter().map(|c| t.effective_bins(c)).collect()
            })
        }
    }
}

native_transformer! {
    /// Native `featrs::Winsorizer`.
    class Winsorizer(featrs::Winsorizer) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (quantiles = (0.05, 0.95), columns = None))]
        fn new(quantiles: (f64, f64), columns: Option<Vec<String>>) -> PyResult<featrs::Winsorizer> {
            let (lower, upper) = quantiles;
            if !lower.is_finite() || !upper.is_finite() || lower < 0.0 || upper > 1.0 || lower >= upper {
                return Err(invalid_param(format!(
                    "quantiles must satisfy 0.0 <= lower < upper <= 1.0, got ({lower}, {upper})"
                )));
            }
            let mut t = featrs::Winsorizer::new().quantiles(lower, upper);
            if let Some(cols) = non_empty("columns", columns)? {
                t = t.columns(&strs(&cols));
            }
            Ok(t)
        }
    }
}

native_transformer! {
    /// Native `featrs::OutlierClipper`.
    class OutlierClipper(featrs::OutlierClipper) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (method = "iqr", k = None, columns = None))]
        fn new(method: &str, k: Option<f64>, columns: Option<Vec<String>>) -> PyResult<featrs::OutlierClipper> {
            let kind = choice("method", method, &[("iqr", 0u8), ("zscore", 1), ("mad", 2)])?;
            let k = match k {
                None if kind == 0 => 1.5,
                None => 3.0,
                Some(k) if k.is_finite() && k > 0.0 => k,
                Some(k) => {
                    return Err(invalid_param(format!(
                        "k must be finite and strictly positive, got {k}"
                    )));
                }
            };
            let method = match kind {
                0 => ClipMethod::IQR { k },
                1 => ClipMethod::ZScore { k },
                _ => ClipMethod::MAD { k },
            };
            let mut t = featrs::OutlierClipper::new().method(method);
            if let Some(cols) = non_empty("columns", columns)? {
                t = t.columns(&strs(&cols));
            }
            Ok(t)
        }
    }
}

/// Python spelling of a scaling strategy.
fn scaling_name(s: ScalingStrategy) -> &'static str {
    match s {
        ScalingStrategy::Auto => "auto",
        ScalingStrategy::Standard => "standard",
        ScalingStrategy::MinMax => "minmax",
        ScalingStrategy::Robust => "robust",
        ScalingStrategy::MaxAbs => "maxabs",
        ScalingStrategy::Power => "power",
    }
}

native_transformer! {
    /// Native `featrs::AutoScaler`.
    class AutoScaler(RsAutoScaler) {
        kind: unsupervised,
        inverse: no,
        // Holds trait objects (the chosen delegates): never serializable.
        serde: no,
        #[pyo3(signature = (strategy = "auto"))]
        fn new(strategy: &str) -> PyResult<RsAutoScaler> {
            let s = choice(
                "strategy",
                strategy,
                &[
                    ("auto", ScalingStrategy::Auto),
                    ("standard", ScalingStrategy::Standard),
                    ("minmax", ScalingStrategy::MinMax),
                    ("robust", ScalingStrategy::Robust),
                    ("maxabs", ScalingStrategy::MaxAbs),
                    ("power", ScalingStrategy::Power),
                ],
            )?;
            Ok(RsAutoScaler::new().strategy(s))
        }

        /// Name of the scaler(s) chosen during fit, e.g.
        /// `"StandardScaler+RobustScaler"`, or `None`.
        fn chosen_name(&self, py: Python<'_>) -> PyResult<Option<String>> {
            crate::native::with(py, &self.inner, |t| t.chosen_name().map(str::to_owned))
        }

        /// `(column, strategy)` pairs for every scaled column, or `None`
        /// before fit.
        fn column_types(&self, py: Python<'_>) -> PyResult<Option<Vec<(String, String)>>> {
            crate::native::with(py, &self.inner, |t| {
                t.column_types().map(|types| {
                    types
                        .iter()
                        .map(|(c, s)| (c.clone(), scaling_name(*s).to_owned()))
                        .collect()
                })
            })
        }
    }
}

/// Register this module's classes.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LogTransformer>()?;
    m.add_class::<PowerTransformer>()?;
    m.add_class::<QuantileTransformer>()?;
    m.add_class::<Normalizer>()?;
    m.add_class::<Binarizer>()?;
    m.add_class::<KBinsDiscretizer>()?;
    m.add_class::<Winsorizer>()?;
    m.add_class::<OutlierClipper>()?;
    m.add_class::<AutoScaler>()?;
    Ok(())
}
