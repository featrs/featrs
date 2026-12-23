//! Time-series features: `Lagger`, `RollingAggregator`,
//! `ExpandingAggregator`, `ExponentiallyWeightedMovingAverage`,
//! `Difference`, `CyclicalEncoder`.
//!
//! The Python layer resolves `columns=None` to every input column before it
//! builds these, so `columns` is always explicit here.

use std::collections::HashSet;

use featrs::{EWMASmoothing, EWMAStatistic, ExpandingFn, RollingFn};
use pyo3::prelude::*;

use crate::errors::invalid_param;
use crate::native::native_transformer;
use crate::params::{choice, finite, strs};

fn non_empty(columns: &[String]) -> PyResult<()> {
    if columns.is_empty() {
        Err(invalid_param("columns must name at least one column"))
    } else {
        Ok(())
    }
}

fn positive_period(period: i64) -> PyResult<()> {
    if period < 1 {
        return Err(invalid_param(format!("period must be >= 1, got {period}")));
    }
    Ok(())
}

const ROLLING_FNS: &[(&str, RollingFn)] = &[
    ("mean", RollingFn::Mean),
    ("std", RollingFn::Std),
    ("min", RollingFn::Min),
    ("max", RollingFn::Max),
    ("sum", RollingFn::Sum),
];

const EXPANDING_FNS: &[(&str, ExpandingFn)] = &[
    ("mean", ExpandingFn::Mean),
    ("std", ExpandingFn::Std),
    ("min", ExpandingFn::Min),
    ("max", ExpandingFn::Max),
    ("sum", ExpandingFn::Sum),
];

native_transformer! {
    /// Native `featrs::Lagger`.
    class Lagger(featrs::Lagger) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (columns, periods))]
        fn new(columns: Vec<String>, periods: Vec<i64>) -> PyResult<featrs::Lagger> {
            non_empty(&columns)?;
            if periods.is_empty() {
                return Err(invalid_param("periods must hold at least one lag"));
            }
            let mut seen = HashSet::new();
            for &period in &periods {
                positive_period(period)?;
                if !seen.insert(period) {
                    return Err(invalid_param(format!(
                        "periods must be unique, got {period} more than once"
                    )));
                }
            }
            Ok(featrs::Lagger::new(&strs(&columns), &periods))
        }
    }
}

native_transformer! {
    /// Native `featrs::RollingAggregator`.
    class RollingAggregator(featrs::RollingAggregator) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (columns, window, function = "mean".to_owned(), max_rolling_work = None))]
        fn new(
            columns: Vec<String>,
            window: usize,
            function: String,
            max_rolling_work: Option<usize>,
        ) -> PyResult<featrs::RollingAggregator> {
            non_empty(&columns)?;
            let function = choice("function", &function, ROLLING_FNS)?;
            if window < 2 {
                return Err(invalid_param(format!("window must be >= 2, got {window}")));
            }
            let mut rolling = featrs::RollingAggregator::new(&strs(&columns), window, function);
            if let Some(n) = max_rolling_work {
                if n == 0 {
                    return Err(invalid_param("max_rolling_work must be >= 1, got 0"));
                }
                rolling = rolling.max_rolling_work(n);
            }
            Ok(rolling)
        }
    }
}

native_transformer! {
    /// Native `featrs::ExpandingAggregator`.
    class ExpandingAggregator(featrs::ExpandingAggregator) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (columns, function = "mean".to_owned(), min_periods = 1))]
        fn new(
            columns: Vec<String>,
            function: String,
            min_periods: usize,
        ) -> PyResult<featrs::ExpandingAggregator> {
            non_empty(&columns)?;
            let function = choice("function", &function, EXPANDING_FNS)?;
            if min_periods == 0 {
                return Err(invalid_param("min_periods must be >= 1, got 0"));
            }
            Ok(featrs::ExpandingAggregator::new(&strs(&columns), function)
                .min_periods(min_periods))
        }
    }
}

/// The one smoothing parameter given, as pandas requires.
fn smoothing(
    com: Option<f64>,
    span: Option<f64>,
    halflife: Option<f64>,
    alpha: Option<f64>,
) -> PyResult<EWMASmoothing> {
    let given = [com, span, halflife, alpha].iter().flatten().count();
    if given != 1 {
        return Err(invalid_param(format!(
            "pass exactly one of com, span, halflife or alpha (got {given})"
        )));
    }
    if let Some(com) = com {
        let com = finite("com", com)?;
        if com < 0.0 {
            return Err(invalid_param(format!("com must be >= 0, got {com}")));
        }
        return Ok(EWMASmoothing::Com(com));
    }
    if let Some(span) = span {
        let span = finite("span", span)?;
        if span < 1.0 {
            return Err(invalid_param(format!("span must be >= 1, got {span}")));
        }
        return Ok(EWMASmoothing::Span(span));
    }
    if let Some(halflife) = halflife {
        let halflife = finite("halflife", halflife)?;
        if halflife <= 0.0 {
            return Err(invalid_param(format!(
                "halflife must be > 0, got {halflife}"
            )));
        }
        return Ok(EWMASmoothing::HalfLife(halflife));
    }
    let alpha = alpha.unwrap_or(f64::NAN);
    if !(alpha > 0.0 && alpha <= 1.0) {
        return Err(invalid_param(format!(
            "alpha must be in (0, 1], got {alpha}"
        )));
    }
    Ok(EWMASmoothing::Alpha(alpha))
}

native_transformer! {
    /// Native `featrs::ExponentiallyWeightedMovingAverage`.
    class ExponentiallyWeightedMovingAverage(featrs::ExponentiallyWeightedMovingAverage) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (
            columns,
            com = None,
            span = None,
            halflife = None,
            alpha = None,
            statistic = "mean".to_owned(),
            adjust = true,
            min_periods = 0,
            ignore_na = false,
        ))]
        fn new(
            columns: Vec<String>,
            com: Option<f64>,
            span: Option<f64>,
            halflife: Option<f64>,
            alpha: Option<f64>,
            statistic: String,
            adjust: bool,
            min_periods: usize,
            ignore_na: bool,
        ) -> PyResult<featrs::ExponentiallyWeightedMovingAverage> {
            non_empty(&columns)?;
            let smoothing = smoothing(com, span, halflife, alpha)?;
            let statistic = choice(
                "statistic",
                &statistic,
                &[
                    ("mean", EWMAStatistic::Mean),
                    ("std", EWMAStatistic::Std),
                    ("var", EWMAStatistic::Var),
                ],
            )?;
            Ok(
                featrs::ExponentiallyWeightedMovingAverage::new(&strs(&columns), smoothing)
                    .statistic(statistic)
                    .adjust(adjust)
                    .min_periods(min_periods)
                    .ignore_na(ignore_na),
            )
        }
    }
}

native_transformer! {
    /// Native `featrs::Difference`.
    class Difference(featrs::Difference) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (columns, periods = 1, pct_change = false))]
        fn new(
            columns: Vec<String>,
            periods: i64,
            pct_change: bool,
        ) -> PyResult<featrs::Difference> {
            non_empty(&columns)?;
            positive_period(periods)?;
            Ok(featrs::Difference::new(&strs(&columns), periods, pct_change))
        }
    }
}

native_transformer! {
    /// Native `featrs::CyclicalEncoder`, one period per column.
    class CyclicalEncoder(featrs::CyclicalEncoder) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (periods))]
        fn new(periods: Vec<(String, usize)>) -> PyResult<featrs::CyclicalEncoder> {
            if periods.is_empty() {
                return Err(invalid_param("periods must map at least one column to a period"));
            }
            if let Some((col, period)) = periods.iter().find(|(_, p)| *p < 1) {
                return Err(invalid_param(format!(
                    "period must be >= 1, got {period} for column '{col}'"
                )));
            }
            let pairs: Vec<(&str, usize)> =
                periods.iter().map(|(c, p)| (c.as_str(), *p)).collect();
            Ok(featrs::CyclicalEncoder::with_periods(&pairs))
        }
    }
}

/// Register this module's classes.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Lagger>()?;
    m.add_class::<RollingAggregator>()?;
    m.add_class::<ExpandingAggregator>()?;
    m.add_class::<ExponentiallyWeightedMovingAverage>()?;
    m.add_class::<Difference>()?;
    m.add_class::<CyclicalEncoder>()?;
    Ok(())
}
