//! Datetime features: `DatetimeFeatures`, `TimeSince`, `HolidayEncoder`.

// `native_transformer!` with `inverse: no` leaves `inverse_transform`'s `py`
// argument unused (native.rs `__inverse!(no, ..)` drops `$py`). Remove once
// the macro discards it.
#![allow(unused_variables)]

use featrs::{DatetimeComponent, HolidayCountry, ReferenceTime, TimeUnit};
use pyo3::prelude::*;

use crate::errors::invalid_param;
use crate::native::native_transformer;
use crate::params::{choice, strs};

const COMPONENTS: &[(&str, DatetimeComponent)] = &[
    ("year", DatetimeComponent::Year),
    ("month", DatetimeComponent::Month),
    ("day", DatetimeComponent::Day),
    ("hour", DatetimeComponent::Hour),
    ("minute", DatetimeComponent::Minute),
    ("second", DatetimeComponent::Second),
    ("weekday", DatetimeComponent::Weekday),
    ("day_of_year", DatetimeComponent::DayOfYear),
    ("week_of_year", DatetimeComponent::WeekOfYear),
    ("quarter", DatetimeComponent::Quarter),
    ("is_weekend", DatetimeComponent::IsWeekend),
];

/// `None` auto-discovers every `Date`/`Datetime` column; an explicit empty
/// list would do the same in featrs, which is surprising, so reject it.
fn explicit_columns(columns: Option<&[String]>) -> PyResult<Option<Vec<&str>>> {
    match columns {
        None => Ok(None),
        Some([]) => Err(invalid_param(
            "columns must not be empty; pass None to use every Date/Datetime column",
        )),
        Some(columns) => Ok(Some(strs(columns))),
    }
}

native_transformer! {
    /// Native `featrs::DatetimeFeatures`.
    class DatetimeFeatures(featrs::DatetimeFeatures) {
        kind: unsupervised,
        inverse: no,
        serde: no, // serde: yes once featrs/serde lands
        #[pyo3(signature = (columns = None, components = vec!["year".to_owned(), "month".to_owned(), "day".to_owned()]))]
        fn new(
            columns: Option<Vec<String>>,
            components: Vec<String>,
        ) -> PyResult<featrs::DatetimeFeatures> {
            if components.is_empty() {
                return Err(invalid_param("components must name at least one component"));
            }
            let components = components
                .iter()
                .map(|c| choice("components", c, COMPONENTS))
                .collect::<PyResult<Vec<_>>>()?;
            let mut xf = featrs::DatetimeFeatures::new().components(&components);
            if let Some(columns) = explicit_columns(columns.as_deref())? {
                xf = xf.columns(&columns);
            }
            Ok(xf)
        }
    }
}

native_transformer! {
    /// Native `featrs::TimeSince`. `reference` is `"min"`, `"max"` or
    /// `"fixed"`; `"fixed"` reads `fixed_reference_us` (microseconds since the
    /// Unix epoch).
    class TimeSince(featrs::TimeSince) {
        kind: unsupervised,
        inverse: no,
        serde: no, // serde: yes once featrs/serde lands
        #[pyo3(signature = (
            columns = None,
            unit = "days".to_owned(),
            reference = "min".to_owned(),
            fixed_reference_us = None,
        ))]
        fn new(
            columns: Option<Vec<String>>,
            unit: String,
            reference: String,
            fixed_reference_us: Option<i64>,
        ) -> PyResult<featrs::TimeSince> {
            let unit = choice(
                "unit",
                &unit,
                &[
                    ("seconds", TimeUnit::Seconds),
                    ("minutes", TimeUnit::Minutes),
                    ("hours", TimeUnit::Hours),
                    ("days", TimeUnit::Days),
                    ("weeks", TimeUnit::Weeks),
                ],
            )?;
            let reference = match (reference.as_str(), fixed_reference_us) {
                ("min", None) => ReferenceTime::Min,
                ("max", None) => ReferenceTime::Max,
                ("fixed", Some(us)) => ReferenceTime::Fixed(us),
                _ => {
                    return Err(invalid_param(format!(
                        "reference must be 'min', 'max' or a datetime/date, got '{reference}'"
                    )));
                }
            };
            let mut xf = featrs::TimeSince::new().unit(unit).reference(reference);
            if let Some(columns) = explicit_columns(columns.as_deref())? {
                xf = xf.columns(&columns);
            }
            Ok(xf)
        }
    }
}

native_transformer! {
    /// Native `featrs::HolidayEncoder`.
    class HolidayEncoder(featrs::HolidayEncoder) {
        kind: unsupervised,
        inverse: no,
        serde: no, // serde: yes once featrs/serde lands
        #[pyo3(signature = (columns = None, country = "US".to_owned()))]
        fn new(columns: Option<Vec<String>>, country: String) -> PyResult<featrs::HolidayEncoder> {
            let country = choice(
                "country",
                &country,
                &[
                    ("US", HolidayCountry::US),
                    ("GB", HolidayCountry::GB),
                    ("DE", HolidayCountry::DE),
                    ("FR", HolidayCountry::FR),
                    ("JP", HolidayCountry::JP),
                    ("IN", HolidayCountry::IN),
                ],
            )?;
            let mut xf = featrs::HolidayEncoder::new().country(country);
            if let Some(columns) = explicit_columns(columns.as_deref())? {
                xf = xf.columns(&columns);
            }
            Ok(xf)
        }
    }
}

/// Register this module's classes.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DatetimeFeatures>()?;
    m.add_class::<TimeSince>()?;
    m.add_class::<HolidayEncoder>()?;
    Ok(())
}
