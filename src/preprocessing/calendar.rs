//! Calendar projections shared by datetime transformers.

use polars::prelude::*;

/// Project a non-UTC Datetime onto its local Date, preserving nulls.
///
/// Polars can extract local year, month and day with the default features,
/// even when its Datetime ordinal and Date cast use UTC. Date, naive Datetime
/// and UTC Datetime can use their existing fast paths.
pub(super) fn local_datetime_date(s: &Series) -> PolarsResult<Option<DateChunked>> {
    if !matches!(s.dtype(), DataType::Datetime(_, Some(tz)) if tz != &TimeZone::UTC) {
        return Ok(None);
    }

    DateChunked::new_from_parts(&s.year()?, &s.month()?, &s.day()?, s.name().clone()).map(Some)
}
