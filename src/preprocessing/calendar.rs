//! Calendar projections shared by datetime transformers.

use polars::prelude::*;

/// UTC days since the epoch whose local date chrono can represent: its years
/// -262143 to 262142, less two days for the offset from UTC.
const LOCAL_DAYS: std::ops::RangeInclusive<i64> = -96_465_290..=95_026_234;

/// Project a non-UTC Datetime onto its local Date, preserving nulls.
///
/// Polars can extract local year, month and day with the default features,
/// even when its Datetime ordinal and Date cast use UTC. Date, naive Datetime
/// and UTC Datetime can use their existing fast paths.
///
/// Polars panics when it extracts a component outside chrono's years, so a
/// timestamp there is an error instead.
pub(super) fn local_datetime_date(s: &Series) -> PolarsResult<Option<DateChunked>> {
    let DataType::Datetime(unit, Some(tz)) = s.dtype() else {
        return Ok(None);
    };
    if tz == &TimeZone::UTC {
        return Ok(None);
    }
    let per_day: i64 = match unit {
        TimeUnit::Milliseconds => 86_400_000,
        TimeUnit::Microseconds => 86_400_000_000,
        TimeUnit::Nanoseconds => 86_400_000_000_000,
    };
    let physical = s.to_physical_repr();
    let timestamps = physical.i64()?;
    if let Some(bad) = timestamps
        .iter()
        .flatten()
        .find(|t| !LOCAL_DAYS.contains(&t.div_euclid(per_day)))
    {
        polars_bail!(
            ComputeError: "timestamp {bad} ({unit}) in '{}' is outside the supported date range",
            s.name()
        );
    }
    // A null slot can hold any value, and Polars computes on it. Rebuilding
    // the column zeroes those slots.
    let zeroed;
    let s = if s.null_count() > 0 {
        zeroed = timestamps
            .iter()
            .collect::<Int64Chunked>()
            .with_name(s.name().clone())
            .into_datetime(*unit, Some(tz.clone()))
            .into_series();
        &zeroed
    } else {
        s
    };

    DateChunked::new_from_parts(&s.year()?, &s.month()?, &s.day()?, s.name().clone()).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new_york(values: Int64Chunked, unit: TimeUnit) -> Series {
        let tz = TimeZone::opt_try_new(Some("America/New_York")).unwrap();
        values.into_datetime(unit, tz).into_series()
    }

    #[test]
    fn the_first_and_last_supported_days_convert() {
        for day in [*LOCAL_DAYS.start(), *LOCAL_DAYS.end()] {
            let values = Int64Chunked::new("t".into(), &[day * 86_400_000]);
            let s = new_york(values, TimeUnit::Milliseconds);
            let local = local_datetime_date(&s).unwrap().unwrap().into_physical();
            // Midnight UTC is still the previous day in New York.
            assert_eq!(local.get(0).map(i64::from), Some(day - 1));
        }
        for day in [LOCAL_DAYS.start() - 1, LOCAL_DAYS.end() + 1] {
            let values = Int64Chunked::new("t".into(), &[day * 86_400_000]);
            let s = new_york(values, TimeUnit::Milliseconds);
            assert!(local_datetime_date(&s).is_err());
        }
    }

    #[test]
    fn an_extreme_value_under_a_null_is_ignored() {
        // Masking keeps the value in the buffer, where Polars would read it.
        let raw = Int64Chunked::new("t".into(), &[i64::MAX, 0]);
        let mask = BooleanChunked::new("m".into(), &[false, true]);
        let validity = mask.downcast_iter().next().unwrap().values().clone();
        let array = raw
            .downcast_iter()
            .next()
            .unwrap()
            .clone()
            .with_validity(Some(validity));
        let values = Int64Chunked::with_chunk("t".into(), array);
        assert_eq!(values.null_count(), 1);
        let s = new_york(values, TimeUnit::Microseconds);
        let local = local_datetime_date(&s).unwrap().unwrap().into_physical();
        assert_eq!(local.iter().collect::<Vec<_>>(), [None, Some(-1)]);
    }
}
