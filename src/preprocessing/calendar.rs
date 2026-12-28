//! Calendar projections shared by datetime transformers.

use polars::prelude::*;
use std::borrow::Cow;

/// Days since the epoch that chrono can represent: its years -262143 to 262142.
const DAYS: std::ops::RangeInclusive<i64> = -96_465_292..=95_026_236;
/// [`DAYS`] less two days at each end, for the offset of a zone from UTC.
const ZONED_DAYS: std::ops::RangeInclusive<i64> = -96_465_290..=95_026_234;

/// A `Date` or `Datetime` column whose stored values Polars can all convert.
///
/// Polars panics when it extracts a component of a value outside chrono's
/// years. A non-null value there is an error. Under a null, where any value can
/// be stored (pandas stores `i64::MIN` for `NaT`), it becomes zero.
pub(super) fn convertible(s: &Series) -> PolarsResult<Cow<'_, Series>> {
    let outside = |value: String| {
        polars_err!(
            ComputeError: "{value} in '{}' is outside the supported date range",
            s.name()
        )
    };
    let physical = s.to_physical_repr();
    if s.dtype() == &DataType::Date {
        let zeroed = zero_outside(physical.i32()?, |day| DAYS.contains(&day.into()))
            .map_err(|day| outside(format!("day {day}")))?;
        return Ok(zeroed.map_or(Cow::Borrowed(s), |days| {
            Cow::Owned(days.into_date().into_series())
        }));
    }
    let DataType::Datetime(unit, tz) = s.dtype() else {
        return Ok(Cow::Borrowed(s));
    };
    let per_day: i64 = match unit {
        TimeUnit::Milliseconds => 86_400_000,
        TimeUnit::Microseconds => 86_400_000_000,
        // Every `i64` is within chrono's years.
        TimeUnit::Nanoseconds => return Ok(Cow::Borrowed(s)),
    };
    let days = match tz {
        Some(tz) if tz != &TimeZone::UTC => ZONED_DAYS,
        _ => DAYS,
    };
    let (first, end) = (days.start() * per_day, (days.end() + 1) * per_day);
    let zeroed = zero_outside(physical.i64()?, |t| (first..end).contains(&t))
        .map_err(|t| outside(format!("timestamp {t} ({unit})")))?;
    Ok(zeroed.map_or(Cow::Borrowed(s), |timestamps| {
        Cow::Owned(timestamps.into_datetime(*unit, tz.clone()).into_series())
    }))
}

/// `ca` with zero under every null if some stored value is not `inside`,
/// `None` if all are, or the first such value that is not null.
fn zero_outside<T>(
    ca: &ChunkedArray<T>,
    inside: impl Fn(T::Native) -> bool,
) -> std::result::Result<Option<ChunkedArray<T>>, T::Native>
where
    T: PolarsNumericType,
{
    let all_inside = ca.downcast_iter().all(|chunk| {
        let values = chunk.values().iter();
        values.fold(true, |all, &value| all & inside(value))
    });
    if all_inside {
        return Ok(None);
    }
    if let Some(bad) = ca.iter().flatten().find(|&value| !inside(value)) {
        return Err(bad);
    }
    let values = ca.iter().map(Option::unwrap_or_default).collect();
    let name = ca.name().clone();
    Ok(Some(ChunkedArray::from_vec_validity(
        name,
        values,
        ca.rechunk_validity(),
    )))
}

/// Project a non-UTC Datetime onto its local Date, preserving nulls.
///
/// Polars can extract local year, month and day with the default features,
/// even when its Datetime ordinal and Date cast use UTC. Date, naive Datetime
/// and UTC Datetime can use their existing fast paths.
///
/// Polars panics when it extracts a component outside chrono's years, so a
/// timestamp there is an error instead.
pub(super) fn local_datetime_date(s: &Series) -> PolarsResult<Option<DateChunked>> {
    let DataType::Datetime(_, Some(tz)) = s.dtype() else {
        return Ok(None);
    };
    if tz == &TimeZone::UTC {
        return Ok(None);
    }
    let s = convertible(s)?;
    DateChunked::new_from_parts(&s.year()?, &s.month()?, &s.day()?, s.name().clone()).map(Some)
}

/// Days per page of a [`DayTable`].
const PAGE: i64 = 256;
/// A page holds one more day at each end, because a local day can be the day
/// before or after the UTC day.
const PAGE_ROWS: i64 = PAGE + 2;
/// The days a [`DayTable`] covers, about the years -8900 to 12900. That keeps
/// the page index small and every timestamp far from the integer limits.
const TABLE_DAYS: std::ops::RangeInclusive<i64> = -4_000_000..=4_000_000;
const DAY_SECONDS: i32 = 86_400;

/// The distinct local days of a `Date` or `Datetime` column.
///
/// A calendar feature is the same for every row of a day, so it is enough to
/// compute it once for `days` and gather the results by `rows`.
pub(super) struct DayTable {
    /// Every day of the 256-day pages in use, as a `Date` series without nulls.
    pub(super) days: Series,
    /// The position in `days` of each input row, null where the input is null.
    pub(super) rows: IdxCa,
    /// The local second of the day of each input row. `None` for a `Date`
    /// column, or when it was not asked for.
    pub(super) seconds: Option<Int32Chunked>,
}

impl DayTable {
    /// Build the table, or return `None` when the caller should convert the
    /// rows directly: a short column, days too scattered to be worth a table,
    /// or a value outside [`TABLE_DAYS`]. A value under a null counts too, so
    /// that Polars treats it as it always has.
    ///
    /// `conversions` is how many times the caller would otherwise convert the
    /// whole column.
    pub(super) fn new(s: &Series, with_seconds: bool, conversions: usize) -> Option<Self> {
        // Not even one page would pay off.
        if s.len() < 2 * PAGE_ROWS as usize {
            return None;
        }
        let s = s.rechunk();
        let physical = s.to_physical_repr();
        let DataType::Datetime(unit, zone) = s.dtype() else {
            let array = physical.i32().ok()?.downcast_iter().next()?;
            let days = array.values().iter().map(|&day| i64::from(day));
            let (days, rows) = page_rows(days, conversions, false)?;
            return Some(Self {
                days,
                rows: IdxCa::from_vec_validity("".into(), rows, array.validity().cloned()),
                seconds: None,
            });
        };

        let array = physical.i64().ok()?.downcast_iter().next()?;
        let timestamps = array.values().as_slice();
        let zone = zone.as_ref().filter(|zone| *zone != &TimeZone::UTC);
        // One arm per unit, so that each divides by a constant.
        let split = match unit {
            TimeUnit::Milliseconds => split_days::<1_000>,
            TimeUnit::Microseconds => split_days::<1_000_000>,
            TimeUnit::Nanoseconds => split_days::<1_000_000_000>,
        };
        let with_seconds = with_seconds || zone.is_some();
        let (days, mut rows, mut seconds) =
            split(timestamps, with_seconds, conversions, zone.is_some())?;
        if let Some(zone) = zone {
            to_local(&days, &mut rows, &mut seconds, timestamps, *unit, zone)?;
        }
        let validity = array.validity().cloned();
        Some(Self {
            days,
            rows: IdxCa::from_vec_validity("".into(), rows, validity.clone()),
            seconds: with_seconds
                .then(|| Int32Chunked::from_vec_validity("".into(), seconds, validity)),
        })
    }
}

/// Split timestamps of `PER_SECOND` ticks into the days in use, each row's
/// position in them and, when asked for, its second of the day.
fn split_days<const PER_SECOND: i64>(
    timestamps: &[i64],
    with_seconds: bool,
    conversions: usize,
    zoned: bool,
) -> Option<(Series, Vec<IdxSize>, Vec<i32>)> {
    let per_day = const { PER_SECOND * DAY_SECONDS as i64 };
    let days = timestamps.iter().map(|t| t.div_euclid(per_day));
    let (days, rows) = page_rows(days, conversions, zoned)?;
    let seconds = if with_seconds {
        let second = |t: &i64| (t.rem_euclid(per_day) / PER_SECOND) as i32;
        timestamps.iter().map(second).collect()
    } else {
        vec![]
    };
    Some((days, rows, seconds))
}

/// The days of every page that `row_days` touches, and each row's position in
/// them. `None` when a day is outside [`TABLE_DAYS`] or the pages cost too much.
fn page_rows(
    row_days: impl ExactSizeIterator<Item = i64> + Clone,
    conversions: usize,
    zoned: bool,
) -> Option<(Series, Vec<IdxSize>)> {
    let n = row_days.len();
    let (first, last) = row_days
        .clone()
        .fold((i64::MAX, i64::MIN), |(lo, hi), d| (lo.min(d), hi.max(d)));
    if !TABLE_DAYS.contains(&first) || !TABLE_DAYS.contains(&last) {
        return None;
    }
    // Every day is in range now, so its distance from `first` fits.
    let mut rows: Vec<IdxSize> = row_days.map(|day| (day - first) as IdxSize).collect();

    const UNUSED: IdxSize = IdxSize::MAX;
    let mut starts = vec![UNUSED; ((last - first) / PAGE) as usize + 1];
    for &row in &rows {
        starts[row as usize / PAGE as usize] = 0;
    }
    let used = starts.iter().filter(|&&start| start != UNUSED).count();
    let table_rows = used * PAGE_ROWS as usize;
    // Leave a margin of about two: a table must save more than it costs. For a
    // zoned column, finding the UTC offset of a day costs about six conversions.
    if table_rows * 2 > n || (zoned && table_rows * 12 > n * conversions) {
        return None;
    }

    let mut days = Vec::with_capacity(table_rows);
    for (page, start) in (0i64..).zip(&mut starts) {
        if *start != UNUSED {
            // The row of the page's own first day, after the extra one.
            *start = days.len() as IdxSize + 1;
            let page_first = first + page * PAGE - 1;
            days.extend((page_first..page_first + PAGE_ROWS).map(|day| day as i32));
        }
    }
    for row in &mut rows {
        *row = starts[*row as usize / PAGE as usize] + *row % PAGE as IdxSize;
    }
    let days = Int32Chunked::from_vec("".into(), days)
        .into_date()
        .into_series();
    Some((days, rows))
}

/// Move rows from their UTC day and second to the local ones of `zone`.
///
/// A row takes the UTC offset of its whole UTC day when the offset is the same
/// at the start and at the end of that day. Otherwise Polars converts the row.
/// This assumes that no zone changes its offset and changes it back within one
/// UTC day. It holds for all 65,578 transitions of the 597 zones in chrono-tz
/// 0.10.4 (tzdata 2025b): no zone has two transitions on the same UTC day.
fn to_local(
    days: &Series,
    rows: &mut [IdxSize],
    seconds: &mut [i32],
    timestamps: &[i64],
    unit: TimeUnit,
    zone: &TimeZone,
) -> Option<()> {
    // In milliseconds, as a day that a page adds could overflow nanoseconds.
    let midnights = days.to_physical_repr();
    let midnights = midnights.i32().ok()?.into_no_null_iter();
    let midnights = midnights.map(|day| i64::from(day) * 86_400_000).collect();
    let offsets = utc_offsets(midnights, TimeUnit::Milliseconds, zone).ok()?;

    let shift = |row: &mut IdxSize, second: &mut i32, offset: i32| {
        let local = *second + offset;
        *row = row.wrapping_add_signed(local.div_euclid(DAY_SECONDS));
        *second = local.rem_euclid(DAY_SECONDS);
    };
    let mut changing = vec![];
    for (i, (row, second)) in rows.iter_mut().zip(seconds.iter_mut()).enumerate() {
        // Every page ends with an extra day, so the next one is always there.
        let at = *row as usize;
        if offsets[at] == offsets[at + 1] {
            shift(row, second, offsets[at]);
        } else {
            changing.push(i);
        }
    }
    // Most rows on such days, as in a log of one night: convert them all.
    if changing.len() > rows.len() / 4 {
        return None;
    }
    let exact = changing.iter().map(|&i| timestamps[i]).collect();
    let exact = utc_offsets(exact, unit, zone).ok()?;
    for (&i, offset) in changing.iter().zip(exact) {
        shift(&mut rows[i], &mut seconds[i], offset);
    }
    Some(())
}

/// The UTC offset in seconds that `zone` has at each timestamp.
fn utc_offsets(timestamps: Vec<i64>, unit: TimeUnit, zone: &TimeZone) -> PolarsResult<Vec<i32>> {
    const WEEK: i32 = 7 * DAY_SECONDS;
    let second_of_week = |s: Series| -> PolarsResult<Vec<i32>> {
        let (day, hour, minute, second) = (s.weekday()?, s.hour()?, s.minute()?, s.second()?);
        Ok(day
            .into_no_null_iter()
            .zip(hour.into_no_null_iter())
            .zip(minute.into_no_null_iter())
            .zip(second.into_no_null_iter())
            .map(|(((d, h), m), s)| {
                i32::from(d) * DAY_SECONDS + i32::from(h) * 3_600 + i32::from(m) * 60 + i32::from(s)
            })
            .collect())
    };
    let timestamps = Int64Chunked::from_vec("".into(), timestamps);
    let utc = timestamps.clone().into_datetime(unit, None).into_series();
    let local = timestamps
        .into_datetime(unit, Some(zone.clone()))
        .into_series();
    // An offset is less than a day, so half a week tells its sign.
    Ok(second_of_week(local)?
        .into_iter()
        .zip(second_of_week(utc)?)
        .map(|(local, utc)| (local - utc + WEEK / 2).rem_euclid(WEEK) - WEEK / 2)
        .collect())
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
        for day in [*ZONED_DAYS.start(), *ZONED_DAYS.end()] {
            let values = Int64Chunked::new("t".into(), &[day * 86_400_000]);
            let s = new_york(values, TimeUnit::Milliseconds);
            let local = local_datetime_date(&s).unwrap().unwrap().into_physical();
            // Midnight UTC is still the previous day in New York.
            assert_eq!(local.get(0).map(i64::from), Some(day - 1));
        }
        for day in [ZONED_DAYS.start() - 1, ZONED_DAYS.end() + 1] {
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

    #[test]
    fn convertible_accepts_every_value_that_chrono_can_represent() {
        let components = |s: &Series| {
            s.year().unwrap();
            s.week().unwrap();
            s.ordinal_day().unwrap();
        };
        let units = [
            (TimeUnit::Milliseconds, 86_400_000),
            (TimeUnit::Microseconds, 86_400_000_000),
        ];
        for (unit, per_day) in units {
            for zone in [
                None,
                Some("UTC"),
                Some("America/New_York"),
                Some("Asia/Tokyo"),
            ] {
                let days = match zone {
                    None | Some("UTC") => DAYS,
                    _ => ZONED_DAYS,
                };
                let column = |t: i64| {
                    let zone = zone.map(|z| TimeZone::opt_try_new(Some(z)).unwrap().unwrap());
                    let values = Int64Chunked::new("t".into(), &[t]);
                    values.into_datetime(unit, zone).into_series()
                };
                let (first, last) = (days.start() * per_day, (days.end() + 1) * per_day - 1);
                for t in [first, last] {
                    components(&convertible(&column(t)).unwrap());
                }
                for t in [first - 1, last + 1, i64::MIN, i64::MAX] {
                    let message = convertible(&column(t)).unwrap_err().to_string();
                    assert!(message.contains(&t.to_string()), "{message}");
                }
            }
        }
        let date = |day: i64| {
            let days = Int32Chunked::new("t".into(), &[day as i32]);
            days.into_date().into_series()
        };
        for day in [*DAYS.start(), *DAYS.end()] {
            components(&convertible(&date(day)).unwrap());
        }
        for day in [
            DAYS.start() - 1,
            DAYS.end() + 1,
            i32::MIN.into(),
            i32::MAX.into(),
        ] {
            assert!(convertible(&date(day)).is_err());
        }
    }
}
