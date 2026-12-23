//! Shared `proptest` strategies for generated `DataFrame` inputs.
//!
//! The unit-test property checks use [`any_dataframe`]. The numerical
//! edge-case harness in `tests/numerical_edge_cases.rs` includes this file with
//! `#[path]` and uses [`dataframe_from_values`] with the magnitude strategies
//! below, so both suites build frames the same way.

#![allow(dead_code)]

use polars::prelude::*;
use proptest::prelude::*;

/// Generate a frame of nullable `Float64` columns `x0`, `x1`, ... with values
/// in `[-100, 100)`, about one null and one `NaN` in ten cells.
pub(crate) fn any_dataframe(
    cols: impl Strategy<Value = usize>,
    rows: impl Strategy<Value = usize>,
) -> impl Strategy<Value = DataFrame> {
    dataframe_from_values(
        cols,
        rows,
        proptest::option::weighted(0.9, prop_oneof![9 => -100.0f64..100.0, 1 => Just(f64::NAN)]),
    )
}

/// Generate a frame of `Float64` columns `x0`, `x1`, ... whose cells come
/// from `cell`, where `None` is a null.
pub(crate) fn dataframe_from_values(
    cols: impl Strategy<Value = usize>,
    rows: impl Strategy<Value = usize>,
    cell: impl Strategy<Value = Option<f64>> + Clone,
) -> impl Strategy<Value = DataFrame> {
    (cols, rows).prop_flat_map(move |(cols, rows)| {
        proptest::collection::vec(proptest::collection::vec(cell.clone(), rows), cols).prop_map(
            move |values| {
                let columns = values
                    .into_iter()
                    .enumerate()
                    .map(|(i, values)| Column::from(Series::new(format!("x{i}").into(), values)))
                    .collect();
                DataFrame::new(rows, columns).unwrap()
            },
        )
    })
}

/// A finite value of magnitude about `10^exponent`, with either sign.
pub(crate) fn scaled(exponent: std::ops::Range<i32>) -> impl Strategy<Value = f64> + Clone {
    (-1.0f64..1.0, exponent).prop_map(|(mantissa, exponent)| mantissa * 10f64.powi(exponent))
}

/// Finite values near 1e-300, the magnitude at which an absolute epsilon
/// guard collapses genuine spread to zero.
pub(crate) fn tiny_value() -> impl Strategy<Value = Option<f64>> + Clone {
    scaled(-305..-295).prop_map(Some)
}

/// Finite values near 1e300, the magnitude at which squares and sums
/// overflow to infinity.
pub(crate) fn huge_value() -> impl Strategy<Value = Option<f64>> + Clone {
    scaled(295..305).prop_map(Some)
}

/// Finite values that differ from a common base by a few ulps, so the
/// column's spread is real but far below any absolute epsilon.
pub(crate) fn near_constant_value() -> impl Strategy<Value = Option<f64>> + Clone {
    (0i64..4).prop_map(|ulps| Some(1.0 + ulps as f64 * f64::EPSILON))
}

/// Finite values of any magnitude from subnormal to ~1e308, with either
/// sign, so one column can mix values whose ratio or product overflows.
pub(crate) fn any_finite_value() -> impl Strategy<Value = Option<f64>> + Clone {
    scaled(-320..309).prop_map(Some)
}

/// Any value an `f64` column can hold: finite values of any magnitude,
/// `NaN`, `±Inf`, `±0`, subnormals and nulls.
pub(crate) fn wild_value() -> impl Strategy<Value = Option<f64>> + Clone {
    proptest::option::weighted(
        0.85,
        prop_oneof![
            4 => scaled(-320..309),
            1 => Just(f64::NAN),
            1 => Just(f64::INFINITY),
            1 => Just(f64::NEG_INFINITY),
            1 => Just(0.0),
            1 => Just(-0.0),
            1 => Just(f64::MIN_POSITIVE / 4.0),
            1 => Just(f64::MAX),
            1 => Just(f64::MIN),
        ],
    )
}
