use polars::prelude::*;
use proptest::prelude::*;

pub(crate) fn any_dataframe(
    cols: impl Strategy<Value = usize>,
    rows: impl Strategy<Value = usize>,
) -> impl Strategy<Value = DataFrame> {
    (cols, rows).prop_flat_map(|(cols, rows)| {
        proptest::collection::vec(
            proptest::collection::vec(
                proptest::option::weighted(
                    0.9,
                    prop_oneof![9 => -100.0f64..100.0, 1 => Just(f64::NAN)],
                ),
                rows,
            ),
            cols,
        )
        .prop_map(move |values| {
            let columns = values
                .into_iter()
                .enumerate()
                .map(|(i, values)| Column::from(Series::new(format!("x{i}").into(), values)))
                .collect();
            DataFrame::new(rows, columns).unwrap()
        })
    })
}
