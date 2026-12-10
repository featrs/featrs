//! Changing the null policy after `fit` invalidates the fitted plan (#299).

use featrs::prelude::*;
use polars::prelude::*;

#[test]
fn test_consider_nulls_after_fit_requires_refit() {
    // Column `a` has a null where `b` has a value, so they are duplicates only
    // when nulls are considered permissively.
    let df = DataFrame::new(
        3,
        vec![
            Column::from(Series::new("a".into(), &[Some(1.0_f64), None, Some(3.0)])),
            Column::from(Series::new(
                "b".into(),
                &[Some(1.0_f64), Some(5.0), Some(3.0)],
            )),
        ],
    )
    .unwrap();
    let mut remover = DuplicateColumnRemover::new();
    remover.fit(df.clone()).unwrap();
    let remover = remover.consider_nulls(true);
    assert!(matches!(remover.transform(df), Err(Error::NotFitted(_))));
}
