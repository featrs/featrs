//! Changing the null policy after `fit` invalidates the fitted plan (#299).

use featrs::prelude::*;
use polars::prelude::*;

#[test]
fn test_ignore_nulls_after_fit_requires_refit() {
    let df = DataFrame::new(
        3,
        vec![
            Column::from(Series::new("a".into(), &[Some(1.0_f64), None, Some(1.0)])),
            Column::from(Series::new(
                "b".into(),
                &[Some(2.0_f64), Some(3.0), Some(4.0)],
            )),
        ],
    )
    .unwrap();
    let mut remover = ConstantColumnRemover::new();
    remover.fit(df.clone()).unwrap();
    let remover = remover.ignore_nulls(false);
    assert!(matches!(remover.transform(df), Err(Error::NotFitted(_))));
}
