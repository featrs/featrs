use featrs::prelude::{Fit, QuantileTransformer, Transform};
use polars::prelude::*;

#[test]
fn zero_ranks() {
    for z in [0.0_f64, -0.0] {
        let col = Column::from(Series::new("x".into(), &[-1.0_f64, z, 0.0, 1.0]));
        let df = DataFrame::new(4, vec![col]).unwrap();
        let mut q = QuantileTransformer::new().n_quantiles(4);
        q.fit(df.clone()).unwrap();
        let out = q.transform(df).unwrap();
        let ranks = out.column("x").unwrap().f64().unwrap();
        assert_eq!(ranks.get(1), ranks.get(2));
    }
}