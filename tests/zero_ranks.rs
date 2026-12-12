use featrs::prelude::{Fit, OutputDistribution, QuantileTransformer, Transform};
use polars::prelude::*;

#[test]
fn zero_ranks() {
    for distribution in [OutputDistribution::Uniform, OutputDistribution::Normal] {
        for zeros in [[-0.0_f64, 0.0], [0.0, -0.0]] {
            let col = Column::from(Series::new(
                "x".into(),
                &[-1.0_f64, zeros[0], zeros[1], 1.0],
            ));
            let df = DataFrame::new(4, vec![col]).unwrap();
            let mut q = QuantileTransformer::new()
                .n_quantiles(4)
                .output_distribution(distribution);
            q.fit(df.clone()).unwrap();
            let out = q.transform(df).unwrap();
            let ranks = out.column("x").unwrap().f64().unwrap();

            assert_eq!(ranks.get(1), ranks.get(2));
            assert!(ranks.get(0) < ranks.get(1));
            assert!(ranks.get(2) < ranks.get(3));
        }
    }
}
