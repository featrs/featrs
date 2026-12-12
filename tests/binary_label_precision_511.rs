use featrs::prelude::{AutoPipeline, AutoPipelineConfig, Fit, Transform};
use polars::prelude::*;

fn fit_and_transform(labels: [i64; 2]) -> featrs::prelude::Result<DataFrame> {
    let [a, b] = labels;
    let train = df!("city" => ["a", "a", "b", "b"], "target" => [a, a, b, b]).unwrap();
    let mut pipeline =
        AutoPipeline::new(AutoPipelineConfig::new().target("target").cat_threshold(2));
    pipeline.fit(train)?;
    pipeline.transform(df!("city" => ["a", "b"]).unwrap())
}

#[test]
fn leaves_distinguishable_binary_targets_unchanged() {
    for labels in [[0, 1], [1_i64 << 53, (1_i64 << 53) + 2]] {
        let result = fit_and_transform(labels).unwrap();
        let values = result.column("city").unwrap().f64().unwrap();
        assert_ne!(values.get(0), values.get(1));
    }
}
#[test]
fn rejects_binary_targets_that_become_one_class() {
    for labels in [
        [1_i64 << 53, (1_i64 << 53) + 1],
        [-(1_i64 << 53), -(1_i64 << 53) - 1],
    ] {
        let err = fit_and_transform(labels).unwrap_err();
        assert!(err.to_string().contains("distinct target classes"), "{err}");
    }
}
