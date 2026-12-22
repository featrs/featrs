use featrs::prelude::{
    AutoPipeline, AutoPipelineConfig, Error, Fit, FitSupervised, TargetEncoder, Transform,
};
use polars::prelude::*;

fn fit_and_transform(labels: [i64; 2]) -> featrs::prelude::Result<DataFrame> {
    let [a, b] = labels;
    let train = df!("city" => ["a", "a", "b", "b"], "target" => [a, a, b, b]).unwrap();
    let mut pipeline =
        AutoPipeline::new(AutoPipelineConfig::new().target("target").cat_threshold(2));
    pipeline.fit(train)?;
    pipeline.transform(df!("city" => ["a", "b"]).unwrap())
}

/// The encoding before the fix: the target cast to Float64 and passed to
/// `TargetEncoder` as it is.
fn float_target_encoding(labels: [i64; 2]) -> Vec<Option<f64>> {
    let [a, b] = labels.map(|label| label as f64);
    let mut encoder = TargetEncoder::new();
    encoder
        .fit(
            df!("city" => ["a", "a", "b", "b"]).unwrap(),
            df!("target" => [a, a, b, b]).unwrap(),
        )
        .unwrap();
    let encoded = encoder
        .transform(df!("city" => ["a", "b"]).unwrap())
        .unwrap();
    city_values(&encoded)
}

fn city_values(frame: &DataFrame) -> Vec<Option<f64>> {
    let values = frame.column("city").unwrap().f64().unwrap();
    (0..values.len()).map(|row| values.get(row)).collect()
}

#[test]
fn leaves_distinguishable_binary_targets_unchanged() {
    for labels in [[0, 1], [1_i64 << 53, (1_i64 << 53) + 2]] {
        let values = city_values(&fit_and_transform(labels).unwrap());
        assert_eq!(values, float_target_encoding(labels), "{labels:?}");
        assert_ne!(values[0], values[1], "{labels:?}");
    }
}

#[test]
fn rejects_binary_targets_that_become_one_class() {
    for labels in [
        [1_i64 << 53, (1_i64 << 53) + 1],
        [-(1_i64 << 53), -(1_i64 << 53) - 1],
    ] {
        let err = fit_and_transform(labels).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        assert!(err.to_string().contains("distinct target classes"), "{err}");
    }
}
