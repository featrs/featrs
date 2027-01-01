use polars::prelude::*;

#[test]
fn test_end_to_end_feature_selection() {
    use featrs::traits::{Fit, FitSupervised, Transform};

    let a = Column::from(Series::new("const".into(), &[1.0f64, 1.0, 1.0, 1.0, 1.0]));
    let b = Column::from(Series::new(
        "signal".into(),
        &[0.0f64, 1.0, 2.0, 10.0, 11.0],
    ));
    let t = Column::from(Series::new("target".into(), &[0.0f64, 0.0, 0.0, 1.0, 1.0]));
    let df = DataFrame::new(5, vec![a, b, t.clone()]).unwrap();
    let features = df.select(["const", "signal"]).unwrap();
    let target = DataFrame::new(5, vec![t]).unwrap();

    // VarianceThreshold
    let mut vt = featrs::feature_selection::VarianceThreshold::new(0.1);
    vt.fit(features.clone()).unwrap();
    let filtered = vt.transform(features.clone()).unwrap();
    assert_eq!(filtered.width(), 1);
    assert_eq!(filtered.get_column_names()[0].as_str(), "signal");

    // SelectKBest
    let mut skb = featrs::feature_selection::SelectKBest::new(
        1,
        Box::new(featrs::feature_selection::select_kbest::FClassif::new()),
    );
    skb.fit(features, target).unwrap();
    let selected = skb.transform(filtered).unwrap();
    assert_eq!(selected.width(), 1);
}

#[test]
fn test_end_to_end_count_encoder() {
    use featrs::traits::{Fit, Transform};

    let c = Column::from(Series::new(
        "color".into(),
        &["red", "blue", "red", "green"],
    ));
    let s = Column::from(Series::new("size".into(), &["S", "M", "L", "S"]));
    let df = DataFrame::new(4, vec![c, s]).unwrap();

    let mut ce = featrs::preprocessing::encoder::CountEncoder::new();
    ce.fit(df.clone()).unwrap();
    let counts = ce.transform(df).unwrap();
    assert_eq!(counts.width(), 2);
    // color: red x2, blue x1, green x1
    let color_counts: Vec<u32> = counts
        .column("color")
        .unwrap()
        .u32()
        .unwrap()
        .iter()
        .flatten()
        .collect();
    assert_eq!(color_counts, vec![2, 1, 2, 1]);
}

#[test]
fn failed_refit_clears_transformer_state() {
    use featrs::traits::{Fit, Transform};

    let numeric = DataFrame::new(
        3,
        vec![Column::from(Series::new("x".into(), &[1.0f64, 2.0, 3.0]))],
    )
    .unwrap();
    let empty = DataFrame::empty();

    let mut standard = featrs::preprocessing::scaler::StandardScaler::new();
    standard.fit(numeric.clone()).unwrap();
    assert!(standard.fit(empty.clone()).is_err());
    assert!(standard.transform(numeric.clone()).is_err());

    let mut minmax = featrs::preprocessing::scaler::MinMaxScaler::new();
    minmax.fit(numeric.clone()).unwrap();
    assert!(minmax.fit(empty.clone()).is_err());
    assert!(minmax.transform(numeric.clone()).is_err());

    let mut robust = featrs::preprocessing::scaler::RobustScaler::new();
    robust.fit(numeric.clone()).unwrap();
    assert!(robust.fit(empty.clone()).is_err());
    assert!(robust.transform(numeric.clone()).is_err());

    let mut normalizer = featrs::preprocessing::normalizer::Normalizer::l2();
    normalizer.fit(numeric.clone()).unwrap();
    assert!(normalizer.fit(empty.clone()).is_err());
    assert!(normalizer.transform(numeric.clone()).is_err());

    let mut quantile = featrs::preprocessing::quantile_transformer::QuantileTransformer::new();
    quantile.fit(numeric.clone()).unwrap();
    assert!(quantile.fit(empty.clone()).is_err());
    assert!(quantile.transform(numeric.clone()).is_err());

    let mut imputer = featrs::preprocessing::imputer::SimpleImputer::mean();
    imputer.fit(numeric.clone()).unwrap();
    assert!(imputer.fit(empty.clone()).is_err());
    assert!(imputer.transform(numeric.clone()).is_err());

    let mut power = featrs::preprocessing::power_transformer::PowerTransformer::new();
    power.fit(numeric.clone()).unwrap();
    assert!(power.fit(empty.clone()).is_err());
    assert!(power.transform(numeric.clone()).is_err());

    let mut interaction = featrs::preprocessing::interaction_features::InteractionFeatures::new();
    interaction.fit(numeric.clone()).unwrap();
    assert!(interaction.fit(empty.clone()).is_err());
    assert!(interaction.transform(numeric).is_err());

    let strings = DataFrame::new(
        3,
        vec![Column::from(Series::new("token".into(), &["a", "b", "c"]))],
    )
    .unwrap();
    let mut hasher = featrs::preprocessing::feature_hasher::FeatureHasher::new(&["token"], 8);
    hasher.fit(strings.clone()).unwrap();
    assert!(hasher.fit(empty).is_err());
    assert!(hasher.transform(strings).is_err());
}

/// End-to-end test: AutoPipeline infers a plan, exposes it, and applies it.
#[test]
fn test_end_to_end_auto_pipeline() {
    use featrs::prelude::*;
    use featrs::traits::{Fit, Transform};

    let df = DataFrame::new(
        6,
        vec![
            Column::from(Series::new(
                "age".into(),
                &[
                    Some(31.0f64),
                    None,
                    Some(45.0),
                    Some(52.0),
                    Some(23.0),
                    Some(38.0),
                ],
            )),
            Column::from(Series::new(
                "city".into(),
                &["pune", "delhi", "pune", "mumbai", "delhi", "mumbai"],
            )),
            Column::from(Series::new("churned".into(), &[0i32, 1, 0, 1, 0, 1])),
        ],
    )
    .unwrap();

    let mut auto = AutoPipeline::new(
        AutoPipelineConfig::default()
            .target("churned")
            .imputer(AutoImputerConfig::default())
            .scaler(AutoScalerConfig::default())
            .cat_threshold(10),
    );
    auto.fit(df.clone()).unwrap();
    assert!(auto.is_fitted());
    let step_names: Vec<&str> = auto
        .prepared_pipeline()
        .unwrap()
        .steps()
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();
    assert_eq!(step_names, vec!["validate_schema", "column_transformers"]);

    let features = auto.transform(df.clone()).unwrap();
    let prepared_features = auto.prepared_pipeline().unwrap().transform(df).unwrap();
    assert!(prepared_features.equals_missing(&features));
    let names: Vec<String> = features
        .get_column_names()
        .iter()
        .map(|name| name.to_string())
        .collect();
    assert_eq!(features.height(), 6);
    assert_eq!(features.column("age").unwrap().null_count(), 0);
    assert!(!names.contains(&"churned".to_string()));
    for expected in ["city_delhi", "city_mumbai", "city_pune"] {
        assert!(names.contains(&expected.to_string()), "missing {expected}");
    }
}

/// The prelude glob alone is enough to configure the transformers whose
/// constructors or builders take a configuration enum.
mod prelude_configuration_enums {
    use featrs::prelude::*;

    #[test]
    fn test_prelude_exports_configuration_enums() {
        let _rolling = RollingAggregator::new(&["x"], 3, RollingFn::Mean);
        let _expanding = ExpandingAggregator::new(&["x"], ExpandingFn::Sum);
        let _selector = CorrelationThreshold::new().method(CorrelationMethod::Spearman);
        let _routing = ConditionalPipeline::new()
            .rule(ColumnPredicate::IsFloat64, Box::new(StandardScaler::new()));
    }
}
