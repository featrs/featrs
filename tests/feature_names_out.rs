//! `FeatureNamesOut` describes the exact schema `transform` emits.
//!
//! Every transformer in the crate is exercised through the same helper: fit,
//! call `feature_names_out` with the input column names, then compare the
//! prediction with the real `transform` output. A transformer whose plan drifts
//! from its transform fails here.

use featrs::pipeline::conditional_pipeline::ColumnPredicate;
use featrs::prelude::*;
use featrs::time_series::expanding::ExpandingFn;
use featrs::time_series::rolling::RollingFn;
use polars::prelude::*;

fn names(df: &DataFrame) -> Vec<String> {
    df.get_column_names()
        .iter()
        .map(|s| s.to_string())
        .collect()
}

fn f64_col(name: &str, vals: &[f64]) -> Column {
    Column::from(Series::new(name.into(), vals))
}

fn opt_f64_col(name: &str, vals: &[Option<f64>]) -> Column {
    Column::from(Series::new(name.into(), vals))
}

fn str_col(name: &str, vals: &[&str]) -> Column {
    Column::from(Series::new(name.into(), vals))
}

fn date_col(name: &str, vals: &[i32]) -> Column {
    Series::new(name.into(), vals)
        .cast(&DataType::Date)
        .unwrap()
        .into()
}

fn frame(height: usize, cols: Vec<Column>) -> DataFrame {
    DataFrame::new(height, cols).unwrap()
}

fn numeric_df() -> DataFrame {
    frame(
        6,
        vec![
            f64_col("a", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            f64_col("b", &[2.0, 1.0, 4.0, 3.0, 6.0, 5.0]),
            f64_col("c", &[1.0, 3.0, 2.0, 5.0, 4.0, 6.0]),
        ],
    )
}

fn categorical_df() -> DataFrame {
    frame(
        4,
        vec![
            f64_col("num", &[1.0, 2.0, 3.0, 4.0]),
            str_col("cat", &["red", "blue", "red", "green"]),
        ],
    )
}

fn string_df() -> DataFrame {
    frame(
        4,
        vec![
            str_col("cat", &["red", "blue", "red", "green"]),
            str_col("kind", &["x", "y", "x", "y"]),
        ],
    )
}

fn date_df() -> DataFrame {
    frame(
        4,
        vec![
            date_col("date", &[19_723, 19_724, 19_725, 19_726]),
            f64_col("num", &[1.0, 2.0, 3.0, 4.0]),
        ],
    )
}

fn text_df() -> DataFrame {
    frame(
        3,
        vec![str_col(
            "text",
            &["the cat sat", "the dog sat", "a cat ran"],
        )],
    )
}

fn y_regression() -> DataFrame {
    frame(6, vec![f64_col("y", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])])
}

fn y_binary() -> DataFrame {
    frame(4, vec![f64_col("y", &[0.0, 1.0, 0.0, 1.0])])
}

fn assert_names_match<T>(mut t: T, df: DataFrame)
where
    T: Fit<DataFrame, Output = ()> + Transform<DataFrame, Output = DataFrame> + FeatureNamesOut,
{
    t.fit(df.clone()).expect("fit should succeed");
    let predicted = t
        .feature_names_out(&names(&df))
        .expect("feature_names_out should succeed");
    let output = t.transform(df).expect("transform should succeed");
    assert_eq!(predicted, names(&output));
}

fn assert_names_match_supervised<T>(mut t: T, df: DataFrame, y: DataFrame)
where
    T: FitSupervised<DataFrame, DataFrame>
        + Transform<DataFrame, Output = DataFrame>
        + FeatureNamesOut,
{
    t.fit(df.clone(), y).expect("fit should succeed");
    let predicted = t
        .feature_names_out(&names(&df))
        .expect("feature_names_out should succeed");
    let output = t.transform(df).expect("transform should succeed");
    assert_eq!(predicted, names(&output));
}

#[test]
fn scalers_and_elementwise_transforms_match() {
    assert_names_match(StandardScaler::new(), numeric_df());
    assert_names_match(MinMaxScaler::new(), numeric_df());
    assert_names_match(RobustScaler::new(), numeric_df());
    assert_names_match(MaxAbsScaler::new(), numeric_df());
    assert_names_match(Binarizer::new(0.5), numeric_df());
    assert_names_match(Normalizer::l2(), numeric_df());
    assert_names_match(PowerTransformer::new(), numeric_df());
    assert_names_match(QuantileTransformer::new(), numeric_df());
    assert_names_match(OutlierClipper::new(), numeric_df());
    assert_names_match(Winsorizer::new(), numeric_df());
    assert_names_match(
        SimpleImputer::mean(),
        frame(
            4,
            vec![
                opt_f64_col("a", &[Some(1.0), None, Some(3.0), Some(4.0)]),
                opt_f64_col("b", &[Some(2.0), Some(3.0), None, Some(5.0)]),
            ],
        ),
    );
    assert_names_match(LogTransformer::new(), numeric_df());
    assert_names_match(
        StringCleaner::new().columns(&["cat"]).trim(),
        categorical_df(),
    );
    assert_names_match(
        RareCategoryGrouper::new()
            .columns(&["cat"])
            .threshold(Threshold::MinCount(1)),
        categorical_df(),
    );
}

#[test]
fn encoders_match() {
    assert_names_match(OneHotEncoder::new(), string_df());
    assert_names_match(
        LabelEncoder::new(),
        frame(4, vec![str_col("cat", &["b", "a", "c", "a"])]),
    );
    assert_names_match(OrdinalEncoder::new(), string_df());
    assert_names_match(CountEncoder::new(), categorical_df());
    assert_names_match(FrequencyEncoder::new(), categorical_df());
    assert_names_match(BinaryEncoder::new(), categorical_df());
    assert_names_match(FeatureHasher::new(&["cat"], 4), categorical_df());
    assert_names_match(HolidayEncoder::new(), date_df());

    assert_names_match_supervised(LeaveOneOutEncoder::new(), categorical_df(), y_binary());
    assert_names_match_supervised(TargetEncoder::new(), categorical_df(), y_binary());
}

#[test]
fn feature_generators_match() {
    assert_names_match(InteractionFeatures::new(), numeric_df());
    assert_names_match(RatioFeatures::new(), numeric_df());
    assert_names_match(
        PolynomialFeatures::new(2).unwrap().include_bias(true),
        frame(
            4,
            vec![
                str_col("label", &["w", "x", "y", "z"]),
                f64_col("a", &[1.0, 2.0, 3.0, 4.0]),
                f64_col("b", &[2.0, 3.0, 4.0, 5.0]),
                str_col("id", &["4", "3", "2", "1"]),
            ],
        ),
    );
    assert_names_match(KBinsDiscretizer::new().n_bins(2), numeric_df());
    assert_names_match(
        KBinsDiscretizer::new()
            .n_bins(2)
            .encode(EncodeMode::OneHotDropFirst),
        numeric_df(),
    );
    assert_names_match(
        MissingIndicator::new(&["a"]),
        frame(
            4,
            vec![
                opt_f64_col("a", &[Some(1.0), None, Some(3.0), None]),
                f64_col("b", &[1.0, 2.0, 3.0, 4.0]),
            ],
        ),
    );
    assert_names_match(DatetimeFeatures::new(), date_df());
    assert_names_match(TimeSince::new(), date_df());
    assert_names_match(Lagger::new(&["a"], &[1, 2]), numeric_df());
    assert_names_match(
        RollingAggregator::new(&["a"], 2, RollingFn::Mean),
        numeric_df(),
    );
    assert_names_match(
        ExpandingAggregator::new(&["a"], ExpandingFn::Mean),
        numeric_df(),
    );
    assert_names_match(
        ExponentiallyWeightedMovingAverage::new(&["a"], EWMASmoothing::Alpha(0.5)),
        numeric_df(),
    );
    assert_names_match(Difference::diff(&["a"], 1), numeric_df());
    assert_names_match(CyclicalEncoder::new(&["a"], 24), numeric_df());
}

#[test]
fn time_series_collisions_report_the_rejecting_phase() {
    fn check(mut t: impl DataFrameTransformer, who: &str, generated: &str) {
        let input = frame(
            2,
            vec![f64_col(generated, &[3.0, 4.0]), f64_col("a", &[1.0, 2.0])],
        );
        let check_error = |error: Error, phase: &str| {
            let Error::InvalidInput(message) = error else {
                panic!("unexpected error: {error:?}");
            };
            assert_eq!(
                message,
                format!(
                    "{who}.{phase}: generated column '{generated}' collides with an existing column. \
                     Rename the input column or remove the repeated configured column."
                )
            );
        };

        check_error(t.fit(input.clone()).unwrap_err(), "fit");
        t.fit(numeric_df()).unwrap();
        check_error(
            t.feature_names_out(&names(&input)).unwrap_err(),
            "feature_names_out",
        );
        check_error(t.transform(input).unwrap_err(), "transform");
    }

    check(CyclicalEncoder::new(&["a"], 24), "CyclicalEncoder", "a_cos");
    check(Difference::diff(&["a"], 1), "Difference", "a_diff_1");
    check(
        ExpandingAggregator::new(&["a"], ExpandingFn::Mean),
        "ExpandingAggregator",
        "a_expanding_mean",
    );
    // The second period's name is the one already in the input.
    check(Lagger::new(&["a"], &[1, 2]), "Lagger", "a_lag_2");
    check(
        RollingAggregator::new(&["a"], 2, RollingFn::Mean),
        "RollingAggregator",
        "a_mean_2",
    );
}

/// A repeated configured column generates the same name twice, so `fit`
/// rejects it and leaves the transformer unfitted for later phases.
#[test]
fn time_series_repeated_configured_columns_are_rejected_at_fit() {
    fn check(mut t: impl DataFrameTransformer, who: &str, generated: &str) {
        let Error::InvalidInput(message) = t.fit(numeric_df()).unwrap_err() else {
            panic!("expected InvalidInput");
        };
        assert_eq!(
            message,
            format!(
                "{who}.fit: generated column '{generated}' collides with an existing column. \
                 Rename the input column or remove the repeated configured column."
            )
        );
        assert!(matches!(
            t.feature_names_out(&names(&numeric_df())),
            Err(Error::NotFitted(_))
        ));
        assert!(matches!(
            t.transform(numeric_df()),
            Err(Error::NotFitted(_))
        ));
    }

    check(Lagger::new(&["a", "b", "a"], &[1]), "Lagger", "a_lag_1");
    check(
        RollingAggregator::new(&["a", "b", "a"], 2, RollingFn::Mean),
        "RollingAggregator",
        "a_mean_2",
    );
}

#[test]
fn time_series_plans_report_the_first_missing_configured_source() {
    fn check(mut t: impl DataFrameTransformer, who: &str) {
        t.fit(numeric_df()).unwrap();
        // Expanding checks every source before checking generated names.
        let input = ["a".to_owned(), "a_expanding_mean".to_owned()];
        let error = t.feature_names_out(&input).unwrap_err();
        let Error::InvalidInput(message) = error else {
            panic!("unexpected error: {error:?}");
        };
        assert_eq!(
            message,
            format!("{who}.feature_names_out: column 'c' not found in the input columns.")
        );
    }

    let columns = ["a", "c", "b"];
    check(CyclicalEncoder::new(&columns, 24), "CyclicalEncoder");
    check(Difference::diff(&columns, 1), "Difference");
    check(
        ExpandingAggregator::new(&columns, ExpandingFn::Mean),
        "ExpandingAggregator",
    );
    check(Lagger::new(&columns, &[1, 2]), "Lagger");
    check(
        RollingAggregator::new(&columns, 2, RollingFn::Mean),
        "RollingAggregator",
    );
}

#[test]
fn time_series_wide_plans_keep_input_and_generation_order() {
    let columns: Vec<_> = (0..512).map(|i| format!("x{i}")).collect();
    let input = frame(
        2,
        columns
            .iter()
            .map(|col| f64_col(col, &[1.0, 2.0]))
            .collect(),
    );
    let sources: Vec<_> = columns
        .iter()
        .rev()
        .step_by(2)
        .map(String::as_str)
        .collect();
    let check = |t: &mut dyn DataFrameTransformer, suffixes: &[&str]| {
        t.fit(input.clone()).unwrap();
        let mut expected = columns.clone();
        for source in &sources {
            for suffix in suffixes {
                expected.push(format!("{source}_{suffix}"));
            }
        }
        assert_eq!(t.feature_names_out(&columns).unwrap(), expected);
        assert_eq!(names(&t.transform(input.clone()).unwrap()), expected);
    };

    check(&mut CyclicalEncoder::new(&sources, 24), &["sin", "cos"]);
    check(&mut Difference::diff(&sources, 1), &["diff_1"]);
    check(&mut Difference::pct_change(&sources, 1), &["pct_1"]);
    check(
        &mut ExpandingAggregator::new(&sources, ExpandingFn::Mean),
        &["expanding_mean"],
    );
    check(&mut Lagger::new(&sources, &[1, 2]), &["lag_1", "lag_2"]);
    check(
        &mut RollingAggregator::new(&sources, 2, RollingFn::Mean),
        &["mean_2"],
    );
}

/// Lag and rolling plans index the growing schema, so a very wide schema is
/// planned in time linear in its width instead of rescanning the names for
/// every source and generated column.
#[test]
fn lag_and_rolling_plan_very_wide_schemas_in_order() {
    let columns: Vec<_> = (0..20_000).map(|i| format!("x{i}")).collect();
    let input = frame(1, columns.iter().map(|col| f64_col(col, &[1.0])).collect());
    let sources: Vec<_> = columns.iter().map(String::as_str).collect();
    let check = |t: &mut dyn DataFrameTransformer, suffixes: &[&str]| {
        t.fit(input.clone()).unwrap();
        let mut expected = columns.clone();
        for source in &sources {
            for suffix in suffixes {
                expected.push(format!("{source}_{suffix}"));
            }
        }
        assert_eq!(t.feature_names_out(&columns).unwrap(), expected);
    };

    check(&mut Lagger::new(&sources, &[1, 2]), &["lag_1", "lag_2"]);
    check(
        &mut RollingAggregator::new(&sources, 2, RollingFn::Mean),
        &["mean_2"],
    );
}

#[test]
fn polynomial_schema_rejects_passthrough_name_collisions() {
    let mut polynomial = PolynomialFeatures::new(2).unwrap().include_bias(true);
    polynomial.fit(numeric_df()).unwrap();

    for input in [
        ["a", "b", "c", "bias", "label"],
        ["a", "b", "c", "label", "label"],
    ] {
        let error = polynomial
            .feature_names_out(&input.map(str::to_owned))
            .unwrap_err();
        assert!(matches!(error, featrs::traits::Error::InvalidInput(_)));
    }
}

#[test]
fn text_vectorizers_match() {
    assert_names_match(CountVectorizer::new().column("text"), text_df());
    assert_names_match(TFIDFVectorizer::new().column("text"), text_df());
    assert_names_match(CharacterNGramVectorizer::new().column("text"), text_df());
}

#[test]
fn column_removers_match() {
    assert_names_match(
        ConstantColumnRemover::new(),
        frame(
            4,
            vec![
                f64_col("constant", &[1.0, 1.0, 1.0, 1.0]),
                f64_col("varying", &[1.0, 2.0, 3.0, 4.0]),
            ],
        ),
    );
    assert_names_match(
        DuplicateColumnRemover::new(),
        frame(
            4,
            vec![
                f64_col("a", &[1.0, 2.0, 3.0, 4.0]),
                f64_col("b", &[1.0, 2.0, 3.0, 4.0]),
                f64_col("c", &[4.0, 3.0, 2.0, 1.0]),
            ],
        ),
    );
}

#[test]
fn feature_selectors_match() {
    assert_names_match(VarianceThreshold::new(0.0), numeric_df());
    assert_names_match(CorrelationThreshold::new().threshold(0.9), numeric_df());
    assert_names_match_supervised(
        SelectKBest::new(1, Box::new(FRegression::new())),
        numeric_df(),
        y_regression(),
    );
    assert_names_match_supervised(
        SelectPercentile::new()
            .percentile(50.0)
            .score_func(Box::new(FRegression::new())),
        numeric_df(),
        y_regression(),
    );
    assert_names_match_supervised(
        MutualInformationSelector::new()
            .k(1)
            .task(MITask::Regression),
        numeric_df(),
        y_regression(),
    );
}

#[test]
fn auto_transformers_match() {
    assert_names_match(AutoScaler::new(), numeric_df());
    assert_names_match(
        AutoImputer::new(),
        frame(
            4,
            vec![
                opt_f64_col("a", &[Some(1.0), None, Some(3.0), Some(4.0)]),
                opt_f64_col("b", &[Some(2.0), Some(3.0), None, Some(5.0)]),
            ],
        ),
    );
    assert_names_match(
        AutoTypeDetector::new().cat_threshold(3).hash_buckets(4),
        frame(
            4,
            vec![
                f64_col("num", &[1.0, 2.0, 3.0, 4.0]),
                str_col("cat", &["a", "b", "a", "b"]),
                str_col("high", &["w", "x", "y", "z"]),
            ],
        ),
    );
}

#[test]
fn pipelines_match() {
    let pipeline = Pipeline::new(vec![
        ("scale".into(), Box::new(StandardScaler::new())),
        ("lag".into(), Box::new(Lagger::new(&["a"], &[1]))),
    ])
    .unwrap();
    assert_names_match(pipeline, numeric_df());

    let column_transformer = ColumnTransformer::new(
        vec![(
            "scale".into(),
            Box::new(StandardScaler::new()),
            vec!["a".into(), "b".into()],
        )],
        Remainder::Passthrough,
    );
    assert_names_match(column_transformer, numeric_df());

    let union = FeatureUnion::new(vec![
        ("scale".into(), Box::new(StandardScaler::new())),
        (
            "count".into(),
            Box::new(CountVectorizer::new().column("text")),
        ),
    ])
    .unwrap();
    assert_names_match(
        union,
        frame(
            3,
            vec![
                f64_col("num", &[1.0, 2.0, 3.0]),
                str_col("text", &["the cat sat", "the dog sat", "a cat ran"]),
            ],
        ),
    );

    let conditional = ConditionalPipeline::new()
        .rule(ColumnPredicate::IsFloat64, Box::new(StandardScaler::new()))
        .rule(ColumnPredicate::IsString, Box::new(OneHotEncoder::new()));
    assert_names_match(conditional, categorical_df());

    let cached = CachedPipeline::new(
        Pipeline::new(vec![("scale".into(), Box::new(StandardScaler::new()))]).unwrap(),
    );
    assert_names_match(cached, numeric_df());
}

#[test]
fn unfitted_transformers_report_not_fitted() {
    let input = vec!["a".to_string()];
    assert!(matches!(
        StandardScaler::new().feature_names_out(&input),
        Err(Error::NotFitted(_))
    ));
    assert!(matches!(
        OneHotEncoder::new().feature_names_out(&input),
        Err(Error::NotFitted(_))
    ));
    assert!(matches!(
        VarianceThreshold::new(0.0).feature_names_out(&input),
        Err(Error::NotFitted(_))
    ));
    assert!(matches!(
        Pipeline::new(vec![("scale".into(), Box::new(StandardScaler::new()))])
            .unwrap()
            .feature_names_out(&input),
        Err(Error::NotFitted(_))
    ));
}

#[test]
fn pipeline_threads_names_through_every_step() {
    let df = numeric_df();
    let mut pipeline = Pipeline::new(vec![
        ("poly".into(), Box::new(PolynomialFeatures::new(2).unwrap())),
        ("lag".into(), Box::new(Lagger::new(&["a"], &[1]))),
    ])
    .unwrap();
    pipeline.fit(df.clone()).unwrap();
    let predicted = pipeline.feature_names_out(&names(&df)).unwrap();
    let output = pipeline.transform(df).unwrap();
    assert_eq!(predicted, names(&output));
}

#[test]
fn pipeline_rejects_zero_column_output_in_schema_plan() {
    let df = frame(2, vec![str_col("text", &["", ""])]);
    let mut pipeline = Pipeline::new(vec![(
        "tokens".into(),
        Box::new(CountVectorizer::new().column("text")),
    )])
    .unwrap();
    pipeline.fit(df.clone()).unwrap();

    let planned = pipeline.feature_names_out(&names(&df));
    let transformed = pipeline.transform(df).map(|out| names(&out));
    for (phase, result) in [("transform", transformed), ("feature_names_out", planned)] {
        let Err(Error::InvalidInput(message)) = &result else {
            panic!("{phase}: expected a zero-column error, got {result:?}");
        };
        assert!(message.contains("step 0 ('tokens')"), "{message}");
        assert!(message.contains("0 columns"), "{message}");
    }
}

#[test]
fn pipeline_plan_preserves_nonempty_vectorizer_output_order() {
    let df = text_df();
    let mut pipeline = Pipeline::new(vec![(
        "tokens".into(),
        Box::new(CountVectorizer::new().column("text")),
    )])
    .unwrap();
    pipeline.fit(df.clone()).unwrap();

    let planned = pipeline.feature_names_out(&names(&df)).unwrap();
    let actual = names(&pipeline.transform(df).unwrap());
    assert!(actual.len() > 1);
    assert_eq!(planned, actual);
}

#[test]
fn column_transformer_names_include_the_passthrough_remainder() {
    let df = numeric_df();
    let mut ct = ColumnTransformer::new(
        vec![(
            "scale".into(),
            Box::new(StandardScaler::new()),
            vec!["b".into()],
        )],
        Remainder::Passthrough,
    );
    ct.fit(df.clone()).unwrap();
    let predicted = ct.feature_names_out(&names(&df)).unwrap();
    assert_eq!(predicted, vec!["b", "a", "c"]);
    let output = ct.transform(df).unwrap();
    assert_eq!(predicted, names(&output));
}

#[test]
fn missing_fitted_columns_are_invalid_input() {
    let mut scaler = StandardScaler::new();
    scaler.fit(numeric_df()).unwrap();
    let err = scaler.feature_names_out(&["a".to_string()]).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)));

    let mut vt = VarianceThreshold::new(0.0);
    vt.fit(numeric_df()).unwrap();
    let err = vt.feature_names_out(&["nope".to_string()]).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)));

    let mut lagger = Lagger::new(&["a"], &[1]);
    lagger.fit(numeric_df()).unwrap();
    let err = lagger.feature_names_out(&["b".to_string()]).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)));

    let mut target = TargetEncoder::new();
    target.fit(categorical_df(), y_binary()).unwrap();
    let err = target.feature_names_out(&["num".to_string()]).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)));
}

#[test]
fn reordered_input_columns_are_invalid_input() {
    let mut union = FeatureUnion::new(vec![(
        "scale".into(),
        Box::new(StandardScaler::new()) as Box<dyn DataFrameTransformer>,
    )])
    .unwrap();
    union
        .fit(frame(
            3,
            vec![
                f64_col("a", &[1.0, 2.0, 3.0]),
                f64_col("b", &[4.0, 5.0, 6.0]),
            ],
        ))
        .unwrap();

    let reordered = frame(
        3,
        vec![
            f64_col("b", &[4.0, 5.0, 6.0]),
            f64_col("a", &[1.0, 2.0, 3.0]),
        ],
    );
    let result = union.transform(reordered);
    assert!(
        matches!(result, Err(Error::InvalidInput(_))),
        "reordered transform input must be rejected as InvalidInput, got {:?}",
        result.as_ref().map(names)
    );

    let err = union
        .feature_names_out(&["b".to_string(), "a".to_string()])
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput(_)),
        "reordered feature_names_out input must be rejected as InvalidInput, got {err:?}"
    );
}

#[test]
fn generated_name_collisions_are_invalid_input() {
    let mut dt = DatetimeFeatures::new();
    dt.fit(date_df()).unwrap();
    let colliding = vec!["date".to_string(), "date_year".to_string()];
    let err = dt.feature_names_out(&colliding).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)));

    let frame_df = frame(
        4,
        vec![
            opt_f64_col("a", &[Some(1.0), None, Some(3.0), None]),
            f64_col("b", &[1.0, 2.0, 3.0, 4.0]),
        ],
    );
    let mut mi = MissingIndicator::new(&["a"]);
    mi.fit(frame_df).unwrap();
    let colliding = vec!["a".to_string(), "b".to_string(), "a_missing".to_string()];
    let err = mi.feature_names_out(&colliding).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)));

    // The same colliding frames are rejected by `transform`.
    let colliding_df = frame(
        4,
        vec![
            date_col("date", &[19_723, 19_724, 19_725, 19_726]),
            f64_col("date_year", &[2024.0, 2024.0, 2024.0, 2024.0]),
        ],
    );
    let mut dt = DatetimeFeatures::new();
    dt.fit(date_df()).unwrap();
    assert!(matches!(
        dt.transform(colliding_df),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn leave_one_out_rejects_a_different_column_set() {
    let mut enc = LeaveOneOutEncoder::new();
    enc.fit(categorical_df(), y_binary()).unwrap();
    let err = enc
        .feature_names_out(&["cat".to_string(), "extra".to_string()])
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)));
    let err = enc.feature_names_out(&["cat".to_string()]).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)));
}

#[test]
fn binary_encoder_rejects_missing_fitted_columns() {
    let mut enc = BinaryEncoder::new();
    enc.fit(string_df()).unwrap();
    let ok = enc.feature_names_out(&names(&string_df())).unwrap();
    assert!(
        ok.iter()
            .all(|n| n.contains("_bit_") || n == "cat" || n == "kind")
    );
    let err = enc.feature_names_out(&["cat".to_string()]).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)));
}

/// A test-only transformer whose schema prediction always fails, so the
/// composition layers' error handling can be checked.
struct AlwaysInvalid;

impl Fit<DataFrame> for AlwaysInvalid {
    type Output = ();

    fn fit(&mut self, _x: DataFrame) -> Result<()> {
        Ok(())
    }
}

impl Transform<DataFrame> for AlwaysInvalid {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        Ok(x)
    }
}

impl FeatureNamesOut for AlwaysInvalid {
    fn feature_names_out(&self, _input_columns: &[String]) -> Result<Vec<String>> {
        Err(Error::InvalidInput("boom".into()))
    }
}

#[test]
fn column_transformer_preserves_child_error_variants() {
    let df = numeric_df();
    let mut ct = ColumnTransformer::new(
        vec![(
            "bad".into(),
            Box::new(AlwaysInvalid) as Box<dyn DataFrameTransformer>,
            vec!["a".into()],
        )],
        Remainder::Drop,
    );
    ct.fit(df.clone()).unwrap();
    let err = ct.feature_names_out(&names(&df)).unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput(_)),
        "expected the child's InvalidInput to survive, got: {err:?}"
    );
}

#[test]
fn conditional_pipeline_rejects_missing_routed_columns() {
    let mut cp = ConditionalPipeline::new()
        .rule(ColumnPredicate::IsFloat64, Box::new(StandardScaler::new()))
        .rule(ColumnPredicate::IsString, Box::new(OneHotEncoder::new()));
    cp.fit(categorical_df()).unwrap();
    let err = cp.feature_names_out(&["num".to_string()]).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)));
}
