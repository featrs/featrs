//! Every serde-enabled transformer survives a serialize/deserialize round trip.
//!
//! Each transformer is checked through the same helpers: an unfitted instance
//! round-trips, still reports `NotFitted`, and fits to the same output as the
//! original; a fitted instance round-trips and its `transform` output and
//! `feature_names_out` match the original's exactly. Every value goes through
//! two MessagePack encodings: `rmp_serde::to_vec`, which writes structs as
//! positional arrays (not self-describing, so a field whose serialized form
//! does not match its deserialized form fails), and `rmp_serde::to_vec_named`,
//! the format the Python bindings pickle with.

use featrs::prelude::*;
use polars::prelude::*;
use serde::Serialize;
use serde::de::DeserializeOwned;

fn roundtrip<T: Serialize + DeserializeOwned>(value: &T) -> T {
    let named = rmp_serde::to_vec_named(value).expect("serialize (named) should succeed");
    let _: T = rmp_serde::from_slice(&named).expect("deserialize (named) should succeed");
    let bytes = rmp_serde::to_vec(value).expect("serialize should succeed");
    rmp_serde::from_slice(&bytes).expect("deserialize should succeed")
}

fn restore_all<T: DeserializeOwned>(state: &impl Serialize) -> [T; 3] {
    [
        serde_json::from_value(serde_json::to_value(state).unwrap()).unwrap(),
        rmp_serde::from_slice(&rmp_serde::to_vec_named(state).unwrap()).unwrap(),
        rmp_serde::from_slice(&rmp_serde::to_vec(state).unwrap()).unwrap(),
    ]
}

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

fn opt_str_col(name: &str, vals: &[Option<&str>]) -> Column {
    Column::from(Series::new(name.into(), vals))
}

fn date_col(name: &str, vals: &[i32]) -> Column {
    Series::new(name.into(), vals)
        .cast(&DataType::Date)
        .unwrap()
        .into()
}

fn datetime_col(name: &str, vals: &[i64]) -> Column {
    Series::new(name.into(), vals)
        .cast(&DataType::Datetime(
            polars::prelude::TimeUnit::Milliseconds,
            None,
        ))
        .unwrap()
        .into()
}

fn frame(height: usize, cols: Vec<Column>) -> DataFrame {
    DataFrame::new(height, cols).unwrap()
}

fn numeric_df() -> DataFrame {
    frame(
        8,
        vec![
            f64_col("a", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 40.0]),
            f64_col("b", &[2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 8.0, 7.0]),
            f64_col("c", &[1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 0.5, 9.0]),
        ],
    )
}

fn missing_df() -> DataFrame {
    frame(
        5,
        vec![
            opt_f64_col("a", &[Some(1.0), None, Some(3.0), Some(4.0), Some(3.0)]),
            opt_f64_col("b", &[Some(2.0), Some(3.0), None, Some(5.0), None]),
        ],
    )
}

fn categorical_df() -> DataFrame {
    frame(
        6,
        vec![
            f64_col("num", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            str_col("cat", &["red", "blue", "red", "green", "red", "blue"]),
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
            // 2024-01-01 (a US holiday) through 2024-01-04.
            date_col("date", &[19_723, 19_724, 19_725, 19_726]),
            f64_col("num", &[1.0, 2.0, 3.0, 4.0]),
        ],
    )
}

fn datetime_df() -> DataFrame {
    frame(
        3,
        vec![datetime_col(
            "ts",
            &[1_700_000_000_000, 1_700_003_600_500, 1_700_090_000_250],
        )],
    )
}

fn text_df() -> DataFrame {
    frame(
        4,
        vec![str_col(
            "text",
            &["the cat sat", "the dog sat", "a cat ran", "The Dog ran far"],
        )],
    )
}

fn y_binary() -> DataFrame {
    frame(6, vec![f64_col("y", &[0.0, 1.0, 0.0, 1.0, 1.0, 0.0])])
}

fn y_numeric_classes() -> DataFrame {
    frame(
        8,
        vec![f64_col("y", &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])],
    )
}

fn y_regression() -> DataFrame {
    frame(
        8,
        vec![f64_col("y", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 39.0])],
    )
}

fn assert_frames_identical(expected: &DataFrame, actual: &DataFrame) {
    assert_eq!(expected.schema(), actual.schema(), "schemas differ");
    assert!(
        expected.equals_missing(actual),
        "frames differ:\n{expected}\n{actual}"
    );
}

/// Round-trip an unfitted and a fitted `t`, checking that each restored copy
/// behaves exactly like its original.
fn check<T>(t: T, df: DataFrame)
where
    T: Fit<DataFrame, Output = ()>
        + Transform<DataFrame, Output = DataFrame>
        + FeatureNamesOut
        + Serialize
        + DeserializeOwned,
{
    let input = names(&df);

    let mut unfitted = roundtrip(&t);
    assert!(
        matches!(unfitted.transform(df.clone()), Err(Error::NotFitted(_))),
        "a restored unfitted transformer must report NotFitted"
    );
    unfitted
        .fit(df.clone())
        .expect("restored unfitted fit should succeed");

    let mut fitted = t;
    fitted.fit(df.clone()).expect("fit should succeed");
    let expected = fitted.transform(df.clone()).expect("transform");

    // The restored parameters fit to the same result as the originals.
    assert_frames_identical(&expected, &unfitted.transform(df.clone()).unwrap());

    let restored = roundtrip(&fitted);
    assert_frames_identical(&expected, &restored.transform(df).unwrap());
    assert_eq!(
        fitted.feature_names_out(&input).unwrap(),
        restored.feature_names_out(&input).unwrap()
    );
}

/// [`check`] for a transformer fitted against a target.
fn check_supervised<T>(t: T, df: DataFrame, y: DataFrame)
where
    T: FitSupervised<DataFrame, DataFrame>
        + Transform<DataFrame, Output = DataFrame>
        + FeatureNamesOut
        + Serialize
        + DeserializeOwned,
{
    let input = names(&df);

    let mut unfitted = roundtrip(&t);
    assert!(
        matches!(unfitted.transform(df.clone()), Err(Error::NotFitted(_))),
        "a restored unfitted transformer must report NotFitted"
    );
    unfitted
        .fit(df.clone(), y.clone())
        .expect("restored unfitted fit should succeed");

    let mut fitted = t;
    fitted.fit(df.clone(), y).expect("fit should succeed");
    let expected = fitted.transform(df.clone()).expect("transform");

    assert_frames_identical(&expected, &unfitted.transform(df.clone()).unwrap());

    let restored = roundtrip(&fitted);
    assert_frames_identical(&expected, &restored.transform(df).unwrap());
    assert_eq!(
        fitted.feature_names_out(&input).unwrap(),
        restored.feature_names_out(&input).unwrap()
    );
}

#[test]
fn scalers_roundtrip() {
    check(StandardScaler::new(), numeric_df());
    check(
        StandardScaler::new().with_mean(false).with_std(true),
        numeric_df(),
    );
    check(MinMaxScaler::new().feature_range((-1.0, 2.0)), numeric_df());
    check(RobustScaler::new(), numeric_df());
    check(RobustScaler::new().with_centering(false), numeric_df());
    check(MaxAbsScaler::new(), numeric_df());
    check(Normalizer::l1(), numeric_df());
    check(Normalizer::l2(), numeric_df());
    check(Normalizer::max(), numeric_df());
}

#[test]
fn elementwise_transforms_roundtrip() {
    check(Binarizer::new(3.5), numeric_df());
    check(PowerTransformer::new(), numeric_df());
    check(
        PowerTransformer::new()
            .method(PowerMethod::BoxCox)
            .standardize(false),
        numeric_df(),
    );
    check(QuantileTransformer::new().n_quantiles(5), numeric_df());
    check(
        QuantileTransformer::new()
            .n_quantiles(5)
            .output_distribution(OutputDistribution::Normal),
        numeric_df(),
    );
    check(OutlierClipper::new(), numeric_df());
    check(
        OutlierClipper::new()
            .columns(&["a"])
            .method(ClipMethod::ZScore { k: 1.5 }),
        numeric_df(),
    );
    check(
        OutlierClipper::new().method(ClipMethod::MAD { k: 2.0 }),
        numeric_df(),
    );
    check(Winsorizer::new().quantiles(0.1, 0.9), numeric_df());
    check(LogTransformer::new(), numeric_df());
    check(
        LogTransformer::new()
            .columns(&["b"])
            .method(LogMethod::LogBase(3.0)),
        numeric_df(),
    );
    check(LogTransformer::new().method(LogMethod::Log1p), numeric_df());
}

#[test]
fn imputers_roundtrip() {
    check(SimpleImputer::mean(), missing_df());
    check(SimpleImputer::median(), missing_df());
    // A complete column with an infinite mean has no fill value to restore.
    let infinite = frame(
        2,
        vec![
            opt_f64_col("a", &[Some(1.0), None]),
            f64_col("b", &[1.0, f64::INFINITY]),
        ],
    );
    check(SimpleImputer::mean(), infinite.clone());
    let mut fitted = SimpleImputer::mean();
    fitted.fit(infinite).unwrap();
    let restored: SimpleImputer =
        serde_json::from_str(&serde_json::to_string(&fitted).unwrap()).unwrap();
    let missing = frame(1, vec![f64_col("a", &[1.0]), opt_f64_col("b", &[None])]);
    assert_eq!(
        restored.transform(missing.clone()).unwrap_err().to_string(),
        fitted.transform(missing).unwrap_err().to_string()
    );
    check(SimpleImputer::most_frequent(), missing_df());
    check(SimpleImputer::constant(-7.5), missing_df());
    check(MissingIndicator::new(&["a"]), missing_df());
    check(MissingIndicator::all(), missing_df());
}

#[test]
fn string_cleaner_budget_roundtrips_and_defaults_for_older_state() {
    #[derive(Serialize)]
    struct LegacyStringCleaner {
        fitted: bool,
        columns: Vec<String>,
        trim: bool,
        collapse_internal_ws: bool,
        case_style: CaseStyle,
        replacements: Vec<StringReplacement>,
    }

    let legacy = LegacyStringCleaner {
        fitted: true,
        columns: vec!["text".into()],
        trim: false,
        collapse_internal_ws: false,
        case_style: CaseStyle::Original,
        replacements: vec![StringReplacement {
            pattern: "(a)".into(),
            replacement: "$1$1".into(),
        }],
    };
    let df = frame(1, vec![str_col("text", &["aa"])]);
    for cleaner in restore_all::<StringCleaner>(&legacy) {
        assert_eq!(
            serde_json::to_value(&cleaner).unwrap()["max_replacement_work"],
            featrs::util::DEFAULT_MAX_REPLACEMENT_WORK
        );
        let out = cleaner.transform(df.clone()).unwrap();
        assert_eq!(
            out.column("text").unwrap().str().unwrap().get(0),
            Some("aaaa")
        );
    }

    let mut tight = StringCleaner::new()
        .columns(&["text"])
        .replace("(a)", "$1$1")
        .max_replacement_work(1);
    tight.fit(df.clone()).unwrap();
    for cleaner in restore_all::<StringCleaner>(&tight) {
        let err = cleaner.transform(df.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
        assert!(
            err.to_string()
                .contains("max_replacement_work budget of 1.")
        );
    }
}

#[test]
fn string_transforms_roundtrip() {
    let messy = frame(
        4,
        vec![
            opt_str_col(
                "text",
                &[
                    Some("  Hello   WORLD  "),
                    None,
                    Some("id-42\tand  id-7"),
                    Some("plain"),
                ],
            ),
            f64_col("num", &[1.0, 2.0, 3.0, 4.0]),
        ],
    );
    check(
        StringCleaner::new()
            .columns(&["text"])
            .trim()
            .collapse_internal_ws()
            .case_style(CaseStyle::Title)
            .replace(r"id-(\d+)", "<$1>")
            .replace(r"(?P<w>World)", "[$w]"),
        messy.clone(),
    );
    check(
        StringCleaner::new()
            .columns(&["text"])
            .case_style(CaseStyle::Camel),
        messy,
    );
    check(
        RareCategoryGrouper::new()
            .columns(&["cat"])
            .threshold(Threshold::MinCount(2))
            .other_label("rare"),
        categorical_df(),
    );
    check(
        RareCategoryGrouper::new()
            .columns(&["cat"])
            .threshold(Threshold::MinFrequency(0.3))
            .treat_null_as_rare(true),
        categorical_df(),
    );
}

#[test]
fn encoders_roundtrip() {
    check(OneHotEncoder::new(), string_df());
    check(
        OneHotEncoder::new()
            .drop_first(true)
            .handle_unknown(HandleUnknown::Ignore),
        string_df(),
    );
    check(
        LabelEncoder::new(),
        frame(4, vec![str_col("cat", &["b", "a", "c", "a"])]),
    );
    check(OrdinalEncoder::new(), string_df());
    check(
        OrdinalEncoder::new().handle_unknown(HandleUnknown::Ignore),
        string_df(),
    );
    check(CountEncoder::new(), categorical_df());
    check(FrequencyEncoder::new(), categorical_df());
    check(BinaryEncoder::new(), categorical_df());
    check(FeatureHasher::new(&["cat"], 4), categorical_df());
    check(
        FeatureHasher::new(&["cat", "kind"], 8).field_aware(true),
        string_df(),
    );
    check(HolidayEncoder::new(), date_df());
    check(
        HolidayEncoder::new()
            .columns(&["date"])
            .country(HolidayCountry::GB),
        date_df(),
    );

    check_supervised(TargetEncoder::new(), categorical_df(), y_binary());
    check_supervised(
        TargetEncoder::new().alpha(2.0),
        categorical_df(),
        y_binary(),
    );
    check_supervised(LeaveOneOutEncoder::new(), categorical_df(), y_binary());
    check_supervised(
        LeaveOneOutEncoder::new().alpha(1.5),
        categorical_df(),
        y_binary(),
    );
}

#[test]
fn feature_generators_roundtrip() {
    check(InteractionFeatures::new(), numeric_df());
    check(
        InteractionFeatures::builder()
            .columns(&["a", "b"])
            .include_self_products(true)
            .build(),
        numeric_df(),
    );
    check(RatioFeatures::new(), numeric_df());
    check(
        RatioFeatures::new()
            .columns(&["a", "c"])
            .include_reciprocal(true)
            .epsilon(1e-3),
        numeric_df(),
    );
    check(
        PolynomialFeatures::new(2).unwrap().include_bias(true),
        numeric_df(),
    );
    check(
        PolynomialFeatures::new(3).unwrap().interaction_only(true),
        numeric_df(),
    );
    check(KBinsDiscretizer::new().n_bins(3), numeric_df());
    check(
        KBinsDiscretizer::new()
            .n_bins(3)
            .strategy(BinStrategy::Quantile)
            .encode(EncodeMode::OneHot),
        numeric_df(),
    );
    check(
        KBinsDiscretizer::new()
            .n_bins(2)
            .strategy(BinStrategy::KMeans)
            .encode(EncodeMode::OneHotDropFirst),
        numeric_df(),
    );
}

#[test]
fn datetime_transforms_roundtrip() {
    check(DatetimeFeatures::new(), date_df());
    check(
        DatetimeFeatures::new().columns(&["ts"]).components(&[
            DatetimeComponent::Hour,
            DatetimeComponent::Weekday,
            DatetimeComponent::IsWeekend,
        ]),
        datetime_df(),
    );
    check(TimeSince::new(), date_df());
    check(
        TimeSince::new()
            .unit(featrs::preprocessing::time_since::TimeUnit::Hours)
            .reference(ReferenceTime::Max),
        datetime_df(),
    );
    check(
        TimeSince::new()
            .unit(featrs::preprocessing::time_since::TimeUnit::Seconds)
            .reference(ReferenceTime::Fixed(1_699_000_000_000_000_000)),
        datetime_df(),
    );
}

#[test]
fn text_vectorizers_roundtrip() {
    check(CountVectorizer::new().column("text"), text_df());
    check(
        CountVectorizer::new()
            .column("text")
            .tokenizer(Tokenizer::WordRegex(r"[a-z]+".into()))
            .ngram_range(1, 2)
            .stop_words(vec!["the".into()])
            .lowercase(true),
        text_df(),
    );
    check(TFIDFVectorizer::new().column("text"), text_df());
    check(
        TFIDFVectorizer::new()
            .column("text")
            .tokenizer(Tokenizer::WordRegex(r"\w+".into()))
            .tf_weighting(TfWeighting::LogTf)
            .idf_weighting(IDFWeighting::Probabilistic)
            .norm(NormMethod::L1)
            .sublinear_tf(true),
        text_df(),
    );
    check(CharacterNGramVectorizer::new().column("text"), text_df());
    check(
        CharacterNGramVectorizer::new()
            .column("text")
            .analyzer(Analyzer::CharWb)
            .ngram_range(2, 3)
            .max_features(10),
        text_df(),
    );
}

#[test]
fn column_removers_roundtrip() {
    let df = frame(
        4,
        vec![
            f64_col("constant", &[1.0, 1.0, 1.0, 1.0]),
            f64_col("varying", &[1.0, 2.0, 3.0, 4.0]),
            f64_col("copy", &[1.0, 2.0, 3.0, 4.0]),
        ],
    );
    check(ConstantColumnRemover::new(), df.clone());
    check(ConstantColumnRemover::new().ignore_nulls(true), df.clone());
    check(DuplicateColumnRemover::new(), df.clone());
    check(DuplicateColumnRemover::new().consider_nulls(true), df);
}

#[test]
fn time_series_roundtrip() {
    check(Lagger::new(&["a"], &[1, 2]), numeric_df());
    check(
        RollingAggregator::new(&["a"], 2, RollingFn::Mean),
        numeric_df(),
    );
    check(
        RollingAggregator::new(&["a", "b"], 3, RollingFn::Std),
        numeric_df(),
    );
    check(
        ExpandingAggregator::new(&["a"], ExpandingFn::Max),
        numeric_df(),
    );
    check(
        ExponentiallyWeightedMovingAverage::new(&["a"], EWMASmoothing::Alpha(0.5)),
        numeric_df(),
    );
    check(
        ExponentiallyWeightedMovingAverage::new(&["a", "b"], EWMASmoothing::HalfLife(2.0))
            .statistic(EWMAStatistic::Std)
            .adjust(false)
            .min_periods(2)
            .ignore_na(true),
        numeric_df(),
    );
    check(Difference::diff(&["a"], 1), numeric_df());
    check(Difference::pct_change(&["a", "b"], 2), numeric_df());
    check(CyclicalEncoder::new(&["a"], 24), numeric_df());
    check(
        CyclicalEncoder::with_periods(&[("a", 12), ("b", 7)]),
        numeric_df(),
    );
}

#[test]
fn feature_selectors_roundtrip() {
    check(VarianceThreshold::new(0.5), numeric_df());
    check(CorrelationThreshold::new().threshold(0.5), numeric_df());
    check(
        CorrelationThreshold::new()
            .threshold(0.5)
            .method(CorrelationMethod::Spearman),
        numeric_df(),
    );
    check_supervised(
        SelectKBest::new(1, Box::new(FRegression::new())),
        numeric_df(),
        y_regression(),
    );
    check_supervised(
        SelectKBest::new(2, Box::new(FClassif::new())),
        numeric_df(),
        y_numeric_classes(),
    );
    check_supervised(
        SelectPercentile::new()
            .percentile(50.0)
            .score_func(Box::new(FRegression::new())),
        numeric_df(),
        y_regression(),
    );
    check_supervised(
        SelectPercentile::new().percentile(40.0),
        numeric_df(),
        y_numeric_classes(),
    );
    check_supervised(
        MutualInformationSelector::new()
            .k(1)
            .task(MITask::Regression)
            .n_neighbors(2),
        numeric_df(),
        y_regression(),
    );
    check_supervised(
        MutualInformationSelector::new().k(2),
        numeric_df(),
        y_numeric_classes(),
    );
}

/// A score function the crate cannot rebuild by name.
struct CustomScore;

impl featrs::feature_selection::select_kbest::ScoreFunction for CustomScore {
    fn score(&self, x: &DataFrame, _y: &Column) -> Result<Vec<(String, f64)>> {
        Ok(names(x).into_iter().map(|n| (n, 1.0)).collect())
    }
}

#[test]
fn custom_score_function_fails_to_serialize() {
    let mut selector = SelectKBest::new(1, Box::new(CustomScore));
    let error = rmp_serde::to_vec(&selector).expect_err("custom scorer must not serialize");
    assert!(
        error.to_string().contains("custom ScoreFunction"),
        "unexpected error: {error}"
    );

    selector.fit(numeric_df(), y_regression()).unwrap();
    assert!(rmp_serde::to_vec(&selector).is_err());

    let percentile = SelectPercentile::new().score_func(Box::new(CustomScore));
    assert!(rmp_serde::to_vec(&percentile).is_err());
}

#[test]
fn leave_one_out_encoder_keeps_training_rows_after_roundtrip() {
    let x = frame(
        4,
        vec![
            str_col("cat", &["a", "a", "a", "b"]),
            // A passthrough column of another dtype must survive too.
            Series::new("id".into(), &[10_i32, 20, 30, 40]).into(),
        ],
    );
    let y = frame(4, vec![f64_col("y", &[0.0, 10.0, 20.0, 5.0])]);

    let mut encoder = LeaveOneOutEncoder::new();
    encoder.fit(x.clone(), y).unwrap();
    let restored = roundtrip(&encoder);

    // Training rows still get leave-one-out encodings: each "a" row is the
    // mean of the two other "a" targets, and the singleton "b" falls back to
    // the mean of the other rows' targets.
    let encoded = restored.transform(x.clone()).unwrap();
    let values: Vec<f64> = encoded
        .column("cat")
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .flatten()
        .collect();
    assert_eq!(values, vec![15.0, 10.0, 5.0, 10.0]);
    assert_eq!(encoded.column("id").unwrap().dtype(), &DataType::Int32);
    assert_frames_identical(&encoder.transform(x.clone()).unwrap(), &encoded);

    // A column reorder of the training frame is still recognised.
    let reordered = x.select(["id", "cat"]).unwrap();
    assert_frames_identical(
        &encoder.transform(reordered.clone()).unwrap(),
        &restored.transform(reordered).unwrap(),
    );

    // Any other frame is still rejected, and unseen data still uses the
    // full-sample means.
    let unseen = frame(
        2,
        vec![
            str_col("cat", &["a", "zzz"]),
            Series::new("id".into(), &[10_i32, 20]).into(),
        ],
    );
    assert!(matches!(
        restored.transform(unseen.clone()),
        Err(Error::InvalidInput(_))
    ));
    assert_frames_identical(
        &encoder.transform_unseen(unseen.clone()).unwrap(),
        &restored.transform_unseen(unseen).unwrap(),
    );
}

#[test]
fn in_progress_batched_fit_is_not_serialized() {
    let df = numeric_df();
    let mut scaler = StandardScaler::new();
    // Start a batched fit; its running statistics are not serialized.
    scaler.partial_fit(df.slice(0, 4)).unwrap();

    let mut restored = roundtrip(&scaler);
    // The restored copy has no batches, so finalizing fails instead of using
    // half of a batched fit, and it is not fitted.
    assert!(restored.finalize_fit().is_err());
    assert!(matches!(
        restored.transform(df.clone()),
        Err(Error::NotFitted(_))
    ));

    // The original keeps its batches and finishes as usual.
    scaler.partial_fit(df.slice(4, 4)).unwrap();
    scaler.finalize_fit().unwrap();

    // A fresh batched fit on the restored copy matches it.
    restored.partial_fit(df.slice(0, 4)).unwrap();
    restored.partial_fit(df.slice(4, 4)).unwrap();
    restored.finalize_fit().unwrap();
    assert_frames_identical(
        &scaler.transform(df.clone()).unwrap(),
        &restored.transform(df.clone()).unwrap(),
    );

    // Finalized fitted state round-trips.
    assert_frames_identical(
        &scaler.transform(df.clone()).unwrap(),
        &roundtrip(&scaler).transform(df).unwrap(),
    );
}

#[test]
fn builders_roundtrip() {
    let poly = PolynomialFeatures::builder()
        .degree(3)
        .interaction_only(true)
        .max_terms(100);
    let restored = roundtrip(&poly);
    check(restored.build().unwrap(), numeric_df());

    let interactions = InteractionFeatures::builder()
        .columns(&["b", "c"])
        .include_self_products(true);
    check(roundtrip(&interactions).build(), numeric_df());
}

#[test]
fn rolling_work_roundtrips_and_defaults_for_older_state() {
    #[derive(Serialize)]
    struct LegacyRolling {
        fitted: bool,
        columns: Vec<String>,
        window_size: usize,
        function: RollingFn,
    }
    let legacy = LegacyRolling {
        fitted: true,
        columns: vec!["a".into()],
        window_size: 2,
        function: RollingFn::Sum,
    };
    let mut rolling = RollingAggregator::new(&["a"], 2, RollingFn::Sum).max_rolling_work(13);
    rolling.fit(numeric_df()).unwrap();
    for restored in restore_all::<RollingAggregator>(&rolling) {
        // Seven complete windows of size two exceed the custom limit.
        let err = restored.transform(numeric_df()).unwrap_err();
        assert!(
            err.to_string().contains("max_rolling_work budget of 13"),
            "{err}"
        );
    }

    for restored in restore_all::<RollingAggregator>(&legacy) {
        let out = restored.transform(numeric_df()).unwrap();
        assert_eq!(names(&out), ["a", "b", "c", "a_sum_2"]);
        assert_eq!(
            serde_json::to_value(&restored).unwrap()["max_rolling_work"],
            featrs::util::DEFAULT_MAX_ROLLING_WORK
        );
    }
}

#[test]
fn one_hot_name_budget_roundtrips_and_defaults_for_older_state() {
    // `string_df` emits 36 bytes of names: cat_blue, cat_green, cat_red,
    // kind_x and kind_y.
    check(OneHotEncoder::new().max_output_name_bytes(36), string_df());
    let mut tight = roundtrip(&OneHotEncoder::new().max_output_name_bytes(35));
    let err = tight.fit(string_df()).unwrap_err();
    assert!(
        err.to_string()
            .contains("max_output_name_bytes budget of 35"),
        "{err}"
    );

    // State serialized before the budget existed has no such field and must
    // restore the default budget rather than fail to load.
    #[derive(Serialize)]
    struct LegacyCategory {
        column: String,
        categories: Vec<String>,
    }
    #[derive(Serialize)]
    struct LegacyOneHotEncoder {
        fitted: bool,
        categories: Option<Vec<LegacyCategory>>,
        drop_first: bool,
        handle_unknown: HandleUnknown,
        max_output_cells: usize,
    }
    let legacy = LegacyOneHotEncoder {
        fitted: true,
        categories: Some(vec![LegacyCategory {
            column: "kind".into(),
            categories: vec!["x".into(), "y".into()],
        }]),
        drop_first: false,
        handle_unknown: HandleUnknown::Error,
        max_output_cells: 100_000_000,
    };
    for bytes in [
        rmp_serde::to_vec_named(&legacy).unwrap(),
        rmp_serde::to_vec(&legacy).unwrap(),
    ] {
        let enc: OneHotEncoder = rmp_serde::from_slice(&bytes).unwrap();
        let out = enc.transform(string_df()).unwrap();
        assert_eq!(names(&out), ["kind_x", "kind_y"]);
    }
}

#[test]
fn word_ngram_work_roundtrips_and_defaults_for_older_state() {
    use featrs::util::DEFAULT_MAX_NGRAM_WORK;
    use serde::Deserialize;
    use std::collections::HashMap;

    // Project fitted named state onto the pre-budget fields, in their
    // original order for positional MessagePack. TF-IDF embeds a second
    // vectorizer, so both layers must accept a missing trailing field.
    #[derive(Serialize, Deserialize)]
    struct LegacyCount {
        fitted: bool,
        column: Option<String>,
        tokenizer: Tokenizer,
        ngram_range: (usize, usize),
        max_features: Option<usize>,
        min_df: usize,
        max_df: f64,
        stop_words: Option<Vec<String>>,
        lowercase: bool,
        max_output_cells: usize,
        vocabulary: Option<HashMap<String, u32>>,
        terms: Vec<String>,
    }
    #[derive(Serialize, Deserialize)]
    struct LegacyTfidf {
        fitted: bool,
        column: Option<String>,
        tokenizer: Tokenizer,
        ngram_range: (usize, usize),
        max_features: Option<usize>,
        min_df: usize,
        max_df: f64,
        stop_words: Option<Vec<String>>,
        lowercase: bool,
        tf_weighting: TfWeighting,
        idf_weighting: IDFWeighting,
        norm: NormMethod,
        sublinear_tf: bool,
        max_output_cells: usize,
        count_vectorizer: Option<LegacyCount>,
        idf: Option<Vec<f64>>,
    }

    fn check_budget<T, Legacy>(mut model: T)
    where
        T: Fit<DataFrame, Output = ()>
            + Transform<DataFrame, Output = DataFrame>
            + Serialize
            + DeserializeOwned,
        Legacy: Serialize + DeserializeOwned,
    {
        let train = frame(1, vec![str_col("text", &["a b"])]);
        let larger = frame(1, vec![str_col("text", &["a b c"])]);
        model.fit(train.clone()).unwrap();
        let expected = model.transform(train.clone()).unwrap();
        let named = rmp_serde::to_vec_named(&model).unwrap();
        let legacy: Legacy = rmp_serde::from_slice(&named).unwrap();
        for bytes in [named, rmp_serde::to_vec(&model).unwrap()] {
            let mut restored: T = rmp_serde::from_slice(&bytes).unwrap();
            assert_frames_identical(&expected, &restored.transform(train.clone()).unwrap());
            for err in [
                restored.transform(larger.clone()).unwrap_err(),
                restored.fit(larger.clone()).unwrap_err(),
            ] {
                assert!(
                    err.to_string().contains("max_ngram_work budget of 5"),
                    "{err}"
                );
            }
        }

        for bytes in [
            rmp_serde::to_vec_named(&legacy).unwrap(),
            rmp_serde::to_vec(&legacy).unwrap(),
        ] {
            let restored: T = rmp_serde::from_slice(&bytes).unwrap();
            assert_frames_identical(&expected, &restored.transform(larger.clone()).unwrap());
            #[derive(Deserialize)]
            struct Budget {
                max_ngram_work: usize,
                count_vectorizer: Option<Box<Budget>>,
            }
            let state: Budget =
                rmp_serde::from_slice(&rmp_serde::to_vec_named(&restored).unwrap()).unwrap();
            assert_eq!(state.max_ngram_work, DEFAULT_MAX_NGRAM_WORK);
            if let Some(inner) = state.count_vectorizer {
                assert_eq!(inner.max_ngram_work, DEFAULT_MAX_NGRAM_WORK);
            }
        }
    }

    check_budget::<_, LegacyCount>(
        CountVectorizer::new()
            .column("text")
            .ngram_range(1, 2)
            .max_ngram_work(5),
    );
    check_budget::<_, LegacyTfidf>(
        TFIDFVectorizer::new()
            .column("text")
            .ngram_range(1, 2)
            .max_ngram_work(5),
    );
}

/// Fit `t`, edit its saved state and load it again.
fn load_edited<T>(mut t: T, df: DataFrame, edit: impl Fn(&mut serde_json::Value)) -> T
where
    T: Fit<DataFrame> + Serialize + DeserializeOwned,
{
    t.fit(df).unwrap();
    let mut state = serde_json::to_value(&t).unwrap();
    edit(&mut state);
    serde_json::from_value(state).unwrap()
}

fn assert_inconsistent<T: std::fmt::Debug>(result: Result<T>, what: &str) {
    match result {
        Err(Error::Computation(message)) => {
            assert!(message.contains("inconsistent"), "{what}: {message}")
        }
        other => panic!("{what}: expected an error, got {other:?}"),
    }
}

/// Saved state whose parts do not match is an error, not a panic or a column
/// skipped without notice (gh-747).
#[test]
fn inconsistent_state_is_an_error() {
    use serde_json::json;

    let df = categorical_df();
    for (field, value) in [
        ("n_bits", json!([])),
        ("n_bits", json!([64])),
        ("n_bits", json!([0])),
        ("category_ids", json!([])),
    ] {
        let t = load_edited(BinaryEncoder::new(), df.clone(), |s| {
            s[field] = value.clone()
        });
        assert_inconsistent(t.transform(df.clone()), "BinaryEncoder");
        if field == "n_bits" {
            assert_inconsistent(t.feature_names_out(&names(&df)), "BinaryEncoder names");
        }
    }

    // Four categories need two bits.
    let four = df!("c" => ["a", "b", "c", "d"]).unwrap();
    let t = load_edited(BinaryEncoder::new(), four.clone(), |s| {
        s["n_bits"] = json!([1])
    });
    assert_inconsistent(t.transform(four), "BinaryEncoder narrow");

    let t = load_edited(FrequencyEncoder::new(), df.clone(), |s| {
        s["mappings"] = json!([])
    });
    assert_inconsistent(t.transform(df.clone()), "FrequencyEncoder");

    let mut target = TargetEncoder::new();
    target.fit(df.clone(), y_binary()).unwrap();
    let mut state = serde_json::to_value(&target).unwrap();
    state["encodings"] = json!([]);
    let target: TargetEncoder = serde_json::from_value(state).unwrap();
    assert_inconsistent(target.transform(df.clone()), "TargetEncoder");

    let mut loo = LeaveOneOutEncoder::new();
    loo.fit(df.clone(), y_binary()).unwrap();
    let mut state = serde_json::to_value(&loo).unwrap();
    let mut no_names = state.clone();
    no_names["column_names"] = json!([]);
    let unnamed: LeaveOneOutEncoder = serde_json::from_value(no_names).unwrap();
    assert_inconsistent(unnamed.transform(df.clone()), "LeaveOneOutEncoder training");
    state["encodings"] = json!([]);
    let loo: LeaveOneOutEncoder = serde_json::from_value(state).unwrap();
    assert_inconsistent(loo.transform_unseen(df), "LeaveOneOutEncoder");

    let df = numeric_df();
    let t = load_edited(MaxAbsScaler::new(), df.clone(), |s| {
        s["max_abs"] = json!([])
    });
    assert_inconsistent(t.transform(df.clone()), "MaxAbsScaler");
    assert_inconsistent(t.inverse_transform(df.clone()), "MaxAbsScaler inverse");

    for (mode, edges) in [
        (EncodeMode::Ordinal, vec![json!([]), json!([1.0])]),
        (EncodeMode::OneHot, vec![json!([]), json!([1.0])]),
        // With one bin, dropping the first would leave no column.
        (
            EncodeMode::OneHotDropFirst,
            vec![json!([]), json!([1.0]), json!([1.0, 2.0])],
        ),
    ] {
        for edges in edges {
            let bins = KBinsDiscretizer::new().n_bins(2).encode(mode);
            let t = load_edited(bins, df.clone(), |s| {
                s["bin_edges"][0]["edges"] = edges.clone()
            });
            assert_inconsistent(t.transform(df.clone()), "KBinsDiscretizer");
            assert_inconsistent(t.feature_names_out(&names(&df)), "KBinsDiscretizer names");
        }
    }

    let df = text_df();
    let column = names(&df)[0].clone();
    // An index past the terms, and one that repeats another term's.
    for index in [99, 1] {
        let edit = |s: &mut serde_json::Value| {
            let term = s["terms"][0].as_str().unwrap().to_owned();
            s["vocabulary"][term] = json!(index);
        };
        let t = load_edited(CountVectorizer::new().column(&column), df.clone(), edit);
        assert_inconsistent(t.transform(df.clone()), "CountVectorizer");
        let t = load_edited(
            CharacterNGramVectorizer::new().column(&column),
            df.clone(),
            edit,
        );
        assert_inconsistent(t.transform(df.clone()), "CharacterNGramVectorizer");
        let t = load_edited(TFIDFVectorizer::new().column(&column), df.clone(), |s| {
            edit(&mut s["count_vectorizer"])
        });
        assert_inconsistent(t.transform(df.clone()), "TFIDFVectorizer");
    }

    // `fit` never learns an empty term.
    let empty_term = |s: &mut serde_json::Value| {
        s["terms"] = json!([""]);
        s["vocabulary"] = json!({"": 0});
    };
    let t = load_edited(
        CharacterNGramVectorizer::new().column(&column),
        df.clone(),
        empty_term,
    );
    assert_inconsistent(
        t.transform(df.clone()),
        "CharacterNGramVectorizer empty term",
    );

    for range in [json!([0, 0]), json!([2, 1])] {
        let t = load_edited(CountVectorizer::new().column(&column), df.clone(), |s| {
            s["ngram_range"] = range.clone()
        });
        assert_inconsistent(t.transform(df.clone()), "CountVectorizer ngram_range");
    }

    // Saved unigrams that the saved range does not count.
    for range in [json!([2, 2]), json!([2, 3])] {
        let t = load_edited(CountVectorizer::new().column(&column), df.clone(), |s| {
            s["ngram_range"] = range.clone()
        });
        assert_inconsistent(t.transform(df.clone()), "CountVectorizer term length");
    }
    // A unigram pattern can match a space, so its terms are not measured.
    let phrase = CountVectorizer::new()
        .column(&column)
        .tokenizer(Tokenizer::WordRegex(".+".into()));
    let t = load_edited(phrase, df.clone(), |_| {});
    assert!(
        t.vocabulary()
            .unwrap()
            .iter()
            .any(|term| term.contains(' '))
    );
    assert!(t.transform(df.clone()).is_ok());

    // A weight too few, and weights for an empty vocabulary.
    for empty in [false, true] {
        let t = load_edited(TFIDFVectorizer::new().column(&column), df.clone(), |s| {
            if empty {
                s["count_vectorizer"]["terms"] = json!([]);
                s["count_vectorizer"]["vocabulary"] = json!({});
            } else {
                s["idf"].as_array_mut().unwrap().pop();
            }
        });
        match t.transform(df.clone()) {
            Err(Error::Computation(message)) => {
                assert!(
                    message.contains("inverse document frequencies"),
                    "{message}"
                )
            }
            other => panic!("TFIDFVectorizer idf: expected an error, got {other:?}"),
        }
    }
}

fn roundtrip_all_formats<T: Serialize + DeserializeOwned>(value: &T) -> [T; 4] {
    let json_str = serde_json::to_string(value).expect("JSON string serialize should succeed");
    let from_json_str: T =
        serde_json::from_str(&json_str).expect("JSON string deserialize should succeed");
    let json_val = serde_json::to_value(value).expect("JSON value serialize should succeed");
    let from_json_val: T =
        serde_json::from_value(json_val).expect("JSON value deserialize should succeed");
    let mp_named = rmp_serde::to_vec_named(value).expect("MessagePack named serialize");
    let from_mp_named: T = rmp_serde::from_slice(&mp_named).expect("MessagePack named deserialize");
    let mp_pos = rmp_serde::to_vec(value).expect("MessagePack positional serialize");
    let from_mp_pos: T =
        rmp_serde::from_slice(&mp_pos).expect("MessagePack positional deserialize");
    [from_json_str, from_json_val, from_mp_named, from_mp_pos]
}

/// Fitted `OutlierClipper` instances with infinite bounds (constant columns,
/// zero-spread columns, one-sided overflow, and batched fits) round-trip
/// losslessly through JSON and both MessagePack encodings (gh-821).
#[test]
fn outlier_clipper_infinite_bounds_roundtrip_json_and_msgpack() {
    let constant = frame(3, vec![f64_col("x", &[1.0, 1.0, 1.0])]);
    let extreme = frame(
        5,
        vec![f64_col(
            "x",
            &[f64::NEG_INFINITY, -1e100, 1.0, 1e100, f64::INFINITY],
        )],
    );

    for method in [
        ClipMethod::IQR { k: 1.5 },
        ClipMethod::ZScore { k: 3.0 },
        ClipMethod::MAD { k: 3.0 },
    ] {
        let mut clipper = OutlierClipper::new().method(method);
        clipper.fit(constant.clone()).unwrap();
        let expected = clipper.transform(extreme.clone()).unwrap();
        for restored in roundtrip_all_formats(&clipper) {
            assert_frames_identical(&expected, &restored.transform(extreme.clone()).unwrap());
            assert_eq!(
                clipper.feature_names_out(&names(&extreme)).unwrap(),
                restored.feature_names_out(&names(&extreme)).unwrap()
            );
        }
    }

    // Mix of constant (-inf/+inf), finite, and one-sided infinite (+inf hi,
    // finite lo: q1=0, q3=1e308 -> lo=-1.5e308, hi=+inf) columns in one frame.
    let mixed = frame(
        4,
        vec![
            f64_col("const", &[5.0, 5.0, 5.0, 5.0]),
            f64_col("finite", &[1.0, 2.0, 3.0, 4.0]),
            f64_col("one_sided", &[0.0, 0.0, 1e308, 1e308]),
        ],
    );
    let probe = frame(
        3,
        vec![
            f64_col("const", &[f64::NEG_INFINITY, 5.0, f64::INFINITY]),
            f64_col("finite", &[-100.0, 2.5, 100.0]),
            f64_col("one_sided", &[f64::NEG_INFINITY, 1e308, f64::INFINITY]),
        ],
    );
    let mut clipper = OutlierClipper::new();
    clipper.fit(mixed).unwrap();
    let expected = clipper.transform(probe.clone()).unwrap();
    for restored in roundtrip_all_formats(&clipper) {
        assert_frames_identical(&expected, &restored.transform(probe.clone()).unwrap());
    }

    // Batched fit (`FitPartial`) on a constant column also produces (-inf, +inf).
    let mut batched = OutlierClipper::new().method(ClipMethod::ZScore { k: 2.0 });
    batched.partial_fit(constant).unwrap();
    batched.finalize_fit().unwrap();
    let expected = batched.transform(extreme.clone()).unwrap();
    for restored in roundtrip_all_formats(&batched) {
        assert_frames_identical(&expected, &restored.transform(extreme.clone()).unwrap());
    }

    // Tampered NaN bounds (one-sided or both) must fail with an inconsistent
    // state error rather than flattening the column or panicking in clamp.
    for (lo, hi) in [("NaN", "inf"), ("-inf", "NaN"), ("NaN", "NaN")] {
        let mut json = serde_json::to_value(&batched).unwrap();
        json["bounds"][0]["lo"] = serde_json::json!(lo);
        json["bounds"][0]["hi"] = serde_json::json!(hi);
        let tampered: OutlierClipper = serde_json::from_value(json).unwrap();
        assert_inconsistent(
            tampered.transform(extreme.clone()),
            "OutlierClipper NaN bounds",
        );
    }

    // Legacy null bounds in JSON remain an error rather than silently changing.
    let mut json = serde_json::to_value(&batched).unwrap();
    json["bounds"][0]["lo"] = serde_json::Value::Null;
    assert!(serde_json::from_value::<OutlierClipper>(json).is_err());

    // MessagePack wire format stays identical to plain f64 fields.
    #[derive(Serialize)]
    struct PlainClipParam {
        name: String,
        lo: f64,
        hi: f64,
    }
    #[derive(Serialize)]
    struct PlainClipper {
        fitted: bool,
        columns: Option<Vec<String>>,
        method: ClipMethod,
        bounds: Option<Vec<PlainClipParam>>,
    }
    let plain = PlainClipper {
        fitted: true,
        columns: None,
        method: ClipMethod::ZScore { k: 2.0 },
        bounds: Some(vec![PlainClipParam {
            name: "x".into(),
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
        }]),
    };
    assert_eq!(
        rmp_serde::to_vec(&batched).unwrap(),
        rmp_serde::to_vec(&plain).unwrap()
    );
    assert_eq!(
        rmp_serde::to_vec_named(&batched).unwrap(),
        rmp_serde::to_vec_named(&plain).unwrap()
    );
}

/// Fitted `SelectKBest` and `SelectPercentile` instances with `+inf` scores
/// (perfect class separation and exact linear regression) round-trip
/// losslessly through JSON and both MessagePack encodings (gh-821).
#[test]
fn selectors_infinite_scores_roundtrip_json_and_msgpack() {
    let class_x = frame(
        4,
        vec![
            f64_col("perfect", &[0.0, 0.0, 1.0, 1.0]),
            f64_col("noisy", &[0.0, 1.0, 1.0, 2.0]),
            f64_col("flat", &[3.0, 3.0, 3.0, 3.0]),
        ],
    );
    let class_y = frame(4, vec![f64_col("y", &[0.0, 0.0, 1.0, 1.0])]);

    let reg_x = frame(
        5,
        vec![
            f64_col("exact", &[1.0, 2.0, 3.0, 4.0, 5.0]),
            f64_col("partial", &[1.0, 2.0, 2.0, 4.0, 5.0]),
            f64_col("flat", &[7.0, 7.0, 7.0, 7.0, 7.0]),
        ],
    );
    let reg_y = frame(5, vec![f64_col("y", &[3.0, 5.0, 7.0, 9.0, 11.0])]);

    // SelectKBest: FClassif & FRegression
    for (x, y, scorer) in [
        (
            class_x.clone(),
            class_y.clone(),
            Box::new(FClassif::new())
                as Box<dyn featrs::feature_selection::select_kbest::ScoreFunction>,
        ),
        (
            reg_x.clone(),
            reg_y.clone(),
            Box::new(FRegression::new())
                as Box<dyn featrs::feature_selection::select_kbest::ScoreFunction>,
        ),
    ] {
        let mut skb = SelectKBest::new(2, scorer);
        // Unfitted (scores: None) must also round-trip in JSON.
        for restored in roundtrip_all_formats(&skb) {
            assert!(restored.scores().is_none());
            assert!(matches!(
                restored.transform(x.clone()),
                Err(Error::NotFitted(_))
            ));
        }

        skb.fit(x.clone(), y).unwrap();
        let expected_scores = skb.scores().unwrap();
        assert_eq!(expected_scores[0].1, f64::INFINITY);
        let expected = skb.transform(x.clone()).unwrap();
        let expected_names = skb.feature_names_out(&names(&x)).unwrap();

        for restored in roundtrip_all_formats(&skb) {
            assert_eq!(restored.scores(), Some(expected_scores));
            assert_frames_identical(&expected, &restored.transform(x.clone()).unwrap());
            assert_eq!(
                expected_names,
                restored.feature_names_out(&names(&x)).unwrap()
            );
        }

        // Null score in JSON is rejected rather than accepted.
        let mut json = serde_json::to_value(&skb).unwrap();
        json["scores"][0][1] = serde_json::Value::Null;
        assert!(serde_json::from_value::<SelectKBest>(json).is_err());
    }

    // SelectPercentile: FClassif & FRegression
    for (x, y, scorer) in [
        (
            class_x.clone(),
            class_y.clone(),
            Box::new(FClassif::new())
                as Box<dyn featrs::feature_selection::select_kbest::ScoreFunction>,
        ),
        (
            reg_x,
            reg_y,
            Box::new(FRegression::new())
                as Box<dyn featrs::feature_selection::select_kbest::ScoreFunction>,
        ),
    ] {
        let mut sp = SelectPercentile::new().percentile(50.0).score_func(scorer);
        for restored in roundtrip_all_formats(&sp) {
            assert!(restored.scores().is_none());
            assert!(matches!(
                restored.transform(x.clone()),
                Err(Error::NotFitted(_))
            ));
        }

        sp.fit(x.clone(), y).unwrap();
        let expected_scores = sp.scores().unwrap();
        assert_eq!(expected_scores[0].1, f64::INFINITY);
        let expected = sp.transform(x.clone()).unwrap();
        let expected_names = sp.feature_names_out(&names(&x)).unwrap();

        for restored in roundtrip_all_formats(&sp) {
            assert_eq!(restored.scores(), Some(expected_scores));
            assert_frames_identical(&expected, &restored.transform(x.clone()).unwrap());
            assert_eq!(
                expected_names,
                restored.feature_names_out(&names(&x)).unwrap()
            );
        }

        let mut json = serde_json::to_value(&sp).unwrap();
        json["scores"][0][1] = serde_json::Value::Null;
        assert!(serde_json::from_value::<SelectPercentile>(json).is_err());
    }

    // Omitting optional `scores` in JSON still defaults to `None`.
    let mut skb_missing_scores =
        serde_json::to_value(SelectKBest::new(1, Box::new(FClassif::new()))).unwrap();
    skb_missing_scores.as_object_mut().unwrap().remove("scores");
    let skb_restored: SelectKBest = serde_json::from_value(skb_missing_scores).unwrap();
    assert!(skb_restored.scores().is_none());

    let mut sp_missing_scores = serde_json::to_value(SelectPercentile::new()).unwrap();
    sp_missing_scores.as_object_mut().unwrap().remove("scores");
    let sp_restored: SelectPercentile = serde_json::from_value(sp_missing_scores).unwrap();
    assert!(sp_restored.scores().is_none());

    // MessagePack wire format stays identical to plain Option<Vec<(String, f64)>>.
    let mut skb = SelectKBest::new(1, Box::new(FClassif::new()));
    skb.fit(class_x, class_y).unwrap();
    #[derive(Serialize)]
    struct PlainSelectKBest {
        fitted: bool,
        k: usize,
        score_fn: &'static str,
        selected_columns: Option<Vec<String>>,
        scores: Option<Vec<(String, f64)>>,
    }
    let plain = PlainSelectKBest {
        fitted: true,
        k: 1,
        score_fn: "f_classif",
        selected_columns: Some(vec!["perfect".into()]),
        scores: skb.scores().map(|s| s.to_vec()),
    };
    assert_eq!(
        rmp_serde::to_vec(&skb).unwrap(),
        rmp_serde::to_vec(&plain).unwrap()
    );
    assert_eq!(
        rmp_serde::to_vec_named(&skb).unwrap(),
        rmp_serde::to_vec_named(&plain).unwrap()
    );
}
