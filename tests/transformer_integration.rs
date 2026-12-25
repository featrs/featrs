//! Black-box value tests through the public API (#145).
//!
//! Composition first (`Pipeline`, `ColumnTransformer`), then the supervised
//! path, then one test per transformer. Expected values are worked out by hand
//! from the documented formulas. Most tests transform a frame that differs
//! from the training frame, so a transformer that relearns its parameters in
//! `transform` fails.

use featrs::prelude::*;
use polars::prelude::{Column, DataFrame, DataType, NamedFrom, Series, TimeUnit as PolarsTimeUnit};
use std::f64::consts::{E, SQRT_2};

const NULL: Option<f64> = None;

fn floats(name: &str, values: &[Option<f64>]) -> Column {
    Series::new(name.into(), values).into()
}

fn strings(name: &str, values: &[Option<&str>]) -> Column {
    Series::new(name.into(), values).into()
}

fn ints(name: &str, values: &[i64]) -> Column {
    Series::new(name.into(), values).into()
}

fn frame(columns: Vec<Column>) -> DataFrame {
    DataFrame::new(columns[0].len(), columns).unwrap()
}

/// Mixed dtypes with one null in each of `x`, `y` and `cat`, on different rows.
fn mixed_nulls() -> DataFrame {
    frame(vec![
        ints("id", &[1, 2, 3, 4, 5, 6]),
        floats(
            "x",
            &[Some(1.0), Some(2.0), NULL, Some(3.0), Some(4.0), Some(5.0)],
        ),
        floats(
            "y",
            &[
                Some(-4.0),
                NULL,
                Some(0.0),
                Some(2.0),
                Some(8.0),
                Some(-2.0),
            ],
        ),
        strings(
            "cat",
            &[Some("a"), Some("b"), Some("a"), None, Some("c"), Some("a")],
        ),
    ])
}

fn fit_transform<T>(transformer: &mut T, train: &DataFrame) -> DataFrame
where
    T: Fit<DataFrame, Output = ()> + Transform<DataFrame, Output = DataFrame>,
{
    transformer.fit(train.clone()).unwrap();
    transformer.transform(train.clone()).unwrap()
}

/// Assert the column names, in order, and the row count.
#[track_caller]
fn assert_layout(df: &DataFrame, names: &[&str], height: usize) {
    let actual: Vec<&str> = df.get_column_names().iter().map(|n| n.as_str()).collect();
    assert_eq!(actual, names);
    assert_eq!(df.height(), height);
}

/// Assert a `Float64` column value by value; nulls must match exactly.
#[track_caller]
fn assert_floats_within(df: &DataFrame, name: &str, expected: &[Option<f64>], tolerance: f64) {
    let actual: Vec<Option<f64>> = df.column(name).unwrap().f64().unwrap().iter().collect();
    let equal = actual.len() == expected.len()
        && actual.iter().zip(expected).all(|pair| match pair {
            (Some(a), Some(e)) => a == e || (a - e).abs() <= tolerance,
            (None, None) => true,
            _ => false,
        });
    assert!(
        equal,
        "column '{name}': got {actual:?}, expected {expected:?}"
    );
}

#[track_caller]
fn assert_floats(df: &DataFrame, name: &str, expected: &[Option<f64>]) {
    assert_floats_within(df, name, expected, 1e-9);
}

/// Assert name, dtype, values and null positions of one column.
#[track_caller]
fn assert_column(df: &DataFrame, expected: &Column) {
    let actual = df.column(expected.name()).unwrap();
    assert_eq!(actual.dtype(), expected.dtype(), "'{}'", expected.name());
    assert!(
        actual.equals_missing(expected),
        "got {actual:?}, expected {expected:?}"
    );
}

/// Assert that `names` came through a transform untouched.
#[track_caller]
fn assert_unchanged(out: &DataFrame, input: &DataFrame, names: &[&str]) {
    for name in names {
        assert_column(out, input.column(name).unwrap());
    }
}

// ---------------------------------------------------------------------------
// Composition
// ---------------------------------------------------------------------------

/// Scale, then one-hot encode, then select, on mixed dtypes with nulls.
///
/// `twice` is `2 * x`, so the selector drops it. That choice is made at fit
/// time and must hold for a new frame where the two columns are unrelated.
#[test]
fn pipeline_chains_scaler_encoder_and_selector() {
    let train = frame(vec![
        floats("x", &[Some(0.0), Some(10.0), Some(20.0), Some(30.0), NULL]),
        floats(
            "twice",
            &[Some(0.0), Some(20.0), Some(40.0), Some(60.0), NULL],
        ),
        strings("city", &[Some("a"), Some("b"), Some("a"), Some("a"), None]),
    ]);
    let make = || {
        let encode = ColumnTransformer::new(
            vec![(
                "one_hot".into(),
                Box::new(OneHotEncoder::new()),
                vec!["city".into()],
            )],
            Remainder::Passthrough,
        );
        Pipeline::new(vec![
            ("scale".into(), Box::new(RobustScaler::new())),
            ("encode".into(), Box::new(encode)),
            ("select".into(), Box::new(CorrelationThreshold::new())),
        ])
        .unwrap()
    };

    let mut pipeline = make();
    let out = fit_transform(&mut pipeline, &train);
    assert_layout(&out, &["city_a", "city_b", "x"], 5);
    // Median 15, quartiles 7.5 and 22.5.
    let third = 1.0 / 3.0;
    assert_floats(
        &out,
        "x",
        &[Some(-1.0), Some(-third), Some(third), Some(1.0), NULL],
    );
    assert_floats(&out, "city_a", &[1.0, 0.0, 1.0, 1.0, 0.0].map(Some));
    assert_floats(&out, "city_b", &[0.0, 1.0, 0.0, 0.0, 0.0].map(Some));
    assert!(make().fit_transform(train).unwrap().equals_missing(&out));

    let fresh = frame(vec![
        floats("x", &[Some(45.0), NULL]),
        floats("twice", &[Some(-7.0), Some(1.0)]),
        strings("city", &[Some("b"), None]),
    ]);
    let out = pipeline.transform(fresh).unwrap();
    assert_layout(&out, &["city_a", "city_b", "x"], 2);
    assert_floats(&out, "x", &[Some(2.0), NULL]);
    assert_floats(&out, "city_a", &[0.0, 0.0].map(Some));
    assert_floats(&out, "city_b", &[1.0, 0.0].map(Some));
}

/// The numeric/categorical split most users build: a `Pipeline` per column
/// group inside a `ColumnTransformer`.
#[test]
fn column_transformer_runs_a_pipeline_per_column_group() {
    let numeric = Pipeline::new(vec![
        ("impute".into(), Box::new(SimpleImputer::mean())),
        ("scale".into(), Box::new(MaxAbsScaler::new())),
    ])
    .unwrap();
    let categorical = Pipeline::new(vec![
        (
            "group".into(),
            Box::new(
                RareCategoryGrouper::new()
                    .columns(&["cat"])
                    .threshold(Threshold::MinCount(2)),
            ),
        ),
        ("one_hot".into(), Box::new(OneHotEncoder::new())),
    ])
    .unwrap();
    let mut ct = ColumnTransformer::new(
        vec![
            (
                "numeric".into(),
                Box::new(numeric),
                vec!["x".into(), "y".into()],
            ),
            (
                "categorical".into(),
                Box::new(categorical),
                vec!["cat".into()],
            ),
        ],
        Remainder::Passthrough,
    );

    let df = mixed_nulls();
    let out = fit_transform(&mut ct, &df);
    assert_layout(&out, &["x", "y", "cat_Other", "cat_a", "id"], 6);
    // Means 3 and 0.8 fill the nulls; the largest magnitudes are 5 and 8.
    assert_floats(&out, "x", &[0.2, 0.4, 0.6, 0.6, 0.8, 1.0].map(Some));
    assert_floats(&out, "y", &[-0.5, 0.1, 0.0, 0.25, 1.0, -0.25].map(Some));
    assert_floats(&out, "cat_Other", &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0].map(Some));
    assert_floats(&out, "cat_a", &[1.0, 0.0, 1.0, 0.0, 0.0, 1.0].map(Some));
    assert_unchanged(&out, &df, &["id"]);
}

/// Output layout: each transformer's columns in configuration order, then the
/// remainder in fit-time order, whatever the column order of the input.
#[test]
fn column_transformer_remainder_controls_the_layout() {
    let make = |remainder| {
        ColumnTransformer::new(
            vec![
                (
                    "frequency".into(),
                    Box::new(FrequencyEncoder::new()),
                    vec!["cat".into()],
                ),
                (
                    "scale".into(),
                    Box::new(MaxAbsScaler::new()),
                    vec!["y".into()],
                ),
            ],
            remainder,
        )
    };
    let df = mixed_nulls();
    let shuffled = df.select(["y", "x", "cat", "id"]).unwrap();
    let frequency = [Some(0.6), Some(0.2), Some(0.6), NULL, Some(0.2), Some(0.6)];
    let scaled = [
        Some(-0.5),
        NULL,
        Some(0.0),
        Some(0.25),
        Some(1.0),
        Some(-0.25),
    ];

    let mut passthrough = make(Remainder::Passthrough);
    passthrough.fit(df.clone()).unwrap();
    let mut drop = make(Remainder::Drop);
    drop.fit(df.clone()).unwrap();
    for input in [&df, &shuffled] {
        let kept = passthrough.transform(input.clone()).unwrap();
        assert_layout(&kept, &["cat", "y", "id", "x"], 6);
        assert_unchanged(&kept, &df, &["id", "x"]);

        let dropped = drop.transform(input.clone()).unwrap();
        assert_layout(&dropped, &["cat", "y"], 6);
        for out in [&kept, &dropped] {
            assert_floats(out, "cat", &frequency);
            assert_floats(out, "y", &scaled);
        }
    }
}

// ---------------------------------------------------------------------------
// Supervised path
// ---------------------------------------------------------------------------

/// Category `a` has usable targets 1 and 0 (the last row's target is null) and
/// `b` has 1 and 1. The null category still counts toward the global mean.
fn supervised() -> (DataFrame, DataFrame) {
    let x = frame(vec![
        strings(
            "cat",
            &[Some("a"), Some("a"), Some("b"), Some("b"), None, Some("a")],
        ),
        ints("id", &[1, 2, 3, 4, 5, 6]),
    ]);
    let y = frame(vec![floats(
        "target",
        &[Some(1.0), Some(0.0), Some(1.0), Some(1.0), Some(0.0), NULL],
    )]);
    (x, y)
}

fn unseen_categories() -> DataFrame {
    frame(vec![
        strings("cat", &[Some("b"), Some("new"), None, Some("a")]),
        ints("id", &[7, 8, 9, 10]),
    ])
}

#[test]
fn target_encoder() {
    let (x, y) = supervised();
    let mut encoder = TargetEncoder::new();
    encoder.fit(x.clone(), y).unwrap();

    // alpha = 1 and the global mean is 3 / 5.
    let a = (1.0 + 0.6) / 3.0;
    let b = (2.0 + 0.6) / 3.0;
    let out = encoder.transform(x.clone()).unwrap();
    assert_layout(&out, &["cat", "id"], 6);
    assert_floats(
        &out,
        "cat",
        &[Some(a), Some(a), Some(b), Some(b), NULL, Some(a)],
    );
    assert_unchanged(&out, &x, &["id"]);

    let out = encoder.transform(unseen_categories()).unwrap();
    assert_floats(&out, "cat", &[Some(b), Some(0.6), NULL, Some(a)]);
}

#[test]
fn leave_one_out_encoder() {
    let (x, y) = supervised();
    let mut encoder = LeaveOneOutEncoder::new();
    encoder.fit(x.clone(), y.clone()).unwrap();

    // Each row sees only the other targets of its category. The last row has
    // no target of its own, so it sees both usable ones.
    let out = encoder.transform(x.clone()).unwrap();
    assert_layout(&out, &["cat", "id"], 6);
    assert_floats(
        &out,
        "cat",
        &[Some(0.0), Some(1.0), Some(1.0), Some(1.0), NULL, Some(0.5)],
    );
    assert_unchanged(&out, &x, &["id"]);

    // New rows must go through `transform_unseen`, which uses full means.
    assert!(matches!(
        encoder.transform(unseen_categories()),
        Err(Error::InvalidInput(_))
    ));
    let out = encoder.transform_unseen(unseen_categories()).unwrap();
    assert_floats(&out, "cat", &[Some(1.0), Some(0.6), NULL, Some(0.5)]);

    // With alpha = 1 the prior also leaves the row's own target out: 2 / 4 for
    // a row with target 1, 3 / 4 for target 0, 3 / 5 without a target.
    let mut smoothed = LeaveOneOutEncoder::new().alpha(1.0);
    smoothed.fit(x.clone(), y).unwrap();
    let out = smoothed.transform(x).unwrap();
    assert_floats(
        &out,
        "cat",
        &[
            Some((0.0 + 0.5) / 2.0),
            Some((1.0 + 0.75) / 2.0),
            Some((1.0 + 0.5) / 2.0),
            Some((1.0 + 0.5) / 2.0),
            NULL,
            Some((1.0 + 0.6) / 3.0),
        ],
    );
}

/// `SelectKBest` scoring the output of a `ColumnTransformer`.
#[test]
fn select_k_best_on_preprocessed_features() {
    let x = frame(vec![
        floats("noise", &[1.0, 5.0, 3.0, 2.0, 4.0, 3.0].map(Some)),
        floats("signal", &[1.0, 2.0, 3.0, 7.0, 8.0, 9.0].map(Some)),
        strings("cat", &["a", "b", "a", "b", "a", "b"].map(Some)),
    ]);
    let y = frame(vec![floats(
        "target",
        &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0].map(Some),
    )]);
    let mut preprocess = ColumnTransformer::new(
        vec![(
            "one_hot".into(),
            Box::new(OneHotEncoder::new().drop_first(true)),
            vec!["cat".into()],
        )],
        Remainder::Passthrough,
    );
    let features = fit_transform(&mut preprocess, &x);
    assert_layout(&features, &["cat_b", "noise", "signal"], 6);

    let mut selector = SelectKBest::new(1, Box::new(FClassif::new()));
    selector.fit(features.clone(), y).unwrap();

    // signal: SS_between = 6 * 3^2 = 54 and SS_within = 4 on 4 degrees of
    // freedom. noise: equal class means. cat_b: class means 1/3 and 2/3, so
    // SS_between = 1/6 and SS_within = 4/3.
    let scores = selector.scores().unwrap();
    for (name, expected) in [("signal", 54.0), ("noise", 0.0), ("cat_b", 0.5)] {
        let (_, score) = scores.iter().find(|(n, _)| n == name).unwrap();
        assert!((score - expected).abs() < 1e-9, "{name}: {score}");
    }
    let out = selector.transform(features).unwrap();
    assert_layout(&out, &["signal"], 6);
    assert_unchanged(&out, &x, &["signal"]);
}

// ---------------------------------------------------------------------------
// One test per transformer, in alphabetical order
// ---------------------------------------------------------------------------

#[test]
fn auto_type_detector() {
    let df = frame(vec![
        strings("few", &[Some("u"), Some("v"), None, Some("u")]),
        floats("num", &[Some(1.0), NULL, Some(3.0), Some(4.0)]),
        strings("many", &[Some("p"), Some("q"), Some("r"), None]),
        strings("digits", &[Some("1"), Some("2.5"), None, Some("4")]),
    ]);
    let mut detector = AutoTypeDetector::new().cat_threshold(3).hash_buckets(2);
    let out = fit_transform(&mut detector, &df);

    let types: Vec<(&str, &ColumnType)> = detector
        .column_types()
        .unwrap()
        .iter()
        .map(|(name, kind)| (name.as_str(), kind))
        .collect();
    assert_eq!(
        types,
        [
            ("few", &ColumnType::Categorical),
            ("num", &ColumnType::Numeric),
            ("many", &ColumnType::HighCardinality),
            ("digits", &ColumnType::Numeric),
        ]
    );
    assert_layout(
        &out,
        &[
            "few_u",
            "few_v",
            "num",
            "many_hashed_0",
            "many_hashed_1",
            "digits",
        ],
        4,
    );
    assert_floats(&out, "few_u", &[1.0, 0.0, 0.0, 1.0].map(Some));
    assert_floats(&out, "few_v", &[0.0, 1.0, 0.0, 0.0].map(Some));
    assert_unchanged(&out, &df, &["num", "digits"]);
    assert_one_signed_bucket_per_value(&out, "many_", 2, &[true, true, true, false]);
}

#[test]
fn binary_encoder() {
    let df = mixed_nulls();
    let mut encoder = BinaryEncoder::new();
    let out = fit_transform(&mut encoder, &df);
    assert_layout(&out, &["id", "x", "y", "cat_bit_0", "cat_bit_1"], 6);
    assert_unchanged(&out, &df, &["id", "x", "y"]);
    // a = 0, b = 1, c = 2, least significant bit first.
    let bits = |name: &str, values: &[Option<u32>]| Column::from(Series::new(name.into(), values));
    let bit_0 = [Some(0), Some(1), Some(0), None, Some(0), Some(0)];
    let bit_1 = [Some(0), Some(0), Some(0), None, Some(1), Some(0)];
    assert_column(&out, &bits("cat_bit_0", &bit_0));
    assert_column(&out, &bits("cat_bit_1", &bit_1));

    let fresh = mixed_nulls()
        .with_column(strings("cat", &["c", "new", "b", "a", "a", "a"].map(Some)))
        .unwrap()
        .clone();
    let out = encoder.transform(fresh).unwrap();
    let bit_0 = [Some(0), None, Some(1), Some(0), Some(0), Some(0)];
    let bit_1 = [Some(1), None, Some(0), Some(0), Some(0), Some(0)];
    assert_column(&out, &bits("cat_bit_0", &bit_0));
    assert_column(&out, &bits("cat_bit_1", &bit_1));
}

#[test]
fn constant_column_remover() {
    let train = frame(vec![
        floats("constant", &[Some(7.0), NULL, Some(7.0)]),
        floats("varying", &[Some(1.0), NULL, Some(2.0)]),
        strings("same", &[Some("k"), Some("k"), None]),
        strings("label", &[Some("k"), Some("m"), None]),
        floats("empty", &[NULL, NULL, NULL]),
    ]);
    let mut remover = ConstantColumnRemover::new();
    let out = fit_transform(&mut remover, &train);
    assert_layout(&out, &["varying", "label"], 3);
    assert_unchanged(&out, &train, &["varying", "label"]);

    // The choice is learned: `constant` varies here and is still removed.
    let fresh = frame(vec![
        floats("constant", &[Some(1.0), Some(2.0)]),
        floats("varying", &[Some(5.0), Some(5.0)]),
        strings("same", &[Some("k"), Some("z")]),
        strings("label", &[Some("m"), Some("m")]),
        floats("empty", &[Some(1.0), Some(2.0)]),
    ]);
    let out = remover.transform(fresh).unwrap();
    assert_layout(&out, &["varying", "label"], 2);

    let mut strict = ConstantColumnRemover::new().ignore_nulls(false);
    let out = fit_transform(&mut strict, &train);
    assert_unchanged(&out, &train, &["constant", "varying", "label"]);
}

#[test]
fn correlation_threshold() {
    let train = frame(vec![
        floats("a", &[Some(1.0), Some(2.0), Some(3.0), Some(4.0), NULL]),
        floats(
            "minus_a",
            &[Some(-1.0), Some(-2.0), NULL, Some(-4.0), Some(9.0)],
        ),
        floats("b", &[1.0, -1.0, -1.0, 1.0, 0.0].map(Some)),
        // Monotone in `a` but not linear: Pearson 0.88, Spearman 1.
        floats("curve", &[0.0, 0.1, 1.0, 10.0, 0.0].map(Some)),
        strings("label", &["p", "q", "r", "s", "t"].map(Some)),
    ]);
    let mut pearson = CorrelationThreshold::new().threshold(0.95);
    let out = fit_transform(&mut pearson, &train);
    assert_layout(&out, &["a", "b", "curve"], 5);
    assert_unchanged(&out, &train, &["a", "b", "curve"]);

    let mut spearman = CorrelationThreshold::new()
        .threshold(0.95)
        .method(CorrelationMethod::Spearman);
    assert_layout(&fit_transform(&mut spearman, &train), &["a", "b"], 5);
}

#[test]
fn datetime_features() {
    // Monday 2024-01-01, null, Saturday 2024-12-28 (day 363 of a leap year).
    let date = Series::new("date".into(), &[Some(19_723_i32), None, Some(20_085)])
        .cast(&DataType::Date)
        .unwrap();
    let seconds = 20_085_i64 * 86_400 + 13 * 3_600 + 45 * 60 + 30;
    let stamp = Series::new("stamp".into(), &[Some(seconds * 1_000), None, Some(0)])
        .cast(&DataType::Datetime(PolarsTimeUnit::Milliseconds, None))
        .unwrap();
    let df = frame(vec![
        date.into(),
        stamp.into(),
        floats("num", &[Some(1.0), NULL, Some(3.0)]),
    ]);
    let int = |name: &str, first: i32, last: i32| {
        Column::from(Series::new(name.into(), &[Some(first), None, Some(last)]))
    };

    let mut calendar = DatetimeFeatures::new().columns(&["date"]).components(&[
        DatetimeComponent::Year,
        DatetimeComponent::Month,
        DatetimeComponent::Day,
        DatetimeComponent::Weekday,
        DatetimeComponent::DayOfYear,
        DatetimeComponent::WeekOfYear,
        DatetimeComponent::Quarter,
        DatetimeComponent::IsWeekend,
    ]);
    let out = fit_transform(&mut calendar, &df);
    assert_layout(
        &out,
        &[
            "date",
            "stamp",
            "num",
            "date_year",
            "date_month",
            "date_day",
            "date_weekday",
            "date_day_of_year",
            "date_week_of_year",
            "date_quarter",
            "date_is_weekend",
        ],
        3,
    );
    assert_unchanged(&out, &df, &["date", "stamp", "num"]);
    assert_column(&out, &int("date_year", 2024, 2024));
    assert_column(&out, &int("date_month", 1, 12));
    assert_column(&out, &int("date_day", 1, 28));
    assert_column(&out, &int("date_weekday", 0, 5));
    assert_column(&out, &int("date_day_of_year", 1, 363));
    assert_column(&out, &int("date_week_of_year", 1, 52));
    assert_column(&out, &int("date_quarter", 1, 4));
    assert_floats(&out, "date_is_weekend", &[Some(0.0), NULL, Some(1.0)]);

    let mut clock = DatetimeFeatures::new().columns(&["stamp"]).components(&[
        DatetimeComponent::Hour,
        DatetimeComponent::Minute,
        DatetimeComponent::Second,
    ]);
    let out = fit_transform(&mut clock, &df);
    assert_column(&out, &int("stamp_hour", 13, 0));
    assert_column(&out, &int("stamp_minute", 45, 0));
    assert_column(&out, &int("stamp_second", 30, 0));
}

#[test]
fn duplicate_column_remover() {
    let train = frame(vec![
        floats("a", &[Some(1.0), NULL, Some(3.0)]),
        floats("copy", &[Some(1.0), NULL, Some(3.0)]),
        floats("filled", &[Some(1.0), Some(2.0), Some(3.0)]),
        ints("int", &[1, 2, 3]),
        strings("s", &[Some("p"), None, Some("q")]),
        strings("s_copy", &[Some("p"), None, Some("q")]),
    ]);
    let mut remover = DuplicateColumnRemover::new();
    let out = fit_transform(&mut remover, &train);
    assert_layout(&out, &["a", "filled", "int", "s"], 3);
    assert_unchanged(&out, &train, &["a", "filled", "int", "s"]);

    // A null now matches any value, so `filled` duplicates `a` as well.
    let mut lenient = DuplicateColumnRemover::new().consider_nulls(true);
    assert_layout(&fit_transform(&mut lenient, &train), &["a", "int", "s"], 3);
}

#[test]
fn expanding_aggregator() {
    let df = mixed_nulls();
    let y = |function| {
        let mut aggregator = ExpandingAggregator::new(&["y"], function);
        fit_transform(&mut aggregator, &df)
    };
    // y = [-4, null, 0, 2, 8, -2]
    let out = y(ExpandingFn::Sum);
    assert_layout(&out, &["id", "x", "y", "cat", "y_expanding_sum"], 6);
    assert_unchanged(&out, &df, &["id", "x", "y", "cat"]);
    let row = |v: [f64; 5]| {
        [
            Some(v[0]),
            NULL,
            Some(v[1]),
            Some(v[2]),
            Some(v[3]),
            Some(v[4]),
        ]
    };
    assert_floats(&out, "y_expanding_sum", &row([-4.0, -4.0, -2.0, 6.0, 4.0]));
    assert_floats(
        &y(ExpandingFn::Mean),
        "y_expanding_mean",
        &row([-4.0, -2.0, -2.0 / 3.0, 1.5, 0.8]),
    );
    assert_floats(
        &y(ExpandingFn::Min),
        "y_expanding_min",
        &row([-4.0, -4.0, -4.0, -4.0, -4.0]),
    );
    assert_floats(
        &y(ExpandingFn::Max),
        "y_expanding_max",
        &row([-4.0, 0.0, 2.0, 8.0, 8.0]),
    );
    // Population variances: 0, 4, 56/9, 75/4 and 84.8/5.
    assert_floats(
        &y(ExpandingFn::Std),
        "y_expanding_std",
        &row([0.0, 4.0, 56.0 / 9.0, 18.75, 16.96].map(f64::sqrt)),
    );

    let mut warmed_up = ExpandingAggregator::new(&["y"], ExpandingFn::Sum).min_periods(3);
    assert_floats(
        &fit_transform(&mut warmed_up, &df),
        "y_expanding_sum",
        &[NULL, NULL, NULL, Some(-2.0), Some(6.0), Some(4.0)],
    );
}

/// Every non-null value lands in exactly one bucket with weight `1` or `-1`,
/// and a null leaves its row empty.
#[track_caller]
fn assert_one_signed_bucket_per_value(
    out: &DataFrame,
    prefix: &str,
    buckets: usize,
    present: &[bool],
) {
    for (row, &present) in present.iter().enumerate() {
        let hits: Vec<f64> = (0..buckets)
            .map(|i| {
                let column = out.column(&format!("{prefix}hashed_{i}")).unwrap();
                column.f64().unwrap().get(row).unwrap()
            })
            .filter(|v| *v != 0.0)
            .collect();
        assert_eq!(hits.len(), usize::from(present), "row {row}: {hits:?}");
        assert!(hits.iter().all(|v| v.abs() == 1.0), "row {row}: {hits:?}");
    }
}

#[test]
fn feature_hasher() {
    let mut hasher = FeatureHasher::new(&["cat"], 8);
    let out = fit_transform(&mut hasher, &mixed_nulls());
    let names: Vec<String> = (0..8).map(|i| format!("hashed_{i}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    assert_layout(&out, &names, 6);
    assert_one_signed_bucket_per_value(&out, "", 8, &[true, true, true, false, true, true]);
    // Rows 0, 2 and 5 all hold "a".
    assert_eq!(out.get(0), out.get(2));
    assert_eq!(out.get(0), out.get(5));

    // No vocabulary: an unseen value hashes too, and "a" keeps its bucket.
    let fresh = frame(vec![strings("cat", &[Some("new"), Some("a"), None])]);
    let hashed = hasher.transform(fresh).unwrap();
    assert_one_signed_bucket_per_value(&hashed, "", 8, &[true, true, false]);
    assert_eq!(hashed.get(1), out.get(0));
}

#[test]
fn frequency_encoder() {
    let mut encoder = FrequencyEncoder::new();
    let out = fit_transform(&mut encoder, &mixed_nulls());
    assert_layout(&out, &["cat"], 6);
    assert_floats(
        &out,
        "cat",
        &[Some(0.6), Some(0.2), Some(0.6), NULL, Some(0.2), Some(0.6)],
    );

    let fresh = frame(vec![strings("cat", &[Some("c"), Some("new"), None])]);
    let out = encoder.transform(fresh).unwrap();
    assert_floats(&out, "cat", &[Some(0.2), Some(0.0), NULL]);
}

#[test]
fn interaction_features() {
    let df = mixed_nulls();
    let out = fit_transform(&mut InteractionFeatures::new(), &df);
    assert_layout(&out, &["id", "x", "y", "cat", "x_x_y"], 6);
    assert_unchanged(&out, &df, &["id", "x", "y", "cat"]);
    // A null in either factor gives a null product.
    let product = [Some(-4.0), NULL, NULL, Some(6.0), Some(32.0), Some(-10.0)];
    assert_floats(&out, "x_x_y", &product);

    let mut squares = InteractionFeatures::builder()
        .columns(&["y", "x"])
        .include_self_products(true)
        .build();
    let out = fit_transform(&mut squares, &df);
    assert_layout(&out, &["id", "x", "y", "cat", "y_x_y", "y_x_x", "x_x_x"], 6);
    assert_floats(&out, "y_x_x", &product);
    assert_floats(
        &out,
        "x_x_x",
        &[
            Some(1.0),
            Some(4.0),
            NULL,
            Some(9.0),
            Some(16.0),
            Some(25.0),
        ],
    );
}

#[test]
fn kbins_discretizer() {
    let df = mixed_nulls().select(["id", "x", "cat"]).unwrap();
    // Edges 1, 3, 5: a value on an inner edge belongs to the upper bin.
    let mut ordinal = KBinsDiscretizer::new().n_bins(2);
    let out = fit_transform(&mut ordinal, &df);
    assert_layout(&out, &["id", "x", "cat"], 6);
    assert_unchanged(&out, &df, &["id", "cat"]);
    assert_floats(
        &out,
        "x",
        &[Some(0.0), Some(0.0), NULL, Some(1.0), Some(1.0), Some(1.0)],
    );
    assert_eq!(ordinal.effective_bins("x"), Some(2));
    let fresh = frame(vec![floats(
        "x",
        &[Some(-50.0), Some(2.9), NULL, Some(50.0)],
    )]);
    let out = ordinal.transform(fresh).unwrap();
    assert_floats(&out, "x", &[Some(0.0), Some(0.0), NULL, Some(1.0)]);

    // One-hot replaces `x` in place, and a null row is all zeros.
    let mut one_hot = KBinsDiscretizer::new().n_bins(2).encode(EncodeMode::OneHot);
    let out = fit_transform(&mut one_hot, &df);
    assert_layout(&out, &["id", "x_bin_0", "x_bin_1", "cat"], 6);
    assert_floats(&out, "x_bin_0", &[1.0, 1.0, 0.0, 0.0, 0.0, 0.0].map(Some));
    assert_floats(&out, "x_bin_1", &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0].map(Some));

    // Equal-population edges ignore the outlier that would stretch equal-width
    // bins until everything else shares one.
    let skewed = frame(vec![floats("x", &[1.0, 2.0, 3.0, 4.0, 1000.0].map(Some))]);
    let mut quantile = KBinsDiscretizer::new()
        .n_bins(2)
        .strategy(BinStrategy::Quantile);
    let out = fit_transform(&mut quantile, &skewed);
    assert_floats(&out, "x", &[0.0, 0.0, 1.0, 1.0, 1.0].map(Some));
}

#[test]
fn log_transformer() {
    let df = frame(vec![
        floats("a", &[Some(1.0), NULL, Some(8.0), Some(1024.0)]),
        floats("b", &[Some(0.0), Some(E - 1.0), NULL, Some(E * E - 1.0)]),
        ints("id", &[1, 2, 3, 4]),
    ]);
    // The default method is log1p, which is defined at zero.
    let out = fit_transform(&mut LogTransformer::new(), &df);
    assert_layout(&out, &["a", "b", "id"], 4);
    assert_floats(&out, "b", &[Some(0.0), Some(1.0), NULL, Some(2.0)]);
    assert_unchanged(&out, &df, &["id"]);

    let mut log2 = LogTransformer::new()
        .columns(&["a"])
        .method(LogMethod::Log2);
    let out = fit_transform(&mut log2, &df);
    assert_floats(&out, "a", &[Some(0.0), NULL, Some(3.0), Some(10.0)]);
    assert_unchanged(&out, &df, &["b", "id"]);
}

#[test]
fn max_abs_scaler() {
    let df = mixed_nulls();
    let mut scaler = MaxAbsScaler::new();
    let out = fit_transform(&mut scaler, &df);
    assert_layout(&out, &["id", "x", "y", "cat"], 6);
    assert_unchanged(&out, &df, &["id", "cat"]);
    assert_floats(
        &out,
        "y",
        &[
            Some(-0.5),
            NULL,
            Some(0.0),
            Some(0.25),
            Some(1.0),
            Some(-0.25),
        ],
    );

    let fresh = frame(vec![
        floats("x", &[Some(10.0), NULL]),
        floats("y", &[Some(-16.0), Some(4.0)]),
    ]);
    let out = scaler.transform(fresh).unwrap();
    assert_floats(&out, "x", &[Some(2.0), NULL]);
    assert_floats(&out, "y", &[Some(-2.0), Some(0.5)]);

    // The largest magnitude can come from the minimum.
    let negative = frame(vec![floats("v", &[Some(-10.0), NULL, Some(5.0)])]);
    let out = fit_transform(&mut MaxAbsScaler::new(), &negative);
    assert_floats(&out, "v", &[Some(-1.0), NULL, Some(0.5)]);
}

#[test]
fn missing_indicator() {
    let df = mixed_nulls();
    let mut indicator = MissingIndicator::new(&["x", "cat"]);
    let out = fit_transform(&mut indicator, &df);
    assert_layout(
        &out,
        &["id", "x", "y", "cat", "x_missing", "cat_missing"],
        6,
    );
    assert_unchanged(&out, &df, &["id", "x", "y", "cat"]);
    assert_floats(&out, "x_missing", &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0].map(Some));
    assert_floats(
        &out,
        "cat_missing",
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0].map(Some),
    );
}

#[test]
fn outlier_clipper() {
    let df = mixed_nulls().select(["id", "x", "cat"]).unwrap();
    let fresh = frame(vec![
        ints("id", &[1, 2, 3, 4]),
        floats("x", &[Some(100.0), Some(-100.0), NULL, Some(4.5)]),
        strings("cat", &[None, None, None, None]),
    ]);
    let clip = |method| {
        let mut clipper = OutlierClipper::new().method(method);
        clipper.fit(df.clone()).unwrap();
        clipper.transform(fresh.clone()).unwrap()
    };

    // Quartiles 2 and 4, so the fences are 2 - 1.5 * 2 and 4 + 1.5 * 2.
    let out = clip(ClipMethod::IQR { k: 1.5 });
    assert_layout(&out, &["id", "x", "cat"], 4);
    assert_unchanged(&out, &fresh, &["id", "cat"]);
    assert_floats(&out, "x", &[Some(7.0), Some(-1.0), NULL, Some(4.5)]);

    // Mean 3 and population standard deviation sqrt(2).
    let out = clip(ClipMethod::ZScore { k: 1.0 });
    let (lo, hi) = (3.0 - SQRT_2, 3.0 + SQRT_2);
    assert_floats(&out, "x", &[Some(hi), Some(lo), NULL, Some(hi)]);
}

/// Both cases have a maximum-likelihood lambda that follows from symmetry.
#[test]
fn power_transformer() {
    // Yeo-Johnson maps `x -> -x` to `lambda -> 2 - lambda`, so symmetric data
    // gives lambda = 1, the identity.
    let symmetric = frame(vec![
        floats(
            "v",
            &[
                Some(-2.0),
                Some(-1.0),
                NULL,
                Some(0.0),
                Some(1.0),
                Some(2.0),
            ],
        ),
        ints("id", &[1, 2, 3, 4, 5, 6]),
    ]);
    let mut raw = PowerTransformer::new().standardize(false);
    let out = fit_transform(&mut raw, &symmetric);
    assert_layout(&out, &["v", "id"], 6);
    assert_unchanged(&out, &symmetric, &["id"]);
    let expected = [
        Some(-2.0),
        Some(-1.0),
        NULL,
        Some(0.0),
        Some(1.0),
        Some(2.0),
    ];
    assert_floats_within(&out, "v", &expected, 1e-5);

    // The default also divides by the population standard deviation, sqrt(2).
    let out = fit_transform(&mut PowerTransformer::new(), &symmetric);
    let standardized = expected.map(|v| v.map(|v| v / SQRT_2));
    assert_floats_within(&out, "v", &standardized, 1e-5);

    // Box-Cox on data whose logs are symmetric gives lambda = 0, the log.
    let log_symmetric = frame(vec![floats(
        "v",
        &[Some(1.0 / E), NULL, Some(1.0), Some(E)],
    )]);
    let mut box_cox = PowerTransformer::new()
        .method(PowerMethod::BoxCox)
        .standardize(false);
    let out = fit_transform(&mut box_cox, &log_symmetric);
    assert_floats_within(&out, "v", &[Some(-1.0), NULL, Some(0.0), Some(1.0)], 1e-5);
}

#[test]
fn quantile_transformer() {
    let df = mixed_nulls().select(["id", "x", "cat"]).unwrap();
    let mut uniform = QuantileTransformer::new().n_quantiles(5);
    let out = fit_transform(&mut uniform, &df);
    assert_layout(&out, &["id", "x", "cat"], 6);
    assert_unchanged(&out, &df, &["id", "cat"]);
    assert_floats(
        &out,
        "x",
        &[
            Some(0.0),
            Some(0.25),
            NULL,
            Some(0.5),
            Some(0.75),
            Some(1.0),
        ],
    );
    let values = [Some(1.5), Some(-10.0), NULL, Some(10.0)];
    let out = uniform
        .transform(frame(vec![floats("x", &values)]))
        .unwrap();
    assert_floats(&out, "x", &[Some(0.125), Some(0.0), NULL, Some(1.0)]);

    // Ranks 0.25, 0.5 and 0.75 through the standard normal inverse CDF.
    let mut normal = QuantileTransformer::new()
        .n_quantiles(5)
        .output_distribution(OutputDistribution::Normal);
    normal.fit(df).unwrap();
    let values = [Some(2.0), Some(3.0), NULL, Some(4.0)];
    let out = normal.transform(frame(vec![floats("x", &values)])).unwrap();
    let quartile = 0.674_489_750_196_081_7;
    assert_floats(
        &out,
        "x",
        &[Some(-quartile), Some(0.0), NULL, Some(quartile)],
    );
}

#[test]
fn rare_category_grouper() {
    let df = mixed_nulls();
    let mut grouper = RareCategoryGrouper::new()
        .columns(&["cat"])
        .threshold(Threshold::MinCount(2));
    let out = fit_transform(&mut grouper, &df);
    assert_layout(&out, &["id", "x", "y", "cat"], 6);
    assert_unchanged(&out, &df, &["id", "x", "y"]);
    let (a, other) = (Some("a"), Some("Other"));
    assert_column(&out, &strings("cat", &[a, other, a, None, other, a]));

    // `b` is common here, but it was rare in the training data.
    let fresh = frame(vec![strings("cat", &[Some("b"), Some("b"), a, None])]);
    let out = grouper.transform(fresh).unwrap();
    assert_column(&out, &strings("cat", &[other, other, a, None]));
}

#[test]
fn ratio_features() {
    let df = mixed_nulls();
    let mut ratios = RatioFeatures::new().include_reciprocal(true).epsilon(0.0);
    let out = fit_transform(&mut ratios, &df);
    assert_layout(&out, &["id", "x", "y", "cat", "x_div_y", "y_div_x"], 6);
    assert_unchanged(&out, &df, &["id", "x", "y", "cat"]);
    assert_floats(
        &out,
        "x_div_y",
        &[Some(-0.25), NULL, NULL, Some(1.5), Some(0.5), Some(-2.5)],
    );
    assert_floats(
        &out,
        "y_div_x",
        &[
            Some(-4.0),
            NULL,
            NULL,
            Some(2.0 / 3.0),
            Some(2.0),
            Some(-0.4),
        ],
    );

    // The default epsilon keeps a zero divisor finite.
    let zero = frame(vec![floats("p", &[Some(3.0)]), floats("q", &[Some(0.0)])]);
    let out = fit_transform(&mut RatioFeatures::new(), &zero);
    assert_floats_within(&out, "p_div_q", &[Some(3e12)], 1.0);
}

#[test]
fn robust_scaler() {
    let df = mixed_nulls();
    let mut scaler = RobustScaler::new();
    let out = fit_transform(&mut scaler, &df);
    assert_layout(&out, &["id", "x", "y", "cat"], 6);
    assert_unchanged(&out, &df, &["id", "cat"]);
    // x has median 3 and quartiles 2 and 4; y has 0, -2 and 2.
    assert_floats(
        &out,
        "x",
        &[
            Some(-1.0),
            Some(-0.5),
            NULL,
            Some(0.0),
            Some(0.5),
            Some(1.0),
        ],
    );
    assert_floats(
        &out,
        "y",
        &[
            Some(-1.0),
            NULL,
            Some(0.0),
            Some(0.5),
            Some(2.0),
            Some(-0.5),
        ],
    );

    let fresh = frame(vec![
        floats("x", &[Some(9.0), NULL]),
        floats("y", &[Some(-6.0), Some(4.0)]),
    ]);
    let out = scaler.transform(fresh).unwrap();
    assert_floats(&out, "x", &[Some(3.0), NULL]);
    assert_floats(&out, "y", &[Some(-1.5), Some(1.0)]);
}

#[test]
fn string_cleaner() {
    let df = frame(vec![
        strings(
            "city",
            &[
                Some("  New   York "),
                None,
                Some("BOSTON\t"),
                Some("St. Paul"),
            ],
        ),
        strings("raw", &[Some("  Keep "), None, Some("ME"), Some("")]),
        ints("id", &[1, 2, 3, 4]),
    ]);
    let mut cleaner = StringCleaner::new()
        .columns(&["city"])
        .trim()
        .collapse_internal_ws()
        .case_style(CaseStyle::Lower)
        // Runs after lower-casing, so the pattern is lower case too.
        .replace(r"^st\. ", "saint ");
    let out = fit_transform(&mut cleaner, &df);
    assert_layout(&out, &["city", "raw", "id"], 4);
    assert_unchanged(&out, &df, &["raw", "id"]);
    assert_column(
        &out,
        &strings(
            "city",
            &[Some("new york"), None, Some("boston"), Some("saint paul")],
        ),
    );
}

#[test]
fn winsorizer() {
    let df = mixed_nulls().select(["id", "x", "cat"]).unwrap();
    let mut winsorizer = Winsorizer::new().quantiles(0.25, 0.75);
    let out = fit_transform(&mut winsorizer, &df);
    assert_layout(&out, &["id", "x", "cat"], 6);
    assert_unchanged(&out, &df, &["id", "cat"]);
    assert_floats(
        &out,
        "x",
        &[Some(2.0), Some(2.0), NULL, Some(3.0), Some(4.0), Some(4.0)],
    );

    let fresh = frame(vec![floats("x", &[Some(100.0), Some(-100.0), NULL])]);
    let out = winsorizer.transform(fresh).unwrap();
    assert_floats(&out, "x", &[Some(4.0), Some(2.0), NULL]);
}
