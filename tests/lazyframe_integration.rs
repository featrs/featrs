//! Integration tests: lazy transforms must collect to the eager results.

use approx::assert_relative_eq;
use featrs::pipeline::{DataFrameTransformer, LazyPipeline, LazyTransformer, Pipeline};
use featrs::prelude::{Binarizer, LogMethod, LogTransformer, MinMaxScaler, StandardScaler};
use featrs::traits::{Error, FeatureNamesOut, Fit, FitLazy, Transform, TransformLazy};
use polars::prelude::{
    Column, DataFrame, DataType, IntoLazy, LazyFrame, NamedFrom, Series, col, lit,
};

const TOL: f64 = 1e-12;

fn frame(columns: Vec<Column>) -> DataFrame {
    let height = columns[0].len();
    DataFrame::new(height, columns).unwrap()
}

fn sample_frame() -> DataFrame {
    frame(vec![
        Column::from(Series::new("a".into(), &[1.0_f64, 2.5, -3.0, 4.75, 10.0])),
        Column::from(Series::new("b".into(), &[0.1_f64, 0.2, 0.3, 0.4, 0.5])),
        Column::from(Series::new("n".into(), &[1_i64, 2, 3, 4, 5])),
    ])
}

/// Compare names, order, dtypes, nulls and values. Floats must agree within `tol`.
fn assert_frames_close(actual: &DataFrame, expected: &DataFrame, tol: f64) {
    assert_eq!(
        actual.get_column_names(),
        expected.get_column_names(),
        "column names or order differ"
    );
    assert_eq!(actual.height(), expected.height(), "row counts differ");
    for name in expected.get_column_names() {
        let a = actual.column(name.as_str()).unwrap();
        let e = expected.column(name.as_str()).unwrap();
        assert_eq!(a.dtype(), e.dtype(), "dtype of '{name}' differs");
        if e.dtype() == &DataType::Float64 {
            let av = a.f64().unwrap();
            let ev = e.f64().unwrap();
            for (i, (x, y)) in av.iter().zip(ev.iter()).enumerate() {
                match (x, y) {
                    (None, None) => {}
                    (Some(x), Some(y)) if x.is_nan() && y.is_nan() => {}
                    (Some(x), Some(y)) => {
                        assert!((x - y).abs() <= tol, "'{name}' row {i}: {x} vs {y}");
                    }
                    _ => panic!("'{name}' row {i}: null mismatch {x:?} vs {y:?}"),
                }
            }
        } else {
            assert!(a.equals_missing(e), "'{name}' differs");
        }
    }
}

#[test]
fn standard_scaler_lazy_matches_eager() {
    let df = sample_frame();
    let mut scaler = StandardScaler::new();
    scaler.fit(df.clone()).unwrap();
    let eager = scaler.transform(df.clone()).unwrap();
    let lazy = scaler.transform_lazy(df.lazy()).unwrap().collect().unwrap();
    assert_frames_close(&lazy, &eager, TOL);
    assert_eq!(lazy.column("n").unwrap().dtype(), &DataType::Int64);
}

#[test]
fn min_max_scaler_lazy_matches_eager() {
    let df = sample_frame();
    let mut scaler = MinMaxScaler::new().feature_range((-1.0, 1.0));
    scaler.fit(df.clone()).unwrap();
    let eager = scaler.transform(df.clone()).unwrap();
    let lazy = scaler.transform_lazy(df.lazy()).unwrap().collect().unwrap();
    assert_frames_close(&lazy, &eager, TOL);
    assert_eq!(lazy.column("n").unwrap().dtype(), &DataType::Int64);
}

/// Regression for #496: a fitted `Float64` column literally named `*` must be
/// read as that column, not expanded by Polars' wildcard selector.
#[test]
fn min_max_scaler_literal_star_column_matches_eager() {
    let df = frame(vec![
        Column::from(Series::new("*".into(), &[2.0_f64, 4.0])),
        Column::from(Series::new("id".into(), &[3_i32, 6])),
    ]);
    let mut scaler = MinMaxScaler::new();
    scaler.fit(df.clone()).unwrap();
    let eager = scaler.transform(df.clone()).unwrap();
    let lazy = scaler.transform_lazy(df.lazy()).unwrap().collect().unwrap();

    assert_frames_close(&lazy, &eager, TOL);
    assert_eq!(lazy.get_column_names(), vec!["*", "id"]);
    assert_eq!(lazy.column("id").unwrap().dtype(), &DataType::Int32);
    assert_relative_eq!(
        lazy.column("*").unwrap().f64().unwrap().get(1).unwrap(),
        1.0,
        epsilon = TOL
    );
}

/// Regression for #496: the same literal-name path must hold for the other
/// fitted scaler, and an anchored-regex-shaped name is also a plain key.
#[test]
fn standard_scaler_literal_pattern_names_match_eager() {
    let df = frame(vec![
        Column::from(Series::new("^value$".into(), &[1.0_f64, 3.0])),
        Column::from(Series::new("id".into(), &[2_i64, 4])),
    ]);
    let mut scaler = StandardScaler::new();
    scaler.fit(df.clone()).unwrap();
    let eager = scaler.transform(df.clone()).unwrap();
    let lazy = scaler.transform_lazy(df.lazy()).unwrap().collect().unwrap();

    assert_frames_close(&lazy, &eager, TOL);
    assert_eq!(lazy.get_column_names(), vec!["^value$", "id"]);
}

#[test]
fn binarizer_lazy_matches_eager_with_nulls_and_nan() {
    let df = frame(vec![
        Column::from(Series::new(
            "x".into(),
            &[Some(0.5_f64), None, Some(f64::NAN), Some(2.0), Some(-1.0)],
        )),
        Column::from(Series::new("y".into(), &[1.0_f64, 2.0, 3.0, 4.0, 5.0])),
    ]);
    let mut binarizer = Binarizer::new(1.0);
    binarizer.fit(df.clone()).unwrap();
    let eager = binarizer.transform(df.clone()).unwrap();
    let lazy = binarizer
        .transform_lazy(df.lazy())
        .unwrap()
        .collect()
        .unwrap();

    assert_frames_close(&lazy, &eager, TOL);
    for out in [&lazy, &eager] {
        let x = out.column("x").unwrap();
        assert_eq!(x.dtype(), &DataType::Float64);
        let values: Vec<Option<f64>> = x.f64().unwrap().iter().collect();
        assert_eq!(values, vec![Some(0.0), None, None, Some(1.0), Some(0.0)]);
    }
}

#[test]
fn log_transformer_lazy_transforms_duplicate_columns_once() {
    let input = 2.0_f64.exp();
    let df = frame(vec![Series::new("x".into(), &[input]).into()]);
    let mut transformer = LogTransformer::new()
        .method(LogMethod::Ln)
        .columns(&["x", "x"]);

    transformer.fit_lazy(df.clone().lazy()).unwrap();
    let transformed = transformer
        .transform_lazy(df.lazy())
        .unwrap()
        .collect()
        .unwrap();
    let expected = frame(vec![Series::new("x".into(), &[2.0_f64]).into()]);
    assert_frames_close(&transformed, &expected, TOL);
}

#[test]
fn lazy_pipeline_matches_eager_pipeline() {
    let df = sample_frame();

    let eager_steps: Vec<(String, Box<dyn DataFrameTransformer>)> = vec![
        ("scale".into(), Box::new(StandardScaler::new())),
        ("bin".into(), Box::new(Binarizer::new(0.0))),
    ];
    let mut eager = Pipeline::new(eager_steps).unwrap();
    eager.fit(df.clone()).unwrap();
    let expected = eager.transform(df.clone()).unwrap();

    let lazy_steps: Vec<(String, Box<dyn LazyTransformer>)> = vec![
        ("scale".into(), Box::new(StandardScaler::new())),
        ("bin".into(), Box::new(Binarizer::new(0.0))),
    ];
    let mut lazy_pipeline = LazyPipeline::new(lazy_steps).unwrap();
    lazy_pipeline.fit_lazy(df.clone().lazy()).unwrap();
    let actual = lazy_pipeline
        .transform_lazy(df.clone().lazy())
        .unwrap()
        .collect()
        .unwrap();
    assert_frames_close(&actual, &expected, TOL);

    let input_names: Vec<String> = df
        .get_column_names()
        .iter()
        .map(|n| n.to_string())
        .collect();
    assert_eq!(
        lazy_pipeline.feature_names_out(&input_names).unwrap(),
        eager.feature_names_out(&input_names).unwrap()
    );
}

#[test]
fn fit_lazy_equals_fit() {
    let df = sample_frame();

    let mut standard_fit = StandardScaler::new();
    standard_fit.fit(df.clone()).unwrap();
    let mut standard_lazy = StandardScaler::new();
    standard_lazy.fit_lazy(df.clone().lazy()).unwrap();
    let a = standard_fit
        .transform_lazy(df.clone().lazy())
        .unwrap()
        .collect()
        .unwrap();
    let b = standard_lazy
        .transform_lazy(df.clone().lazy())
        .unwrap()
        .collect()
        .unwrap();
    assert_frames_close(&a, &b, TOL);

    let mut minmax_fit = MinMaxScaler::new();
    minmax_fit.fit(df.clone()).unwrap();
    let mut minmax_lazy = MinMaxScaler::new();
    minmax_lazy.fit_lazy(df.clone().lazy()).unwrap();
    let a = minmax_fit
        .transform_lazy(df.clone().lazy())
        .unwrap()
        .collect()
        .unwrap();
    let b = minmax_lazy
        .transform_lazy(df.lazy())
        .unwrap()
        .collect()
        .unwrap();
    assert_frames_close(&a, &b, TOL);
}

#[test]
fn not_fitted_errors() {
    let df = sample_frame();

    assert!(matches!(
        StandardScaler::new().transform_lazy(df.clone().lazy()),
        Err(Error::NotFitted(_))
    ));
    assert!(matches!(
        MinMaxScaler::new().transform_lazy(df.clone().lazy()),
        Err(Error::NotFitted(_))
    ));
    assert!(matches!(
        Binarizer::new(0.0).transform_lazy(df.clone().lazy()),
        Err(Error::NotFitted(_))
    ));
    assert!(matches!(
        LogTransformer::new()
            .method(LogMethod::Ln)
            .transform_lazy(df.clone().lazy()),
        Err(Error::NotFitted(_))
    ));

    let steps: Vec<(String, Box<dyn LazyTransformer>)> =
        vec![("scale".into(), Box::new(StandardScaler::new()))];
    let pipeline = LazyPipeline::new(steps).unwrap();
    assert!(matches!(
        pipeline.transform_lazy(df.lazy()),
        Err(Error::NotFitted(_))
    ));
}

#[test]
fn predicate_composes_with_lazy_transform() {
    let df = sample_frame();
    let mut scaler = StandardScaler::new();
    scaler.fit(df.clone()).unwrap();

    let predicate = col("a").gt(lit(2.0));
    let lazy = scaler
        .transform_lazy(df.clone().lazy().filter(predicate.clone()))
        .unwrap()
        .collect()
        .unwrap();

    let filtered = df.clone().lazy().filter(predicate).collect().unwrap();
    assert!(filtered.height() < df.height());
    let expected = scaler.transform(filtered).unwrap();
    assert_frames_close(&lazy, &expected, TOL);
}

fn lazy_err(result: Result<polars::prelude::LazyFrame, Error>) -> Error {
    match result {
        Ok(_) => panic!("expected an error, got a plan"),
        Err(e) => e,
    }
}

fn assert_rejects_int64_a(err: Error) {
    let text = err.to_string();
    assert!(
        matches!(err, Error::InvalidInput(_)),
        "expected InvalidInput, got {text}"
    );
    assert!(
        text.contains("column 'a' has dtype i64; expected Float64"),
        "{text}"
    );
}

#[test]
fn lazy_transforms_reject_non_float_columns() {
    let df = sample_frame();
    let ints = frame(vec![Column::from(Series::new(
        "a".into(),
        &[1_i64, 2, 3, 4, 5],
    ))]);

    let mut standard = StandardScaler::new();
    standard.fit(df.clone()).unwrap();
    assert!(standard.transform(ints.clone()).is_err());
    assert_rejects_int64_a(lazy_err(standard.transform_lazy(ints.clone().lazy())));

    let mut min_max = MinMaxScaler::new();
    min_max.fit(df.clone()).unwrap();
    assert!(min_max.transform(ints.clone()).is_err());
    assert_rejects_int64_a(lazy_err(min_max.transform_lazy(ints.clone().lazy())));

    let positives = frame(vec![Column::from(Series::new(
        "a".into(),
        &[0.5_f64, 1.0, 2.0],
    ))]);
    let mut log = LogTransformer::new();
    log.fit(positives).unwrap();
    assert!(log.transform(ints.clone()).is_err());
    assert_rejects_int64_a(lazy_err(log.transform_lazy(ints.clone().lazy())));

    let mut pipeline =
        LazyPipeline::new(vec![("scale".into(), Box::new(StandardScaler::new()))]).unwrap();
    pipeline.fit(df).unwrap();
    assert_rejects_int64_a(lazy_err(pipeline.transform_lazy(ints.lazy())));
}

#[test]
fn failed_fit_lazy_leaves_transformer_unfitted() {
    let df = sample_frame();
    let missing = df.clone().lazy().select([col("no_such_column")]);

    let mut scaler = StandardScaler::new();
    scaler.fit(df.clone()).unwrap();
    assert!(
        scaler.fit_lazy(missing.clone()).is_err(),
        "collect must fail"
    );
    assert!(matches!(
        scaler.transform(df.clone()),
        Err(Error::NotFitted(_))
    ));
    assert!(matches!(
        scaler.transform_lazy(df.clone().lazy()),
        Err(Error::NotFitted(_))
    ));

    let steps: Vec<(String, Box<dyn LazyTransformer>)> =
        vec![("scale".into(), Box::new(StandardScaler::new()))];
    let mut pipeline = LazyPipeline::new(steps).unwrap();
    pipeline.fit(df.clone()).unwrap();
    assert!(pipeline.fit_lazy(missing).is_err(), "collect must fail");
    assert!(matches!(
        pipeline.transform_lazy(df.lazy()),
        Err(Error::NotFitted(_))
    ));
}

/// #612: the lazy logarithm applies the eager per-value function, so the
/// results agree bit for bit (polars' `log(base)` is `ln(x) / ln(b)`, which
/// is off by one ulp for `log10(1000)` and `log2(10)`).
#[test]
fn log_transformer_lazy_is_bit_identical_to_eager() {
    let df = frame(vec![Column::from(Series::new(
        "x".into(),
        &[1000.0_f64, 8.0, 1e-3, 10.0, 0.5],
    ))]);
    for method in [
        LogMethod::Ln,
        LogMethod::Log1p,
        LogMethod::Log2,
        LogMethod::Log10,
        LogMethod::LogBase(3.0),
    ] {
        let mut transformer = LogTransformer::new().method(method);
        transformer.fit(df.clone()).unwrap();
        let eager = transformer.transform(df.clone()).unwrap();
        let lazy = transformer
            .transform_lazy(df.clone().lazy())
            .unwrap()
            .collect()
            .unwrap();
        assert!(lazy.equals_missing(&eager), "{method:?}: {lazy} vs {eager}");
    }
}

/// #611: `LogTransformer` and `Binarizer` take fitted column names literally
/// in their lazy plans, as the scalers do since #496: a column named like a
/// regex or `*` is transformed from itself and nothing else.
#[test]
fn log_and_binarizer_literal_pattern_names_match_eager() {
    let frames = [
        frame(vec![
            Column::from(Series::new("^x.*$".into(), &[1.0_f64, 2.0, 4.0])),
            Column::from(Series::new("x2".into(), &[3.0_f64, 9.0, 27.0])),
        ]),
        frame(vec![
            Column::from(Series::new("*".into(), &[1.0_f64, 2.0, 4.0])),
            Column::from(Series::new("y".into(), &[3.0_f64, 9.0, 27.0])),
        ]),
    ];
    for df in frames {
        let mut log = LogTransformer::new();
        log.fit(df.clone()).unwrap();
        let eager = log.transform(df.clone()).unwrap();
        let lazy = log
            .transform_lazy(df.clone().lazy())
            .unwrap()
            .collect()
            .unwrap();
        assert!(lazy.equals_missing(&eager), "log: {lazy} vs {eager}");

        let mut bin = Binarizer::new(2.0);
        bin.fit(df.clone()).unwrap();
        let eager = bin.transform(df.clone()).unwrap();
        let lazy = bin.transform_lazy(df.lazy()).unwrap().collect().unwrap();
        assert!(lazy.equals_missing(&eager), "binarizer: {lazy} vs {eager}");
    }
}

#[test]
fn lazy_scalers_reject_overflow_like_eager() {
    // Eager transform rejects a finite value whose scaled result overflows; the lazy plan
    // returned inf for it (issue #650). Now its collect fails too, and a null stays null.
    let one = |vals: &[f64]| frame(vec![Column::from(Series::new("x".into(), vals))]);
    let mut standard = StandardScaler::new();
    standard.fit(one(&[0.0, 1e-150])).unwrap();
    let mut min_max = MinMaxScaler::new();
    min_max.fit(one(&[0.0, 1e-300])).unwrap();
    let scalers: [&dyn Fn(DataFrame) -> (bool, bool); 2] = [
        &|x| {
            let lazy = standard.transform_lazy(x.clone().lazy()).unwrap().collect();
            (standard.transform(x).is_err(), lazy.is_err())
        },
        &|x| {
            let lazy = min_max.transform_lazy(x.clone().lazy()).unwrap().collect();
            (min_max.transform(x).is_err(), lazy.is_err())
        },
    ];
    for check in scalers {
        assert_eq!(check(one(&[1e200])), (true, true));
        assert_eq!(check(one(&[0.5e-300, f64::INFINITY])), (false, false));
    }
    let with_null = frame(vec![Column::from(Series::new(
        "x".into(),
        &[Some(1e-150), None],
    ))]);
    let lazy = standard
        .transform_lazy(with_null.clone().lazy())
        .unwrap()
        .collect()
        .unwrap();
    assert_frames_close(&lazy, &standard.transform(with_null).unwrap(), 0.0);
}

#[test]
fn wide_lazy_steps_add_a_bounded_number_of_plan_nodes() {
    // A step must not add a plan node per column: Polars plans a deep chain in
    // quadratic time and walks it recursively. Each step gets its own plan
    // here, because a debug build of Polars needs about 57 KiB of stack per
    // node and can overflow a 2 MiB test thread from 32 nodes.
    let df = wide_frame(100, |c| (0..7).map(|r| ((r * 3 + c) % 11) as f64).collect());
    let steps: [(&str, Box<dyn LazyTransformer>); 4] = [
        ("standard", Box::new(StandardScaler::new())),
        ("min_max", Box::new(MinMaxScaler::new())),
        ("log", Box::new(LogTransformer::new())),
        ("binary", Box::new(Binarizer::new(0.2))),
    ];
    for (name, mut step) in steps {
        step.fit(df.clone()).unwrap();
        let plan = step.transform_lazy(df.clone().lazy()).unwrap();
        let nodes = plan_nodes(&plan);
        assert!((16..32).contains(&nodes), "{name}: {nodes} plan nodes");
        let expected = step.transform(df.clone()).unwrap();
        assert_frames_close(&plan.collect().unwrap(), &expected, 0.0);
    }
}

/// `count` columns named `c0`, `c1`, ... with values made by `values`.
fn wide_frame(count: usize, values: impl Fn(usize) -> Vec<f64>) -> DataFrame {
    frame(
        (0..count)
            .map(|c| Column::from(Series::new(format!("c{c}").into(), values(c))))
            .collect(),
    )
}

/// The number of `WITH_COLUMNS` nodes in the plan.
fn plan_nodes(plan: &LazyFrame) -> usize {
    plan.describe_plan()
        .unwrap()
        .matches("WITH_COLUMNS")
        .count()
}

#[test]
fn filtered_out_rows_do_not_fail_a_wide_lazy_scaler() {
    // `c1` overflows in row 0 only, and the filter on `c0` drops that row.
    // Polars runs the filter before `c1` is scaled, as long as `c1` does not
    // share a plan node with `c0`.
    let train = wide_frame(40, |c| match c {
        1 => vec![0.0, 1e-150],
        _ => vec![0.0, 1.0],
    });
    let bad = wide_frame(40, |c| match c {
        0 => vec![-5.0, 1.0, 1.0],
        1 => vec![1e300, 0.0, 1e-150],
        _ => vec![0.0, 0.5, 1.0],
    });
    let steps: [Box<dyn LazyTransformer>; 2] = [
        Box::new(StandardScaler::new()),
        Box::new(MinMaxScaler::new()),
    ];
    for mut step in steps {
        step.fit(train.clone()).unwrap();
        let scaled = step.transform_lazy(bad.clone().lazy()).unwrap();
        assert!(scaled.clone().collect().is_err());
        let kept = scaled.filter(col("c0").gt(lit(0.0))).collect().unwrap();
        let expected = step.transform(bad.slice(1, 2)).unwrap();
        assert_frames_close(&kept, &expected, 0.0);
    }
}

#[test]
fn lazy_scalers_share_plan_nodes_only_when_no_column_can_overflow() {
    // A spread below 1 can take a value near `f64::MAX` out of range.
    let train = wide_frame(40, |_| vec![0.0, 0.5]);
    let mut scaler = StandardScaler::new();
    scaler.fit(train.clone()).unwrap();
    let nodes = |x: LazyFrame| plan_nodes(&scaler.transform_lazy(x).unwrap());

    // The values are at hand and small, also after a filter or a slice.
    assert_eq!(nodes(train.clone().lazy()), 20);
    let filtered = train.clone().lazy().filter(col("c3").gt(lit(0.1)));
    assert_eq!(nodes(filtered.slice(0, 1)), 20);
    // One column holds a value that overflows, so it starts a node of its own.
    let with_large = wide_frame(40, |c| vec![0.0, if c == 7 { f64::MAX } else { 0.5 }]);
    assert_eq!(nodes(with_large.lazy()), 21);
    // A long frame gains nothing from sharing, and a filter could run later.
    let long = wide_frame(40, |_| vec![0.5; 40 * 256 + 1]);
    assert_eq!(nodes(long.clone().lazy()), 40);
    let mut unit = StandardScaler::new().with_std(false);
    unit.fit(train.clone()).unwrap();
    let twice = unit.transform_lazy(long.lazy()).unwrap();
    assert_eq!(nodes(twice), 2 * 40);
    // Nothing is known about a computed column.
    let computed = train.clone().lazy().with_columns([col("c0") * lit(2.0)]);
    assert_eq!(nodes(computed), 1 + 40);

    // A pipeline carries the bounds from step to step.
    let steps: Vec<(String, Box<dyn LazyTransformer>)> = vec![
        ("standard".into(), Box::new(StandardScaler::new())),
        ("min_max".into(), Box::new(MinMaxScaler::new())),
        ("again".into(), Box::new(StandardScaler::new())),
    ];
    let mut pipeline = LazyPipeline::new(steps).unwrap();
    pipeline.fit(train.clone()).unwrap();
    let plan = pipeline.transform_lazy(train.lazy()).unwrap();
    assert_eq!(plan_nodes(&plan), 3 * 20);
}

#[test]
fn filter_moves_below_unrelated_lazy_columns() {
    // The step stays split into several plan nodes, so Polars can apply a later
    // filter on `a` before it scales `b`.
    let df = sample_frame();
    let mut scaler = StandardScaler::new();
    scaler.fit(df.clone()).unwrap();
    let plan = scaler
        .transform_lazy(df.lazy())
        .unwrap()
        .filter(col("a").gt(lit(0.0)))
        .describe_optimized_plan()
        .unwrap();
    let (above, below) = plan.split_once("FILTER").unwrap();
    assert!(above.contains("WITH_COLUMNS"), "{plan}");
    assert!(below.contains("WITH_COLUMNS"), "{plan}");
}

#[test]
fn lazy_scalers_report_the_first_overflowing_column() {
    // Every column overflows, the first one only in its last row, so a plan
    // that evaluated the columns in parallel would report a later one.
    let train = wide_frame(64, |_| vec![0.0, 1e-150]);
    let bad = wide_frame(64, |c| {
        let mut values = vec![if c == 0 { 0.0 } else { 1e300 }; 2000];
        values[1999] = 1e300;
        values
    });
    let mut standard = StandardScaler::new();
    standard.fit(train.clone()).unwrap();
    let mut min_max = MinMaxScaler::new();
    min_max.fit(train.clone()).unwrap();
    // Polars merges the scaler's other columns into the log step's plan node.
    let log = LogTransformer::new().columns(&["c5"]);
    let steps: Vec<(String, Box<dyn LazyTransformer>)> = vec![
        ("log".into(), Box::new(log)),
        ("scale".into(), Box::new(MinMaxScaler::new())),
    ];
    let mut pipeline = LazyPipeline::new(steps).unwrap();
    pipeline.fit(train).unwrap();
    for _ in 0..20 {
        let plans = [
            standard.transform_lazy(bad.clone().lazy()).unwrap(),
            min_max.transform_lazy(bad.clone().lazy()).unwrap(),
            pipeline.transform_lazy(bad.clone().lazy()).unwrap(),
        ];
        for plan in plans {
            let err = plan.collect().unwrap_err().to_string();
            assert!(err.contains("column 'c0'"), "{err}");
        }
    }
}
