//! Numerical edge-case harness: every transformer against every edge frame.
//!
//! The audit behind #185 probed the transformers by hand against a dozen edge
//! frames. This suite keeps that probe as a committed test, so the classes it
//! found (tiny magnitudes collapsing to "constant", huge magnitudes
//! overflowing) cannot come back unnoticed.
//!
//! Every transformer in [`catalog`] runs against:
//!
//! - the fixed frames from [`edge_frames`]: `vary5`, `tiny` (~1e-300), `huge`
//!   (~1e300), `nearconst`, `zerorange`, `allnull`, `naninf`
//!   (`[1, NaN, 3, inf, 5]`), `mixedsign`, plus string and date frames;
//! - generated frames from the strategies in `src/property_test_support.rs`:
//!   values scaled into the tiny and huge ranges, near-constant columns,
//!   finite values of any magnitude, and cells mixing nulls, `NaN` and `±Inf`.
//!
//! Each run checks three invariants:
//!
//! 1. `fit` and `transform` never panic (checked with `catch_unwind`).
//! 2. An input with no `NaN` or `±Inf` gives an output with no `NaN` or `±Inf`,
//!    or a descriptive [`Error`]. Nulls are allowed: they are how the crate
//!    reports an undefined value (a lag's first row, a zero denominator).
//! 3. A frame of `Float64` columns comes back as `Float64` columns.
//!
//! [`PINNED`] records what each numeric transformer does today with a
//! constant column, an all-null column and a tiny-magnitude column, so a
//! change to that behaviour has to update the table on purpose.
//!
//! Cases where a transformer breaks invariant 2 today are listed in
//! [`known_gap`], each with a `// Known gap:` comment.

#[path = "../src/property_test_support.rs"]
mod property_test_support;

use std::panic::{AssertUnwindSafe, catch_unwind};

use featrs::prelude::*;
use polars::prelude::*;
use proptest::prelude::*;
use proptest::strategy::Strategy;
use proptest::test_runner::RngSeed;

use property_test_support::{
    any_finite_value, dataframe_from_values, huge_value, near_constant_value, tiny_value,
    wild_value,
};

/// A supervised transformer, boxed so it fits next to the unsupervised ones.
trait Supervised:
    FitSupervised<DataFrame, DataFrame, Output = ()> + Transform<DataFrame, Output = DataFrame>
{
}

impl<T> Supervised for T where
    T: FitSupervised<DataFrame, DataFrame, Output = ()> + Transform<DataFrame, Output = DataFrame>
{
}

enum Model {
    Unsupervised(Box<dyn DataFrameTransformer>),
    Supervised(Box<dyn Supervised>),
}

struct Case {
    name: &'static str,
    make: fn() -> Model,
    /// `false` when the transformer is documented to turn finite input into
    /// `NaN` or `±Inf`, so invariant 2 does not apply.
    finite: bool,
}

fn u(t: impl DataFrameTransformer + 'static) -> Model {
    Model::Unsupervised(Box::new(t))
}

fn s(t: impl Supervised + 'static) -> Model {
    Model::Supervised(Box::new(t))
}

macro_rules! cases {
    ($($name:literal => $make:expr),* $(,)?) => {
        vec![$(Case { name: $name, make: || $make, finite: true }),*]
    };
}

/// Every transformer family, configured for the frames' column names: `a`
/// and `b` (numeric), `s` (categorical strings), `t` (text), `d` (dates).
fn catalog() -> Vec<Case> {
    let mut cases = cases![
        // Scalers.
        "StandardScaler" => u(StandardScaler::new()),
        "MinMaxScaler" => u(MinMaxScaler::new()),
        "RobustScaler" => u(RobustScaler::new()),
        "MaxAbsScaler" => u(MaxAbsScaler::new()),
        "AutoScaler" => u(AutoScaler::new()),
        // Power, quantile and log transforms.
        "PowerTransformer(YeoJohnson)" => u(PowerTransformer::new()),
        "PowerTransformer(BoxCox)" => u(PowerTransformer::new().method(PowerMethod::BoxCox)),
        "QuantileTransformer(Uniform)" => u(QuantileTransformer::new().n_quantiles(5)),
        "QuantileTransformer(Normal)" => u(
            QuantileTransformer::new()
                .n_quantiles(5)
                .output_distribution(OutputDistribution::Normal)
        ),
        "LogTransformer(Log1p)" => u(LogTransformer::new()),
        "LogTransformer(Log10)" => u(LogTransformer::new().method(LogMethod::Log10)),
        // Imputers.
        "SimpleImputer(Mean)" => u(SimpleImputer::mean()),
        "SimpleImputer(Median)" => u(SimpleImputer::median()),
        "SimpleImputer(MostFrequent)" => u(SimpleImputer::most_frequent()),
        "SimpleImputer(Constant)" => u(SimpleImputer::constant(0.0)),
        "AutoImputer" => u(AutoImputer::new()),
        "MissingIndicator" => u(MissingIndicator::all()),
        // Encoders.
        "OneHotEncoder" => u(OneHotEncoder::new()),
        "LabelEncoder" => u(LabelEncoder::new()),
        "OrdinalEncoder" => u(OrdinalEncoder::new()),
        "CountEncoder" => u(CountEncoder::new()),
        "FrequencyEncoder" => u(FrequencyEncoder::new()),
        "BinaryEncoder" => u(BinaryEncoder::new()),
        "FeatureHasher" => u(FeatureHasher::new(&["s"], 4)),
        "TargetEncoder" => s(TargetEncoder::new()),
        "LeaveOneOutEncoder" => s(LeaveOneOutEncoder::new()),
        "RareCategoryGrouper" => u(
            RareCategoryGrouper::new()
                .columns(&["s"])
                .threshold(Threshold::MinCount(2))
        ),
        "StringCleaner" => u(StringCleaner::new().columns(&["s"]).trim()),
        // Discretizers and the binarizer.
        "KBinsDiscretizer(Uniform)" => u(KBinsDiscretizer::new().n_bins(3).strategy(BinStrategy::Uniform)),
        "KBinsDiscretizer(Quantile)" => u(KBinsDiscretizer::new().n_bins(3).strategy(BinStrategy::Quantile)),
        "KBinsDiscretizer(KMeans)" => u(KBinsDiscretizer::new().n_bins(3).strategy(BinStrategy::KMeans)),
        "KBinsDiscretizer(OneHot)" => u(KBinsDiscretizer::new().n_bins(3).encode(EncodeMode::OneHot)),
        "Binarizer" => u(Binarizer::new(0.0)),
        // Normalizer.
        "Normalizer(L1)" => u(Normalizer::l1()),
        "Normalizer(L2)" => u(Normalizer::l2()),
        "Normalizer(Max)" => u(Normalizer::max()),
        // Outlier clipping.
        "OutlierClipper(IQR)" => u(OutlierClipper::new()),
        "OutlierClipper(ZScore)" => u(OutlierClipper::new().method(ClipMethod::ZScore { k: 3.0 })),
        "OutlierClipper(MAD)" => u(OutlierClipper::new().method(ClipMethod::MAD { k: 3.0 })),
        "Winsorizer" => u(Winsorizer::new()),
        // Feature selection.
        "VarianceThreshold" => u(VarianceThreshold::new(0.0)),
        "CorrelationThreshold(Pearson)" => u(CorrelationThreshold::new().threshold(0.9)),
        "CorrelationThreshold(Spearman)" => u(
            CorrelationThreshold::new()
                .threshold(0.9)
                .method(CorrelationMethod::Spearman)
        ),
        "SelectKBest(FRegression)" => s(SelectKBest::new(1, Box::new(FRegression::new()))),
        "SelectKBest(FClassif)" => s(SelectKBest::new(1, Box::new(FClassif::new()))),
        "SelectPercentile" => s(
            SelectPercentile::new()
                .percentile(50.0)
                .score_func(Box::new(FRegression::new()))
        ),
        "MutualInformation(Regression)" => s(MutualInformationSelector::new().k(1).task(MITask::Regression)),
        "MutualInformation(Classification)" => s(
            MutualInformationSelector::new()
                .k(1)
                .task(MITask::Classification)
        ),
        "ConstantColumnRemover" => u(ConstantColumnRemover::new()),
        "DuplicateColumnRemover" => u(DuplicateColumnRemover::new()),
        // Generated features.
        "PolynomialFeatures" => u(PolynomialFeatures::new(2).unwrap()),
        "InteractionFeatures" => u(InteractionFeatures::new()),
        "RatioFeatures" => u(RatioFeatures::new()),
        // Time series.
        "Lagger" => u(Lagger::new(&["a"], &[1])),
        "Rolling(Mean)" => u(RollingAggregator::new(&["a"], 2, RollingFn::Mean)),
        "Rolling(Std)" => u(RollingAggregator::new(&["a"], 2, RollingFn::Std)),
        "Rolling(Sum)" => u(RollingAggregator::new(&["a"], 2, RollingFn::Sum)),
        "Rolling(Min)" => u(RollingAggregator::new(&["a"], 2, RollingFn::Min)),
        "Expanding(Mean)" => u(ExpandingAggregator::new(&["a"], ExpandingFn::Mean)),
        "Expanding(Sum)" => u(ExpandingAggregator::new(&["a"], ExpandingFn::Sum)),
        "Expanding(Std)" => u(ExpandingAggregator::new(&["a"], ExpandingFn::Std)),
        "EWMA(Mean)" => u(ExponentiallyWeightedMovingAverage::new(&["a"], EWMASmoothing::Alpha(0.5))),
        "EWMA(Std)" => u(
            ExponentiallyWeightedMovingAverage::new(&["a"], EWMASmoothing::Alpha(0.5))
                .statistic(EWMAStatistic::Std)
        ),
        "EWMA(Var)" => u(
            ExponentiallyWeightedMovingAverage::new(&["a"], EWMASmoothing::Alpha(0.5))
                .statistic(EWMAStatistic::Var)
        ),
        "Difference(Diff)" => u(Difference::diff(&["a"], 1)),
        "Difference(PctChange)" => u(Difference::pct_change(&["a"], 1)),
        "CyclicalEncoder" => u(CyclicalEncoder::new(&["a"], 24)),
        // Dates.
        "DatetimeFeatures" => u(DatetimeFeatures::new()),
        "TimeSince" => u(TimeSince::new()),
        "HolidayEncoder" => u(HolidayEncoder::new()),
        // Text.
        "CountVectorizer" => u(CountVectorizer::new().column("t")),
        "TFIDFVectorizer" => u(TFIDFVectorizer::new().column("t")),
        "CharacterNGramVectorizer" => u(CharacterNGramVectorizer::new().column("t")),
        "AutoTypeDetector" => u(AutoTypeDetector::new()),
    ];
    // `check_positive(false)` is documented to turn out-of-domain values into
    // `NaN`/`-Inf` "via standard f64 semantics", so it only joins the
    // no-panic and dtype checks.
    cases.push(Case {
        name: "LogTransformer(Ln,unchecked)",
        make: || {
            u(LogTransformer::new()
                .method(LogMethod::Ln)
                .check_positive(false))
        },
        finite: false,
    });
    cases
}

/// Cases that break invariant 2 today: finite input whose true result is
/// beyond `f64::MAX`, returned as `±inf` instead of a descriptive error. The
/// PR that adds this harness lists them under "Known gaps found".
///
/// Only the frames that can hold such values are excused: `huge` (~1e300),
/// `any_magnitude` (subnormal to ~1e308 in one column) and `wild` (the same,
/// plus `f64::MAX`, when the generated cells happen to be finite).
fn known_gap(case: &str, frame: &str) -> bool {
    match (case, frame) {
        // Known gap: PolynomialFeatures squares and products of |x| above ~1.3e154 overflow to ±inf.
        ("PolynomialFeatures", "huge" | "any_magnitude" | "wild") => true,
        // Known gap: InteractionFeatures products of |x| above ~1.3e154 overflow to ±inf.
        ("InteractionFeatures", "huge" | "any_magnitude" | "wild") => true,
        // Known gap: EWMA(Var) of values ~1e300 overflows to +inf.
        ("EWMA(Var)", "huge" | "any_magnitude" | "wild") => true,
        // Known gap: RatioFeatures divides a huge numerator by a tiny denominator and overflows to ±inf.
        ("RatioFeatures", "any_magnitude" | "wild") => true,
        // Known gap: Difference(PctChange) divides a huge change by a tiny previous value and overflows to ±inf.
        ("Difference(PctChange)", "any_magnitude" | "wild") => true,
        // Known gap: RobustScaler divides an outlier near 1e308 by a tiny IQR and overflows to ±inf.
        ("RobustScaler", "any_magnitude" | "wild") => true,
        // Known gap: Rolling(Sum), Expanding(Sum) and Difference(Diff) of values near f64::MAX overflow to ±inf.
        ("Rolling(Sum)" | "Expanding(Sum)" | "Difference(Diff)", "any_magnitude" | "wild") => true,
        _ => false,
    }
}

fn f64s(name: &str, v: &[f64]) -> Column {
    Column::from(Series::new(name.into(), v))
}

fn numeric(a: &[f64], b: &[f64]) -> DataFrame {
    DataFrame::new(a.len(), vec![f64s("a", a), f64s("b", b)]).unwrap()
}

fn scaled(v: &[f64], k: f64) -> Vec<f64> {
    v.iter().map(|x| x * k).collect()
}

fn strings(s: &[Option<&str>], t: &[Option<&str>]) -> DataFrame {
    DataFrame::new(
        s.len(),
        vec![
            Column::from(Series::new("s".into(), s)),
            Column::from(Series::new("t".into(), t)),
        ],
    )
    .unwrap()
}

fn dates(days: &[Option<i32>]) -> DataFrame {
    let d = Series::new("d".into(), days).cast(&DataType::Date).unwrap();
    DataFrame::new(days.len(), vec![Column::from(d)]).unwrap()
}

const VARY_A: [f64; 5] = [1.0, 2.0, 3.0, 4.0, 5.0];
const VARY_B: [f64; 5] = [2.0, 4.0, 1.0, 5.0, 3.0];

/// The audit's edge frames, five rows each.
fn edge_frames() -> Vec<(&'static str, DataFrame)> {
    let e = f64::EPSILON;
    let null = [None::<f64>; 5];
    vec![
        ("vary5", numeric(&VARY_A, &VARY_B)),
        (
            "tiny",
            numeric(&scaled(&VARY_A, 1e-300), &scaled(&VARY_B, 1e-300)),
        ),
        (
            "huge",
            numeric(&scaled(&VARY_A, 1e300), &scaled(&VARY_B, 1e300)),
        ),
        (
            "nearconst",
            numeric(
                &[1.0, 1.0 + e, 1.0, 1.0 + 2.0 * e, 1.0],
                &[1.0 + e, 1.0, 1.0 + 2.0 * e, 1.0, 1.0],
            ),
        ),
        ("zerorange", numeric(&[7.0; 5], &[0.0; 5])),
        (
            "allnull",
            DataFrame::new(
                5,
                vec![
                    Column::from(Series::new("a".into(), &null)),
                    Column::from(Series::new("b".into(), &null)),
                ],
            )
            .unwrap(),
        ),
        (
            "naninf",
            numeric(
                &[1.0, f64::NAN, 3.0, f64::INFINITY, 5.0],
                &[5.0, f64::NEG_INFINITY, f64::NAN, 2.0, 1.0],
            ),
        ),
        (
            "mixedsign",
            numeric(&[-2.0, -1.0, 0.0, 1.0, 2.0], &[3.0, -4.0, 5.0, -6.0, 0.0]),
        ),
        (
            "strings",
            strings(
                &[
                    Some("red"),
                    Some("blue"),
                    Some("red"),
                    Some("green"),
                    Some("blue"),
                ],
                &[
                    Some("the cat sat"),
                    Some("a dog ran"),
                    Some("the cat ran"),
                    Some(""),
                    Some("dog"),
                ],
            ),
        ),
        // `LabelEncoder` takes exactly one column, which no other frame has.
        (
            "labels",
            DataFrame::new(
                5,
                vec![Column::from(Series::new(
                    "s".into(),
                    &[Some("red"), Some("blue"), Some("red"), None, Some("green")],
                ))],
            )
            .unwrap(),
        ),
        (
            "strings_degenerate",
            strings(
                &[Some(""), None, Some(""), Some("  "), None],
                &[None, None, Some(""), Some(" "), None],
            ),
        ),
        (
            "dates",
            dates(&[
                Some(19_723),
                Some(19_724),
                Some(19_725),
                Some(19_726),
                Some(19_727),
            ]),
        ),
        // 0001-01-01, a null, the epoch, 9999-12-31.
        (
            "dates_extreme",
            dates(&[Some(-719_162), None, Some(0), Some(2_932_896), Some(0)]),
        ),
    ]
}

/// A binary target with one row per feature row, for the supervised cases.
fn target(height: usize) -> DataFrame {
    let y: Vec<f64> = (0..height).map(|i| (i % 2) as f64).collect();
    DataFrame::new(height, vec![f64s("y", &y)]).unwrap()
}

enum Outcome {
    Panic(String),
    FitErr(Error),
    TransformErr(Error),
    Ok(DataFrame),
}

/// Fit and transform `df` with a fresh instance of `case`, catching panics.
fn run(case: &Case, df: &DataFrame) -> Outcome {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let mut model = (case.make)();
        let fit = match &mut model {
            Model::Unsupervised(t) => t.fit(df.clone()),
            Model::Supervised(t) => t.fit(df.clone(), target(df.height())),
        };
        if let Err(e) = fit {
            return Outcome::FitErr(e);
        }
        let out = match &model {
            Model::Unsupervised(t) => t.transform(df.clone()),
            Model::Supervised(t) => t.transform(df.clone()),
        };
        match out {
            Ok(out) => Outcome::Ok(out),
            Err(e) => Outcome::TransformErr(e),
        }
    }));
    result.unwrap_or_else(|payload| {
        let msg = payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default();
        Outcome::Panic(msg)
    })
}

/// The non-null values of every float column in `df`, with the column name.
fn float_values(df: &DataFrame) -> Vec<(String, f64)> {
    df.columns()
        .iter()
        .filter(|c| c.dtype().is_float())
        .flat_map(|c| {
            let values = c.cast(&DataType::Float64).unwrap();
            let values: Vec<f64> = values.f64().unwrap().iter().flatten().collect();
            values.into_iter().map(|v| (c.name().to_string(), v))
        })
        .collect()
}

fn all_finite(df: &DataFrame) -> bool {
    float_values(df).iter().all(|(_, v)| v.is_finite())
}

fn all_float64(df: &DataFrame) -> bool {
    df.width() > 0 && df.columns().iter().all(|c| c.dtype() == &DataType::Float64)
}

/// Run `case` on `df` and return every broken invariant as a message.
fn violations(case: &Case, frame: &str, df: &DataFrame) -> Vec<String> {
    let outcome = run(case, df);
    let out = match outcome {
        Outcome::Panic(msg) => return vec![format!("{} panicked on {frame}: {msg}", case.name)],
        Outcome::FitErr(_) | Outcome::TransformErr(_) => return Vec::new(),
        Outcome::Ok(out) => out,
    };
    let mut found = Vec::new();
    let finite_expected = case.finite && all_finite(df) && !known_gap(case.name, frame);
    if finite_expected
        && let Some((col, v)) = float_values(&out).into_iter().find(|(_, v)| !v.is_finite())
    {
        found.push(format!(
            "{} turned finite {frame} input into {v} in column '{col}'",
            case.name
        ));
    }
    let wrong_dtype = out
        .columns()
        .iter()
        .find(|c| c.dtype() != &DataType::Float64);
    if all_float64(df)
        && let Some(c) = wrong_dtype
    {
        found.push(format!(
            "{} returned column '{}' as {} for Float64 {frame} input",
            case.name,
            c.name(),
            c.dtype()
        ));
    }
    found
}

fn assert_no_violations(frame: &str, df: &DataFrame) {
    let found: Vec<String> = catalog()
        .iter()
        .flat_map(|case| violations(case, frame, df))
        .collect();
    assert!(found.is_empty(), "{}", found.join("\n"));
}

#[test]
fn fixed_edge_frames_hold_every_invariant() {
    for (frame, df) in edge_frames() {
        assert_no_violations(frame, &df);
    }
}

/// A transformer that errors on every fixed frame is checked against nothing,
/// because `violations` treats a fit or transform error as a pass. Every case
/// must succeed on at least one fixed frame.
#[test]
fn every_transformer_succeeds_on_some_fixed_frame() {
    let frames = edge_frames();
    let never: Vec<&str> = catalog()
        .iter()
        .filter(|case| {
            !frames
                .iter()
                .any(|(_, df)| matches!(run(case, df), Outcome::Ok(_)))
        })
        .map(|case| case.name)
        .collect();
    assert!(
        never.is_empty(),
        "these transformers never fit and transform on a fixed frame, so the \
         harness checks nothing for them: {never:?}"
    );
}

fn error_kind(e: &Error) -> &'static str {
    match e {
        Error::InvalidInput(_) => "InvalidInput",
        Error::NotFitted(_) => "NotFitted",
        Error::Computation(_) => "Computation",
    }
}

/// How output column `name` relates to the input column of that name, if
/// there is one.
fn describe_column(name: &str, input: &DataFrame, out: &DataFrame) -> String {
    let Ok(col) = out.column(name) else {
        return "dropped".into();
    };
    if col.null_count() == col.len() {
        return "all null".into();
    }
    if input.column(name).is_ok_and(|i| i.equals_missing(col)) {
        return "unchanged".into();
    }
    let Ok(values) = col.cast(&DataType::Float64) else {
        return format!("as {}", col.dtype());
    };
    let values: Vec<f64> = values.f64().unwrap().iter().flatten().collect();
    let nulls = match col.null_count() {
        0 => String::new(),
        n => format!(" after {n} null"),
    };
    if values.windows(2).all(|w| w[0] == w[1]) {
        format!("= {}{nulls}", values[0])
    } else {
        format!("varies{nulls}")
    }
}

/// Column `a`, plus the first column the transformer added, if any.
fn describe_output(input: &DataFrame, out: &DataFrame) -> String {
    let mut text = format!("a {}", describe_column("a", input, out));
    let added = out
        .get_column_names()
        .into_iter()
        .find(|n| input.column(n.as_str()).is_err());
    if let Some(added) = added {
        let summary = describe_column(added.as_str(), input, out);
        text.push_str(&format!(", +{added} {summary}"));
    }
    text
}

fn describe(input: &DataFrame, outcome: &Outcome) -> String {
    match outcome {
        Outcome::Panic(_) => "panic".into(),
        Outcome::FitErr(e) => format!("fit error {}", error_kind(e)),
        Outcome::TransformErr(e) => format!("transform error {}", error_kind(e)),
        Outcome::Ok(out) => format!("ok, {}", describe_output(input, out)),
    }
}

/// What each numeric transformer does today with a constant column
/// (`zerorange`: `a = 7`, `b = 0`), an all-null column (`allnull`) and a
/// column with genuine spread at ~1e-300 (`tiny`, the F-01 class).
///
/// Scalers reject a degenerate column with `Computation` rather than warning
/// and passing it through (the F-01 warn-vs-error question). `MinMaxScaler`
/// and `RobustScaler` test constancy exactly and scale `tiny` (#558).
/// `StandardScaler` still rejects it because its variance underflows to zero,
/// and `PowerTransformer` because the transform itself rounds `tiny` to a
/// constant column. Changing either is a policy decision: update this table
/// in the same change.
const PINNED: &str = "\
StandardScaler | zerorange | fit error Computation
StandardScaler | allnull | fit error Computation
StandardScaler | tiny | fit error Computation
MinMaxScaler | zerorange | fit error Computation
MinMaxScaler | allnull | fit error Computation
MinMaxScaler | tiny | ok, a varies
RobustScaler | zerorange | fit error Computation
RobustScaler | allnull | fit error Computation
RobustScaler | tiny | ok, a varies
MaxAbsScaler | zerorange | ok, a = 1
MaxAbsScaler | allnull | fit error Computation
MaxAbsScaler | tiny | ok, a varies
AutoScaler | zerorange | ok, a = 1
AutoScaler | allnull | ok, a all null
AutoScaler | tiny | ok, a varies
PowerTransformer(YeoJohnson) | zerorange | fit error Computation
PowerTransformer(YeoJohnson) | allnull | fit error Computation
PowerTransformer(YeoJohnson) | tiny | fit error Computation
PowerTransformer(BoxCox) | zerorange | fit error Computation
PowerTransformer(BoxCox) | allnull | fit error Computation
PowerTransformer(BoxCox) | tiny | fit error Computation
QuantileTransformer(Uniform) | zerorange | ok, a = 0.5
QuantileTransformer(Uniform) | allnull | fit error Computation
QuantileTransformer(Uniform) | tiny | ok, a varies
QuantileTransformer(Normal) | zerorange | ok, a = 0
QuantileTransformer(Normal) | allnull | fit error Computation
QuantileTransformer(Normal) | tiny | ok, a varies
LogTransformer(Log1p) | zerorange | ok, a = 2.0794415416798357
LogTransformer(Log1p) | allnull | fit error Computation
LogTransformer(Log1p) | tiny | ok, a unchanged
LogTransformer(Log10) | zerorange | fit error InvalidInput
LogTransformer(Log10) | allnull | fit error Computation
LogTransformer(Log10) | tiny | ok, a varies
SimpleImputer(Mean) | zerorange | ok, a unchanged
SimpleImputer(Mean) | allnull | fit error Computation
SimpleImputer(Mean) | tiny | ok, a unchanged
SimpleImputer(Median) | zerorange | ok, a unchanged
SimpleImputer(Median) | allnull | fit error Computation
SimpleImputer(Median) | tiny | ok, a unchanged
SimpleImputer(MostFrequent) | zerorange | ok, a unchanged
SimpleImputer(MostFrequent) | allnull | fit error Computation
SimpleImputer(MostFrequent) | tiny | ok, a unchanged
SimpleImputer(Constant) | zerorange | ok, a unchanged
SimpleImputer(Constant) | allnull | ok, a = 0
SimpleImputer(Constant) | tiny | ok, a unchanged
AutoImputer | zerorange | ok, a unchanged
AutoImputer | allnull | ok, a dropped
AutoImputer | tiny | ok, a unchanged
MissingIndicator | zerorange | ok, a unchanged, +a_missing = 0
MissingIndicator | allnull | ok, a all null, +a_missing = 1
MissingIndicator | tiny | ok, a unchanged, +a_missing = 0
KBinsDiscretizer(Uniform) | zerorange | ok, a = 0
KBinsDiscretizer(Uniform) | allnull | fit error Computation
KBinsDiscretizer(Uniform) | tiny | ok, a varies
KBinsDiscretizer(Quantile) | zerorange | ok, a = 0
KBinsDiscretizer(Quantile) | allnull | fit error Computation
KBinsDiscretizer(Quantile) | tiny | ok, a varies
KBinsDiscretizer(KMeans) | zerorange | ok, a = 0
KBinsDiscretizer(KMeans) | allnull | fit error Computation
KBinsDiscretizer(KMeans) | tiny | ok, a varies
KBinsDiscretizer(OneHot) | zerorange | ok, a dropped, +a_bin_0 = 1
KBinsDiscretizer(OneHot) | allnull | fit error Computation
KBinsDiscretizer(OneHot) | tiny | ok, a dropped, +a_bin_0 varies
Binarizer | zerorange | ok, a = 1
Binarizer | allnull | ok, a all null
Binarizer | tiny | ok, a = 1
Normalizer(L1) | zerorange | ok, a = 1
Normalizer(L1) | allnull | ok, a all null
Normalizer(L1) | tiny | ok, a varies
Normalizer(L2) | zerorange | ok, a = 1
Normalizer(L2) | allnull | ok, a all null
Normalizer(L2) | tiny | ok, a varies
Normalizer(Max) | zerorange | ok, a = 1
Normalizer(Max) | allnull | ok, a all null
Normalizer(Max) | tiny | ok, a varies
OutlierClipper(IQR) | zerorange | ok, a unchanged
OutlierClipper(IQR) | allnull | fit error Computation
OutlierClipper(IQR) | tiny | ok, a unchanged
OutlierClipper(ZScore) | zerorange | ok, a unchanged
OutlierClipper(ZScore) | allnull | fit error Computation
OutlierClipper(ZScore) | tiny | ok, a unchanged
OutlierClipper(MAD) | zerorange | ok, a unchanged
OutlierClipper(MAD) | allnull | fit error Computation
OutlierClipper(MAD) | tiny | ok, a unchanged
Winsorizer | zerorange | ok, a unchanged
Winsorizer | allnull | fit error Computation
Winsorizer | tiny | ok, a varies
VarianceThreshold | zerorange | fit error InvalidInput
VarianceThreshold | allnull | fit error InvalidInput
VarianceThreshold | tiny | ok, a unchanged
CorrelationThreshold(Pearson) | zerorange | ok, a unchanged
CorrelationThreshold(Pearson) | allnull | ok, a all null
CorrelationThreshold(Pearson) | tiny | ok, a unchanged
CorrelationThreshold(Spearman) | zerorange | ok, a unchanged
CorrelationThreshold(Spearman) | allnull | ok, a all null
CorrelationThreshold(Spearman) | tiny | ok, a unchanged
SelectKBest(FRegression) | zerorange | ok, a unchanged
SelectKBest(FRegression) | allnull | ok, a all null
SelectKBest(FRegression) | tiny | ok, a dropped
SelectKBest(FClassif) | zerorange | ok, a unchanged
SelectKBest(FClassif) | allnull | fit error InvalidInput
SelectKBest(FClassif) | tiny | ok, a dropped
SelectPercentile | zerorange | ok, a unchanged
SelectPercentile | allnull | ok, a all null
SelectPercentile | tiny | ok, a dropped
MutualInformation(Regression) | zerorange | ok, a unchanged
MutualInformation(Regression) | allnull | ok, a all null
MutualInformation(Regression) | tiny | ok, a unchanged
MutualInformation(Classification) | zerorange | ok, a unchanged
MutualInformation(Classification) | allnull | ok, a all null
MutualInformation(Classification) | tiny | ok, a dropped
ConstantColumnRemover | zerorange | fit error InvalidInput
ConstantColumnRemover | allnull | fit error InvalidInput
ConstantColumnRemover | tiny | ok, a unchanged
DuplicateColumnRemover | zerorange | ok, a unchanged
DuplicateColumnRemover | allnull | ok, a all null
DuplicateColumnRemover | tiny | ok, a unchanged
PolynomialFeatures | zerorange | ok, a unchanged, +bias = 1
PolynomialFeatures | allnull | ok, a all null, +bias = 1
PolynomialFeatures | tiny | ok, a unchanged, +bias = 1
InteractionFeatures | zerorange | ok, a unchanged, +a_x_b = 0
InteractionFeatures | allnull | ok, a all null, +a_x_b all null
InteractionFeatures | tiny | ok, a unchanged, +a_x_b = 0
RatioFeatures | zerorange | ok, a unchanged, +a_div_b = 7000000000000
RatioFeatures | allnull | ok, a all null, +a_div_b all null
RatioFeatures | tiny | ok, a unchanged, +a_div_b varies
Lagger | zerorange | ok, a unchanged, +a_lag_1 = 7 after 1 null
Lagger | allnull | ok, a all null, +a_lag_1 all null
Lagger | tiny | ok, a unchanged, +a_lag_1 varies after 1 null
Rolling(Mean) | zerorange | ok, a unchanged, +a_mean_2 = 7 after 1 null
Rolling(Mean) | allnull | ok, a all null, +a_mean_2 all null
Rolling(Mean) | tiny | ok, a unchanged, +a_mean_2 varies after 1 null
Rolling(Std) | zerorange | ok, a unchanged, +a_std_2 = 0 after 1 null
Rolling(Std) | allnull | ok, a all null, +a_std_2 all null
Rolling(Std) | tiny | ok, a unchanged, +a_std_2 varies after 1 null
Rolling(Sum) | zerorange | ok, a unchanged, +a_sum_2 = 14 after 1 null
Rolling(Sum) | allnull | ok, a all null, +a_sum_2 all null
Rolling(Sum) | tiny | ok, a unchanged, +a_sum_2 varies after 1 null
Rolling(Min) | zerorange | ok, a unchanged, +a_min_2 = 7 after 1 null
Rolling(Min) | allnull | ok, a all null, +a_min_2 all null
Rolling(Min) | tiny | ok, a unchanged, +a_min_2 varies after 1 null
Expanding(Mean) | zerorange | ok, a unchanged, +a_expanding_mean = 7
Expanding(Mean) | allnull | ok, a all null, +a_expanding_mean all null
Expanding(Mean) | tiny | ok, a unchanged, +a_expanding_mean varies
Expanding(Sum) | zerorange | ok, a unchanged, +a_expanding_sum varies
Expanding(Sum) | allnull | ok, a all null, +a_expanding_sum all null
Expanding(Sum) | tiny | ok, a unchanged, +a_expanding_sum varies
Expanding(Std) | zerorange | ok, a unchanged, +a_expanding_std = 0
Expanding(Std) | allnull | ok, a all null, +a_expanding_std all null
Expanding(Std) | tiny | ok, a unchanged, +a_expanding_std varies
EWMA(Mean) | zerorange | ok, a unchanged, +a_ewm_mean_0.5 = 7
EWMA(Mean) | allnull | ok, a all null, +a_ewm_mean_0.5 all null
EWMA(Mean) | tiny | ok, a unchanged, +a_ewm_mean_0.5 varies
EWMA(Std) | zerorange | ok, a unchanged, +a_ewm_std_0.5 = 0 after 1 null
EWMA(Std) | allnull | ok, a all null, +a_ewm_std_0.5 all null
EWMA(Std) | tiny | ok, a unchanged, +a_ewm_std_0.5 varies after 1 null
EWMA(Var) | zerorange | ok, a unchanged, +a_ewm_var_0.5 = 0 after 1 null
EWMA(Var) | allnull | ok, a all null, +a_ewm_var_0.5 all null
EWMA(Var) | tiny | ok, a unchanged, +a_ewm_var_0.5 = 0 after 1 null
Difference(Diff) | zerorange | ok, a unchanged, +a_diff_1 = 0 after 1 null
Difference(Diff) | allnull | ok, a all null, +a_diff_1 all null
Difference(Diff) | tiny | ok, a unchanged, +a_diff_1 varies after 1 null
Difference(PctChange) | zerorange | ok, a unchanged, +a_pct_1 = 0 after 1 null
Difference(PctChange) | allnull | ok, a all null, +a_pct_1 all null
Difference(PctChange) | tiny | ok, a unchanged, +a_pct_1 varies after 1 null
CyclicalEncoder | zerorange | ok, a unchanged, +a_sin = 0.9659258262890683
CyclicalEncoder | allnull | ok, a all null, +a_sin all null
CyclicalEncoder | tiny | ok, a unchanged, +a_sin varies
AutoTypeDetector | zerorange | ok, a unchanged
AutoTypeDetector | allnull | ok, a all null
AutoTypeDetector | tiny | ok, a unchanged
LogTransformer(Ln,unchecked) | zerorange | ok, a = 1.9459101490553132
LogTransformer(Ln,unchecked) | allnull | fit error Computation
LogTransformer(Ln,unchecked) | tiny | ok, a varies
";

#[test]
fn degenerate_and_tiny_outcomes_are_pinned() {
    let frames = edge_frames();
    let frame = |name: &str| &frames.iter().find(|(n, _)| *n == name).unwrap().1;
    let mut actual = String::new();
    for case in catalog() {
        // Transformers that cannot take a numeric frame at all (encoders,
        // date and text transformers) only show a type error here.
        if matches!(
            run(&case, frame("vary5")),
            Outcome::FitErr(Error::InvalidInput(_))
        ) {
            continue;
        }
        for name in ["zerorange", "allnull", "tiny"] {
            let df = frame(name);
            let line = describe(df, &run(&case, df));
            actual.push_str(&format!("{} | {name} | {line}\n", case.name));
        }
    }
    assert!(
        actual == PINNED,
        "degenerate-input behaviour changed; if deliberate, update PINNED to:\n{actual}"
    );
}

/// F-01 (warn vs error): there is no warning channel, so a scaler that meets
/// a constant column returns `Error::Computation` and a descriptive message.
#[test]
fn f01_degenerate_columns_error_rather_than_warn() {
    let constant = numeric(&[7.0; 5], &VARY_B);
    let results = [
        (
            "StandardScaler",
            StandardScaler::new().fit(constant.clone()),
        ),
        ("MinMaxScaler", MinMaxScaler::new().fit(constant.clone())),
        ("RobustScaler", RobustScaler::new().fit(constant.clone())),
        (
            "PowerTransformer",
            PowerTransformer::new().fit(constant.clone()),
        ),
    ];
    for (name, result) in results {
        let err = result.expect_err(name);
        assert!(matches!(err, Error::Computation(_)), "{name}: {err:?}");
        assert!(err.to_string().contains("'a'"), "{name}: {err}");
    }
}

/// F-06: duplicate column names cannot reach a transformer, because polars
/// rejects them when the frame is built. There is nothing further to test.
#[test]
fn f06_polars_rejects_duplicate_column_names() {
    let result = DataFrame::new(2, vec![f64s("a", &[1.0, 2.0]), f64s("a", &[3.0, 4.0])]);
    let err = result.expect_err("polars must reject duplicate column names");
    assert!(err.to_string().contains("duplicate"), "{err}");
}

/// F-05: unlike the auto-detecting encoders, `StringCleaner` and
/// `RareCategoryGrouper` need an explicit `.columns(&[...])` and say so.
#[test]
fn f05_string_transformers_require_explicit_columns() {
    let frames = edge_frames();
    let df = &frames.iter().find(|(n, _)| *n == "strings").unwrap().1;
    let results = [
        ("StringCleaner", StringCleaner::new().trim().fit(df.clone())),
        (
            "RareCategoryGrouper",
            RareCategoryGrouper::new().fit(df.clone()),
        ),
    ];
    for (name, result) in results {
        let err = result.expect_err(name);
        assert!(matches!(err, Error::InvalidInput(_)), "{name}: {err:?}");
        assert!(err.to_string().contains(".columns("), "{name}: {err}");
    }
}

/// Two columns named `a` and `b`, two to seven rows, cells from `cell`.
fn generated(cell: impl Strategy<Value = Option<f64>> + Clone) -> impl Strategy<Value = DataFrame> {
    dataframe_from_values(Just(2usize), 2usize..8, cell).prop_map(|mut df| {
        df.set_column_names(&["a", "b"]).unwrap();
        df
    })
}

/// 64 cases from a fixed seed, so CI runs the same frames every time. Set
/// `PROPTEST_CASES` or `PROPTEST_RNG_SEED` to explore further locally.
fn config() -> ProptestConfig {
    let mut config = ProptestConfig::default();
    if std::env::var_os("PROPTEST_CASES").is_none() {
        config.cases = 64;
    }
    if std::env::var_os("PROPTEST_RNG_SEED").is_none() {
        config.rng_seed = RngSeed::Fixed(185);
    }
    config.failure_persistence = None;
    config
}

proptest! {
    #![proptest_config(config())]

    #[test]
    fn generated_tiny_frames_hold_every_invariant(df in generated(tiny_value())) {
        assert_no_violations("tiny", &df);
    }

    #[test]
    fn generated_huge_frames_hold_every_invariant(df in generated(huge_value())) {
        assert_no_violations("huge", &df);
    }

    #[test]
    fn generated_near_constant_frames_hold_every_invariant(df in generated(near_constant_value())) {
        assert_no_violations("nearconst", &df);
    }

    #[test]
    fn generated_any_magnitude_frames_hold_every_invariant(df in generated(any_finite_value())) {
        assert_no_violations("any_magnitude", &df);
    }

    #[test]
    fn generated_null_nan_inf_frames_hold_every_invariant(df in generated(wild_value())) {
        assert_no_violations("wild", &df);
    }
}
