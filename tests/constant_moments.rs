//! A constant column has zero spread, so its standardized moments are
//! undefined and must not come out as a signed number (#497).

use approx::assert_relative_eq;
use featrs::prelude::DataQualityReport;
use polars::prelude::*;

fn stats_for(values: Vec<f64>) -> featrs::automation::data_quality_report::NumericStats {
    let frame = df!("x" => values).unwrap();
    let report = DataQualityReport::from_dataframe(&frame).unwrap();
    report.columns[0].statistics.clone().unwrap()
}

#[test]
fn test_constant_column_moments_are_undefined() {
    for n in [2, 3, 4, 8, 64] {
        let frame = df!("x" => vec![0.1_f64; n]).unwrap();
        let report = DataQualityReport::from_dataframe(&frame).unwrap();
        assert_eq!(report.columns[0].unique_count, 1);

        let stats = report.columns[0].statistics.clone().unwrap();
        assert_eq!(stats.std, 0.0, "n={n}: {stats:?}");
        assert_eq!(stats.mean, 0.1, "n={n}: {stats:?}");
        assert_eq!(stats.min, stats.max, "n={n}: {stats:?}");
        assert!(stats.skew.is_nan(), "n={n}: {stats:?}");
        assert!(stats.kurtosis.is_nan(), "n={n}: {stats:?}");
    }
}

#[test]
fn test_small_but_genuine_spread_keeps_finite_moments() {
    let stats = stats_for(vec![0.1, 0.1, 0.1 + 1e-12]);
    assert!(stats.std > 0.0, "{stats:?}");
    assert!(stats.mean > 0.1 && stats.mean < 0.1 + 1e-12, "{stats:?}");
    assert!(stats.skew.is_finite(), "{stats:?}");
    assert!(stats.kurtosis.is_finite(), "{stats:?}");
}

#[test]
fn test_skew_controls_keep_their_values() {
    // Values recorded on `upstream/main` at 0616116, before the fix. The last
    // bit of a `powi(3)` sum depends on the target and the standard library,
    // so compare relatively: Linux and macOS produce ...1533 where Windows
    // produces ...1535 for the positive control's skew.
    let positive = stats_for(vec![0.0, 1.0, 2.0, 10.0]);
    assert_relative_eq!(positive.std, 3.960744879438715, epsilon = 1e-12);
    assert_relative_eq!(positive.skew, 1.0456200510281535, epsilon = 1e-12);
    assert_relative_eq!(positive.kurtosis, 2.250710306185616, epsilon = 1e-12);

    let negative = stats_for(vec![-10.0, 0.0, 1.0, 2.0]);
    assert_relative_eq!(negative.std, 4.815340071064556, epsilon = 1e-12);
    assert_relative_eq!(negative.skew, -1.0806098772534487, epsilon = 1e-12);
    assert_relative_eq!(negative.kurtosis, 2.276916035193002, epsilon = 1e-12);
}
