//! Column errors name the method the caller invoked (#383).

use featrs::prelude::*;
use polars::prelude::*;

fn col(name: &str, v: &[f64]) -> Column {
    Column::from(Series::new(name.into(), v))
}

fn train() -> DataFrame {
    DataFrame::new(
        3,
        vec![col("x", &[1.0, 2.0, 3.0]), col("y", &[10.0, 20.0, 30.0])],
    )
    .unwrap()
}

fn only_x() -> DataFrame {
    DataFrame::new(2, vec![col("x", &[1.0, 2.0])]).unwrap()
}

fn int_y() -> DataFrame {
    let y = Column::from(Series::new("y".into(), &[1_i64, 2]));
    DataFrame::new(2, vec![col("x", &[1.0, 2.0]), y]).unwrap()
}

fn check_inverse(err: Error, who: &str) {
    let msg = err.to_string();
    assert!(
        msg.contains(&format!("{who}.inverse_transform: column 'y'")),
        "{msg}"
    );
    assert!(!msg.contains(".transform:"), "{msg}");
}

fn check_forward(err: Error, who: &str) {
    let msg = err.to_string();
    assert!(
        msg.contains(&format!("{who}.transform: column 'y' not found")),
        "{msg}"
    );
    assert!(
        !msg.contains("not found. "),
        "reason must not repeat: {msg}"
    );
}

macro_rules! op_label_tests {
    ($name:ident, $ty:ty, $who:expr) => {
        #[test]
        fn $name() {
            let mut t = <$ty>::new();
            t.fit(train()).unwrap();
            let err = t.inverse_transform(only_x()).unwrap_err();
            check_inverse(err, $who);
            let err = t.inverse_transform(int_y()).unwrap_err();
            check_inverse(err, $who);
            let err = t.transform(only_x()).unwrap_err();
            check_forward(err, $who);
        }
    };
}

op_label_tests!(standard_scaler_labels_ops, StandardScaler, "StandardScaler");
op_label_tests!(min_max_scaler_labels_ops, MinMaxScaler, "MinMaxScaler");
op_label_tests!(robust_scaler_labels_ops, RobustScaler, "RobustScaler");
op_label_tests!(max_abs_scaler_labels_ops, MaxAbsScaler, "MaxAbsScaler");
op_label_tests!(log_transformer_labels_ops, LogTransformer, "LogTransformer");
