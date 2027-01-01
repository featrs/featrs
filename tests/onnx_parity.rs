//! Parity of an exported ONNX model with `transform`, run by ONNX Runtime.
//!
//! These tests need Python with the `onnx` and `onnxruntime` packages, so they
//! are ignored by default. CI runs them, and so does:
//!
//! ```text
//! pip install onnx==1.24.0 onnxruntime==1.32.0
//! cargo test --features onnx --test onnx_parity -- --ignored
//! ```
//!
//! `FEATRS_ONNX_PYTHON` names another Python than `python3`.

use featrs::export::onnx::save_pipeline_to_onnx;
use featrs::prelude::*;
use polars::prelude::*;
use serde_json::{Value, json};
use std::path::Path;
use std::process::Command;

/// The names and values of a model's outputs, in order. Floats are the bits of
/// each value, so a comparison tells `-0.0` from `0.0`.
type Outputs = Vec<(String, Value)>;

/// Save the model of `pipeline` for `schema` and run it on `inputs`, a list of
/// `[name, NumPy dtype, values]`.
fn run_model(test: &str, pipeline: &Pipeline, schema: &Schema, inputs: &Value) -> Outputs {
    let dir = std::env::temp_dir().join(format!("featrs-onnx-{test}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (model, data) = (dir.join("model.onnx"), dir.join("inputs.json"));
    save_pipeline_to_onnx(pipeline, schema, &model).unwrap();
    std::fs::write(&data, inputs.to_string()).unwrap();

    let python = std::env::var_os("FEATRS_ONNX_PYTHON").unwrap_or_else(|| "python3".into());
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/onnx_parity.py");
    let run = Command::new(python).args([script, model, data]).output();
    std::fs::remove_dir_all(&dir).unwrap();
    let run = run.expect("python3 should start");
    let errors = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{errors}");
    serde_json::from_slice(&run.stdout).unwrap()
}

/// The bits of each value, with every NaN as the same one.
fn bits(values: impl IntoIterator<Item = f64>) -> Value {
    let canonical = |v: f64| if v.is_nan() { f64::NAN } else { v };
    values.into_iter().map(|v| canonical(v).to_bits()).collect()
}

fn floats(bits: &Value) -> Vec<f64> {
    let bits = bits.as_array().unwrap().iter();
    bits.map(|v| f64::from_bits(v.as_u64().unwrap())).collect()
}

fn column_bits(x: &DataFrame, name: &str) -> Value {
    bits(x.column(name).unwrap().f64().unwrap().into_no_null_iter())
}

/// `x`'s columns, all `Float64`, as the input of [`run_model`].
fn f64_inputs(x: &DataFrame) -> Value {
    let names = x.get_column_names();
    let input = |name: &&PlSmallStr| json!([name.as_str(), "float64", column_bits(x, name)]);
    names.iter().map(input).collect()
}

/// Run the exported model on `x` and compare every output with `transform`.
/// Every value must have the same bits.
fn assert_parity(test: &str, pipeline: &Pipeline, x: &DataFrame) {
    let outputs = run_model(test, pipeline, x.schema(), &f64_inputs(x));
    let expected = pipeline.transform(x.clone()).unwrap();
    assert_eq!(outputs.len(), expected.width(), "{test}");
    for ((name, values), column) in outputs.iter().zip(expected.get_column_names()) {
        assert_eq!(*name, format!("{column}_out"), "{test}");
        let (values, expected) = (floats(values), floats(&column_bits(&expected, column)));
        assert_eq!(values.len(), expected.len(), "{test}: {name}");
        for (value, expected) in values.into_iter().zip(expected) {
            assert!(
                value.to_bits() == expected.to_bits(),
                "{test}: {name}: the model returns {value:e}, transform {expected:e}"
            );
        }
    }
}

fn pipeline(steps: Vec<StandardScaler>, x: &DataFrame) -> Pipeline {
    let steps = steps.into_iter().enumerate();
    let steps = steps.map(|(i, s)| (format!("scale{i}"), Box::new(s) as Box<_>));
    let mut pipeline = Pipeline::new(steps.collect()).unwrap();
    pipeline.fit(x.clone()).unwrap();
    pipeline
}

#[test]
#[ignore = "needs Python with onnx and onnxruntime"]
fn standard_scaler_matches_transform() {
    let train = df!(
        "x" => [1.5, 2.25, -3.0, 10.1],
        "tiny" => [1e-150, 3e-150, 4e-150, 9e-150],
        "offset" => [1e9 + 0.1, 1e9 + 0.2, 1e9 + 0.4, 1e9 + 0.7]
    )
    .unwrap();
    let values = [
        0.1,
        -7.3,
        0.0,
        -0.0,
        5e-324,
        1e9 + 0.3,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    let x = df!("x" => values, "tiny" => values, "offset" => values).unwrap();

    let scaler = StandardScaler::new;
    let cases = [
        ("both", scaler()),
        ("mean", scaler().with_std(false)),
        ("std", scaler().with_mean(false)),
        ("off", scaler().with_mean(false).with_std(false)),
    ];
    for (test, step) in cases {
        assert_parity(test, &pipeline(vec![step], &train), &x);
    }
    let steps = vec![scaler().with_mean(false), scaler()];
    assert_parity("steps", &pipeline(steps, &train), &x);
}

/// ONNX Runtime drops a division by a constant that is 1 as an `f32`, and a
/// subtraction of one that is 0, unless the export avoids it. A later step can
/// make that error as large as the result.
#[test]
#[ignore = "needs Python with onnx and onnxruntime"]
fn constants_that_round_to_one_or_zero_are_kept() {
    let scaler = StandardScaler::new;
    let a = 1.0 + 5e-8;
    let train = |values: [f64; 2]| df!("x" => values).unwrap();
    let values = [
        1e6 - a,
        1e6 + a,
        a,
        2e-46,
        0.0,
        -0.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    let x = df!("x" => values).unwrap();

    let steps = vec![scaler().with_mean(false), scaler()];
    assert_parity("near-one", &pipeline(steps, &train([1e6 - a, 1e6 + a])), &x);

    let steps = vec![scaler()];
    assert_parity("one-step", &pipeline(steps, &train([-a, a])), &x);

    let steps = vec![scaler().with_mean(false).with_std(false), scaler()];
    assert_parity("near-zero", &pipeline(steps, &train([0.0, 2e-46])), &x);
}

#[test]
#[ignore = "needs Python with onnx and onnxruntime"]
fn overflow_is_an_error_in_transform_and_infinity_in_the_model() {
    let steps = vec![StandardScaler::new(), StandardScaler::new()];
    let pipeline = pipeline(steps, &df!("x" => [1e-9, 2e-9, 3e-9]).unwrap());
    let x = df!("x" => [f64::MAX, f64::MIN, 2e-9]).unwrap();

    let err = pipeline.transform(x.clone()).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(m) if m.contains("outside the f64 range")));

    let outputs = run_model("overflow", &pipeline, x.schema(), &f64_inputs(&x));
    let in_range = pipeline.transform(x.slice(2, 1)).unwrap();
    let in_range = in_range.column("x").unwrap().f64().unwrap().get(0).unwrap();
    let expected = bits([f64::INFINITY, f64::NEG_INFINITY, in_range]);
    assert_eq!(outputs, [("x_out".to_string(), expected)]);
}

#[test]
#[ignore = "needs Python with onnx and onnxruntime"]
fn other_columns_pass_through_with_their_type() {
    let scaler = pipeline(
        vec![StandardScaler::new()],
        &df!("x" => [1.0, 3.0]).unwrap(),
    );
    let others = [
        (
            DataType::Float32,
            "float32",
            json!([0x7fc0_0000, 0x8000_0000_u32]),
        ), // NaN, -0.0
        (DataType::Int8, "int8", json!([i8::MIN, i8::MAX])),
        (DataType::Int16, "int16", json!([i16::MIN, i16::MAX])),
        (DataType::Int32, "int32", json!([i32::MIN, i32::MAX])),
        (DataType::Int64, "int64", json!([i64::MIN, i64::MAX])),
        (DataType::UInt8, "uint8", json!([0, u8::MAX])),
        (DataType::UInt16, "uint16", json!([0, u16::MAX])),
        (DataType::UInt32, "uint32", json!([0, u32::MAX])),
        (DataType::UInt64, "uint64", json!([0, u64::MAX])),
        (DataType::Boolean, "bool", json!([true, false])),
        (DataType::String, "str", json!(["", "Zürich, 東京"])),
    ];
    let mut schema = Schema::from_iter([("x".into(), DataType::Float64)]);
    let mut inputs = vec![json!(["x", "float64", bits([1.0, 3.0])])];
    let mut expected = vec![("x_out".to_string(), bits([-1.0, 1.0]))];
    for (dtype, numpy, values) in others {
        // A name that is no identifier, as in many frames.
        let name = format!("a {numpy} column");
        schema.with_column(name.as_str().into(), dtype);
        inputs.push(json!([name, numpy, values]));
        expected.push((format!("{name}_out"), values));
    }
    assert_eq!(
        run_model("types", &scaler, &schema, &json!(inputs)),
        expected
    );
}
