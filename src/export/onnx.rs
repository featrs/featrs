//! Export a fitted [`Pipeline`] as an ONNX model (experimental, `onnx`
//! feature).
//!
//! An ONNX model runs in ONNX Runtime from Python, C++, Java, JavaScript and
//! others, so the preprocessing fitted here can be served without Rust.
//!
//! # Supported steps
//!
//! [`StandardScaler`]. Any other step is an error at export that names the
//! step.
//!
//! # Inputs and outputs
//!
//! - The model has one input for each column of the schema passed to the
//!   export, with the column's name. A fitted pipeline does not know the
//!   columns it passes through or their types, so the schema has to list every
//!   column of the frame that `transform` would receive, in frame order.
//! - It has one output for each column that `transform` returns, in the same
//!   order. An output has the column's name followed by `_out`, because ONNX
//!   does not allow an output that shares its name with an input. The export is
//!   an error when an input already has that name.
//! - Every input and output is a one-dimensional tensor with one element for
//!   each row. Columns can be `Float64`, `Float32`, `Boolean`, `String`, or a
//!   signed or unsigned integer of up to 64 bits, and keep that type. Any other
//!   type is an error at export.
//!
//! # Differences from `transform`
//!
//! - **Overflow.** A finite value that a fitted scale takes outside the `f64`
//!   range makes [`transform`](crate::traits::Transform::transform) return
//!   [`Error::InvalidInput`]. An ONNX model has no such check: it returns `inf`
//!   or `-inf` for that value, and later steps calculate with it. To find these
//!   rows, look for an infinite output whose input was finite.
//! - **Nulls.** ONNX has no null, so replace nulls before you call the model.
//!   NaN and infinite values give the same results in both.
//! - **No rows.** `transform` rejects a frame without rows. The model returns
//!   empty outputs.
//!
//! Apart from that, ONNX Runtime returns exactly the same `f64` values.
//!
//! # Example
//!
//! ```rust
//! use featrs::export::onnx::export_pipeline_to_onnx;
//! use featrs::prelude::*;
//! use polars::prelude::*;
//!
//! let df = df!("x" => [1.0, 2.0, 3.0], "city" => ["Oslo", "Lima", "Pune"])?;
//! let mut pipeline = Pipeline::new(vec![(
//!     "scale".into(),
//!     Box::new(StandardScaler::new()),
//! )])?;
//! pipeline.fit(df.clone())?;
//!
//! // Inputs "x" and "city", outputs "x_out" and "city_out".
//! let model: Vec<u8> = export_pipeline_to_onnx(&pipeline, df.schema())?;
//! # assert!(!model.is_empty());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use super::onnx_proto::tensor_proto::DataType as ElementType;
use super::onnx_proto::tensor_shape_proto::{Dimension, dimension};
use super::onnx_proto::type_proto::{Tensor, Value};
use super::onnx_proto::{
    GraphProto, ModelProto, NodeProto, OperatorSetIdProto, StringStringEntryProto, TensorProto,
    TensorShapeProto, TypeProto, ValueInfoProto,
};
use crate::pipeline::builtin_step::BuiltinStep;
use crate::pipeline::{Pipeline, wrap_step_error_for};
use crate::preprocessing::scaler::StandardScaler;
use crate::traits::{Error, FeatureNamesOut, Result};
use polars::prelude::{DataType, Schema};
use prost::Message;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// The operator set the model uses. ONNX Runtime reads it since 1.12 (2022).
const OPSET_VERSION: i64 = 17;
/// The model format version that came with [`OPSET_VERSION`].
const IR_VERSION: i64 = 8;
/// What an output's name adds to its column's name.
const OUTPUT_SUFFIX: &str = "_out";
/// The phase that errors of a step name.
const PHASE: &str = "ONNX export";

/// Export a fitted pipeline as the bytes of an ONNX model.
///
/// `schema` describes the frame that `transform` would receive: every column,
/// in frame order, including the ones the pipeline passes through. See the
/// [module docs](self) for the model's inputs and outputs and for where it
/// differs from `transform`.
///
/// The model's metadata holds the version of this crate as `featrs_version`.
///
/// # Errors
///
/// [`Error::NotFitted`] if the pipeline has not been fitted.
/// [`Error::InvalidInput`] if
/// - a step is of a type that cannot be exported,
/// - a fitted column is missing from `schema` or is not `Float64` there,
/// - a column has an empty name or a type that the export does not support, or
/// - an output's name is already the name of an input.
pub fn export_pipeline_to_onnx(pipeline: &Pipeline, schema: &Schema) -> Result<Vec<u8>> {
    if !pipeline.is_fitted() {
        return Err(Error::NotFitted(
            "Pipeline has not been fitted. \
             Call .fit(dataframe) before exporting it to ONNX."
                .into(),
        ));
    }
    let mut graph = Graph::new(schema)?;
    for (i, (name, step)) in pipeline.steps().iter().enumerate() {
        add_step(&mut graph, BuiltinStep::of(&**step))
            .map_err(|e| wrap_step_error_for("Pipeline", e, i, name, PHASE))?;
    }
    let inputs: Vec<String> = schema.iter_names().map(ToString::to_string).collect();
    let graph = graph.finish(&pipeline.feature_names_out(&inputs)?)?;

    let version = env!("CARGO_PKG_VERSION");
    let model = ModelProto {
        ir_version: Some(IR_VERSION),
        opset_import: vec![OperatorSetIdProto {
            domain: Some(String::new()),
            version: Some(OPSET_VERSION),
        }],
        producer_name: Some("featrs".into()),
        producer_version: Some(version.into()),
        metadata_props: vec![StringStringEntryProto {
            key: Some("featrs_version".into()),
            value: Some(version.into()),
        }],
        graph: Some(graph),
        ..Default::default()
    };
    Ok(model.encode_to_vec())
}

/// Export a fitted pipeline as an ONNX model and write it to the file `path`,
/// replacing a file that is already there.
///
/// See [`export_pipeline_to_onnx`] for `schema`.
///
/// # Errors
///
/// The errors of [`export_pipeline_to_onnx`], before the file is touched, and
/// [`Error::InvalidInput`] if the file cannot be written.
pub fn save_pipeline_to_onnx(
    pipeline: &Pipeline,
    schema: &Schema,
    path: impl AsRef<Path>,
) -> Result<()> {
    let path = path.as_ref();
    let model = export_pipeline_to_onnx(pipeline, schema)?;
    std::fs::write(path, model).map_err(|e| {
        Error::InvalidInput(format!(
            "save_pipeline_to_onnx: cannot write '{}': {e}",
            path.display()
        ))
    })
}

/// Add the nodes that do what `step` does in `transform`.
fn add_step(graph: &mut Graph, step: Option<BuiltinStep>) -> Result<()> {
    match step {
        Some(BuiltinStep::StandardScaler(scaler)) => add_standard_scaler(graph, scaler),
        None => Err(Error::InvalidInput(
            "a step of this type cannot be exported to ONNX. Supported: StandardScaler.".into(),
        )),
    }
}

/// `(x - mean) / std`, in the order `transform` calculates it.
///
/// ONNX Runtime drops a `Sub` of a constant that is 0 when rounded to `f32`, and
/// a `Div` by one that is 1. A later step can make that error as large as the
/// result. So these constants get `x + -mean` and `x / -std / -1`, which the
/// runtime keeps and which round the same way. Others need no extra node.
fn add_standard_scaler(graph: &mut Graph, scaler: &StandardScaler) -> Result<()> {
    for (name, mean, std) in scaler.fitted_columns(PHASE)? {
        graph.require_f64(name, "StandardScaler")?;
        if mean as f32 == 0.0 {
            graph.apply_f64(name, "Sum", -mean)?;
        } else {
            graph.apply_f64(name, "Sub", mean)?;
        }
        if std as f32 == 1.0 {
            graph.apply_f64(name, "Div", -std)?;
            graph.apply_f64(name, "Div", -1.0)?;
        } else {
            graph.apply_f64(name, "Div", std)?;
        }
    }
    Ok(())
}

/// A column at the current point of the pipeline.
struct ColumnValue {
    /// The name of the tensor that holds its values.
    tensor: String,
    dtype: DataType,
    element: ElementType,
}

/// An ONNX graph under construction.
struct Graph {
    nodes: Vec<NodeProto>,
    constants: Vec<TensorProto>,
    inputs: Vec<ValueInfoProto>,
    /// The names of the inputs, which no other tensor may take.
    input_names: HashSet<String>,
    columns: HashMap<String, ColumnValue>,
    /// How many internal tensor names were tried.
    tensors: usize,
}

impl Graph {
    fn new(schema: &Schema) -> Result<Self> {
        let mut graph = Self {
            nodes: Vec::new(),
            constants: Vec::new(),
            inputs: Vec::new(),
            input_names: HashSet::new(),
            columns: HashMap::new(),
            tensors: 0,
        };
        for (name, dtype) in schema.iter() {
            if name.is_empty() {
                return Err(Error::InvalidInput(
                    "ONNX export: a column has an empty name, which ONNX reserves for a \
                     missing value. Rename the column."
                        .into(),
                ));
            }
            let element = element_type(dtype).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "ONNX export: column '{name}' has dtype {dtype}, which the export does not \
                     support. Cast it to a float, integer, Boolean or String column, or drop it."
                ))
            })?;
            graph.inputs.push(tensor_info(name, element));
            graph.input_names.insert(name.to_string());
            graph.columns.insert(
                name.to_string(),
                ColumnValue {
                    tensor: name.to_string(),
                    dtype: dtype.clone(),
                    element,
                },
            );
        }
        Ok(graph)
    }

    fn column(&mut self, name: &str) -> Result<&mut ColumnValue> {
        self.columns.get_mut(name).ok_or_else(|| {
            Error::InvalidInput(format!("column '{name}' not found in the given schema"))
        })
    }

    /// Reject a column that `who` would refuse to transform.
    fn require_f64(&mut self, name: &str, who: &str) -> Result<()> {
        match &self.column(name)?.dtype {
            DataType::Float64 => Ok(()),
            dtype => Err(Error::InvalidInput(format!(
                "{who}: column '{name}' has dtype {dtype} in the given schema; expected Float64"
            ))),
        }
    }

    /// Replace the column with `operator(column, constant)`.
    fn apply_f64(&mut self, name: &str, operator: &str, constant: f64) -> Result<()> {
        let constant_name = self.new_tensor_name();
        let output = self.new_tensor_name();
        let input = std::mem::replace(&mut self.column(name)?.tensor, output.clone());
        self.constants.push(TensorProto {
            name: Some(constant_name.clone()),
            data_type: Some(ElementType::Double as i32),
            double_data: vec![constant],
            ..Default::default()
        });
        self.add_node(operator, vec![input, constant_name], output);
        Ok(())
    }

    /// A tensor name that no input has. An output's name ends in
    /// [`OUTPUT_SUFFIX`], which these never do.
    fn new_tensor_name(&mut self) -> String {
        loop {
            let name = format!("featrs_{}", self.tensors);
            self.tensors += 1;
            if !self.input_names.contains(&name) {
                return name;
            }
        }
    }

    fn add_node(&mut self, operator: &str, input: Vec<String>, output: String) {
        self.nodes.push(NodeProto {
            op_type: Some(operator.into()),
            input,
            output: vec![output],
            ..Default::default()
        });
    }

    /// Give each of the pipeline's output columns its output.
    fn finish(mut self, output_columns: &[String]) -> Result<GraphProto> {
        let mut outputs = Vec::with_capacity(output_columns.len());
        for name in output_columns {
            let output = format!("{name}{OUTPUT_SUFFIX}");
            if self.input_names.contains(&output) {
                return Err(Error::InvalidInput(format!(
                    "ONNX export: the output for column '{name}' would be named '{output}', \
                     but the schema already has a column '{output}'. Rename one of the two."
                )));
            }
            let column = self.column(name)?;
            outputs.push(tensor_info(&output, column.element));
            let tensor = column.tensor.clone();
            self.add_node("Identity", vec![tensor], output);
        }
        Ok(GraphProto {
            name: Some("featrs_pipeline".into()),
            node: self.nodes,
            initializer: self.constants,
            input: self.inputs,
            output: outputs,
            ..Default::default()
        })
    }
}

/// The ONNX element type that holds exactly the values of `dtype`.
fn element_type(dtype: &DataType) -> Option<ElementType> {
    Some(match dtype {
        DataType::Float64 => ElementType::Double,
        DataType::Float32 => ElementType::Float,
        DataType::Int8 => ElementType::Int8,
        DataType::Int16 => ElementType::Int16,
        DataType::Int32 => ElementType::Int32,
        DataType::Int64 => ElementType::Int64,
        DataType::UInt8 => ElementType::Uint8,
        DataType::UInt16 => ElementType::Uint16,
        DataType::UInt32 => ElementType::Uint32,
        DataType::UInt64 => ElementType::Uint64,
        DataType::Boolean => ElementType::Bool,
        DataType::String => ElementType::String,
        _ => return None,
    })
}

/// A model input or output: one value for each of any number of rows.
fn tensor_info(name: &str, element: ElementType) -> ValueInfoProto {
    let rows = Dimension {
        value: Some(dimension::Value::DimParam("rows".into())),
        ..Default::default()
    };
    ValueInfoProto {
        name: Some(name.into()),
        r#type: Some(TypeProto {
            value: Some(Value::TensorType(Tensor {
                elem_type: Some(element as i32),
                shape: Some(TensorShapeProto { dim: vec![rows] }),
            })),
            ..Default::default()
        }),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preprocessing::max_abs_scaler::MaxAbsScaler;
    use crate::traits::{Fit, Transform};
    use polars::prelude::{DataFrame, TimeUnit, df};

    /// A custom step, which the export cannot know.
    struct Custom;
    impl Fit<DataFrame> for Custom {
        type Output = ();
        fn fit(&mut self, _x: DataFrame) -> Result<()> {
            Ok(())
        }
    }
    impl Transform<DataFrame> for Custom {
        type Output = DataFrame;
        fn transform(&self, x: DataFrame) -> Result<DataFrame> {
            Ok(x)
        }
    }
    impl FeatureNamesOut for Custom {}

    fn scale() -> Pipeline {
        Pipeline::new(vec![("scale".into(), Box::new(StandardScaler::new()))]).unwrap()
    }

    fn fitted(mut pipeline: Pipeline, x: &DataFrame) -> Pipeline {
        pipeline.fit(x.clone()).unwrap();
        pipeline
    }

    fn schema(columns: &[(&str, DataType)]) -> Schema {
        let columns = columns.iter().cloned();
        columns.map(|(n, t)| (n.into(), t)).collect()
    }

    fn decode(model: &[u8]) -> (ModelProto, GraphProto) {
        let mut model = ModelProto::decode(model).unwrap();
        let graph = model.graph.take().unwrap();
        (model, graph)
    }

    fn names(values: &[ValueInfoProto]) -> Vec<&str> {
        values.iter().map(ValueInfoProto::name).collect()
    }

    fn invalid(pipeline: &Pipeline, schema: &Schema) -> String {
        match export_pipeline_to_onnx(pipeline, schema) {
            Err(Error::InvalidInput(message)) => message,
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn model_has_every_column_in_frame_order_its_operators_and_the_version() {
        let x = df!("b" => [1_i64, 2, 3], "x" => [1.0, 2.0, 3.0], "a" => ["p", "q", "r"]).unwrap();
        let bytes = export_pipeline_to_onnx(&fitted(scale(), &x), x.schema()).unwrap();
        let (model, graph) = decode(&bytes);

        assert_eq!(names(&graph.input), ["b", "x", "a"]);
        assert_eq!(names(&graph.output), ["b_out", "x_out", "a_out"]);
        let operators: Vec<&str> = graph.node.iter().map(NodeProto::op_type).collect();
        assert_eq!(
            operators,
            ["Sub", "Div", "Identity", "Identity", "Identity"]
        );
        assert_eq!(
            (model.ir_version(), model.opset_import[0].version()),
            (8, 17)
        );
        assert_eq!(model.producer_name(), "featrs");
        assert_eq!(model.producer_version(), env!("CARGO_PKG_VERSION"));
        assert_eq!(model.metadata_props[0].key(), "featrs_version");
        assert_eq!(model.metadata_props[0].value(), env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn internal_tensors_avoid_the_names_of_the_inputs() {
        let x = df!("featrs_0" => [1.0, 2.0], "featrs_2" => [3.0, 5.0]).unwrap();
        let bytes = export_pipeline_to_onnx(&fitted(scale(), &x), x.schema()).unwrap();
        let (_, graph) = decode(&bytes);

        let mut seen: HashSet<&str> = names(&graph.input).into_iter().collect();
        let constants = graph.initializer.iter().map(TensorProto::name);
        let results = graph.node.iter().flat_map(|n| &n.output);
        for name in constants.chain(results.map(String::as_str)) {
            assert!(seen.insert(name), "tensor '{name}' is defined twice");
        }
    }

    #[test]
    fn unfitted_pipeline_is_an_error() {
        let err = export_pipeline_to_onnx(&scale(), &schema(&[("x", DataType::Float64)]));
        assert!(matches!(err, Err(Error::NotFitted(m)) if m.contains("exporting it to ONNX")));
    }

    #[test]
    fn unsupported_steps_are_named() {
        let x = df!("x" => [1.0, 2.0]).unwrap();
        let steps: [Box<dyn crate::pipeline::DataFrameTransformer>; 3] = [
            Box::new(MaxAbsScaler::new()),
            Box::new(Custom),
            Box::new(scale()),
        ];
        for step in steps {
            let pipeline = Pipeline::new(vec![
                ("scale".into(), Box::new(StandardScaler::new())),
                ("other".into(), step),
            ]);
            let message = invalid(&fitted(pipeline.unwrap(), &x), x.schema());
            assert!(message.contains("step 1 ('other')"), "{message}");
            assert!(message.contains("Supported: StandardScaler"), "{message}");
        }
    }

    #[test]
    fn a_fitted_column_must_be_in_the_schema_as_f64() {
        let pipeline = fitted(scale(), &df!("x" => [1.0, 2.0]).unwrap());
        let message = invalid(&pipeline, &schema(&[("y", DataType::Float64)]));
        assert!(message.contains("step 0 ('scale')"), "{message}");
        assert!(message.contains("column 'x' not found"), "{message}");

        let message = invalid(&pipeline, &schema(&[("x", DataType::Float32)]));
        assert!(message.contains("step 0 ('scale')"), "{message}");
        assert!(message.contains("'x' has dtype f32"), "{message}");

        // Also when the scaler would not change the column.
        let off = StandardScaler::new().with_mean(false).with_std(false);
        let pipeline = Pipeline::new(vec![("off".into(), Box::new(off))]).unwrap();
        let pipeline = fitted(pipeline, &df!("x" => [1.0, 2.0]).unwrap());
        let message = invalid(&pipeline, &schema(&[("x", DataType::Int64)]));
        assert!(message.contains("'x' has dtype i64"), "{message}");
    }

    #[test]
    fn columns_that_onnx_cannot_hold_are_named() {
        let pipeline = fitted(scale(), &df!("x" => [1.0, 2.0]).unwrap());
        let time = DataType::Datetime(TimeUnit::Microseconds, None);
        for dtype in [DataType::Date, time, DataType::Null] {
            let message = invalid(
                &pipeline,
                &schema(&[("x", DataType::Float64), ("y", dtype)]),
            );
            assert!(message.contains("column 'y' has dtype"), "{message}");
        }
        let empty = schema(&[("x", DataType::Float64), ("", DataType::Float64)]);
        assert!(invalid(&pipeline, &empty).contains("empty name"));
    }

    #[test]
    fn an_output_that_takes_the_name_of_an_input_is_an_error() {
        let x = df!("x" => [1.0, 2.0], "x_out" => [1.0, 3.0]).unwrap();
        let message = invalid(&fitted(scale(), &x), x.schema());
        assert!(message.contains("output for column 'x'"), "{message}");
        assert!(
            message.contains("already has a column 'x_out'"),
            "{message}"
        );
    }

    #[test]
    fn save_writes_the_exported_bytes_and_keeps_the_file_on_an_error() {
        let x = df!("x" => [1.0, 2.0]).unwrap();
        let pipeline = fitted(scale(), &x);
        let name = format!("featrs-onnx-save-{}.onnx", std::process::id());
        let path = std::env::temp_dir().join(name);
        save_pipeline_to_onnx(&pipeline, x.schema(), &path).unwrap();
        let bytes = export_pipeline_to_onnx(&pipeline, x.schema()).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), bytes);

        save_pipeline_to_onnx(&pipeline, &schema(&[("y", DataType::Float64)]), &path).unwrap_err();
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        std::fs::remove_file(&path).unwrap();

        let missing = path.join("model.onnx");
        let err = save_pipeline_to_onnx(&pipeline, x.schema(), &missing).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(m) if m.contains("cannot write")));
    }
}
