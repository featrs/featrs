//! Export of fitted pipelines to formats that other runtimes can load.
//!
//! - [`onnx`] writes a fitted [`Pipeline`](crate::pipeline::Pipeline) as an
//!   ONNX model (`onnx` feature).

pub mod onnx;
mod onnx_proto;
