//! Rust types for the ONNX protobuf schema, checked in so that building the
//! `onnx` feature needs no `protoc`.
//!
//! `onnx.proto` is the unmodified `onnx/onnx.proto` of ONNX v1.24.0 (commit
//! `1cdc4847`), licensed under Apache-2.0 (see `LICENSE` in this directory).
//! `onnx.rs` is generated from it with `prost-build` 0.14.6 and `protox` 0.9:
//!
//! ```text
//! let files = protox::compile(["onnx.proto"], ["."])?;
//! prost_build::Config::new()
//!     .disable_comments(["."])
//!     .out_dir(".")
//!     .compile_fds(files)?;
//! ```

#![allow(missing_docs, dead_code, clippy::all)]

include!("onnx.rs");
