//! Automatic type detection: `AutoTypeDetector`.

// `native_transformer!` with `inverse: no` leaves `inverse_transform`'s `py`
// argument unused (native.rs `__inverse!(no, ..)` drops `$py`). Remove once
// the macro discards it.
#![allow(unused_variables)]

use featrs::ColumnType;
use pyo3::prelude::*;

use crate::errors::invalid_param;
use crate::native::native_transformer;

fn column_type_name(t: &ColumnType) -> &'static str {
    match t {
        ColumnType::Numeric => "numeric",
        ColumnType::Categorical => "categorical",
        ColumnType::HighCardinality => "high_cardinality",
    }
}

native_transformer! {
    /// Native `featrs::AutoTypeDetector`.
    class AutoTypeDetector(featrs::AutoTypeDetector) {
        kind: unsupervised,
        inverse: no,
        // Never serializable: the fitted state holds the chosen encoders as
        // `Box<dyn DataFrameTransformer>` trait objects.
        serde: no,
        #[pyo3(signature = (
            cat_threshold = 20,
            hash_buckets = 100,
            numeric_string_threshold = 0.95,
            max_output_cells = 100_000_000,
        ))]
        fn new(
            cat_threshold: usize,
            hash_buckets: usize,
            numeric_string_threshold: f64,
            max_output_cells: usize,
        ) -> PyResult<featrs::AutoTypeDetector> {
            if hash_buckets == 0 {
                return Err(invalid_param("hash_buckets must be >= 1, got 0"));
            }
            if max_output_cells == 0 {
                return Err(invalid_param("max_output_cells must be >= 1, got 0"));
            }
            if !(0.0..=1.0).contains(&numeric_string_threshold) {
                return Err(invalid_param(format!(
                    "numeric_string_threshold must be in [0, 1], got {numeric_string_threshold}"
                )));
            }
            Ok(featrs::AutoTypeDetector::new()
                .cat_threshold(cat_threshold)
                .hash_buckets(hash_buckets)
                .numeric_string_threshold(numeric_string_threshold)
                .max_output_cells(max_output_cells))
        }

        /// `(column, type)` pairs from the last fit, in frame order, with
        /// type one of `"numeric"`, `"categorical"`, `"high_cardinality"`;
        /// `None` before fit.
        fn column_types(&self, py: Python<'_>) -> PyResult<Option<Vec<(String, String)>>> {
            crate::native::with(py, &self.inner, |t| {
                t.column_types().map(|types| {
                    types
                        .iter()
                        .map(|(c, ty)| (c.clone(), column_type_name(ty).to_owned()))
                        .collect()
                })
            })
        }
    }
}

/// Register this module's classes.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<AutoTypeDetector>()?;
    Ok(())
}
