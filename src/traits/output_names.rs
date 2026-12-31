//! Output feature names for fitted transformers.
//!
//! Every transformer in this crate preserves or generates column names in a
//! deterministic way, but that plan was only visible after calling
//! [`transform`](crate::traits::Transform::transform). [`FeatureNamesOut`]
//! exposes the same plan as metadata, so callers can validate a downstream
//! input, log a schema, or plan a query before running the data through the
//! transformer.
//!
//! The trait is implemented by every transformer. Transformers that preserve
//! their input names return the names they are given, selectors return their
//! learned subset, and generators report their output names. Generators may
//! append columns or replace input columns in place. The result is always the
//! exact column list, in order, that `transform` produces for a frame with
//! those input columns.
//!
//! # Example
//!
//! ```rust
//! use featrs::preprocessing::scaler::StandardScaler;
//! use featrs::traits::{FeatureNamesOut, Fit};
//! use polars::prelude::{Column, DataFrame, NamedFrom, Series};
//!
//! let df = DataFrame::new(
//!     3,
//!     vec![Column::from(Series::new("x".into(), &[1.0_f64, 2.0, 3.0]))],
//! )?;
//!
//! let mut scaler = StandardScaler::new();
//! scaler.fit(df)?;
//!
//! let names = scaler.feature_names_out(&["x".to_string()])?;
//! assert_eq!(names, vec!["x".to_string()]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use crate::traits::{Error, Result};
use std::collections::HashSet;

/// A fitted transformer that can describe the columns its `transform` emits.
///
/// For transformers that use fitted state to describe their output, call
/// `feature_names_out` after a successful `fit`. The result depends on that
/// state (learned categories, selected columns, bin edges, …) and on
/// `input_columns`, which are the columns of the frame that would be passed
/// to `transform`, in frame order.
///
/// The returned names are exactly the output column names of `transform` for
/// that input, in output order. When `transform` would reject the input — a
/// missing fitted column, or a generated name that collides with an input
/// column — `feature_names_out` returns the same [`Error::InvalidInput`]
/// instead of a schema. Extra input columns are allowed only when `transform`
/// ignores them, matching `transform` exactly.
///
/// The default implementation returns the input names unchanged, including
/// before `fit`. It is available to third-party
/// [`DataFrameTransformer`](crate::pipeline::DataFrameTransformer) implementations
/// that preserve their input columns.
/// Transformers whose `transform` drops, renames, or generates columns must
/// override it.
pub trait FeatureNamesOut {
    /// Returns the output column names that `transform` will produce for a
    /// frame whose columns are `input_columns`, in output order.
    ///
    /// # Examples
    ///
    /// A pass-through implementation can use the default without fitting:
    ///
    /// ```rust
    /// use featrs::traits::FeatureNamesOut;
    ///
    /// struct PassThrough;
    /// impl FeatureNamesOut for PassThrough {}
    ///
    /// let columns = vec!["city".to_owned(), "zip".to_owned()];
    /// assert_eq!(PassThrough.feature_names_out(&columns)?, columns);
    /// # Ok::<(), featrs::traits::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Implementations that require fitted state return [`Error::NotFitted`]
    /// before a successful fit. Implementations return [`Error::InvalidInput`]
    /// when they cannot describe an output for this input (for example a
    /// single-column encoder given an empty input). The default always returns
    /// the supplied names.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        Ok(input_columns.to_vec())
    }
}

/// Return [`Error::NotFitted`] unless `fitted` is `true`.
pub(crate) fn ensure_fitted(fitted: bool, who: &str) -> Result<()> {
    if fitted {
        Ok(())
    } else {
        Err(Error::NotFitted(format!(
            "{who} has not been fitted. Call .fit(dataframe) before .feature_names_out()."
        )))
    }
}

/// Reject fitted state whose parts do not match each other.
///
/// `fit` always stores matching parts, so this only fails for saved state that
/// was edited or damaged before it was loaded (gh-747).
pub(crate) fn ensure_consistent(consistent: bool, who: &str) -> Result<()> {
    if consistent {
        return Ok(());
    }
    Err(Error::Computation(format!(
        "{who}: the fitted state is inconsistent, so the saved copy may be damaged. Fit again."
    )))
}

/// The learned `state` of a fitted transformer, or [`Error::NotFitted`] naming
/// the `method` that needed it.
///
/// `fitted` and `state` are checked together because deserialized input can set
/// one without the other.
pub(crate) fn fitted_state<T>(
    fitted: bool,
    state: Option<T>,
    who: &str,
    method: &str,
) -> Result<T> {
    fitted_state_by(fitted, state, who, "fit(dataframe)", method)
}

/// [`fitted_state`] for a transformer whose fit call is not `fit(dataframe)`.
pub(crate) fn fitted_state_by<T>(
    fitted: bool,
    state: Option<T>,
    who: &str,
    fit_call: &str,
    method: &str,
) -> Result<T> {
    state.filter(|_| fitted).ok_or_else(|| {
        Error::NotFitted(format!(
            "{who} has not been fitted. Call .{fit_call} before .{method}()."
        ))
    })
}

/// The identity plan: a fitted pass-through transformer emits its input names.
pub(crate) fn identity_names(
    fitted: bool,
    who: &str,
    input_columns: &[String],
) -> Result<Vec<String>> {
    ensure_fitted(fitted, who)?;
    Ok(input_columns.to_vec())
}

/// The learned column subset a select-based transformer emits.
///
/// Every learned column must be present in `input_columns`; extra input
/// columns are allowed and ignored, matching `transform`.
pub(crate) fn subset_names(
    fitted: bool,
    who: &str,
    learned: Option<&[String]>,
    input_columns: &[String],
) -> Result<Vec<String>> {
    let learned = fitted_state(fitted, learned, who, "feature_names_out")?;
    ensure_required_present(input_columns, learned, who)?;
    Ok(learned.to_vec())
}

/// Require every column in `required` to be present in `input_columns`.
///
/// Mirrors the missing-column guard in `transform`: a schema prediction for
/// a frame that `transform` would reject is an [`Error::InvalidInput`],
/// not a schema. Extra input columns are allowed.
pub(crate) fn ensure_required_present(
    input_columns: &[String],
    required: &[String],
    who: &str,
) -> Result<()> {
    let missing = match required {
        [] => None,
        [name] => (!input_columns.contains(name)).then_some(name),
        _ => {
            let present: HashSet<_> = input_columns.iter().map(String::as_str).collect();
            required
                .iter()
                .find(|name| !present.contains(name.as_str()))
        }
    };
    if let Some(name) = missing {
        return Err(Error::InvalidInput(format!(
            "{who}.feature_names_out: column '{name}' not found in the input columns."
        )));
    }
    Ok(())
}

/// Append generated names in order, rejecting collisions with any input
/// column or earlier generated name.
///
/// Mirrors the collision guard in `transform` for generators that return
/// [`Error::InvalidInput`] instead of overwriting: a schema prediction for
/// a frame that `transform` would reject is an error, not a schema.
pub(crate) fn with_fresh_generated_names(
    input_columns: &[String],
    generated: Vec<String>,
    who: &str,
) -> Result<Vec<String>> {
    let mut seen: HashSet<_> = input_columns.iter().map(String::as_str).collect();
    for name in &generated {
        if !seen.insert(name.as_str()) {
            return Err(Error::InvalidInput(format!(
                "{who}.feature_names_out: generated column '{name}' collides with an input \
                 column or another generated column."
            )));
        }
    }
    drop(seen);
    let mut names = input_columns.to_vec();
    names.extend(generated);
    Ok(names)
}

/// Reject duplicate names before a composition layer reports a schema.
pub(crate) fn ensure_unique_names(names: &[String], who: &str) -> Result<()> {
    let mut seen = HashSet::with_capacity(names.len());
    for name in names {
        if !seen.insert(name.as_str()) {
            return Err(Error::InvalidInput(format!(
                "{who}: output column '{name}' is produced by more than one source. Rename \
                 one of the outputs."
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitted_state_needs_both_the_flag_and_the_state() {
        assert_eq!(fitted_state(true, Some(1), "Test", "transform").unwrap(), 1);
        for (fitted, state) in [(false, Some(1)), (true, None)] {
            let err = fitted_state(fitted, state, "Test", "transform").unwrap_err();
            assert!(matches!(err, Error::NotFitted(_)));
        }
    }

    #[test]
    fn identity_names_rejects_unfitted() {
        let err = identity_names(false, "Test", &["a".to_string()]).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)));
    }

    #[test]
    fn subset_names_rejects_missing_selected() {
        let learned = vec!["a".to_string()];
        let err = subset_names(true, "Test", Some(&learned), &["b".to_string()]).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
        let names = subset_names(
            true,
            "Test",
            Some(&learned),
            &["b".to_string(), "a".to_string()],
        )
        .unwrap();
        assert_eq!(names, vec!["a".to_string()]);
    }

    #[test]
    fn with_fresh_generated_names_rejects_input_and_internal_collisions() {
        let input = vec!["a".to_string()];
        assert!(matches!(
            with_fresh_generated_names(&input, vec!["x".to_string(), "a".to_string()], "Test"),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            with_fresh_generated_names(&input, vec!["x".to_string(), "x".to_string()], "Test"),
            Err(Error::InvalidInput(_))
        ));
        assert_eq!(
            with_fresh_generated_names(&input, vec!["x".to_string(), "y".to_string()], "Test")
                .unwrap(),
            ["a", "x", "y"]
        );
    }

    #[test]
    fn ensure_unique_names_rejects_duplicates() {
        let names = vec!["a".to_string(), "a".to_string()];
        assert!(matches!(
            ensure_unique_names(&names, "Test"),
            Err(Error::InvalidInput(_))
        ));
    }
}
