//! Text feature extraction.
//!
//! Transformers in this module convert `String` columns into numeric feature
//! matrices. They follow the crate's usual contract: `fit` learns a vocabulary
//! from a text column of the training frame, and `transform` emits a new
//! `DataFrame` holding one column per learned term (the input text column is
//! not carried over). Terms that were not seen during `fit` are dropped.
//!
//! [`char_ngram_vectorizer::CharacterNGramVectorizer`] extracts overlapping
//! character n-grams, which capture sub-word structure and are robust to typos.
//! [`count_vectorizer::CountVectorizer`] counts whole words (or the n-grams of
//! words) as a bag-of-words feature matrix, and
//! [`tfidf_vectorizer::TFIDFVectorizer`] reweights those counts by inverse
//! document frequency so that terms occurring in many documents contribute
//! less.

use crate::traits::output_names::{ensure_consistent, ensure_required_present, fitted_state};
use crate::traits::{Error, Result};
use polars::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;

pub mod char_ngram_vectorizer;
pub mod count_vectorizer;
mod term_counts;
pub mod tfidf_vectorizer;

#[cfg(feature = "serde")]
fn default_max_ngram_work() -> usize {
    crate::util::DEFAULT_MAX_NGRAM_WORK
}

/// The options that the word and character vectorizers check in `fit`.
struct FitOptions<'a> {
    who: &'a str,
    column: Option<&'a String>,
    ngram_range: (usize, usize),
    min_df: usize,
    max_df: f64,
    max_features: Option<usize>,
}

impl FitOptions<'_> {
    /// The documents to fit on, once the frame and every option are valid.
    fn documents<'x>(&self, x: &'x DataFrame) -> Result<&'x StringChunked> {
        let who = self.who;
        if x.width() == 0 || x.height() == 0 {
            return Err(Error::InvalidInput(format!(
                "{who}.fit received an empty DataFrame. \
                 Provide at least one row and one column."
            )));
        }
        let column = self.column.ok_or_else(|| {
            Error::InvalidInput(format!(
                "{who}.fit: no column configured. \
                 Call .column(\"name\") before .fit()."
            ))
        })?;
        let documents = text_column(x, column, who, "fit")?;

        let (lo, hi) = self.ngram_range;
        if lo < 1 || lo > hi {
            return Err(Error::InvalidInput(format!(
                "{who}: invalid ngram_range ({lo}, {hi}); \
                 require 1 <= lower <= upper."
            )));
        }
        if self.min_df == 0 {
            return Err(Error::InvalidInput(format!("{who}: min_df must be >= 1.")));
        }
        if self.max_features == Some(0) {
            return Err(Error::InvalidInput(format!(
                "{who}: max_features must be >= 1."
            )));
        }
        if !(self.max_df > 0.0 && self.max_df <= 1.0) {
            return Err(Error::InvalidInput(format!(
                "{who}: max_df must be in (0.0, 1.0], got {}.",
                self.max_df
            )));
        }
        Ok(documents)
    }
}

/// The `String` column named `column`; `who` and `op` name the caller.
fn text_column<'x>(
    x: &'x DataFrame,
    column: &str,
    who: &str,
    op: &str,
) -> Result<&'x StringChunked> {
    let s = x
        .column(column)
        .map_err(|e| Error::InvalidInput(format!("{who}.{op}: column '{column}' not found. {e}")))?
        .as_materialized_series();
    s.str().map_err(|e| {
        Error::InvalidInput(format!(
            "{who}.{op}: column '{column}' has dtype {}; expected String. {e}",
            s.dtype()
        ))
    })
}

/// The document as the vectorizers read it.
fn normalize_case(doc: &str, lowercase: bool) -> Cow<'_, str> {
    if lowercase {
        Cow::Owned(doc.to_lowercase())
    } else {
        Cow::Borrowed(doc)
    }
}

/// One `Float64` column per term. Terms are the vocabulary's unique keys, so
/// the column names cannot collide.
fn count_frame(terms: &[String], counts: Vec<Vec<f64>>, n_rows: usize) -> Result<DataFrame> {
    let columns = terms
        .iter()
        .zip(counts)
        .map(|(term, counts)| Float64Chunked::from_vec(term.as_str().into(), counts).into_column())
        .collect();
    DataFrame::new(n_rows, columns).map_err(|e| Error::Computation(e.to_string()))
}

/// Check that `terms` and `vocabulary` describe the same columns. `fit` never
/// learns an empty term.
fn check_vocabulary(vocabulary: &HashMap<String, u32>, terms: &[String], who: &str) -> Result<()> {
    let matching = vocabulary.len() == terms.len()
        && terms.iter().enumerate().all(|(i, term)| {
            !term.is_empty()
                && vocabulary
                    .get(term)
                    .is_some_and(|&index| index as usize == i)
        });
    ensure_consistent(matching, who)
}

/// The learned terms, once the text column is among `input_columns`.
fn term_names(
    fitted: bool,
    column: Option<&String>,
    terms: &[String],
    who: &str,
    input_columns: &[String],
) -> Result<Vec<String>> {
    let column = fitted_state(fitted, column, who, "feature_names_out")?;
    ensure_required_present(input_columns, std::slice::from_ref(column), who)?;
    Ok(terms.to_vec())
}
