//! Text vectorizers: `CharacterNGramVectorizer`, `CountVectorizer`,
//! `TFIDFVectorizer`.

use featrs::traits::Fit;
use featrs::{Analyzer, IDFWeighting, NormMethod, TfWeighting, Tokenizer};
use pyo3::prelude::*;

use crate::errors::invalid_param;
use crate::native::native_transformer;
use crate::params::{choice, finite};
use crate::transformers::encoding::{message, probe_frame};

/// The vocabulary settings every vectorizer shares, validated up front so an
/// impossible value is a parameter error instead of an input error at fit.
fn check_vocabulary(
    ngram_range: (usize, usize),
    max_features: Option<usize>,
    min_df: usize,
    max_df: f64,
) -> PyResult<()> {
    let (lo, hi) = ngram_range;
    if lo < 1 || lo > hi {
        return Err(invalid_param(format!(
            "ngram_range must satisfy 1 <= min_n <= max_n, got ({lo}, {hi})"
        )));
    }
    if max_features == Some(0) {
        return Err(invalid_param("max_features must be >= 1 or None, got 0"));
    }
    if min_df == 0 {
        return Err(invalid_param("min_df must be >= 1, got 0"));
    }
    let max_df = finite("max_df", max_df)?;
    if !(max_df > 0.0 && max_df <= 1.0) {
        return Err(invalid_param(format!(
            "max_df must be in (0.0, 1.0], got {max_df}"
        )));
    }
    Ok(())
}

/// Require a budget of at least one.
fn budget(param: &str, value: usize) -> PyResult<usize> {
    if value == 0 {
        return Err(invalid_param(format!("{param} must be >= 1, got 0")));
    }
    Ok(value)
}

/// Parse `token_pattern` into a tokenizer, rejecting an invalid regex.
fn tokenizer(token_pattern: Option<String>) -> PyResult<Tokenizer> {
    let Some(pattern) = token_pattern else {
        return Ok(Tokenizer::Whitespace);
    };
    let tokenizer = Tokenizer::WordRegex(pattern);
    // featrs compiles the pattern at fit time; run that compile now on a
    // one-row probe so an invalid pattern is a parameter error.
    let mut probe = featrs::CountVectorizer::new()
        .column("x")
        .tokenizer(tokenizer.clone());
    probe
        .fit(probe_frame()?)
        .map_err(|e| invalid_param(format!("invalid token_pattern: {}", message(e))))?;
    Ok(tokenizer)
}

native_transformer! {
    /// Native `featrs::CharacterNGramVectorizer`.
    class CharacterNGramVectorizer(featrs::CharacterNGramVectorizer) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (
            column = None,
            analyzer = "char".to_owned(),
            ngram_range = (2, 4),
            max_features = None,
            min_df = 1,
            max_df = 1.0,
            lowercase = true,
            max_output_cells = None,
            max_terms = None,
            max_term_bytes = None,
            max_ngram_work = None,
        ))]
        fn new(
            column: Option<String>,
            analyzer: String,
            ngram_range: (usize, usize),
            max_features: Option<usize>,
            min_df: usize,
            max_df: f64,
            lowercase: bool,
            max_output_cells: Option<usize>,
            max_terms: Option<usize>,
            max_term_bytes: Option<usize>,
            max_ngram_work: Option<usize>,
        ) -> PyResult<featrs::CharacterNGramVectorizer> {
            check_vocabulary(ngram_range, max_features, min_df, max_df)?;
            let analyzer = choice(
                "analyzer",
                &analyzer,
                &[("char", Analyzer::CharOnly), ("char_wb", Analyzer::CharWb)],
            )?;
            let mut v = featrs::CharacterNGramVectorizer::new()
                .analyzer(analyzer)
                .ngram_range(ngram_range.0, ngram_range.1)
                .min_df(min_df)
                .max_df(max_df)
                .lowercase(lowercase);
            if let Some(c) = &column {
                v = v.column(c);
            }
            if let Some(n) = max_features {
                v = v.max_features(n);
            }
            if let Some(n) = max_output_cells {
                v = v.max_output_cells(budget("max_output_cells", n)?);
            }
            if let Some(n) = max_terms {
                v = v.max_terms(budget("max_terms", n)?);
            }
            if let Some(n) = max_term_bytes {
                v = v.max_term_bytes(budget("max_term_bytes", n)?);
            }
            if let Some(n) = max_ngram_work {
                v = v.max_ngram_work(budget("max_ngram_work", n)?);
            }
            Ok(v)
        }

        /// The learned terms in output order, or `None` before fit.
        fn vocabulary(&self, py: Python<'_>) -> PyResult<Option<Vec<String>>> {
            crate::native::with(py, &self.inner, |t| t.vocabulary().map(<[String]>::to_vec))
        }
    }
}

native_transformer! {
    /// Native `featrs::CountVectorizer`.
    class CountVectorizer(featrs::CountVectorizer) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (
            column = None,
            token_pattern = None,
            ngram_range = (1, 1),
            max_features = None,
            min_df = 1,
            max_df = 1.0,
            stop_words = None,
            lowercase = true,
            max_output_cells = None,
            max_ngram_work = None,
        ))]
        fn new(
            column: Option<String>,
            token_pattern: Option<String>,
            ngram_range: (usize, usize),
            max_features: Option<usize>,
            min_df: usize,
            max_df: f64,
            stop_words: Option<Vec<String>>,
            lowercase: bool,
            max_output_cells: Option<usize>,
            max_ngram_work: Option<usize>,
        ) -> PyResult<featrs::CountVectorizer> {
            check_vocabulary(ngram_range, max_features, min_df, max_df)?;
            let mut v = featrs::CountVectorizer::new()
                .tokenizer(tokenizer(token_pattern)?)
                .ngram_range(ngram_range.0, ngram_range.1)
                .min_df(min_df)
                .max_df(max_df)
                .lowercase(lowercase);
            if let Some(c) = &column {
                v = v.column(c);
            }
            if let Some(n) = max_features {
                v = v.max_features(n);
            }
            if let Some(words) = stop_words {
                v = v.stop_words(words);
            }
            if let Some(n) = max_output_cells {
                v = v.max_output_cells(budget("max_output_cells", n)?);
            }
            if let Some(n) = max_ngram_work {
                v = v.max_ngram_work(budget("max_ngram_work", n)?);
            }
            Ok(v)
        }

        /// The learned terms in output order, or `None` before fit.
        fn vocabulary(&self, py: Python<'_>) -> PyResult<Option<Vec<String>>> {
            crate::native::with(py, &self.inner, |t| t.vocabulary().map(<[String]>::to_vec))
        }
    }
}

const TF_WEIGHTINGS: &[(&str, TfWeighting)] = &[
    ("raw_count", TfWeighting::RawCount),
    ("term_frequency", TfWeighting::TermFrequency),
    ("binary", TfWeighting::Binary),
    ("log_tf", TfWeighting::LogTf),
];

const IDF_WEIGHTINGS: &[(&str, IDFWeighting)] = &[
    ("smoothed", IDFWeighting::Smoothed),
    ("unsmoothed", IDFWeighting::Unsmoothed),
    ("probabilistic", IDFWeighting::Probabilistic),
];

native_transformer! {
    /// Native `featrs::TFIDFVectorizer`.
    class TFIDFVectorizer(featrs::TFIDFVectorizer) {
        kind: unsupervised,
        inverse: no,
        serde: yes,
        #[pyo3(signature = (
            column = None,
            token_pattern = None,
            ngram_range = (1, 1),
            max_features = None,
            min_df = 1,
            max_df = 1.0,
            stop_words = None,
            lowercase = true,
            tf_weighting = "term_frequency".to_owned(),
            idf_weighting = "smoothed".to_owned(),
            norm = Some("l2".to_owned()),
            sublinear_tf = false,
            max_output_cells = None,
            max_ngram_work = None,
        ))]
        fn new(
            column: Option<String>,
            token_pattern: Option<String>,
            ngram_range: (usize, usize),
            max_features: Option<usize>,
            min_df: usize,
            max_df: f64,
            stop_words: Option<Vec<String>>,
            lowercase: bool,
            tf_weighting: String,
            idf_weighting: String,
            norm: Option<String>,
            sublinear_tf: bool,
            max_output_cells: Option<usize>,
            max_ngram_work: Option<usize>,
        ) -> PyResult<featrs::TFIDFVectorizer> {
            check_vocabulary(ngram_range, max_features, min_df, max_df)?;
            let norm = match norm.as_deref() {
                None => NormMethod::None,
                Some(n) => choice("norm", n, &[("l1", NormMethod::L1), ("l2", NormMethod::L2)])?,
            };
            let mut v = featrs::TFIDFVectorizer::new()
                .tokenizer(tokenizer(token_pattern)?)
                .ngram_range(ngram_range.0, ngram_range.1)
                .min_df(min_df)
                .max_df(max_df)
                .lowercase(lowercase)
                .tf_weighting(choice("tf_weighting", &tf_weighting, TF_WEIGHTINGS)?)
                .idf_weighting(choice("idf_weighting", &idf_weighting, IDF_WEIGHTINGS)?)
                .norm(norm)
                .sublinear_tf(sublinear_tf);
            if let Some(c) = &column {
                v = v.column(c);
            }
            if let Some(n) = max_features {
                v = v.max_features(n);
            }
            if let Some(words) = stop_words {
                v = v.stop_words(words);
            }
            if let Some(n) = max_output_cells {
                v = v.max_output_cells(budget("max_output_cells", n)?);
            }
            if let Some(n) = max_ngram_work {
                v = v.max_ngram_work(budget("max_ngram_work", n)?);
            }
            Ok(v)
        }

        /// The learned terms in output order, or `None` before fit.
        fn vocabulary(&self, py: Python<'_>) -> PyResult<Option<Vec<String>>> {
            crate::native::with(py, &self.inner, |t| t.vocabulary().map(<[String]>::to_vec))
        }

        /// The inverse document frequency of each term, or `None` before fit.
        fn idf(&self, py: Python<'_>) -> PyResult<Option<Vec<f64>>> {
            crate::native::with(py, &self.inner, |t| t.idf().map(<[f64]>::to_vec))
        }
    }
}

/// Register this module's classes.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CharacterNGramVectorizer>()?;
    m.add_class::<CountVectorizer>()?;
    m.add_class::<TFIDFVectorizer>()?;
    Ok(())
}
