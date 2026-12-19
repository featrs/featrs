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

pub mod char_ngram_vectorizer;
pub mod count_vectorizer;
pub mod tfidf_vectorizer;

#[cfg(feature = "serde")]
fn default_max_ngram_work() -> usize {
    crate::util::DEFAULT_MAX_NGRAM_WORK
}
