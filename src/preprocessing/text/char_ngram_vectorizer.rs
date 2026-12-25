//! Character n-gram vectorization.
//!
//! [`CharacterNGramVectorizer`] turns a `String` column into character-level
//! n-gram counts. Unlike word-level vectorization, the analyzer never splits on
//! word boundaries (unless `Analyzer::CharWb` is selected), so the features
//! capture morphology, typo tolerance, and sub-word structure.

use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{ensure_fitted, ensure_required_present};
use crate::traits::{Error, Fit, Result, Transform};
use crate::util::{
    DEFAULT_MAX_NGRAM_WORK, DEFAULT_MAX_OUTPUT_CELLS, DEFAULT_MAX_TERM_BYTES, DEFAULT_MAX_TERMS,
    check_output_cells, check_term_count,
};
use polars::prelude::*;
use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};

/// Which characters the n-grams are extracted from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Analyzer {
    /// Extract n-grams over the entire string, spaces included.
    #[default]
    CharOnly,
    /// Extract n-grams within word boundaries: each whitespace-separated word
    /// is padded with a leading and trailing space and analyzed on its own, so
    /// n-grams never span two words.
    CharWb,
}

/// Convert a text column into character n-gram term counts.
///
/// `fit` learns a vocabulary of character n-grams from the configured column
/// (`min_df`/`max_df` filter by document frequency, `max_features` then keeps
/// the most frequent terms). `transform` counts, per document, how often each
/// learned n-gram occurs and returns a new `DataFrame` with one `Float64`
/// column per term, named after the n-gram itself — a term can be whitespace
/// only, e.g. `" "` under `ngram_range(1, 1)`. Unknown n-grams are dropped. The
/// input column is not carried over, so the output width equals the vocabulary
/// size. A vocabulary that ends up empty is returned as a frame with no
/// columns but one row per document, so the output stays row-aligned with the
/// input.
/// `null` cells contribute no n-grams but still count as documents for the
/// `min_df`/`max_df` denominators.
///
/// Ties in the `max_features` ranking (equal corpus frequency) are broken
/// alphabetically, so the emitted column order is deterministic across runs.
/// `min_df == 0` and `max_features(0)` are rejected at fit time.
///
/// `char`-level runs of whitespace are collapsed to a single space under
/// [`Analyzer::CharOnly`], as scikit-learn's `char` analyzer does, so `"a␣␣b"`
/// and `"a␣b"` produce the same n-grams. Under [`Analyzer::CharWb`] a word whose
/// padded length — its character count plus the two boundary spaces — is below
/// the lower bound of `ngram_range` produces no n-grams at all (scikit-learn
/// instead emits the padded word once); this keeps the guarantee that every
/// generated term is exactly as long as its n, and matches the "text shorter
/// than the minimum n yields an all-zero row" contract. Note that a one-word
/// document is therefore measured with its two padding spaces.
///
/// The vocabulary — and therefore the output width — grows quickly with the
/// upper bound of `ngram_range`: the number of distinct n-grams of a document
/// grows roughly with the square of its length. `max_features` caps the
/// emitted vocabulary but not the work `fit` does to rank it, so `fit` bounds
/// the intermediate vocabulary itself, per key and before the key is
/// allocated: it stops with [`Error::InvalidInput`] as soon as a document
/// would add an n-gram beyond [`max_terms`](Self::max_terms) distinct terms
/// (default [`DEFAULT_MAX_TERMS`]) or beyond the
/// [`max_term_bytes`](Self::max_term_bytes) bytes those keys occupy (default
/// [`DEFAULT_MAX_TERM_BYTES`]), counting each key's characters, allocator
/// overhead and hash-map capacity. Both budgets measure the vocabulary the
/// corpus shares, not occurrences: many short documents that repeat the same
/// n-grams cost one key each, so 40,000 rows of `"hello world"` fit with 27
/// terms. `max_features` does not lower this cost either — it truncates the
/// vocabulary only after it has been ranked.
///
/// Key memory does not bound time, so a separate
/// [`max_ngram_work`](Self::max_ngram_work) budget catches the other extreme:
/// a document that would make `fit` copy too many characters while
/// enumerating a wide range over a long string, even when it offers few
/// distinct keys. It is rejected before the first n-gram is generated.
/// `transform` applies the same per-document budget to the lengths present in
/// the fitted vocabulary. It separately rejects an output larger than
/// [`max_output_cells`](Self::max_output_cells) before allocating it.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::text::char_ngram_vectorizer::CharacterNGramVectorizer;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("text".into(), &["hello"]));
/// let df = DataFrame::new(1, vec![col])?;
///
/// let mut v = CharacterNGramVectorizer::new().column("text").ngram_range(2, 2);
/// v.fit(df.clone())?;
/// let gram_counts = v.transform(df)?;
///
/// assert_eq!(gram_counts.width(), 4);
/// let names: Vec<String> = gram_counts
///     .get_column_names()
///     .iter()
///     .map(|n| n.to_string())
///     .collect();
/// assert_eq!(names, vec!["el", "he", "ll", "lo"]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CharacterNGramVectorizer {
    fitted: bool,
    column: Option<String>,
    analyzer: Analyzer,
    ngram_range: (usize, usize),
    max_features: Option<usize>,
    min_df: usize,
    max_df: f64,
    lowercase: bool,
    max_output_cells: usize,
    max_terms: usize,
    max_term_bytes: usize,
    max_ngram_work: usize,
    vocabulary: Option<HashMap<String, u32>>,
    /// Terms in vocabulary-index order (`terms[i]` is the term whose vocabulary
    /// index is `i`), so `transform` emits columns deterministically instead of
    /// iterating the `HashMap`.
    terms: Vec<String>,
}

impl CharacterNGramVectorizer {
    /// Create a new `CharacterNGramVectorizer` with default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the name of the `String` column to vectorize.
    pub fn column(mut self, c: &str) -> Self {
        self.column = Some(c.to_string());
        self.reset();
        self
    }

    /// Set the analyzer (default [`Analyzer::CharOnly`]).
    pub fn analyzer(mut self, a: Analyzer) -> Self {
        self.analyzer = a;
        self.reset();
        self
    }

    /// Set the inclusive n-gram length range (default `(2, 4)`).
    pub fn ngram_range(mut self, lo: usize, hi: usize) -> Self {
        self.ngram_range = (lo, hi);
        self.reset();
        self
    }

    /// Keep at most `n` terms, ranked by corpus frequency (`n >= 1`).
    pub fn max_features(mut self, n: usize) -> Self {
        self.max_features = Some(n);
        self.reset();
        self
    }

    /// Drop terms appearing in fewer than `n` documents (default `1`).
    pub fn min_df(mut self, n: usize) -> Self {
        self.min_df = n;
        self.reset();
        self
    }

    /// Drop terms appearing in more than this fraction of documents
    /// (default `1.0`, i.e. no upper bound).
    pub fn max_df(mut self, p: f64) -> Self {
        self.max_df = p;
        self.reset();
        self
    }

    /// Lowercase the text before extracting n-grams (default `true`).
    pub fn lowercase(mut self, b: bool) -> Self {
        self.lowercase = b;
        self.reset();
        self
    }

    /// The largest output, in rows times vocabulary terms, that `transform`
    /// will build (default [`DEFAULT_MAX_OUTPUT_CELLS`]).
    ///
    /// A larger output is rejected with [`Error::InvalidInput`] before the
    /// count matrix is allocated. Raise the budget when the memory is
    /// available, or cap the vocabulary with `max_features`.
    pub fn max_output_cells(mut self, n: usize) -> Self {
        self.max_output_cells = n;
        self
    }

    /// The largest number of **distinct** n-grams `fit` will collect
    /// (default [`DEFAULT_MAX_TERMS`]).
    ///
    /// The budget bounds the vocabulary `fit` accumulates, the same way
    /// `max_terms` bounds the generated terms of `PolynomialFeatures`,
    /// `InteractionFeatures` and `RatioFeatures`. It does not bound n-gram
    /// occurrences: 40,000 rows of `"hello world"` contain 1,080,000
    /// occurrences and still fit, because they share 27 distinct terms.
    /// `max_features` does not lower this cost either — it truncates the
    /// vocabulary only after it has been ranked.
    ///
    /// A corpus that reaches the budget is rejected with
    /// [`Error::InvalidInput`]. Raise it when the memory is available, or
    /// shorten `ngram_range`. This is separate from
    /// [`max_output_cells`](Self::max_output_cells), which bounds the dense
    /// matrix `transform` builds after fitting, and from
    /// [`max_term_bytes`](Self::max_term_bytes), which bounds what those keys
    /// weigh.
    ///
    /// Calling this after `fit` discards the fitted vocabulary, unlike
    /// [`max_output_cells`](Self::max_output_cells), which leaves it intact.
    pub fn max_terms(mut self, n: usize) -> Self {
        self.max_terms = n;
        self.reset();
        self
    }

    /// The largest number of bytes the intermediate n-gram vocabulary may
    /// hold (default [`DEFAULT_MAX_TERM_BYTES`]).
    ///
    /// Every distinct n-gram is an owned `Vec<char>` key, so `fit` costs
    /// `size_of::<char>()` bytes per key character plus the allocator's
    /// per-allocation header, the `Vec` header, the value and the hash-map
    /// slot with its load-factor headroom — memory that a term *count* budget
    /// never sees. Under `ngram_range(50_000, 50_000)` a 100 KB document
    /// offers only 50,001 distinct n-grams, but each key costs about 200 KB,
    /// so holding them would cost about 10 GB.
    ///
    /// The budget is charged per key, and a key is only allocated once it
    /// fits: a document whose next n-gram would put the vocabulary over the
    /// budget is rejected with [`Error::InvalidInput`] before that key exists,
    /// so a single row cannot outrun the limit and `fit` holds at most one
    /// vocabulary's worth of keys. Repeated occurrences of a key that is
    /// already in the vocabulary cost nothing.
    ///
    /// This bounds memory only. [`max_ngram_work`](Self::max_ngram_work)
    /// bounds the time spent enumerating one document, which neither budget
    /// measures.
    ///
    /// Calling this after `fit` discards the fitted vocabulary.
    pub fn max_term_bytes(mut self, n: usize) -> Self {
        self.max_term_bytes = n;
        self.reset();
        self
    }

    /// The largest sum of candidate n-gram lengths per document in `fit`
    /// or `transform` (default [`DEFAULT_MAX_NGRAM_WORK`]).
    ///
    /// This bounds **work**, not memory. Fitting considers the configured
    /// n-gram range. Transformation considers only lengths present in the
    /// fitted vocabulary and charges each candidate even if it does not
    /// match a learned term. A key budget alone cannot bound
    /// time: `"a".repeat(1500)` under `ngram_range(1, 1500)` offers only 1,500
    /// distinct keys, about 130 KB of them, yet it spends 563,625,500
    /// characters of hashing to find them. A document over the budget is
    /// rejected with [`Error::InvalidInput`] before its first n-gram is
    /// generated.
    /// Under [`Analyzer::CharWb`] the total covers every padded word, so a
    /// short first word cannot let the vocabulary check run early.
    ///
    /// The budget counts occurrences, not distinct keys: a repeated n-gram
    /// inside one document spends it again, because the time is spent again.
    /// Many rows share the corpus vocabulary and each gets the budget to
    /// itself, so splitting a long document across rows is the way to fit it.
    /// Raise the budget when the enumeration time is acceptable.
    ///
    /// Calling this after `fit` discards the fitted vocabulary.
    pub fn max_ngram_work(mut self, n: usize) -> Self {
        self.max_ngram_work = n;
        self.reset();
        self
    }

    /// The learned terms in output-column order, or `None` before `fit`.
    pub fn vocabulary(&self) -> Option<&[String]> {
        self.fitted.then_some(self.terms.as_slice())
    }

    /// Discard the learned vocabulary.
    ///
    /// Every configuration change invalidates the vocabulary it was learned
    /// from, so a setter called after `fit` cannot leave `transform` applying a
    /// stale vocabulary to the new configuration.
    fn reset(&mut self) {
        self.fitted = false;
        self.vocabulary = None;
        self.terms.clear();
    }
}

impl Default for CharacterNGramVectorizer {
    fn default() -> Self {
        Self {
            fitted: false,
            column: None,
            analyzer: Analyzer::CharOnly,
            ngram_range: (2, 4),
            max_features: None,
            min_df: 1,
            max_df: 1.0,
            lowercase: true,
            max_output_cells: DEFAULT_MAX_OUTPUT_CELLS,
            max_terms: DEFAULT_MAX_TERMS,
            max_term_bytes: DEFAULT_MAX_TERM_BYTES,
            max_ngram_work: DEFAULT_MAX_NGRAM_WORK,
            vocabulary: None,
            terms: Vec::new(),
        }
    }
}

/// Collapse each run of two or more whitespace characters into a single space.
///
/// This mirrors the whitespace normalization scikit-learn's `char` analyzer
/// applies before slicing n-grams; a lone whitespace character is left as-is.
/// `Analyzer::CharWb` needs no normalization because splitting on whitespace
/// already discards the difference between one and several separators.
fn collapse_whitespace_runs(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch.is_whitespace() && chars.peek().is_some_and(|next| next.is_whitespace()) {
            out.push(' ');
            while chars.peek().is_some_and(|next| next.is_whitespace()) {
                chars.next();
            }
        } else {
            out.push(ch);
        }
    }
    out
}

/// Visit every character n-gram of length `lo..=hi` as a slice, propagating
/// the first error from `f`.
fn try_for_each_ngram(
    chars: &[char],
    lo: usize,
    hi: usize,
    mut f: impl FnMut(&[char]) -> Result<()>,
) -> Result<()> {
    let len = chars.len();
    let hi = hi.min(len);
    // `lo..=hi` is empty when `lo > hi`, so short strings simply yield nothing.
    for n in lo..=hi {
        for start in 0..=(len - n) {
            f(&chars[start..start + n])?;
        }
    }
    Ok(())
}

/// Check the work for a whole document before visiting any candidates of
/// the learned lengths. Both passes use the same normalized characters or
/// the same padded word lengths.
fn for_each_fitted_ngram(
    text: &str,
    analyzer: Analyzer,
    lengths: &BTreeSet<usize>,
    row: usize,
    max_work: usize,
    mut f: impl FnMut(&[char]),
) -> Result<()> {
    let run_work = |len: usize| {
        lengths.range(..=len).fold(0u128, |work, &n| {
            work.saturating_add((len - n + 1) as u128 * n as u128)
        })
    };
    let mut visit = |chars: &[char]| {
        for &n in lengths.range(..=chars.len()) {
            for gram in chars.windows(n) {
                f(gram);
            }
        }
    };
    match analyzer {
        Analyzer::CharOnly => {
            let normalized = collapse_whitespace_runs(text);
            let chars: Vec<char> = normalized.chars().collect();
            check_ngram_work(row, run_work(chars.len()), max_work)?;
            visit(&chars);
        }
        Analyzer::CharWb => {
            let work = text.split_whitespace().fold(0u128, |work, word| {
                work.saturating_add(run_work(word.chars().count() + 2))
            });
            check_ngram_work(row, work, max_work)?;
            for word in text.split_whitespace() {
                let mut padded = Vec::with_capacity(word.chars().count() + 2);
                padded.push(' ');
                padded.extend(word.chars());
                padded.push(' ');
                visit(&padded);
            }
        }
    }
    Ok(())
}

/// The number of candidate characters for a run of `len` characters under
/// `lo..=hi`, in closed form: `Σ (len - n + 1) · n` over the
/// range, clipped to the run length. That is the hashing work of the run — one
/// unit per character of every n-gram — not the number of n-grams.
///
/// Saturating arithmetic keeps an absurd length from panicking; it only
/// saturates far past any usable budget.
fn ngram_char_count(len: usize, lo: usize, hi: usize) -> u128 {
    let hi = hi.min(len);
    if lo > hi {
        return 0;
    }
    let width = (hi - lo + 1) as u128;
    let len = len as u128;
    let lo = lo as u128;
    let hi = hi as u128;
    // (len + 1) * Σn - Σn², with Σn² split into the two closed-form prefixes.
    let sum_n = (lo + hi).saturating_mul(width) / 2;
    let sum_sq_hi = hi.saturating_mul(hi + 1).saturating_mul(2 * hi + 1) / 6;
    let below = lo - 1;
    let sum_sq_below = below
        .saturating_mul(below + 1)
        .saturating_mul(2 * below + 1)
        / 6;
    (len + 1)
        .saturating_mul(sum_n)
        .saturating_sub(sum_sq_hi.saturating_sub(sum_sq_below))
}

/// What `fit` keeps for every distinct n-gram: how many documents produced it,
/// how often the corpus produces it, and the last row that did. The last row
/// is what lets a row update `stats` in place instead of accumulating a second
/// map of its own, so repeats inside one row do not need a separate pass.
type NgramStats = (u64, u64, usize);

/// Bytes a distinct n-gram key costs in `stats`, charged before the key is
/// allocated.
///
/// Everything the map keeps alive for one entry is covered, not just the
/// characters a term-count budget sees:
///
/// * the `char` payload, `len * size_of::<char>()`, rounded up to the
///   allocator's 16-byte granularity plus its 16-byte chunk header;
/// * the `Vec<char>` header, which sits inline in the map slot before the
///   value;
/// * hashbrown's control byte, and the `8/7` load factor that sizes the bucket
///   array above the live entry count.
///
/// The charge is a slight over-estimate of what the allocator actually hands
/// out, so the budget is a ceiling on resident bytes rather than on the
/// characters alone.
fn ngram_key_bytes(len: usize) -> usize {
    const CHUNK_ALIGN: usize = 16;
    const CHUNK_HEADER: usize = 16;
    let payload = len
        .saturating_mul(std::mem::size_of::<char>())
        .saturating_add(CHUNK_ALIGN - 1)
        & !(CHUNK_ALIGN - 1);
    let slot = std::mem::size_of::<(Vec<char>, NgramStats)>() + 1;
    let table = slot.saturating_mul(8).div_ceil(7);
    payload.saturating_add(CHUNK_HEADER).saturating_add(table)
}

/// Reject `row` when enumerating its n-grams would process more characters than
/// `max_work`, before any of them is generated.
///
/// This bounds time, not memory: the key budgets already refuse to allocate a
/// key that does not fit, but they cannot see how many occurrences a row
/// walks past before it finds a new one.
fn check_ngram_work(row: usize, chars: u128, max_work: usize) -> Result<()> {
    if chars <= max_work as u128 {
        return Ok(());
    }
    Err(Error::InvalidInput(format!(
        "CharacterNGramVectorizer: row {row} would enumerate {chars} n-gram characters, over the \
         max_ngram_work budget of {max_work}. Split the document into rows, shorten ngram_range, \
         or raise the budget with .max_ngram_work(n)."
    )))
}

impl Fit<DataFrame> for CharacterNGramVectorizer {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Reset state first so a failed re-fit cannot leave stale state.
        self.reset();

        if x.width() == 0 || x.height() == 0 {
            return Err(Error::InvalidInput(
                "CharacterNGramVectorizer.fit received an empty DataFrame. \
                 Provide at least one row and one column."
                    .into(),
            ));
        }

        let column = self.column.as_ref().ok_or_else(|| {
            Error::InvalidInput(
                "CharacterNGramVectorizer.fit: no column configured. \
                 Call .column(\"name\") before .fit()."
                    .into(),
            )
        })?;
        let s = x
            .column(column.as_str())
            .map_err(|e| {
                Error::InvalidInput(format!(
                    "CharacterNGramVectorizer.fit: column '{}' not found. {}",
                    column, e
                ))
            })?
            .as_materialized_series();
        let ca = s.str().map_err(|e| {
            Error::InvalidInput(format!(
                "CharacterNGramVectorizer.fit: column '{}' has dtype {}; expected String. {}",
                column,
                s.dtype(),
                e
            ))
        })?;

        let (lo, hi) = self.ngram_range;
        if lo < 1 || lo > hi {
            return Err(Error::InvalidInput(format!(
                "CharacterNGramVectorizer: invalid ngram_range ({}, {}); \
                 require 1 <= lower <= upper.",
                lo, hi
            )));
        }
        if self.min_df == 0 {
            return Err(Error::InvalidInput(
                "CharacterNGramVectorizer: min_df must be >= 1.".into(),
            ));
        }
        if self.max_features == Some(0) {
            return Err(Error::InvalidInput(
                "CharacterNGramVectorizer: max_features must be >= 1.".into(),
            ));
        }
        if !(self.max_df > 0.0 && self.max_df <= 1.0) {
            return Err(Error::InvalidInput(format!(
                "CharacterNGramVectorizer: max_df must be in (0.0, 1.0], got {}.",
                self.max_df
            )));
        }

        // Bound the vocabulary as it grows, not a corpus-wide occurrence total:
        // the map is what costs memory, and the cost of a key is what it holds,
        // not one term. `max_features` ranks a vocabulary that has to exist
        // first, so it is not a fit-time bound; these budgets are.
        let (max_terms, max_term_bytes, max_work) =
            (self.max_terms, self.max_term_bytes, self.max_ngram_work);
        let n_docs = x.height() as f64;
        // One entry per distinct n-gram. A row updates this map in place rather
        // than counting into a map of its own: a document's distinct keys can
        // be orders of magnitude larger than the vocabulary budget, and a
        // temporary map would allocate all of them before any limit ran.
        let mut stats: HashMap<Vec<char>, NgramStats> = HashMap::new();
        // Bytes charged for the distinct keys in `stats`.
        let mut key_bytes = 0usize;
        for (row, doc) in ca.iter().enumerate() {
            let Some(doc) = doc else { continue };
            let text: Cow<str> = if self.lowercase {
                Cow::Owned(doc.to_lowercase())
            } else {
                Cow::Borrowed(doc)
            };
            // One n-gram at a time, straight into `stats`. A key that is
            // already known costs no allocation; a new key is checked against
            // both budgets *before* `to_vec` allocates it, so the row cannot
            // collect past the limits and `fit` holds at most one vocabulary.
            let mut push = |gram: &[char]| -> Result<()> {
                if let Some((doc_freq, total_freq, last_row)) = stats.get_mut(gram) {
                    *total_freq += 1;
                    if *last_row != row {
                        *last_row = row;
                        *doc_freq += 1;
                    }
                    return Ok(());
                }
                let distinct = stats.len();
                check_term_count(
                    "CharacterNGramVectorizer",
                    distinct.checked_add(1),
                    max_terms,
                )?;
                let cost = ngram_key_bytes(gram.len());
                let charged = key_bytes.saturating_add(cost);
                if charged > max_term_bytes {
                    return Err(Error::InvalidInput(format!(
                        "CharacterNGramVectorizer: the {} distinct n-grams collected so far need \
                         {charged} bytes of key payload and hash-map storage, over the \
                         max_term_bytes budget of {max_term_bytes}. Shorten ngram_range, drop \
                         documents, or raise the budget with .max_term_bytes(n).",
                        distinct + 1,
                    )));
                }
                stats.insert(gram.to_vec(), (1, 1, row));
                key_bytes = charged;
                Ok(())
            };
            match self.analyzer {
                Analyzer::CharOnly => {
                    // Normalized once: the work estimate and the enumeration
                    // read the same characters.
                    let normalized = collapse_whitespace_runs(&text);
                    let chars: Vec<char> = normalized.chars().collect();
                    check_ngram_work(row, ngram_char_count(chars.len(), lo, hi), max_work)?;
                    try_for_each_ngram(&chars, lo, hi, &mut push)?;
                }
                Analyzer::CharWb => {
                    // Count every padded word before enumerating any of them.
                    // Checking after each word let a short prefix fit the
                    // budget, so the vocabulary limit could fire first and send
                    // the caller to `max_terms` for a document that was already
                    // over the work budget.
                    let mut doc_chars = 0u128;
                    for word in text.split_whitespace() {
                        let padded_len = word.chars().count().saturating_add(2);
                        doc_chars = doc_chars.saturating_add(ngram_char_count(padded_len, lo, hi));
                    }
                    check_ngram_work(row, doc_chars, max_work)?;
                    for word in text.split_whitespace() {
                        let mut padded = Vec::with_capacity(word.chars().count() + 2);
                        padded.push(' ');
                        padded.extend(word.chars());
                        padded.push(' ');
                        try_for_each_ngram(&padded, lo, hi, &mut push)?;
                    }
                }
            }
        }

        let mut kept: Vec<(Vec<char>, u64)> = stats
            .into_iter()
            .filter(|(_, (doc_freq, _, _))| {
                *doc_freq >= self.min_df as u64 && *doc_freq as f64 / n_docs <= self.max_df
            })
            .map(|(gram, (_, total_freq, _))| (gram, total_freq))
            .collect();
        // Deterministic ranking: most frequent first, alphabetically on ties.
        kept.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if let Some(max) = self.max_features {
            kept.truncate(max);
        }

        let mut vocabulary = HashMap::with_capacity(kept.len());
        for (idx, (gram, _)) in kept.into_iter().enumerate() {
            let term: String = gram.iter().collect();
            vocabulary.insert(term.clone(), idx as u32);
            self.terms.push(term);
        }
        self.vocabulary = Some(vocabulary);
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for CharacterNGramVectorizer {
    type Output = DataFrame;

    /// Count the fitted vocabulary's n-grams per document.
    ///
    /// Returns a frame of `Float64` counts (one column per term, one row per
    /// document). When the vocabulary is empty the result has no columns but
    /// still one row per document.
    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        let not_fitted = || {
            Error::NotFitted(
                "CharacterNGramVectorizer has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            )
        };
        if !self.fitted {
            return Err(not_fitted());
        }
        let vocabulary = self.vocabulary.as_ref().ok_or_else(not_fitted)?;

        let column = self.column.as_ref().ok_or_else(not_fitted)?;
        let s = x
            .column(column.as_str())
            .map_err(|e| {
                Error::InvalidInput(format!(
                    "CharacterNGramVectorizer.transform: column '{}' not found. {}",
                    column, e
                ))
            })?
            .as_materialized_series();
        let ca = s.str().map_err(|e| {
            Error::InvalidInput(format!(
                "CharacterNGramVectorizer.transform: column '{}' has dtype {}; \
                 expected String. {}",
                column,
                s.dtype(),
                e
            ))
        })?;

        if vocabulary.is_empty() {
            // Keep one (empty) row per document so the output stays
            // row-aligned with the input.
            return Ok(DataFrame::empty_with_height(x.height()));
        }

        let n_rows = x.height();
        check_output_cells(
            "CharacterNGramVectorizer",
            n_rows,
            self.terms.len(),
            self.max_output_cells,
        )?;
        // Look terms up by character slice so counting allocates nothing per
        // occurrence (only once per vocabulary entry, here).
        let lookup: HashMap<Vec<char>, u32> = vocabulary
            .iter()
            .map(|(term, idx)| (term.chars().collect(), *idx))
            .collect();
        let lengths = lookup.keys().map(Vec::len).collect();
        let mut counts = vec![vec![0.0f64; n_rows]; self.terms.len()];
        for (row, doc) in ca.iter().enumerate() {
            let Some(doc) = doc else { continue };
            let text: Cow<str> = if self.lowercase {
                Cow::Owned(doc.to_lowercase())
            } else {
                Cow::Borrowed(doc)
            };
            for_each_fitted_ngram(
                &text,
                self.analyzer,
                &lengths,
                row,
                self.max_ngram_work,
                |gram| {
                    if let Some(idx) = lookup.get(gram) {
                        counts[*idx as usize][row] += 1.0;
                    }
                },
            )?;
        }

        let out_cols: Vec<Column> = self
            .terms
            .iter()
            .enumerate()
            .map(|(idx, term)| Column::from(Series::new(term.as_str().into(), &counts[idx])))
            .collect();

        DataFrame::new(n_rows, out_cols).map_err(|e| Error::Computation(e.to_string()))
    }
}

impl FeatureNamesOut for CharacterNGramVectorizer {
    /// One column per learned term, named after the term, in vocabulary order.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "CharacterNGramVectorizer")?;
        let column = self.column.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "CharacterNGramVectorizer has not been fitted. \
                 Call .fit(dataframe) before .feature_names_out()."
                    .into(),
            )
        })?;
        ensure_required_present(
            input_columns,
            std::slice::from_ref(column),
            "CharacterNGramVectorizer",
        )?;
        Ok(self.terms.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn char_ngram_vectorizer_reports_its_fitted_vocabulary() {
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(1, 1);
        assert!(v.vocabulary().is_none());
        v.fit(make_df(&["b a", "b"])).unwrap();
        assert_eq!(v.vocabulary().unwrap(), ["b", " ", "a"]);
    }

    fn make_df(docs: &[&str]) -> DataFrame {
        let col = Column::from(Series::new("text".into(), docs));
        DataFrame::new(docs.len(), vec![col]).unwrap()
    }

    /// Sum of one output column, or `0.0` if the term is not in the vocabulary.
    fn column_sum(df: &DataFrame, name: &str) -> f64 {
        match df.column(name) {
            Ok(c) => c
                .as_materialized_series()
                .f64()
                .unwrap()
                .sum()
                .unwrap_or(0.0),
            Err(_) => 0.0,
        }
    }

    /// `"hello"` with `(2, 3)` yields exactly the 7 expected n-grams; columns
    /// are emitted in vocabulary-index order (frequency desc, then alphabetical).
    #[test]
    fn test_hello_char_only_bigrams_and_trigrams() {
        let df = make_df(&["hello"]);
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 3);
        v.fit(df.clone()).unwrap();
        let out = v.transform(df).unwrap();

        assert_eq!(out.width(), 7);
        assert_eq!(out.height(), 1);
        let names: Vec<&str> = out.get_column_names().iter().map(|n| n.as_str()).collect();
        assert_eq!(names, vec!["el", "ell", "he", "hel", "ll", "llo", "lo"]);
    }

    /// `Analyzer::CharWb` analyzes each word on its own, padded with boundary
    /// spaces, so no n-gram spans two words; `CharOnly` on the same input does
    /// produce the spanning n-gram.
    #[test]
    fn test_char_wb_respects_word_boundaries() {
        let df = make_df(&["hello world"]);
        let mut wb = CharacterNGramVectorizer::new()
            .column("text")
            .analyzer(Analyzer::CharWb)
            .ngram_range(2, 3);
        wb.fit(df.clone()).unwrap();
        let out = wb.transform(df.clone()).unwrap();

        // 7 chars in " hello " and " world " each: 6 + 6 bigrams, 5 + 5 trigrams.
        assert_eq!(out.width(), 22);
        assert_eq!(column_sum(&out, " h"), 1.0);
        assert_eq!(column_sum(&out, "o "), 1.0);
        assert_eq!(column_sum(&out, " w"), 1.0);
        assert_eq!(column_sum(&out, "d "), 1.0);
        // The word-spanning n-gram only exists under CharOnly.
        assert!(out.column("o w").is_err(), "CharWb must not span words");

        let mut co = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 3);
        co.fit(df.clone()).unwrap();
        let co_out = co.transform(df).unwrap();
        assert_eq!(column_sum(&co_out, "o w"), 1.0);
    }

    /// `min_df`/`max_df` filter by document frequency; `max_features` keeps the
    /// most frequent terms; and the column order is deterministic, breaking
    /// frequency ties alphabetically.
    #[test]
    fn test_df_filters_max_features_and_deterministic_order() {
        // "ab" appears in 2 of 3 documents, "ac" in 1.
        let df = make_df(&["ab", "ab", "ac"]);

        let mut min_df = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 2)
            .min_df(2);
        min_df.fit(df.clone()).unwrap();
        let out = min_df.transform(df.clone()).unwrap();
        assert_eq!(out.width(), 1);
        assert_eq!(out.get_column_names()[0].as_str(), "ab");

        let mut max_df = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 2)
            .max_df(0.5);
        max_df.fit(df.clone()).unwrap();
        let out = max_df.transform(df.clone()).unwrap();
        assert_eq!(out.width(), 1);
        assert_eq!(out.get_column_names()[0].as_str(), "ac");

        // "ab" occurs twice, "ac" once, so the single kept term is the more frequent one.
        let mut capped = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 2)
            .max_features(1);
        capped.fit(df.clone()).unwrap();
        let out = capped.transform(df).unwrap();
        assert_eq!(out.width(), 1);
        assert_eq!(out.get_column_names()[0].as_str(), "ab");

        // Equal document frequencies: the tie is broken alphabetically, and two
        // independent fits emit the same column order.
        let df = make_df(&["hello", "world"]);
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 2);
        v.fit(df.clone()).unwrap();
        let first = v.transform(df.clone()).unwrap();
        let names: Vec<&str> = first
            .get_column_names()
            .iter()
            .map(|n| n.as_str())
            .collect();
        assert_eq!(names, vec!["el", "he", "ld", "ll", "lo", "or", "rl", "wo"]);

        let mut again = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 2);
        again.fit(df.clone()).unwrap();
        let second = again.transform(df).unwrap();
        assert_eq!(
            second.get_column_names(),
            first.get_column_names(),
            "column order must be deterministic across fits"
        );
    }

    /// n-grams are built from Unicode scalar values, so a multi-byte `é` or
    /// emoji stays a single character for n-gram purposes.
    #[test]
    fn test_unicode_char_ngrams() {
        let df = make_df(&["héllo"]);
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 3);
        v.fit(df.clone()).unwrap();
        let out = v.transform(df).unwrap();

        assert_eq!(out.width(), 7);
        let names: Vec<&str> = out.get_column_names().iter().map(|n| n.as_str()).collect();
        // `é` sorts after ASCII, so the `é…` terms come last.
        assert_eq!(names, vec!["hé", "hél", "ll", "llo", "lo", "él", "éll"]);
        assert_eq!(column_sum(&out, "hé"), 1.0);
        assert_eq!(column_sum(&out, "hél"), 1.0);

        // A 4-byte emoji is still one character.
        let df = make_df(&["a😀b"]);
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(1, 1);
        v.fit(df.clone()).unwrap();
        let out = v.transform(df).unwrap();
        assert_eq!(out.width(), 3);
        assert_eq!(column_sum(&out, "😀"), 1.0);
    }

    /// Overlapping repeated n-grams are counted once per occurrence.
    #[test]
    fn test_repeated_characters_counted() {
        let df = make_df(&["aaa"]);
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 2);
        v.fit(df.clone()).unwrap();
        let out = v.transform(df).unwrap();

        assert_eq!(out.width(), 1);
        assert_eq!(out.get_column_names()[0].as_str(), "aa");
        assert_eq!(column_sum(&out, "aa"), 2.0);
    }

    /// Empty and shorter-than-`lo` documents produce all-zero rows.
    #[test]
    fn test_empty_and_short_documents_are_all_zero() {
        let df = make_df(&["", "a", "hello"]);
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 3);
        v.fit(df.clone()).unwrap();
        let out = v.transform(df).unwrap();

        assert_eq!(out.width(), 7);
        assert_eq!(out.height(), 3);
        for name in out.get_column_names() {
            let ca = out
                .column(name.as_str())
                .unwrap()
                .as_materialized_series()
                .f64()
                .unwrap();
            assert_eq!(ca.get(0), Some(0.0), "empty document row for {name}");
            assert_eq!(ca.get(1), Some(0.0), "one-char document row for {name}");
        }
        assert_eq!(column_sum(&out, "ll"), 1.0);
    }

    /// Null cells count as empty documents.
    #[test]
    fn test_null_documents_are_empty() {
        let ca: StringChunked = [Some("aa"), None, Some("aa")].into_iter().collect();
        let s = ca.into_series().with_name("text".into());
        let df = DataFrame::new(3, vec![Column::from(s)]).unwrap();
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 2);
        v.fit(df.clone()).unwrap();
        let out = v.transform(df).unwrap();

        assert_eq!(out.width(), 1);
        assert_eq!(out.height(), 3);
        let ca = out
            .column("aa")
            .unwrap()
            .as_materialized_series()
            .f64()
            .unwrap();
        assert_eq!(ca.get(0), Some(1.0));
        assert_eq!(ca.get(1), Some(0.0));
        assert_eq!(ca.get(2), Some(1.0));
    }

    /// Counts are per document, and the row count follows the input frame.
    #[test]
    fn test_counts_per_document_and_row_count() {
        let df = make_df(&["aa", "aa aa", ""]);
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 2);
        v.fit(df.clone()).unwrap();
        let out = v.transform(df).unwrap();

        assert_eq!(out.height(), 3);
        let ca = out
            .column("aa")
            .unwrap()
            .as_materialized_series()
            .f64()
            .unwrap();
        assert_eq!(ca.get(0), Some(1.0));
        assert_eq!(ca.get(1), Some(2.0));
        assert_eq!(ca.get(2), Some(0.0));
    }

    /// Unigrams are single characters, ranked by corpus frequency.
    #[test]
    fn test_unigram_range_ranks_by_frequency() {
        let df = make_df(&["abc", "cc", "", "ab"]);
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(1, 1);
        v.fit(df.clone()).unwrap();
        let out = v.transform(df).unwrap();

        assert_eq!(out.height(), 4);
        let names: Vec<&str> = out.get_column_names().iter().map(|n| n.as_str()).collect();
        // "c" occurs 3 times, "a" and "b" twice each (alphabetical tie-break).
        assert_eq!(names, vec!["c", "a", "b"]);
        assert_eq!(column_sum(&out, "c"), 3.0);
    }

    /// n-grams absent from the vocabulary at fit time are dropped.
    #[test]
    fn test_unknown_ngrams_dropped() {
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 2);
        v.fit(make_df(&["hello"])).unwrap();
        let out = v.transform(make_df(&["xyz"])).unwrap();

        assert_eq!(out.width(), 4);
        assert_eq!(out.height(), 1);
        for name in out.get_column_names() {
            assert_eq!(column_sum(&out, name.as_str()), 0.0, "term {name}");
        }
    }

    /// `lowercase(false)` keeps the text as-is, so the vocabulary is
    /// case-sensitive; the default folds case and merges the terms.
    #[test]
    fn test_lowercase_option() {
        let df = make_df(&["Hello", "hello"]);

        let mut folded = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 2);
        folded.fit(df.clone()).unwrap();
        let out = folded.transform(df.clone()).unwrap();
        assert_eq!(out.width(), 4);
        assert_eq!(column_sum(&out, "ll"), 2.0);

        let mut kept = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 2)
            .lowercase(false);
        kept.fit(df.clone()).unwrap();
        let out = kept.transform(df).unwrap();
        assert_eq!(out.width(), 5);
        assert_eq!(column_sum(&out, "He"), 1.0);
        assert_eq!(column_sum(&out, "he"), 1.0);
        assert_eq!(column_sum(&out, "el"), 2.0);
    }

    /// `transform` before `fit` reports `NotFitted`, and a failed re-fit clears
    /// the state learned by an earlier successful fit.
    #[test]
    fn test_not_fitted_and_failed_refit_resets_state() {
        let df = make_df(&["hello"]);
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 2);
        let err = v.transform(df.clone()).unwrap_err().to_string();
        assert!(err.contains("not fitted"), "{err}");

        v.fit(df.clone()).unwrap();
        assert_eq!(v.transform(df.clone()).unwrap().width(), 4);

        v.column = Some("missing".into());
        assert!(v.fit(df.clone()).is_err());
        let err = v.transform(df).unwrap_err().to_string();
        assert!(
            err.contains("not fitted"),
            "stale state after failed refit: {err}"
        );
    }

    /// An empty vocabulary (no document yields an n-gram, or every term is
    /// filtered out) is returned as a frame with no columns but one row per
    /// document.
    #[test]
    fn test_empty_vocabulary_returns_empty_frame() {
        let df = make_df(&["", "", "a"]);
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(3, 3);
        v.fit(df.clone()).unwrap();
        let out = v.transform(df).unwrap();
        assert_eq!(out.width(), 0);
        assert_eq!(out.height(), 3);

        // The column is still validated even when the vocabulary is empty.
        let other =
            DataFrame::new(1, vec![Column::from(Series::new("other".into(), &[""]))]).unwrap();
        assert!(
            v.transform(other)
                .unwrap_err()
                .to_string()
                .contains("not found")
        );

        // `max_df` can also filter the vocabulary down to nothing.
        let df = make_df(&["ab", "ab"]);
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 2)
            .max_df(0.5);
        v.fit(df.clone()).unwrap();
        let out = v.transform(df).unwrap();
        assert_eq!(out.width(), 0);
        assert_eq!(out.height(), 2);
    }

    /// Every invalid configuration surfaces as `Error::InvalidInput` at fit.
    #[test]
    fn test_fit_validation_errors() {
        let df = make_df(&["hello"]);

        let err = CharacterNGramVectorizer::new().fit(df.clone()).unwrap_err();
        assert!(err.to_string().contains("no column configured"), "{err}");

        let err = CharacterNGramVectorizer::new()
            .column("missing")
            .fit(df.clone())
            .unwrap_err();
        assert!(err.to_string().contains("not found"), "{err}");

        let numeric = DataFrame::new(
            3,
            vec![Column::from(Series::new("text".into(), &[1i32, 2, 3]))],
        )
        .unwrap();
        let err = CharacterNGramVectorizer::new()
            .column("text")
            .fit(numeric)
            .unwrap_err();
        assert!(err.to_string().contains("expected String"), "{err}");

        let no_rows: StringChunked = Vec::<Option<&str>>::new().into_iter().collect();
        let empty_rows = DataFrame::new(0, vec![Column::from(no_rows.into_series())]).unwrap();
        let err = CharacterNGramVectorizer::new()
            .column("text")
            .fit(empty_rows)
            .unwrap_err();
        assert!(err.to_string().contains("empty DataFrame"), "{err}");
        let err = CharacterNGramVectorizer::new()
            .column("text")
            .fit(DataFrame::empty())
            .unwrap_err();
        assert!(err.to_string().contains("empty DataFrame"), "{err}");

        for (lo, hi) in [(0usize, 3usize), (3, 2)] {
            let err = CharacterNGramVectorizer::new()
                .column("text")
                .ngram_range(lo, hi)
                .fit(df.clone())
                .unwrap_err();
            assert!(
                err.to_string().contains("ngram_range"),
                "({lo}, {hi}): {err}"
            );
        }

        let err = CharacterNGramVectorizer::new()
            .column("text")
            .min_df(0)
            .fit(df.clone())
            .unwrap_err();
        assert!(err.to_string().contains("min_df"), "{err}");

        let err = CharacterNGramVectorizer::new()
            .column("text")
            .max_features(0)
            .fit(df.clone())
            .unwrap_err();
        assert!(err.to_string().contains("max_features"), "{err}");

        for p in [0.0f64, 1.5, f64::NAN] {
            let err = CharacterNGramVectorizer::new()
                .column("text")
                .max_df(p)
                .fit(df.clone())
                .unwrap_err();
            assert!(err.to_string().contains("max_df"), "max_df({p}): {err}");
        }
    }

    /// `transform` validates its own input column too.
    #[test]
    fn test_transform_validation_errors() {
        let df = make_df(&["hello"]);
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 2);
        v.fit(df).unwrap();

        let err = v
            .transform(
                DataFrame::new(
                    1,
                    vec![Column::from(Series::new("other".into(), &["hello"]))],
                )
                .unwrap(),
            )
            .unwrap_err();
        assert!(err.to_string().contains("not found"), "{err}");

        let numeric =
            DataFrame::new(1, vec![Column::from(Series::new("text".into(), &[1i32]))]).unwrap();
        let err = v.transform(numeric).unwrap_err();
        assert!(err.to_string().contains("expected String"), "{err}");
    }

    /// `CharOnly` collapses runs of whitespace into one space, so repeated
    /// separators do not add terms; a lone whitespace character is kept as-is.
    #[test]
    fn test_char_only_collapses_whitespace_runs() {
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 3);
        v.fit(make_df(&["a  b"])).unwrap();
        let out = v.transform(make_df(&["a  b"])).unwrap();
        let names: Vec<&str> = out.get_column_names().iter().map(|n| n.as_str()).collect();
        assert_eq!(names, vec![" b", "a ", "a b"]);
        assert_eq!(column_sum(&out, "a "), 1.0);

        // A run of any whitespace characters collapses the same way.
        let out = v.transform(make_df(&["a\t\nb"])).unwrap();
        let names: Vec<&str> = out.get_column_names().iter().map(|n| n.as_str()).collect();
        assert_eq!(names, vec![" b", "a ", "a b"]);

        // A single whitespace character is not a run and is preserved.
        let mut single = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, 2);
        single.fit(make_df(&["a\tb"])).unwrap();
        let out = single.transform(make_df(&["a\tb"])).unwrap();
        assert_eq!(out.width(), 2);
        assert_eq!(column_sum(&out, "a\t"), 1.0);
    }

    /// Under `CharWb` a word shorter than the lower n-gram bound contributes no
    /// terms, so every emitted term has a length inside `ngram_range`.
    #[test]
    fn test_char_wb_short_word_yields_no_terms() {
        let df = make_df(&["i am here"]);
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .analyzer(Analyzer::CharWb)
            .ngram_range(5, 5);
        v.fit(df.clone()).unwrap();
        let out = v.transform(df).unwrap();

        // " i " (3 chars) and " am " (4 chars) are too short for a 5-gram; only
        // " here " (6 chars) is long enough: " here" and "here ".
        let names: Vec<&str> = out.get_column_names().iter().map(|n| n.as_str()).collect();
        assert_eq!(names, vec![" here", "here "]);
    }

    /// Changing any configuration invalidates the learned vocabulary.
    #[test]
    fn test_setter_invalidates_fitted_state() {
        let df = make_df(&["hello"]);
        let fitted = || {
            let mut v = CharacterNGramVectorizer::new()
                .column("text")
                .ngram_range(2, 2);
            v.fit(df.clone()).unwrap();
            assert_eq!(v.transform(df.clone()).unwrap().width(), 4);
            v
        };
        assert!(fitted().ngram_range(2, 3).transform(df.clone()).is_err());
        assert!(fitted().max_terms(10).transform(df.clone()).is_err());
        assert!(
            fitted()
                .max_term_bytes(1 << 20)
                .transform(df.clone())
                .is_err()
        );
        assert!(
            fitted()
                .max_ngram_work(1 << 20)
                .transform(df.clone())
                .is_err()
        );

        // `max_output_cells` is the exception: it bounds `transform`, so it
        // leaves the fitted vocabulary alone.
        let mut keeps = fitted().max_output_cells(1024);
        keeps.fit(df.clone()).unwrap();
        assert_eq!(keeps.transform(df).unwrap().width(), 4);
    }

    /// The closed-form character count matches candidate enumeration.
    #[test]
    fn test_ngram_char_count_matches_enumeration() {
        for len in 0..12 {
            for lo in 1..8 {
                for hi in lo..12 {
                    let chars = vec!['a'; len];
                    let mut seen = 0u128;
                    try_for_each_ngram(&chars, lo, hi, |gram| {
                        seen += gram.len() as u128;
                        Ok(())
                    })
                    .unwrap();
                    assert_eq!(
                        ngram_char_count(len, lo, hi),
                        seen,
                        "len {len}, range ({lo}, {hi})"
                    );
                }
            }
        }
    }

    /// #474: `max_terms` bounds distinct terms, so a repetitive document whose
    /// occurrence count is far over the budget still fits.
    #[test]
    fn test_fit_max_terms_counts_distinct_terms() {
        // 100 characters, range (2, 2): 99 occurrences, 2 distinct terms.
        let doc = "ab".repeat(50);
        let df = make_df(&[doc.as_str()]);
        let base = || {
            CharacterNGramVectorizer::new()
                .column("text")
                .ngram_range(2, 2)
        };

        let mut over = base().max_terms(1);
        let err = over.fit(df.clone()).unwrap_err();
        assert!(matches!(&err, Error::InvalidInput(_)), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("2 terms"), "{msg}");
        assert!(msg.contains("max_terms budget of 1"), "{msg}");

        let mut exact = base().max_terms(2);
        exact.fit(df.clone()).unwrap();
        let mut unlimited = base();
        unlimited.fit(df.clone()).unwrap();
        assert_eq!(
            exact.transform(df.clone()).unwrap(),
            unlimited.transform(df).unwrap()
        );
    }

    /// #474: `max_term_bytes` bounds what the distinct keys weigh, so a
    /// vocabulary under `max_terms` but over the byte budget is refused, and
    /// one exactly at the budget fits.
    #[test]
    fn test_fit_max_term_bytes_bounds_key_memory() {
        // Two 10-character documents under (1, 10): 110 distinct keys, 55 per
        // document (11 - len keys of each length), so every length 1..=10 is
        // charged eleven times.
        let df = make_df(&["abcdefghij", "klmnopqrst"]);
        let base = || {
            CharacterNGramVectorizer::new()
                .column("text")
                .ngram_range(1, 10)
        };
        let exact: usize = 2
            * (1..=10)
                .map(|len| (11 - len) * ngram_key_bytes(len))
                .sum::<usize>();

        let mut over = base().max_term_bytes(exact - 1);
        let err = over.fit(df.clone()).unwrap_err();
        assert!(matches!(&err, Error::InvalidInput(_)), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("key payload and hash-map storage"), "{msg}");
        assert!(
            msg.contains(&format!("max_term_bytes budget of {}", exact - 1)),
            "{msg}"
        );

        let mut fits = base().max_term_bytes(exact);
        fits.fit(df.clone()).unwrap();
        assert_eq!(fits.transform(df).unwrap().width(), 110);
    }

    /// #474: the byte budget bounds distinct keys, not the occurrence
    /// characters a row walks past. 65 `"ab"` bigrams are 258 characters of
    /// n-gram payload but only two keys, so a 1 KiB budget must accept them
    /// and refuse a key set that really does outgrow it.
    #[test]
    fn test_fit_bounds_distinct_key_memory_not_row_occurrences() {
        let doc = "ab".repeat(65);
        let df = make_df(&[doc.as_str()]);
        let base = || {
            CharacterNGramVectorizer::new()
                .column("text")
                .ngram_range(2, 2)
                .max_term_bytes(1024)
        };

        let mut fits = base();
        fits.fit(df.clone()).unwrap();
        let out = fits.transform(df).unwrap();
        assert_eq!(out.width(), 2);
        assert_eq!(column_sum(&out, "ab"), 65.0);

        // 128 distinct one-character keys cost about 88 bytes each with their
        // allocation and slot, so a 1 KiB budget refuses one before it is
        // allocated — and the refusal names the key, not a character count.
        let wide: String = (0u32..128)
            .map(|i| char::from_u32(0xE000 + i).expect("private use area"))
            .collect();
        let df = make_df(&[wide.as_str()]);
        let err = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(1, 1)
            .max_term_bytes(1024)
            .fit(df)
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("key payload and hash-map storage"), "{msg}");
        assert!(msg.contains("max_term_bytes budget of 1024"), "{msg}");
    }

    /// #474 review: a single multi-megabyte document with a small vocabulary
    /// is bounded by its keys, not by the characters its n-grams walk past.
    /// The same text split across ten rows already fitted, so one row of it
    /// must fit too.
    #[test]
    fn test_fit_accepts_multi_megabyte_low_vocabulary_document() {
        let text = "the quick brown fox jumps over the lazy dog. ".repeat(180_000);
        assert_eq!(text.len(), 8_100_000);
        let df = make_df(&[text.as_str()]);
        let mut v = CharacterNGramVectorizer::new().column("text");
        v.fit(df.clone()).unwrap();
        assert_eq!(
            v.transform(df).unwrap().width(),
            126,
            "126 distinct n-grams under the default (2, 4) range"
        );
    }

    /// #474: a tight byte budget is enforced on the keys, before the key is
    /// allocated, so a document whose n-grams are long is refused on its
    /// first key instead of after collecting a row's worth of them.
    #[test]
    fn test_fit_rejects_document_over_key_payload_budget() {
        // 100 characters under (1, 100): the first key alone is 100 `char`s
        // of payload, over a 100-byte budget.
        let doc = "a".repeat(100);
        let df = make_df(&[doc.as_str()]);
        let err = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(1, 100)
            .max_term_bytes(100)
            .fit(df)
            .unwrap_err();
        assert!(matches!(&err, Error::InvalidInput(_)), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("key payload and hash-map storage"), "{msg}");
        assert!(msg.contains("max_term_bytes budget of 100"), "{msg}");
    }

    /// #474: 40,000 rows of `"hello world"` hold 1,080,000 n-gram occurrences
    /// but only 27 distinct terms, so the default configuration must fit them.
    #[test]
    fn test_fit_accepts_many_rows_with_a_small_vocabulary() {
        let docs = vec!["hello world"; 40_000];
        let df = make_df(&docs);
        let mut v = CharacterNGramVectorizer::new().column("text");
        v.fit(df.clone()).unwrap();
        assert_eq!(v.transform(df).unwrap().width(), 27);
    }

    /// #474: 3,402 rows of a 100-character sentence hold 1,000,188 n-gram
    /// occurrences and 252 distinct terms, so `fit` must accept them even with
    /// a small `max_features`.
    #[test]
    fn test_fit_accepts_thousands_of_short_documents() {
        let sentence = "the quick brown fox jumps over the lazy dog while a green turtle watches quietly \
             near the river bank";
        assert_eq!(sentence.chars().count(), 100);
        let docs = vec![sentence; 3_402];
        let df = make_df(&docs);
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .max_features(100);
        v.fit(df.clone()).unwrap();
        assert_eq!(v.transform(df).unwrap().width(), 100);
    }

    /// #474: 100,000 characters under `(50_000, 50_000)` produce 50,001 slots —
    /// under `DEFAULT_MAX_TERMS`, so a term *count* budget admits them — but
    /// every key is 50,000 `char`s wide: the vocabulary alone would hold about
    /// 10 GB of key payload. The work budget refuses the row before the first
    /// key is built, because walking 50,001 n-grams of that width copies 2.5
    /// billion characters.
    #[test]
    fn test_fit_rejects_long_ngrams_over_key_memory_budget() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let text: String = (0..100_000)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                char::from(b'a' + (state % 26) as u8)
            })
            .collect();
        assert_eq!(text.chars().count(), 100_000);
        let df = make_df(&[text.as_str()]);
        let err = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(50_000, 50_000)
            .max_features(1)
            .max_output_cells(1)
            .fit(df)
            .unwrap_err();
        assert!(matches!(&err, Error::InvalidInput(_)), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("2500050000 n-gram characters"), "{msg}");
        assert!(
            msg.contains(&format!(
                "max_ngram_work budget of {}",
                crate::util::DEFAULT_MAX_NGRAM_WORK
            )),
            "{msg}"
        );
    }

    /// #417 control: 1,500 identical characters under `(1, 1500)` are still
    /// refused, so the bound that motivated the guard did not go away — but it
    /// is now a work budget of its own, not `max_term_bytes / 4`, so a tight
    /// byte budget no longer rejects small vocabularies.
    #[test]
    fn test_fit_rejects_quadratic_ngram_work() {
        let text = "a".repeat(1500);
        let df = make_df(&[text.as_str()]);
        let err = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(1, 1500)
            .max_features(1)
            .max_output_cells(1)
            .fit(df)
            .unwrap_err();
        assert!(matches!(&err, Error::InvalidInput(_)), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("563625500 n-gram characters"), "{msg}");
    }

    #[test]
    fn test_transform_bounds_work_at_learned_lengths() {
        // Only the bigram survives. Counting the configured range instead
        // would charge for the trigram as well and reject the exact-budget row.
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .ngram_range(2, usize::MAX)
            .max_output_cells(1)
            .max_ngram_work(4);
        v.fit(make_df(&["éé"])).unwrap();

        let out = v.transform(make_df(&["ÉÉÉ"])).unwrap();
        assert_eq!(out.shape(), (1, 1));
        assert_eq!(column_sum(&out, "éé"), 2.0);

        // The three bigram candidates cost six characters, even though none
        // matches the learned term. The output would still be just one cell.
        let err = v.transform(make_df(&["oooo"])).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err}");
        assert!(
            err.to_string()
                .contains("row 0 would enumerate 6 n-gram characters")
        );
    }

    #[test]
    fn test_transform_word_work_budget_covers_all_padded_words() {
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .analyzer(Analyzer::CharWb)
            .ngram_range(1, 1)
            .max_ngram_work(7);
        v.fit(make_df(&["a"])).unwrap();

        // One single-character word and one two-character word, both padded.
        for doc in ["a bb", "bb a"] {
            let out = v.transform(make_df(&[doc, doc])).unwrap();
            assert_eq!(column_sum(&out, " "), 8.0);
            assert_eq!(column_sum(&out, "a"), 2.0);
        }

        for doc in ["a bbb", "bbb a"] {
            let err = v.transform(make_df(&["a bb", doc])).unwrap_err();
            assert!(matches!(err, Error::InvalidInput(_)), "{err}");
            assert!(
                err.to_string()
                    .contains("row 1 would enumerate 8 n-gram characters")
            );
        }
    }

    /// #392: `transform` rejects a count matrix over `max_output_cells` before
    /// allocating it, and one exactly at the budget is unchanged.
    #[test]
    fn test_transform_rejects_output_over_max_output_cells() {
        // 2 documents x {ab, bc, cd} = 6 cells.
        let df = make_df(&["abc", "bcd"]);
        let v = || {
            CharacterNGramVectorizer::new()
                .column("text")
                .ngram_range(2, 2)
        };
        let mut over = v().max_output_cells(5);
        over.fit(df.clone()).unwrap();
        let err = over.transform(df.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err}");
        let msg = err.to_string();
        assert!(
            msg.contains("CharacterNGramVectorizer: the dense output"),
            "{msg}"
        );
        assert!(msg.contains("6 cells"), "{msg}");

        let mut exact = v().max_output_cells(6);
        exact.fit(df.clone()).unwrap();
        let mut default = v();
        default.fit(df.clone()).unwrap();
        assert_eq!(
            exact.transform(df.clone()).unwrap(),
            default.transform(df).unwrap()
        );
    }
}
