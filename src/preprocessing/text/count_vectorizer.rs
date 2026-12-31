//! Bag-of-words vectorization.
//!
//! [`CountVectorizer`] turns a `String` column into a term-count matrix: each
//! row is a document, each column is a vocabulary term, and each cell is the
//! number of times that term occurs in that document. It is the word-level
//! counterpart of [`character n-grams`](crate::preprocessing::text::char_ngram_vectorizer),
//! which slice a document into characters instead of tokens.
//!
//! The vocabulary is learned by `fit` from the training column and reused by
//! `transform`; terms that were never seen during `fit` are silently dropped.

use super::term_counts::{
    TermStats, block_count, count_columns, fold_documents, map_blocks, merge_blocks, rank_terms,
};
use super::{FitOptions, check_vocabulary, count_frame, normalize_case, term_names, text_column};
use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{ensure_consistent, fitted_state};
use crate::traits::{Error, Fit, Result, Transform};
use crate::util::{DEFAULT_MAX_NGRAM_WORK, DEFAULT_MAX_OUTPUT_CELLS, check_output_cells};
use polars::prelude::*;
use regex::Regex;
use std::collections::{BTreeSet, HashMap, HashSet};

/// How a document is split into tokens.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Tokenizer {
    /// Split on Unicode whitespace, keeping every non-empty run as a token
    /// (`str::split_whitespace`). Single-character tokens are kept, unlike
    /// scikit-learn's default `token_pattern`.
    #[default]
    Whitespace,
    /// Keep every non-empty match of a user-supplied Rust `regex` pattern as a
    /// token, in the order the matches appear. The token is the whole match, so
    /// a capture group does not narrow it (use `find_iter`, not
    /// `captures_iter`, semantics); empty matches are skipped. Use this to keep
    /// punctuation out of the vocabulary (`\w+`), to restrict tokens to letters
    /// (`[a-z]+`), or to pull tokens out of text that splitting on whitespace
    /// cannot separate (e.g. `hi,there` under `\w+`). Note that the pattern
    /// *selects* tokens rather than splitting on separators, so a separator
    /// pattern would put the separators themselves into the vocabulary.
    ///
    /// N-grams are joined with a space, so with an `ngram_range` above `1` a
    /// token that contains a space makes `fit` and `transform` return
    /// `Error::InvalidInput` rather than merge different token sequences into
    /// one term.
    WordRegex(String),
}

/// Convert a text column into bag-of-words term counts.
///
/// `fit` tokenizes every document of the configured column, expands each
/// document into the n-grams of `ngram_range`, and learns a vocabulary from
/// the terms it sees. `min_df` and `max_df` filter terms by document frequency
/// and `max_features` then keeps the most frequent ones. `transform` counts,
/// per document, how often each learned term occurs and returns a new
/// `DataFrame` with one `Float64` column per term, named after the term
/// itself — bigrams contain the joining space, e.g. `"the cat"`. Terms missing
/// from the vocabulary are dropped, so the output width is the vocabulary size
/// and the input column is not carried over.
///
/// A vocabulary that ends up empty is returned as a frame with no columns but
/// one row per document, so the output stays row-aligned with the input.
/// `null` cells contribute no terms but still count as documents in the
/// `min_df`/`max_df` denominators.
///
/// The order of the emitted columns is part of the contract: terms are ranked
/// by corpus frequency (total occurrences, not document frequency), ties are
/// broken alphabetically, and `max_features` truncates that ranking, so a
/// vocabulary index — and therefore the column order — is deterministic across
/// runs. This is a deliberate deviation from scikit-learn, whose `vocabulary_`
/// enumerates the same terms alphabetically. `min_df == 0`, `max_features(0)`,
/// an `ngram_range` that is not `1 <= lo <= hi`, a `max_df` outside
/// `(0.0, 1.0]`, and an invalid [`Tokenizer::WordRegex`] pattern are all
/// rejected by `fit`. With an `ngram_range` above `1`, `fit` and `transform`
/// also reject a document with a token that contains a space, which only a
/// [`Tokenizer::WordRegex`] pattern can produce: joined with spaces, `["x y",
/// "z"]` and `["x", "y z"]` would both become the term `"x y z"`.
/// Both operations reject a document whose candidate terms exceed the
/// [n-gram work budget](Self::max_ngram_work).
///
/// With the `parallel` feature, `fit` and `transform` read a long text column
/// in blocks on the rayon thread pool. The vocabulary, the counts and any error
/// are identical.
///
/// # Pipelines
///
/// - `lowercase` is applied to the whole document before tokenization, so the
///   default vocabulary folds case (`"The"` and `"the"` are one term).
/// - `stop_words` are matched against the token exactly as it comes out of the
///   tokenizer (i.e. after lowercasing), and are removed *before* n-grams are
///   formed, so no term ever contains a stop word. Removing a stop word makes
///   its neighbours adjacent, so they can form a new n-gram: `"big the cat"`
///   with `"the"` removed yields the bigram `"big cat"`, as in scikit-learn.
///   Pass already-lowercased stop words when `lowercase` is on.
/// - With a large vocabulary (`V > 10000`) the output is a dense `V`-column
///   frame of `Float64`s, which is usually the wrong representation — cap
///   `max_features`, raise `min_df`, or reach for a hashing transformer when
///   the term space is unbounded. `transform` rejects an output larger than
///   [`max_output_cells`](Self::max_output_cells) before allocating it.
/// - `strip_accents` is deliberately not implemented: it would need a Unicode
///   normalization crate, which the text preprocessing in this crate avoids.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::text::count_vectorizer::CountVectorizer;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new(
///     "text".into(),
///     &["the cat sat", "the dog ran", "cat and dog"],
/// ));
/// let df = DataFrame::new(3, vec![col])?;
///
/// let mut v = CountVectorizer::new().column("text");
/// v.fit(df.clone())?;
/// let counts = v.transform(df)?;
///
/// // "cat", "dog" and "the" all occur twice; the tie is alphabetical.
/// let names: Vec<String> = counts
///     .get_column_names()
///     .iter()
///     .map(|n| n.to_string())
///     .collect();
/// assert_eq!(names, vec!["cat", "dog", "the", "and", "ran", "sat"]);
/// assert_eq!(counts.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CountVectorizer {
    fitted: bool,
    column: Option<String>,
    tokenizer: Tokenizer,
    ngram_range: (usize, usize),
    max_features: Option<usize>,
    min_df: usize,
    max_df: f64,
    stop_words: Option<Vec<String>>,
    lowercase: bool,
    max_output_cells: usize,
    vocabulary: Option<HashMap<String, u32>>,
    /// Terms in vocabulary-index order (`terms[i]` is the term whose vocabulary
    /// index is `i`), so `transform` emits columns deterministically instead of
    /// iterating the `HashMap`.
    terms: Vec<String>,
    #[cfg_attr(feature = "serde", serde(default = "super::default_max_ngram_work"))]
    max_ngram_work: usize,
}

impl CountVectorizer {
    /// Create a new `CountVectorizer` with default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the name of the `String` column to vectorize.
    pub fn column(mut self, c: &str) -> Self {
        self.column = Some(c.to_string());
        self.reset();
        self
    }

    /// Set the tokenizer (default [`Tokenizer::Whitespace`]).
    pub fn tokenizer(mut self, t: Tokenizer) -> Self {
        self.tokenizer = t;
        self.reset();
        self
    }

    /// Set the inclusive n-gram length range (default `(1, 1)`, unigrams).
    ///
    /// An n-gram is the `n` adjacent tokens joined with a single space, e.g.
    /// `"the cat"` under `ngram_range(2, 2)`. When `hi >= 2`, a token that
    /// contains a space is rejected, because its terms would be ambiguous.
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

    /// Set the words to remove from every document before n-grams are formed.
    pub fn stop_words(mut self, words: Vec<String>) -> Self {
        self.stop_words = Some(words);
        self.reset();
        self
    }

    /// Lowercase the text before tokenizing (default `true`).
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

    /// Limit the UTF-8 bytes of candidate terms per document during `fit`
    /// or `transform` (default [`DEFAULT_MAX_NGRAM_WORK`]), including joining
    /// spaces and repeated occurrences.
    ///
    /// Fit checks the configured range. Transform checks only lengths in the
    /// fitted vocabulary, including candidates that match no learned term.
    /// Either operation rejects an oversized document with [`Error::InvalidInput`]
    /// before building its first candidate.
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

impl Default for CountVectorizer {
    fn default() -> Self {
        Self {
            fitted: false,
            column: None,
            tokenizer: Tokenizer::Whitespace,
            ngram_range: (1, 1),
            max_features: None,
            min_df: 1,
            max_df: 1.0,
            stop_words: None,
            lowercase: true,
            max_output_cells: DEFAULT_MAX_OUTPUT_CELLS,
            vocabulary: None,
            terms: Vec::new(),
            max_ngram_work: DEFAULT_MAX_NGRAM_WORK,
        }
    }
}

/// Compile the tokenizer's pattern, if any.
///
/// `None` means the whitespace tokenizer, which needs no regex. Compiling up
/// front turns an invalid pattern into an `InvalidInput` error instead of a
/// panic, and lets a whole fit/transform run reuse one compiled pattern.
fn compile_tokenizer(tokenizer: &Tokenizer) -> Result<Option<Regex>> {
    match tokenizer {
        Tokenizer::Whitespace => Ok(None),
        Tokenizer::WordRegex(pattern) => Regex::new(pattern).map(Some).map_err(|error| {
            Error::InvalidInput(format!(
                "CountVectorizer: invalid regex pattern '{}': {}. \
                 Replace Tokenizer::WordRegex with a valid Rust regex, \
                 or use Tokenizer::Whitespace.",
                pattern, error
            ))
        }),
    }
}

/// The documents of one block, read as token ids.
#[derive(Default)]
struct TokenBlock {
    /// The id of every distinct token, numbered from zero.
    ids: PlHashMap<String, u32>,
    /// The counts of every token, by id.
    stats: Vec<TermStats>,
    /// The tokens of all documents, if n-grams are to be formed from them.
    tokens: Vec<u32>,
    /// Where each document ends in `tokens`.
    ends: Vec<usize>,
}

impl TokenBlock {
    fn push(&mut self, row: usize, tokens: &[&str], keep_order: bool) {
        for &token in tokens {
            let id = match self.ids.get(token) {
                Some(&id) => {
                    self.stats[id as usize].add(row);
                    id
                }
                None => {
                    let id = self.stats.len() as u32;
                    self.ids.insert(token.to_owned(), id);
                    self.stats.push(TermStats::new(row));
                    id
                }
            };
            if keep_order {
                self.tokens.push(id);
            }
        }
        if keep_order {
            self.ends.push(self.tokens.len());
        }
    }

    /// Give the tokens of all `blocks` one numbering, that of the first block.
    fn unify(blocks: &mut [Self]) {
        let Some((first, others)) = blocks.split_first_mut() else {
            return;
        };
        for block in others {
            let mut renumbered = vec![0; block.stats.len()];
            for (token, id) in block.ids.drain() {
                let stats = block.stats[id as usize];
                let next = first.stats.len() as u32;
                let id_in_first = *first.ids.entry(token).or_insert(next);
                match first.stats.get_mut(id_in_first as usize) {
                    Some(total) => total.merge(stats),
                    None => first.stats.push(stats),
                }
                renumbered[id as usize] = id_in_first;
            }
            for id in &mut block.tokens {
                *id = renumbered[*id as usize];
            }
        }
    }

    /// Count the n-grams of `lo..=hi` tokens, each one a slice of token ids.
    fn count_ngrams(&self, lo: usize, hi: usize) -> PlHashMap<&[u32], TermStats> {
        let mut ngrams = PlHashMap::default();
        let mut start = 0;
        for (row, &end) in self.ends.iter().enumerate() {
            let tokens = &self.tokens[start..end];
            for n in lo..=hi.min(tokens.len()) {
                for ngram in tokens.windows(n) {
                    ngrams
                        .entry(ngram)
                        .and_modify(|stats: &mut TermStats| stats.add(row))
                        .or_insert_with(|| TermStats::new(row));
                }
            }
            start = end;
        }
        ngrams
    }
}

/// Check one document's exact joined byte count in O(tokens) time without
/// visiting candidate windows. Lengths must be increasing and fit the document.
fn check_ngram_work(
    tokens: &[&str],
    lengths: impl Iterator<Item = usize>,
    limit: usize,
) -> Result<()> {
    let mut remaining = limit;
    let mut lengths = lengths.peekable();
    if lengths.peek().is_none() {
        return Ok(());
    }
    // Each length's payload is at most twice the source byte count times
    // the number of tokens (including separators); widen before multiplying.
    let mut suffix_bytes = tokens.iter().map(|token| token.len() as u128).sum::<u128>();
    let mut window_bytes = 0u128;
    let mut last_window_bytes = 0u128;
    let mut prev = 0;
    for n in lengths {
        for i in prev..n {
            // Extending length i to i+1 drops the last old window and
            // appends one token from tokens[i..] to each remaining window.
            window_bytes = window_bytes - last_window_bytes + suffix_bytes;
            suffix_bytes -= tokens[i].len() as u128;
            last_window_bytes += tokens[tokens.len() - 1 - i].len() as u128;
        }
        let joined_bytes = window_bytes + (n as u128 - 1) * (tokens.len() - n + 1) as u128;
        if joined_bytes > remaining as u128 {
            return Err(Error::InvalidInput(format!(
                "CountVectorizer: candidate terms in one document exceed the \
                 max_ngram_work budget of {limit} bytes. Split the document into rows, \
                 shorten ngram_range, or raise the budget with .max_ngram_work(n)."
            )));
        }
        remaining -= joined_bytes as usize;
        prev = n;
    }
    Ok(())
}

/// Split `text` into tokens and remove the `stop_words`.
///
/// `text` is tokenized with `regex` when one is given and on whitespace
/// otherwise.
///
/// When `hi >= 2`, a token that contains a space is an `InvalidInput` error:
/// joined with spaces, it would make different token sequences (`["x y", "z"]`
/// and `["x", "y z"]`) produce the same term, and a unigram the same term as a
/// bigram, so their counts would be merged into one column. Only a
/// [`Tokenizer::WordRegex`] pattern can produce such a token.
fn tokenize<'t>(
    text: &'t str,
    regex: Option<&Regex>,
    stop_words: &HashSet<&str>,
    hi: usize,
) -> Result<Vec<&'t str>> {
    let tokens: Vec<&str> = match regex {
        None => text
            .split_whitespace()
            .filter(|token| !stop_words.contains(*token))
            .collect(),
        Some(re) => re
            .find_iter(text)
            .map(|m| m.as_str())
            .filter(|token| !token.is_empty() && !stop_words.contains(*token))
            .collect(),
    };
    // Whitespace tokens never contain a space, so only regex tokens are checked.
    if hi >= 2
        && regex.is_some()
        && let Some(token) = tokens.iter().find(|token| token.contains(' '))
    {
        return Err(Error::InvalidInput(format!(
            "CountVectorizer: token {token:?} contains a space, but n-grams \
                 up to length {hi} are joined with spaces, so different token \
                 sequences would be counted as the same term. Use a \
                 Tokenizer::WordRegex pattern that cannot match a space, or \
                 ngram_range(1, 1)."
        )));
    }
    Ok(tokens)
}

/// Call `f` with every term generated from `text`: its [tokens](tokenize)
/// expanded into n-grams of the requested lengths, each one the `n` adjacent
/// tokens joined with a single space. The join buffer is reused across terms.
fn for_each_term(
    text: &str,
    regex: Option<&Regex>,
    stop_words: &HashSet<&str>,
    hi: usize,
    lengths: impl Iterator<Item = usize> + Clone,
    max_ngram_work: usize,
    mut f: impl FnMut(&str),
) -> Result<()> {
    let tokens = tokenize(text, regex, stop_words, hi)?;
    let lengths = lengths.take_while(|&n| n <= tokens.len());
    check_ngram_work(&tokens, lengths.clone(), max_ngram_work)?;
    let mut term = String::new();
    for n in lengths {
        for window in tokens.windows(n) {
            term.clear();
            for (i, token) in window.iter().enumerate() {
                if i > 0 {
                    term.push(' ');
                }
                term.push_str(token);
            }
            f(&term);
        }
    }
    Ok(())
}

impl CountVectorizer {
    /// Learn the vocabulary of `x`, and return the number of documents each
    /// term occurs in, in vocabulary-index order.
    pub(super) fn learn(&mut self, x: &DataFrame) -> Result<Vec<u64>> {
        // Reset state first so a failed re-fit cannot leave stale state.
        self.reset();

        let ca = FitOptions {
            who: "CountVectorizer",
            column: self.column.as_ref(),
            ngram_range: self.ngram_range,
            min_df: self.min_df,
            max_df: self.max_df,
            max_features: self.max_features,
        }
        .documents(x)?;
        let (lo, hi) = self.ngram_range;
        let regex = compile_tokenizer(&self.tokenizer)?;
        let stop_words: HashSet<&str> = self
            .stop_words
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(String::as_str)
            .collect();

        let mut blocks = fold_documents(
            ca,
            block_count(ca, 1),
            TokenBlock::default,
            |block: &mut TokenBlock, row, doc| {
                let text = normalize_case(doc, self.lowercase);
                let tokens = tokenize(&text, regex.as_ref(), &stop_words, hi)?;
                let lengths = (lo..=hi).take_while(|&n| n <= tokens.len());
                check_ngram_work(&tokens, lengths, self.max_ngram_work)?;
                // A document too short for any n-gram has no tokens to keep.
                if tokens.len() >= lo {
                    block.push(row, &tokens, hi > 1);
                }
                Ok(())
            },
        )?;
        TokenBlock::unify(&mut blocks);

        let n_docs = x.height() as f64;
        let in_range = |stats: &TermStats| {
            // Divide rather than multiply: `df / n_docs` is correctly
            // rounded, so a term in exactly `max_df` of the documents
            // compares equal, where `max_df * n_docs` can round below it.
            stats.documents >= self.min_df as u64 && stats.documents as f64 / n_docs <= self.max_df
        };
        let mut token_of = vec![""; blocks[0].stats.len()];
        for (token, &id) in &blocks[0].ids {
            token_of[id as usize] = token;
        }
        let ids: Vec<u32> = (0..token_of.len() as u32).collect();
        // A term is a slice of token ids until it is known to be frequent.
        let mut terms: Vec<(&[u32], TermStats)> = Vec::new();
        if lo == 1 {
            let unigrams = ids.chunks(1).zip(blocks[0].stats.iter().copied());
            terms.extend(unigrams.filter(|(_, stats)| in_range(stats)));
        }
        if hi > 1 {
            let ngrams = map_blocks(blocks.iter().collect(), |block: &TokenBlock| {
                block.count_ngrams(lo.max(2), hi)
            });
            let ngrams = merge_blocks(ngrams).into_iter().flatten();
            terms.extend(ngrams.filter(|(_, stats)| in_range(stats)));
        }
        let kept = rank_terms(terms, self.max_features, |term| {
            let tokens: Vec<&str> = term.iter().map(|&id| token_of[id as usize]).collect();
            tokens.join(" ")
        });

        let mut vocabulary = HashMap::with_capacity(kept.len());
        let mut document_frequencies = Vec::with_capacity(kept.len());
        for (idx, (term, stats)) in kept.into_iter().enumerate() {
            vocabulary.insert(term.clone(), idx as u32);
            self.terms.push(term);
            document_frequencies.push(stats.documents);
        }
        self.vocabulary = Some(vocabulary);
        self.fitted = true;
        Ok(document_frequencies)
    }

    /// Check `x` as `transform` does and prepare to read its documents.
    /// `None` means the learned vocabulary is empty.
    pub(super) fn term_reader<'a>(&'a self, x: &'a DataFrame) -> Result<Option<TermReader<'a>>> {
        let state = self.vocabulary.as_ref().zip(self.column.as_ref());
        let (vocabulary, column) =
            fitted_state(self.fitted, state, "CountVectorizer", "transform")?;
        check_vocabulary(vocabulary, &self.terms, "CountVectorizer")?;
        let (lo, hi) = self.ngram_range;
        ensure_consistent(lo >= 1 && lo <= hi, "CountVectorizer")?;
        // Above unigrams no token contains a space, so the spaces in a term
        // give its length.
        let length_in_range = |term: &String| (lo..=hi).contains(&(term.matches(' ').count() + 1));
        ensure_consistent(
            hi == 1 || self.terms.iter().all(length_in_range),
            "CountVectorizer",
        )?;
        let ca = text_column(x, column, "CountVectorizer", "transform")?;

        if vocabulary.is_empty() {
            return Ok(None);
        }

        let regex = compile_tokenizer(&self.tokenizer)?;
        let stop_words: HashSet<&str> = self
            .stop_words
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(String::as_str)
            .collect();

        check_output_cells(
            "CountVectorizer",
            x.height(),
            self.terms.len(),
            self.max_output_cells,
        )?;
        // Derive retained lengths once per transform, including for older
        // saved vocabularies. With multiple lengths each space separates
        // tokens, but a unigram-only regex may match a space inside a token.
        let mut lengths = BTreeSet::new();
        if lo == hi {
            lengths.insert(lo);
        } else {
            for term in &self.terms {
                lengths.insert(term.matches(' ').count() + 1);
            }
        }
        Ok(Some(TermReader {
            documents: ca,
            vectorizer: self,
            vocabulary,
            regex,
            stop_words,
            lengths,
        }))
    }
}

/// The documents of a frame, read as the indices of their learned terms.
pub(super) struct TermReader<'a> {
    pub(super) documents: &'a StringChunked,
    vectorizer: &'a CountVectorizer,
    vocabulary: &'a HashMap<String, u32>,
    regex: Option<Regex>,
    stop_words: HashSet<&'a str>,
    /// The n-gram lengths that occur in the vocabulary.
    lengths: BTreeSet<usize>,
}

impl TermReader<'_> {
    /// Call `f` with the vocabulary index of every learned term in `document`,
    /// once per occurrence.
    pub(super) fn for_each_index(&self, document: &str, mut f: impl FnMut(usize)) -> Result<()> {
        for_each_term(
            &normalize_case(document, self.vectorizer.lowercase),
            self.regex.as_ref(),
            &self.stop_words,
            self.vectorizer.ngram_range.1,
            self.lengths.iter().copied(),
            self.vectorizer.max_ngram_work,
            |term| {
                if let Some(idx) = self.vocabulary.get(term) {
                    f(*idx as usize);
                }
            },
        )
    }
}

impl Fit<DataFrame> for CountVectorizer {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.learn(&x).map(drop)
    }
}

impl Transform<DataFrame> for CountVectorizer {
    type Output = DataFrame;

    /// Count the fitted vocabulary's terms per document.
    ///
    /// Returns a frame of `Float64` counts (one column per term, one row per
    /// document). When the vocabulary is empty the result has no columns but
    /// still one row per document.
    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        let n_rows = x.height();
        let Some(reader) = self.term_reader(&x)? else {
            // Keep one (empty) row per document so the output stays
            // row-aligned with the input.
            return Ok(DataFrame::empty_with_height(n_rows));
        };

        let counts = count_columns(reader.documents, self.terms.len(), |_, doc, found| {
            reader.for_each_index(doc, |idx| found(idx as u32))
        })?;

        count_frame(&self.terms, counts, n_rows)
    }
}

impl FeatureNamesOut for CountVectorizer {
    /// One column per learned term, named after the term, in vocabulary order.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        term_names(
            self.fitted,
            self.column.as_ref(),
            &self.terms,
            "CountVectorizer",
            input_columns,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_vectorizer_reports_its_fitted_vocabulary() {
        let mut v = CountVectorizer::new().column("text");
        assert!(v.vocabulary().is_none());
        v.fit(make_df(&["b a", "b"])).unwrap();
        assert_eq!(v.vocabulary().unwrap(), ["b", "a"]);
    }

    fn make_df(docs: &[&str]) -> DataFrame {
        let col = Column::from(Series::new("text".into(), docs));
        DataFrame::new(docs.len(), vec![col]).unwrap()
    }

    /// Fit `v` on `docs`, returning the fitted vectorizer and the frame itself.
    fn fit_on(docs: &[&str], mut v: CountVectorizer) -> (CountVectorizer, DataFrame) {
        let df = make_df(docs);
        v.fit(df.clone()).unwrap();
        (v, df)
    }

    fn names(df: &DataFrame) -> Vec<&str> {
        df.get_column_names().iter().map(|n| n.as_str()).collect()
    }

    fn values(df: &DataFrame, name: &str) -> Vec<f64> {
        let ca = df
            .column(name)
            .unwrap()
            .as_materialized_series()
            .f64()
            .unwrap()
            .clone();
        (0..df.height()).map(|i| ca.get(i).unwrap()).collect()
    }

    /// The issue's corpus: six terms, ranked by corpus frequency with
    /// alphabetical ties, and the exact per-document counts.
    #[test]
    fn test_small_corpus_counts_and_vocabulary_order() {
        let (v, df) = fit_on(
            &["the cat sat", "the dog ran", "cat and dog"],
            CountVectorizer::new().column("text"),
        );
        let out = v.transform(df).unwrap();

        assert_eq!(out.height(), 3);
        assert_eq!(out.width(), 6);
        // "cat", "dog" and "the" each occur twice; the tie is alphabetical.
        assert_eq!(names(&out), vec!["cat", "dog", "the", "and", "ran", "sat"]);
        assert_eq!(values(&out, "the"), vec![1.0, 1.0, 0.0]);
        assert_eq!(values(&out, "cat"), vec![1.0, 0.0, 1.0]);
        assert_eq!(values(&out, "sat"), vec![1.0, 0.0, 0.0]);
        assert_eq!(values(&out, "dog"), vec![0.0, 1.0, 1.0]);
        assert_eq!(values(&out, "ran"), vec![0.0, 1.0, 0.0]);
        assert_eq!(values(&out, "and"), vec![0.0, 0.0, 1.0]);
    }

    #[test]
    fn test_ngram_work_counts_utf8_and_spaces() {
        // 6 unigram bytes, 9 bigram bytes, 8 trigram bytes.
        let data = make_df(&["é a 界"]);
        let mut v = CountVectorizer::new()
            .column("text")
            .ngram_range(1, 3)
            .max_ngram_work(23);
        v.fit(data.clone()).unwrap();
        let expected = v.transform(data.clone()).unwrap();
        assert_eq!(expected.width(), 6);

        let mut v = v.max_ngram_work(22);
        assert!(matches!(
            v.transform(data.clone()),
            Err(Error::NotFitted(_))
        ));
        v.fit(make_df(&["a b c"])).unwrap();
        for err in [
            v.transform(data.clone()).unwrap_err(),
            v.fit(data.clone()).unwrap_err(),
        ] {
            assert!(matches!(err, Error::InvalidInput(_)), "{err}");
            assert!(err.to_string().contains("max_ngram_work"), "{err}");
        }
        assert!(matches!(v.transform(data), Err(Error::NotFitted(_))));
    }

    #[test]
    fn test_repeated_terms_exceed_default_work_before_enumeration() {
        // A short input with few distinct terms still generates more than
        // 256 MiB of candidate bytes across all lengths.
        let err = for_each_term(
            &"a ".repeat(1_000),
            None,
            &HashSet::new(),
            usize::MAX,
            1..=usize::MAX,
            DEFAULT_MAX_NGRAM_WORK,
            |_| panic!("enumerated a term before checking the document"),
        )
        .unwrap_err();
        assert!(err.to_string().contains("max_ngram_work"), "{err}");
    }

    #[test]
    fn test_ngram_work_is_per_document() {
        let data = make_df(&["word"; 1_000]);
        let mut v = CountVectorizer::new().column("text").max_ngram_work(3_999);
        v.fit(data.clone()).unwrap();
        assert_eq!(
            values(&v.transform(data).unwrap(), "word"),
            vec![1.0; 1_000]
        );
    }

    #[test]
    fn test_transform_only_charges_lengths_retained_in_the_vocabulary() {
        let mut v = CountVectorizer::new()
            .column("text")
            .ngram_range(1, usize::MAX)
            .max_ngram_work(14)
            .max_df(0.25);
        // Only "d" and "a b c" appear in exactly one training document;
        // no bigram survives the filter.
        v.fit(make_df(&["a b c", "a b", "b c", "d"])).unwrap();

        let counts = v.transform(make_df(&["a b c d"])).unwrap();
        assert_eq!(names(&counts), vec!["a b c", "d"]);
        assert_eq!(values(&counts, "a b c"), vec![1.0]);
        assert_eq!(values(&counts, "d"), vec![1.0]);
        // Unknown terms of a retained length still cost work.
        let err = v.transform(make_df(&["a b c é"])).unwrap_err();
        assert!(err.to_string().contains("max_ngram_work"), "{err}");
    }

    /// `min_df` filters on document frequency.
    #[test]
    fn test_min_df_filters_rare_terms() {
        let corpus = ["the cat sat", "the dog ran", "cat and dog"];

        let (v, df) = fit_on(&corpus, CountVectorizer::new().column("text").min_df(2));
        let out = v.transform(df).unwrap();
        assert_eq!(names(&out), vec!["cat", "dog", "the"]);

        // A threshold above the number of documents keeps nothing.
        let (v, df) = fit_on(&corpus, CountVectorizer::new().column("text").min_df(4));
        let out = v.transform(df).unwrap();
        assert_eq!(out.width(), 0);
        assert_eq!(out.height(), 3);
    }

    /// `max_df` filters on the fraction of documents a term appears in; a term
    /// in exactly `max_df` of the documents is kept (`<=`).
    #[test]
    fn test_max_df_filters_common_terms() {
        let corpus = ["the cat sat", "the dog ran", "cat and dog"];

        let (v, df) = fit_on(&corpus, CountVectorizer::new().column("text").max_df(0.5));
        let out = v.transform(df).unwrap();
        assert_eq!(names(&out), vec!["and", "ran", "sat"]);

        // The default 1.0 filters nothing.
        let (v, df) = fit_on(&corpus, CountVectorizer::new().column("text").max_df(1.0));
        assert_eq!(v.transform(df).unwrap().width(), 6);

        // A threshold below every observed frequency keeps nothing.
        let (v, df) = fit_on(&corpus, CountVectorizer::new().column("text").max_df(0.01));
        assert_eq!(v.transform(df).unwrap().width(), 0);

        // Two documents, a term in both: kept at 1.0, dropped at 0.5.
        let pair = ["cat dog", "cat"];
        let (v, df) = fit_on(&pair, CountVectorizer::new().column("text").max_df(1.0));
        assert_eq!(v.transform(df).unwrap().width(), 2);
        let (v, df) = fit_on(&pair, CountVectorizer::new().column("text").max_df(0.5));
        let out = v.transform(df).unwrap();
        assert_eq!(names(&out), vec!["dog"]);
    }

    /// #234: a term whose document frequency equals `max_df` exactly is kept,
    /// even where `max_df * n_docs` rounds below the count (0.29 * 100).
    #[test]
    fn test_max_df_keeps_term_at_exact_threshold() {
        let corpus: Vec<&str> = (0..100).map(|i| if i < 29 { "x q" } else { "q" }).collect();
        let (v, df) = fit_on(&corpus, CountVectorizer::new().column("text").max_df(0.29));
        let out = v.transform(df).unwrap();
        assert_eq!(names(&out), vec!["x"]);
    }

    /// `max_features` ranks by corpus frequency and breaks ties alphabetically.
    #[test]
    fn test_max_features_keeps_most_frequent_terms() {
        let corpus = ["the cat sat", "the dog ran", "cat and dog"];
        let (v, df) = fit_on(
            &corpus,
            CountVectorizer::new().column("text").max_features(2),
        );
        let out = v.transform(df).unwrap();
        // Three terms tie at two occurrences; the first two alphabetically win.
        assert_eq!(names(&out), vec!["cat", "dog"]);
        assert_eq!(values(&out, "cat"), vec![1.0, 0.0, 1.0]);
        assert_eq!(values(&out, "dog"), vec![0.0, 1.0, 1.0]);
    }

    /// `ngram_range(1, 2)` emits unigrams and bigrams; the default is unigrams.
    #[test]
    fn test_ngram_range_adds_bigrams() {
        let (v, df) = fit_on(
            &["the cat sat"],
            CountVectorizer::new().column("text").ngram_range(1, 2),
        );
        let out = v.transform(df).unwrap();
        assert_eq!(names(&out), vec!["cat", "cat sat", "sat", "the", "the cat"]);
        assert_eq!(values(&out, "the cat"), vec![1.0]);
        assert_eq!(values(&out, "cat sat"), vec![1.0]);

        let (v, df) = fit_on(&["the cat sat"], CountVectorizer::new().column("text"));
        assert_eq!(names(&v.transform(df).unwrap()), vec!["cat", "sat", "the"]);
    }

    /// A document shorter than the lower n-gram bound contributes no term, so
    /// it becomes an all-zero row.
    #[test]
    fn test_document_shorter_than_ngram_range() {
        let (v, df) = fit_on(
            &["a b", "a"],
            CountVectorizer::new().column("text").ngram_range(2, 2),
        );
        let out = v.transform(df).unwrap();
        assert_eq!(names(&out), vec!["a b"]);
        assert_eq!(values(&out, "a b"), vec![1.0, 0.0]);
    }

    /// A zero-row transform input keeps the vocabulary width.
    #[test]
    fn test_transform_zero_row_frame() {
        let (v, _) = fit_on(&["cat dog"], CountVectorizer::new().column("text"));
        let no_rows: StringChunked = Vec::<Option<&str>>::new().into_iter().collect();
        let df = DataFrame::new(
            0,
            vec![Column::from(no_rows.into_series().with_name("text".into()))],
        )
        .unwrap();
        let out = v.transform(df).unwrap();
        assert_eq!(out.width(), 2);
        assert_eq!(out.height(), 0);
    }

    /// Stop words are removed before n-grams are formed, so a term never
    /// contains a stop word: the tokens on either side become adjacent and can
    /// form a new n-gram.
    #[test]
    fn test_stop_words_are_removed_before_ngram_formation() {
        let (v, df) = fit_on(
            &["the cat sat"],
            CountVectorizer::new()
                .column("text")
                .stop_words(vec!["the".to_string()])
                .ngram_range(1, 2),
        );
        let out = v.transform(df).unwrap();
        assert_eq!(names(&out), vec!["cat", "cat sat", "sat"]);
        assert!(out.column("the").is_err());
        assert!(out.column("the cat").is_err());

        // Removing "the" joins its neighbours, so "big" and "cat" become a
        // bigram that the unfiltered corpus would not produce.
        let (v, _) = fit_on(
            &["big the cat"],
            CountVectorizer::new()
                .column("text")
                .stop_words(vec!["the".to_string()])
                .ngram_range(1, 2),
        );
        let out = v.transform(make_df(&["big the cat"])).unwrap();
        assert_eq!(names(&out), vec!["big", "big cat", "cat"]);
        assert_eq!(values(&out, "big cat"), vec![1.0]);
    }

    /// Repeats inside one document are counted, not collapsed.
    #[test]
    fn test_repeated_terms_are_counted_per_document() {
        let (v, df) = fit_on(
            &["cat cat cat", "cat"],
            CountVectorizer::new().column("text"),
        );
        let out = v.transform(df).unwrap();
        assert_eq!(names(&out), vec!["cat"]);
        assert_eq!(values(&out, "cat"), vec![3.0, 1.0]);
    }

    /// Terms absent from the vocabulary are dropped at transform time.
    #[test]
    fn test_unknown_terms_are_dropped_at_transform() {
        let (v, _) = fit_on(&["hello world"], CountVectorizer::new().column("text"));
        let out = v.transform(make_df(&["goodbye world"])).unwrap();
        assert_eq!(names(&out), vec!["hello", "world"]);
        assert_eq!(values(&out, "hello"), vec![0.0]);
        assert_eq!(values(&out, "world"), vec![1.0]);
    }

    /// Empty and whitespace-only documents produce all-zero rows.
    #[test]
    fn test_empty_and_whitespace_documents_are_zero_rows() {
        let (v, df) = fit_on(
            &["cat", "", "   ", "dog cat"],
            CountVectorizer::new().column("text"),
        );
        let out = v.transform(df).unwrap();
        assert_eq!(names(&out), vec!["cat", "dog"]);
        assert_eq!(values(&out, "cat"), vec![1.0, 0.0, 0.0, 1.0]);
        assert_eq!(values(&out, "dog"), vec![0.0, 0.0, 0.0, 1.0]);
    }

    /// A corpus with no tokens at all still fits, and transforms to a frame
    /// with no columns but one row per document.
    #[test]
    fn test_all_empty_corpus_yields_empty_frame() {
        let (v, df) = fit_on(&["", "  \t"], CountVectorizer::new().column("text"));
        let out = v.transform(df).unwrap();
        assert_eq!(out.width(), 0);
        assert_eq!(out.height(), 2);

        // The input column is still validated when the vocabulary is empty.
        let other =
            DataFrame::new(1, vec![Column::from(Series::new("other".into(), &[""]))]).unwrap();
        let err = v.transform(other).unwrap_err().to_string();
        assert!(err.contains("not found"), "{err}");
    }

    /// A spaced-token vectorizer: tokens may contain spaces, bigrams on.
    fn spaced(lo: usize, hi: usize) -> CountVectorizer {
        CountVectorizer::new()
            .column("text")
            .tokenizer(Tokenizer::WordRegex(r"[a-z ]+".into()))
            .ngram_range(lo, hi)
    }

    fn invalid_input(result: Result<impl std::fmt::Debug>) -> String {
        match result {
            Err(Error::InvalidInput(message)) => message,
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn test_spaced_tokens_with_ngrams_are_rejected_at_fit() {
        // Issue #303: ["x y", "z"] and ["x", "y z"] both joined to "x y z".
        let message = invalid_input(spaced(2, 2).fit(make_df(&["x y|z", "x|y z"])));
        assert!(message.contains("\"x y\""), "{message}");
        assert!(message.contains("ngram_range(1, 1)"), "{message}");

        // A unigram "x y" would share the bigram "x y" of ["x", "y"], so a
        // range that includes unigrams is rejected too, even when the spaced
        // token's document is too short to form a bigram.
        let message = invalid_input(spaced(1, 2).fit(make_df(&["x y", "x|y"])));
        assert!(message.contains("\"x y\""), "{message}");
    }

    #[test]
    fn test_spaced_tokens_with_ngrams_are_rejected_at_transform() {
        // Fitted on space-free tokens, the vocabulary holds "x y z"; a
        // document tokenized as ["x y", "z"] must not be counted under it.
        let (v, _) = fit_on(&["x|y|z"], spaced(3, 3));
        assert_eq!(v.terms, vec!["x y z".to_string()]);
        let message = invalid_input(v.transform(make_df(&["x|y|z", "x y|z"])));
        assert!(message.contains("\"x y\""), "{message}");

        // Space-free documents still transform.
        let out = v.transform(make_df(&["x|y|z", "z|z"])).unwrap();
        assert_eq!(values(&out, "x y z"), vec![1.0, 0.0]);
    }

    #[test]
    fn test_spaced_tokens_are_kept_for_unigrams_only() {
        // Unigrams are never joined, so a spaced token is one unambiguous term.
        let (v, df) = fit_on(&["x y|z", "x|y z"], spaced(1, 1));
        let out = v.transform(df).unwrap();
        assert_eq!(names(&out), vec!["x", "x y", "y z", "z"]);
        assert_eq!(values(&out, "x y"), vec![1.0, 0.0]);
        assert_eq!(values(&out, "y z"), vec![0.0, 1.0]);
    }

    #[test]
    fn test_spaced_stop_word_is_removed_before_the_check() {
        // Stop words go before n-grams are formed, so a spaced token that is a
        // stop word never reaches a term and is not an error.
        let (v, df) = fit_on(
            &["x|y z|w", "x|w"],
            spaced(2, 2).stop_words(vec!["y z".to_string()]),
        );
        let out = v.transform(df).unwrap();
        assert_eq!(names(&out), vec!["x w"]);
        assert_eq!(values(&out, "x w"), vec![1.0, 1.0]);
    }

    #[test]
    fn test_whitespace_tokenizer_ngrams_are_unchanged() {
        // Whitespace tokens never contain a space, so bigrams work as before,
        // and tabs or newlines in a regex token are not the joining space.
        let (v, df) = fit_on(
            &["the cat sat", "the cat"],
            CountVectorizer::new().column("text").ngram_range(1, 2),
        );
        let out = v.transform(df).unwrap();
        assert_eq!(values(&out, "the cat"), vec![1.0, 1.0]);

        let (v, df) = fit_on(
            &["a\tb|c"],
            CountVectorizer::new()
                .column("text")
                .tokenizer(Tokenizer::WordRegex(r"[a-z\t]+".into()))
                .ngram_range(2, 2),
        );
        let out = v.transform(df).unwrap();
        assert_eq!(names(&out), vec!["a\tb c"]);
    }

    /// `Tokenizer::WordRegex` keeps each non-empty pattern match as a token,
    /// instead of splitting on whitespace.
    #[test]
    fn test_word_regex_tokenizer() {
        let corpus = ["hi,there", "hi there"];
        let (v, df) = fit_on(
            &corpus,
            CountVectorizer::new()
                .column("text")
                .tokenizer(Tokenizer::WordRegex(r"\w+".into())),
        );
        let out = v.transform(df).unwrap();
        assert_eq!(names(&out), vec!["hi", "there"]);
        assert_eq!(values(&out, "hi"), vec![1.0, 1.0]);
        assert_eq!(values(&out, "there"), vec![1.0, 1.0]);

        // The whitespace tokenizer keeps "hi,there" as a single token.
        let (v, df) = fit_on(&corpus, CountVectorizer::new().column("text"));
        let out = v.transform(df).unwrap();
        assert_eq!(names(&out), vec!["hi", "hi,there", "there"]);

        // Text the pattern does not match is skipped entirely.
        let (v, df) = fit_on(
            &["abc-123"],
            CountVectorizer::new()
                .column("text")
                .tokenizer(Tokenizer::WordRegex(r"[a-z]+".into())),
        );
        let out = v.transform(df).unwrap();
        assert_eq!(names(&out), vec!["abc"]);
        assert_eq!(values(&out, "abc"), vec![1.0]);
    }

    /// `lowercase` (on by default) is applied before tokenizing.
    #[test]
    fn test_lowercase_option() {
        let corpus = ["Hello World", "hello world"];

        let (v, df) = fit_on(&corpus, CountVectorizer::new().column("text"));
        let out = v.transform(df).unwrap();
        assert_eq!(names(&out), vec!["hello", "world"]);
        assert_eq!(values(&out, "hello"), vec![1.0, 1.0]);

        let (v, df) = fit_on(
            &corpus,
            CountVectorizer::new().column("text").lowercase(false),
        );
        let out = v.transform(df).unwrap();
        assert_eq!(names(&out), vec!["Hello", "World", "hello", "world"]);
        assert_eq!(values(&out, "Hello"), vec![1.0, 0.0]);
        assert_eq!(values(&out, "hello"), vec![0.0, 1.0]);
    }

    /// Lowercasing is Unicode-aware, so `É` and `é` fold to one term.
    #[test]
    fn test_unicode_lowercasing() {
        let (v, df) = fit_on(
            &["Café CAFÉ", "café"],
            CountVectorizer::new().column("text"),
        );
        let out = v.transform(df).unwrap();
        assert_eq!(names(&out), vec!["café"]);
        assert_eq!(values(&out, "café"), vec![2.0, 1.0]);
    }

    /// Null cells yield no tokens but still count in the `min_df` denominator.
    #[test]
    fn test_null_documents_are_empty_but_still_count_as_documents() {
        let ca: StringChunked = [Some("cat dog"), None, Some("cat")].into_iter().collect();
        let df = DataFrame::new(
            3,
            vec![Column::from(ca.into_series().with_name("text".into()))],
        )
        .unwrap();

        let mut v = CountVectorizer::new().column("text").min_df(2);
        v.fit(df.clone()).unwrap();
        let out = v.transform(df).unwrap();
        // "cat" is in 2 of the 3 documents; the null row still counts as one.
        assert_eq!(names(&out), vec!["cat"]);
        assert_eq!(values(&out, "cat"), vec![1.0, 0.0, 1.0]);
    }

    /// `transform` before `fit` reports `NotFitted`, and a failed re-fit clears
    /// the state learned by an earlier successful fit.
    #[test]
    fn test_not_fitted_and_failed_refit_resets_state() {
        let df = make_df(&["cat dog"]);
        let mut v = CountVectorizer::new().column("text");
        let err = v.transform(df.clone()).unwrap_err().to_string();
        assert!(err.contains("not fitted"), "{err}");

        v.fit(df.clone()).unwrap();
        assert_eq!(v.transform(df.clone()).unwrap().width(), 2);

        v.column = Some("missing".into());
        assert!(v.fit(df.clone()).is_err());
        let err = v.transform(df).unwrap_err().to_string();
        assert!(
            err.contains("not fitted"),
            "stale state after failed refit: {err}"
        );
    }

    /// Every configuration change invalidates the learned vocabulary.
    #[test]
    fn test_setter_invalidates_fitted_state() {
        let df = make_df(&["cat dog"]);
        let mut v = CountVectorizer::new().column("text");
        v.fit(df.clone()).unwrap();
        assert_eq!(v.transform(df.clone()).unwrap().width(), 2);

        let v = v.max_features(1);
        let err = v.transform(df).unwrap_err().to_string();
        assert!(err.contains("not fitted"), "{err}");
    }

    /// Every invalid configuration surfaces as `Error::InvalidInput` at fit.
    #[test]
    fn test_fit_validation_errors() {
        let df = make_df(&["cat dog"]);

        let err = CountVectorizer::new().fit(df.clone()).unwrap_err();
        assert!(err.to_string().contains("no column configured"), "{err}");

        let err = CountVectorizer::new()
            .column("missing")
            .fit(df.clone())
            .unwrap_err();
        assert!(err.to_string().contains("not found"), "{err}");

        let numeric = DataFrame::new(
            3,
            vec![Column::from(Series::new("text".into(), &[1i32, 2, 3]))],
        )
        .unwrap();
        let err = CountVectorizer::new()
            .column("text")
            .fit(numeric)
            .unwrap_err();
        assert!(err.to_string().contains("expected String"), "{err}");

        let no_rows: StringChunked = Vec::<Option<&str>>::new().into_iter().collect();
        let empty_rows = DataFrame::new(0, vec![Column::from(no_rows.into_series())]).unwrap();
        let err = CountVectorizer::new()
            .column("text")
            .fit(empty_rows)
            .unwrap_err();
        assert!(err.to_string().contains("empty DataFrame"), "{err}");
        let err = CountVectorizer::new()
            .column("text")
            .fit(DataFrame::empty())
            .unwrap_err();
        assert!(err.to_string().contains("empty DataFrame"), "{err}");

        for (lo, hi) in [(0usize, 3usize), (3, 2)] {
            let err = CountVectorizer::new()
                .column("text")
                .ngram_range(lo, hi)
                .fit(df.clone())
                .unwrap_err();
            assert!(
                err.to_string().contains("ngram_range"),
                "({lo}, {hi}): {err}"
            );
        }

        let err = CountVectorizer::new()
            .column("text")
            .min_df(0)
            .fit(df.clone())
            .unwrap_err();
        assert!(err.to_string().contains("min_df"), "{err}");

        let err = CountVectorizer::new()
            .column("text")
            .max_features(0)
            .fit(df.clone())
            .unwrap_err();
        assert!(err.to_string().contains("max_features"), "{err}");

        for p in [0.0f64, 1.5, f64::NAN] {
            let err = CountVectorizer::new()
                .column("text")
                .max_df(p)
                .fit(df.clone())
                .unwrap_err();
            assert!(err.to_string().contains("max_df"), "max_df({p}): {err}");
        }

        for pattern in ["(", "[a-"] {
            let err = CountVectorizer::new()
                .column("text")
                .tokenizer(Tokenizer::WordRegex(pattern.into()))
                .fit(df.clone())
                .unwrap_err();
            assert!(
                err.to_string().contains("invalid regex"),
                "{pattern}: {err}"
            );
        }
    }

    /// `transform` validates its own input column too.
    #[test]
    fn test_transform_validation_errors() {
        let (v, _) = fit_on(&["cat dog"], CountVectorizer::new().column("text"));

        let other =
            DataFrame::new(1, vec![Column::from(Series::new("other".into(), &["cat"]))]).unwrap();
        let err = v.transform(other).unwrap_err();
        assert!(err.to_string().contains("not found"), "{err}");

        let numeric =
            DataFrame::new(1, vec![Column::from(Series::new("text".into(), &[1i32]))]).unwrap();
        let err = v.transform(numeric).unwrap_err();
        assert!(err.to_string().contains("expected String"), "{err}");
    }

    /// #392: `transform` rejects a count matrix over `max_output_cells` before
    /// allocating it, and one exactly at the budget is unchanged.
    #[test]
    fn test_transform_rejects_output_over_max_output_cells() {
        // 3 documents x 6 terms = 18 cells.
        let df = make_df(&["the cat sat", "the dog ran", "cat and dog"]);
        let mut over = CountVectorizer::new().column("text").max_output_cells(17);
        over.fit(df.clone()).unwrap();
        let err = over.transform(df.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("CountVectorizer: the dense output"), "{msg}");
        assert!(msg.contains("18 cells"), "{msg}");

        let mut exact = CountVectorizer::new().column("text").max_output_cells(18);
        exact.fit(df.clone()).unwrap();
        let mut default = CountVectorizer::new().column("text");
        default.fit(df.clone()).unwrap();
        assert_eq!(
            exact.transform(df.clone()).unwrap(),
            default.transform(df).unwrap()
        );
    }

    /// Documents of up to eight words, with nulls and frequent ties. The text is
    /// long enough for `--features parallel` to read it in blocks.
    fn varied_docs() -> Vec<Option<String>> {
        let words = ["a", "B", "b", "ab", "É", "界", "x-y"];
        (0..6_000usize)
            .map(|i| {
                let mut state = i * 7_919 + 13;
                let doc = (0..i % 9).map(|_| {
                    state = state * 31 % 1_000_003;
                    match state % 3 {
                        0 => format!("w{}", state % 400),
                        _ => words[state % words.len()].to_string(),
                    }
                });
                (i % 11 != 0).then(|| doc.collect::<Vec<_>>().join(" "))
            })
            .collect()
    }

    /// `fit` counts slices of token ids and `transform` counts in blocks. Both
    /// must agree with spelling out every term, whatever its length.
    #[test]
    fn test_counts_match_spelling_out_every_term() {
        let docs = varied_docs();
        let df = DataFrame::new(docs.len(), vec![Column::new("text".into(), &docs)]).unwrap();
        for (lo, hi, min_df, max_features) in
            [(1, 1, 1, 90), (1, 3, 2, 250), (2, 2, 1, 40), (3, 7, 1, 300)]
        {
            let mut stats: HashMap<String, (usize, u64)> = HashMap::new();
            let mut cells: HashMap<(String, usize), f64> = HashMap::new();
            for (row, doc) in docs.iter().enumerate() {
                let text = doc.as_deref().unwrap_or_default().to_lowercase();
                let count = |term: &str| {
                    let cell = cells.entry((term.to_string(), row)).or_default();
                    let entry = stats.entry(term.to_string()).or_default();
                    entry.0 += usize::from(*cell == 0.0);
                    entry.1 += 1;
                    *cell += 1.0;
                };
                let none = HashSet::new();
                for_each_term(&text, None, &none, hi, lo..=hi, usize::MAX, count).unwrap();
            }
            stats.retain(|_, (documents, _)| *documents >= min_df);
            let mut expected: Vec<(String, (usize, u64))> = stats.into_iter().collect();
            expected.sort_by(|a, b| b.1.1.cmp(&a.1.1).then_with(|| a.0.cmp(&b.0)));
            assert!(expected.len() > max_features);
            expected.truncate(max_features);

            let mut v = CountVectorizer::new()
                .column("text")
                .ngram_range(lo, hi)
                .min_df(min_df)
                .max_features(max_features);
            v.fit(df.clone()).unwrap();
            let expected: Vec<String> = expected.into_iter().map(|(term, _)| term).collect();
            assert_eq!(v.vocabulary().unwrap(), expected);
            let out = v.transform(df.clone()).unwrap();
            for term in expected {
                let actual = values(&out, &term);
                for (row, count) in actual.into_iter().enumerate() {
                    let expected = cells.get(&(term.clone(), row)).copied();
                    assert_eq!(count, expected.unwrap_or(0.0), "{term:?} in row {row}");
                }
            }
        }
    }

    /// The error is the one of the first document that fails, also when
    /// `--features parallel` reads later documents at the same time.
    #[test]
    fn test_reports_the_first_failing_document() {
        let docs: Vec<String> = (0..20_000)
            .map(|i| match i {
                0..700 => format!("a,b,filler{i},filler{i}"),
                _ => format!("a,bad {i}"),
            })
            .collect();
        let docs: Vec<&str> = docs.iter().map(String::as_str).collect();
        let mut v = CountVectorizer::new()
            .column("text")
            .tokenizer(Tokenizer::WordRegex("[^,]+".into()))
            .ngram_range(1, 2);
        v.fit(make_df(&["a,b"])).unwrap();
        for err in [
            v.transform(make_df(&docs)).unwrap_err(),
            v.fit(make_df(&docs)).unwrap_err(),
        ] {
            assert!(err.to_string().contains("token \"bad 700\""), "{err}");
        }
    }
}
