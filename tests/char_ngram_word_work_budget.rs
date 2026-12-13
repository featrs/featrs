//! Regression test for featrs#512: under `Analyzer::CharWb`,
//! `CharacterNGramVectorizer::fit` checked the cumulative `max_ngram_work`
//! budget after each padded word and enumerated that word's n-grams straight
//! away. A short word first (`"c ab"`) fit the budget by itself, so the
//! vocabulary limit ran before the second word was counted and the caller was
//! told to raise `max_terms` for a document that was already over the work
//! budget.
//!
//! The work estimate now covers every padded word before any n-gram is
//! generated, so both word orders report the budget that actually binds. The
//! checks at the boundary are inclusive: a document whose padded words total
//! exactly `max_ngram_work` fits and still observes `max_terms`.

use approx::assert_relative_eq;
use featrs::prelude::{Analyzer, CharacterNGramVectorizer, Fit, Transform};
use polars::prelude::*;

fn one_row(text: &str) -> DataFrame {
    df!["text" => [text]].unwrap()
}

fn fit_error(text: &str, max_work: usize, max_terms: usize) -> String {
    let mut v = CharacterNGramVectorizer::new()
        .column("text")
        .analyzer(Analyzer::CharWb)
        .ngram_range(1, 1)
        .max_ngram_work(max_work)
        .max_terms(max_terms);
    v.fit(one_row(text)).unwrap_err().to_string()
}

/// `"ab"` pads to four characters and `"c"` to three: seven unigram
/// occurrences either way. Both orders must be refused on the work budget
/// before the vocabulary starts growing, so neither can report `max_terms`.
#[test]
fn work_budget_covers_every_padded_word_before_any_term() {
    for text in ["ab c", "c ab"] {
        let err = fit_error(text, 3, 1);
        assert!(
            err.contains("max_ngram_work"),
            "{text} gave {err}; expected the work budget, not the vocabulary budget"
        );
    }
}

/// Seven padded characters is the exact budget: accepted. Six is one under:
/// refused. The inclusive boundary is what an off-by-one would break.
#[test]
fn work_budget_boundary_is_inclusive_for_both_word_orders() {
    for text in ["ab c", "c ab"] {
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .analyzer(Analyzer::CharWb)
            .ngram_range(1, 1)
            .max_ngram_work(7);
        v.fit(one_row(text))
            .unwrap_or_else(|e| panic!("{text} at the exact budget of 7 was refused: {e}"));

        let err = fit_error(text, 6, 64);
        assert!(
            err.contains("max_ngram_work"),
            "{text} one character over the budget gave {err}"
        );
    }
}

/// An in-budget document still observes the vocabulary limit, in both word
/// orders: the work check must not swallow the term check that follows it.
#[test]
fn in_budget_document_still_observes_max_terms() {
    for text in ["ab c", "c ab"] {
        let err = fit_error(text, 7, 1);
        assert!(
            err.contains("max_terms"),
            "{text} inside the work budget gave {err}; expected the vocabulary budget"
        );
    }
}

/// Control: an ordinary corpus under the defaults fits at the same width and
/// produces the same counts as before the bound moved. Four distinct padded
/// unigrams (`" "`, `"a"`, `"b"`, `"c"`), frequency desc then alphabetical.
#[test]
fn ordinary_corpus_keeps_the_same_width_and_values() {
    let x = df!["text" => ["ab c", "c ab"]].unwrap();
    let mut v = CharacterNGramVectorizer::new()
        .column("text")
        .analyzer(Analyzer::CharWb)
        .ngram_range(1, 1);
    v.fit(x.clone()).unwrap();
    let out = v.transform(x).unwrap();

    assert_eq!(out.width(), 4);
    assert_eq!(out.height(), 2);
    let names: Vec<&str> = out.get_column_names().iter().map(|n| n.as_str()).collect();
    assert_eq!(names, vec![" ", "a", "b", "c"]);

    let expected = [" ", "a", "b", "c"];
    let values = [4.0, 1.0, 1.0, 1.0];
    for (term, expected) in expected.iter().zip(values) {
        let series = out.column(term).unwrap().as_materialized_series();
        let counts = series.f64().unwrap();
        for row in 0..2 {
            assert_relative_eq!(counts.get(row).unwrap(), expected, epsilon = 1e-12);
        }
    }
}
