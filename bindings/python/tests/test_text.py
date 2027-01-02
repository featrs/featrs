"""Text vectorizers: parity with scikit-learn, edge cases, properties."""

from __future__ import annotations

import pickle

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.feature_extraction import text as skt

import featrs
from featrs.exceptions import InvalidInputError, InvalidParameterError, NotFittedError

DOCS = [
    "The quick brown fox jumps over the lazy dog",
    "the dog barks; the fox runs",
    "A quick brown dog",
    "lazy lazy LAZY afternoon",
    "Ünïcode café — naïve façade",
    "",
    "fox",
    "dogs and foxes and dogs",
]
# sklearn's whitespace-equivalent token pattern (featrs' default tokenizer).
WS = r"(?u)\S+"


@pytest.fixture
def frame() -> pl.DataFrame:
    return pl.DataFrame({"text": DOCS, "id": list(range(len(DOCS)))})


def _aligned(ours: pl.DataFrame, names: np.ndarray, theirs: np.ndarray) -> np.ndarray:
    """sklearn's matrix with columns reordered to featrs' (frequency) order."""
    assert set(ours.columns) == set(names)
    index = {n: i for i, n in enumerate(names)}
    return theirs[:, [index[c] for c in ours.columns]]


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        (
            featrs.CharacterNGramVectorizer(column="text", ngram_range=(1, 2)),
            skt.CountVectorizer(analyzer="char", ngram_range=(1, 2)),
        ),
        (featrs.CountVectorizer(column="text"), skt.CountVectorizer(token_pattern=WS)),
        (featrs.TFIDFVectorizer(column="text"), skt.TfidfVectorizer(token_pattern=WS)),
    ],
    ids=["char", "count", "tfidf"],
)
def test_vocabulary_has_sklearns_terms_at_their_output_index(ours, theirs, frame) -> None:
    assert not hasattr(ours, "vocabulary_")
    with pytest.raises(NotFittedError):
        _ = ours.vocabulary_
    ours.fit(frame)
    theirs.fit(DOCS)
    assert ours.vocabulary_.keys() == theirs.vocabulary_.keys()
    names = ours.transform(frame).columns
    assert ours.vocabulary_ == {name: i for i, name in enumerate(names)}
    assert pickle.loads(pickle.dumps(ours)).vocabulary_ == ours.vocabulary_


def test_idf_matches_sklearn(frame) -> None:
    ours = featrs.TFIDFVectorizer(column="text")
    assert not hasattr(ours, "idf_")
    with pytest.raises(NotFittedError):
        _ = ours.idf_
    ours.fit(frame)
    theirs = skt.TfidfVectorizer(token_pattern=WS).fit(DOCS)
    expected = [theirs.idf_[theirs.vocabulary_[term]] for term in ours.vocabulary_]
    np.testing.assert_allclose(ours.idf_, expected, rtol=1e-12)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(ours)).idf_, ours.idf_)


def test_vocabulary_and_idf_can_be_empty() -> None:
    est = featrs.TFIDFVectorizer(min_df=5).fit(pl.DataFrame({"t": ["a b", "b"]}))
    assert est.vocabulary_ == {}
    assert est.idf_.shape == (0,)


# ---------------------------------------------------------------------------
# CountVectorizer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ours_kw", "theirs_kw"),
    [
        ({}, {"token_pattern": WS}),
        ({"ngram_range": (1, 3)}, {"token_pattern": WS, "ngram_range": (1, 3)}),
        ({"min_df": 2, "max_df": 0.5}, {"token_pattern": WS, "min_df": 2, "max_df": 0.5}),
        ({"stop_words": ["the", "a"]}, {"token_pattern": WS, "stop_words": ["the", "a"]}),
        ({"lowercase": False}, {"token_pattern": WS, "lowercase": False}),
        ({"token_pattern": r"\b\w\w+\b"}, {}),  # sklearn's default token pattern
        (
            {"token_pattern": r"\w+", "ngram_range": (2, 2), "stop_words": ["the"]},
            {"token_pattern": r"\w+", "ngram_range": (2, 2), "stop_words": ["the"]},
        ),
    ],
    ids=["default", "ngrams", "df", "stop_words", "case", "sklearn_pattern", "bigrams_regex"],
)
def test_count_vectorizer_parity(frame, ours_kw, theirs_kw) -> None:
    ours = featrs.CountVectorizer(column="text", **ours_kw)
    theirs = skt.CountVectorizer(**theirs_kw)
    out = ours.fit_transform(frame)
    expected = theirs.fit_transform(DOCS).toarray()
    names = theirs.get_feature_names_out()
    np.testing.assert_array_equal(out.to_numpy(), _aligned(out, names, expected))
    assert out.dtypes == [pl.Float64] * out.width
    # Unseen terms are dropped at transform time in both.
    new = ["the unseen fox", "zebra"]
    np.testing.assert_array_equal(
        ours.transform(pl.DataFrame({"text": new})).to_numpy(),
        _aligned(out, names, theirs.transform(new).toarray()),
    )


def test_count_vectorizer_column_order_is_frequency_then_alphabetical() -> None:
    df = pl.DataFrame({"t": ["the cat sat", "the dog ran", "cat and dog"]})
    out = featrs.CountVectorizer().fit_transform(df)
    assert out.columns == ["cat", "dog", "the", "and", "ran", "sat"]


def test_count_vectorizer_max_features_keeps_most_frequent(frame) -> None:
    # "lazy" and "the" occur 4 times each; the next terms tie at 3, where
    # featrs breaks ties alphabetically and sklearn's order is unspecified.
    ours = featrs.CountVectorizer(column="text", max_features=2).fit(frame)
    theirs = skt.CountVectorizer(token_pattern=WS, max_features=2).fit(DOCS)
    assert list(ours.get_feature_names_out()) == ["lazy", "the"]
    assert set(theirs.get_feature_names_out()) == {"lazy", "the"}
    three = featrs.CountVectorizer(column="text", max_features=3).fit(frame)
    assert list(three.get_feature_names_out()) == ["lazy", "the", "dog"]


def test_count_vectorizer_nulls_and_empty_vocabulary() -> None:
    df = pl.DataFrame({"t": ["a b", None, "b"]})
    out = featrs.CountVectorizer().fit_transform(df)
    assert out.rows() == [(1.0, 1.0), (0.0, 0.0), (1.0, 0.0)]
    # Python Polars cannot hold a row count without columns, so an empty
    # vocabulary comes back as a (0, 0) frame (featrs itself keeps the height).
    empty = featrs.CountVectorizer(min_df=5).fit_transform(df)
    assert empty.width == 0


def test_count_vectorizer_column_selection() -> None:
    df = pl.DataFrame({"a": ["x y"], "b": ["z"]})
    assert featrs.CountVectorizer(column="b").fit_transform(df).columns == ["z"]
    with pytest.raises(InvalidInputError, match="no column configured"):
        featrs.CountVectorizer().fit(df)
    with pytest.raises(InvalidInputError, match="not found"):
        featrs.CountVectorizer(column="missing").fit(df)
    with pytest.raises(InvalidInputError, match="String"):
        featrs.CountVectorizer(column="n").fit(pl.DataFrame({"n": [1.0]}))
    fitted = featrs.CountVectorizer(column="a").fit(df)
    with pytest.raises(InvalidInputError):
        fitted.transform(pl.DataFrame({"b": ["z"]}))


def test_count_vectorizer_array_input() -> None:
    arr = np.array([["red fox"], ["red dog"]], dtype=object)
    est = featrs.CountVectorizer().fit(arr)
    assert list(est.get_feature_names_out()) == ["red", "dog", "fox"]
    np.testing.assert_array_equal(est.transform(arr), [[1, 0, 1], [1, 1, 0]])


def test_fractional_ngram_range_is_rejected_not_truncated() -> None:
    est = featrs.CountVectorizer(ngram_range=(1.5, 2.8))
    with pytest.raises(InvalidParameterError):
        est.fit(pl.DataFrame({"x0": ["a b c"]}))


def test_count_vectorizer_token_with_space_and_ngrams_is_rejected() -> None:
    df = pl.DataFrame({"t": ["new york city"]})
    est = featrs.CountVectorizer(token_pattern=r"new york|\w+", ngram_range=(1, 2))
    with pytest.raises(InvalidInputError, match="contains a space"):
        est.fit(df)


# ---------------------------------------------------------------------------
# TFIDFVectorizer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ours_kw", "theirs_kw"),
    [
        ({}, {}),
        ({"norm": "l1"}, {"norm": "l1"}),
        ({"norm": None, "tf_weighting": "raw_count"}, {"norm": None}),
        ({"sublinear_tf": True}, {"sublinear_tf": True}),
        ({"ngram_range": (1, 2), "min_df": 2}, {"ngram_range": (1, 2), "min_df": 2}),
        ({"tf_weighting": "binary"}, {"binary": True}),
        ({"stop_words": ["the"], "max_df": 0.4}, {"stop_words": ["the"], "max_df": 0.4}),
    ],
    ids=["default", "l1", "no_norm_raw", "sublinear", "bigrams", "binary", "stop_max_df"],
)
def test_tfidf_parity(frame, ours_kw, theirs_kw) -> None:
    ours = featrs.TFIDFVectorizer(column="text", **ours_kw)
    theirs = skt.TfidfVectorizer(token_pattern=WS, **theirs_kw)
    out = ours.fit_transform(frame)
    expected = theirs.fit_transform(DOCS).toarray()
    names = theirs.get_feature_names_out()
    np.testing.assert_allclose(out.to_numpy(), _aligned(out, names, expected), atol=1e-12)
    new = ["the lazy fox and the dog", "nothing known here"]
    np.testing.assert_allclose(
        ours.transform(pl.DataFrame({"text": new})).to_numpy(),
        _aligned(out, names, theirs.transform(new).toarray()),
        atol=1e-12,
    )


def test_tfidf_default_tf_cancels_under_norm_only(frame) -> None:
    # Documented difference: term_frequency (count / total) vs sklearn's raw
    # counts only matters without row normalization.
    tf = featrs.TFIDFVectorizer(column="text", norm=None).fit_transform(frame)
    raw = featrs.TFIDFVectorizer(column="text", norm=None, tf_weighting="raw_count")
    raw_out = raw.fit_transform(frame)
    totals = featrs.CountVectorizer(column="text").fit_transform(frame).to_numpy().sum(axis=1)
    np.testing.assert_allclose(
        tf.to_numpy() * np.where(totals > 0, totals, 1)[:, None], raw_out.to_numpy(), rtol=1e-12
    )


def test_tfidf_unsmoothed_idf_has_no_plus_one(frame) -> None:
    ours = featrs.TFIDFVectorizer(
        column="text", idf_weighting="unsmoothed", norm=None, tf_weighting="raw_count"
    ).fit_transform(frame)
    theirs = skt.TfidfVectorizer(token_pattern=WS, smooth_idf=False, norm=None)
    expected = theirs.fit_transform(DOCS).toarray()
    counts = skt.CountVectorizer(token_pattern=WS).fit_transform(DOCS).toarray()
    # sklearn: count * (ln(N/df) + 1); featrs: count * ln(N/df).
    names = theirs.get_feature_names_out()
    np.testing.assert_allclose(
        ours.to_numpy(), _aligned(ours, names, expected - counts), atol=1e-12
    )


def test_tfidf_rows_are_unit_or_zero_and_finite() -> None:
    df = pl.DataFrame({"t": ["a b b", None, "", "c"]})
    out = featrs.TFIDFVectorizer(idf_weighting="probabilistic").fit_transform(df).to_numpy()
    assert np.isfinite(out).all()
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), [1.0, 0.0, 0.0, 1.0])


# ---------------------------------------------------------------------------
# CharacterNGramVectorizer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("analyzer", "ngram_range"),
    [("char", (2, 4)), ("char", (1, 1)), ("char_wb", (2, 3)), ("char_wb", (3, 5))],
)
def test_char_ngram_parity(analyzer, ngram_range) -> None:
    docs = ["Hello  world", "hello there", "Ünïcode   naïve", "worldly words"]
    ours = featrs.CharacterNGramVectorizer(analyzer=analyzer, ngram_range=ngram_range)
    out = ours.fit_transform(pl.DataFrame({"t": docs}))
    theirs = skt.CountVectorizer(analyzer=analyzer, ngram_range=ngram_range)
    expected = theirs.fit_transform(docs).toarray()
    np.testing.assert_array_equal(
        out.to_numpy(), _aligned(out, theirs.get_feature_names_out(), expected)
    )


def test_char_wb_short_word_difference() -> None:
    # Documented difference: a padded word shorter than min_n yields nothing
    # in featrs; scikit-learn emits the padded word once.
    docs = ["a bcdef"]
    ours = featrs.CharacterNGramVectorizer(analyzer="char_wb", ngram_range=(4, 4))
    names = set(ours.fit(pl.DataFrame({"t": docs})).get_feature_names_out())
    theirs = set(
        skt.CountVectorizer(analyzer="char_wb", ngram_range=(4, 4))
        .fit(docs)
        .get_feature_names_out()
    )
    assert theirs - names == {" a "}


def test_char_ngram_budgets() -> None:
    df = pl.DataFrame({"t": ["abcdefghij" * 5]})
    with pytest.raises(InvalidInputError, match="max_terms"):
        featrs.CharacterNGramVectorizer(max_terms=10).fit(df)
    with pytest.raises(InvalidInputError, match="max_ngram_work"):
        featrs.CharacterNGramVectorizer(max_ngram_work=10).fit(df)
    with pytest.raises(InvalidInputError, match="max_term_bytes"):
        featrs.CharacterNGramVectorizer(max_term_bytes=100).fit(df)
    with pytest.raises(InvalidInputError, match="max_output_cells"):
        featrs.CharacterNGramVectorizer(max_output_cells=2).fit(df).transform(df)


# ---------------------------------------------------------------------------
# Parameters and shared edge cases
# ---------------------------------------------------------------------------

VECTORIZERS = [featrs.CountVectorizer, featrs.TFIDFVectorizer, featrs.CharacterNGramVectorizer]


@pytest.mark.parametrize("cls", [featrs.CountVectorizer, featrs.TFIDFVectorizer])
def test_word_ngram_work_per_document(cls) -> None:
    est = cls(ngram_range=(1, 2), max_ngram_work=5)
    # Two unigram bytes and three bigram bytes per row.
    assert est.fit_transform(pl.DataFrame({"t": ["a b"] * 10})).shape == (10, 3)
    oversized = pl.DataFrame({"t": ["a é"]})
    with pytest.raises(InvalidInputError, match="max_ngram_work"):
        est.transform(oversized)
    with pytest.raises(InvalidInputError, match="max_ngram_work"):
        est.fit(oversized)


@pytest.mark.parametrize("cls", [featrs.CountVectorizer, featrs.TFIDFVectorizer])
def test_legacy_word_vectorizer_params(cls) -> None:
    state = cls().__getstate__()
    del state["max_ngram_work"]
    restored = cls.__new__(cls)
    restored.__setstate__(state)
    assert restored.get_params()["max_ngram_work"] is None


@pytest.mark.parametrize("cls", VECTORIZERS)
@pytest.mark.parametrize(
    "params",
    [
        {"ngram_range": (0, 1)},
        {"ngram_range": (3, 2)},
        {"ngram_range": (-1, 2)},
        {"min_df": 0},
        {"min_df": -1},
        {"max_df": 0.0},
        {"max_df": 1.5},
        {"max_df": float("nan")},
        {"max_features": 0},
        {"max_output_cells": 0},
        {"max_ngram_work": 0},
    ],
)
def test_invalid_params_raise_at_fit(cls, params) -> None:
    est = cls(**params)
    with pytest.raises(InvalidParameterError):
        est.fit(pl.DataFrame({"t": ["some text"]}))


@pytest.mark.parametrize(
    ("cls", "params"),
    [
        (featrs.CountVectorizer, {"token_pattern": "("}),
        (featrs.TFIDFVectorizer, {"token_pattern": "[a-"}),
        (featrs.CountVectorizer, {"stop_words": "english"}),
        (featrs.TFIDFVectorizer, {"norm": "l3"}),
        (featrs.TFIDFVectorizer, {"tf_weighting": "log"}),
        (featrs.TFIDFVectorizer, {"idf_weighting": "bm25"}),
        (featrs.CharacterNGramVectorizer, {"analyzer": "word"}),
        (featrs.CharacterNGramVectorizer, {"max_terms": 0}),
    ],
)
def test_invalid_specific_params(cls, params) -> None:
    with pytest.raises(InvalidParameterError):
        cls(**params).fit(pl.DataFrame({"t": ["some text"]}))


@pytest.mark.parametrize("cls", VECTORIZERS)
def test_empty_frame_and_refit(cls) -> None:
    with pytest.raises(InvalidInputError, match="0 sample"):
        cls().fit(pl.DataFrame({"t": []}, schema={"t": pl.String}))
    est = cls()
    first = est.fit_transform(pl.DataFrame({"t": ["alpha beta"]}))
    second = est.set_params(lowercase=False).fit_transform(pl.DataFrame({"u": ["Gamma"]}))
    assert first.columns != second.columns
    with pytest.raises(InvalidInputError):
        est.transform(pl.DataFrame({"t": ["alpha"]}))


def test_unicode_lowercasing_matches_python() -> None:
    docs = ["ΣΊΣΥΦΟΣ İstanbul STRASSE Ärger"]
    out = featrs.CountVectorizer().fit_transform(pl.DataFrame({"t": docs}))
    assert sorted(out.columns) == sorted(docs[0].lower().split())


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------

# Whitespace characters both Rust's split_whitespace and Python's \s agree on.
_doc = st.text(alphabet=st.sampled_from(list("abcAB éÉ\t\nxyzß")), max_size=30)


@settings(max_examples=60, deadline=None)
@given(st.lists(_doc, min_size=1, max_size=12))
def test_property_count_vectorizer_matches_sklearn(docs: list[str]) -> None:
    out = featrs.CountVectorizer().fit_transform(pl.DataFrame({"t": docs}, schema={"t": pl.String}))
    tokens = [d.lower().split() for d in docs]
    # Every training token is in the vocabulary, so each row sums to its token count.
    np.testing.assert_array_equal(
        out.to_numpy().sum(axis=1) if out.width else np.zeros(len(docs)),
        [len(t) for t in tokens],
    )
    if not any(tokens):
        assert out.width == 0
        return
    theirs = skt.CountVectorizer(token_pattern=WS)
    expected = theirs.fit_transform(docs).toarray()
    np.testing.assert_array_equal(
        out.to_numpy(), _aligned(out, theirs.get_feature_names_out(), expected)
    )


@settings(max_examples=60, deadline=None)
@given(st.lists(_doc, min_size=1, max_size=12), st.sampled_from(["l1", "l2"]))
def test_property_tfidf_rows_normalized(docs: list[str], norm: str) -> None:
    out = featrs.TFIDFVectorizer(norm=norm).fit_transform(  # type: ignore[arg-type]
        pl.DataFrame({"t": docs}, schema={"t": pl.String})
    )
    values = out.to_numpy() if out.width else np.zeros((len(docs), 0))
    lengths = np.abs(values).sum(axis=1) if norm == "l1" else np.linalg.norm(values, axis=1)
    has_terms = np.array([bool(d.split()) for d in docs])
    np.testing.assert_allclose(lengths[has_terms], 1.0, rtol=1e-12)
    np.testing.assert_array_equal(lengths[~has_terms], 0.0)
