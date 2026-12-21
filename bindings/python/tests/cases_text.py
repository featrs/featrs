from __future__ import annotations

import polars as pl

import featrs

from cases import Case

_DOCS = [
    "The cat sat on the mat",
    "the dog ate my homework",
    None,
    "A cat and a dog are friends",
    "Ünïcode tëxt — naïve café",
    "",
    "the the the cat",
    "Dogs and cats, cats and dogs!",
] * 3

_REVIEWS = pl.DataFrame(
    {
        "review": pl.Series(_DOCS, dtype=pl.String),
        "stars": [float(i % 5 + 1) for i in range(len(_DOCS))],
    }
)
# scikit-learn's checks pass arrays, whose first column featrs names "x0".
_ARRAY_LIKE = _REVIEWS.select(pl.col("review").alias("x0"))

_NAMED = (
    "this case vectorizes the named column 'review', which scikit-learn's x0..xN arrays do "
    "not have; the '{}-x0' case runs check_estimator on column 'x0'"
)

CASES = [
    Case(
        "CharacterNGramVectorizer",
        lambda: featrs.CharacterNGramVectorizer(column="review", analyzer="char_wb"),
        _REVIEWS,
        numpy_ok=False,
        skip_check_estimator=_NAMED.format("CharacterNGramVectorizer"),
    ),
    Case(
        "CharacterNGramVectorizer-x0",
        lambda: featrs.CharacterNGramVectorizer(column="x0", ngram_range=(1, 3)),
        _ARRAY_LIKE,
    ),
    Case(
        "CountVectorizer",
        lambda: featrs.CountVectorizer(
            column="review",
            ngram_range=(1, 2),
            stop_words=["a", "the"],
            min_df=2,
            max_ngram_work=128,
        ),
        _REVIEWS,
        numpy_ok=False,
        skip_check_estimator=_NAMED.format("CountVectorizer"),
    ),
    Case("CountVectorizer-x0", lambda: featrs.CountVectorizer(column="x0"), _ARRAY_LIKE),
    Case(
        "CountVectorizer-only-column",
        lambda: featrs.CountVectorizer(token_pattern=r"\b\w\w+\b", max_features=10),
        _ARRAY_LIKE,
        skip_check_estimator=(
            "column=None needs a one-column input; scikit-learn's checks pass arrays with "
            "several columns"
        ),
    ),
    Case(
        "TFIDFVectorizer",
        lambda: featrs.TFIDFVectorizer(
            column="review", sublinear_tf=True, max_df=0.9, max_ngram_work=128
        ),
        _REVIEWS,
        numpy_ok=False,
        skip_check_estimator=_NAMED.format("TFIDFVectorizer"),
    ),
    Case(
        "TFIDFVectorizer-x0",
        lambda: featrs.TFIDFVectorizer(column="x0", norm=None, tf_weighting="raw_count"),
        _ARRAY_LIKE,
    ),
]
