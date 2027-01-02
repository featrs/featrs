"""Text vectorizers: CharacterNGramVectorizer, CountVectorizer, TFIDFVectorizer.

Each vectorizer reads one ``String`` column (``column``) and returns one
``Float64`` column per learned term, named after the term. The input column
is not carried over.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar, Literal

import numpy as np
import numpy.typing as npt

from ._base import FeatrsTransformer
from ._io import ArrayDtype
from .exceptions import InvalidParameterError

__all__ = ["CharacterNGramVectorizer", "CountVectorizer", "TFIDFVectorizer"]


class _Vectorizer(FeatrsTransformer):
    """Shared parameter adaptation for the text vectorizers."""

    _array_dtype: ClassVar[ArrayDtype] = "string"
    _accepts_strings: ClassVar[bool] = True
    _casts_categoricals: ClassVar[bool] = True
    _columns_in_names = "none"

    column: str | None
    ngram_range: tuple[int, int]
    # Older word vectorizer pickles lack this instance attribute.
    max_ngram_work: int | None = None

    def _column(self) -> str | None:
        # ``None`` means "the only column": the natural choice for a
        # one-column frame or a 2-D array of shape (n_documents, 1).
        if self.column is None:
            names: list[str] = self.__dict__.get("_input_names", [])
            if len(names) == 1:
                return names[0]
            return None
        return str(self.column)

    def _ngram_range(self) -> tuple[int, int]:
        lo, hi = self.ngram_range
        for value in (lo, hi):
            if int(value) != value:
                raise InvalidParameterError(
                    f"ngram_range must hold integers, got {self.ngram_range!r}"
                )
        return (int(lo), int(hi))

    @property
    def vocabulary_(self) -> dict[str, int]:
        """The output-column index of each learned term."""
        core: Any = self._check_fitted()
        return {term: i for i, term in enumerate(core.vocabulary())}


def _stop_words(stop_words: Sequence[str] | None) -> list[str] | None:
    if stop_words is None:
        return None
    if isinstance(stop_words, str):
        raise ValueError(
            f"stop_words must be a sequence of words or None, got the string {stop_words!r}; "
            "featrs has no built-in stop-word lists"
        )
    return [str(w) for w in stop_words]


class CharacterNGramVectorizer(_Vectorizer):
    """Count the character n-grams of a text column.

    ``fit`` learns a vocabulary of character n-grams; ``transform`` returns
    one ``Float64`` count column per term, named after the n-gram. Terms are
    ordered by corpus frequency (descending), ties alphabetically. N-grams
    not in the vocabulary are dropped; a null document is an all-zeros row.

    Parameters
    ----------
    column : str or None, default=None
        The ``String`` column to vectorize. ``None`` uses the only column of
        a one-column input; with several columns it must be given.
    analyzer : {"char", "char_wb"}, default="char"
        ``"char"`` slices the whole text (runs of whitespace collapse to one
        space); ``"char_wb"`` pads each whitespace-separated word with one
        space on each side and slices words separately.
    ngram_range : tuple of (int, int), default=(2, 4)
        Inclusive range of n-gram lengths, ``1 <= min_n <= max_n``.
    max_features : int or None, default=None
        Keep only the ``max_features`` most frequent terms.
    min_df : int, default=1
        Drop terms found in fewer than this many documents (``>= 1``).
    max_df : float, default=1.0
        Drop terms found in more than this fraction of documents, in
        ``(0, 1]``.
    lowercase : bool, default=True
        Lowercase the text before slicing.
    max_output_cells, max_terms, max_term_bytes, max_ngram_work : int or None, default=None
        Resource budgets (``None`` uses featrs' defaults): the largest dense
        output ``transform`` builds, the most distinct n-grams and the most
        key bytes ``fit`` collects, and the most n-gram characters one
        document may enumerate. Exceeding one raises
        :class:`~featrs.exceptions.InvalidInputError`.

    Attributes
    ----------
    vocabulary_ : dict of str to int
        The output-column index of each learned term.

    Notes
    -----
    This corresponds to :class:`sklearn.feature_extraction.text.CountVectorizer`
    with ``analyzer="char"``/``"char_wb"``. Differences:

    * Output columns are ordered by corpus frequency, not alphabetically,
      and the output is a dense frame.
    * ``min_df`` is a document count only and ``max_df`` a fraction only.
    * Under ``"char_wb"`` a padded word shorter than ``min_n`` yields no
      n-gram (scikit-learn emits the padded word once).
    * No ``strip_accents``, ``preprocessor`` or ``vocabulary``.
    * A vocabulary left empty by ``min_df``/``max_df``/``stop_words`` gives
      a result with no columns. Python Polars cannot hold a row count
      without columns, so that result has shape ``(0, 0)``.
    """

    _native_name = "CharacterNGramVectorizer"

    def __init__(
        self,
        *,
        column: str | None = None,
        analyzer: Literal["char", "char_wb"] = "char",
        ngram_range: tuple[int, int] = (2, 4),
        max_features: int | None = None,
        min_df: int = 1,
        max_df: float = 1.0,
        lowercase: bool = True,
        max_output_cells: int | None = None,
        max_terms: int | None = None,
        max_term_bytes: int | None = None,
        max_ngram_work: int | None = None,
    ) -> None:
        self.column = column
        self.analyzer = analyzer
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.lowercase = lowercase
        self.max_output_cells = max_output_cells
        self.max_terms = max_terms
        self.max_term_bytes = max_term_bytes
        self.max_ngram_work = max_ngram_work

    def _native_params(self) -> dict[str, Any]:
        params = self.get_params(deep=False)
        params["column"] = self._column()
        params["ngram_range"] = self._ngram_range()
        return params


class CountVectorizer(_Vectorizer):
    """Count the word n-grams of a text column (bag of words).

    ``fit`` tokenizes each document, removes ``stop_words``, forms the
    n-grams of ``ngram_range`` (tokens joined by one space) and learns a
    vocabulary; ``transform`` returns one ``Float64`` count column per term,
    named after the term. Terms are ordered by corpus frequency
    (descending), ties alphabetically. Unknown terms are dropped; a null
    document is an all-zeros row.

    Parameters
    ----------
    column : str or None, default=None
        The ``String`` column to vectorize. ``None`` uses the only column of
        a one-column input; with several columns it must be given.
    token_pattern : str or None, default=None
        ``None`` splits on Unicode whitespace and keeps every token, single
        characters included. A string is a Rust ``regex`` whose matches are
        the tokens (the whole match, capture groups do not narrow it).
    ngram_range : tuple of (int, int), default=(1, 1)
        Inclusive range of n-gram lengths, ``1 <= min_n <= max_n``.
    max_features : int or None, default=None
        Keep only the ``max_features`` most frequent terms.
    min_df : int, default=1
        Drop terms found in fewer than this many documents (``>= 1``).
    max_df : float, default=1.0
        Drop terms found in more than this fraction of documents, in
        ``(0, 1]``.
    stop_words : sequence of str or None, default=None
        Tokens to remove before n-grams are formed, matched after
        lowercasing.
    lowercase : bool, default=True
        Lowercase the text before tokenizing.
    max_output_cells : int or None, default=None
        Largest dense output ``transform`` builds; ``None`` uses featrs'
        default of 100,000,000 cells.
    max_ngram_work : int or None, default=None
        Maximum total UTF-8 bytes of candidate terms per document in ``fit``
        or ``transform``, including spaces and repeated occurrences. ``None``
        uses 256 MiB. ``transform`` counts only n-gram lengths in the fitted
        vocabulary. Exceeding the limit raises
        :class:`~featrs.exceptions.InvalidInputError`.

    Attributes
    ----------
    vocabulary_ : dict of str to int
        The output-column index of each learned term.

    Notes
    -----
    Differences from :class:`sklearn.feature_extraction.text.CountVectorizer`:

    * The default tokenizer splits on whitespace and keeps one-character
      tokens and punctuation; scikit-learn's default ``token_pattern`` is
      ``r"(?u)\\b\\w\\w+\\b"``. Pass ``token_pattern=r"\\b\\w\\w+\\b"`` for the
      same tokens.
    * Output columns are ordered by corpus frequency, not alphabetically
      (``vocabulary_`` order), and the output is a dense ``Float64`` frame.
    * ``min_df`` is a document count only, ``max_df`` a fraction only;
      ``stop_words`` takes no built-in ``"english"`` list.
    * No ``strip_accents``, ``analyzer``, ``binary`` or ``vocabulary``.
    * A vocabulary left empty by ``min_df``/``max_df``/``stop_words`` gives
      a result with no columns. Python Polars cannot hold a row count
      without columns, so that result has shape ``(0, 0)``.
    """

    _native_name = "CountVectorizer"

    def __init__(
        self,
        *,
        column: str | None = None,
        token_pattern: str | None = None,
        ngram_range: tuple[int, int] = (1, 1),
        max_features: int | None = None,
        min_df: int = 1,
        max_df: float = 1.0,
        stop_words: Sequence[str] | None = None,
        lowercase: bool = True,
        max_output_cells: int | None = None,
        max_ngram_work: int | None = None,
    ) -> None:
        self.column = column
        self.token_pattern = token_pattern
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.stop_words = stop_words
        self.lowercase = lowercase
        self.max_output_cells = max_output_cells
        self.max_ngram_work = max_ngram_work

    def _native_params(self) -> dict[str, Any]:
        params = self.get_params(deep=False)
        params["column"] = self._column()
        params["ngram_range"] = self._ngram_range()
        params["stop_words"] = _stop_words(self.stop_words)
        return params


class TFIDFVectorizer(_Vectorizer):
    """TF-IDF weights of the word n-grams of a text column.

    Learns the vocabulary exactly like :class:`CountVectorizer` (same
    tokenization parameters), then for each document: optionally applies
    ``1 + ln(count)`` (``sublinear_tf``), turns counts into term frequencies
    (``tf_weighting``), multiplies by each term's inverse document frequency
    (``idf_weighting``) and normalizes the row (``norm``). Returns one
    ``Float64`` column per term, in the vocabulary order of
    :class:`CountVectorizer`. Null or empty documents are all-zeros rows.

    Parameters
    ----------
    column, token_pattern, ngram_range, max_features, min_df, max_df, stop_words, lowercase
        As for :class:`CountVectorizer`.
    tf_weighting : {"term_frequency", "raw_count", "binary", "log_tf"}, default="term_frequency"
        ``"term_frequency"`` is the count divided by the document's total of
        counted terms; ``"raw_count"`` the count itself; ``"binary"`` 1 for
        present terms; ``"log_tf"`` ``1 + ln(count)``.
    idf_weighting : {"smoothed", "unsmoothed", "probabilistic"}, default="smoothed"
        With ``N`` documents and document frequency ``df``: ``"smoothed"`` is
        ``ln((1 + N) / (1 + df)) + 1``; ``"unsmoothed"`` is ``ln(N / df)``;
        ``"probabilistic"`` is ``ln((N - df + 0.5) / (df + 0.5))``.
    norm : {"l2", "l1"} or None, default="l2"
        Row normalization; ``None`` disables it. All-zero rows stay zero.
    sublinear_tf : bool, default=False
        Replace each count by ``1 + ln(count)`` before ``tf_weighting``.
    max_output_cells : int or None, default=None
        Largest dense output ``transform`` builds; ``None`` uses featrs'
        default of 100,000,000 cells.
    max_ngram_work : int or None, default=None
        Per-document limit on candidate UTF-8 bytes as in :class:`CountVectorizer`
        (``None`` uses 256 MiB). It applies separately to vocabulary learning
        and counting during ``fit``, and to counting during ``transform``.

    Attributes
    ----------
    vocabulary_ : dict of str to int
        The output-column index of each learned term.
    idf_ : ndarray of shape (n_terms,)
        The inverse document frequency of each term, in output-column order.

    Notes
    -----
    Differences from :class:`sklearn.feature_extraction.text.TfidfVectorizer`
    (beyond the tokenization differences listed in :class:`CountVectorizer`):

    * The default ``tf_weighting="term_frequency"`` divides counts by the
      document total; scikit-learn uses raw counts. With ``norm="l1"`` or
      ``"l2"`` the two give identical output, because the per-row factor
      cancels; with ``norm=None`` use ``tf_weighting="raw_count"`` to match.
    * ``idf_weighting="unsmoothed"`` is ``ln(N / df)`` without the ``+ 1``
      scikit-learn adds for ``smooth_idf=False``. ``"smoothed"`` matches
      ``smooth_idf=True``.
    * There is no ``use_idf`` or ``binary``; use ``tf_weighting="binary"``
      for binary term frequencies.
    * A vocabulary left empty by ``min_df``/``max_df``/``stop_words`` gives
      a result with no columns. Python Polars cannot hold a row count
      without columns, so that result has shape ``(0, 0)``.
    """

    _native_name = "TFIDFVectorizer"

    def __init__(
        self,
        *,
        column: str | None = None,
        token_pattern: str | None = None,
        ngram_range: tuple[int, int] = (1, 1),
        max_features: int | None = None,
        min_df: int = 1,
        max_df: float = 1.0,
        stop_words: Sequence[str] | None = None,
        lowercase: bool = True,
        tf_weighting: Literal["term_frequency", "raw_count", "binary", "log_tf"] = (
            "term_frequency"
        ),
        idf_weighting: Literal["smoothed", "unsmoothed", "probabilistic"] = "smoothed",
        norm: Literal["l1", "l2"] | None = "l2",
        sublinear_tf: bool = False,
        max_output_cells: int | None = None,
        max_ngram_work: int | None = None,
    ) -> None:
        self.column = column
        self.token_pattern = token_pattern
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.stop_words = stop_words
        self.lowercase = lowercase
        self.tf_weighting = tf_weighting
        self.idf_weighting = idf_weighting
        self.norm = norm
        self.sublinear_tf = sublinear_tf
        self.max_output_cells = max_output_cells
        self.max_ngram_work = max_ngram_work

    def _native_params(self) -> dict[str, Any]:
        params = self.get_params(deep=False)
        params["column"] = self._column()
        params["ngram_range"] = self._ngram_range()
        params["stop_words"] = _stop_words(self.stop_words)
        return params

    @property
    def idf_(self) -> npt.NDArray[np.float64]:
        """The inverse document frequency of each term, in output-column order."""
        core: Any = self._check_fitted()
        return np.array(core.idf(), dtype=np.float64)
