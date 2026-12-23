"""Exceptions raised by featrs.

Every error that crosses from Rust into Python is one of these classes, so
callers can catch ``featrs.exceptions.FeatrsError`` for anything featrs
raises. Each class also derives from the builtin exception scikit-learn and
NumPy users already handle (``ValueError``, ``AttributeError``,
``RuntimeError``), so code written against scikit-learn's contract keeps
working.

The mapping from the Rust ``featrs::Error`` enum is:

==============================  ==========================================
Rust                            Python
==============================  ==========================================
``Error::InvalidInput``         :class:`InvalidInputError` (``ValueError``)
``Error::NotFitted``            :class:`NotFittedError` (``ValueError``,
                                ``AttributeError``), the same bases as
                                ``sklearn.exceptions.NotFittedError``
``Error::Computation``          :class:`ComputationError` (``ValueError``)
serialization failure           :class:`SerializationError`
a Rust panic (a bug)            :class:`InternalError` (``RuntimeError``)
==============================  ==========================================
"""

from __future__ import annotations

__all__ = [
    "ComputationError",
    "DataConversionWarning",
    "FeatrsError",
    "FeatrsWarning",
    "InternalError",
    "InvalidInputError",
    "InvalidParameterError",
    "NotFittedError",
    "SerializationError",
]


class FeatrsError(Exception):
    """Base class of every exception featrs raises."""


class InvalidInputError(FeatrsError, ValueError):
    """The input data has the wrong shape, dtype or columns, or is empty."""


class InvalidParameterError(FeatrsError, ValueError):
    """A constructor parameter is invalid (checked when ``fit`` is called)."""


class NotFittedError(FeatrsError, ValueError, AttributeError):
    """``transform`` (or another fitted-state method) was called before ``fit``."""


class ComputationError(FeatrsError, ValueError):
    """A numerical computation failed, e.g. a column has no finite values."""


class SerializationError(FeatrsError):
    """Fitted state could not be serialized or restored (pickle, ``copy``)."""


class InternalError(FeatrsError, RuntimeError):
    """featrs hit an internal error (a Rust panic). This is always a bug."""


class FeatrsWarning(UserWarning):
    """Base class of every warning featrs emits."""


class DataConversionWarning(FeatrsWarning):
    """Input data was converted in a way the caller may not expect."""
