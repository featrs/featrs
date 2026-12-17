# Type stubs for the native extension module ``featrs._featrs``.
#
# Every native class wraps one Rust transformer and exposes the method set in
# ``NativeTransformer``. The classes are private: use the public, scikit-learn
# compatible classes in ``featrs`` instead. A native class is called with the
# keyword parameters of its public counterpart and has a static
# ``from_bytes(data: bytes)`` that restores ``to_bytes`` output.

from typing import Any, ClassVar, Protocol

import polars as pl

__version__: str

class NativeTransformer(Protocol):
    SUPERVISED: ClassVar[bool]
    INVERSE: ClassVar[bool]
    SERIALIZABLE: ClassVar[bool]

    def fit(self, x: pl.DataFrame, y: pl.DataFrame | None = None) -> None: ...
    def transform(self, x: pl.DataFrame) -> pl.DataFrame: ...
    def fit_transform(self, x: pl.DataFrame, y: pl.DataFrame | None = None) -> pl.DataFrame: ...
    def inverse_transform(self, x: pl.DataFrame) -> pl.DataFrame: ...
    def feature_names_out(self, input: list[str]) -> list[str]: ...
    def to_bytes(self) -> bytes: ...
    # Class-specific read-only accessors (e.g. ``chosen_name``).
    def __getattr__(self, name: str) -> Any: ...

def _echo(df: pl.DataFrame) -> pl.DataFrame: ...
def __getattr__(name: str) -> Any: ...
