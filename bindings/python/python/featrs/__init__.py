"""featrs: Polars-native feature engineering with a scikit-learn compatible API.

Every transformer is implemented in Rust (the ``featrs`` crate) and wrapped
here with scikit-learn's estimator contract: ``fit``/``transform``/
``fit_transform``, ``get_params``/``set_params``, ``set_output``,
``get_feature_names_out``, and pickling.

Transformers accept Polars DataFrames (the native format), pandas DataFrames
and NumPy arrays, and return the same container they were given.
"""

from __future__ import annotations

from . import exceptions, feature_selection, preprocessing, time_series
from ._base import FeatrsTransformer
from ._featrs import __version__
from .feature_selection import *  # noqa: F403
from .preprocessing import *  # noqa: F403
from .time_series import *  # noqa: F403

__all__ = [
    "FeatrsTransformer",
    "__version__",
    "exceptions",
    "feature_selection",
    "preprocessing",
    "time_series",
]
__all__ += feature_selection.__all__
__all__ += preprocessing.__all__
__all__ += time_series.__all__
