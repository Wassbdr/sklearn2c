"""sklearn2c: transpile fitted scikit-learn models to dependency-free C."""

from ._version import __version__
from .codegen import SUPPORTED_MODELS, ModelSpec, inspect_model, transpile
from .errors import (
    CompilationError,
    Sklearn2CError,
    UnsupportedLabelError,
    UnsupportedModelError,
)
from ._trees import majority_vote_predict
from .parity import ParityReport, probe_inputs, verify_predictions


__all__ = [
    "SUPPORTED_MODELS",
    "ModelSpec",
    "inspect_model",
    "transpile",
    "verify_predictions",
    "probe_inputs",
    "ParityReport",
    "Sklearn2CError",
    "UnsupportedModelError",
    "UnsupportedLabelError",
    "CompilationError",
    "__version__",
    "majority_vote_predict",
]
