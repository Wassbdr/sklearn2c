"""sklearn2c: transpile fitted scikit-learn models to dependency-free C."""

from ._trees import majority_vote_predict
from ._version import __version__
from .codegen import SUPPORTED_MODELS, ModelSpec, emit_selftest, inspect_model, transpile
from .errors import (
    CompilationError,
    Sklearn2CError,
    UnsupportedLabelError,
    UnsupportedModelError,
)
from .parity import ParityReport, probe_inputs, verify_predictions

__all__ = [
    "SUPPORTED_MODELS",
    "CompilationError",
    "ModelSpec",
    "ParityReport",
    "Sklearn2CError",
    "UnsupportedLabelError",
    "UnsupportedModelError",
    "__version__",
    "emit_selftest",
    "inspect_model",
    "majority_vote_predict",
    "probe_inputs",
    "transpile",
    "verify_predictions",
]
