"""Checkpoint loading helpers for benchmark-saved models."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_checkpoint(path: str | Path, *, model: Any = None, trusted: bool = False) -> Any:
    """Load a model checkpoint written by `compare(..., save_dir=...)`.

    Args:
        path: The path to the checkpoint file (`*.eigenkit`, `*.joblib` or `*.pkl`).
        model: The `nn.Module` architecture for
            [`GenericRegressor`][eigenkit.torch.estimators.GenericRegressor] or
            [`GenericClassifier`][eigenkit.torch.estimators.GenericClassifier]
            checkpoints. It is ignored for other types of estimator.
        trusted: Load a pickle: a `.joblib` or `.pkl` file, or a `.eigenkit`
            bundle saved before eigenkit 1.3. Unpickling runs code, as with
            `joblib.load`, so pass it only for files from a source you trust.

    Returns:
        The loaded estimator.

    Raises:
        SerializationError: If the file is a pickle and `trusted` is false.
        TypeError: If a `.joblib` file does not contain a scikit-learn estimator.
        ValueError: If the file extension is not supported.
    """
    path = Path(path)
    if path.suffix == ".eigenkit":
        from ..torch.estimators import load_model

        return load_model(path, model=model, trusted=trusted)
    if path.suffix in {".joblib", ".pkl"}:
        if not trusted:
            from ..qml._serialization import SerializationError

            raise SerializationError(
                f"{path.name} is a pickle, and loading it can run code. If you "
                "trust where this file comes from, load it with trusted=True."
            )
        import joblib
        from sklearn.base import BaseEstimator

        obj = joblib.load(path)
        if not isinstance(obj, BaseEstimator):
            raise TypeError(
                f"Expected a scikit-learn estimator, got {type(obj).__name__!r}."
                " Only checkpoints saved by 'compare(..., save_dir=...)' are supported."
            )
        return obj
    raise ValueError("Unsupported benchmark model checkpoint suffix.")
