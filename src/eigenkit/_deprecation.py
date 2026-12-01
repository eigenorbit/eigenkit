"""The warning for a deprecated part of the public API."""

from __future__ import annotations

import os
import sys
import warnings


_PACKAGE = os.path.dirname(__file__) + os.sep


def deprecated(old: str, replacement: str) -> None:
    """Warn that `old` will be removed in the next major release.

    The `FutureWarning`, which end users see, names `old` and `replacement`, and
    points to the first line of code outside eigenkit, where `old` was used.

    Args:
        old (str): What is deprecated, as the user writes it.
        replacement (str): The sentences that say what to use instead.
    """
    # eigenkit's frames go by module, so the `__init__` that dataclasses generate,
    # whose file is "<string>", is skipped too.
    frame, level = sys._getframe(1), 2
    while frame and frame.f_globals.get("__name__", "").split(".")[0] == "eigenkit":
        frame, level = frame.f_back, level + 1
    warnings.warn(
        f"{old} is deprecated and will be removed in the next major release. "
        f"{replacement}",
        FutureWarning,
        stacklevel=level,
    )
