"""The deprecation warning: what it says, its category, and where it points."""

from __future__ import annotations

import pytest

from eigenkit._deprecation import deprecated


def test_a_future_warning_names_the_replacement_and_points_to_the_caller():
    with pytest.warns(FutureWarning) as caught:
        deprecated("old_name", "Use new_name.")
    (warning,) = caught
    assert str(warning.message) == (
        "old_name is deprecated and will be removed in the next major release. "
        "Use new_name."
    )
    # The first frame outside eigenkit: this test, not the helper.
    assert warning.filename == __file__
