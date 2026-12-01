"""Tests of the datasets that eigenkit downloads, on the real files.

The hosted files are checked against their pinned SHA-256 by the cache. A test is
skipped when the download fails.
"""

import numpy as np
import pytest

from eigenkit.core.blocks import AmplitudeEncoding, assemble
from eigenkit.core.circuit import Circuit
from eigenkit.core.observables import Z
from eigenkit.datasets import load_dataset


def _load(name, tmp_path):
    try:
        return load_dataset(name, split=False, cache_dir=str(tmp_path))
    except OSError as error:
        pytest.skip(f"{name} could not be downloaded: {error}")


@pytest.mark.slow
def test_santafe_laser_persistence_error_matches_the_published_value(tmp_path):
    # Wringe et al. (arXiv:2405.06561), Table 9: 0.969 on the whole series.
    data = _load("santafe_laser", tmp_path)
    series = np.r_[data["X"][:, 0], data["y"][-1]]

    assert len(series) == 10093
    nrmse = np.sqrt(np.mean((series[1:] - series[:-1]) ** 2)) / series[1:].std()
    assert nrmse == pytest.approx(0.969, abs=5e-4)


@pytest.mark.slow
def test_lih_ground_states_have_the_published_test_block_and_qubit_order(tmp_path):
    data = _load("lih_ground_states", tmp_path)
    X, y = data["X"], data["y"]

    assert X.shape == (300, 256) and X.dtype == np.float64
    assert y.shape == (300,)
    test_block = y[60:150].astype(float)
    assert test_block.min() == pytest.approx(0.0735, abs=5e-5)
    assert test_block.max() == pytest.approx(0.0790, abs=5e-5)
    assert test_block.var() == pytest.approx(2.890e-06, rel=1e-3)

    # R = 1.50: the two lowest spin orbitals are occupied, on qubits 0 and 1.
    spec = assemble([AmplitudeEncoding(X[100], normalize=True)])
    z = [
        float(Circuit(spec, Z(q).to_observable(), "numpy", "numpy")(np.empty(0)))
        for q in range(8)
    ]
    expected = [-0.958617688995982] * 2 + [0.989627674751977] * 2
    expected += [0.998323956503511] * 2 + [0.970666057740494] * 2
    np.testing.assert_allclose(z, expected, rtol=0, atol=1e-12)
