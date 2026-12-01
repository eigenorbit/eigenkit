"""One input-reset reservoir on every exact provider, against NumPy.

`Rolling()` runs in one pass on NumPy, Aer's density matrix and PennyLane's
`default.mixed`, and replays every input elsewhere; the features agree either way.
A reservoir built from gates runs everywhere; the exact `RandomHamiltonian`, a
`QubitUnitary`, runs where the provider takes a matrix, and a device that takes none
refuses it with the way out.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from eigenkit.configs import Encoding, NumpyConfig
from eigenkit.core.blocks import assemble
from eigenkit.core.circuit import Circuit
from eigenkit.core.observables import from_string
from eigenkit.reservoir import RandomHamiltonian, Rolling, measure_reservoir


TEXTS = ["Z0", "Z1", "Z2", "X1", "Y2 Z0"]


def _config(module, name, **kwargs):
    def make():
        pytest.importorskip(module)
        from eigenkit import configs

        return getattr(configs, name)(**kwargs)

    return make


# (provider, tolerance, whether it carries the state in one pass)
PROVIDERS = {
    "aer density_matrix": (
        _config("qiskit_aer", "QiskitAerConfig", method="density_matrix"),
        1e-10,
        True,
    ),
    "aer statevector": (
        _config("qiskit_aer", "QiskitAerConfig", method="statevector"),
        1e-10,
        False,
    ),
    "qiskit": (_config("qiskit", "QiskitConfig"), 1e-10, False),
    "pennylane default.qubit": (_config("pennylane", "PennyLaneConfig"), 1e-10, False),
    "pennylane default.mixed": (
        _config("pennylane", "PennyLaneConfig", device_name="default.mixed"),
        1e-10,
        True,
    ),
    "braket_sv": (
        _config("braket", "BraketConfig", local_backend="braket_sv"),
        1e-10,
        False,
    ),
    "qulacs": (_config("qulacs", "QulacsConfig"), 1e-10, False),
    "qsim": (_config("qsimcirq", "QsimConfig"), 1e-4, False),  # single precision
    "tensorcircuit": (_config("tensorcircuit", "TensorCircuitConfig"), 1e-10, False),
}

RESERVOIRS = {
    "gates": RandomHamiltonian.preset("ising_one_step", 3),
    "matrix": RandomHamiltonian.preset("ising", 3),
}


@pytest.mark.parametrize("reservoir", RESERVOIRS)
@pytest.mark.parametrize("name", PROVIDERS)
def test_the_features_match_numpy(name, reservoir):
    make, tolerance, one_pass = PROVIDERS[name]
    block = RESERVOIRS[reservoir].sample(random_state=0)
    spec = assemble([Encoding(in_features=1), block])
    observables = [from_string(t) for t in TEXTS]
    sequences = np.random.default_rng(0).uniform(-1, 1, (2, 4, 1))
    circuit = Circuit(spec, observables, make())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        features, _ = measure_reservoir(circuit, Rolling(), sequences, np.empty(0))
    replays = [w for w in caught if "cannot carry the state" in str(w.message)]
    assert bool(replays) is not one_pass
    expected, _ = measure_reservoir(
        Circuit(spec, observables, NumpyConfig()), Rolling(), sequences, np.empty(0)
    )
    np.testing.assert_allclose(features, expected, atol=tolerance, rtol=0)


def test_a_device_refuses_the_matrix_and_names_the_gate_reservoirs():
    pytest.importorskip("qiskit_ibm_runtime")
    from qiskit_ibm_runtime.fake_provider import FakeFez

    from eigenkit.configs import QiskitRuntimeConfig

    block = RESERVOIRS["matrix"].sample(random_state=0)
    spec = assemble([Encoding(in_features=1), block])
    provider = QiskitRuntimeConfig(backend_instance=FakeFez(), shots=100)
    with pytest.raises(ValueError, match=r"QubitUnitary.*preset\('ising', n, steps=k\)"):
        Circuit(spec, [from_string("Z0")], provider)
