"""Live tests of the exact simulator methods on SV1 and DM1 through EigenOrbit Router.

The same checks as `TestSimulatorExact` in `tests/core/test_braket_live.py`, with
router jobs instead of tasks on the account's own AWS credentials: `shots=0` on
SV1 and DM1 is exact, so `probabilities()` and `zero_state_probability()` match
the numpy statevector reference to double precision. The router picks the Braket
result type that reads them on its side.

They create real router jobs, billed to the EigenOrbit balance of the API key, so
they are gated twice: every test is marked `qpu`, which the root `conftest.py`
skips unless `-m` names `qpu`, and the module skips unless `EIGENKIT_ROUTER_LIVE=1`.

Cost: one router job per test, 4 jobs, one after the other. A job on SV1 or DM1
holds $0.09 of the balance while it runs and is charged the billed device time, at
least 3 seconds: $0.0045 for these short jobs. The module costs about $0.02.

Environment: `EIGENKIT_ROUTER_LIVE=1`, `EIGENORBIT_ROUTER_API_KEY` (an API key whose
account has accepted the router terms and has funds), and optionally
`EIGENORBIT_ROUTER_URL`.
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pytest


pytest.importorskip("eigenorbit_router_client")

from eigenorbit_router_client import RouterConfig  # noqa: E402

from eigenkit.core.backends.numpy_backend import NumpySimulator  # noqa: E402
from eigenkit.core.ir import (  # noqa: E402
    CircuitSpec,
    Gate,
    InputRef,
    WeightRef,
)
from eigenkit.core.observables import all_z  # noqa: E402
from eigenkit.core.provider import CostWarning  # noqa: E402


_LIVE_VARIABLE = "EIGENKIT_ROUTER_LIVE"

pytestmark = pytest.mark.skipif(
    os.environ.get(_LIVE_VARIABLE) != "1",
    reason=(
        "live router test: submits 4 billed router jobs on braket/sv1 and "
        f"braket/dm1, about $0.02. Set {_LIVE_VARIABLE}=1 and run with -m qpu."
    ),
)

_EXACT_ATOL = 1e-9

# Three qubits with qubit 1 idle, so every decode has to report a qubit no gate
# touches. The circuit is parametric, so the bound inputs travel too.
_SPEC = CircuitSpec(
    n_qubits=3,
    n_weights=2,
    n_inputs=1,
    gates=(
        Gate("RY", (0,), (WeightRef(0),)),
        Gate("CNOT", (0, 2)),
        Gate("RX", (2,), (WeightRef(1),)),
        Gate("RY", (2,), (InputRef(0),)),
    ),
)
_WEIGHTS = np.array([0.7, 1.3])
_INPUTS = np.array([0.4])

_SIMULATORS = pytest.mark.parametrize("device", ["braket/sv1", "braket/dm1"])


@pytest.fixture
def compiled():
    """Compile `_SPEC` for a device, with the API key from the environment."""
    if not os.environ.get("EIGENORBIT_ROUTER_API_KEY", "").strip():
        pytest.skip("set EIGENORBIT_ROUTER_API_KEY to an EigenOrbit API key")

    def build(device: str):
        config = RouterConfig(device=device, shots=0, poll_timeout_seconds=600)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", CostWarning)
            return config.make_backend().compile(_SPEC, all_z(_SPEC.n_qubits))

    return build


def _reference():
    reference = NumpySimulator().compile(_SPEC, all_z(_SPEC.n_qubits))
    return (
        reference.probabilities(_WEIGHTS, _INPUTS),
        reference.zero_state_probability(_WEIGHTS, _INPUTS),
    )


class TestSimulatorExactThroughTheRouter:
    """shots=0 on SV1 and DM1 through the router. One job per test."""

    @pytest.mark.qpu
    @_SIMULATORS
    def test_probabilities_match_the_statevector(self, compiled, device):
        expected, _ = _reference()
        probs = compiled(device).probabilities(_WEIGHTS, _INPUTS)
        assert probs.dtype == np.float64
        assert probs.shape == (2**_SPEC.n_qubits,)
        np.testing.assert_allclose(probs, expected, atol=_EXACT_ATOL, rtol=0)

    @pytest.mark.qpu
    @_SIMULATORS
    def test_zero_state_probability_matches_the_statevector(self, compiled, device):
        _, expected = _reference()
        value = compiled(device).zero_state_probability(_WEIGHTS, _INPUTS)
        assert type(value) is float
        assert value == pytest.approx(expected, abs=_EXACT_ATOL)
