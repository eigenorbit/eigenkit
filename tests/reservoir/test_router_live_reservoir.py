"""Live tests of reservoirs and the weak readout on SV1 and DM1 through EigenOrbit
Router.

The rest of the suite checks the reservoirs on local simulators against NumPy.
These tests send them as router jobs to the Amazon Braket simulators SV1 and DM1,
which validate and run them on the service side: the `unitary` of an exact
reservoir, the free parameters of the inputs, the fresh ancillas of a weak readout,
and the exact expectation values and the samples that a reservoir reads.

The router client declares no `Reset` and no `Channel` on either device, so a weak
readout writes each step's ancillas on fresh qubits on both, and a reservoir with a
Kraus channel cannot go through the router.

They create real router jobs, billed to the EigenOrbit balance of the API key, so
they are gated twice, like `tests/core/test_braket_live.py`: every test is marked
`qpu`, which the root `conftest.py` skips unless `-m` names `qpu`, and the module
skips unless `EIGENKIT_ROUTER_LIVE=1`.

Cost: a reservoir is replayed step by step, one router job per step and
measurement basis. The module submits 18 jobs, one after the other. A job on SV1 or
DM1 holds $0.09 of the balance while it runs and is charged the billed device time,
at least 3 seconds: $0.0045 for these short jobs. The module costs about $0.08 and
needs at least $0.09 of available balance; it takes a few minutes.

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

from eigenkit import AngleEncoding, Circuit  # noqa: E402
from eigenkit.core.provider import CostWarning  # noqa: E402
from eigenkit.reservoir import (  # noqa: E402
    RandomHamiltonian,
    Rolling,
    WeakReadout,
    measure_reservoir,
)


_LIVE_VARIABLE = "EIGENKIT_ROUTER_LIVE"

pytestmark = pytest.mark.skipif(
    os.environ.get(_LIVE_VARIABLE) != "1",
    reason=(
        "live router test: submits 18 billed router jobs on braket/sv1 and "
        f"braket/dm1, about $0.08. Set {_LIVE_VARIABLE}=1 and run with -m qpu."
    ),
)

_EXACT_ATOL = 1e-9
_STEPS = np.array([0.2, 0.7, 0.4])
_INPUTS = _STEPS[None, :, None]


@pytest.fixture
def router():
    """A router config for a device, with the API key from the environment."""
    if not os.environ.get("EIGENORBIT_ROUTER_API_KEY", "").strip():
        pytest.skip("set EIGENORBIT_ROUTER_API_KEY to an EigenOrbit API key")

    def build(device: str, shots: int = 0) -> RouterConfig:
        return RouterConfig(device=device, shots=shots, poll_timeout_seconds=600)

    return build


def _blocks(exact: bool) -> list:
    if exact:
        family = RandomHamiltonian({"ZZ": (-0.5, 0.5), "X": 0.1}, time=3.0, n_qubits=3)
    else:
        family = RandomHamiltonian(
            {"ZZ": (-0.5, 0.5), "X": 0.1},
            time=3.0,
            n_qubits=3,
            steps=2,
            order=1,
            coupling=[(0, 1), (1, 2)],
        )
    return [AngleEncoding(1, "RY", angle="population"), family.sample(random_state=1)]


def _features(blocks: list, provider, readout=None) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CostWarning)
        features, _ = measure_reservoir(
            Circuit(blocks, provider=provider),
            Rolling(input_reset=True),
            _INPUTS,
            np.zeros(0),
            features=readout,
        )
    return features[0]


class TestReservoirsThroughTheRouter:
    """Exact (shots=0) features through the router equal NumPy's."""

    @pytest.mark.qpu
    def test_an_exact_reservoir_runs_its_unitary_on_sv1(self, router):
        """The exact Ising evolution is one `QubitUnitary`. 3 jobs."""
        blocks = _blocks(exact=True)
        got = _features(blocks, router("braket/sv1"))
        np.testing.assert_allclose(got, _features(blocks, "numpy"), atol=_EXACT_ATOL)


class TestWeakReadoutThroughTheRouter:
    """The ancilla route of a weak readout, replayed step by step on fresh qubits."""

    @pytest.mark.qpu
    def test_with_fresh_ancillas_on_sv1(self, router):
        """The tilted reset in two bases, against NumPy's Kraus route. 6 jobs."""
        readout = WeakReadout(1.2, np.pi / 2, measurement_bases=("Z", "X"))
        blocks = _blocks(exact=False)
        got = _features(blocks, router("braket/sv1"), readout)
        np.testing.assert_allclose(
            got, _features(blocks, "numpy", readout), atol=_EXACT_ATOL
        )

    @pytest.mark.qpu
    def test_with_fresh_ancillas_on_dm1(self, router):
        """The tilt about x in two bases, the input qubit read directly. 6 jobs."""
        readout = WeakReadout(
            1.2, np.pi / 2, axis="x", measurement_bases=("Z", "Y"), direct_qubits=(0,)
        )
        blocks = _blocks(exact=False)
        got = _features(blocks, router("braket/dm1"), readout)
        np.testing.assert_allclose(
            got, _features(blocks, "numpy", readout), atol=_EXACT_ATOL
        )

    @pytest.mark.qpu
    def test_with_shots_on_sv1(self, router):
        """With 2,000 shots the click rates are estimated from counts; each lies
        within 5 standard errors of the exact rate. 3 jobs."""
        readout = WeakReadout(1.2, np.pi, measurement_bases=("Z",))
        blocks = _blocks(exact=False)
        got = _features(blocks, router("braket/sv1", shots=2000), readout)
        exact = _features(blocks, "numpy", readout)
        sigma = np.sqrt(np.clip(exact * (1 - exact), 1e-4, None) / 2000)
        assert np.all(np.abs(got - exact) <= 5 * sigma)
