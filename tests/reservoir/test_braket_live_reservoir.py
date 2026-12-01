"""Live Braket tests of reservoirs and the weak readout on the managed simulators.

The local Braket simulators run the same programs, and the rest of the suite checks
them against NumPy. These tests send the programs to SV1 and DM1, which validate
them on the service side: the `unitary` pragma of an exact reservoir, the
`amplitude_damping` noise of a channel and of the reset of the ancillas on DM1,
the free parameters of the inputs, and the exact expectation values that a
reservoir reads.

They create real quantum tasks, billed to the AWS account, so they are gated twice,
like `tests/core/test_braket_live.py`: every test is marked `qpu`, which the root
`conftest.py` skips unless `-m` names `qpu`, and the module skips unless
`EIGENKIT_BRAKET_LIVE=1`.

Cost: a reservoir is replayed step by step, one task per step and measurement
basis. The module creates 21 tasks. SV1 and DM1 bill $0.075 per minute with a
3-second minimum per task, about $0.004 per task here, so the module costs about
$0.08. The tasks run one after the other; the module takes a few minutes.

Environment: `EIGENKIT_BRAKET_LIVE=1`, `EIGENKIT_BRAKET_LIVE_S3_BUCKET` (an
existing results bucket in the simulator region), and optionally
`EIGENKIT_BRAKET_LIVE_SIM_REGION` (default `us-east-1`) and
`EIGENKIT_BRAKET_LIVE_S3_PREFIX` (default `kit-live-tests`). AWS credentials come
from the standard boto3 chain.
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pytest


pytest.importorskip("braket")

from eigenkit import AngleEncoding, Circuit  # noqa: E402
from eigenkit.core.backends.braket_backend import BraketConfig  # noqa: E402
from eigenkit.core.blocks import KrausChannel  # noqa: E402
from eigenkit.core.channels import amplitude_damping  # noqa: E402
from eigenkit.core.provider import CostWarning  # noqa: E402
from eigenkit.reservoir import (  # noqa: E402
    RandomHamiltonian,
    Rolling,
    WeakReadout,
    measure_reservoir,
)


_LIVE_VARIABLE = "EIGENKIT_BRAKET_LIVE"

pytestmark = pytest.mark.skipif(
    os.environ.get(_LIVE_VARIABLE) != "1",
    reason=(
        "live Braket test: creates 21 billed AWS tasks on SV1 and DM1, about $0.08. "
        f"Set {_LIVE_VARIABLE}=1 and run with -m qpu."
    ),
)

_SV1_ARN = "arn:aws:braket:::device/quantum-simulator/amazon/sv1"
_DM1_ARN = "arn:aws:braket:::device/quantum-simulator/amazon/dm1"
_EXACT_ATOL = 1e-9
_STEPS = np.array([0.2, 0.7, 0.4])
_INPUTS = _STEPS[None, :, None]


@pytest.fixture
def simulator(monkeypatch):
    """A config for a managed simulator, pinned to its region, with a results bucket."""
    bucket = os.environ.get("EIGENKIT_BRAKET_LIVE_S3_BUCKET")
    if not bucket:
        pytest.skip(
            "set EIGENKIT_BRAKET_LIVE_S3_BUCKET to an existing results bucket in the "
            "simulator region; without one the SDK would create its default bucket"
        )
    monkeypatch.setenv(
        "AWS_DEFAULT_REGION",
        os.environ.get("EIGENKIT_BRAKET_LIVE_SIM_REGION", "us-east-1"),
    )

    def build(arn: str, shots: int = 0) -> BraketConfig:
        return BraketConfig(
            device_arn=arn,
            shots=shots,
            s3_bucket=bucket,
            s3_prefix=os.environ.get("EIGENKIT_BRAKET_LIVE_S3_PREFIX", "kit-live-tests"),
            poll_timeout_seconds=600,
        )

    return build


def _blocks(exact: bool, channel: bool = False) -> list:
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
    blocks = [AngleEncoding(1, "RY", angle="population"), family.sample(random_state=1)]
    if channel:
        blocks.append(KrausChannel(amplitude_damping(0.2), (1,)))
    return blocks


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


class TestReservoirsOnTheManagedSimulators:
    """Exact (shots=0) features on SV1 and DM1 equal NumPy's."""

    @pytest.mark.qpu
    def test_an_exact_reservoir_runs_its_unitary_on_sv1(self, simulator):
        """The exact Ising evolution is one `unitary` pragma. 3 tasks."""
        blocks = _blocks(exact=True)
        got = _features(blocks, simulator(_SV1_ARN))
        np.testing.assert_allclose(got, _features(blocks, "numpy"), atol=_EXACT_ATOL)

    @pytest.mark.qpu
    def test_a_channel_runs_as_amplitude_damping_on_dm1(self, simulator):
        """A Trotter reservoir with a one-qubit amplitude damping channel, sent as
        Braket's `amplitude_damping`. 3 tasks."""
        blocks = _blocks(exact=False, channel=True)
        got = _features(blocks, simulator(_DM1_ARN))
        np.testing.assert_allclose(got, _features(blocks, "numpy"), atol=_EXACT_ATOL)


class TestWeakReadoutOnTheManagedSimulators:
    """The ancilla route of a weak readout, replayed step by step."""

    @pytest.mark.qpu
    def test_with_fresh_ancillas_on_sv1(self, simulator):
        """SV1 runs no Reset and no channel: each step's ancillas are fresh qubits.
        The tilted reset in two bases, against NumPy's Kraus route. 6 tasks."""
        readout = WeakReadout(1.2, np.pi / 2, measurement_bases=("Z", "X"))
        blocks = _blocks(exact=False)
        got = _features(blocks, simulator(_SV1_ARN), readout)
        np.testing.assert_allclose(
            got, _features(blocks, "numpy", readout), atol=_EXACT_ATOL
        )

    @pytest.mark.qpu
    def test_with_ancillas_reset_by_a_channel_on_dm1(self, simulator):
        """DM1 runs a channel but no Reset: the ancillas are reset between the steps
        by `amplitude_damping(1)`; the input qubit is read directly. 6 tasks."""
        readout = WeakReadout(
            1.2, np.pi / 2, axis="x", measurement_bases=("Z", "Y"), direct_qubits=(0,)
        )
        blocks = _blocks(exact=False)
        got = _features(blocks, simulator(_DM1_ARN), readout)
        np.testing.assert_allclose(
            got, _features(blocks, "numpy", readout), atol=_EXACT_ATOL
        )

    @pytest.mark.qpu
    def test_with_shots_on_sv1(self, simulator):
        """With 2,000 shots the click rates are estimated from counts; each lies
        within 5 standard errors of the exact rate. 3 tasks."""
        readout = WeakReadout(1.2, np.pi, measurement_bases=("Z",))
        blocks = _blocks(exact=False)
        got = _features(blocks, simulator(_SV1_ARN, shots=2000), readout)
        exact = _features(blocks, "numpy", readout)
        sigma = np.sqrt(np.clip(exact * (1 - exact), 1e-4, None) / 2000)
        assert np.all(np.abs(got - exact) <= 5 * sigma)
