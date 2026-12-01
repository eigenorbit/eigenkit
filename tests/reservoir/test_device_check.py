"""Tests for device_check: the gate check and the cost columns."""

from __future__ import annotations

import pytest

from eigenkit.core.blocks import assemble
from eigenkit.core.circuit import Circuit
from eigenkit.core.ir import CircuitSpec, Gate
from eigenkit.reservoir import Haar, RandomGates, device_check


pd = pytest.importorskip("pandas")


@pytest.fixture(scope="module")
def fakes():
    pytest.importorskip("qiskit_ibm_runtime")
    pytest.importorskip("iqm.qiskit_iqm")
    from iqm.qiskit_iqm.fake_backends.fake_garnet import IQMFakeGarnet
    from qiskit_ibm_runtime.fake_provider import FakeFez

    from eigenkit.core.backends.iqm_backend import IQMConfig
    from eigenkit.core.backends.qiskit_runtime_backend import QiskitRuntimeConfig

    return [
        QiskitRuntimeConfig(backend_instance=FakeFez()),
        IQMConfig(backend_instance=IQMFakeGarnet()),
    ]


def test_native_family_passes_everywhere_and_fakes_report_routing(fakes):
    block = RandomGates.preset("G3", n_qubits=3, n_gates=12).sample(random_state=0)
    table = device_check([block], ["numpy", *fakes])
    logical = device_check([block], ["numpy"]).loc[0, "two_qubit_gates"]
    assert list(table.columns) == [
        "provider",
        "gates",
        "qubits",
        "two_qubit_gates",
        "depth",
        "estimated_success",
    ]
    assert list(table["gates"]) == ["pass"] * 3
    assert table.loc[0, "provider"] == "numpy"
    assert table.loc[1, "provider"] == "fake_fez"
    assert table.loc[2, "provider"] == "IQMFakeGarnetBackend"
    assert pd.isna(table.loc[0, "estimated_success"])
    for _, row in table.iloc[1:].iterrows():
        assert row["two_qubit_gates"] >= logical
        assert row["qubits"] == 3
    assert table.loc[1:, "estimated_success"].between(0, 1, inclusive="neither").all()


def test_haar_instance_is_missing_on_fakes_and_passes_on_numpy(fakes):
    spec = assemble([Haar(2).sample(random_state=0)])
    table = device_check(spec, ["numpy", *fakes])
    assert list(table["gates"]) == [
        "pass",
        "missing: QubitUnitary",
        "missing: QubitUnitary",
    ]
    assert table.loc[1:, ["qubits", "two_qubit_gates", "depth"]].isna().all().all()
    assert table["estimated_success"].isna().all()


def test_every_problem_is_listed_once_without_raising(fakes):
    gates = (
        Gate("QubitUnitary", (0, 1)),
        Gate("CPHASE", (0, 1)),
        Gate("AmplitudeEncoding", (0, 1), adjoint=True),
    )
    spec = CircuitSpec(n_qubits=2, n_weights=0, n_inputs=0, gates=gates)
    row = device_check(spec, fakes[:1]).iloc[0]
    assert row["gates"] == "missing: AmplitudeEncoding, CPHASE, QubitUnitary"


def test_unsupported_adjoint_of_a_supported_gate_is_listed():
    pytest.importorskip("qiskit")
    gates = (Gate("AmplitudeEncoding", (0, 1), adjoint=True),)
    spec = CircuitSpec(n_qubits=2, n_weights=0, n_inputs=0, gates=gates)
    row = device_check(spec, ["qiskit"]).iloc[0]
    assert row["gates"] == "missing: AmplitudeEncoding (adjoint)"


def test_circuit_wider_than_the_device_gives_a_row():
    pytest.importorskip("iqm.qiskit_iqm")
    from iqm.qiskit_iqm import IQMFakeAdonis

    from eigenkit.core.backends.iqm_backend import IQMConfig

    block = RandomGates.preset("G3", n_qubits=6, n_gates=12).sample(random_state=0)
    table = device_check([block], [IQMConfig(backend_instance=IQMFakeAdonis())])
    assert table.loc[0, "gates"].startswith("cannot compile: ")
    assert table.loc[0, ["qubits", "two_qubit_gates", "depth"]].isna().all()


def test_an_error_other_than_compiling_raises(monkeypatch):
    def broken(self):
        raise RuntimeError("not a compile error")

    monkeypatch.setattr(Circuit, "resources", broken)
    block = RandomGates.preset("G3", n_qubits=3, n_gates=6).sample(random_state=0)
    with pytest.raises(RuntimeError, match="not a compile error"):
        device_check([block], ["numpy"])


def test_two_calls_on_a_fake_device_give_the_same_rows(fakes):
    block = RandomGates.preset("G3", n_qubits=4, n_gates=20).sample(random_state=0)
    first = device_check([block], fakes[:1])
    second = device_check([block], fakes[:1])
    assert first.equals(second)


def test_spec_columns_match_a_hand_count():
    gates = (
        Gate("H", (0,)),
        Gate("CNOT", (0, 1)),
        Gate("CNOT", (1, 2)),
        Gate("X", (0,)),
        *assemble([Haar(3).sample(random_state=0)]).gates,
    )
    spec = CircuitSpec(n_qubits=3, n_weights=0, n_inputs=0, gates=gates)
    row = device_check(spec, ["numpy"]).iloc[0]
    assert (row["qubits"], row["two_qubit_gates"], row["depth"]) == (3, 3, 4)


def test_provider_whose_compile_raises_not_implemented_reads_cannot_compile():
    pytest.importorskip("qiskit")
    from eigenkit.core.backends.qiskit_backend import QiskitConfig

    spec = assemble([RandomGates.preset("G3", n_qubits=3, n_gates=6).sample(0)])
    row = device_check(spec, [QiskitConfig(shots=100)]).iloc[0]
    assert row["gates"].startswith("cannot compile: ")
    assert row[["qubits", "two_qubit_gates", "depth"]].isna().all()
