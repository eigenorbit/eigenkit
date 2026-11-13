"""The unsupported-gate error: which provider it names and which it suggests.

These tests need no SDK, so they run on a core install. Each one works on a
registry reduced to the providers it registers itself, so the expected message
does not depend on which extras are installed.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import numpy as np
import pytest

from eigenkit.core import provider as provider_module
from eigenkit.core.circuit import Circuit
from eigenkit.core.ir import CircuitSpec, Gate
from eigenkit.core.observables import all_z
from eigenkit.core.provider import (
    Capabilities,
    register,
    register_lazy,
    validate_circuit,
)


class _FakeProvider:
    gradient_method = "none"

    def __init__(self, name: str, gates: set[str], max_qubits: int | None = None):
        self.name = name
        self._capabilities = Capabilities(
            supported_gates=frozenset(gates),
            supports_batching=False,
            supports_shots=False,
            max_qubits=max_qubits,
        )

    @property
    def capabilities(self) -> Capabilities:
        return self._capabilities

    def compile(self, circuit, observables):
        raise AssertionError("an unsupported circuit must not reach compile()")


class _BrokenCapabilities(_FakeProvider):
    @property
    def capabilities(self) -> Capabilities:
        raise RuntimeError("capabilities unavailable")


def _never_load():
    raise AssertionError("a lazy provider was loaded to word an error message")


@pytest.fixture(autouse=True)
def empty_registry(monkeypatch):
    """Run each test on an empty registry and restore the real one afterwards."""
    monkeypatch.setattr(provider_module, "_REGISTRY", {})
    monkeypatch.setattr(provider_module, "_LAZY", {})


SPEC = CircuitSpec(
    n_qubits=2,
    n_weights=0,
    n_inputs=0,
    gates=(Gate("H", (0,)), Gate("CNOT", (0, 1)), Gate("SWAP", (0, 1))),
)
H_ONLY = _FakeProvider("h-only", {"H"})
BASE = "gates ['CNOT', 'SWAP'] not supported by provider 'h-only' (supported: ['H'])"


def _message(spec=SPEC, provider=H_ONLY) -> str:
    with pytest.raises(ValueError) as excinfo:
        Circuit(spec, all_z(spec.n_qubits), provider, "numpy")
    return str(excinfo.value)


class TestSuggestions:
    def test_the_whole_message_is_fixed(self):
        """One exact comparison, so any change to the wording is a deliberate one."""
        register("full", _FakeProvider("full", {"H", "CNOT", "SWAP"}))
        register_lazy("sleeping", _never_load)
        assert (
            _message() == BASE + ". Loaded providers that declare these gates: ['full']."
        )

    def test_a_provider_must_declare_every_rejected_gate(self):
        register("only-cnot", _FakeProvider("only-cnot", {"CNOT"}))
        register("only-swap", _FakeProvider("only-swap", {"SWAP"}))
        register("both", _FakeProvider("both", {"CNOT", "SWAP"}))
        assert "declare these gates: ['both']." in _message()

    def test_names_are_sorted_whatever_the_registration_order(self):
        for name in ("zeta", "alpha", "mid"):
            register(name, _FakeProvider(name, {"CNOT", "SWAP"}))
        assert "declare these gates: ['alpha', 'mid', 'zeta']." in _message()

    def test_no_known_alternative(self):
        register("only-cnot", _FakeProvider("only-cnot", {"CNOT"}))
        assert _message() == BASE

    def test_the_selected_provider_is_named_not_its_alias(self):
        """`provider.name` is what the protocol reserves for error messages."""
        register("alias", H_ONLY)
        assert "not supported by provider 'h-only'" in _message(provider="alias")

    def test_the_list_compares_gate_names_only(self):
        """A provider too small for the circuit still declares the gates, so it is listed."""
        register("one-qubit", _FakeProvider("one-qubit", {"CNOT", "SWAP"}, max_qubits=1))
        assert "declare these gates: ['one-qubit']." in _message()


class TestRegistryIsTheSource:
    def test_custom_provider_is_suggested(self):
        register("mine", _FakeProvider("mine", {"H", "CNOT", "SWAP"}))
        assert "declare these gates: ['mine']." in _message()

    def test_overwritten_alias_is_judged_by_its_new_provider(self):
        register("alt", _FakeProvider("alt", {"CNOT", "SWAP"}))
        assert "['alt']" in _message()
        register("alt", _FakeProvider("alt", {"CNOT"}))
        assert _message() == BASE

    def test_a_name_made_lazy_again_is_left_out(self):
        register("alt", _FakeProvider("alt", {"CNOT", "SWAP"}))
        register_lazy("alt", _never_load)
        assert _message() == BASE

    def test_a_provider_whose_capabilities_fail_is_left_out(self):
        """The original error survives a third-party provider that cannot describe itself."""
        register("broken", _BrokenCapabilities("broken", set()))
        assert _message() == BASE


class TestNothingIsLoaded:
    def test_lazy_loaders_are_not_called(self):
        calls = []
        register_lazy("sleeping", lambda: calls.append(1))
        _message()
        assert calls == []
        assert "sleeping" in provider_module._LAZY

    def test_a_real_error_imports_no_sdk(self):
        """In a fresh process with the real registry, raising the error imports no optional
        package, whichever extras are installed."""
        code = textwrap.dedent(
            """
            import sys

            from eigenkit.core.circuit import Circuit
            from eigenkit.core.ir import CircuitSpec, Gate
            from eigenkit.core.observables import all_z
            from eigenkit.core.provider import Capabilities


            class HOnly:
                name = "h-only"
                gradient_method = "none"
                capabilities = Capabilities(frozenset({"H"}), False, False)

                def compile(self, circuit, observables):
                    raise AssertionError


            spec = CircuitSpec(1, 0, 0, (Gate("X", (0,)),))
            # Importing the package probes for `iqm`, which imports that namespace
            # package, so compare with what is loaded before the error.
            before = set(sys.modules)
            try:
                Circuit(spec, all_z(1), HOnly(), "numpy")
            except ValueError as error:
                assert "declare these gates: ['numpy']" in str(error), error
            else:
                raise AssertionError("no error")
            heavy = {"torch", "pennylane", "qiskit", "cirq", "qsimcirq", "braket", "jax",
                     "tensorcircuit", "qulacs", "cudaq", "iqm", "eigenorbit_router_client"}
            loaded = sorted(heavy & {name.split(".")[0] for name in set(sys.modules) - before})
            assert not loaded, loaded
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        assert result.returncode == 0, result.stderr


class TestBackwardsCompatibility:
    def test_two_positional_arguments_still_work(self):
        validate_circuit(SPEC, _FakeProvider("full", {"H", "CNOT", "SWAP"}).capabilities)

    def test_without_a_name_the_message_keeps_its_old_start(self):
        with pytest.raises(ValueError) as excinfo:
            validate_circuit(SPEC, H_ONLY.capabilities)
        assert str(excinfo.value).startswith(
            "gates ['CNOT', 'SWAP'] not supported by provider (supported: ['H'])"
        )

    def test_the_provider_name_is_keyword_only(self):
        with pytest.raises(TypeError):
            validate_circuit(SPEC, H_ONLY.capabilities, "h-only")

    def test_adjoint_and_qubit_errors_name_the_provider_too(self):
        dagger = CircuitSpec(1, 0, 0, (Gate("H", (0,), adjoint=True),))
        capabilities = Capabilities(
            frozenset({"H"}), False, False, supported_adjoint_gates=frozenset()
        )
        with pytest.raises(
            ValueError, match=r"adjoint of gates \['H'\] not supported by "
        ):
            validate_circuit(dagger, capabilities)
        with pytest.raises(ValueError, match="not supported by provider 'p'$"):
            validate_circuit(dagger, capabilities, provider_name="p")

        small = _FakeProvider("small", {"H", "CNOT", "SWAP"}, max_qubits=1)
        with pytest.raises(ValueError, match="2 qubits; provider 'small' supports 1"):
            Circuit(SPEC, all_z(2), small, "numpy")
        with pytest.raises(ValueError, match="2 qubits; provider supports 1"):
            validate_circuit(SPEC, small.capabilities)

    def test_width_errors_name_the_provider_too(self):
        wide = CircuitSpec(2, 0, 0, (Gate("QubitUnitary", (0, 1), data=(np.eye(4),)),))
        capabilities = Capabilities(
            frozenset({"QubitUnitary"}), False, False, max_matrix_qubits=1
        )
        with pytest.raises(
            ValueError, match="QubitUnitary on 2 qubits not supported by provider 'p',"
        ):
            validate_circuit(wide, capabilities, provider_name="p")

    def test_the_list_comes_before_the_hint_of_the_gate(self):
        """A rejected `QubitUnitary` has its own hint; the list of providers precedes it."""
        register("full", _FakeProvider("full", {"QubitUnitary"}))
        spec = CircuitSpec(1, 0, 0, (Gate("QubitUnitary", (0,), data=(np.eye(2),)),))
        message = _message(spec)
        assert (
            "(supported: ['H']). Loaded providers that declare these gates: ['full']. "
            "An exact RandomHamiltonian" in message
        )
