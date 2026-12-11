"""`copy.deepcopy` of a circuit, and of a model holding one, works with every provider.

A provider handle can hold objects that cannot be copied, such as the open HTTP
client of a remote provider. The circuit then shares that handle with its copy
instead of failing; everything else, the weights of a model included, is still
copied.
"""

from __future__ import annotations

import copy
import threading

import numpy as np
import pytest
import torch
from torch import nn

import eigenkit
from eigenkit.configs import NumpyConfig


_NumpyBackend = type(NumpyConfig().make_backend())


class _LockedBackend(_NumpyBackend):
    """The reference simulator, with compiled circuits that hold a lock."""

    def compile(self, spec, observables):
        compiled = super().compile(spec, observables)
        compiled._http = threading.RLock()
        return compiled


def _circuit(provider):
    return eigenkit.Circuit(
        [eigenkit.Encoding(in_features=2), eigenkit.Variational(depth=1)],
        eigenkit.all_z(2),
        provider=provider,
    )


_WEIGHTS = np.linspace(0.1, 0.9, 2)
_INPUTS = np.array([0.3, 0.7])


def test_the_stand_in_handle_cannot_be_copied():
    with pytest.raises(TypeError):
        copy.deepcopy(_circuit(_LockedBackend()).compiled)


def test_a_copyable_handle_is_still_copied():
    circuit = _circuit("numpy")

    twin = copy.deepcopy(circuit)

    assert twin.compiled is not circuit.compiled
    assert twin.provider is not circuit.provider
    np.testing.assert_array_equal(twin(_WEIGHTS, _INPUTS), circuit(_WEIGHTS, _INPUTS))


def test_a_handle_that_cannot_be_copied_is_shared():
    circuit = _circuit(_LockedBackend())

    twin = copy.deepcopy(circuit)

    assert twin.compiled is circuit.compiled
    assert twin.observables == circuit.observables
    assert twin.observables is not circuit.observables
    np.testing.assert_array_equal(twin(_WEIGHTS, _INPUTS), circuit(_WEIGHTS, _INPUTS))


def test_another_attribute_that_cannot_be_copied_still_raises():
    circuit = _circuit("numpy")
    circuit.extra = threading.RLock()

    with pytest.raises(TypeError):
        copy.deepcopy(circuit)


def test_a_model_copy_has_its_own_weights():
    model = nn.Sequential(
        eigenkit.Basic(n_qubits=2, depth=1, provider=_LockedBackend()), nn.Linear(2, 1)
    )
    x = torch.rand(3, 2, dtype=torch.float64)
    before = model.double()(x).detach()

    twin = copy.deepcopy(model)
    with torch.no_grad():
        for parameter in twin.parameters():
            parameter.add_(1.0)

    assert twin[0].circuit._inner.compiled is model[0].circuit._inner.compiled
    torch.testing.assert_close(model(x).detach(), before)
    assert not torch.allclose(twin(x).detach(), before)


def test_references_inside_one_deepcopy_stay_shared():
    circuit = _circuit(_LockedBackend())
    tree = {"first": circuit, "again": circuit, "observables": circuit.observables}

    twin = copy.deepcopy(tree)

    assert twin["again"] is twin["first"]
    assert twin["observables"] is twin["first"].observables


def test_many_circuits_in_one_deepcopy_all_come_out_whole():
    # `deepcopy` keeps temporaries alive through a list stored in the memo under
    # the memo's own id. Merged under the wrong id, that list was later handed
    # out as the copy of an unrelated object, once Python reused the id.
    circuits = [_circuit(_LockedBackend()) for _ in range(40)]

    twins = copy.deepcopy(circuits)

    want = circuits[0](_WEIGHTS, _INPUTS)
    for twin in twins:
        assert isinstance(twin, eigenkit.core.circuit.Circuit)
        np.testing.assert_array_equal(twin(_WEIGHTS, _INPUTS), want)
