"""Reference arrays and one-qubit matrices shared by the weak-readout tests.

The reference arrays come from an independent implementation and are not in the
repository. They are read from the folder that the environment variable
`EIGENKIT_WEAK_READOUT_REFERENCE_DATA` names, which holds `weak_readout.npz` and
`manifest.json`. Without it, `CASES` is empty, so the tests parametrised over its
cases are not collected, and every other test that reads an array skips. The
unitaries of the Ising instances that the file does not store are computed here from
their stored parameters, as the reference computed them. The matrices are written
from their definitions, with qubit 0 the most significant bit.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from functools import reduce
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.stats import norm

from eigenkit.core.blocks import AngleEncoding, assemble
from eigenkit.core.circuit import Circuit
from eigenkit.reservoir import RandomHamiltonian


DATA_VARIABLE = "EIGENKIT_WEAK_READOUT_REFERENCE_DATA"
_SKIP = (
    f"the weak-readout reference arrays are not in the repository; set {DATA_VARIABLE} "
    "to their folder"
)


def _reference_folder() -> Path | None:
    """The folder of the reference arrays, or `None` if the variable is not set."""
    value = os.environ.get(DATA_VARIABLE)
    if not value:
        return None
    folder = Path(value)
    missing = [
        name
        for name in ("weak_readout.npz", "manifest.json")
        if not (folder / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"{DATA_VARIABLE}={value!r} has no {missing}")
    return folder


class _Missing:
    """Stands for the reference arrays when they are not available: a lookup skips
    the test that makes it."""

    files: tuple = ()

    def __getitem__(self, key):
        pytest.skip(_SKIP)


FIXTURES = _reference_folder()
HAVE_REFERENCE_DATA = FIXTURES is not None
if HAVE_REFERENCE_DATA:
    MANIFEST = json.loads((FIXTURES / "manifest.json").read_text())
    ARRAYS = np.load(FIXTURES / "weak_readout.npz")
else:
    MANIFEST = {"cases": {}}
    ARRAYS = _Missing()
CASES = defaultdict(list, MANIFEST["cases"])
#: Marks a test that takes a case or an array directly, not as a parameter: it skips
#: without the reference arrays.
needs_reference = pytest.mark.skipif(not HAVE_REFERENCE_DATA, reason=_SKIP)

#: The input series of every feature case: the first 50 STM inputs, uniform on
#: [0, 1) from `np.random.default_rng(0)`, the inputs the reference was driven with.
INPUTS = np.random.default_rng(0).random(50)

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1.0, -1.0]).astype(complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
SDG = np.diag([1, -1j])
#: The rotation into each measurement basis: R P R^dag = Z.
TO_Z = {"Z": I2, "X": H, "Y": H @ SDG}

#: A chain of six coupled qubits of FakeMarrakesh, then an ancilla coupled to each
#: of 1, 3 and 5: the readout layout of Franceschetto et al., arXiv:2606.18991. The
#: qubits are the ones Qiskit's transpiler chose for this circuit on the calibration
#: of ibm_marrakesh of 20 October 2026.
LAYOUT = [12, 11, 18, 31, 30, 29, 10, 32, 38]


def reference_array(key: str) -> np.ndarray:
    """The reference array `<group>/<case>/<name>`: stored, or computed from stored
    arrays by the reference's own formula.

    Two kinds are computed, with NumPy and SciPy alone:

    - the unitary `U` of an `ising_unitary` case, `expm(-i tau H)` of its
      `ising_params` case (`test_ising_unitary_is_the_exact_evolution` checks the
      stored ones against the same formula);
    - a noisy copy `noisy_<shots>_<k>` of the `shot_noise` features: Gaussian noise
      of variance `f (1 - f) / shots` drawn from `np.random.default_rng(1000 * seed
      + k)`, as the reference drew it (`noisy_10000_0` in full, the others the first
      100 rows).

    Without the reference arrays, it skips the test that calls it.
    """
    if not HAVE_REFERENCE_DATA:
        pytest.skip(_SKIP)
    if key in ARRAYS.files:
        return ARRAYS[key]
    group, number, name = key.split("/")
    case = next((c for c in CASES[group] if c["key"] == f"{group}/{number}"), None)
    if case is None or name not in case["arrays"]:
        raise KeyError(f"{key} is not a reference array")
    if group == "ising_unitary" and name == "U":
        return ising_evolution(case)
    if group == "shot_noise" and name.startswith("noisy_"):
        shots, k = (int(v) for v in name.split("_")[1:])
        F = reference_array(f"{case['key']}/features")
        rng = np.random.default_rng(1000 * case["seed"] + k)
        noisy = F + rng.normal(size=F.shape) * np.sqrt(
            np.clip(F * (1 - F), 0, None) / shots
        )
        return noisy if name == "noisy_10000_0" else noisy[:100]
    raise KeyError(f"{key} is neither stored nor computed")


def arrays(case: dict) -> dict[str, np.ndarray]:
    """The reference arrays of one case of the manifest (see `reference_array`)."""
    return {name: reference_array(f"{case['key']}/{name}") for name in case["arrays"]}


def stored(case: dict) -> bool:
    """Whether the file stores every array of `case`."""
    return all(f"{case['key']}/{name}" in ARRAYS.files for name in case["arrays"])


def ising_hamiltonian(n: int, J: np.ndarray, edges: np.ndarray, h: float) -> np.ndarray:
    """The sum of `J[k] Z_i Z_j` over the edges, plus `h` times every `X_q`."""
    Hm = sum(Jij * on(Z, i, n) @ on(Z, j, n) for (i, j), Jij in zip(edges, J))
    return Hm + h * sum(on(X, q, n) for q in range(n))


def ising_evolution(case: dict) -> np.ndarray:
    """`expm(-i tau H)` of an `ising_unitary` case, from its stored parameters."""
    p = arrays(
        find("ising_params", n=case["n"], seed=case["seed"], couplings=case["couplings"])
    )
    Hm = ising_hamiltonian(case["n"], p["J"], p["edges"], float(p["h"]))
    return expm(-1j * case["tau"] * Hm)


def find(group: str, **meta) -> dict:
    """The one case of `group` whose metadata has the values `meta`. Without the
    reference arrays, it skips the test that calls it."""
    if not HAVE_REFERENCE_DATA:
        pytest.skip(_SKIP)
    hits = [c for c in CASES[group] if all(c.get(k) == v for k, v in meta.items())]
    assert len(hits) == 1, (group, meta, len(hits))
    return hits[0]


def kron(*mats) -> np.ndarray:
    return reduce(np.kron, mats, np.eye(1, dtype=complex))


def on(op: np.ndarray, q: int, n: int) -> np.ndarray:
    """`op` on qubit `q` of `n`."""
    return kron(*[op if k == q else I2 for k in range(n)])


def ry(phi: float) -> np.ndarray:
    c, s = np.cos(phi / 2), np.sin(phi / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rx(phi: float) -> np.ndarray:
    c, s = np.cos(phi / 2), np.sin(phi / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def meter(theta: float) -> tuple[np.ndarray, np.ndarray]:
    """The Kraus operators of the weak meter: A0 = diag(1, cos(theta/2)),
    A1 = diag(0, sin(theta/2))."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.diag([1, c]).astype(complex), np.diag([0, s]).astype(complex)


def chain_reservoir(steps: int = 3) -> Circuit:
    """The six-qubit chain of the hardware tests: the population encoding, then
    first-order Trotter steps of the hierarchical Ising law, seed 12."""
    family = RandomHamiltonian(
        {"ZZ": (-0.5, 0.5), "X": 0.1},
        3.0,
        6,
        steps,
        order=1,
        coupling=[(i, i + 1) for i in range(5)],
        scale=norm(0.75, 0.1),
    )
    blocks = [AngleEncoding(1, "RY", angle="population"), family.sample(random_state=12)]
    return Circuit(assemble(blocks), None, "numpy")
