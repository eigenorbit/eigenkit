r"""Quantum reservoir computing (QRC) estimators, compatible with scikit-learn.

A reservoir is a circuit with fixed random weights. The estimators draw the weights
once from `random_state`, run the circuit over the input sequences with
[`measure_reservoir()`][eigenkit.reservoir.measure_reservoir], and train only the
readout on the features: a ridge regression for the regressor, or any scikit-learn
regressor given as `readout`, and a logistic regression for the classifier.

`X` has shape `(n_sequences, n_timesteps, n_features)`, and `y` has shape
`(n_sequences, n_timesteps)`, one target per timestep. `washout` leaves the first
timesteps out of the fit and of `score`.

By default the reservoir is the input-reset reservoir of Fujii and Nakajima
(arXiv:1602.08159) over every past input: the qubits that read an input are reset
before each new input, and the hidden qubits, which read none, keep the memory. So
the reservoir block spans more qubits than the encoding; a circuit that writes inputs
on every qubit takes `input_reset=False`.

Example:
    ```python
    from eigenkit import Encoding, QuantumReservoirRegressor
    from eigenkit.reservoir import RandomHamiltonian

    model = QuantumReservoirRegressor(
        blocks=[
            Encoding(in_features=3, rotation="RY"),  # qubits 0 to 2
            RandomHamiltonian.preset("ising", 5).sample(random_state=0),
        ],
        washout=5,
    )
    model.fit(X, y)  # X: (n_sequences, n_timesteps, 3), y: (n_sequences, n_timesteps)
    model.predict(X)
    ```
"""

from __future__ import annotations

import copy
import dataclasses
import numbers
import time
import warnings
from typing import Sequence, Union

import numpy as np
from sklearn.utils.validation import check_is_fitted

from eigenkit._deprecation import deprecated
from eigenkit.core.blocks import assemble
from eigenkit.core.circuit import Circuit, ProviderSpec
from eigenkit.core.observables import all_z
from eigenkit.core.provider import resolve_provider
from eigenkit.reservoir import (
    LeakyCarry,
    LinearReadout,
    ReservoirState,
    Rolling,
    Stateless,
    WeakReadout,
    _modes,
    amplitude_features,
    expectation_features,
    probability_features,
    run_reservoir,
    shot_noise,
)
from eigenkit.reservoir.driver import (
    _carried_state,
    _gives_statevector,
    _kraus_requirements,
    _lacks_statevector,
    _measure,
    _noisy,
    _replay_width,
    _start_gates,
    _warn_replay,
    _weak_policy,
    make_run_record,
    provider_shots,
    with_transpiler_seed,
)
from eigenkit.reservoir.features import normalize_observables
from eigenkit.reservoir.policies import _NOT_PHYSICAL

from ._base import BaseQuantumClassifier, BaseQuantumRegressor
from ._registry import register_estimator
from ._serialization import sklearn_from_state, sklearn_to_array


# A named extractor ("z" / "probabilities" / "amplitudes"), a Pauli/Hamiltonian
# string, a sequence of observable specs (strings / Observable / PauliExpr), or a
# weak readout.
FeaturesSpec = Union[str, Sequence, WeakReadout]

# The named features that read the state; "z" reads the observables `all_z`.
_STATE_FEATURES = {
    "probabilities": probability_features,
    "amplitudes": amplitude_features,
}


def _draw(blocks: list, random_state: int | None) -> list:
    """`blocks` with every family replaced by the block that it draws: the first family
    with `random_state`, family `i` after it with a seed derived from it."""
    drawn, i = [], 0
    for block in blocks:
        if callable(getattr(block, "sample", None)):
            seed = random_state
            if i and random_state is not None:
                seed = int(np.random.SeedSequence((random_state, i)).generate_state(1)[0])
            block = block.sample(random_state=seed)
            i += 1
        drawn.append(block)
    return drawn


def _read_named(name: str):
    """Read the named features from statevectors `(B, 2**n)` or density matrices."""

    def read(states: np.ndarray) -> np.ndarray:
        if states.ndim == 3:  # a density matrix gives the probabilities only
            return np.real(np.diagonal(states, axis1=1, axis2=2)).copy()
        return _STATE_FEATURES[name](states[:, None])[:, 0]

    return read


class _ReservoirMixin:
    """Shared reservoir forward pass for the regressor and classifier.

    Subclasses provide the constructor attributes ``blocks``, ``state_policy``,
    ``window``, ``leak``, ``features``, ``washout``, ``weight_scale``,
    ``input_reset``, ``start_state``, ``virtual_nodes``, ``scale_inputs`` (plus the
    inherited ``provider`` / ``random_state``).
    """

    def _make_policy(self):
        """The policy of `state_policy`; the deprecated values and `leak` warn."""
        if self.virtual_nodes != 1 and self.state_policy not in ("rolling", "carry"):
            raise ValueError(
                f"virtual_nodes other than 1 applies to state_policy='rolling' "
                f"only, got {self.state_policy!r}"
            )
        if self.leak != 1.0 and self.state_policy != "leaky":
            deprecated(
                "leak",
                f"It applies only to state_policy='leaky', which is deprecated too, "
                f"so state_policy={self.state_policy!r} ignores it. {_NOT_PHYSICAL}",
            )
        if self.state_policy == "stateless":
            return Stateless(window=1 if self.window is None else self.window)
        if self.state_policy == "rolling":
            return Rolling(self.window, self.input_reset, self.virtual_nodes)
        if self.state_policy == "carry":
            deprecated(
                "state_policy='carry'",
                "Use state_policy='rolling' with window=None and input_reset=False, "
                "which gives the same features: 'carry' runs as that, whatever "
                "window and input_reset are.",
            )
            return Rolling(None, input_reset=False, virtual_nodes=self.virtual_nodes)
        if self.state_policy == "leaky":
            return LeakyCarry(alpha=self.leak)
        raise ValueError(
            f"state_policy must be 'rolling', 'stateless', 'carry' or 'leaky', "
            f"got {self.state_policy!r}"
        )

    def _build_reservoir(self) -> None:
        """Assemble the circuit and sample the frozen random reservoir weights.

        The families in `blocks` are drawn from `random_state`, and the drawn blocks
        are kept in `_blocks`. The features are the observables of the circuit
        (`all_z` for `"z"`), for `"probabilities"` and `"amplitudes"` the state
        that the run carries, or the click rates of a `WeakReadout`.
        """
        self._blocks = _draw(self.blocks, self.random_state)
        spec = assemble(self._blocks)
        provider = with_transpiler_seed(
            resolve_provider(self.provider), self.random_state
        )
        self._policy = policy = self._make_policy()
        name = self.features if isinstance(self.features, str) else None
        weak = isinstance(self.features, WeakReadout)
        observables = (
            all_z(spec.n_qubits)
            if weak or name == "z" or name in _STATE_FEATURES
            else normalize_observables(self.features)
        )
        self._check_feature_shots()
        if weak:
            _weak_policy(policy)
            self.features.n_features(spec.n_qubits)  # raises for a qubit not read
        self._circuit = circuit = Circuit(spec, observables, provider, "numpy")
        if weak and self.features.route == "kraus":
            _kraus_requirements(circuit, policy)
        shots = provider_shots(provider) is not None
        if _lacks_statevector(None if shots else circuit, policy):
            raise ValueError(
                f"state_policy={self.state_policy!r} needs a statevector, which "
                f"provider {provider.name!r} does not give. Use state_policy='rolling' "
                f"or 'stateless', which run on any provider."
            )
        if name in _STATE_FEATURES:
            self._check_state_features(circuit)
        rng = np.random.default_rng(self.random_state)
        self._weights = rng.standard_normal(spec.n_weights) * self.weight_scale

    def _check_state_features(self, circuit) -> None:
        """Raise if `features` reads a state that the run does not carry."""
        policy, name = self._policy, circuit.provider.name
        if isinstance(policy, Rolling):
            state = _carried_state(circuit, policy)
        elif provider_shots(circuit.provider) is None and _gives_statevector(circuit):
            state = "statevector"
        else:
            state = None
        if state is None:
            raise ValueError(
                f"features={self.features!r} reads the state that the run carries, "
                f"and this run carries none on provider {name!r}. Only a run without "
                f"shots carries one: 'stateless' a statevector, on a provider without "
                f"noise; 'rolling' with window=None a statevector without input reset "
                f"or noise, or with them a density matrix, which 'numpy' and "
                f"QiskitAerConfig(method='density_matrix') give. Use 'z' or Pauli "
                f"strings."
            )
        if state == "density_matrix" and self.features == "amplitudes":
            if policy.input_reset or _noisy(circuit.provider):
                why = (
                    "the input reset or the noise makes the state mixed, and a mixed "
                    "state has no amplitudes. Use input_reset=False on a provider "
                    "without noise"
                )
            else:
                why = (
                    f"provider {name!r} gives a density matrix and no statevector. "
                    f"Use a provider that gives one, such as 'numpy'"
                )
            raise ValueError(
                f"features='amplitudes' needs a statevector, but {why}, or "
                f"'probabilities', 'z' or Pauli strings."
            )

    def _fit_input_range(self, X: np.ndarray) -> None:
        """Store the minimum and span of each input feature, for `scale_inputs`."""
        if self.scale_inputs:
            low = X.min(axis=(0, 1))
            span = X.max(axis=(0, 1)) - low
            self._input_min = low
            self._input_span = np.where(span == 0, 1.0, span)

    def _scaled(self, X: np.ndarray) -> np.ndarray:
        if not self.scale_inputs:
            return X
        return (X - self._input_min) / self._input_span

    def _check_feature_shots(self) -> None:
        """Raise if `feature_shots` is set for features that are not probabilities."""
        shots = self.feature_shots
        if shots is None:
            return
        if (
            not isinstance(shots, numbers.Integral)
            or isinstance(shots, bool)
            or shots < 1
        ):
            raise ValueError(
                f"feature_shots must be None or a positive integer, got {shots!r}"
            )
        if not (
            isinstance(self.features, WeakReadout) or self.features == "probabilities"
        ):
            raise ValueError(
                "feature_shots adds the noise of counts to probabilities: it needs "
                f"features=WeakReadout(...) or 'probabilities', got {self.features!r}"
            )

    def _with_feature_shots(self, feats: np.ndarray, stream: int) -> np.ndarray:
        """`feats` with the noise of `feature_shots`, drawn from stream `stream`."""
        if self.feature_shots is None:
            return feats
        seed = None
        if self.random_state is not None:
            seed = np.random.SeedSequence((int(self.random_state), stream))
        return shot_noise(feats, int(self.feature_shots), np.random.default_rng(seed))

    def _features(
        self, X: np.ndarray, continue_series: bool = False, stream: int = 1
    ) -> np.ndarray:
        """Drive the reservoir over ``X`` and extract features: ``(B, T, d)``.

        With ``continue_series``, ``X`` continues the series that ``fit`` saw. The
        state at the end of the run is left in ``_end_state``. ``stream`` selects the
        noise of ``feature_shots``: 0 for ``fit``, 1 for the other calls. Prediction updates
        ``run_record_`` and ``_end_state`` to describe the latest run; the fitted
        readout and the training continuation state stay unchanged. With
        ``scale_inputs``, the inputs are mapped with the range of ``fit`` first, so
        the history in the state holds scaled inputs.
        """
        # `_circuit` is built by `fit`, so without this check reaching here first
        # would raise `AttributeError: no attribute '_circuit'` -- a traceback
        # into a private name rather than the NotFittedError every scikit-learn
        # estimator raises for this.
        check_is_fitted(self, "_circuit")
        X = self._scaled(X)
        policy, circuit = self._policy, self._circuit
        state = None
        if continue_series:
            state = self._continuation
            saved = state.history if state.history is not None else state.vector
            if saved is None:
                raise ValueError(
                    "continue_series needs the end state of fit; this model was "
                    "saved without it, refit it"
                )
            if len(saved) != len(X):
                raise ValueError(
                    f"continue_series needs the {len(saved)} sequences of fit, "
                    f"got {len(X)}"
                )
            if (
                state.vector is not None
                and isinstance(policy, Rolling)
                and not isinstance(self.features, WeakReadout)
            ):
                kind = "statevector" if state.vector.ndim == 2 else "density_matrix"
                if _carried_state(circuit, policy) != kind:  # another provider
                    raise ValueError(
                        f"continue_series starts from the {kind.replace('_', ' ')} "
                        f"that fit carried, and provider {circuit.provider.name!r} "
                        f"does not carry one for this model. Refit on this provider "
                        f"to continue the series."
                    )
        if isinstance(self.features, WeakReadout):
            feats, self.run_record_, self._end_state = _measure(
                circuit,
                policy,
                X,
                self._weights,
                state,
                start_state=self.start_state,
                features=self.features,
            )
            return self._with_feature_shots(feats, stream)
        state_features = isinstance(self.features, str) and (
            self.features in _STATE_FEATURES
        )
        if isinstance(policy, LeakyCarry) or (
            isinstance(policy, Stateless)
            and provider_shots(circuit.provider) is None
            and _gives_statevector(circuit)
        ):
            start = time.perf_counter()
            traj = run_reservoir(
                circuit, policy, X, self._weights, state, start_state=self.start_state
            )
            if state_features:
                feats = _STATE_FEATURES[self.features](traj)
            else:  # all_z for "z"
                feats = expectation_features(traj, circuit.observables)
            feats = self._with_feature_shots(feats, stream)
            self.run_record_ = make_run_record(
                circuit.provider, X.shape[0] * X.shape[1], (), time.perf_counter() - start
            )
            if isinstance(policy, Stateless):
                full = X if state is None else np.concatenate([state.history, X], 1)
                self._end_state = ReservoirState(
                    history=full[:, max(0, full.shape[1] - policy.window + 1) :].copy()
                )
            else:
                self._end_state = policy.advance(
                    X[:, -1], traj[:, -1].copy(), policy.initial(len(X))
                )
            return feats
        feats, self.run_record_, self._end_state = _measure(
            circuit,
            policy,
            X,
            self._weights,
            state,
            start_state=self.start_state,
            read=_read_named(self.features) if state_features else None,
        )
        return self._with_feature_shots(feats, stream)

    def _collect_shared_state(self) -> dict:
        """Return the state that both estimators save besides their readout."""
        start = self.start_state
        state = {"start_state": start if isinstance(start, str) else np.asarray(start)}
        saved = self._continuation
        if saved.history is not None:
            state["continuation_history"] = saved.history
        elif saved.vector is not None:
            state["continuation_vector"] = saved.vector
        if self.scale_inputs:
            state["input_min"] = self._input_min
            state["input_span"] = self._input_span
        return state

    def _restore_shared_state(self, state: dict) -> None:
        r"""Restore what `_collect_shared_state` saved.

        A bundle without `start_state` was trained from \(|0 \cdots 0\rangle\).
        """
        self.start_state = state.get("start_state", "zero")
        self._continuation = ReservoirState(
            vector=state.get("continuation_vector"),
            history=state.get("continuation_history"),
        )
        if self.scale_inputs:
            self._input_min = np.asarray(state["input_min"], dtype=np.float64)
            self._input_span = np.asarray(state["input_span"], dtype=np.float64)

    @staticmethod
    def _check_X(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 3:
            raise ValueError(
                f"X must be 3-D (n_sequences, n_timesteps, n_features), got ndim={X.ndim}"
            )
        return X

    def _check_washout(self, n_timesteps: int) -> None:
        if self.washout < 0:
            # A negative value would index from the end, so `washout=-2` would
            # train on only the last two timesteps instead of dropping any.
            raise ValueError(
                f"washout must be >= 0; got {self.washout}. It is how many "
                f"leading timesteps to discard before fitting the readout."
            )
        if self.washout >= n_timesteps:
            raise ValueError(f"washout={self.washout} >= n_timesteps={n_timesteps}")

    def _scored_from(self, n_timesteps: int, continue_series: bool) -> int:
        """The first timestep that `score` counts.

        A series that continues the one of `fit` has no start-up steps.
        """
        if continue_series:
            return 0
        self._check_washout(n_timesteps)
        return self.washout

    def _drop_washout(self, feats: np.ndarray, y: np.ndarray):
        """Flatten the post-washout (sequence, timestep) grid into rows."""
        B, T, d = feats.shape
        self._check_washout(T)
        rows = feats[:, self.washout :, :].reshape(-1, d)
        targets = np.asarray(y)[:, self.washout :]
        return rows, targets

    def _serialize_params(self) -> tuple[dict, dict | None]:
        """Save the drawn blocks, which a family in `blocks` cannot save itself, and
        leave out of the parameters the values that are not JSON, which the state
        saves: a `start_state` that is an array, and the regressor's `readout`."""
        twin = copy.copy(self)
        twin.blocks = self._blocks
        if not isinstance(twin.start_state, str):
            twin.start_state = None
        if hasattr(twin, "readout"):
            twin.readout = None
        return super(_ReservoirMixin, twin)._serialize_params()


@register_estimator
class QuantumReservoirRegressor(_ReservoirMixin, BaseQuantumRegressor):
    r"""Quantum reservoir regressor: a fixed random reservoir and a trained readout.

    `input_mode` sets what the reservoir reads at step \(t\), and `feedback` where
    `predict` takes the previous value \(y_{t-1}\) from. `fit` reads the true values.

    | `input_mode` | reads | `fit` | `predict`, teacher | `predict`, closed loop |
    |---|---|---|---|---|
    | `"exogenous"` | \(X_t\) | `fit(X, y)` | `predict(X)` | `predict(X)` |
    | `"autoregressive"` | \(y_{t-1}\) | `fit(y=s)` | `predict(y=s)` | `predict(n_steps=k)` |
    | `"hybrid"` | \([X_t, y_{t-1}]\) | `fit(X, y)` | `predict(X, y=y)` | `predict(X)` |

    Args:
        blocks: The architecture of the reservoir circuit, a list of blocks that
            is assembled once. Its `n_inputs` must match the policy: \(m\) for
            `"rolling"` and the policies that carry the state, and
            \(\mathrm{window} \cdot m\) for `state_policy="stateless"`, where \(m\) is the
            number of values read per timestep: the \(F\) features of `X`, the \(k\)
            outputs of `y`, or \(F + k\),
            as `input_mode` says. An element can be a family from
            `eigenkit.reservoir`, which `fit` draws; its `sample()` fixes one
            reservoir. A saved model holds the drawn blocks in `blocks`, so
            refitting a loaded one does not draw again.
        state_policy: How the reservoir keeps its memory. `"rolling"`, the
            default, runs the step circuit over the last `window` inputs at every
            step, or over every past input with `window=None` (see
            [`Rolling`][eigenkit.reservoir.Rolling]). `"stateless"` starts each step
            from `start_state` and encodes a sliding window of inputs. `"carry"`
            and `"leaky"` are deprecated: they warn in `fit` and `load`, and
            will be removed in the next major release. `"carry"` runs as
            `"rolling"` with `window=None` and `input_reset=False`, which gives the
            same features, and `"leaky"` mixes the carried statevector with a reset
            state and renormalises it, which no device can run.
        window: The number of inputs that a step reads: for `"rolling"` the
            inputs that each step runs over, with `None` (the default) for every
            past input, and for `"stateless"` the inputs that each step encodes,
            with `None` for one.
        leak: The mixing coefficient `alpha` of the deprecated `"leaky"`. Another
            value than `1.0` with another policy warns, and is ignored.
        features: The features read from the reservoir. It is `"z"` (the value
            of \(\langle Z \rangle\) on each qubit, the default), `"probabilities"`,
            `"amplitudes"`, a Pauli or Hamiltonian string (for example
            `"0.5 Z0 X1 - 0.3 Y0"`), or a list of such strings, to read out any
            observables. `"probabilities"` and `"amplitudes"` read the state of a
            simulator without shots, which `"rolling"` carries only with
            `window=None`. A density matrix (input reset or noise) gives
            `"probabilities"` from its diagonal, and has no amplitudes. A
            [`WeakReadout`][eigenkit.reservoir.WeakReadout] reads the click rates of
            a weak readout, which acts back on the state at every step; it needs
            `"rolling"` with `window=None`, `virtual_nodes=1` and a provider that
            gives the density matrix without shots.
        ridge: The strength of the L2 penalty of the linear readout, which is
            solved in closed form. It is used only when `readout` is `None`.
        washout: The number of timesteps dropped from the fit of the readout and
            from `score`. `predict` returns every timestep.
        weight_scale: The standard deviation of the sampled reservoir weights.
        provider: The backend. With `window=None`, `"numpy"`,
            `NumpyConfig(noise=Noise(...))`,
            `QiskitAerConfig(method="density_matrix", noise=Noise(...))` and
            `PennyLaneConfig(device_name="default.mixed")` carry the density matrix
            of the reservoir from step to step in one pass, as does
            `QiskitAerConfig(method="density_matrix", backend_instance=...)` with
            the noise of a device, which
            costs memory and time of order \(4^n\) for \(n\) qubits, up to 12 qubits,
            or, with `input_reset=False` and no noise, a statevector, of order
            \(2^n\). The fitted model keeps, and saves, the last state of each
            training sequence, which `continue_series` starts from. A provider with
            shots, a device, or a simulator without that state runs one circuit per
            step over every input so far, with a warning.
            `"rolling"` and `"stateless"` run on any provider, such as
            `BraketConfig(local_backend="braket_dm")`, and `"leaky"` needs a
            statevector. With shots (for example `QiskitAerConfig(shots=1000)`), the
            features are measured from counts, in the basis of each group of
            qubit-wise commuting Pauli terms, so they must be `"z"` or Pauli
            strings. An IBM or IQM configuration without `seed_transpiler`
            compiles with `random_state`, so `fit`, `predict` and a loaded model
            use the same qubits of the device. With `backend_name="least_busy"`,
            name the device instead: every compile asks for the least busy device
            again, so a loaded model, and each window length of `"rolling"`, can
            land on another device. Default: `"numpy"`.
        random_state: The seed of the fixed reservoir weights, of the draw of the
            first family in `blocks` (the others get seeds derived from it), and of
            the transpiler of an IBM or IQM configuration without `seed_transpiler`.
            `None` leaves them unseeded. Default: `42`.
        input_reset: Whether each input is written on qubits reset to \(|0\rangle\), as
            [`Rolling`][eigenkit.reservoir.Rolling] describes. It applies to
            `"rolling"`, and the other policies ignore it. At least one qubit must
            read no input, as in a reservoir block wider than the encoding, so a
            circuit that writes inputs on every qubit needs `input_reset=False`.
            Default: `True`.
        start_state: The state of the hidden qubits, those that no gate reading an
            input acts on, at each step with no state to continue from: `"plus"`
            for \(|+ \cdots +\rangle\), made by `H` gates, which carry a `Noise` like any
            one-qubit gate, `"zero"` for \(|0 \cdots 0\rangle\), or the \(2^h\) amplitudes
            of a normalised state, as for
            [`run_reservoir()`][eigenkit.reservoir.run_reservoir].
            Default: `"zero"`.
        virtual_nodes: The number of times that the part of the circuit after its
            last gate that reads an input is applied between two inputs, with the
            features read after each. Above `1`, it needs `state_policy="rolling"`
            (or the deprecated `"carry"`), see
            [`Rolling`][eigenkit.reservoir.Rolling]. Default: `1`.
        scale_inputs: Whether to map each value that the reservoir reads to
            \((x - \min) / \mathrm{span}\), with the range of the values of `X` and `y`
            that `fit` gets. Values outside that range map outside \([0, 1]\). The 0
            before the first step is mapped too. Default: `False`.
        readout: A scikit-learn regressor that maps the features to the targets,
            for example `SVR(kernel="rbf")`, which `fit` clones. `None` is the ridge
            regression in closed form with the strength `ridge`. For several
            outputs, use a regressor that supports them or a `MultiOutputRegressor`.
            Default: `None`.
        input_mode: What the reservoir reads at step \(t\): `"exogenous"`, the drive
            \(X_t\); `"autoregressive"`, the previous value of the series \(y_{t-1}\);
            `"hybrid"`, both, \([X_t, y_{t-1}]\). The previous value before the first
            step of a new series is 0. Default: `"exogenous"`.
        feedback: Where `predict` and `score` take the previous value from:
            `"teacher"`, the true one in `y`, or `"closed_loop"`, the model's own
            prediction. The closed loop continues the sequences of `fit` from their
            end state, and reads their last target first. `"exogenous"` ignores it,
            and `set_params(feedback=...)` needs no new fit. Default: `"teacher"`.
        feature_shots: The number of shots behind each feature, or `None` for exact
            features. With a number \(N\), each feature \(f\) gets Gaussian noise of
            variance \(f(1 - f)/N\) (see [`shot_noise()`][eigenkit.reservoir.shot_noise]),
            drawn from `random_state`, once for `fit` and once for the other calls. It
            models the counts of a device and needs features that are probabilities: a
            `WeakReadout` or `"probabilities"`. Default: `None`.

    Attributes:
        run_record_: The [`RunRecord`][eigenkit.reservoir.RunRecord] of the last run
            of `fit` or `predict`: the provider, shots, seeds, bases, number of
            circuits and time. It is set by every call, and it is not saved with
            the model.

    Example:
        ```python
        import numpy as np
        from eigenkit import Encoding, QuantumReservoirRegressor
        from eigenkit.reservoir import RandomHamiltonian

        series = np.sin(np.arange(100) / 4)[None]  # one sequence of 100 steps
        blocks = [Encoding(in_features=1), RandomHamiltonian.preset("ising", 4)]
        model = QuantumReservoirRegressor(
            blocks, features="probabilities", washout=10, input_mode="autoregressive"
        )
        model.fit(y=series)  # each value from the one before
        future = model.set_params(feedback="closed_loop").predict(n_steps=10)
        ```
    """

    input_layout = "series"

    def __init__(
        self,
        blocks: list,
        state_policy: str = "rolling",
        window: int | None = None,
        leak: float = 1.0,
        features: FeaturesSpec = "z",
        ridge: float = 1e-6,
        washout: int = 0,
        weight_scale: float = 1.0,
        provider: ProviderSpec = "numpy",
        random_state: int | None = 42,
        input_reset: bool = True,
        start_state: str | np.ndarray = "zero",
        virtual_nodes: int = 1,
        scale_inputs: bool = False,
        readout: object | None = None,
        input_mode: str = "exogenous",
        feedback: str = "teacher",
        feature_shots: int | None = None,
    ):
        super().__init__(provider=provider, random_state=random_state)
        self.blocks = blocks
        self.state_policy = state_policy
        self.window = window
        self.leak = leak
        self.input_reset = input_reset
        self.start_state = start_state
        self.virtual_nodes = virtual_nodes
        self.scale_inputs = scale_inputs
        self.readout = readout
        self.features = features
        self.ridge = ridge
        self.washout = washout
        self.weight_scale = weight_scale
        self.input_mode = input_mode
        self.feedback = feedback
        self.feature_shots = feature_shots

    def _new_readout(self):
        if self.readout is None:
            return LinearReadout(ridge=self.ridge)
        from sklearn.base import clone

        return clone(self.readout)

    @staticmethod
    def _flat_targets(targets: np.ndarray) -> np.ndarray:
        """`(B, T)` targets as `(B * T,)`, and `(B, T, k)` as `(B * T, k)`."""
        if targets.ndim == 2:
            return targets.reshape(-1)
        return targets.reshape(-1, targets.shape[-1])

    def fit(
        self, X: np.ndarray | None = None, y: np.ndarray | None = None
    ) -> "QuantumReservoirRegressor":
        """Fit the estimator on `X` and `y`. A family in `blocks` is drawn here.

        The reservoir reads the true previous values (teacher forcing), with 0
        before the first step, so `fit(y=s)` with `input_mode="autoregressive"`
        learns each value of `s` from the one before.

        Args:
            X (np.ndarray | None): The drive, of shape
                `(n_sequences, n_timesteps, n_features)`, or `None` for
                `input_mode="autoregressive"`. A 2-D array is rejected.
            y (np.ndarray): One target for each timestep, of shape
                `(n_sequences, n_timesteps)`, or
                `(n_sequences, n_timesteps, n_outputs)` for several outputs.

        Returns:
            This estimator, so that calls can be chained.

        Raises:
            ValueError: If `X` is not 3-D, is given for `"autoregressive"` or is
                missing for the other modes, `y` is missing or has other sequences
                or timesteps than `X`, `washout` is negative or not smaller than
                `n_timesteps`, or the settings of the reservoir are invalid.
        """
        mode = self.input_mode
        _modes.check_modes(mode, self.feedback)
        X, y = _modes.check_arrays(mode, X, y)
        self._fit_input_range(_modes.read_values(mode, X, y))
        self._build_reservoir()
        feats = self._features(_modes.reservoir_inputs(mode, X, y), stream=0)
        rows, targets = self._drop_washout(feats, y)
        self._readout = self._new_readout().fit(rows, self._flat_targets(targets))
        self._continuation = self._end_state
        self._last_target = y[:, -1].copy()
        self.n_features_in_ = 0 if X is None else X.shape[-1]
        return self

    def __sklearn_is_fitted__(self) -> bool:
        """Return True when the readout has been fitted."""
        return hasattr(self, "_readout")

    def predict(
        self,
        X: np.ndarray | None = None,
        y: np.ndarray | None = None,
        n_steps: int | None = None,
        continue_series: bool = False,
    ) -> np.ndarray:
        r"""Predict a value for every timestep, with the arrays of `input_mode`.

        A closed loop (`feedback="closed_loop"`) continues the sequences of `fit`
        from their end state: it reads their last target first, and then each of
        its own predictions.

        Args:
            X (np.ndarray | None): The drive, of shape
                `(n_sequences, n_timesteps, n_features)`, or `None` for
                `input_mode="autoregressive"`. A 2-D array is rejected.
            y (np.ndarray | None): The true values of the series, for
                `"autoregressive"` and `"hybrid"`: the teacher reads `y[:, t - 1]`
                at step \(t\). A closed loop reads its own predictions: it warns, and
                predicts as many steps as `y` holds. Default: `None`.
            n_steps (int | None): The number of steps of the closed loop of
                `"autoregressive"`. Default: `None`.
            continue_series (bool): Whether the sequences continue those of `fit`,
                in the same order and number; with `"autoregressive"` and
                `"hybrid"`, their first step then reads the last target of `fit`. A
                closed loop always continues them. Default: `False`.

        Returns:
            The predictions, of shape `(n_sequences, n_timesteps)`, or
                `(n_sequences, n_timesteps, n_outputs)` when the targets of `fit`
                had that shape, with `n_steps` timesteps for a closed loop of
                `"autoregressive"`.

        Raises:
            ValueError: If the arrays do not fit `input_mode` and `feedback` (see
                the table of the class), `X` or `y` has another number of features
                or outputs than in `fit`, `n_steps` is not an integer of at least 1,
                or a continuation has other sequences than `fit`.
            sklearn.exceptions.NotFittedError: If the model is not fitted.
        """
        check_is_fitted(self)
        mode = self.input_mode
        _modes.check_modes(mode, self.feedback)
        last = self._last_target  # None in a bundle saved without it
        outputs = None if last is None else (1 if last.ndim == 1 else last.shape[1])
        X, y, n_steps, closed = _modes.predict_arguments(
            mode, self.feedback, X, y, n_steps, self.n_features_in_, outputs
        )
        if closed:
            return self._closed_loop(X, n_steps, y)
        previous = self._previous() if continue_series and mode != "exogenous" else None
        inputs = _modes.reservoir_inputs(mode, X, y, previous)
        feats = self._features(inputs, continue_series)
        B, T, d = feats.shape
        preds = self._readout.predict(feats.reshape(B * T, d))
        # The shape of the targets of fit, as in the closed loop.
        single = preds.ndim == 1 if last is None else last.ndim == 1
        preds = preds.reshape(B, T, -1)
        return preds[..., 0] if single else preds

    def _previous(self) -> np.ndarray:
        """The last target of `fit`, the first previous value of a continuation."""
        if self._last_target is None:
            raise ValueError(
                "A continuation that reads the previous value needs the last "
                "training target; this model was saved without it, refit it"
            )
        return self._last_target

    def _closed_loop(
        self, X: np.ndarray | None, n_steps: int, y: np.ndarray | None = None
    ) -> np.ndarray:
        """Continue the sequences of `fit`, feeding each prediction back."""
        previous = self._previous()
        policy, circuit = self._policy, self._circuit
        history = self._continuation.history
        if isinstance(policy, Rolling) and history is not None:
            # A replay checks the width of each step as it runs it, and warns: check
            # the widest step before the first one runs, and warn once for the loop.
            longest = history.shape[1] + n_steps
            if policy.window is not None:
                longest = min(policy.window, longest)
            start = _start_gates(circuit.spec, self.start_state)
            largest = _replay_width(circuit, policy, longest, start)
            if policy.window is None:
                _warn_replay(circuit, policy, largest, n_steps * policy.virtual_nodes)
        twin = copy.copy(self)  # the continuation of fit stays unchanged
        records = []

        def step(u):
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message=r"Rolling\(window=None\) cannot carry"
                )
                feats = twin._features(u[:, None], continue_series=True)
            twin._continuation = twin._end_state
            records.append(twin.run_record_)
            return twin._readout.predict(feats[:, 0])

        preds = _modes.closed_loop(step, previous, X, n_steps, y)
        self.run_record_ = dataclasses.replace(
            records[-1],
            circuits=sum(r.circuits for r in records),
            seconds=sum(r.seconds for r in records),
        )
        return preds[..., 0] if self._last_target.ndim == 1 else preds

    def score(
        self,
        X: np.ndarray | None = None,
        y: np.ndarray | None = None,
        continue_series: bool = False,
    ) -> float:
        r"""Score the predictions of `predict` against the targets `y`.

        Args:
            X (np.ndarray | None): The drive, as for `predict`.
            y (np.ndarray): One target for each timestep, as for `fit`, which
                `feedback="teacher"` also reads as the previous values.
            continue_series (bool): Whether the sequences continue the training
                sequences of `fit`, in the same order and number. Default: `False`.

        Returns:
            The coefficient of determination \(R^2\) of the predictions over the
                timesteps after the first `washout`, or over every timestep with
                `continue_series=True` and in a closed loop.

        Raises:
            ValueError: If the arrays do not fit `input_mode`, a closed loop gets
                other sequences than `fit`, or `continue_series` is `False` and
                `washout` is negative or not smaller than `n_timesteps`.
        """
        from sklearn.metrics import r2_score

        mode = self.input_mode
        _modes.check_modes(mode, self.feedback)
        X, y = _modes.check_arrays(mode, X, y)
        if self.feedback == "closed_loop" and mode != "exogenous":
            skip = 0
            with warnings.catch_warnings():  # y holds the targets of score here
                warnings.filterwarnings("ignore", "feedback='closed_loop' feeds back")
                preds = self.predict(X, y)
        else:
            skip = self._scored_from(y.shape[1], continue_series)
            read = None if mode == "exogenous" else y  # the true previous values
            preds = self.predict(X, read, continue_series=continue_series)
        preds, y = preds[:, skip:], y[:, skip:]
        if preds.ndim == 3:
            return float(
                r2_score(
                    y.reshape(-1, preds.shape[-1]), preds.reshape(-1, preds.shape[-1])
                )
            )
        return float(r2_score(y.reshape(-1), preds.reshape(-1)))

    def tune_ridge(
        self,
        X: np.ndarray | None,
        y: np.ndarray,
        ridges: Sequence[float],
        cv: object | None = None,
    ) -> float:
        r"""Pick the penalty of the ridge readout by validation over the timesteps.

        The reservoir runs once over the inputs that `fit` reads, or with
        `scale_inputs` once for each fold, with the range of that fold's training
        timesteps and the `washout` timesteps before them. The folds of `cv` cut the
        time axis after the first `washout` timesteps, for all the sequences, and
        each penalty is scored by its mean \(R^2\) over the validation folds. The model
        is neither fitted nor changed: call `set_params(ridge=...)` and `fit` with
        the result.

        Args:
            X (np.ndarray | None): The drive, as for `fit`.
            y (np.ndarray): One target for each timestep, as for `fit`.
            ridges (Sequence[float]): The penalties to compare, each at least 0.
            cv (object | None): A scikit-learn splitter of the time axis, such as
                `TimeSeriesSplit(n_splits=3, gap=5)`, or a number of folds `k` for
                `TimeSeriesSplit(k)`. `None` is `TimeSeriesSplit()`. Default: `None`.

        Returns:
            The first penalty in `ridges` with the highest mean validation \(R^2\).

        Raises:
            ValueError: If `ridges` is empty or has a negative penalty, `readout`
                is not `None`, the arrays do not fit `input_mode` as for `fit`, or
                `washout` is negative or not smaller than `n_timesteps`.
        """
        from sklearn.metrics import r2_score
        from sklearn.model_selection import TimeSeriesSplit

        ridges = list(ridges)
        if not ridges or min(ridges) < 0:
            raise ValueError(
                f"ridges must be a non-empty list of penalties >= 0, got {ridges}"
            )
        if self.readout is not None:
            raise ValueError(
                "tune_ridge picks the penalty of the closed-form readout, but "
                "readout is set; tune the parameters of the readout instead"
            )
        mode = self.input_mode
        _modes.check_modes(mode, self.feedback)
        X, y = _modes.check_arrays(mode, X, y)
        self._check_washout(y.shape[1])
        inputs = _modes.reservoir_inputs(mode, X, y)
        values = _modes.read_values(mode, X, y)
        twin = copy.copy(self)
        twin._build_reservoir()
        if not self.scale_inputs:
            feats = twin._features(inputs)[:, self.washout :]
        targets = y[:, self.washout :]
        if isinstance(cv, numbers.Integral):
            cv = TimeSeriesSplit(cv)
        splitter = TimeSeriesSplit() if cv is None else cv
        scores = []
        for train, test in splitter.split(np.arange(targets.shape[1])):
            if self.scale_inputs:
                # The range of the fold's training steps and the washout before them.
                steps = np.r_[: self.washout, self.washout + train]
                twin._fit_input_range(values[:, steps])
                feats = twin._features(inputs)[:, self.washout :]
            fit_rows = feats[:, train].reshape(-1, feats.shape[-1])
            test_rows = feats[:, test].reshape(-1, feats.shape[-1])
            fit_targets = self._flat_targets(targets[:, train])
            test_targets = self._flat_targets(targets[:, test])
            scores.append(
                [
                    r2_score(
                        test_targets,
                        LinearReadout(ridge=r)
                        .fit(fit_rows, fit_targets)
                        .predict(test_rows),
                    )
                    for r in ridges
                ]
            )
        return float(ridges[int(np.argmax(np.mean(scores, axis=0)))])

    def _collect_state(self) -> dict:
        state = {
            "weights": self._weights,
            "n_features_in": int(self.n_features_in_),
            **self._collect_shared_state(),
        }
        if self._last_target is not None:
            state["last_target"] = self._last_target
        if isinstance(self._readout, LinearReadout):
            state["readout_coef"] = self._readout.coef_
            state["readout_single_output"] = bool(self._readout._single_output)
        else:
            state["readout_skops"] = sklearn_to_array(self._readout)
        return state

    def _restore_state(self, state: dict) -> None:
        self._restore_shared_state(state)
        self._build_reservoir()
        self._weights = np.asarray(state["weights"], dtype=np.float64)
        fitted = sklearn_from_state(state, "readout")
        if fitted is not None:
            from sklearn.base import clone

            self._readout = fitted
            self.readout = clone(fitted)
        else:
            readout = LinearReadout(ridge=self.ridge)
            readout.coef_ = np.asarray(state["readout_coef"], dtype=np.float64)
            readout._single_output = bool(state["readout_single_output"])
            self._readout = readout
        self.n_features_in_ = int(state["n_features_in"])
        self._last_target = state.get("last_target")


def _logistic_readout(C: float):
    """A `LogisticRegression` of inverse strength `C`, without scikit-learn 1.10's deprecation."""
    import sklearn
    from sklearn.linear_model import LogisticRegression
    from sklearn.utils.fixes import parse_version

    if parse_version(sklearn.__version__).release < (1, 10):
        return LogisticRegression(C=C, max_iter=1000)
    if not C > 0:
        raise ValueError(f"C must be positive, got {C!r}.")
    # scikit-learn 1.10 replaces `C` with its inverse, `alpha`.
    return LogisticRegression(alpha=1.0 / C, max_iter=1000)


@register_estimator
class QuantumReservoirClassifier(_ReservoirMixin, BaseQuantumClassifier):
    r"""Quantum reservoir classifier: a fixed random reservoir and a logistic readout.

    It uses the same reservoir as
    [`QuantumReservoirRegressor`][eigenkit.qml.qrc.QuantumReservoirRegressor].
    The readout is a scikit-learn `LogisticRegression` on the features of each
    timestep. `y` holds integer or label targets, of shape
    `(n_sequences, n_timesteps)`.

    Args:
        blocks: The architecture of the reservoir circuit, a list of blocks that
            is assembled once. Its `n_inputs` must match the policy: \(F\) for
            `"rolling"` and the policies that carry the state, and
            \(\mathrm{window} \cdot F\) for `state_policy="stateless"`, where \(F\) is the
            number of features per timestep. An element can be a family from
            `eigenkit.reservoir`, which `fit` draws; its `sample()` fixes one reservoir. A saved model holds the
            drawn blocks in `blocks`, so refitting a loaded one does not draw again.
        state_policy: How the reservoir keeps its memory. `"rolling"`, the
            default, runs the step circuit over the last `window` inputs at every
            step, or over every past input with `window=None` (see
            [`Rolling`][eigenkit.reservoir.Rolling]). `"stateless"` starts each step
            from `start_state` and encodes a sliding window of inputs. `"carry"`
            and `"leaky"` are deprecated: they warn in `fit` and `load`, and
            will be removed in the next major release. `"carry"` runs as
            `"rolling"` with `window=None` and `input_reset=False`, which gives the
            same features, and `"leaky"` mixes the carried statevector with a reset
            state and renormalises it, which no device can run.
        window: The number of inputs that a step reads: for `"rolling"` the
            inputs that each step runs over, with `None` (the default) for every
            past input, and for `"stateless"` the inputs that each step encodes,
            with `None` for one.
        leak: The mixing coefficient `alpha` of the deprecated `"leaky"`. Another
            value than `1.0` with another policy warns, and is ignored.
        features: The features read from the reservoir. It is `"z"` (the value
            of \(\langle Z \rangle\) on each qubit, the default), `"probabilities"`,
            `"amplitudes"`, a Pauli or Hamiltonian string (for example
            `"0.5 Z0 X1 - 0.3 Y0"`), or a list of such strings, to read out any
            observables. `"probabilities"` and `"amplitudes"` read the state of a
            simulator without shots, which `"rolling"` carries only with
            `window=None`. A density matrix (input reset or noise) gives
            `"probabilities"` from its diagonal, and has no amplitudes. A
            [`WeakReadout`][eigenkit.reservoir.WeakReadout] reads the click rates of
            a weak readout, which acts back on the state at every step; it needs
            `"rolling"` with `window=None`, `virtual_nodes=1` and a provider that
            gives the density matrix without shots.
        C: The inverse regularisation strength of the logistic readout, passed
            to scikit-learn. Smaller values regularise more. The regressor has
            `ridge` and `readout` instead.
        washout: The number of timesteps dropped from the fit of the readout and
            from `score`. `predict` returns every timestep.
        weight_scale: The standard deviation of the sampled reservoir weights.
        provider: The backend. With `window=None`, `"numpy"`,
            `NumpyConfig(noise=Noise(...))`,
            `QiskitAerConfig(method="density_matrix", noise=Noise(...))` and
            `PennyLaneConfig(device_name="default.mixed")` carry the density matrix
            of the reservoir from step to step in one pass, as does
            `QiskitAerConfig(method="density_matrix", backend_instance=...)` with
            the noise of a device, which
            costs memory and time of order \(4^n\) for \(n\) qubits, up to 12 qubits,
            or, with `input_reset=False` and no noise, a statevector, of order
            \(2^n\). The fitted model keeps, and saves, the last state of each
            training sequence, which `continue_series` starts from. A provider with
            shots, a device, or a simulator without that state runs one circuit per
            step over every input so far, with a warning.
            `"rolling"` and `"stateless"` run on any provider, such as
            `BraketConfig(local_backend="braket_dm")`, and `"leaky"` needs a
            statevector. With shots (for example `QiskitAerConfig(shots=1000)`), the
            features are measured from counts, in the basis of each group of
            qubit-wise commuting Pauli terms, so they must be `"z"` or Pauli
            strings. An IBM or IQM configuration without `seed_transpiler`
            compiles with `random_state`, so `fit`, `predict` and a loaded model
            use the same qubits of the device. With `backend_name="least_busy"`,
            name the device instead: every compile asks for the least busy device
            again, so a loaded model, and each window length of `"rolling"`, can
            land on another device. Default: `"numpy"`.
        random_state: The seed of the fixed reservoir weights, of the draw of the
            first family in `blocks` (the others get seeds derived from it), and of
            the transpiler of an IBM or IQM configuration without `seed_transpiler`.
            `None` leaves them unseeded. Default: `42`.
        input_reset: Whether each input is written on qubits reset to \(|0\rangle\), as
            [`Rolling`][eigenkit.reservoir.Rolling] describes. It applies to
            `"rolling"`, and the other policies ignore it. At least one qubit must
            read no input, as in a reservoir block wider than the encoding, so a
            circuit that writes inputs on every qubit needs `input_reset=False`.
            Default: `True`.
        start_state: The state of the hidden qubits, those that no gate reading an
            input acts on, at each step with no state to continue from: `"plus"`
            for \(|+ \cdots +\rangle\), made by `H` gates, which carry a `Noise` like any
            one-qubit gate, `"zero"` for \(|0 \cdots 0\rangle\), or the \(2^h\) amplitudes
            of a normalised state, as for
            [`run_reservoir()`][eigenkit.reservoir.run_reservoir].
            Default: `"zero"`.
        virtual_nodes: The number of times that the part of the circuit after its
            last gate that reads an input is applied between two inputs, with the
            features read after each. Above `1`, it needs `state_policy="rolling"`
            (or the deprecated `"carry"`), see
            [`Rolling`][eigenkit.reservoir.Rolling]. Default: `1`.
        scale_inputs: Whether to map each input feature to \((x - \min) / \mathrm{span}\),
            with the range of the inputs of `fit`. Values outside that range map outside
            \([0, 1]\). Default: `False`.
        feature_shots: The number of shots behind each feature, or `None` for exact
            features. With a number \(N\), each feature \(f\) gets Gaussian noise of
            variance \(f(1 - f)/N\) (see [`shot_noise()`][eigenkit.reservoir.shot_noise]),
            drawn from `random_state`, once for `fit` and once for the other calls. It
            models the counts of a device and needs features that are probabilities: a
            `WeakReadout` or `"probabilities"`. Default: `None`.

    Attributes:
        run_record_: The [`RunRecord`][eigenkit.reservoir.RunRecord] of the last run
            of `fit` or `predict`: the provider, shots, seeds, bases, number of
            circuits and time. It is set by every call, and it is not saved with
            the model.
    """

    def __init__(
        self,
        blocks: list,
        state_policy: str = "rolling",
        window: int | None = None,
        leak: float = 1.0,
        features: FeaturesSpec = "z",
        C: float = 1.0,
        washout: int = 0,
        weight_scale: float = 1.0,
        provider: ProviderSpec = "numpy",
        random_state: int | None = 42,
        input_reset: bool = True,
        start_state: str | np.ndarray = "zero",
        virtual_nodes: int = 1,
        scale_inputs: bool = False,
        feature_shots: int | None = None,
    ):
        super().__init__(provider=provider, random_state=random_state)
        self.blocks = blocks
        self.state_policy = state_policy
        self.window = window
        self.leak = leak
        self.input_reset = input_reset
        self.start_state = start_state
        self.virtual_nodes = virtual_nodes
        self.scale_inputs = scale_inputs
        self.features = features
        self.C = C
        self.washout = washout
        self.weight_scale = weight_scale
        self.feature_shots = feature_shots

    def fit(self, X: np.ndarray, y: np.ndarray) -> "QuantumReservoirClassifier":
        """Fit the estimator on `X` and `y`. A family in `blocks` is drawn here.

        Args:
            X (np.ndarray): The sequences, of shape
                `(n_sequences, n_timesteps, n_features)`. A 2-D array is rejected.
            y (np.ndarray): One target for each timestep, of shape
                `(n_sequences, n_timesteps)`.

        Returns:
            This estimator, so that calls can be chained.

        Raises:
            ValueError: If `X` is not 3-D, `washout` is negative or not smaller
                than `n_timesteps`, or the settings of the reservoir are invalid.
        """
        from sklearn.preprocessing import LabelEncoder

        X = self._check_X(X)
        self._fit_input_range(X)
        self._build_reservoir()
        rows, targets = self._drop_washout(self._features(X, stream=0), np.asarray(y))
        self._label_encoder = LabelEncoder()
        encoded = self._label_encoder.fit_transform(targets.reshape(-1))
        self._clf = _logistic_readout(self.C).fit(rows, encoded)
        self.classes_ = self._label_encoder.classes_
        self.n_features_in_ = X.shape[-1]
        self._continuation = self._end_state
        return self

    def __sklearn_is_fitted__(self) -> bool:
        """Return True when the readout has been fitted."""
        return hasattr(self, "_clf")

    def predict(self, X: np.ndarray, continue_series: bool = False) -> np.ndarray:
        """Predict a label for every timestep of every sequence in `X`.

        Args:
            X (np.ndarray): The sequences, of shape
                `(n_sequences, n_timesteps, n_features)`. A 2-D array is rejected.
            continue_series (bool): Whether `X` continues the training sequences of
                `fit`, in the same order and number. Default: `False`.

        Returns:
            The predicted labels, of shape `(n_sequences, n_timesteps)`.
        """
        X = self._check_X(X)
        feats = self._features(X, continue_series)
        B, T, d = feats.shape
        encoded = self._clf.predict(feats.reshape(B * T, d))
        return self._label_encoder.inverse_transform(encoded).reshape(B, T)

    def predict_proba(self, X: np.ndarray, continue_series: bool = False) -> np.ndarray:
        """Predict the class probabilities for every timestep of every sequence in `X`.

        Args:
            X (np.ndarray): The sequences, of shape
                `(n_sequences, n_timesteps, n_features)`. A 2-D array is rejected.
            continue_series (bool): Whether `X` continues the training sequences of
                `fit`, in the same order and number. Default: `False`.

        Returns:
            The probabilities, of shape `(n_sequences, n_timesteps, n_classes)`,
                with the last axis in the order of `classes_`.
        """
        X = self._check_X(X)
        feats = self._features(X, continue_series)
        B, T, d = feats.shape
        proba = self._clf.predict_proba(feats.reshape(B * T, d))
        return proba.reshape(B, T, proba.shape[-1])

    def score(self, X: np.ndarray, y: np.ndarray, continue_series: bool = False) -> float:
        """Score the estimator on `X` against `y`.

        Args:
            X (np.ndarray): The sequences, of shape
                `(n_sequences, n_timesteps, n_features)`. A 2-D array is rejected.
            y (np.ndarray): One target for each timestep, of shape
                `(n_sequences, n_timesteps)`.
            continue_series (bool): Whether `X` continues the training sequences of
                `fit`, in the same order and number. Default: `False`.

        Returns:
            The accuracy of the predictions over the timesteps after the first
                `washout`, or over every timestep with `continue_series=True`.

        Raises:
            ValueError: If `continue_series` is `False` and `washout` is negative
                or not smaller than `n_timesteps`.
        """
        from sklearn.metrics import accuracy_score

        X = self._check_X(X)
        skip = self._scored_from(X.shape[1], continue_series)
        preds = self.predict(X, continue_series)[:, skip:]
        return float(
            accuracy_score(np.asarray(y)[:, skip:].reshape(-1), preds.reshape(-1))
        )

    def _collect_state(self) -> dict:
        return {
            "weights": self._weights,
            "clf_skops": sklearn_to_array(self._clf),
            "label_classes": np.asarray(self._label_encoder.classes_),
            "n_features_in": int(self.n_features_in_),
            **self._collect_shared_state(),
        }

    def _restore_state(self, state: dict) -> None:
        from sklearn.preprocessing import LabelEncoder

        self._restore_shared_state(state)
        self._build_reservoir()
        self._weights = np.asarray(state["weights"], dtype=np.float64)
        self._clf = sklearn_from_state(state, "clf")
        le = LabelEncoder()
        le.classes_ = np.asarray(state["label_classes"])
        self._label_encoder = le
        self.classes_ = le.classes_
        self.n_features_in_ = int(state["n_features_in"])
