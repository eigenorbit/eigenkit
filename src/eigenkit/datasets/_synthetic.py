"""
Synthetic dataset generators for eigenkit.
"""

from __future__ import annotations

import warnings

import numpy as np


def generate_moons(
    n_samples: int = 200,
    noise: float = 0.1,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate two half-circles that interleave, called moons.

    Args:
        n_samples: The number of points to generate.
        noise: The standard deviation of the Gaussian noise added to the data.
        random_state: The random seed, for reproducible results.

    Returns:
        The pair `(X, y)`, with `X` of shape `(n_samples, 2)` and `y` of shape
            `(n_samples,)`.
    """
    from sklearn.datasets import make_moons

    return make_moons(n_samples=n_samples, noise=noise, random_state=random_state)


def generate_circles(
    n_samples: int = 200,
    noise: float = 0.05,
    factor: float = 0.5,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate two concentric circles.

    Args:
        n_samples: The number of points to generate.
        noise: The standard deviation of the Gaussian noise added to the data.
        factor: The ratio of the inner circle to the outer circle, between `0` and
            `1`.
        random_state: The random seed, for reproducible results.

    Returns:
        The pair `(X, y)`, with `X` of shape `(n_samples, 2)` and `y` of shape
            `(n_samples,)`.
    """
    from sklearn.datasets import make_circles

    return make_circles(
        n_samples=n_samples, noise=noise, factor=factor, random_state=random_state
    )


def generate_checkerboard(
    n_samples: int = 200,
    grid_size: int = 2,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Generate a dataset with a checkerboard pattern.

    The points are drawn uniformly in \([0, \mathrm{grid\_size}]^2\). The label is
    \((\lfloor x \rfloor + \lfloor y \rfloor) \bmod 2\), which gives regions of
    alternating classes.

    Args:
        n_samples: The number of points to generate.
        grid_size: The number of cells along each axis.
        random_state: The random seed, for reproducible results.

    Returns:
        The pair `(X, y)`, with `X` of shape `(n_samples, 2)` and `y` of shape
            `(n_samples,)`.
    """
    rng = np.random.default_rng(random_state)
    X = rng.uniform(0, grid_size, size=(n_samples, 2))
    y = (np.floor(X[:, 0]).astype(int) + np.floor(X[:, 1]).astype(int)) % 2
    return X, y


def _zz_feature_map_spec(n_qubits: int, reps: int = 2):
    """Qiskit's ZZFeatureMap as a `CircuitSpec`: per repetition, a Hadamard
    layer, `P(2 x_q)` on every qubit, and `CX P(2 (pi - x_a)(pi - x_b)) CX` on
    every pair."""
    from ..core.builder import CircuitBuilder
    from ..core.ir import Constant, Multiply, Negate, Scale, Sum

    qc = CircuitBuilder(n_qubits)
    x = qc.add_inputs(n_qubits)
    pi = float(np.pi)
    for _ in range(reps):
        for q in range(n_qubits):
            qc.h(q)
            qc.phase_shift(Scale(x[q], 2.0), qubit=q)
        for a in range(n_qubits):
            for b in range(a + 1, n_qubits):
                angle = Scale(
                    Multiply(
                        Sum((Constant(pi), Negate(x[a]))),
                        Sum((Constant(pi), Negate(x[b]))),
                    ),
                    2.0,
                )
                qc.cnot(a, b)
                qc.phase_shift(angle, qubit=b)
                qc.cnot(a, b)
    return qc.build()


def generate_ad_hoc(
    n_samples: int = 200,
    n_qubits: int = 2,
    gap: float = 0.3,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Generate the "ad hoc" dataset of Havlíček et al., Nature 567, 209 (2019).

    The dataset is designed so that a quantum kernel separates it. Each point \(x\)
    in \([0, 2\pi)^n\) is encoded with the ZZ feature map, with two repetitions as in
    Qiskit's `ZZFeatureMap`. Its label is the sign of
    \(\langle \psi(x) | V^\dagger Z^{\otimes n} V | \psi(x) \rangle\) for a fixed
    random unitary \(V\). The points closer than `gap` to the decision
    boundary are dropped, and the two classes are balanced. A kernel built from the
    same ZZ feature map classifies the data almost perfectly, and classical kernels
    usually do not.

    Args:
        n_samples: The number of points, split evenly between the two classes.
        n_qubits: The number of features, which is also the number of qubits of the
            circuit that generates the data.
        gap: The margin around the decision boundary, in \([0, 1)\).
        random_state: The seed of the unitary \(V\) and of the sampled points.

    Returns:
        The pair `(X, y)`, with `X` of shape `(n_samples, n_qubits)` and `y` of
            shape `(n_samples,)`. The labels are `0` and `1`.

    Raises:
        ValueError: If `gap` is not in \([0, 1)\), or if `n_qubits < 1`.
    """
    if not 0 <= gap < 1:
        raise ValueError(f"gap must be in [0, 1), got {gap}")
    if n_qubits < 1:
        raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
    from scipy.stats import unitary_group

    from ..core.circuit import Circuit

    rng = np.random.default_rng(random_state)
    dim = 2**n_qubits
    V = unitary_group.rvs(dim, random_state=int(rng.integers(2**31)))
    parity = np.array([(-1) ** bin(i).count("1") for i in range(dim)], dtype=float)
    measured = V.conj().T @ np.diag(parity) @ V
    feature_map = Circuit(_zz_feature_map_spec(n_qubits), provider="numpy")

    wanted = (n_samples - n_samples // 2, n_samples // 2)
    kept: tuple[list, list] = ([], [])
    for _ in range(10_000):
        X = rng.uniform(0.0, 2.0 * np.pi, size=(max(256, n_samples), n_qubits))
        psi = feature_map.statevector(np.empty(0), X)
        value = np.real(np.einsum("bi,ij,bj->b", psi.conj(), measured, psi))
        for x, v in zip(X, value):
            if abs(v) <= gap:
                continue
            label = int(v > 0)
            if len(kept[label]) < wanted[label]:
                kept[label].append(x)
        if all(len(kept[c]) >= wanted[c] for c in (0, 1)):
            break
    else:  # pragma: no cover - needs an extreme gap
        raise ValueError("could not draw enough points; lower `gap`")
    X = np.array(kept[0] + kept[1])
    y = np.array([0] * wanted[0] + [1] * wanted[1])
    order = rng.permutation(len(y))
    return X[order], y[order]


def generate_regression(
    n_samples: int = 200,
    n_features: int = 4,
    noise: float = 0.1,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic regression dataset with scikit-learn's `make_regression`.

    Args:
        n_samples: The number of samples to generate.
        n_features: The number of input features.
        noise: The standard deviation of the Gaussian noise on the output.
        random_state: The random seed, for reproducible results.

    Returns:
        The pair `(X, y)`, with `X` of shape `(n_samples, n_features)` and `y` of
            shape `(n_samples,)`, both of type `float32`.
    """
    from sklearn.datasets import make_regression

    X, y = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        noise=noise,
        random_state=random_state,
    )
    return X.astype(np.float32), y.astype(np.float32)


def generate_timeseries(
    n_samples: int = 300,
    kind: str = "sine",
    noise: float = 0.05,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Generate a 1-D time series, as the pair `(t, y)`.

    Args:
        n_samples: The number of time steps.
        kind: The shape of the series: `"sine"` for a sine wave with noise, or
            `"ar"` for an autoregressive process of order `1`, written AR(1).
        noise: The standard deviation of the Gaussian noise.
        random_state: The random seed, for reproducible results.

    Returns:
        The pair `(t, y)`, two arrays of shape `(n_samples,)` and type `float32`.
            `t` holds time values spaced evenly in \([0, 1]\), and `y` is the signal.
            The arrays are not cut into windows, because the algorithms do that.
    """
    if kind not in ("sine", "ar"):
        raise ValueError(f"Unknown kind: {kind!r}. Expected 'sine' or 'ar'")

    rng = np.random.default_rng(random_state)
    t = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)

    if kind == "sine":
        y = np.sin(2 * np.pi * t) + rng.normal(0, noise, size=n_samples).astype(
            np.float32
        )
    else:  # "ar"
        noise_vals = rng.normal(0, noise, size=n_samples).astype(np.float32)
        y = np.zeros(n_samples, dtype=np.float32)
        for i in range(1, n_samples):
            y[i] = 0.9 * y[i - 1] + noise_vals[i]

    return t, y


def _fourier_coefficients(
    copies: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    r"""Draw the Fourier coefficients \(a\), then \(b\), uniformly in \([-1, 1]\).

    Each has \(K + 1\) values, where \(K = (3^\mathrm{copies} - 1) / 2\).
    """
    top = (3**copies - 1) // 2
    return rng.uniform(-1.0, 1.0, top + 1), rng.uniform(-1.0, 1.0, top + 1)


def _fourier_series(a: np.ndarray, b: np.ndarray, x: np.ndarray) -> np.ndarray:
    r"""Evaluate \(\sum_k a_k \cos(k x) + b_k \sin(k x)\) at the points \(x\)."""
    phase = np.multiply.outer(x, np.arange(a.size))
    return np.cos(phase) @ a + np.sin(phase) @ b


def _narma_recursion(
    drive: np.ndarray,
    order: int,
    alpha: float,
    beta: float,
    gamma: float,
    delta: float,
) -> np.ndarray | None:
    r"""Run the NARMA recursion from \(y = 0\).

    Returns `None` as soon as a value is not finite or its modulus is above 5.
    """
    y = np.zeros(len(drive))
    for t in range(order - 1, len(drive) - 1):
        value = (
            alpha * y[t]
            + beta * y[t] * y[t - order + 1 : t + 1].sum()
            + gamma * drive[t - order + 1] * drive[t]
            + delta
        )
        if not abs(value) <= 5.0:
            return None
        y[t + 1] = value
    return y


def generate_narma(
    n_samples: int = 1000,
    order: int = 10,
    alpha: float = 0.3,
    beta: float = 0.05,
    gamma: float = 1.5,
    delta: float = 0.1,
    input_range: tuple[float, float] = (0.0, 0.2),
    fourier_copies: int | None = None,
    random_state: int | None = 42,
    burn_in: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Generate a NARMA series driven by a random input (Wringe et al.,
    arXiv:2405.06561, Eq. 5; the default order and coefficients are the NARMA-10 of
    Table 2). Row \(t\) pairs the input \(u_t\) with the output \(y_t\), which depends on
    the inputs before \(t\). The default input range `(0, 0.2)` is the one of Fujii and
    Nakajima (arXiv:1602.08159, Eq. 18 and Appendix A 2), which most quantum reservoir
    papers use; the recursion does not diverge on it for orders 5 to 20. `(0, 0.5)` is
    the NARMA-10 of Atiya and Parlos (IEEE Trans. Neural Networks 11(3), 2000), and
    orders 15 and up diverge on it.
    At 1,000 steps, the NRMSE of persistence (the previous output as the prediction) is
    \(1.07 \pm 0.04\) for `(0, 0.2)` and \(0.88 \pm 0.06\) for `(0, 0.5)` (mean \(\pm\)
    standard deviation over seeds).

    Args:
        n_samples: The number of rows returned.
        order: The order \(N\) of the recursion, at least `1`.
        alpha: The coefficient of \(y_t\).
        beta: The coefficient of \(y_t\) times the sum of the last `order` outputs.
        gamma: The coefficient of the product of the two inputs.
        delta: The constant term.
        input_range: The interval `(low, high)` of the uniform input. Default:
            `(0, 0.2)`.
        fourier_copies: With \(c\), the input is uniform on \([0, 2\pi)\) and drives the
            recursion through a random Fourier series with the frequencies of \(c\)
            copies of the exponential encoding (Domingo et al., arXiv:2607.09445,
            Eq. 19). `None` is the uniform input on `input_range`.
        random_state: The random seed, for reproducible results.
        burn_in: The number of first steps of the recursion that are run and
            discarded, at least `order`: the series starts from \(y = 0\), and
            the first `order` outputs are still 0. `None` is `order`.

    Returns:
        The pair `(u, y)`, with `u` of shape `(n_samples, 1)` and `y` of shape
            `(n_samples,)`, both of type `float64`.

    Warns:
        RuntimeWarning: If a draw diverged (a value that is not finite or above 5 in
            modulus) and was replaced by the next draw. The message gives the number.

    Raises:
        ValueError: If `n_samples`, `order` or `fourier_copies` is below `1`,
            `burn_in` is below `order`, or 100 draws in a row diverge.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order}")
    if fourier_copies is not None and fourier_copies < 1:
        raise ValueError(f"fourier_copies must be >= 1, got {fourier_copies}")
    burn_in = order if burn_in is None else burn_in
    if burn_in < order:
        raise ValueError(f"burn_in must be >= order ({order}), got {burn_in}")

    rng = np.random.default_rng(random_state)
    remedy = "a smaller input_range"
    if fourier_copies is not None:
        a, b = _fourier_coefficients(fourier_copies, rng)
        grid = _fourier_series(a, b, np.linspace(0.0, 2.0 * np.pi, 5000))
        low, high = grid.min(), grid.max()
        remedy = "a lower order (the Fourier drive spans [0, 0.5])"

    for n_diverged in range(100):
        if fourier_copies is None:
            u = rng.uniform(*input_range, n_samples + burn_in)
            drive = u
        else:
            u = rng.uniform(0.0, 2.0 * np.pi, n_samples + burn_in)
            drive = 0.5 * (_fourier_series(a, b, u) - low) / (high - low)
        y = _narma_recursion(drive, order, alpha, beta, gamma, delta)
        if y is not None:
            if n_diverged:
                warnings.warn(
                    f"{n_diverged} NARMA draw(s) diverged and were discarded; the "
                    f"series is the next draw. Use {remedy} to avoid this.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return u[burn_in:, None], y[burn_in:]
    raise ValueError(
        f"the NARMA series diverged in 100 draws in a row; use {remedy} or the "
        "coefficients of the chosen order from Table 2 of Wringe et al. "
        "(arXiv:2405.06561)"
    )


def generate_mackey_glass(
    n_samples: int = 3000,
    horizon: int = 84,
    tau: float = 17.0,
    beta: float = 0.2,
    n: float = 10.0,
    gamma: float = 0.1,
    steps_per_unit: int = 10,
    transient: int = 100,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Generate the Mackey-Glass series \(\tanh(x - 1)\) (Wringe et al.,
    arXiv:2405.06561, Eqs. 11 to 13), paired with its value `horizon` steps ahead.
    Each `random_state` draws another history before \(t = 0\).

    Args:
        n_samples: The number of rows returned.
        horizon: The number of steps ahead of the target, at least `1`.
        tau: The delay, in time units. `tau * steps_per_unit` must be an integer.
        beta: The production rate.
        n: The exponent of the production term.
        gamma: The decay rate.
        steps_per_unit: The number of Euler steps in one time unit, at least `1`.
        transient: The number of values dropped from the start, at least `0`.
        random_state: The random seed of the history, for reproducible results.

    Returns:
        The pair `(X, y)`: `X` of shape `(n_samples, 1)` holds the value at \(t\) and
            `y` of shape `(n_samples,)` the value at \(t + \mathrm{horizon}\), in
            \((-1, 1)\).

    Raises:
        ValueError: If `n_samples`, `horizon` or `steps_per_unit` is below `1`,
            `transient` is below `0`, or `tau * steps_per_unit` is not a positive
            integer.
    """
    if n_samples < 1 or horizon < 1 or steps_per_unit < 1:
        raise ValueError("n_samples, horizon and steps_per_unit must be >= 1")
    if transient < 0:
        raise ValueError(f"transient must be >= 0, got {transient}")
    tau_steps = round(tau * steps_per_unit)
    if tau_steps < 1 or not np.isclose(tau_steps, tau * steps_per_unit):
        raise ValueError(
            f"tau * steps_per_unit must be a positive integer, got {tau * steps_per_unit}"
        )

    rng = np.random.default_rng(random_state)
    length = transient + n_samples + horizon
    dt = 1.0 / steps_per_unit
    n_steps = (length - 1) * steps_per_unit
    # Euler steps from a history at -tau to 0, which fills the first tau_steps + 1 values.
    x = np.empty(tau_steps + 1 + n_steps)
    x[: tau_steps + 1] = rng.uniform(1.1, 1.3, tau_steps + 1)
    for i in range(tau_steps, tau_steps + n_steps):
        delayed = x[i - tau_steps]
        x[i + 1] = x[i] + dt * (beta * delayed / (1.0 + delayed**n) - gamma * x[i])
    x = x[tau_steps:]
    series = np.tanh(x[::steps_per_unit][transient:] - 1.0)
    return series[:n_samples, None], series[horizon : horizon + n_samples]


def generate_lorenz63(
    n_samples: int = 1000,
    horizon: int = 1,
    step: float = 0.025,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Generate a Lorenz-63 trajectory sampled every `step` time units (Gauthier et
    al., arXiv:2106.07688, Eq. 7), paired with the state `horizon` steps ahead. Each
    `random_state` starts from another point of the attractor.

    Args:
        n_samples: The number of rows returned.
        horizon: The number of steps ahead of the target, at least `1`.
        step: The time between two samples, positive.
        sigma: The coefficient `sigma`.
        rho: The coefficient `rho`.
        beta: The coefficient `beta`.
        random_state: The random seed of the start, for reproducible results.

    Returns:
        The pair `(X, y)`, two arrays of shape `(n_samples, 3)` and type `float64`
            with the states at steps \(t\) and \(t + \mathrm{horizon}\).

    Raises:
        ValueError: If `n_samples` or `horizon` is below `1`, or `step` is not
            positive.
    """
    if n_samples < 1 or horizon < 1:
        raise ValueError("n_samples and horizon must be >= 1")
    if step <= 0:
        raise ValueError(f"step must be positive, got {step}")
    from scipy.integrate import solve_ivp

    def lorenz(_, state):
        x, y, z = state
        return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]

    # A random start; the first 10 time units bring it onto the attractor.
    start = np.random.default_rng(random_state).uniform([-20, -20, 0], [20, 20, 50])
    times = 10.0 + step * np.arange(n_samples + horizon)
    states = solve_ivp(
        lorenz,
        (0.0, times[-1]),
        start,
        t_eval=times,
        method="DOP853",
        rtol=1e-12,
        atol=1e-12,
    ).y.T
    return states[:n_samples], states[horizon : horizon + n_samples]


def generate_memory_task(
    n_samples: int = 2000,
    delay: int = 1,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Generate a white-noise input uniform on \([-1, 1]\) and the same input `delay`
    steps earlier (Wringe et al., arXiv:2405.06561, Eqs. 21 and 22), with zeros
    before the first input.

    Args:
        n_samples: The number of rows returned.
        delay: The number of steps between the input and the target, from `0` to
            `n_samples - 1`.
        random_state: The random seed, for reproducible results.

    Returns:
        The pair `(u, y)`, with `u` of shape `(n_samples, 1)` and `y` of shape
            `(n_samples,)`, both of type `float64`.

    Raises:
        ValueError: If `delay` is not in `[0, n_samples - 1]`.
    """
    if not 0 <= delay < n_samples:
        raise ValueError(f"delay must be in [0, {n_samples - 1}], got {delay}")
    u = np.random.default_rng(random_state).uniform(-1.0, 1.0, n_samples)
    y = np.zeros(n_samples)
    y[delay:] = u[: n_samples - delay]
    return u[:, None], y


def generate_fourier_series(
    n_samples: int = 5000,
    copies: int = 6,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Generate a random Fourier series on \([0, 2\pi)\) with the frequencies \(0\) to
    \((3^\mathrm{copies} - 1) / 2\), which `copies` copies of the exponential encoding
    represent (Domingo et al., arXiv:2607.09445, Eq. 19).

    Args:
        n_samples: The number of evenly spaced points.
        copies: The number of encoding copies, at least `1`.
        random_state: The random seed of the coefficients, for reproducible results.

    Returns:
        The pair `(x, y)`, with `x` of shape `(n_samples, 1)` and `y` of shape
            `(n_samples,)`, both of type `float64`.

    Raises:
        ValueError: If `n_samples` or `copies` is below `1`.
    """
    if n_samples < 1 or copies < 1:
        raise ValueError("n_samples and copies must be >= 1")
    a, b = _fourier_coefficients(copies, np.random.default_rng(random_state))
    x = np.linspace(0.0, 2.0 * np.pi, n_samples, endpoint=False)
    return x[:, None], _fourier_series(a, b, x)


GENERATORS: dict[str, callable] = {
    "make_moons": generate_moons,
    "make_circles": generate_circles,
    "make_checkerboard": generate_checkerboard,
    "generate_regression": generate_regression,
    "generate_sine_wave": lambda random_state=42: generate_timeseries(
        kind="sine", random_state=random_state
    ),
    "generate_ar_process": lambda random_state=42: generate_timeseries(
        kind="ar", random_state=random_state
    ),
    "narma10": generate_narma,
    "mackey_glass": generate_mackey_glass,
    "lorenz63": generate_lorenz63,
    "memory_task": generate_memory_task,
    "fourier_series": generate_fourier_series,
}
