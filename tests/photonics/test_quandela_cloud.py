"""Quandela Cloud backend tests.

The offline tests need no network or credentials — they cover token resolution, the
offline ``dry_run_info``, the counts->distribution conversion, protocol conformance,
gradient rejection, and (against a fake processor/sampler/job, with the SDK installed)
the submission path: the one-time ``CostWarning``, processor reuse, job timeouts and
failures. The live test (marked ``qpu``, gated on a resolvable token) actually submits to
Quandela Cloud; it is skipped by default (the conftest skips ``qpu`` tests unless run
with ``-m qpu``) and also skips without a token.
"""

import json
import math
import os
import warnings
from pathlib import Path

import numpy as np
import pytest

from eigenkit.core.ir import Constant
from eigenkit.core.provider import CostWarning
from eigenkit.photonics import (
    BeamSplitter,
    Compiled,
    Executor,
    FockProbability,
    PhotonicCircuitSpec,
    PhotonNumber,
    QuandelaCloudBackend,
)
from eigenkit.photonics.backends import perceval_remote
from eigenkit.photonics.backends.perceval_remote import (
    RemoteCompiled,
    RemoteJobHandle,
    _counts_to_distribution,
    _resolve_token,
    cloud_job_body,
    cloud_job_counts,
)
from eigenkit.photonics.reservoir import random_reservoir_spec, run_photonic_reservoir


BALANCED = Constant(math.pi / 2)


def _hom_spec():
    return PhotonicCircuitSpec(
        n_modes=2,
        n_weights=0,
        n_inputs=0,
        components=(BeamSplitter(modes=(0, 1), theta=BALANCED),),
        input_state=(1, 1),
    )


def test_protocol_conformance():
    backend = QuandelaCloudBackend("sim:slos", token="dummy")
    assert isinstance(backend, Executor)
    assert isinstance(backend.compile(_hom_spec()), Compiled)


def test_dry_run_info_is_offline():
    # No token, no network, no SDK.
    info = (
        QuandelaCloudBackend("qpu:ascella", shots=5000)
        .compile(_hom_spec())
        .dry_run_info()
    )
    assert info["platform"] == "qpu:ascella"
    assert info["n_modes"] == 2
    assert info["n_photons"] == 2
    assert info["shots"] == 5000
    assert info["n_components"] == 1


@pytest.fixture
def no_env_token(monkeypatch):
    for var in ("QUANDELA_TOKEN", "PERCEVAL_TOKEN"):
        monkeypatch.delenv(var, raising=False)


def test_missing_token_raises(monkeypatch, no_env_token):
    monkeypatch.setattr(perceval_remote, "_saved_token", lambda: None)
    with pytest.raises(RuntimeError, match="token"):
        _resolve_token(None)


def test_token_resolution(monkeypatch):
    monkeypatch.delenv("PERCEVAL_TOKEN", raising=False)
    monkeypatch.setenv("QUANDELA_TOKEN", "envtoken")
    monkeypatch.setattr(perceval_remote, "_saved_token", lambda: "saved")
    assert _resolve_token(None) == "envtoken"  # env wins over Perceval's saved token
    assert _resolve_token("explicit") == "explicit"  # explicit wins over env


def test_falls_back_to_perceval_saved_token(monkeypatch, no_env_token):
    # A token stored the standard Perceval way (pcvl.RemoteConfig) must still work.
    monkeypatch.setattr(perceval_remote, "_saved_token", lambda: "saved")
    assert _resolve_token(None) == "saved"


def test_counts_to_distribution():
    dist = _counts_to_distribution({(2, 0): 993, (0, 2): 1007}, 2)
    assert dist[(2, 0)] == pytest.approx(0.4965, abs=1e-3)
    assert dist[(0, 2)] == pytest.approx(0.5035, abs=1e-3)
    assert sum(dist.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("counts", [{}, {(2, 0): 0, (0, 2): 0}])
def test_empty_postselection_raises(counts):
    # Every shot discarded must not read as a valid (all-zero) measurement.
    with pytest.raises(RuntimeError, match="post-selection"):
        _counts_to_distribution(counts, 2)


# ---- submission path, against fakes (no network) ----


class _FakeStatus:
    def __init__(self, name, stop_message=None):
        self.name = name
        self.stop_message = stop_message

    def __call__(self):
        return self.name


class _FakeJob:
    def __init__(self, counts=None, *, complete=True, success=True):
        self._counts = counts if counts is not None else {(2, 0): 1, (0, 2): 1}
        self.is_complete = complete
        self.is_success = success
        name = "RUNNING" if not complete else ("SUCCESS" if success else "ERROR")
        self.status = _FakeStatus(name, None if success else "platform error")
        self.id = "job-123"
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def get_results(self):
        return {"results": self._counts}


class _FakeSampler:
    def __init__(self, processor, max_shots_per_call=None):
        self.sample_count = self

    def execute_async(self, shots):
        return _FakeJob()


class _FakeProcessor:
    def set_circuit(self, circuit):
        pass

    def min_detected_photons_filter(self, n):
        pass

    def with_input(self, state):
        pass


@pytest.fixture
def fake_cloud(monkeypatch):
    """Patch the network edges: the RemoteProcessor factory and perceval's Sampler.
    Returns the list of processors built, so tests can count connections."""
    pytest.importorskip("perceval")
    built = []

    def connect(self):
        built.append(_FakeProcessor())
        return built[-1]

    monkeypatch.setattr(RemoteCompiled, "_remote_processor", connect)
    monkeypatch.setattr("perceval.algorithm.Sampler", _FakeSampler)
    return built


def _no_params():
    return np.array([]), np.array([])


def test_processor_is_built_once_per_handle(fake_cloud):
    compiled = QuandelaCloudBackend("sim:slos", token="dummy").compile(_hom_spec())
    with pytest.warns(CostWarning):
        compiled.run(*_no_params())
    compiled.run(*_no_params())
    compiled.submit(*_no_params()).result()
    assert len(fake_cloud) == 1


def test_failed_attempt_keeps_the_cost_warning(monkeypatch, fake_cloud):
    compiled = QuandelaCloudBackend("qpu:ascella", token="dummy").compile(_hom_spec())

    def no_connection(self):
        raise RuntimeError("no Quandela Cloud token found")

    with monkeypatch.context() as patch:
        patch.setattr(RemoteCompiled, "_remote_processor", no_connection)
        with pytest.raises(RuntimeError, match="token"):
            compiled.run(*_no_params())

    # The retry is the first submission that goes through, so it must still warn...
    with pytest.warns(CostWarning):
        compiled.run(*_no_params())
    # ...and only once.
    with warnings.catch_warnings():
        warnings.simplefilter("error", CostWarning)
        compiled.run(*_no_params())


def test_expectation_rejects_bad_target_before_submitting(fake_cloud):
    compiled = QuandelaCloudBackend("sim:slos", token="dummy").compile(_hom_spec())
    with pytest.raises(ValueError, match="FockProbability"):
        compiled.expectation(*_no_params(), FockProbability(target=(1, 0)))
    assert not fake_cloud  # nothing connected, nothing paid for


def test_expectation_allows_lossy_target_under_post_selection(fake_cloud):
    # With min_detected_photons=1, one-photon outputs survive post-selection.
    compiled = QuandelaCloudBackend(
        "sim:slos", token="dummy", min_detected_photons=1
    ).compile(_hom_spec())
    with pytest.warns(CostWarning):
        value = compiled.expectation(*_no_params(), FockProbability(target=(1, 0)))
    assert value == 0.0  # the fake job only returns two-photon outputs


def test_result_times_out():
    job = _FakeJob(complete=False)
    handle = RemoteJobHandle(job, 2, poll_interval=0.001, poll_timeout_seconds=0.01)
    # The id lets a submit() user find the job in the Quandela console.
    with pytest.raises(TimeoutError, match="job-123 still RUNNING"):
        handle.result()
    assert not job.cancelled  # a submit() caller keeps the handle and decides


def _stalled_cloud(monkeypatch, job):
    monkeypatch.setattr(_FakeSampler, "execute_async", lambda self, shots: job)
    return QuandelaCloudBackend(
        "qpu:ascella", token="dummy", poll_timeout_seconds=0
    ).compile(_hom_spec())


def test_run_cancels_the_job_when_it_times_out(monkeypatch, fake_cloud):
    # run() drops the handle, so a job left running could never be cancelled and a
    # retry would pay for a second one.
    job = _FakeJob(complete=False)
    compiled = _stalled_cloud(monkeypatch, job)
    with pytest.warns(CostWarning), pytest.raises(TimeoutError, match="job-123"):
        compiled.run(*_no_params())
    assert job.cancelled


class _InterruptedJob(_FakeJob):
    @property
    def is_complete(self):
        raise KeyboardInterrupt

    @is_complete.setter
    def is_complete(self, value):
        pass


def test_run_cancels_the_job_on_ctrl_c(monkeypatch, fake_cloud):
    job = _InterruptedJob(complete=False)
    compiled = _stalled_cloud(monkeypatch, job)
    with pytest.warns(CostWarning), pytest.raises(KeyboardInterrupt):
        compiled.run(*_no_params())
    assert job.cancelled


def test_failed_cancel_keeps_the_original_error(monkeypatch, fake_cloud):
    job = _FakeJob(complete=False)

    def broken_cancel():
        raise ConnectionError("cloud unreachable")

    job.cancel = broken_cancel
    compiled = _stalled_cloud(monkeypatch, job)
    with pytest.warns(CostWarning), pytest.raises(TimeoutError):
        compiled.run(*_no_params())


def test_failed_job_raises():
    handle = RemoteJobHandle(_FakeJob(success=False), 2)
    with pytest.raises(RuntimeError, match="platform error"):
        handle.result()


def test_gradients_unsupported_on_hardware():
    compiled = QuandelaCloudBackend("sim:slos", token="dummy").compile(_hom_spec())
    with pytest.raises(NotImplementedError, match="gradient"):
        compiled.jacobian(np.array([]), np.array([]), PhotonNumber(0))
    # The torch bridge passes the gradient flags; they must reach the same error,
    # not a TypeError about unexpected keywords.
    with pytest.raises(NotImplementedError, match="gradient"):
        compiled.jacobian(
            np.array([]),
            np.array([]),
            PhotonNumber(0),
            need_weight_grad=True,
            need_input_grad=False,
        )


# ---- batches, against a fake cloud behind the real Perceval (no network) ----

FIXTURES = Path(__file__).parent / "fixtures"
SIM_SLOS = json.loads((FIXTURES / "quandela_platform_sim_slos.json").read_text())


def _numbered_counts(body):
    """Row `i` of a job gets `i + 1` shots in the first state, and one in the second.

    The answer has the shape that the service gives: a list with one entry for each
    row when the job has iterations, and a single entry when it has none.
    """
    import perceval as pcvl

    payload = body["payload"]
    modes = pcvl.serialization.deserialize(payload["experiment"]).m
    first, second = [2] + [0] * (modes - 1), [0] * (modes - 1) + [2]

    def counts(row):
        return pcvl.serialization.serialize(
            pcvl.BSCount({pcvl.BasicState(first): row + 1, pcvl.BasicState(second): 1})
        )

    if "iterator" not in payload:
        return {"results": json.dumps({"results": counts(0)})}
    entries = [
        {"results": counts(row), "iteration": iteration}
        for row, iteration in enumerate(payload["iterator"])
    ]
    return {"results": json.dumps({"results_list": entries})}


class _FakeCloud:
    """Quandela Cloud, as Perceval's handler of remote calls sees it.

    It keeps the body of each job that Perceval creates, and answers the status and
    the result of a job from memory.
    """

    url = ""
    token = ""
    proxies: dict = {}

    def __init__(self, platform="sim:slos", *, status="completed", respond=None):
        self.name = platform
        self.status = status
        self.respond = respond or _numbered_counts
        self.connections = 0
        self.bodies = []
        self.cancelled = []

    def fetch_platform_details(self):
        return SIM_SLOS

    def create_job(self, body):
        self.bodies.append(body)
        return f"job-{len(self.bodies)}"

    def get_job_status(self, job_id):
        if isinstance(self.status, BaseException):
            status, self.status = self.status, "running"
            raise status
        return {"status": self.status}

    def get_job_results(self, job_id):
        return self.respond(self.bodies[int(job_id.removeprefix("job-")) - 1])

    def cancel_job(self, job_id):
        self.cancelled.append(job_id)


def _connect_to(monkeypatch, cloud):
    """Make every compiled handle reach `cloud` in place of Quandela Cloud."""
    pcvl = pytest.importorskip("perceval")

    def connect(self):
        cloud.connections += 1
        return pcvl.RemoteProcessor(rpc_handler=cloud)

    monkeypatch.setattr(RemoteCompiled, "_remote_processor", connect)
    return cloud


@pytest.fixture
def cloud(monkeypatch):
    return _connect_to(monkeypatch, _FakeCloud())


RESERVOIR, RESERVOIR_WEIGHTS = random_reservoir_spec(
    4, 2, depth=2, input_state=(1, 1, 0, 0), rng=np.random.default_rng(0)
)
ROWS = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8], [0.9, 1.0]])


def _batch(rows=ROWS, platform="sim:slos", **backend_kwargs):
    """Run `rows` as a batch on a new handle, with the cost warning silenced."""
    backend = QuandelaCloudBackend(platform, token="dummy", shots=200, **backend_kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CostWarning)
        return backend.compile(RESERVOIR).run_batch(RESERVOIR_WEIGHTS, rows)


def _numbered_distribution(row):
    return {(2, 0, 0, 0): (row + 1) / (row + 2), (0, 0, 0, 2): 1 / (row + 2)}


def test_run_batch_sends_one_job_with_a_run_for_each_row(cloud):
    _batch()
    (body,) = cloud.bodies
    assert body["platform_name"] == "sim:slos"
    # The same request that `cloud_job_body` builds for a service to send.
    expected = cloud_job_body(
        RESERVOIR,
        RESERVOIR_WEIGHTS,
        ROWS,
        platform="sim:slos",
        platform_details=SIM_SLOS,
        shots=200,
        job_name="x",
    )
    assert body["payload"] == expected["payload"]


def test_run_batch_returns_one_distribution_for_each_row_in_order(cloud):
    dists = _batch()
    assert len(dists) == len(ROWS)
    for row, dist in enumerate(dists):
        assert dist == pytest.approx(_numbered_distribution(row))


def test_run_batch_reads_a_result_recorded_from_the_service(monkeypatch):
    recorded = json.loads((FIXTURES / "quandela_result_batch.json").read_text())
    _connect_to(monkeypatch, _FakeCloud(respond=lambda body: recorded))
    dists = _batch(ROWS[:3])
    assert len(dists) == 3
    for dist, counts in zip(dists, cloud_job_counts(recorded, 4), strict=True):
        assert dist == pytest.approx({state: n / 200 for state, n in counts.items()})


def test_run_batch_reads_a_result_that_is_not_a_list(monkeypatch):
    # The shape of `quandela_result_single.json`: one result, with no list around it.
    recorded = json.loads((FIXTURES / "quandela_result_single.json").read_text())
    _connect_to(monkeypatch, _FakeCloud(respond=lambda body: recorded))
    (dist,) = _batch(ROWS[:1])
    (counts,) = cloud_job_counts(recorded, 4)
    assert dist == pytest.approx({state: n / 1000 for state, n in counts.items()})


def test_run_batch_refuses_a_job_with_the_wrong_number_of_results(monkeypatch):
    recorded = json.loads((FIXTURES / "quandela_result_batch.json").read_text())
    _connect_to(monkeypatch, _FakeCloud(respond=lambda body: recorded))
    with pytest.raises(RuntimeError, match="3 results for 5 rows"):
        _batch()


def test_run_batch_splits_the_rows_that_one_job_cannot_take(cloud):
    dists = _batch(max_rows_per_job=2)
    assert [len(body["payload"]["iterator"]) for body in cloud.bodies] == [2, 2, 1]
    # The rows of every job start again at 0 in the fake cloud.
    assert [dist[(2, 0, 0, 0)] for dist in dists] == pytest.approx(
        [1 / 2, 2 / 3, 1 / 2, 2 / 3, 1 / 2]
    )


@pytest.mark.parametrize(
    ("platform", "jobs"), [("sim:slos", [17]), ("qpu:ascella", [16, 1])]
)
def test_the_default_row_limit_depends_on_the_platform(monkeypatch, platform, jobs):
    cloud = _connect_to(monkeypatch, _FakeCloud(platform))
    _batch(np.zeros((17, 2)), platform)
    assert [len(body["payload"]["iterator"]) for body in cloud.bodies] == jobs


@pytest.mark.parametrize("limit", [0, -1])
def test_a_row_limit_below_one_is_refused(limit):
    with pytest.raises(ValueError, match="max_rows_per_job"):
        QuandelaCloudBackend("sim:slos", max_rows_per_job=limit)


def test_run_batch_warns_about_the_cost_once(cloud):
    compiled = QuandelaCloudBackend(
        "sim:slos", token="dummy", shots=200, max_rows_per_job=2
    ).compile(RESERVOIR)
    with pytest.warns(CostWarning, match="5 rows") as caught:
        compiled.run_batch(RESERVOIR_WEIGHTS, ROWS)
    assert len(caught) == 1  # three jobs, one warning
    with warnings.catch_warnings():
        warnings.simplefilter("error", CostWarning)
        compiled.run_batch(RESERVOIR_WEIGHTS, ROWS)
    assert cloud.connections == 1


def test_run_batch_cancels_its_job_when_it_times_out(monkeypatch):
    # As in run(): the caller never gets the handle, so the paid job is cancelled.
    cloud = _connect_to(monkeypatch, _FakeCloud(status="running"))
    with pytest.raises(TimeoutError, match="job-1"):
        _batch(max_rows_per_job=2, poll_timeout_seconds=0)
    assert cloud.cancelled == ["job-1"]
    assert len(cloud.bodies) == 1  # the rows that are left are not sent


def test_run_batch_cancels_its_job_on_ctrl_c(monkeypatch):
    cloud = _connect_to(monkeypatch, _FakeCloud(status=KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        _batch()
    assert cloud.cancelled == ["job-1"]


def test_run_batch_names_the_rows_with_no_surviving_shot(monkeypatch):
    pcvl = pytest.importorskip("perceval")

    def respond(body):
        answer = json.loads(_numbered_counts(body)["results"])
        for row in (1, 3):
            answer["results_list"][row]["results"] = pcvl.serialization.serialize(
                pcvl.BSCount()
            )
        return {"results": json.dumps(answer)}

    _connect_to(monkeypatch, _FakeCloud(respond=respond))
    with pytest.raises(RuntimeError, match=r"post-selection.*rows \[1, 3\] of 5"):
        _batch()


@pytest.mark.parametrize(
    "rows",
    [np.zeros(2), np.zeros((3, 5)), np.zeros((2, 3, 2))],
    ids=["one row", "wrong width", "three axes"],
)
def test_run_batch_refuses_a_wrong_shape_before_it_connects(cloud, rows):
    with pytest.raises(ValueError, match="rows"):
        _batch(rows)
    assert cloud.connections == 0


def test_run_batch_refuses_wrong_weights_before_it_connects(cloud):
    compiled = QuandelaCloudBackend("sim:slos", token="dummy").compile(RESERVOIR)
    with pytest.raises(ValueError, match="weights"):
        compiled.run_batch(RESERVOIR_WEIGHTS[:-1], ROWS)
    assert cloud.connections == 0


def test_an_empty_batch_sends_nothing(cloud):
    assert _batch(np.zeros((0, 2))) == []
    assert cloud.connections == 0


def test_a_single_run_still_works_after_a_batch(cloud):
    compiled = QuandelaCloudBackend("sim:slos", token="dummy", shots=200).compile(
        RESERVOIR
    )
    with pytest.warns(CostWarning):
        compiled.run_batch(RESERVOIR_WEIGHTS, ROWS)
    dist = compiled.run(RESERVOIR_WEIGHTS, ROWS[0])
    assert "iterator" not in cloud.bodies[1]["payload"]
    assert dist == pytest.approx(_numbered_distribution(0))


def test_a_reservoir_sends_all_its_steps_as_one_job(cloud):
    sequences = np.random.default_rng(1).uniform(-1, 1, (2, 6, 2))
    backend = QuandelaCloudBackend("sim:slos", token="dummy", shots=200)
    with pytest.warns(CostWarning):
        states = run_photonic_reservoir(
            RESERVOIR, RESERVOIR_WEIGHTS, sequences, executor=backend
        )
    assert len(cloud.bodies) == 1
    assert len(cloud.bodies[0]["payload"]["iterator"]) == 12
    assert states.shape == (2, 6, 10)  # 10 Fock states of 2 photons in 4 modes


@pytest.mark.qpu
def test_quandela_cloud_live():
    # Skipped unless run with `-m qpu` (conftest) AND a token is present. Run:
    #   QUANDELA_TOKEN=... [QUANDELA_PLATFORM=qpu:ascella] \
    #     pytest tests/photonics/test_quandela_cloud.py -m qpu -s
    pytest.importorskip("perceval")
    try:
        token = _resolve_token(None)
    except RuntimeError:
        pytest.skip("set QUANDELA_TOKEN to run the live Quandela Cloud test")
    from eigenkit.photonics import PercevalBackend

    platform = os.environ.get("QUANDELA_PLATFORM", "sim:slos")
    spec = _hom_spec()
    no_params = np.array([])

    backend = QuandelaCloudBackend(platform, token=token, shots=20000)
    with pytest.warns(CostWarning):
        sampled = backend.compile(spec).run(no_params, no_params)
    exact = PercevalBackend().compile(spec).run(no_params, no_params)

    print(
        f"\n[quandela:{platform}] sampled: "
        + ", ".join(f"{k}={v:.3f}" for k, v in sorted(sampled.items()))
    )
    print(
        "[local exact]        "
        + ", ".join(f"{k}={v:.3f}" for k, v in sorted(exact.items()))
    )

    assert abs(sum(sampled.values()) - 1.0) < 1e-6
    assert all(sum(state) == spec.n_photons for state in sampled)  # photon conservation


@pytest.mark.qpu
def test_quandela_cloud_batch_live():
    # Skipped like the live test above. It sends one job with five rows, and one job
    # with a single row, because the service may answer the two in different shapes.
    pytest.importorskip("perceval")
    try:
        token = _resolve_token(None)
    except RuntimeError:
        pytest.skip("set QUANDELA_TOKEN to run the live Quandela Cloud test")
    from eigenkit.photonics import PercevalBackend

    platform = os.environ.get("QUANDELA_PLATFORM", "sim:slos")
    backend = QuandelaCloudBackend(platform, token=token, shots=20000)
    compiled = backend.compile(RESERVOIR)
    with pytest.warns(CostWarning):
        sampled = compiled.run_batch(RESERVOIR_WEIGHTS, ROWS)
    sampled += compiled.run_batch(RESERVOIR_WEIGHTS, ROWS[:1])

    rows = [*ROWS, ROWS[0]]
    assert len(sampled) == len(rows)
    local = PercevalBackend().compile(RESERVOIR)
    for row, dist in zip(rows, sampled, strict=True):
        assert abs(sum(dist.values()) - 1.0) < 1e-6
        assert all(sum(state) == RESERVOIR.n_photons for state in dist)
        if platform == "sim:slos":  # a noiseless simulator: only shot noise is left
            exact = local.run(RESERVOIR_WEIGHTS, row)
            for state in exact.keys() | dist.keys():
                assert dist.get(state, 0.0) == pytest.approx(
                    exact.get(state, 0.0), abs=0.03
                )
