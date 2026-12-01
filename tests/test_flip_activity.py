"""Lossless recording against numerical histories and explicit transition sequences."""

import importlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest
import torch

from dense_ising_dynamics.activity import RunConfig, iter_flip_chunks, read_observation
from dense_ising_dynamics.activity.artifacts import SparseFlipWriter
from dense_ising_dynamics.activity.config import parse_args, resolve
from dense_ising_dynamics.activity.runner import preview, run
from dense_ising_dynamics.dynamics import (
    AdaptiveEuler,
    BaselineSpinMemory,
    FlipRecording,
    ForwardEuler,
    Recording,
    search,
    simulate,
)
from dense_ising_dynamics.dynamics._flips import _FlipRecorder
from dense_ising_dynamics.instances import generate_gaussian_sk, generate_wpe

MODEL = BaselineSpinMemory(chi=0.0, kappa=1.0, gamma=0.02, delta=0.04, eta=1.0, zeta=0.0, rho=0.0)


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def events(directory):
    result = []
    for shard in iter_flip_chunks(directory):
        for g, (instance, step, time) in enumerate(
            zip(
                shard["instance"].tolist(),
                shard["step"].tolist(),
                shard["time"].tolist(),
                strict=True,
            )
        ):
            for spin in shard["spin"][shard["offsets"][g] : shard["offsets"][g + 1]].tolist():
                result.append((step, instance, spin, time))
    return result


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "integrator", [ForwardEuler(0.4), AdaptiveEuler(0.3, 0.0, 1e-12, 0.001, 0.5)]
)
@pytest.mark.parametrize("burn", [0, 3, 19, 25])
def test_matches_full_numerical_history(tmp_path, device, dtype, integrator, burn):
    data = generate_gaussian_sk(num_spins=9, batch_size=4, seed=4, dtype=dtype, device=device)
    reference = simulate(
        data.couplings,
        model=MODEL,
        integrator=integrator,
        num_steps=19,
        seed=7,
        recording=Recording(interval=1, spins="all", destination="cpu"),
    )
    signs = reference.history.spins >= 0
    expected = []
    for step in range(burn + 1, 20):
        for instance, spin in (signs[step, 0] != signs[step - 1, 0]).nonzero().tolist():
            expected.append(
                (step, instance, spin, float(reference.history.time[step, 0, instance]))
            )
    for chunk in (1, 4, 7, 100):
        directory = tmp_path / str(chunk)
        directory.mkdir()
        result = search(
            data.couplings,
            model=MODEL,
            integrator=integrator,
            num_steps=19,
            seed=7,
            compute_energy=False,
            flip_recording=FlipRecording(SparseFlipWriter(directory), chunk, burn),
        )
        assert events(directory) == expected
        assert result.best_energy is None
        observation = read_observation(directory)
        assert observation["observed_steps"].tolist() == [max(0, 19 - burn)] * 4
        torch.testing.assert_close(observation["trajectory_end_time"], reference.time[0].cpu())
        if burn <= 19:
            torch.testing.assert_close(
                observation["recording_start_signs"], signs[burn, 0].to(torch.int8) * 2 - 1
            )
        else:
            assert (observation["recording_start_time"] == -1).all()


def test_explicit_boundary_flips_retirement_and_quiet_coverage(tmp_path, device):
    # A first hit at 2, removal at 3, and buffer boundary at 4. Instance 1
    # changes sign at every step and moves to active position 0 after removal.
    sink = SparseFlipWriter(tmp_path, shard_bytes=32)
    cfg = FlipRecording(sink, chunk_steps=3, burn_in_steps=1)
    spins = torch.ones((1, 3, 9), device=device, dtype=torch.float64)
    clock = torch.zeros((1, 3), device=device, dtype=torch.float64)
    hits = torch.full((1, 3), -1, device=device, dtype=torch.int64)
    hit_time = torch.full_like(clock, -1.0)
    failed = torch.zeros((), device=device, dtype=torch.bool)
    ids = torch.arange(3, device=device)
    expected = []
    with _FlipRecorder(cfg, spins, 8) as recorder:
        for step in range(9):
            if step:
                clock[:, ids] += torch.tensor([0.1, 0.2, 0.3], device=device)[ids].double()
            full_signs = torch.ones((3, 9), device=device, dtype=torch.int8)
            full_signs[0, 0] = -1 if step >= 2 else 1
            full_signs[1, [0, 8]] = -1 if step % 2 else 1
            if step == 2:
                hits[0, 0] = 2
                hit_time[0, 0] = clock[0, 0]
            if step == 3:
                ids = ids[1:]
            recorder.observe(step, full_signs[ids][None], clock, ids, hits, hit_time, failed)
            if step == 2:
                expected.append((step, 0, 0, float(clock[0, 0])))
            if step >= 2:
                expected.extend((step, 1, spin, float(clock[0, 1])) for spin in (0, 8))
        recorder.finish(8, clock, hits, hit_time, failed)
    assert events(tmp_path) == expected
    observation = read_observation(tmp_path)
    assert observation["trajectory_end_step"].tolist() == [2, 8, 8]
    assert observation["observed_steps"].tolist() == [1, 7, 7]
    assert sink.chunk_count == 3
    assert observation["trajectory_end_time"][2] > 0  # Quiet instance still has coverage.


@pytest.mark.parametrize("metric", ["integration_steps", "ode_time"])
@pytest.mark.parametrize("burn", [0, 3, 100])
@pytest.mark.parametrize(
    "integrator", [ForwardEuler(0.4), AdaptiveEuler(0.3, 0.0, 1e-12, 0.001, 0.5)]
)
def test_wpe_hits_and_retirement_match_unretired_history(
    tmp_path, device, metric, burn, integrator
):
    data = generate_wpe(
        num_spins=8, batch_size=7, alpha=1.0, seed=3, dtype=torch.float64, device=device
    )
    target = data.planted_energy.clone()
    target[0] = 1e9  # Already solved at initialization.
    target[-1] = -1e9  # Never solved.
    arguments = {
        "model": MODEL,
        "integrator": integrator,
        "num_steps": 31,
        "seed": 12,
        "target_energy": target,
        "stop_fraction": None,
        "time_metric": metric,
        "stop_check_interval": 2,
        "accumulate_time": True,
    }
    reference = search(
        data.couplings, **arguments, recording=Recording(interval=1, spins="all", destination="cpu")
    )
    sink = SparseFlipWriter(tmp_path)
    result = search(
        data.couplings,
        **arguments,
        retirement_interval=4,
        flip_recording=FlipRecording(sink, 7, burn),
    )
    torch.testing.assert_close(result.first_hit_step, reference.first_hit_step)
    torch.testing.assert_close(result.first_hit_time, reference.first_hit_time)
    signs = reference.history.spins >= 0
    expected = []
    for step in range(burn + 1, 32):
        for instance, spin in (signs[step, 0] != signs[step - 1, 0]).nonzero().tolist():
            hit = reference.first_hit_step[0, instance]
            if hit < 0 or step <= hit:
                expected.append(
                    (step, instance, spin, float(reference.history.time[step, 0, instance]))
                )
    assert events(tmp_path) == expected
    observation = read_observation(tmp_path)
    assert observation["observed_steps"][0] == 0
    assert observation["recording_start_step"][0] == -1
    assert (result.retirement_step >= 0).any()


def test_slow_writer_preserves_borrowed_buffers_and_applies_backpressure(
    tmp_path, device, monkeypatch
):
    from dense_ising_dynamics.dynamics._integrators import _FixedStep

    entered, release, second_chunk, overrun = (Event() for _ in range(4))
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64, device=device)

    class Stepper(_FixedStep):
        step = 0

        def advance(self, dynamics, state):
            self.step += 1
            state["spins"].neg_()
            if self.step == 4:
                second_chunk.set()
            if self.step == 5:
                overrun.set()
            return self.dt

    class SlowWriter(SparseFlipWriter):
        def write_chunk(self, packed, times, first_step, metadata):
            if self.chunk_count == 0:
                saved_packed, saved_times = packed.clone(), times.clone()
                entered.set()
                assert release.wait(10), "Test did not release the writer"
                torch.testing.assert_close(packed, saved_packed)
                torch.testing.assert_close(times, saved_times)
            super().write_chunk(packed, times, first_step, metadata)

    monkeypatch.setattr(ForwardEuler, "_bind", lambda *args: Stepper(j.new_tensor(0.25)))
    with ThreadPoolExecutor(max_workers=1) as producer:
        future = producer.submit(
            search,
            j,
            model=MODEL,
            integrator=ForwardEuler(0.25),
            num_steps=9,
            seed=1,
            compute_energy=False,
            flip_recording=FlipRecording(SlowWriter(tmp_path), 2, 0),
        )
        try:
            assert entered.wait(10), "Writer never received the first chunk"
            assert second_chunk.wait(10), "Integration did not overlap the writer"
            assert not overrun.wait(0.1), "Producer advanced past both occupied buffers"
        finally:
            release.set()
        future.result(timeout=10)
    assert events(tmp_path) == [
        (step, 0, spin, step * 0.25) for step in range(1, 10) for spin in range(2)
    ]


@pytest.mark.parametrize("metric", ["integration_steps", "ode_time"])
@pytest.mark.parametrize("stop_fraction", [0.5, None])
def test_stopping_during_burn_in_and_zero_budget(tmp_path, metric, stop_fraction):
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]] * 4, dtype=torch.float64)
    for steps in (0, 20):
        directory = tmp_path / str(steps)
        directory.mkdir()
        result = search(
            j,
            model=MODEL,
            integrator=ForwardEuler(0.1),
            num_steps=steps,
            seed=1,
            target_energy=torch.full((4,), 1e9, dtype=torch.float64),
            stop_fraction=stop_fraction,
            time_metric=metric,
            stop_when_all_solved=True,
            flip_recording=FlipRecording(SparseFlipWriter(directory), 3, 5),
        )
        assert result.executed_steps == 0
        assert result.stop_reason == (
            "all_instances_solved" if stop_fraction is None else "target_established"
        )
        assert events(directory) == []
        assert (read_observation(directory)["observed_steps"] == 0).all()


@pytest.mark.parametrize("save_couplings", [False, True])
def test_sk_does_not_call_energy(tmp_path, monkeypatch, save_couplings):
    module = importlib.import_module("dense_ising_dynamics.dynamics._search")

    def forbidden(*args, **kwargs):
        raise AssertionError("Energy must not be evaluated")

    monkeypatch.setattr(module, "_discrete_energy", forbidden)
    location = run(
        RunConfig(
            ensemble="gaussian_sk",
            num_nodes=4,
            batch_size=2,
            num_steps=8,
            save_couplings=save_couplings,
            burn_in_steps=2,
            chunk_steps=3,
            device="cpu",
            output_root=tmp_path,
            show_progress=False,
        )
    )
    assert json.loads((location / "complete.json").read_text())["executed_steps"] == 8
    assert not list(location.glob("*coupling*"))


def test_workflow_defaults_cli_dry_run_and_exclusive_outputs(tmp_path):
    config = RunConfig(output_root=tmp_path, run_name="test", device="cpu", show_progress=False)
    assert (config.num_steps, config.dtype, config.burn_in_steps) == (50_000, "float64", 500)
    updated, dry = parse_args(config, ["--retirement-interval", "none", "--dry-run"])
    assert updated.retirement_interval is None and dry
    preview(config)
    assert not list(tmp_path.iterdir())
    small = replace(config, num_nodes=4, batch_size=2, num_steps=5, burn_in_steps=1, chunk_steps=2)
    location = run(small)
    assert (location / "initial.pt").exists()
    with pytest.raises(FileExistsError):
        run(small)
    for bad in (replace(config, chunk_steps=0), replace(config, burn_in_steps=-1)):
        with pytest.raises(ValueError):
            resolve(bad)


def test_interrupted_prefix_and_writer_failure(tmp_path):
    class FailingWriter(SparseFlipWriter):
        injected = False

        def write_chunk(self, *args):
            if self.chunk_count == 1 and not self.injected:
                self.injected = True
                raise OSError("injected disk failure")
            super().write_chunk(*args)

    j = torch.tensor([[[0.0, -1.0], [-1.0, 0.0]]], dtype=torch.float64)
    sink = FailingWriter(tmp_path)
    with pytest.raises(OSError, match="injected"):
        search(
            j,
            model=MODEL,
            integrator=ForwardEuler(0.5),
            num_steps=12,
            seed=1,
            compute_energy=False,
            flip_recording=FlipRecording(sink, 3, 0),
        )
    assert sink.chunk_count == 1
    assert read_observation(tmp_path)["covered_through_step"] == 3
    assert not (tmp_path / "observation.pt").exists()
    (tmp_path / "chunks" / ".00000001.pending").mkdir()
    assert all(event[0] <= 3 for event in events(tmp_path))


def test_dense_shards_are_lossless_and_bounded(tmp_path):
    sink = SparseFlipWriter(tmp_path, shard_bytes=200)
    sink.initialize({"num_nodes": 9})
    packed = torch.tensor([255, 1], dtype=torch.uint8).expand(5000, 2, 2).clone()
    times = torch.arange(5000, dtype=torch.float64)[:, None].expand(5000, 2)
    sink.write_chunk(packed, times, 1, {})
    decoded = events(tmp_path)
    assert len(decoded) == 5000 * 2 * 9
    assert decoded[0] == (1, 0, 0, 0.0)
    assert decoded[-1] == (5000, 1, 8, 4999.0)
    for shard in iter_flip_chunks(tmp_path):
        payload_bytes = sum(
            value.numel() * value.element_size()
            for value in shard.values()
            if isinstance(value, torch.Tensor)
        )
        # Each group uses 28 bytes plus four per spin; offsets include one
        # additional int64 sentinel. A shard may contain one full decode block.
        assert payload_bytes <= 4096 * (28 + 9 * 4) + 8


def test_numerical_failure_does_not_commit_invalid_chunk(tmp_path, monkeypatch):
    from dense_ising_dynamics.dynamics._integrators import _FixedStep

    original = _FixedStep.advance
    calls = 0

    def advance(self, model, state):
        nonlocal calls
        dt = original(self, model, state)
        calls += 1
        if calls == 5:
            self.failed.fill_(True)
        return dt

    monkeypatch.setattr(_FixedStep, "advance", advance)
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)
    with pytest.raises(FloatingPointError):
        search(
            j,
            model=MODEL,
            integrator=ForwardEuler(0.1),
            num_steps=10,
            seed=1,
            compute_energy=False,
            flip_recording=FlipRecording(SparseFlipWriter(tmp_path), 3, 0),
        )
    assert read_observation(tmp_path)["covered_through_step"] == 3


def test_invalid_energy_and_recording_options(tmp_path):
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)
    kwargs = {"model": MODEL, "integrator": ForwardEuler(0.1), "num_steps": 0, "seed": 1}
    with pytest.raises(ValueError, match="energy measurements"):
        search(j, **kwargs, compute_energy=False, track_best=True)
    with pytest.raises(ValueError, match="requires target"):
        search(j, **kwargs, stop_when_all_solved=True)
    with pytest.raises(ValueError, match="exactly one"):
        search(
            j,
            **{**kwargs, "model": replace(MODEL, chi=(0.0, 0.1))},
            flip_recording=FlipRecording(SparseFlipWriter(tmp_path)),
        )


def test_zero_sign_convention_and_first_update(tmp_path):
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)
    # One Euler update reaches exactly zero for both spins: only - -> 0 flips.
    search(
        j,
        model=replace(MODEL, kappa=0.0, gamma=0.0),
        integrator=ForwardEuler(1.0),
        num_steps=3,
        seed=1,
        initial_state={"spins": j.new_tensor([[-0.5, 0.5]])},
        compute_energy=False,
        flip_recording=FlipRecording(SparseFlipWriter(tmp_path), 1, 0),
    )
    assert events(tmp_path) == [(1, 0, 0, 1.0)]


@pytest.mark.parametrize("metric,endpoint", [("integration_steps", 2), ("ode_time", 10)])
def test_recording_preserves_ode_coverage_stopping(tmp_path, monkeypatch, metric, endpoint):
    from dense_ising_dynamics.dynamics._integrators import _FixedStep

    arrivals = torch.tensor([1, 2, 3, -1])
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]] * 4, dtype=torch.float64)
    initial = torch.tensor([[[1.0, -1.0]]] * 4, dtype=torch.float64).reshape(1, 4, 2)

    class Stepper(_FixedStep):
        step = 0

        def advance(self, dynamics, state):
            self.step += 1
            state["spins"][..., 1] = torch.where(
                (arrivals >= 0) & (arrivals <= self.step), 1.0, -1.0
            )
            return j.new_tensor([[10.0, 10.0, 1.0, 1.0]])

    monkeypatch.setattr(ForwardEuler, "_bind", lambda *args: Stepper(j.new_tensor(0.1)))
    result = search(
        j,
        model=MODEL,
        integrator=ForwardEuler(0.1),
        num_steps=30,
        seed=1,
        initial_state={"spins": initial},
        target_energy=torch.full((4,), -1.0, dtype=torch.float64),
        time_metric=metric,
        stop_check_interval=1,
        flip_recording=FlipRecording(SparseFlipWriter(tmp_path), 4, 0),
    )
    assert result.executed_steps == endpoint
    assert events(tmp_path) == (
        [(1, 0, 1, 10.0), (2, 1, 1, 20.0)] + ([(3, 2, 1, 3.0)] if metric == "ode_time" else [])
    )
    assert read_observation(tmp_path)["covered_through_step"] == endpoint


def test_interruption_keeps_only_committed_prefix(tmp_path):
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)

    def interrupt(progress):
        if progress.step >= 5:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        search(
            j,
            model=MODEL,
            integrator=ForwardEuler(0.1),
            num_steps=10,
            seed=1,
            target_energy=torch.tensor([-1e9], dtype=torch.float64),
            stop_fraction=None,
            stop_check_interval=1,
            progress_callback=interrupt,
            progress_interval_seconds=1e-12,
            flip_recording=FlipRecording(SparseFlipWriter(tmp_path), 3, 0),
        )
    assert read_observation(tmp_path)["covered_through_step"] == 3
    assert not (tmp_path / "observation.pt").exists()


def test_buffer_capacity_is_independent_of_long_budget(tmp_path):
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)
    capacities = []
    for budget in (10, 30):
        directory = tmp_path / str(budget)
        directory.mkdir()
        search(
            j,
            model=MODEL,
            integrator=ForwardEuler(0.1),
            num_steps=budget,
            seed=1,
            compute_energy=False,
            flip_recording=FlipRecording(SparseFlipWriter(directory), 4, 2),
        )
        initial = torch.load(directory / "initial.pt", weights_only=True)
        capacities.append(initial["host_buffer_bytes"])
    assert capacities == [2 * 4 * (1 + 8)] * 2


@pytest.mark.parametrize(
    "exception,status", [(OSError, "failed"), (KeyboardInterrupt, "interrupted")]
)
def test_workflow_failure_status_and_preserved_prefix(tmp_path, monkeypatch, exception, status):
    original = SparseFlipWriter.write_chunk

    def fail_second(self, *args):
        if self.chunk_count == 1:
            raise exception("test interruption")
        original(self, *args)

    monkeypatch.setattr(SparseFlipWriter, "write_chunk", fail_second)
    with pytest.raises(exception):
        run(
            RunConfig(
                ensemble="gaussian_sk",
                num_nodes=4,
                batch_size=2,
                num_steps=10,
                burn_in_steps=0,
                chunk_steps=3,
                device="cpu",
                output_root=tmp_path,
                show_progress=False,
            )
        )
    location = next(tmp_path.rglob("config.json")).parent
    assert json.loads((location / "failed.json").read_text())["status"] == status
    assert not (location / "complete.json").exists()
    assert read_observation(location)["covered_through_step"] == 3


def test_generation_failure_has_no_published_observation(tmp_path, monkeypatch):
    module = importlib.import_module("dense_ising_dynamics.activity.runner")

    def fail_generation(*args):
        raise RuntimeError("injected generation failure")

    monkeypatch.setattr(module, "generate_batch", fail_generation)
    with pytest.raises(RuntimeError, match="generation failure"):
        run(RunConfig(device="cpu", output_root=tmp_path, show_progress=False))
    location = next(tmp_path.rglob("config.json")).parent
    assert (location / "failed.json").exists()
    assert not (location / "chunks").exists()
    assert read_observation(location) is None
    assert list(iter_flip_chunks(location)) == []
    # A mistyped run path must still fail rather than appear to be an empty run.
    with pytest.raises(FileNotFoundError):
        read_observation(location / "missing-run")
