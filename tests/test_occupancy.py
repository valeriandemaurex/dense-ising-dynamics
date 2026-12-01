"""Exact post-hit accounting on prescribed trajectories and small real studies."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from dense_ising_dynamics._workflow import write_csv
from dense_ising_dynamics.dynamics import (
    AdaptiveEuler,
    BaselineSpinMemory,
    ForwardEuler,
    Recording,
    search,
)
from dense_ising_dynamics.dynamics._integrators import _FixedStep
from dense_ising_dynamics.dynamics._occupancy import _OccupancyRecorder, _pack
from dense_ising_dynamics.instances import generate_wpe
from dense_ising_dynamics.study.config import RunConfig, parse_args, resolve
from dense_ising_dynamics.study.occupancy import measurements, summarize_occupancy
from dense_ising_dynamics.study.runner import preview, run

ROOT = Path(__file__).resolve().parents[1]


def prescribed(monkeypatch, states, dts, *, device="cpu", **overrides):
    states = torch.tensor(states, dtype=torch.float64, device=device)
    dts = torch.tensor(dts, dtype=torch.float64, device=device)
    b, n = states.shape[1:]
    # One ferromagnetic edge, other spins free: exactly known extra ground states.
    j = torch.zeros((b, n, n), dtype=torch.float64, device=device)
    j[:, 0, 1] = j[:, 1, 0] = 1

    class Stepper(_FixedStep):
        step = 0

        def advance(self, model, state):
            self.step += 1
            state["spins"].copy_(states[self.step][None])
            return dts[self.step - 1].expand(1, b)

    monkeypatch.setattr(ForwardEuler, "_bind", lambda *args: Stepper(j.new_tensor(0.1)))
    options = {
        "model": BaselineSpinMemory(
            chi=0.0, kappa=1.0, gamma=0.02, delta=0.04, eta=1.0, zeta=0.0, rho=0.0
        ),
        "integrator": ForwardEuler(0.1),
        "num_steps": len(states) - 1,
        "seed": 0,
        "target_energy": torch.full((b,), -1.0, dtype=torch.float64, device=device),
        "planted_spins": torch.ones((b, n), dtype=torch.int8, device=device),
        "stop_fraction": None,
        "ground_state_occupancy": True,
        "initial_state": {"spins": states[0]},
        "stop_check_interval": 3,
    }
    options.update(overrides)
    result = search(j, **options)
    data = result.ground_state_occupancy
    if data is not None:
        data.update(
            first_hit_step=result.first_hit_step[0].cpu(),
            first_hit_time=result.first_hit_time[0].cpu(),
            final_step=result.executed_steps,
            final_time=result.checked_time[0].cpu(),
        )
    return result


PLUS, MINUS, A, B, OUT = [1, 1, 1], [-1, -1, -1], [1, 1, -1], [-1, -1, 1], [1, -1, 1]


@pytest.mark.parametrize(
    "sequence,entries,exits",
    [
        ([OUT, PLUS, PLUS, PLUS], [1, 0, 0], 0),
        ([PLUS, OUT, PLUS, OUT, PLUS], [3, 0, 0], 2),
        ([PLUS, OUT, MINUS, OUT, PLUS], [2, 1, 0], 2),
        ([OUT, A, B, OUT, B, MINUS], [0, 0, 2], 1),
        ([PLUS, MINUS, A], [1, 0, 0], 0),
        ([OUT, OUT, PLUS], [1, 0, 0], 0),
        ([PLUS], [1, 0, 0], 0),
        ([MINUS], [0, 1, 0], 0),
        ([A], [0, 0, 1], 0),
        ([OUT], [0, 0, 0], 0),
        ([OUT, OUT, OUT], [0, 0, 0], 0),
        ([PLUS, OUT], [1, 0, 0], 1),
    ],
)
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_hits_require_an_observed_escape(monkeypatch, sequence, entries, exits, device):
    result = prescribed(
        monkeypatch, [[s] for s in sequence], [0.5] * (len(sequence) - 1), device=device
    )
    data = result.ground_state_occupancy
    assert data["format_version"] == 2
    assert data["entry_counts"].dtype == data["exit_counts"].dtype == torch.int64
    assert data["entry_counts"].device.type == data["exit_counts"].device.type == "cpu"
    assert data["entry_counts"].tolist() == [entries]
    assert data["exit_counts"].tolist() == [exits]
    assert sum(entries) - exits == int(sequence[-1] != OUT)
    assert result.history is None
    summary, rows = summarize_occupancy(data)
    assert summary["total_ground_state_hits"] == sum(entries)
    assert summary["total_ground_state_returns"] == max(sum(entries) - 1, 0)
    assert summary["total_ground_state_exits"] == exits
    assert list(summary["total_ground_state_entries_by_category"].values()) == entries
    assert rows[0]["occupancy_ground_state_hits"] == sum(entries)
    assert rows[0]["occupancy_ground_state_returns"] == max(sum(entries) - 1, 0)
    assert rows[0]["occupancy_ground_state_exits"] == exits
    for category, count in zip(("planted_plus", "planted_minus", "other"), entries):
        assert rows[0][f"occupancy_entries_{category}"] == count


def test_legacy_visit_counts_are_unavailable(monkeypatch, tmp_path):
    data = prescribed(monkeypatch, [[PLUS, OUT], [OUT, OUT], [PLUS, OUT]], [1, 1])
    current = data.ground_state_occupancy
    legacy = {k: v for k, v in current.items() if k not in ("entry_counts", "exit_counts")}
    legacy["format_version"] = 1
    summary, rows = summarize_occupancy(legacy)
    new_summary, new_rows = summarize_occupancy(current)
    for key in (
        "total_ground_state_hits",
        "total_ground_state_returns",
        "total_ground_state_exits",
    ):
        assert summary[key] is None
    assert all(v is None for v in summary["total_ground_state_entries_by_category"].values())
    assert summary["metrics"] == new_summary["metrics"]
    for old, new in zip(rows, new_rows):
        for key in new:
            if key.startswith(("occupancy_ground_state_", "occupancy_entries_")):
                assert old[key] is None
            else:
                assert old[key] == new[key]
    write_csv(tmp_path / "legacy.csv", rows)
    with (tmp_path / "legacy.csv").open() as stream:
        saved_rows = list(csv.DictReader(stream))
    assert all(r["occupancy_ground_state_hits"] == "" for r in saved_rows)
    assert json.loads(json.dumps(summary))["total_ground_state_hits"] is None


def test_exact_categories_switches_catalogue_and_clocks(monkeypatch):
    sequence = [OUT, PLUS, PLUS, OUT, MINUS, A, B, A, OUT, PLUS, MINUS]
    r = prescribed(monkeypatch, [[s] for s in sequence], list(range(1, 11)))
    data = r.ground_state_occupancy
    assert r.first_hit_step.tolist() == [[1]]
    assert data["category_steps"].tolist() == [[3, 1, 3, 2]]
    assert data["category_time"].tolist() == [[15, 5, 21, 13]]
    assert data["visited_parities"].tolist() == [[True, True]]
    assert data["parity_switches"].tolist() == [3]
    assert data["entry_counts"].tolist() == [[2, 1, 0]]
    assert data["exit_counts"].tolist() == [2]
    assert data["state_category"].tolist() == [0, 1, 2, 2]
    state_totals = {
        bytes(p): (s, t)
        for p, s, t in zip(
            data["state_packed"].tolist(), data["state_steps"].tolist(), data["state_time"].tolist()
        )
    }
    assert state_totals[bytes(_pack(torch.tensor(A)).tolist())] == (2, 14.0)
    assert state_totals[bytes(_pack(torch.tensor(B)).tolist())] == (1, 7.0)
    torch.testing.assert_close(
        data["category_time"].sum(-1), r.checked_time[0] - r.first_hit_time[0]
    )
    assert data["state_steps"].sum() == data["category_steps"][:, :3].sum()
    assert data["state_time"].sum() == data["category_time"][:, :3].sum()
    summary, rows = summarize_occupancy(data)
    assert summary["distinct_state_counts"]["more_than_two"] == 1
    assert rows[0]["occupancy_ode_time_ground_state_fraction"] == pytest.approx(41 / 54)
    assert rows[0]["occupancy_ode_time_dominant_state_share"] == pytest.approx(15 / 41)
    assert rows[0]["occupancy_ode_time_parity_balance"] == 0.5


@pytest.mark.parametrize("steps", [0, 1, 127, 128, 129, 257])
def test_blocks_initial_final_and_unsolved(monkeypatch, steps):
    states = [[A, OUT, OUT, PLUS] for _ in range(steps + 1)]
    states[-1] = [B, PLUS, OUT, MINUS]
    r = prescribed(monkeypatch, states, [2.0] * steps)
    data = r.ground_state_occupancy
    distinct, metrics = measurements(data)
    assert distinct.tolist() == ([1, 1, 0, 1] if steps == 0 else [2, 1, 0, 2])
    assert data["category_steps"].sum(-1).tolist() == [steps, 0, 0, steps]
    assert data["category_time"].sum(-1).tolist() == [2 * steps, 0, 0, 2 * steps]
    summary, rows = summarize_occupancy(data)
    assert summary["unsolved_count"] == 1
    assert summary["zero_followup_solved_count"] == (3 if steps == 0 else 1)
    assert rows[1]["occupancy_integration_steps_ground_state_fraction"] is None
    assert rows[2]["occupancy_integration_steps_followup"] is None
    assert torch.isnan(metrics["ode_time"]["ground_state_fraction"][1:3]).all()
    final_b = data["state_packed"] == _pack(torch.tensor(B))
    mask = final_b.all(-1) & (data["state_instance"] == 0)
    assert data["state_steps"][mask].tolist() == [0]


def test_equal_instance_and_pooled_means_differ(monkeypatch):
    states = [[PLUS, OUT], [OUT, OUT], [OUT, PLUS], [OUT, PLUS]]
    data = prescribed(monkeypatch, states, [1, 1, 1]).ground_state_occupancy
    summary, _ = summarize_occupancy(data)
    for metric in summary["metrics"].values():
        assert metric["mean_ground_state_fraction"] == pytest.approx(2 / 3)
        assert metric["pooled_ground_state_fraction"] == 0.5


def test_every_interval_no_host_reads_except_block_flush(monkeypatch):
    recorder = _OccupancyRecorder(torch.ones((2, 9), dtype=torch.int8))
    original = torch.Tensor.item

    def forbidden(*args, **kwargs):
        raise AssertionError("Per-step host synchronization")

    monkeypatch.setattr(torch.Tensor, "item", forbidden)
    for _ in range(127):
        recorder.observe(
            torch.ones((1, 2, 9), dtype=torch.int8), torch.ones((1, 2), dtype=torch.bool)
        )
        recorder.advance(torch.tensor(0.25))
    monkeypatch.setattr(torch.Tensor, "item", original)
    data = recorder.finish()
    assert data["category_time"][:, 0].tolist() == [31.75, 31.75]
    assert data["state_packed"].tolist() == [[255, 1], [255, 1]]
    assert data["entry_counts"].tolist() == [[1, 0, 0], [1, 0, 0]]
    assert data["exit_counts"].tolist() == [0, 0]


@pytest.mark.parametrize(
    "integrator", [ForwardEuler(0.03), AdaptiveEuler(0.01, 0.0, 1e-12, 1e-4, 0.5)]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("with_history", [False, True])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_real_dynamics_unchanged(integrator, dtype, with_history, device):
    batch = generate_wpe(num_spins=5, batch_size=3, alpha=1.0, seed=3, dtype=dtype, device=device)
    opts = {
        "model": BaselineSpinMemory(
            chi=0.0, kappa=1.0, gamma=0.02, delta=0.04, eta=1.0, zeta=0.0, rho=0.0
        ),
        "integrator": integrator,
        "num_steps": 15,
        "seed": 4,
        "target_energy": batch.planted_energy,
        "planted_spins": batch.planted_spins,
        "stop_fraction": None,
        "accumulate_time": True,
        "track_best": True,
        "record_best_spins": True,
        "initial_state": {"spins": batch.planted_spins.to(dtype)},
    }
    if with_history:
        opts["recording"] = Recording(interval=1, spins="all", memories="all")
    plain = search(batch.couplings, **opts)
    tracked = search(batch.couplings, **opts, ground_state_occupancy=True)
    for key in ("first_hit_step", "first_hit_time", "checked_time", "best_energy", "best_spins"):
        torch.testing.assert_close(getattr(plain, key), getattr(tracked, key), rtol=0, atol=0)
    if with_history:
        for key in ("spins", "memories", "time"):
            torch.testing.assert_close(
                getattr(plain.history, key), getattr(tracked.history, key), rtol=0, atol=0
            )
    else:
        assert tracked.history is None
    torch.testing.assert_close(
        tracked.ground_state_occupancy["category_time"].sum(-1), tracked.checked_time[0].cpu()
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"stop_fraction": 0.5},
        {"planted_spins": None},
        {"target_energy": None},
        {"retirement_interval": 10},
        {"stop_when_all_solved": True},
    ],
)
def test_search_validation(monkeypatch, overrides):
    with pytest.raises(ValueError, match="Occupancy requires"):
        prescribed(monkeypatch, [[PLUS]], [], **overrides)


def test_study_validation_cli_and_preview(tmp_path):
    default = RunConfig()
    assert not default.ground_state_occupancy
    cfg, dry = parse_args(
        default,
        ["--ground-state-occupancy", "--stop-mode", "budget", "--sample-count", "0", "--dry-run"],
    )
    assert dry and cfg.ground_state_occupancy
    resolved = resolve(cfg)
    assert resolved.recording is None
    payload = preview(replace(cfg, output_root=tmp_path), project_root=ROOT)
    assert payload["maximum_recorded_snapshots"] == 0
    assert not list(tmp_path.iterdir())
    for bad in (replace(cfg, ensemble="gaussian_sk"), replace(cfg, stop_mode="fraction")):
        with pytest.raises(ValueError, match="requires WPE"):
            resolve(bad)
    off, _ = parse_args(cfg, ["--no-ground-state-occupancy"])
    assert not off.ground_state_occupancy


@pytest.mark.parametrize("tolerance", [1e-7, 1e9])
@pytest.mark.parametrize("generate_plots", [False, True])
def test_study_artifacts_and_figures_without_trajectories(tmp_path, tolerance, generate_plots):
    cfg = RunConfig(
        num_nodes=5,
        batch_size=3,
        num_steps=4,
        dtype="float64",
        device="cpu",
        ground_state_occupancy=True,
        stop_mode="budget",
        sample_count=0,
        spin_count=0,
        memory_count=0,
        energy_tolerance=tolerance,
        show_progress=False,
        generate_plots=generate_plots,
        output_root=tmp_path,
        run_name="occupancy",
    )
    location = run(cfg, project_root=ROOT)
    assert not (location / "trajectories.pt").exists()
    data = torch.load(location / "ground_state_occupancy.pt", weights_only=True)
    summary = json.loads((location / "summary.json").read_text())
    assert summary["ground_state_occupancy"] == summarize_occupancy(data)[0]
    assert len(list((location / "figures").glob("occupancy_*.png"))) == (8 if generate_plots else 0)
    assert data["format_version"] == 2
    with (location / "instances.csv").open() as stream:
        csv_rows = list(csv.DictReader(stream))
    hits = data["entry_counts"].sum(-1)
    for i, row in enumerate(csv_rows):
        assert int(row["occupancy_ground_state_hits"]) == int(hits[i])
        assert int(row["occupancy_ground_state_returns"]) == int(
            hits[i] - (data["first_hit_step"][i] >= 0).to(torch.int64)
        )
        assert int(row["occupancy_ground_state_exits"]) == int(data["exit_counts"][i])
        for c, category in enumerate(("planted_plus", "planted_minus", "other")):
            assert int(row[f"occupancy_entries_{category}"]) == int(data["entry_counts"][i, c])
    records = torch.load(location / "records.pt", weights_only=True)
    assert "ground_state_occupancy" not in records
    assert "planted_match" in records
    assert "occupancy_ode_time_ground_state_fraction" in (location / "instances.csv").read_text()
    with pytest.raises(FileExistsError):
        run(cfg, project_root=ROOT)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_other_states_across_flush(monkeypatch):
    states = [[A, B] for _ in range(130)]
    states[-1] = [B, PLUS]
    data = prescribed(monkeypatch, states, [0.25] * 129, device="cuda").ground_state_occupancy
    assert data["category_steps"][:, 2].tolist() == [129, 129]
    assert data["category_time"][:, 2].tolist() == [32.25, 32.25]
    assert measurements(data)[0].tolist() == [2, 2]


def test_energy_rule_remains_primary():
    recorder = _OccupancyRecorder(torch.ones((1, 3), dtype=torch.int8))
    recorder.observe(torch.tensor([[PLUS]]), torch.tensor([[False]]))
    recorder.advance(torch.tensor(2.0))
    recorder.observe(torch.tensor([[A]]), torch.tensor([[True]]))
    recorder.advance(torch.tensor(3.0))
    recorder.observe(torch.tensor([[MINUS]]), torch.tensor([[False]]))
    recorder.advance(torch.tensor(5.0))
    data = recorder.finish()
    assert data["category_steps"].tolist() == [[0, 0, 1, 1]]
    assert data["category_time"].tolist() == [[0.0, 0.0, 3.0, 5.0]]
    assert data["visited_parities"].tolist() == [[False, False]]
    assert data["state_category"].tolist() == [2]


def test_multiple_configurations_rejected(monkeypatch):
    model = BaselineSpinMemory(
        chi=[0.0, 0.5], kappa=1.0, gamma=0.02, delta=0.04, eta=1.0, zeta=0.0, rho=0.0
    )
    with pytest.raises(ValueError, match="single configuration"):
        prescribed(monkeypatch, [[PLUS]], [], model=model)


def reference_occupancy(signs, success, target, durations):
    """Scalar oracle over full endpoint histories, independent of recorder packing."""
    endpoints, batch, _ = signs.shape
    counts = [[0] * 4 for _ in range(batch)]
    times = [[0.0] * 4 for _ in range(batch)]
    active, last = [False] * batch, [None] * batch
    switches, visited = [0] * batch, [[False, False] for _ in range(batch)]
    previous_success = [False] * batch
    entries, exits = [[0] * 3 for _ in range(batch)], [0] * batch
    states = {}
    for step in range(endpoints):
        for instance in range(batch):
            state = tuple(signs[step, instance].tolist())
            planted = tuple(target[instance].tolist())
            category = 3
            if success[step, instance]:
                category = (
                    0 if state == planted else 1 if state == tuple(-s for s in planted) else 2
                )
            active[instance] |= category < 3
            successful = category < 3
            if successful and not previous_success[instance]:
                entries[instance][category] += 1
            elif previous_success[instance] and not successful:
                exits[instance] += 1
            previous_success[instance] = successful
            if category < 2:
                visited[instance][category] = True
                switches[instance] += int(last[instance] not in (None, category))
                last[instance] = category
            if category < 3:
                total = states.setdefault((instance, state), [0, 0.0])
                if step < endpoints - 1:
                    total[0] += 1
                    total[1] += float(durations[step, instance])
            if step < endpoints - 1 and active[instance]:
                counts[instance][category] += 1
                times[instance][category] += float(durations[step, instance])
    return counts, times, switches, visited, states, entries, exits


def assert_reference_occupancy(data, expected):
    counts, times, switches, visited, states, entries, exits = expected
    assert data["entry_counts"].tolist() == entries
    assert data["exit_counts"].tolist() == exits
    assert data["category_steps"].tolist() == counts
    torch.testing.assert_close(
        data["category_time"], torch.tensor(times, dtype=torch.float64), rtol=1e-12, atol=1e-10
    )
    assert data["parity_switches"].tolist() == switches
    assert data["visited_parities"].tolist() == visited
    observed = {}
    for instance, packed, count, duration in zip(
        data["state_instance"].tolist(),
        data["state_packed"].tolist(),
        data["state_steps"].tolist(),
        data["state_time"].tolist(),
    ):
        spins = tuple(
            1 if packed[j // 8] & (1 << (j % 8)) else -1 for j in range(data["num_spins"])
        )
        key = (instance, spins)
        assert key not in observed
        observed[key] = (count, duration)
        for bit in range(data["num_spins"], 8 * len(packed)):
            assert not packed[bit // 8] & (1 << (bit % 8))
    assert observed.keys() == states.keys()
    for key, (count, duration) in observed.items():
        assert count == states[key][0]
        assert duration == pytest.approx(states[key][1], rel=1e-12, abs=1e-10)


@pytest.mark.parametrize("num_spins", [9, 800])
def test_long_catalogue_matches_scalar_reference(num_spins):
    rng = torch.Generator().manual_seed(42)
    batch, steps = 5, 600
    target = (2 * torch.randint(2, (batch, num_spins), generator=rng) - 1).to(torch.int8)
    target[:, 1] = target[:, 0]
    signs = target[None].expand(steps + 1, batch, num_spins).clone()
    for step in range(steps + 1):
        for instance in range(batch):
            mode = (step // (instance + 1) + instance) % 4
            if mode == 1:
                signs[step, instance] = -target[instance]
            if mode == 2:
                signs[step, instance, 2 + (step * 13 + instance) % (num_spins - 2)] *= -1
            if mode == 3:
                signs[step, instance, 0] *= -1
    signs[:7, 0] = target[0]
    signs[:7, 0, 0] *= -1
    signs[:, 3] = target[3]
    signs[:, 3, 0] *= -1  # Never solves.
    signs[:, 4] = target[4]
    signs[:-1, 4, 0] *= -1  # Solves only at the final endpoint.
    # Exact ground states of a single ferromagnetic edge; all other spins are free.
    success = signs[:, :, 0] == signs[:, :, 1]
    durations = (torch.arange(steps * batch).reshape(steps, batch) % 4 + 1).double() / 4
    recorder = _OccupancyRecorder(target)
    for step in range(steps + 1):
        recorder.observe(signs[step][None], success[step][None])
        if step < steps:
            recorder.advance(durations[step][None])
    assert_reference_occupancy(
        recorder.finish(), reference_occupancy(signs, success, target, durations)
    )


@pytest.mark.parametrize(
    "integrator", [ForwardEuler(0.5), AdaptiveEuler(0.01, 0.0, 1e-12, 1e-4, 0.5)]
)
def test_real_post_hit_excursions_match_independent_history(integrator):
    batch = generate_wpe(
        num_spins=12, batch_size=4, alpha=1.0, seed=33, dtype=torch.float64, device="cpu"
    )
    options = {
        "model": BaselineSpinMemory(
            chi=0.0, kappa=1.0, gamma=0.02, delta=1.0, eta=1.0, zeta=0.0, rho=0.5
        ),
        "integrator": integrator,
        "num_steps": 2000,
        "seed": 1,
        "target_energy": batch.planted_energy,
        "planted_spins": batch.planted_spins,
        "stop_fraction": None,
        "recording": Recording(interval=1, spins="all"),
    }
    plain = search(batch.couplings, **options)
    tracked = search(batch.couplings, **options, ground_state_occupancy=True)
    assert torch.equal(plain.history.spins, tracked.history.spins)
    signs = torch.where(plain.history.spins[:, 0] >= 0, 1, -1).to(torch.int8)
    # Independent edge sum instead of the search's batched quadratic form.
    energies = torch.zeros(signs.shape[:2], dtype=torch.float64)
    for i in range(12):
        for j in range(i + 1, 12):
            energies -= batch.couplings[None, :, i, j] * signs[:, :, i] * signs[:, :, j]
    success = energies - batch.planted_energy[None] < 1e-7
    durations = torch.diff(plain.history.time[:, 0], dim=0)
    data = tracked.ground_state_occupancy
    assert_reference_occupancy(
        data, reference_occupancy(signs, success, batch.planted_spins, durations)
    )
    if isinstance(integrator, ForwardEuler):
        assert success.any(0).all()
        assert data["category_steps"][:, 3].sum() > 0
        assert data["parity_switches"].sum() > 0


@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_strict_energy_boundary_and_zero_spin_sign(monkeypatch, direction):
    tolerance = torch.tensor(2.0, dtype=torch.float64)
    if direction:
        tolerance = tolerance.nextafter(torch.tensor(direction * torch.inf, dtype=torch.float64))
    result = prescribed(
        monkeypatch,
        [[OUT], [[0, 0, 0]], [OUT], [MINUS]],
        [1.0, 1.0, 1.0],
        energy_tolerance=float(tolerance),
    )
    # OUT has exactly gap=2; zero continuous spins map to +1 signs.
    assert result.first_hit_step.item() == (0 if direction > 0 else 1)
    expected = [[1, 0, 2, 0]] if direction > 0 else [[1, 0, 0, 1]]
    assert result.ground_state_occupancy["category_steps"].tolist() == expected


@pytest.mark.parametrize("steps", [0, 5])
def test_entirely_unsolved_batch_has_no_occupancy(monkeypatch, steps):
    result = prescribed(monkeypatch, [[OUT, OUT]] * (steps + 1), [0.5] * steps)
    data = result.ground_state_occupancy
    assert not data["category_steps"].any()
    assert data["state_packed"].shape == (0, 1)
    summary, rows = summarize_occupancy(data)
    assert summary["unsolved_count"] == 2
    for metric in summary["metrics"].values():
        assert metric["mean_ground_state_fraction"] is None
        assert metric["pooled_ground_state_fraction"] is None
        assert metric["mean_dominant_state_share"] is None
    assert all(row["occupancy_ode_time_followup"] is None for row in rows)
