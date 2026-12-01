"""Study measurements, saved artifacts, and interpretable figures on small cases."""

import json
import subprocess
import sys
from dataclasses import asdict, fields, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dense_ising_dynamics.dynamics import (
    AdaptiveEuler,
    BaselineSpinMemory,
    ForwardEuler,
    Recording,
    search,
    simulate,
)
from dense_ising_dynamics.dynamics._integrators import _FixedStep
from dense_ising_dynamics.dynamics._recording import _Recorder
from dense_ising_dynamics.instances import generate_gaussian_sk
from dense_ising_dynamics.scaling.config import RunConfig as ScalingConfig
from dense_ising_dynamics.scaling.config import resolve as resolve_scaling
from dense_ising_dynamics.study import RunConfig, parse_args, resolve
from dense_ising_dynamics.study.runner import run, summarize

ROOT = Path(__file__).resolve().parents[1]
MODEL = BaselineSpinMemory(chi=0.0, kappa=1.0, gamma=0.02, delta=0.04, eta=1.0, zeta=0.0, rho=0.0)
SMALL = RunConfig(
    num_nodes=6,
    batch_size=3,
    num_steps=7,
    spin_count=3,
    memory_count=4,
    device="cpu",
    show_progress=False,
    generate_plots=False,
)


def controlled(monkeypatch, signs, dts, **options):
    """Prescribed numerical states, with independently controlled trajectory clocks."""
    signs = torch.tensor(signs, dtype=torch.float64, device="cpu")
    dts = torch.tensor(dts, dtype=torch.float64, device="cpu")
    b = signs.shape[1]
    j = (
        torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64, device="cpu")
        .expand(b, 2, 2)
        .clone()
    )

    class Stepper(_FixedStep):
        step = 0

        def advance(self, model, state):
            self.step += 1
            state["spins"][..., 1] = signs[self.step]
            return dts[self.step - 1][None, :]

    monkeypatch.setattr(ForwardEuler, "_bind", lambda *args: Stepper(j.new_tensor(0.1)))
    initial = torch.stack((torch.ones_like(signs[0]), signs[0]), dim=-1)
    kwargs = {
        "target_energy": torch.full((b,), -1.0, dtype=torch.float64, device="cpu"),
        "num_steps": len(signs) - 1,
        "stop_check_interval": 1,
        "accumulate_time": True,
        "track_best": True,
    } | options
    return search(
        j,
        model=MODEL,
        integrator=ForwardEuler(0.1),
        seed=0,
        initial_state={"spins": initial},
        **kwargs,
    )


@pytest.mark.parametrize(
    "integrator", [ForwardEuler(0.03), AdaptiveEuler(0.05, 0.0, 1e-12, 1e-4, 0.3)]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_recorded_search_matches_simulation_and_interval_statistics(integrator, dtype):
    j = generate_gaussian_sk(num_spins=5, batch_size=3, dtype=dtype, device="cpu", seed=3).couplings
    kwargs = {"model": MODEL, "integrator": integrator, "num_steps": 7, "seed": 8}
    recording = Recording(
        3,
        spins=3,
        memories=4,
        continuous_energy=True,
        discrete_energy=True,
        instances=[2, 0],
        seed=7,
        destination="cpu",
        timestep=True,
    )
    bare = search(j, **kwargs)
    observed = search(j, **kwargs, recording=recording)
    simulation = simulate(j, **kwargs, recording=recording)
    dense = simulate(j, **kwargs, recording=replace(recording, interval=1))
    assert observed.best_time is not None and bare.best_time is None
    torch.testing.assert_close(observed.best_energy, bare.best_energy, rtol=0, atol=0)
    torch.testing.assert_close(observed.best_step, bare.best_step, rtol=0, atol=0)
    assert observed.history.steps.tolist() == [0, 3, 6, 7]
    for field in fields(simulation.history):
        value = getattr(simulation.history, field.name)
        if value is not None:
            torch.testing.assert_close(getattr(observed.history, field.name), value, equal_nan=True)
    h = observed.history
    for slot, (start, end) in enumerate(zip(h.steps[:-1], h.steps[1:]), start=1):
        actual = dense.history.timestep_mean[start + 1 : end + 1]
        torch.testing.assert_close(h.timestep_mean[slot], actual.mean(0))
        torch.testing.assert_close(h.timestep_min[slot], actual.amin(0))
        torch.testing.assert_close(h.timestep_max[slot], actual.amax(0))
    # Independent energy minimum and first occurrence, using all computed states.
    all_states = simulate(j, **kwargs, recording=Recording(1, discrete_energy=True))
    values, indices = all_states.history.discrete_energy.min(dim=0)
    torch.testing.assert_close(observed.best_energy, values)
    torch.testing.assert_close(observed.best_step, indices)
    expected_time = all_states.history.time.gather(0, indices[None, ...])[0]
    torch.testing.assert_close(observed.best_time, expected_time)


@pytest.mark.parametrize("interval", [1, 2, 10])
def test_transient_event_and_actual_final_snapshot(monkeypatch, interval):
    result = controlled(
        monkeypatch,
        [[-1, -1], [1, -1], [-1, -1], [-1, 1], [-1, -1]],
        [[0.1, 0.2]] * 4,
        stop_check_interval=3,
        recording=Recording(interval, spins="all", discrete_energy=True),
    )
    assert result.executed_steps == 3
    assert result.first_hit_step.tolist() == [[1, 3]]
    assert result.best_step.tolist() == [[1, 3]]
    assert result.history.steps[-1] == 3
    assert result.history.steps.unique().numel() == len(result.history.steps)
    assert result.history.spins[-1, 0, 0, 1] == -1  # Successful trajectory kept evolving.
    torch.testing.assert_close(result.best_time, torch.tensor([[0.1, 0.6]], dtype=torch.float64))


@pytest.mark.parametrize("metric,expected_steps", [("integration_steps", 1), ("ode_time", 3)])
def test_clock_recording_does_not_select_stopping_metric(monkeypatch, metric, expected_steps):
    result = controlled(
        monkeypatch,
        [[-1, -1, -1], [1, 1, -1], [1, 1, -1], [1, 1, 1]],
        [[10.0, 20.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
        time_metric=metric,
        recording=Recording(2, spins="all", timestep=True),
    )
    assert result.executed_steps == expected_steps
    assert result.stop_reason == "target_established"
    if metric == "ode_time":
        assert result.first_hit_time.tolist() == [[10.0, 20.0, 3.0]]


@pytest.mark.parametrize(
    "fraction,expected,reason",
    [(0.5, 1, "target_established"), (0.75, 3, "target_established"), (1.0, 4, "budget_exhausted")],
)
def test_requested_fraction_and_budget(monkeypatch, fraction, expected, reason):
    result = controlled(
        monkeypatch,
        [[1, -1, -1, -1], [1, 1, -1, -1], [1, 1, -1, -1], [1, 1, 1, -1], [1, 1, 1, -1]],
        [[1.0] * 4] * 4,
        stop_fraction=fraction,
        recording=Recording(2),
    )
    assert result.executed_steps == expected and result.stop_reason == reason
    assert result.first_hit_step[0, 0] == 0 and result.first_hit_time[0, 0] == 0


@pytest.mark.parametrize("metric", ["integration_steps", "ode_time"])
@pytest.mark.parametrize("initial_success", [False, True])
def test_wpe_budget_retains_events_and_evolves_after_success(monkeypatch, metric, initial_success):
    from dense_ising_dynamics.dynamics import _search

    signs = [[-1, -1], [1, -1], [-1, -1], [-1, 1], [-1, -1], [-1, -1]]
    if initial_success:
        signs[0] = [1, 1]
    options = {
        "time_metric": metric,
        "stop_check_interval": 2,
        "recording": Recording(3, spins="all", discrete_energy=True),
    }
    fraction = controlled(monkeypatch, signs, [[0.25, 0.5]] * 5, **options)
    assert fraction.executed_steps == (0 if initial_success else 2)
    assert fraction.stop_reason == "target_established"

    def no_threshold(*args):
        raise AssertionError("Budget mode evaluated a stopping threshold")

    monkeypatch.setattr(_search, "pooled_threshold", no_threshold)
    monkeypatch.setattr(_search, "best_threshold", no_threshold)
    events = []
    budget = controlled(
        monkeypatch,
        signs,
        [[0.25, 0.5]] * 5,
        stop_fraction=None,
        progress_callback=events.append,
        **options,
    )
    assert budget.executed_steps == 5 and budget.stop_reason == "budget_exhausted"
    assert budget.first_hit_step.tolist() == ([[0, 0]] if initial_success else [[1, 3]])
    assert budget.first_hit_time.tolist() == ([[0.0, 0.0]] if initial_success else [[0.25, 1.5]])
    assert budget.first_hit_energy.tolist() == [[-1.0, -1.0]]
    assert budget.first_hit_gap.tolist() == [[0.0, 0.0]]
    torch.testing.assert_close(budget.best_step, budget.first_hit_step)
    torch.testing.assert_close(budget.best_time, budget.first_hit_time)
    assert budget.checked_time.tolist() == [[1.25, 2.5]]
    assert budget.history.steps.tolist() == [0, 3, 5]
    assert budget.history.spins[-1, 0, :, 1].tolist() == [-1, -1]
    assert events[0].step == 0 and events[-1].step == 5
    assert events[-1].observed_solved == 2
    assert events[-1].status == "budget_exhausted"
    assert all(p.required_solved is None and not p.ode_pending for p in events)


def test_wpe_zero_budget_keeps_initial_success(monkeypatch):
    events = []
    result = controlled(
        monkeypatch,
        [[1]],
        [],
        stop_fraction=None,
        recording=Recording(3),
        progress_callback=events.append,
    )
    assert result.executed_steps == 0 and result.stop_reason == "budget_exhausted"
    assert result.first_hit_step.item() == 0 and result.first_hit_time.item() == 0
    assert result.history.steps.tolist() == [0]
    assert len(events) == 1 and events[0].status == "budget_exhausted"


def test_sk_full_budget_ties_and_initialization_only(monkeypatch):
    result = controlled(
        monkeypatch,
        [[-1], [1], [-1], [1]],
        [[0.2], [0.3], [0.4]],
        target_energy=None,
        recording=Recording(2, spins="all", timestep=True),
    )
    assert result.executed_steps == 3 and result.first_hit_step is None
    assert result.best_step.item() == 1 and result.best_time.item() == 0.2
    assert result.history.steps.tolist() == [0, 2, 3]
    zero = controlled(monkeypatch, [[1]], [], recording=Recording(10, timestep=True))
    assert zero.executed_steps == 0 and zero.history.steps.tolist() == [0]
    assert torch.isnan(zero.history.timestep_mean).all()
    assert zero.best_step.item() == 0 and zero.best_time.item() == 0


def test_growing_storage_does_not_reserve_budget_or_serialize_unused_slots():
    j = torch.zeros((1, 2, 2), device="cpu", dtype=torch.float64)
    state = {
        "spins": torch.ones((1, 1, 2), dtype=torch.float64),
        "memories": torch.zeros((1, 1, 2, 2), dtype=torch.float64),
    }
    recorder = _Recorder(Recording(1, spins="all"), j, state, 200_000_000)
    assert recorder.capacity <= 256
    for step in range(260):
        recorder.capture(state, torch.full((1, 1), float(step), dtype=torch.float64), step)
    history = recorder.history
    assert history.steps.tolist() == list(range(260))
    assert history.spins.untyped_storage().nbytes() == history.spins.numel() * 8


def test_defaults_seeds_cli_and_independent_selection():
    assert RunConfig().stop_mode == "fraction"
    study = resolve(replace(RunConfig(), device="cpu"))
    scaling = resolve_scaling(ScalingConfig(sizes=(100,), device="cpu"))
    assert asdict(study.model) == asdict(scaling.model)
    assert asdict(study.integrator) == asdict(scaling.integrator)
    assert study.seeds["instance"] == scaling.seeds[100]["instance"]
    assert study.seeds["initialization"] == scaling.seeds[100]["initialization"]
    assert study.instance_ids == resolve(replace(RunConfig(), device="cpu")).instance_ids
    other = resolve(replace(RunConfig(), device="cpu", recording_seed=22, sample_count=3))
    assert study.seeds["initialization"] == other.seeds["initialization"]
    cfg, dry = parse_args(
        SMALL,
        [
            "--instance-ids",
            "2,0",
            "--zoom-steps",
            "1,5",
            "--spin-count",
            "all",
            "--no-plots",
            "--stop-fraction",
            ".75",
            "--stop-mode",
            "budget",
            "--delta",
            "1.2",
            "--rho",
            "0.5",
            "--dry-run",
        ],
    )
    assert dry and not cfg.generate_plots and cfg.stop_fraction == 0.75
    assert cfg.stop_mode == "budget"
    assert cfg.delta == 1.2 and cfg.rho == 0.5
    assert resolve(cfg).model.rho == 0.5
    assert cfg.zoom_steps == (1, 5) and resolve(cfg).instance_ids == (2, 0)


@pytest.mark.parametrize(
    "change",
    [
        {"gamma": (0.01, 0.02)},
        {"rho": (0, 0.5)},
        {"rho": float("nan")},
        {"rho": -1e20},
        {"delta": 3, "rho": 0.5},
        {"delta": 0.5, "rho": -0.5},
        {"spin_count": 7},
        {"memory_count": 16},
        {"instance_ids": (1, 1)},
        {"stop_fraction": 0},
        {"stop_mode": "invalid"},
        {"recording_interval": 0},
        {"zoom_fraction": 0},
        {"zoom_steps": (2, 1)},
        {"sample_count": 4},
    ],
)
def test_invalid_settings(change):
    with pytest.raises((ValueError, TypeError)):
        resolve(replace(SMALL, **change))


@pytest.mark.parametrize("stop_mode", ["fraction", "budget"])
def test_dry_run_outside_repo_does_not_create_output(tmp_path, stop_mode):
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/dynamics/run_baseline_study.py"),
            "--dry-run",
            "--stop-mode",
            stop_mode,
            "--output-root",
            str(tmp_path / "unused"),
            "--branch-label",
            "test",
            "--device",
            "cpu",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    data = json.loads(completed.stdout)
    assert data["config"]["num_nodes"] == 100 and len(data["sampled_instance_ids"]) == 1
    assert data["stopping"]["mode"] == stop_mode
    assert "baseline_study" in data["output_directory"] and not (tmp_path / "unused").exists()


@pytest.mark.parametrize("ensemble", ["wpe", "gaussian_sk"])
@pytest.mark.parametrize("integrator", ["fixed", "adaptive"])
@pytest.mark.parametrize("stop_mode", ["fraction", "budget"])
@pytest.mark.parametrize("initial_success", [False, True])
def test_small_run_artifacts_and_no_overwrite(
    tmp_path, ensemble, integrator, stop_mode, initial_success
):
    cfg = replace(
        SMALL,
        ensemble=ensemble,
        integrator=integrator,
        stop_mode=stop_mode,
        delta=1.2,
        rho=0.5,
        energy_tolerance=1e6 if initial_success else 1e-7,
        stop_fraction=0.75,
        output_root=tmp_path,
        branch_label="codex/study-test",
        run_name="small",
        recording_interval=3,
    )
    location = run(cfg, project_root=ROOT)
    assert location.parts[-4:-2] == ("codex_study-test", "baseline_study")
    summary = json.loads((location / "summary.json").read_text())
    records = torch.load(location / "records.pt", weights_only=True)
    traces = torch.load(location / "trajectories.pt", weights_only=True)
    assert "couplings" not in records and "memories" not in records
    assert traces["memories"].shape[1:] == (1, 1, 4)
    assert traces["steps"][-1] == summary["executed_steps"]
    assert records["best_time"].shape == (1, cfg.batch_size)
    saved = json.loads((location / "config.json").read_text())
    assert saved["config"]["stop_mode"] == stop_mode
    assert saved["config"]["rho"] == 0.5 and saved["config"]["delta"] == 1.2
    if ensemble == "gaussian_sk" or stop_mode == "budget":
        assert summary["executed_steps"] == cfg.num_steps
        assert summary["stop_reason"] == "budget_exhausted"
        assert summary["stop_mode"] == "budget"
        assert traces["steps"].tolist() == [0, 3, 6, 7]
    elif initial_success:
        assert summary["executed_steps"] == 0
        assert summary["stop_reason"] == "target_established"
        assert summary["stop_mode"] == "fraction"
    if ensemble == "gaussian_sk":
        assert summary["executed_steps"] == cfg.num_steps
        assert "metrics" not in summary and "first_hit_step" not in records
    else:
        assert set(summary["metrics"]) == {"integration_steps", "ode_time"}
        for metric in summary["metrics"].values():
            assert metric["target"]["fraction"] == 0.75
            if initial_success:
                assert metric["target"] == {"fraction": 0.75, "resolved": True, "value": 0.0}
        if initial_success:
            assert summary["solved_count"] == cfg.batch_size
            assert records["first_hit_step"].tolist() == [[0] * cfg.batch_size]
    with pytest.raises(FileExistsError):
        run(cfg, project_root=ROOT)


def test_no_samples_and_plotting_failure_preserve_measurements(tmp_path, monkeypatch):
    from dense_ising_dynamics.study import plots

    def fail(*args):
        raise RuntimeError("render failed")

    monkeypatch.setattr(plots, "make_figures", fail)
    cfg = replace(
        SMALL, sample_count=0, output_root=tmp_path, run_name="failed-plot", generate_plots=True
    )
    with pytest.raises(RuntimeError, match="render failed"):
        run(cfg, project_root=ROOT)
    assert len(list(tmp_path.rglob("records.pt"))) == 1
    assert len(list(tmp_path.rglob("summary.json"))) == 1
    assert not list(tmp_path.rglob("trajectories.pt"))


def test_ode_summary_observation_window_and_unresolved_median():
    records = {
        "best_energy": torch.tensor([[-1.0, -1.0, 1.0]]),
        "best_step": torch.tensor([[1, 1, 0]]),
        "best_time": torch.tensor([[1.0, 20.0, 0.0]]),
        "first_hit_step": torch.tensor([[1, 1, -1]]),
        "first_hit_time": torch.tensor([[1.0, 20.0, -1.0]]),
        "checked_time": torch.tensor([[22.0, 30.0, 5.0]]),
        "first_hit_energy": torch.tensor([[-1.0, -1.0, float("nan")]]),
        "first_hit_gap": torch.tensor([[0.0, 0.0, float("nan")]]),
        "planted_energy": torch.full((3,), -1.0),
    }
    summary, rows = summarize(
        SMALL, SimpleNamespace(executed_steps=7, stop_reason="budget_exhausted"), records
    )
    assert summary["metrics"]["integration_steps"]["median"]["value"] == 1
    assert summary["metrics"]["ode_time"]["median"]["value"] is None
    assert summary["metrics"]["ode_time"]["observation_horizon"] == 5
    assert summary["metrics"]["ode_time"]["visible_hit_count"] == 1
    assert rows[-1]["first_hit_time"] is None


@pytest.mark.parametrize(
    "ensemble,integrator,steps,interval,stop_mode",
    [
        ("wpe", "adaptive", 7, 3, "fraction"),
        ("wpe", "adaptive", 7, 3, "budget"),
        ("gaussian_sk", "fixed", 0, 1, "fraction"),
    ],
)
def test_figures_have_aligned_panels_events_and_readable_setup(
    tmp_path, ensemble, integrator, steps, interval, stop_mode
):
    import matplotlib.pyplot as plt

    from dense_ising_dynamics.dynamics import TraceHistory
    from dense_ising_dynamics.study.plots import dashboard, make_figures

    cfg = replace(
        SMALL,
        ensemble=ensemble,
        integrator=integrator,
        num_steps=steps,
        stop_mode=stop_mode,
        recording_interval=interval,
        output_root=tmp_path,
    )
    r = resolve(cfg)
    location = run(cfg, project_root=ROOT)
    records = torch.load(location / "records.pt", weights_only=True)
    history = TraceHistory(**torch.load(location / "trajectories.pt", weights_only=True))
    summary = json.loads((location / "summary.json").read_text())
    fig = dashboard(cfg, r, summary, records, history, 0, "integration_steps", zoomed=False)
    assert len(fig.axes) == (4 if integrator == "adaptive" else 3)
    assert len({ax.get_xlim() for ax in fig.axes}) == 1
    assert all(fig.axes[0].get_shared_x_axes().joined(fig.axes[0], ax) for ax in fig.axes)
    context = fig.texts[-1].get_text()
    if stop_mode == "budget":
        assert "full step budget" in context and "reported percentile=50%" in context
        assert "stop at" not in context
    for text in (
        "gamma=",
        "kappa=",
        "device=cpu",
        "Maximum budget=",
        "recording interval=",
        "Initialization:",
        "Best discrete E/N=",
    ):
        assert text in context
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    footer = fig.texts[-1].get_window_extent(renderer)
    assert footer.x0 >= 0 and footer.x1 <= fig.bbox.width
    assert footer.y0 >= 0 and footer.y1 < fig.axes[-1].get_tightbbox(renderer).y0
    plt.close(fig)
    make_figures(location / "figures", cfg, r, summary, records, history)
    assert len(list((location / "figures").glob("*.png"))) == (8 if ensemble == "wpe" else 4)


def test_zoom_event_placement_and_sparse_bracketing():
    from dense_ising_dynamics.study.plots import zoom_bounds, zoom_slice

    assert zoom_bounds(100, 50, 0.1) == (45, 55)
    assert zoom_bounds(100, 0, 0.1) == (0, 10)
    assert zoom_bounds(100, 100, 0.1) == (90, 100)
    assert zoom_bounds(0, 0, 0.1) == (0, 0)
    steps = torch.tensor([0, 10, 20, 25])
    assert steps[zoom_slice(steps, (11, 13))].tolist() == [10, 20]
    assert steps[zoom_slice(steps, (25, 25))].tolist() == [20, 25]


@pytest.mark.parametrize("histogram", [True, False])
@pytest.mark.parametrize("resolved,horizon", [(False, 1.0), (True, 1.0), (True, 3.0)])
def test_batch_figures_do_not_repeat_identical_percentiles(histogram, resolved, horizon):
    import matplotlib.pyplot as plt

    from dense_ising_dynamics.study.plots import batch_figure

    threshold = {"fraction": 0.5, "resolved": resolved, "value": 2.0 if resolved else None}
    records = {"first_hit_time": torch.tensor([[2.0, 2.0, -1.0] if resolved else [-1.0] * 3])}
    summary = {
        "num_constraints": 6,
        "realized_alpha": 1.0,
        "executed_steps": 7,
        "stop_reason": "budget_exhausted",
        "solved_count": 2 if resolved else 0,
        "metrics": {
            "ode_time": {
                "median": threshold,
                "target": threshold.copy(),
                "observation_horizon": horizon,
            }
        },
    }
    fig = batch_figure(SMALL, resolve(SMALL), summary, records, "ode_time", histogram=histogram)
    try:
        context = fig.texts[-1].get_text()
        assert "rho=0" in context and "delta=0.04" in context
        if not resolved:
            assert context.count("50% threshold unresolved.") == 1
        elif horizon < 2:
            assert context.count("50% threshold=2 established outside the displayed window.") == 1
        else:
            labels = fig.axes[0].get_legend_handles_labels()[1]
            assert labels == ["50% at 2"]
    finally:
        plt.close(fig)
