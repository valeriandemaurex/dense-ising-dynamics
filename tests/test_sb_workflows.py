"""Workflow parity, mixed-schedule scaling statistics, and persisted artifacts."""

import importlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from dense_ising_dynamics.cac.config import ScalingConfig as CACScaling
from dense_ising_dynamics.cac.config import resolve as resolve_cac
from dense_ising_dynamics.simulated_bifurcation import State, workflows
from dense_ising_dynamics.simulated_bifurcation.config import (
    Ladder,
    ScalingConfig,
    StudyConfig,
    parse_args,
    resolve,
)
from dense_ising_dynamics.simulated_bifurcation.model import BoundDSB
from dense_ising_dynamics.simulated_bifurcation.workflows import preview, run


def test_defaults_cli_ladders_and_seed_parity(tmp_path):
    cfg, dry = parse_args(
        ScalingConfig(),
        [
            "--dry-run",
            "--sizes",
            "6,8",
            "--budgets",
            "10,20",
            "--coupling-gain",
            ".3,.5",
            "--restart-interval-min",
            "3",
            "--restart-interval-max",
            "7",
            "--restart-interval-count",
            "3",
        ],
    )
    r = resolve(cfg)
    assert dry and r.budgets == (10, 20)
    assert r.parameter_values == {"coupling_gain": (0.3, 0.5), "restart_interval": (3, 5, 7)}
    assert r.configurations == tuple(
        {"coupling_gain": g, "restart_interval": v} for g in (0.3, 0.5) for v in (3, 5, 7)
    )
    assert r.active_parameters == ("coupling_gain", "restart_interval")
    assert r.seeds == resolve_cac(CACScaling(sizes=(6, 8))).seeds
    one, _ = parse_args(ScalingConfig(), ["--restart-interval", "none"])
    assert resolve(one).parameter_values["restart_interval"] == (None,)
    unchanged, _ = parse_args(ScalingConfig(), [])
    assert unchanged.restart_interval == 1000
    preview(replace(cfg, output_root=tmp_path))
    assert not list(tmp_path.iterdir())
    with pytest.raises(SystemExit):
        parse_args(ScalingConfig(), ["--restart-interval", "none", "--restart-interval-min", "1"])


@pytest.mark.parametrize(
    "change",
    [
        {"restart_interval": (None, 5)},
        {"restart_interval": (2, 2)},
        {"restart_interval": Ladder(1, 2, 5)},
        {"coupling_gain": 0},
        {"dt": 0},
        {"restart_interval": 2**53},
    ],
)
def test_invalid_configs(change):
    with pytest.raises((ValueError, TypeError)):
        resolve(replace(ScalingConfig(), **change))


@pytest.mark.parametrize("ensemble", ["wpe", "gaussian_sk"])
def test_study_artifacts_and_sampling(tmp_path, ensemble):
    cfg = StudyConfig(
        ensemble=ensemble,
        num_nodes=6,
        batch_size=3,
        num_steps=13,
        restart_interval=5,
        spin_count=2,
        momentum_count=3,
        instance_ids=(0, 2),
        recording_interval=4,
        output_root=tmp_path,
        show_progress=False,
        run_name="study",
    )
    path = run(cfg)
    records = torch.load(path / "records.pt", weights_only=True)
    hist = torch.load(path / "trajectories.pt", weights_only=True)
    assert hist["instance_indices"].tolist() == [0, 2]
    assert hist["positions"].shape[-1] == 2 and hist["momenta"].shape[-1] == 3
    assert hist["steps"].tolist() == [0, 4, 5, 5, 8, 10, 10, 12, 13]
    assert set(hist) == {
        "steps",
        "time",
        "attempts",
        "reset",
        "instance_indices",
        "position_indices",
        "momentum_indices",
        "positions",
        "momenta",
        "spins",
        "pump",
        "discrete_energy",
        "continuous_energy",
        "best_energy",
        "active",
    }
    assert records["executed_steps"] == 13
    assert (records["restart_counts"] == 2).all()
    assert len(list((path / "figures").glob("*.png"))) == (12 if ensemble == "wpe" else 8)
    assert (path / "instances.csv").exists()
    with pytest.raises(FileExistsError):
        run(cfg)


@pytest.mark.parametrize("mode", ["pooled_any_member", "best_single_config"])
@pytest.mark.parametrize("ensemble", ["wpe", "gaussian_sk"])
def test_joint_scaling_outputs(tmp_path, ensemble, mode):
    config = ScalingConfig(
        ensemble=ensemble,
        sizes=(6, 8),
        budgets=11,
        batch_size=3,
        coupling_gain=(0.3, 0.5),
        restart_interval=(3, 7),
        evaluation_mode=mode,
        band_half_width=0.25,
        output_root=tmp_path,
        show_progress=False,
        generate_plots=False,
    )
    location = run(config)
    summary = json.loads((location / "summary.json").read_text())
    for n, s in zip((6, 8), summary, strict=True):
        records = torch.load(location / f"N{n}/records.pt", weights_only=True)
        assert records["best_energy"].shape == (4, 3)
        assert "history" not in records
        assert [(r["coupling_gain"], r["restart_interval"]) for r in s["per_configuration"]] == [
            (0.3, 3),
            (0.3, 7),
            (0.5, 3),
            (0.5, 7),
        ]
        assert (location / f"N{n}/fits.json").is_file()
        assert (location / f"N{n}/configurations.csv").is_file()
        if ensemble == "gaussian_sk":
            assert s["executed_steps"] == 11
            energy = records["best_energy"]
            expected = (
                energy.min(0).values.mean() / n
                if mode == "pooled_any_member"
                else energy.mean(1).min() / n
            )
            assert s["mean_best_energy_per_spin"] == pytest.approx(float(expected))
        else:
            assert s["stop_fraction"] == 0.75
            assert set(s["metrics"]) == {"integration_steps", "ode_time"}


@pytest.mark.parametrize("mode", ["pooled_any_member", "best_single_config"])
@pytest.mark.parametrize("width", [0.0, 0.25, 0.5])
@pytest.mark.parametrize("budget", [4, 12])
def test_upper_fraction_selection_with_different_schedules(
    tmp_path, monkeypatch, mode, width, budget
):
    # Candidate 0 wins the median; candidate 1 wins the upper fractions.
    hit_at = torch.tensor([[1, 2, 9, 10], [3, 4, 5, 6]])
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64).expand(4, 2, 2).clone()
    batch = SimpleNamespace(
        couplings=j,
        planted_energy=-torch.ones(4, dtype=torch.float64),
        analytic_planted_energy=-torch.ones(4, dtype=torch.float64),
        planted_spins=torch.ones(4, 2, dtype=torch.int8),
        max_constraint_residual=torch.zeros(4, dtype=torch.float64),
        requested_alpha=1.0,
        num_constraints=2,
        realized_alpha=1.0,
    )
    monkeypatch.setattr(workflows, "generate_wpe", lambda **kwargs: batch)
    sm = importlib.import_module("dense_ising_dynamics.simulated_bifurcation.search")

    def initialize(rng, b, n, reference):
        return State(
            torch.tensor([1.0, -1.0], dtype=reference.dtype).expand(b, n).clone(),
            torch.zeros((b, n), dtype=reference.dtype),
        )

    monkeypatch.setattr(sm, "_initial_state", initialize)
    step = 0

    def advance(self, state, dt, pump, evolving, **kwargs):
        nonlocal step
        step += 1
        x = torch.ones_like(state.positions)
        x[..., 1] = torch.where(hit_at == step, 1.0, -1.0)
        return State(x, state.momenta), torch.tensor(False)

    monkeypatch.setattr(BoundDSB, "advance", advance)
    cfg = ScalingConfig(
        sizes=(2,),
        budgets=budget,
        batch_size=4,
        restart_interval=(3, 7),
        retirement_interval=None,
        stop_check_interval=1,
        band_half_width=width,
        evaluation_mode=mode,
        output_root=tmp_path,
        generate_plots=False,
        show_progress=False,
    )
    path = run(cfg)
    summary = json.loads((path / "N2/summary.json").read_text())
    at = {0.0: 2, 0.25: 5, 0.5: 6}[width]
    reached = at <= budget
    assert summary["executed_steps"] == min(at, budget)
    winner = None if mode == "pooled_any_member" or not reached else int(width > 0)
    assert summary["selected_configuration"] == winner
    for metric, multiplier in [("integration_steps", 1), ("ode_time", cfg.dt)]:
        assert summary["metrics"][metric]["upper"] == {
            "resolved": reached,
            "value": at * multiplier if reached else None,
        }
        if reached:
            assert (
                summary["metrics"][metric]["median"]["value"]
                == (4 if winner == 1 else 2) * multiplier
            )
    records = torch.load(path / "N2/records.pt", weights_only=True)
    assert records["trajectory_updates"].sum() == 8 * min(at, budget)
    if mode == "pooled_any_member":
        chosen = records["pooled_or_selected"]["integration_steps"]
        assert int(chosen["established"].sum()) == int(
            (hit_at.min(0).values <= min(at, budget)).sum()
        )


@pytest.mark.parametrize("intervals", [None, (3, 7)])
def test_sweep_figures_and_none_caption(tmp_path, intervals):
    cfg = ScalingConfig(
        sizes=(6,),
        budgets=9,
        batch_size=3,
        coupling_gain=(0.3, 0.5),
        restart_interval=intervals,
        output_root=tmp_path,
        show_progress=False,
    )
    path = run(cfg)
    names = {p.name for p in (path / "N6/figures").glob("*.png")}
    assert {
        "ode_time_upper_sweep.png",
        "ode_time_median_sweep.png",
        "ode_time_contributions.png",
        "ode_time_histogram.png",
        "ode_time_solved_fraction.png",
        "ode_time_scaling.png",
    } <= names
    # Check axes against the resolved Cartesian ordering, not just file existence.
    import matplotlib.pyplot as plt

    from dense_ising_dynamics.scaling.plots import _sweep_figure

    r = resolve(cfg)
    fig = _sweep_figure(
        r,
        torch.arange(len(r.configurations), dtype=torch.float64),
        title="test",
        label="value",
        context="",
    )
    labels = {ax.get_xlabel() for ax in fig.axes} | {ax.get_ylabel() for ax in fig.axes}
    assert any(label.startswith("coupling_gain") for label in labels)
    if intervals is not None:
        assert any(label.startswith("restart_interval") for label in labels)
        torch.testing.assert_close(
            torch.as_tensor(fig.axes[0].images[0].get_array().data),
            torch.tensor([[0.0, 2.0], [1.0, 3.0]], dtype=torch.float64),
        )
    plt.close(fig)


def test_zero_budget_no_samples(tmp_path):
    path = run(
        StudyConfig(
            num_nodes=2,
            batch_size=2,
            num_steps=0,
            sample_count=0,
            spin_count=0,
            momentum_count=0,
            output_root=tmp_path,
            generate_plots=False,
            show_progress=False,
        )
    )
    assert not (path / "trajectories.pt").exists()
    assert json.loads((path / "summary.json").read_text())["executed_steps"] == 0
