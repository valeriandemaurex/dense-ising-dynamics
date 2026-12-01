"""CAC scripts, artifacts, selection, and trajectory figure conventions."""

import json
import subprocess
import sys
from dataclasses import replace
from itertools import combinations, product
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import torch

from dense_ising_dynamics.cac.config import Ladder, ScalingConfig, StudyConfig, parse_args, resolve
from dense_ising_dynamics.cac.model import SWEEP_PARAMETERS
from dense_ising_dynamics.cac.plots import dashboard
from dense_ising_dynamics.cac.workflows import preview, run
from dense_ising_dynamics.simulated_bifurcation.config import ScalingConfig as SBScaling
from dense_ising_dynamics.simulated_bifurcation.config import resolve as resolve_sb

AXES = {
    "pump": (-0.2, 0.2),
    "coupling_gain": (0.3, 0.7),
    "target_squared_amplitude": (0.2, 0.4),
    "control_rate": (0.05, 0.1),
    "restart_interval": (3, 5, 7),
}


def test_two_axis_configuration_cli_and_dry_run(tmp_path):
    cfg, dry = parse_args(
        ScalingConfig(),
        [
            "--dry-run",
            "--sizes",
            "6,8",
            "--budgets",
            "10,20",
            "--pump=-.2,.2",
            "--restart-interval-min",
            "3",
            "--restart-interval-max",
            "7",
            "--restart-interval-count",
            "3",
        ],
    )
    r = resolve(cfg)
    assert dry and r.budgets == (10, 20) and len(r.configurations) == 6
    assert r.active_parameters == ("pump", "restart_interval")
    assert r.configurations[0] == {
        "pump": -0.2,
        "coupling_gain": 0.7,
        "target_squared_amplitude": 0.2,
        "control_rate": 0.05,
        "restart_interval": 3,
    }
    assert r.seeds == resolve_sb(SBScaling(sizes=(6, 8))).seeds
    none, _ = parse_args(ScalingConfig(), ["--restart-interval", "none"])
    assert resolve(none).parameter_values["restart_interval"] == (None,)
    payload = preview(replace(cfg, output_root=tmp_path))
    assert payload["coupling_normalization"] == "off_diagonal_rms_times_sqrt_n"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "names",
    [(), *((name,) for name in SWEEP_PARAMETERS), *combinations(SWEEP_PARAMETERS, 2)],
)
def test_scaling_accepts_zero_one_and_every_pair_of_axes(names):
    base = ScalingConfig(sizes=Ladder(6, 8, 3, "linear"), budgets=10)
    fixed = {name: getattr(base, name) for name in SWEEP_PARAMETERS}
    # Singleton sequences on every other setting must not use up sweep axes.
    settings = {name: AXES[name] if name in names else (value,) for name, value in fixed.items()}
    r = resolve(replace(base, **settings))
    expected = tuple(
        fixed | dict(zip(names, row, strict=True))
        for row in product(*(AXES[name] for name in names))
    )
    assert r.active_parameters == names
    assert r.configurations == expected
    assert r.sizes == (6, 7, 8) and r.budgets == (10, 10, 10)


@pytest.mark.parametrize(
    "names",
    [SWEEP_PARAMETERS[:3], ("pump", "coupling_gain", "restart_interval"), SWEEP_PARAMETERS],
)
@pytest.mark.parametrize("entrypoint", [resolve, preview, run])
def test_scaling_rejects_excess_axes_before_creating_outputs(tmp_path, names, entrypoint):
    cfg = ScalingConfig(sizes=(6,), budgets=0, output_root=tmp_path)
    cfg = replace(cfg, **{name: AXES[name] for name in names})
    with pytest.raises(ValueError, match="at most two"):
        entrypoint(cfg)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("axis_count", [3, 5])
@pytest.mark.parametrize("dry_run", [False, True])
def test_scaling_cli_rejects_excess_axes_before_creating_outputs(tmp_path, axis_count, dry_run):
    script = Path(__file__).resolve().parents[1] / "scripts/cac/run_cac_scaling.py"
    args = [str(script), "--sizes", "6", "--budgets", "0", "--output-root", str(tmp_path)]
    for name in SWEEP_PARAMETERS[:axis_count]:
        args.append("--" + name.replace("_", "-") + "=" + ",".join(map(str, AXES[name])))
    if dry_run:
        args.append("--dry-run")
    process = subprocess.run([sys.executable, *args], capture_output=True, text=True, check=False)
    assert process.returncode != 0
    assert "ValueError: Sweep at most two CAC settings" in process.stderr
    assert not process.stdout and not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", SWEEP_PARAMETERS)
@pytest.mark.parametrize("ladder", [False, True])
def test_study_requires_scalar_settings(name, ladder):
    values = AXES[name]
    setting = Ladder(values[0], values[-1], len(values), "linear") if ladder else values
    cfg = StudyConfig(num_nodes=6, spin_count="all", control_count="all")
    with pytest.raises(ValueError, match="scalar"):
        resolve(replace(cfg, **{name: setting}))


@pytest.mark.parametrize(
    "change",
    [
        {"coupling_gain": 0},
        {"target_squared_amplitude": 0},
        {"control_rate": 0},
        {"initialization_std": 0},
        {"dt": 0},
        {"restart_interval": 2**53},
        {"control_rate": (1.0, 1.0 + 1e-10), "dtype": "float32"},
    ],
)
def test_configuration_validation(change):
    with pytest.raises((ValueError, TypeError)):
        resolve(replace(ScalingConfig(), **change))


@pytest.mark.parametrize("ensemble", ["wpe", "gaussian_sk"])
def test_study_records_and_four_panel_plots(tmp_path, ensemble):
    cfg = StudyConfig(
        ensemble=ensemble,
        num_nodes=6,
        batch_size=3,
        num_steps=13,
        restart_interval=5,
        spin_count=2,
        control_count=3,
        instance_ids=(0, 2),
        recording_interval=4,
        output_root=tmp_path,
        show_progress=False,
        run_name="study",
    )
    path = run(cfg)
    records = torch.load(path / "records.pt", weights_only=True)
    hist = torch.load(path / "trajectories.pt", weights_only=True)
    summary = json.loads((path / "summary.json").read_text())
    metadata = json.loads((path / "config.json").read_text())
    assert metadata["integrator"].startswith("simultaneous fixed-step forward Euler")
    assert hist["instance_indices"].tolist() == [0, 2]
    assert hist["amplitudes"].shape[-1] == 2 and hist["controls"].shape[-1] == 3
    assert hist["steps"].tolist() == [0, 4, 5, 5, 8, 10, 10, 12, 13]
    assert (hist["controls"][hist["reset"]] == 1).all()
    assert "pump" not in hist and "momenta" not in hist
    assert records["executed_steps"] == 13 and (records["restart_counts"] == 2).all()
    assert len(list((path / "figures").glob("*.png"))) == (12 if ensemble == "wpe" else 8)
    assert (path / "instances.csv").exists()
    from dense_ising_dynamics.cac import TraceHistory

    history = TraceHistory(**hist)
    fig = dashboard(cfg, summary, records, history, 0, "integration_steps", zoomed=False)
    assert len(fig.axes) == 4 and fig.axes[2].get_ylabel() == "Controls e"
    # No state curve crosses a reset: each segment has strictly increasing clocks.
    for line in fig.axes[2].lines:
        if line.get_linestyle() == "--":  # vertical reset/event markers
            continue
        x = torch.as_tensor(line.get_xdata())
        assert x.numel() < 2 or (x[1:] > x[:-1]).all()
    plt.close(fig)
    with pytest.raises(FileExistsError):
        run(cfg)


@pytest.mark.parametrize("mode", ["pooled_any_member", "best_single_config"])
@pytest.mark.parametrize("ensemble", ["wpe", "gaussian_sk"])
def test_scaling_artifacts_and_selection(tmp_path, ensemble, mode):
    cfg = ScalingConfig(
        ensemble=ensemble,
        sizes=(6, 8),
        budgets=11,
        batch_size=3,
        pump=(-0.2, 0.2),
        restart_interval=(3, 7),
        evaluation_mode=mode,
        band_half_width=0.25,
        output_root=tmp_path,
        show_progress=False,
        generate_plots=True,
    )
    path = run(cfg)
    summary = json.loads((path / "summary.json").read_text())
    for n, s in zip((6, 8), summary, strict=True):
        records = torch.load(path / f"N{n}/records.pt", weights_only=True)
        assert records["best_energy"].shape == (4, 3)
        assert "history" not in records and (path / f"N{n}/configurations.csv").exists()
        assert (path / f"N{n}/fits.json").exists()
        assert [(row["pump"], row["restart_interval"]) for row in s["per_configuration"]] == [
            (-0.2, 3),
            (-0.2, 7),
            (0.2, 3),
            (0.2, 7),
        ]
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
            names = {p.name for p in (path / f"N{n}/figures").glob("*.png")}
            assert {
                "ode_time_scaling.png",
                "ode_time_upper_sweep.png",
                "ode_time_histogram.png",
            } <= names


def test_zero_budget_no_samples(tmp_path):
    cfg = StudyConfig(
        num_nodes=2,
        batch_size=2,
        num_steps=0,
        sample_count=0,
        spin_count=0,
        control_count=0,
        output_root=tmp_path,
        generate_plots=False,
        show_progress=False,
    )
    path = run(cfg)
    assert not (path / "trajectories.pt").exists()
    assert json.loads((path / "summary.json").read_text())["executed_steps"] == 0
