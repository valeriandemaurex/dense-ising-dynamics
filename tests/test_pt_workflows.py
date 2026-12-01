"""PT configuration, reproducible inputs, saved records, and figure smoke checks."""

import csv
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from dense_ising_dynamics.instances import generate_gaussian_sk, generate_wpe
from dense_ising_dynamics.parallel_tempering import run_parallel_tempering, temperature_ladder
from dense_ising_dynamics.parallel_tempering.config import (
    Ladder,
    ScalingConfig,
    StudyConfig,
    parse_args,
    resolve,
)
from dense_ising_dynamics.parallel_tempering.workflows import cpu_tree, preview, run, summarize
from dense_ising_dynamics.scaling.config import RunConfig as DynamicsConfig
from dense_ising_dynamics.scaling.config import resolve as resolve_dynamics


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_defaults_sizes_budgets_and_seed_compatibility():
    pt = resolve(ScalingConfig(device="cpu"))
    dynamics = resolve_dynamics(DynamicsConfig(device="cpu"))
    assert pt.sizes == dynamics.sizes
    assert pt.budgets == (20_000,) * len(pt.sizes)
    assert all(pt.seeds[n]["instance"] == dynamics.seeds[n]["instance"] for n in pt.sizes)
    assert torch.equal(pt.temperatures, temperature_ladder())
    assert resolve(ScalingConfig(sizes=100, device="cpu")).sizes == (100,)
    first = resolve(ScalingConfig(sizes=(4, 8), budgets=(2, 5), alpha=0.75, device="cpu"))
    second = resolve(ScalingConfig(sizes=(8, 4), budgets=(5, 2), alpha=0.75, device="cpu"))
    assert first.seeds == second.seeds
    ladder = resolve(
        ScalingConfig(
            sizes=Ladder(25, 100, 3),
            alpha=0.75,
            budgets=Ladder(10, 100, spacing="log"),
            device="cpu",
        )
    )
    assert ladder.sizes == (24, 64, 100) and ladder.budgets == (10, 32, 100)
    with pytest.raises(ValueError, match="incompatible"):
        resolve(ScalingConfig(sizes=(25, 50), alpha=0.75, device="cpu"))


def test_cli_ladders_and_explicit_overrides():
    config, dry = parse_args(
        ScalingConfig(),
        [
            "--sizes",
            "4,8",
            "--budgets",
            "3",
            "--dry-run",
            "--no-progress",
            "--no-plots",
            "--spacing",
            "linear_beta",
            "--swap-interval",
            "4",
        ],
    )
    assert dry and config.budgets == 3 and not config.show_progress and not config.generate_plots
    assert config.swap_interval == 4 and resolve(replace(config, device="cpu")).budgets == (3, 3)
    config, _ = parse_args(
        config, ["--budget-min", "10", "--budget-max", "100", "--budget-spacing", "log"]
    )
    assert resolve(replace(config, device="cpu")).budgets == (10, 100)
    with pytest.raises(SystemExit):
        parse_args(ScalingConfig(), ["--sizes", "4,8", "--size-min", "4"])
    study, _ = parse_args(
        StudyConfig(), ["--instance-ids", "3,1", "--stop-mode", "budget", "--num-steps", "8"]
    )
    assert resolve(replace(study, device="cpu")).recording.instance_ids == (3, 1)
    assert study.stop_mode == "budget"


@pytest.mark.parametrize("script", ["run_pt_study.py", "run_pt_scaling.py"])
def test_script_dry_run_creates_no_outputs(tmp_path, script):
    path = Path(__file__).resolve().parents[1] / "scripts" / "parallel_tempering" / script
    completed = subprocess.run(
        [
            sys.executable,
            str(path),
            "--dry-run",
            "--device",
            "cpu",
            "--output-root",
            str(tmp_path),
            "--branch-label",
            "test",
        ],
        capture_output=True,
        text=True,
        check=True,
        env=os.environ | {"OMP_NUM_THREADS": "1"},
    )
    payload = json.loads(completed.stdout)
    assert payload["budget_unit"] == "PT steps"
    assert payload["plotted_time_unit"] == "replica-sweeps per instance"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("ensemble", ["wpe", "gaussian_sk"])
@pytest.mark.parametrize("study", [True, False])
def test_workflow_outputs_references_states_and_no_overwrite(tmp_path, ensemble, study):
    kwargs = {
        "ensemble": ensemble,
        "batch_size": 3,
        "num_replicas": 4,
        "device": "cpu",
        "generate_plots": False,
        "show_progress": False,
        "output_root": tmp_path,
        "branch_label": "test/pt",
        "run_name": "one",
    }
    config = (
        StudyConfig(
            **kwargs,
            num_nodes=4,
            num_steps=5,
            stop_mode="budget",
            recording_interval=2,
            sample_count=2,
        )
        if study
        else ScalingConfig(**kwargs, sizes=(4, 8), budgets=(3, 5))
    )
    location = run(config)
    assert "test_pt" in str(location)
    saved = json.loads((location / "config.json").read_text())
    assert saved["initial_temperatures"][0] == 0.1
    assert saved["initial_inverse_temperatures"][0] == 10
    assert "temperatures" not in saved and "inverse_temperatures" not in saved
    directories = [location] if study else [location / "N4", location / "N8"]
    for directory in directories:
        summary = json.loads((directory / "summary.json").read_text())
        records = torch.load(directory / "records.pt", weights_only=True)
        n = summary["num_spins"]
        generation = {
            "num_spins": n,
            "batch_size": 3,
            "device": "cpu",
            "dtype": torch.float32,
            "seed": saved["seeds"][str(n)]["instance"],
        }
        batch = (
            generate_wpe(**generation, alpha=config.alpha)
            if ensemble == "wpe"
            else generate_gaussian_sk(**generation)
        )

        def energy(spins, batch=batch, n=n):
            return sum(
                -batch.couplings[:, i, k].double() * spins[:, i] * spins[:, k]
                for i in range(n)
                for k in range(i + 1, n)
            )

        torch.testing.assert_close(records["best_energy"], energy(records["best_spins"]))
        with (directory / "instances.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == config.batch_size
        for i, row in enumerate(rows):
            assert float(row["best_energy"]) == records["best_energy"][i]
            assert int(row["best_replica_sweeps"]) == 4 * records["best_step"][i]
        assert summary["mean_best_energy_per_spin"] == float(records["best_energy"].mean() / n)
        assert summary["std_best_energy_per_spin"] == float(
            records["best_energy"].std(correction=0) / n
        )
        assert records["best_spins"].shape == (3, summary["num_spins"])
        assert "couplings" not in records and records["history"] is None
        assert summary["work"]["replica_sweeps_per_instance"] == 4 * summary["executed_steps"]
        if ensemble == "wpe":
            assert records["first_hit_spins"].shape == records["best_spins"].shape
            assert "analytic_planted_energy" in records
            hit = records["first_hit_step"] >= 0
            torch.testing.assert_close(records["planted_energy"], energy(records["planted_spins"]))
            torch.testing.assert_close(
                records["first_hit_energy"][hit], energy(records["first_hit_spins"])[hit]
            )
            assert (records["first_hit_gap"][hit] < config.energy_tolerance).all()
            for i, row in enumerate(rows):
                assert row["solved"] == str(bool(hit[i]))
                assert row["first_hit_replica_sweeps"] == (
                    str(4 * int(records["first_hit_step"][i])) if hit[i] else ""
                )
            for label, band in summary["metrics"]["pt_steps"].items():
                replica_sweeps = summary["metrics"]["replica_sweeps"][label]["value"]
                assert replica_sweeps == (None if band["value"] is None else 4 * band["value"])
        else:
            assert summary["executed_steps"] == summary["budget_pt_steps"]
            assert summary["metrics"] == {} and records["first_hit_step"] is None
    if study:
        history = torch.load(location / "trajectories.pt", weights_only=True)
        assert history["steps"].tolist() == [0, 2, 4, 5]
        assert history["energy"].shape == (4, 2, 4)
    before = {p: p.read_bytes() for p in location.rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError):
        run(config)
    assert before == {p: p.read_bytes() for p in before}


def test_unresolved_bands_and_zero_are_not_timeouts():
    config = ScalingConfig(batch_size=4, num_replicas=4, band_half_width=0.25, device="cpu")
    result = run_parallel_tempering(
        torch.zeros((4, 2, 2)),
        temperatures=temperature_ladder(4),
        num_steps=0,
        seed=1,
        target_energy=torch.zeros(4),
        planted_spins=torch.ones((4, 2)),
    )
    data = cpu_tree(result)
    data["planted_energy"] = torch.zeros(4)
    data["first_hit_step"] = torch.tensor([0, 3, -1, -1])
    summary, _ = summarize(config, 2, 10, data)
    bands = summary["metrics"]["replica_sweeps"]
    assert bands["lower"]["value"] == 0
    assert bands["median"]["value"] == 12
    assert bands["upper"] == {"fraction": 0.75, "value": None, "resolved": False}


@pytest.mark.parametrize("budget,samples", [(0, 1), (4, 0), (4, 1)])
def test_study_figures_and_empty_windows(tmp_path, budget, samples):
    config = StudyConfig(
        num_nodes=4,
        num_steps=budget,
        batch_size=3,
        num_replicas=4,
        device="cpu",
        stop_mode="budget",
        show_progress=False,
        output_root=tmp_path,
        branch_label="test",
        sample_count=samples,
        recording_interval=3,
    )
    location = run(config)
    figures = list((location / "figures").glob("*.png"))
    assert len(figures) >= 10
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in figures)


def test_sk_scaling_figures(tmp_path):
    location = run(
        ScalingConfig(
            ensemble="gaussian_sk",
            sizes=(4, 8),
            budgets=1,
            batch_size=2,
            num_replicas=3,
            device="cpu",
            show_progress=False,
            output_root=tmp_path,
            branch_label="test",
        )
    )
    assert (location / "N8" / "figures" / "scaling.png").is_file()


def test_preview_under_explicit_cpu_ignores_default_device(tmp_path):
    with torch.device("meta"):
        payload = preview(
            ScalingConfig(
                sizes=4, budgets=0, device="cpu", output_root=tmp_path, branch_label="test"
            )
        )
    assert payload["device"] == "cpu" and not list(tmp_path.iterdir())


@pytest.mark.parametrize("replicas", [2, 4])
@pytest.mark.parametrize("spacing", ["geometric", "linear_temperature", "linear_beta"])
def test_energy_heatmaps_cover_temperatures_and_preserve_data(
    tmp_path, monkeypatch, replicas, spacing
):
    import matplotlib.pyplot as plt
    from matplotlib.collections import QuadMesh

    from dense_ising_dynamics.parallel_tempering import plots

    config = StudyConfig(
        ensemble="gaussian_sk",
        num_nodes=4,
        num_steps=3,
        batch_size=2,
        num_replicas=replicas,
        spacing=spacing,
        device="cpu",
        show_progress=False,
        output_root=tmp_path,
        branch_label="test",
        instance_ids=(0,),
    )
    checked = set()

    def check_figure(fig, path):
        try:
            if "instance_0_energy" not in path.stem and "instance_0_distributions" not in path.stem:
                return
            ax = fig.axes[0]
            mesh = next(c for c in ax.collections if isinstance(c, QuadMesh))
            coordinates = torch.from_numpy(mesh.get_coordinates())
            edges = coordinates[:, 0, 1]
            assert (edges > 0).all()
            t = temperature_ladder(replicas, spacing=spacing)
            torch.testing.assert_close(edges[1:-1], (t[:-1] * t[1:]).sqrt())
            assert ax.get_ylim()[0] <= t[0] and ax.get_ylim()[1] >= t[-1]
            history = torch.load(path.parents[1] / "trajectories.pt", weights_only=True)
            values = torch.as_tensor(mesh.get_array().data)
            if "energy" in path.stem:
                torch.testing.assert_close(values, history["energy"][:, 0, :].T / 4)
            else:
                widths = coordinates[0, 1:, 0] - coordinates[0, :-1, 0]
                torch.testing.assert_close((values * widths).sum(1), torch.ones_like(t))
            checked.add(path.stem)
        finally:
            plt.close(fig)

    monkeypatch.setattr(plots, "_save", check_figure)
    run(config)
    assert checked == {
        "instance_0_energy",
        "instance_0_distributions_whole_run",
        "instance_0_distributions_post_burn_in",
    }


@pytest.mark.parametrize("ensemble", ["wpe", "gaussian_sk"])
def test_scaling_plot_data_censoring_and_budget_caption(tmp_path, monkeypatch, ensemble):
    import matplotlib.pyplot as plt

    from dense_ising_dynamics.parallel_tempering import plots
    from dense_ising_dynamics.scaling.reporting import fit_scaling

    config = ScalingConfig(ensemble=ensemble, band_half_width=0.25)
    values = [(4, 0, 0, 0), (8, 4, 8, 12), (16, 20, 40, None), (32, None, None, None)]
    summaries = [
        {
            "num_spins": n,
            "budget_pt_steps": n * 10,
            "mean_best_energy_per_spin": -0.5 - n / 1000,
            "metrics": {
                "replica_sweeps": {
                    name: {"value": value, "resolved": value is not None, "fraction": q}
                    for name, value, q in zip(
                        ("lower", "median", "upper"), (lo, median, hi), (0.25, 0.5, 0.75)
                    )
                }
            },
        }
        for n, lo, median, hi in values
    ]
    fit = fit_scaling(summaries, "replica_sweeps", 64) if ensemble == "wpe" else None
    if fit is not None:
        assert fit["num_points"] == 2
        assert fit["exponent"] == pytest.approx(torch.log2(torch.tensor(5.0)).item())

    def check(fig, path):
        try:
            caption = fig.texts[1].get_text().replace("\n", " ")
            for n, *_ in values:
                assert f"N={n}: {n * 10}" in caption
            curve = fig.axes[0].lines[0]
            assert list(curve.get_xdata()) == [4, 8, 16, 32]
            if ensemble == "wpe":
                torch.testing.assert_close(
                    torch.tensor(curve.get_ydata()),
                    torch.tensor([torch.nan, 8, 40, torch.nan], dtype=torch.float64),
                    equal_nan=True,
                )
                assert fig.axes[0].get_yscale() == "log"
                labels = fig.axes[0].get_legend_handles_labels()[1]
                assert "50%: zero" in labels and "50%: unresolved" in labels
            else:
                assert list(curve.get_ydata()) == [
                    row["mean_best_energy_per_spin"] for row in summaries
                ]
        finally:
            plt.close(fig)

    monkeypatch.setattr(plots, "_save", check)
    plots.scaling_figure(tmp_path / "scaling.png", config, summaries, fit)


@pytest.mark.parametrize("hits", [[-1, -1, -1, -1], [0, 0, 3, -1], [0, 0, 0, 0]])
def test_solved_fraction_plot_includes_all_instances(tmp_path, monkeypatch, hits):
    import matplotlib.pyplot as plt

    from dense_ising_dynamics.parallel_tempering import plots

    config = StudyConfig(batch_size=4, num_replicas=3)
    summary = {
        "num_spins": 8,
        "budget_pt_steps": 10,
        "executed_steps": 4,
        "stop_reason": "budget_exhausted",
        "metrics": {"replica_sweeps": {}},
    }

    def check(fig, path):
        try:
            ax = fig.axes[0]
            if path.stem == "solved_fraction":
                x, y = ax.lines[0].get_data()
                for step in range(5):
                    displayed = y[max(i for i, work in enumerate(x) if work <= step * 3)]
                    assert displayed == sum(0 <= h <= step for h in hits) / 4
            else:
                assert sum(p.get_height() for p in ax.patches) == sum(h >= 0 for h in hits)
        finally:
            plt.close(fig)

    monkeypatch.setattr(plots, "_save", check)
    plots._hit_figures(tmp_path, config, summary, {"first_hit_step": torch.tensor(hits)})
