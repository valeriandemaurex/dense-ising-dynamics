"""Configuration, censored summaries, and immutable output smoke checks."""

import csv
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from dense_ising_dynamics.dynamics import SearchResult
from dense_ising_dynamics.instances import generate_wpe
from dense_ising_dynamics.scaling import Ladder, RunConfig, parse_args, resolve, runner
from dense_ising_dynamics.scaling.reporting import fit_scaling, summarize

BASE = RunConfig(sizes=(4, 8), budgets=2, batch_size=4, device="cpu", generate_plots=False)
SCRIPT = Path(__file__).resolve().parents[1] / "scripts/dynamics/run_baseline_scaling.py"


def result(steps, times=None, clocks=None, *, executed=10):
    steps = torch.tensor(steps, dtype=torch.int64)
    return SearchResult(
        executed,
        "budget_exhausted",
        first_hit_step=steps,
        first_hit_energy=torch.where(steps >= 0, -1.0, torch.nan).double(),
        first_hit_gap=torch.where(steps >= 0, 0.0, torch.nan).double(),
        first_hit_time=None if times is None else torch.tensor(times, dtype=torch.float64),
        checked_time=None if clocks is None else torch.tensor(clocks, dtype=torch.float64),
        planted_match=torch.where(steps >= 0, 1, -1).to(torch.int8),
    )


def test_defaults_and_order_independent_seeds():
    defaults = resolve(RunConfig(device="cpu"))
    assert len(defaults.sizes) == 16 and defaults.sizes[0] == 25 and defaults.sizes[-1] == 1600
    assert defaults.budgets == (200_000_000,) * 16
    assert defaults.configurations == (
        {
            "chi": 0.0,
            "kappa": 1.0,
            "gamma": 0.02,
            "delta": 0.04,
            "eta": 1.0,
            "zeta": 0.0,
            "rho": 0.0,
        },
    )
    first, second = resolve(BASE), resolve(replace(BASE, sizes=(8, 4), gamma=(0.1, 0.2)))
    assert second.sizes == (8, 4) and first.seeds == second.seeds
    assert first.seeds[4] != first.seeds[8]
    assert first.seeds[4]["instance"] != first.seeds[4]["initialization"]


@pytest.mark.parametrize("ensemble", ["wpe", "gaussian_sk"])
@pytest.mark.parametrize("mode", ["best_single_config", "pooled_any_member"])
@pytest.mark.parametrize("chi", [0.0, (0.0, 0.5)])
def test_scaling_honors_explicit_cpu_with_other_default_device(tmp_path, ensemble, mode, chi):
    cfg = replace(
        BASE,
        ensemble=ensemble,
        evaluation_mode=mode,
        chi=chi,
        output_root=tmp_path,
        run_name="explicit-cpu",
    )
    with torch.device("meta"):
        root = runner.run(cfg)
        fit = fit_scaling([point(4, 2), point(8, 4)], "integration_steps", 16)
    assert (root / "summary.json").is_file()
    assert fit["prediction"] == pytest.approx(8.0)


def test_ladders_budgets_and_grid():
    cfg = replace(
        BASE,
        sizes=Ladder(2, 7, 3),
        budgets=Ladder(0, 5),
        gamma=Ladder(0.01, 1.0, 3, "log"),
        delta=(-0.1, 0.1),
    )
    r = resolve(cfg)
    assert r.sizes == (2, 5, 7) and r.budgets == (0, 3, 5)
    assert r.active_parameters == ("gamma", "delta") and len(r.configurations) == 6
    assert [v["gamma"] for v in r.configurations] == pytest.approx([0.01, 0.01, 0.1, 0.1, 1, 1])
    assert [v["delta"] for v in r.configurations] == [-0.1, 0.1] * 3
    assert resolve(replace(BASE, budgets=(3, 9))).budgets == (3, 9)
    assert resolve(replace(BASE, budgets=Ladder(10, 100, spacing="log"))).budgets == (10, 100)
    assert Ladder(7, 7, 1).values() == (7,)


@pytest.mark.parametrize(
    "rho_args",
    [
        ["--rho", "0.5,0.75,1"],
        ["--rho-min", "0.5", "--rho-max", "1", "--rho-count", "3", "--rho-spacing", "linear"],
    ],
)
def test_threshold_coefficient_and_exponent_sweep(rho_args, tmp_path, capsys):
    cfg, dry = parse_args(BASE, ["--delta", "0.8,1.2", *rho_args, "--dry-run"])
    r = resolve(cfg)
    assert dry and r.active_parameters == ("delta", "rho")
    assert [(row["delta"], row["rho"]) for row in r.configurations] == [
        (delta, rho) for delta in (0.8, 1.2) for rho in (0.5, 0.75, 1)
    ]
    for n in r.sizes:
        prepared = r.model._prepare_parameters(torch.zeros((), dtype=r.dtype), n)
        expected = torch.tensor([row["delta"] * n ** (-row["rho"]) for row in r.configurations])
        torch.testing.assert_close(prepared["threshold"].flatten(), expected)
    runner.preview(cfg, r, location=tmp_path / "unused")
    payload = json.loads(capsys.readouterr().out)
    assert payload["parameter_values"]["rho"] == [0.5, 0.75, 1]
    assert payload["parameter_values"]["delta"] == [0.8, 1.2]
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize(
    "sizes,delta,rho,bad_size",
    [
        ((16, 4), 3.0, 0.5, 4),
        ((4, 16), 0.3, -0.5, 16),
    ],
)
def test_effective_threshold_checked_at_every_size(tmp_path, sizes, delta, rho, bad_size):
    cfg = replace(BASE, sizes=sizes, delta=delta, rho=rho, output_root=tmp_path / "unused")
    with pytest.raises(ValueError, match=f"Effective threshold.*N={bad_size}"):
        runner.run(cfg)
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"sizes": (4, 4)},
        {"sizes": (1,)},
        {"sizes": (4.0,)},
        {"sizes": ()},
        {"sizes": None},
        {"sizes": Ladder(2, 3)},
        {"ensemble": "gaussian_sk", "sizes": Ladder(2, 3, 4)},
        {"sizes": Ladder(0, 4, 3, "log")},
        {"budgets": (1,)},
        {"sizes": Ladder(2, 3, 1)},
        {"budgets": -1},
        {"budgets": 2**53},
        {"gamma": (0.0, 0.2), "chi": (0.0, 1.0), "delta": (0.0, 0.5)},
        {"gamma": Ladder(0.0, 1.0, 3, "log")},
        {"gamma": (1.0, 1.0)},
        {"gamma": (1.0, 1.0 + 1e-9)},
        {"chi": 1.1},
        {"delta": 1.1},
        {"eta": float("nan")},
        {"rho": float("nan")},
        {"rho": -1e20},
        {"rho": (0.0, 1e-50)},
        {"kappa": -1},
        {"zeta": -1e20},
        {"batch_size": 0},
        {"dtype": "float16"},
        {"device": "mps"},
        {"integrator": "other"},
        {"dt_min": 1.0, "dt_max": 0.5},
        {"epsilon": 0},
        {"h0": 0},
        {"band_half_width": 0.6},
        {"energy_tolerance": 0},
        {"stop_check_interval": 0},
        {"evaluation_mode": "bad"},
        {"time_metric": "bad"},
        {"alpha": 0},
        {"initialization_seed": True},
    ],
)
def test_invalid_configuration(changes):
    with pytest.raises((ValueError, TypeError, RuntimeError, OverflowError)):
        resolve(replace(BASE, **changes))


@pytest.mark.parametrize("alpha,p,q", [(0.9, 9, 10), (0.95, 19, 20), (1 / 3, 1, 3)])
@pytest.mark.parametrize("spacing", ["linear", "log"])
def test_wpe_ladders_preserve_density(alpha, p, q, spacing):
    cfg = replace(BASE, alpha=alpha, sizes=Ladder(2 * q, 8 * q, 5, spacing))
    sizes = resolve(cfg).sizes
    expected_multiples = (2, 4, 5, 7, 8) if spacing == "linear" else (2, 3, 4, 6, 8)
    assert sizes == tuple(q * k for k in expected_multiples)
    for n in sizes:
        batch = generate_wpe(
            num_spins=n, batch_size=1, alpha=alpha, seed=0, device="cpu", dtype=torch.float64
        )
        assert batch.num_constraints == p * (n // q)
        assert batch.realized_alpha == alpha


@pytest.mark.parametrize(
    "alpha,ladder,expected",
    [
        (0.95, Ladder(40, 60, 8, "log"), (40, 60)),
        (0.95, Ladder(41, 49, 8), (40,)),
        (0.95, Ladder(50, 50, 1), (60,)),
        (0.95, Ladder(49.6, 49.6, 1), (40,)),
        (0.95, Ladder(2, 2, 1), (20,)),
        (1 / 3, Ladder(2, 2, 1), (3,)),
        (1.0, Ladder(2, 3, 4), (2, 3)),
    ],
)
def test_wpe_size_snapping_and_duplicate_removal(alpha, ladder, expected):
    resolved = resolve(replace(BASE, alpha=alpha, sizes=ladder))
    assert resolved.sizes == expected
    assert resolved.budgets == (BASE.budgets,) * len(expected)


def test_wpe_log_ladder_example_and_preview(tmp_path, capsys):
    cfg, dry = parse_args(
        BASE,
        [
            "--alpha",
            "0.95",
            "--size-min",
            "50",
            "--size-max",
            "1600",
            "--size-count",
            "16",
            "--size-spacing",
            "log",
            "--dry-run",
        ],
    )
    expected = (60, 80, 100, 120, 160, 200, 260, 320, 400, 500, 640, 800, 1000, 1260, 1600)
    assert dry and resolve(cfg).sizes == expected
    payload = runner.preview(cfg, location=tmp_path / "unused")
    assert payload["requested_size_count"] == 16
    assert payload["resolved_size_count"] == 15
    assert [row["size"] for row in payload["size_budgets"]] == list(expected)
    assert all(row["realized_alpha"] == 0.95 for row in payload["size_budgets"])
    assert all(
        row["num_constraints"] == 19 * (row["size"] // 20) for row in payload["size_budgets"]
    )
    printed = json.loads(capsys.readouterr().out)
    assert printed["requested_size_count"] == 16 and printed["resolved_size_count"] == 15
    assert printed["size_budgets"] == payload["size_budgets"]
    assert not (tmp_path / "unused").exists()


def test_wpe_budgets_follow_retained_size_count():
    cfg = replace(BASE, alpha=0.95, sizes=Ladder(40, 60, 8, "log"))
    assert resolve(replace(cfg, budgets=Ladder(10, 100))).budgets == (10, 100)
    assert resolve(replace(cfg, budgets=(7, 9))).budgets == (7, 9)
    with pytest.raises(ValueError, match="per resolved size"):
        resolve(replace(cfg, budgets=(7,) * 8))


def test_wpe_manual_sizes_require_compatibility_and_preserve_order():
    cfg = replace(BASE, alpha=0.9, sizes=(100, 50), budgets=(7, 9))
    assert resolve(cfg).sizes == (100, 50)
    assert resolve(cfg).budgets == (7, 9)
    with pytest.raises(ValueError, match=r"51.*multiples of 10"):
        resolve(replace(cfg, sizes=(50, 51)))
    with pytest.raises(ValueError, match="unique"):
        resolve(replace(cfg, sizes=(50, 50)))


@pytest.mark.parametrize("alpha", [0, -1, float("nan"), float("inf"), True, "0.9"])
def test_wpe_alpha_validation_before_snapping(alpha):
    with pytest.raises((ValueError, TypeError), match="alpha"):
        resolve(replace(BASE, alpha=alpha, sizes=Ladder(40, 60, 8)))


@pytest.mark.parametrize("alpha", [0.1 + 0.2, 1 / 1_000_001])
def test_wpe_fraction_recovery_rejects_nonmatching_float(alpha):
    with pytest.raises(ValueError, match="denominator at most 1,000,000"):
        resolve(replace(BASE, alpha=alpha))


def test_wpe_rejects_generator_constraint_roundoff():
    with pytest.raises(ValueError, match="Generator rounding"):
        resolve(replace(BASE, sizes=(2**53 + 1,)))


def test_sk_size_ladder_ignores_alpha_and_keeps_integer_rounding():
    cfg = replace(BASE, ensemble="gaussian_sk", alpha=0.95, sizes=Ladder(40, 60, 5))
    assert resolve(cfg).sizes == (40, 45, 50, 55, 60)
    assert resolve(replace(cfg, sizes=(51, 40))).sizes == (51, 40)


def test_explicit_cuda_never_falls_back():
    if torch.cuda.is_available():
        assert resolve(replace(BASE, device="cuda")).device.type == "cuda"
    else:
        with pytest.raises(ValueError, match="CUDA"):
            resolve(replace(BASE, device="cuda"))


def test_cli_overrides_and_inactive_sk_controls():
    cfg, dry = parse_args(
        BASE,
        [
            "--sizes",
            "16,4",
            "--budgets",
            "5,9",
            "--gamma-min",
            ".01",
            "--gamma-max",
            ".1",
            "--gamma-count",
            "3",
            "--gamma-spacing",
            "log",
            "--delta=-.1,.1",
            "--dtype",
            "float64",
            "--no-plots",
            "--dry-run",
        ],
    )
    r = resolve(cfg)
    assert dry and r.sizes == (16, 4) and r.budgets == (5, 9)
    assert r.dtype == torch.float64 and len(r.configurations) == 6 and not cfg.generate_plots
    cfg, _ = parse_args(
        BASE,
        [
            "--size-min",
            "4",
            "--size-max",
            "16",
            "--size-count",
            "3",
            "--budget-min",
            "10",
            "--budget-max",
            "1000",
            "--budget-spacing",
            "log",
        ],
    )
    assert resolve(cfg).budgets == (10, 100, 1000)
    assert resolve(cfg).sizes == (4, 10, 16)
    cfg, _ = parse_args(
        BASE, ["--gamma", ".7", "--num-steps", "12", "--integrator", "fixed", "--dt", ".25"]
    )
    assert resolve(cfg).configurations[0]["gamma"] == 0.7 and cfg.budgets == 12
    cfg = replace(
        BASE,
        ensemble="gaussian_sk",
        alpha=-1,
        band_half_width=-1,
        time_metric="inactive",
        stop_check_interval=0,
        energy_tolerance=-1,
    )
    resolve(cfg)  # These controls do not affect SK.


@pytest.mark.parametrize(
    "args",
    [
        ["--sizes", "4,8", "--size-count", "2"],
        ["--num-steps", "5", "--budget-min", "1"],
        ["--gamma", ".1", "--gamma-min", ".01"],
        ["--gamma-min", ".01"],
        ["--num-steps", "1", "--budgets", "1,2"],
    ],
)
def test_conflicting_cli_modes(args):
    with pytest.raises(SystemExit):
        parse_args(BASE, args)


@pytest.mark.parametrize("width,expected", [(0.0, [2, 2, 2]), (0.25, [1, 2, 3]), (0.5, [0, 2, 4])])
def test_quantile_bands(width, expected):
    cfg = replace(BASE, band_half_width=width, time_metric="integration_steps")
    summary, _ = summarize(cfg, resolve(cfg), 4, 10, result([[1, 2, 3, 4]]))
    bands = summary["metrics"]["integration_steps"]
    assert [bands[k]["value"] for k in ("lower", "median", "upper")] == expected


def test_partial_thresholds_not_solved_only_median():
    cfg = replace(BASE, band_half_width=0.25, time_metric="integration_steps")
    summary, _ = summarize(cfg, resolve(cfg), 4, 10, result([[1, -1, -1, -1]]))
    bands = summary["metrics"]["integration_steps"]
    assert bands["lower"]["value"] == 1 and bands["median"]["value"] is None
    assert bands["upper"]["value"] is None
    cfg = replace(cfg, evaluation_mode="best_single_config", chi=(0.0, 0.5), band_half_width=0.5)
    summary, _ = summarize(cfg, resolve(cfg), 4, 10, result([[1, 2, -1, -1], [2, -1, -1, -1]]))
    assert summary["selected_configuration"] is None
    assert summary["metrics"]["integration_steps"]["lower"]["value"] == 0
    assert summary["per_configuration"][0]["integration_steps_median"] == 2
    assert summary["metrics"]["integration_steps"]["median"]["value"] is None


def test_ode_selected_config_and_separate_pooled_winners():
    cfg = replace(BASE, chi=(0.0, 0.5), evaluation_mode="best_single_config")
    raw = result(
        [[1, 2, -1, -1], [3, 4, -1, -1]],
        [[10.0, 20.0, -1.0, -1.0], [3.0, 4.0, -1.0, -1.0]],
        [[100.0] * 4, [10.0] * 4],
    )
    summary, _ = summarize(cfg, resolve(cfg), 4, 10, raw)
    assert summary["selected_configuration"] == 1
    assert summary["metrics"]["integration_steps"]["median"]["value"] == 4
    assert summary["metrics"]["ode_time"]["median"]["value"] == 4
    cfg = replace(cfg, evaluation_mode="pooled_any_member")
    summary, data = summarize(cfg, resolve(cfg), 4, 10, raw)
    assert summary["metrics"]["integration_steps"]["median"]["value"] == 2
    assert data["metrics"]["integration_steps"]["winners"].tolist() == [0, 0, -1, -1]
    assert data["metrics"]["ode_time"]["winners"].tolist() == [1, 1, -1, -1]
    assert data["metrics"]["ode_time"]["contributions"].tolist() == [0.0, 0.5]


def test_provisional_ode_minima_excluded_from_figures():
    cfg = replace(BASE, chi=(0.0, 0.5))
    raw = result(
        [[1, 1, -1, -1], [-1] * 4], [[10.0, 10.0, -1, -1], [-1.0] * 4], [[20.0] * 4, [2.0] * 4]
    )
    summary, data = summarize(cfg, resolve(cfg), 4, 10, raw)
    assert summary["metrics"]["ode_time"]["median"]["value"] is None
    assert not data["metrics"]["ode_time"]["visible"].any()
    assert data["metrics"]["ode_time"]["horizon"] == 2
    assert summary["metrics"]["integration_steps"]["median"]["value"] == 1
    cfg = replace(cfg, evaluation_mode="best_single_config")
    summary, _ = summarize(cfg, resolve(cfg), 4, 10, raw)
    assert summary["selected_configuration"] is None


def test_sk_best_configuration_and_pooling():
    raw = SearchResult(
        10,
        "budget_exhausted",
        best_energy=torch.tensor([[-5.0, -1.0, -2.0, -4.0], [-3.0, -3.0, -4.0, -2.0]]).double(),
        best_step=torch.tensor([[1, 3, 4, 5], [6, 1, 2, 3]]),
    )
    cfg = replace(
        BASE, ensemble="gaussian_sk", chi=(0.0, 0.5), evaluation_mode="best_single_config"
    )
    summary, data = summarize(cfg, resolve(cfg), 4, 10, raw)
    assert summary["selected_configuration"] == 0  # Equal means: first index.
    assert summary["mean_best_energy_per_spin"] == -0.75
    assert "metrics" not in summary
    cfg = replace(cfg, evaluation_mode="pooled_any_member")
    summary, data = summarize(cfg, resolve(cfg), 4, 10, raw)
    assert data["selected_winners"].tolist() == [0, 1, 1, 0]
    assert summary["mean_best_energy_per_spin"] == -1.0


def point(n, median, resolved=True):
    return {
        "num_spins": n,
        "metrics": {
            "integration_steps": {
                "median": {"value": median, "resolved": resolved},
                "lower": {"value": median, "resolved": resolved},
                "upper": {"value": median, "resolved": resolved},
            }
        },
    }


def test_fits_exclude_zero_missing_and_require_distinct_sizes():
    rows = [point(4, 32), point(8, 128), point(16, None, False), point(32, 0)]
    fit = fit_scaling(rows, "integration_steps", 64)
    assert fit["num_points"] == 2 and fit["available"]
    assert fit["prefactor"] == pytest.approx(2.0) and fit["exponent"] == pytest.approx(2.0)
    assert fit["prediction"] == pytest.approx(8192.0)
    assert not fit_scaling(rows[:1] * 2, "integration_steps")["available"]
    assert not fit_scaling(rows[2:], "integration_steps")["available"]


@pytest.mark.parametrize("medians", [(1.0, 2.0), (2.0, 1.0)])
def test_unrepresentable_fit_prefactor_is_unavailable(medians):
    rows = [point(n, t) for n, t in zip((1599, 1600), medians, strict=True)]
    fit = fit_scaling(rows, "integration_steps", 1601)
    assert not fit["available"] and fit["prefactor"] is None and fit["prediction"] is None


@pytest.mark.parametrize(
    "size_args,expected",
    [
        (["--sizes", "8,4"], [8, 4]),
        (
            [
                "--size-min",
                "4",
                "--size-max",
                "16",
                "--size-count",
                "3",
                "--size-spacing",
                "linear",
            ],
            [4, 10, 16],
        ),
        (["--size-min", "4", "--size-max", "16", "--size-count", "3"], [4, 8, 16]),
    ],
)
def test_dry_run_from_outside_creates_no_outputs(tmp_path, size_args, expected):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    p = subprocess.run(
        [
            sys.executable,
            "-B",
            str(SCRIPT),
            "--dry-run",
            *size_args,
            "--num-steps",
            "0",
            "--device",
            "cpu",
            "--output-root",
            str(tmp_path / "unused"),
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    payload = json.loads(p.stdout)
    assert [x["size"] for x in payload["size_budgets"]] == expected
    assert payload["output_directory"].startswith(str(tmp_path / "unused"))
    assert not (tmp_path / "unused").exists()


def test_detached_head_and_exclusive_files(monkeypatch, tmp_path):
    monkeypatch.setattr("dense_ising_dynamics._workflow._git", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="branch_label"):
        runner.run_location(BASE)
    path, _ = runner.run_location(replace(BASE, output_root=tmp_path, branch_label="codex/example"))
    assert path.parts[-4] == "codex_example"
    for label in ("..", "bad label"):
        with pytest.raises(ValueError):
            runner.run_location(replace(BASE, branch_label=label))
    file = tmp_path / "data.json"
    runner.write_json(file, {"a": 1})
    with pytest.raises(FileExistsError):
        runner.write_json(file, {"a": 2})
    assert json.loads(file.read_text()) == {"a": 1}


@pytest.mark.parametrize("ensemble", ["wpe", "gaussian_sk"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_small_script_outputs_are_compact_immutable_and_consistent(
    tmp_path, ensemble, dtype, capsys
):
    cfg = replace(
        BASE,
        ensemble=ensemble,
        dtype=dtype,
        output_root=tmp_path,
        run_name="small",
        chi=(0.0, 0.5),
        time_metric="integration_steps",
        delta=1.2,
        rho=0.5,
    )
    root = runner.run(cfg)
    printed = capsys.readouterr().out
    assert str(root) in printed
    printed_setup, _ = json.JSONDecoder().raw_decode(printed)
    assert printed_setup["output_directory"] == str(root)
    assert printed_setup["batch_size"] == 4
    meta = json.loads((root / "config.json").read_text())
    assert meta["resolved_sizes"] == [4, 8] and meta["environment"]["dtype"] == f"torch.{dtype}"
    assert meta["config"]["rho"] == 0.5 and meta["config"]["delta"] == 1.2
    assert printed_setup["parameter_values"]["rho"] == [0.5]
    for n in (4, 8):
        saved = torch.load(root / f"N{n}/records.pt", weights_only=True)
        tensors = [v for v in saved.values() if isinstance(v, torch.Tensor)]
        assert all(v.device.type == "cpu" for v in tensors)
        assert all(
            v.ndim <= 2
            for k, v in saved.items()
            if isinstance(v, torch.Tensor) and k != "best_spins"
        )
        assert not {"couplings", "state", "memories", "history"} & saved.keys()
        summary = json.loads((root / f"N{n}/summary.json").read_text())
        assert summary["per_configuration"][0]["rho"] == 0.5
        with (root / f"N{n}/configurations.csv").open() as stream:
            row = next(csv.DictReader(stream))
        assert float(row["rho"]) == 0.5 and float(row["delta"]) == 1.2
        if ensemble == "gaussian_sk":
            assert summary["executed_steps"] == 2
            assert saved["best_time"].shape == saved["best_energy"].shape
            assert saved["best_spins"].shape == (2, cfg.batch_size, n)
        else:
            assert "checked_time" not in saved and "planted_energy" in saved
    original = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError):
        runner.run(cfg)
    assert original == {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_completed_size_survives_later_failure(monkeypatch, tmp_path):
    real = runner.generate_gaussian_sk

    def generate(**kwargs):
        if kwargs["num_spins"] == 8:
            raise RuntimeError("later size failed")
        return real(**kwargs)

    monkeypatch.setattr(runner, "generate_gaussian_sk", generate)
    cfg = replace(BASE, ensemble="gaussian_sk", output_root=tmp_path, run_name="partial")
    with pytest.raises(RuntimeError, match="later size"):
        runner.run(cfg)
    roots = list(tmp_path.glob("*/baseline_scaling/*/partial"))
    assert (roots[0] / "N4/summary.json").is_file()
    assert (roots[0] / "N4/scaling_so_far.csv").is_file()
    assert not (roots[0] / "summary.json").exists()


def test_figures_zero_unresolved_and_two_axes(tmp_path):
    from dense_ising_dynamics.scaling.plots import _save, make_figures, plt

    cfg = replace(BASE, gamma=(0.01, 0.1), chi=(0.0, 0.5), generate_plots=True, band_half_width=0.5)
    r = resolve(cfg)
    raw = result([[0, -1, -1, -1]] * 4, [[0.0, -1, -1, -1]] * 4, [[1.0] * 4] * 4, executed=2)
    summary, data = summarize(cfg, r, 4, 2, raw)
    fits = {metric: fit_scaling([summary], metric) for metric in summary["metrics"]}
    make_figures(tmp_path / "figures", cfg, r, summary, data, [summary], fits)
    names = {p.name for p in (tmp_path / "figures").glob("*.png")}
    assert {
        "ode_time_scaling.png",
        "integration_steps_scaling.png",
        "solved_fraction.png",
        "ode_time_median_sweep.png",
        "ode_time_contributions.png",
    } <= names
    assert all(p.stat().st_size > 1000 for p in (tmp_path / "figures").glob("*.png"))
    fig = plt.figure()
    with pytest.raises(FileExistsError):
        _save(fig, tmp_path / "figures/solved_fraction.png")
    plt.close(fig)


def test_one_axis_sk_figure_and_positive_fit(tmp_path):
    from dense_ising_dynamics.scaling.plots import scaling_plot

    cfg = replace(
        BASE,
        ensemble="gaussian_sk",
        gamma=Ladder(0.01, 0.1, 2, "log"),
        generate_plots=True,
        output_root=tmp_path,
        run_name="sk-figure",
        sizes=(4,),
    )
    with torch.device("meta"):
        root = runner.run(cfg)
    assert (root / "N4/figures/mean_best_energy.png").is_file()
    rows = [point(4, 2), point(8, 4), point(16, 0), point(32, None, False)]
    fit = fit_scaling(rows, "integration_steps", 64)
    with torch.device("meta"):
        scaling_plot(tmp_path / "fit.png", rows, "integration_steps", fit, BASE)
    assert (tmp_path / "fit.png").is_file()


def test_scaling_figure_avoids_intermediate_power_overflow(monkeypatch, tmp_path):
    from dense_ising_dynamics.scaling import plots

    # The final curve is finite although evaluating N**exponent would overflow.
    rows = [point(2000, 1e20), point(4000, 1e50)]
    fit = fit_scaling(rows, "integration_steps", 8000)
    assert fit["available"]

    def inspect(fig, path):
        curve = next(line for line in fig.axes[0].lines if line.get_label().startswith("Fit:"))
        assert torch.isfinite(torch.as_tensor(curve.get_ydata())).all()
        assert min(curve.get_ydata()) > 0
        plots.plt.close(fig)

    monkeypatch.setattr(plots, "_save", inspect)
    plots.scaling_plot(tmp_path / "fit.png", rows, "integration_steps", fit, BASE)


@pytest.mark.parametrize("spacing,expected", [("linear", (4, 10, 16)), ("log", (4, 8, 16))])
def test_size_ladder_partial_cli_overrides(spacing, expected):
    configured = replace(BASE, sizes=Ladder(4, 64, 5, spacing))
    config, _ = parse_args(configured, ["--size-max", "16", "--size-count", "3"])
    assert config.sizes == Ladder(4, 16, 3, spacing)
    assert resolve(config).sizes == expected
    config, _ = parse_args(configured, ["--sizes", "16,4"])
    assert resolve(config).sizes == (16, 4)
    assert resolve(config).seeds == resolve(replace(BASE, sizes=(4, 16))).seeds


@pytest.mark.parametrize(
    "args",
    [
        ["--size-count", "3"],
        ["--size-min", "4", "--size-max", "16"],
        ["--size-min", "4", "--size-count", "3"],
        ["--size-max", "16", "--size-count", "3"],
        ["--size-spacing", "log"],
    ],
)
def test_new_size_ladder_requires_complete_range(args, capsys):
    with pytest.raises(SystemExit):
        parse_args(BASE, args)
    assert "A new size ladder requires min/max and count." in capsys.readouterr().err


@pytest.mark.parametrize(
    "sizes,expected",
    [
        ((16, 4), [16, 4]),
        (Ladder(4, 16, 3, "log"), {"minimum": 4, "maximum": 16, "count": 3, "spacing": "log"}),
    ],
)
def test_saved_size_specification_uses_one_field(tmp_path, sizes, expected):
    cfg = replace(BASE, sizes=sizes)
    file = tmp_path / "config.json"
    runner.write_json(file, {"config": cfg, "resolved_sizes": resolve(cfg).sizes})
    saved = json.loads(file.read_text())
    assert saved["config"]["sizes"] == expected
    assert "size_ladder" not in saved["config"]
    assert saved["resolved_sizes"] == list(resolve(cfg).sizes)


def test_progress_cli_preview_and_validation(capsys):
    assert RunConfig().show_progress and RunConfig().progress_interval_seconds == 0.1
    cfg, dry = parse_args(
        BASE, ["--no-progress", "--progress-interval-seconds", "2.5", "--dry-run"]
    )
    assert dry and not cfg.show_progress and cfg.progress_interval_seconds == 2.5
    resolve(cfg)
    printed = runner.preview(cfg)
    assert printed["show_progress"] is False and printed["progress_interval_seconds"] == 2.5
    assert not capsys.readouterr().err
    cfg, _ = parse_args(cfg, ["--progress"])
    assert cfg.show_progress
    for interval in (0, -1, float("nan"), float("inf"), True, "1"):
        with pytest.raises(ValueError, match="progress_interval_seconds"):
            resolve(replace(BASE, progress_interval_seconds=interval))
    with pytest.raises(TypeError, match="show_progress"):
        resolve(replace(BASE, show_progress=1))


@pytest.mark.parametrize("ensemble", ["wpe", "gaussian_sk"])
def test_zero_budget_runner_progress_and_saved_settings(tmp_path, capsys, ensemble):
    cfg = replace(
        BASE,
        ensemble=ensemble,
        sizes=(4,),
        budgets=0,
        output_root=tmp_path,
        run_name="progress",
        progress_interval_seconds=2,
    )
    root = runner.run(cfg)
    rendered = capsys.readouterr().err
    assert "N=4" in rendered
    assert "budget exhausted" in rendered or "target established" in rendered
    metadata = json.loads((root / "config.json").read_text())
    assert metadata["config"]["show_progress"] is True
    assert metadata["config"]["progress_interval_seconds"] == 2
    runner.run(replace(cfg, run_name="quiet", show_progress=False))
    assert not capsys.readouterr().err
