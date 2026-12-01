"""Scientific feedback references, candidate selection, and independent fresh starts."""

import json
import runpy
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest
import torch

from dense_ising_dynamics.parallel_tempering import calibration, workflows
from dense_ising_dynamics.parallel_tempering.calibration import feedback_ladder, monotone_flow
from dense_ising_dynamics.parallel_tempering.config import (
    ScalingConfig,
    StudyConfig,
    parse_args,
    resolve,
)
from dense_ising_dynamics.parallel_tempering.core import run_parallel_tempering, temperature_ladder
from dense_ising_dynamics.parallel_tempering.diagnostics import Recording, _Window


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def settings(**updates):
    return replace(
        StudyConfig(
            num_nodes=4,
            num_steps=8,
            num_replicas=4,
            batch_size=3,
            ladder_mode="adaptive",
            calibration_batch_size=2,
            calibration_rounds=3,
            calibration_steps=12,
            calibration_burn_in_fraction=0.25,
            device="cpu",
            show_progress=False,
            generate_plots=False,
        ),
        **updates,
    )


def test_isotonic_is_least_squares_over_contiguous_block_fits():
    flow = torch.tensor([1, 0.2, 0.8, 0.3, 0.4, 0], dtype=torch.float64)
    fitted = monotone_flow(flow)
    torch.testing.assert_close(
        fitted, torch.tensor([1, 0.5, 0.5, 0.35, 0.35, 0], dtype=torch.float64)
    )
    # Independent exhaustive partitions: an isotonic optimum is a block-mean fit.
    costs = []
    for mask in range(2 ** (flow.numel() - 1)):
        cuts = [0, *(i + 1 for i in range(flow.numel() - 1) if mask & (1 << i)), flow.numel()]
        candidate = torch.cat([flow[a:b].mean().expand(b - a) for a, b in pairwise(cuts)])
        if (candidate.diff() <= 0).all():
            costs.append(float((candidate - flow).square().sum()))
    assert float((fitted - flow).square().sum()) == pytest.approx(min(costs))


@pytest.mark.parametrize("spacing", ["geometric", "linear_temperature", "linear_beta"])
@pytest.mark.parametrize("replicas", [2, 8])
def test_ideal_flow_preserves_any_ladder(spacing, replicas):
    t = temperature_ladder(replicas, spacing=spacing)
    f = torch.linspace(1, 0, replicas, dtype=torch.float64)
    torch.testing.assert_close(feedback_ladder(t, f), t, atol=1e-14, rtol=1e-14)


def test_feedback_concentrates_in_bottleneck_and_skips_zero_mass_intervals():
    t = torch.arange(1, 6, dtype=torch.float64)
    f = torch.tensor([1, 1, 1, 0, 0], dtype=torch.float64)
    torch.testing.assert_close(
        feedback_ladder(t, f), torch.tensor([1, 3.25, 3.5, 3.75, 5], dtype=torch.float64)
    )
    # Quantile exactly at a plateau takes the leftmost inverse without dividing by zero.
    t = torch.arange(1, 6, dtype=torch.float64)
    f = torch.tensor([1, 0.5, 0.5, 0.5, 0], dtype=torch.float64)
    torch.testing.assert_close(
        feedback_ladder(t, f), torch.tensor([1, 1.5, 2, 4.5, 5], dtype=torch.float64)
    )


def test_flow_mean_weights_instances_equally_and_does_not_drop_missing_observations():
    window = _Window(2, 4, 4, 10, "cpu", 0)
    window.cold_count[:] = torch.tensor([[10, 9, 1, 0], [10, 0, 0, 0]])
    window.labelled_count[:] = torch.tensor([[10, 10, 10, 10], [10, 1, 10, 10]])
    aggregate = window.summary(10)["aggregate"]
    assert aggregate["mean_instance_flow"][1] == 0.45
    assert aggregate["flow"][1] == 9 / 11
    assert aggregate["zero_trip_instance_fraction"] == 1
    assert aggregate["round_trip_rate_per_instance_step"] == 0
    window.labelled_count[1, 1] = 0
    assert torch.isnan(window.summary(10)["aggregate"]["mean_instance_flow"][1])


def test_summary_only_recording_and_final_states_do_not_change_dynamics():
    j = torch.zeros((2, 4, 4))
    kwargs = {"temperatures": temperature_ladder(4), "num_steps": 12, "seed": 13}
    full = run_parallel_tempering(j, recording=Recording(1, (0,), 3), **kwargs)
    compact = run_parallel_tempering(
        j, recording=Recording(1, (), 3, False), return_final_spins=True, **kwargs
    )
    assert full.final_spins is None and compact.history is None
    for name in ("best_spins", "best_energy", "swap_accepted"):
        torch.testing.assert_close(getattr(full, name), getattr(compact, name), rtol=0, atol=0)
    for window in ("whole_run", "post_burn_in"):
        for key, value in full.diagnostics[window]["aggregate"].items():
            torch.testing.assert_close(
                value, compact.diagnostics[window]["aggregate"][key], equal_nan=True
            )
    restart = run_parallel_tempering(
        j,
        temperatures=temperature_ladder(4),
        num_steps=0,
        seed=99,
        initial_spins=compact.final_spins,
        return_final_spins=True,
    )
    torch.testing.assert_close(restart.final_spins, compact.final_spins)


def test_selection_uses_raw_flow_and_restarts_states_without_early_stopping(monkeypatch):
    config = settings(calibration_selection="best_measured")
    resolved = resolve(config)
    original = calibration.run_parallel_tempering
    flows = [[1, 0.9, 0.5, 0], [1, 0.4, 0.6, 0], [1, 0.95, 0.95, 0]]
    measured, couplings, seeds = [], [], []
    proposals = []
    update = calibration.feedback_ladder

    def propose(*args):
        result = update(*args)
        proposals.append(result)
        return result

    def solve(j, **kwargs):
        assert kwargs["initial_spins"] is None
        assert kwargs["stop_fraction"] is None
        measured.append(kwargs["temperatures"].clone())
        couplings.append(j)
        seeds.append(kwargs["seed"])
        result = original(j, **kwargs)
        assert result.executed_steps == config.calibration_steps
        assert (result.first_hit_step == 0).all()  # Solved training batch still runs fully.
        assert result.final_spins is None
        window = result.diagnostics["post_burn_in"]
        f = torch.tensor(flows[len(measured) - 1], dtype=torch.float64)
        window["aggregate"]["mean_instance_flow"] = f
        window["per_instance"]["labelled_count"].fill_(100)
        return result

    monkeypatch.setattr(calibration, "run_parallel_tempering", solve)
    monkeypatch.setattr(calibration, "feedback_ladder", propose)
    result = calibration.calibrate_ladder(
        torch.zeros((2, 4, 4)),
        temperatures=resolved.temperatures,
        config=config,
        seeds=resolved.seeds[4]["calibration_pt"],
        recording=resolved.calibration_recording,
        target_energy=torch.zeros(2),
    )
    assert result.selected_round == 1
    assert result.status == "initial_ladder_selected"
    assert len(proposals) == config.calibration_rounds
    assert len(measured) == config.calibration_rounds
    assert all(j is couplings[0] for j in couplings)
    assert seeds == resolved.seeds[4]["calibration_pt"] and len(set(seeds)) == len(seeds)
    assert result.selected_origin == "measured" and result.selected_proposal_round is None
    assert result.measured_rounds == [1]
    assert result.rounds[1]["flow_rms_error"] > result.rounds[0]["flow_rms_error"]
    ideal = torch.linspace(1, 0, 4, dtype=torch.float64)
    assert (monotone_flow(torch.tensor(flows[1])) - ideal).square().mean().sqrt() < result.rounds[
        0
    ]["flow_rms_error"]
    assert result.work["pt_steps"] == 36
    torch.testing.assert_close(result.temperatures, measured[0])


@pytest.mark.parametrize("invalid", [False, True])
@pytest.mark.parametrize("policy", ["latest_proposal", "best_measured"])
def test_incomplete_flow_and_invalid_update_keep_running(monkeypatch, invalid, policy):
    config = settings(swap_interval=1 if invalid else 100, calibration_selection=policy)
    r = resolve(config)
    if invalid:

        def bad_proposal(*args):
            raise ValueError("Invalid test proposal")

        monkeypatch.setattr(calibration, "feedback_ladder", bad_proposal)
    result = calibration.calibrate_ladder(
        torch.zeros((2, 4, 4)),
        temperatures=r.temperatures,
        config=config,
        seeds=r.seeds[4]["calibration_pt"],
        recording=r.calibration_recording,
    )
    torch.testing.assert_close(result.temperatures, r.temperatures)
    assert result.work["pt_steps"] == 36
    if invalid:
        assert result.rounds[0]["update_status"] == "invalid_proposal"
        assert (result.selected_round is not None) == (policy == "best_measured")
        assert result.selected_proposal_round is None
    else:
        assert result.status == "inconclusive" and result.selected_round is None
        assert all(row["update_status"] == "incomplete_flow" for row in result.rounds)
        health = result.rounds[0]["health"]
        assert health["min_swap_acceptance"] is None
        assert health["zero_swap_edges"] == []
        assert health["unattempted_swap_edges"] == [0, 1, 2]
    if policy == "latest_proposal" or not invalid:
        assert result.fallback_reason is not None
        assert result.selected_origin == "initial"


def test_selects_measured_adapted_candidate_and_keeps_earliest_tie(monkeypatch):
    config = settings(calibration_selection="best_measured")
    resolved = resolve(config)
    original = calibration.run_parallel_tempering
    measured = []

    def solve(j, **kwargs):
        result = original(j, **kwargs)
        measured.append(kwargs["temperatures"].clone())
        window = result.diagnostics["post_burn_in"]
        window["per_instance"]["labelled_count"].fill_(100)
        window["aggregate"]["mean_instance_flow"] = (
            torch.tensor([1, 0.95, 0.95, 0], dtype=torch.float64)
            if len(measured) == 1
            else torch.linspace(1, 0, 4, dtype=torch.float64)
        )
        return result

    monkeypatch.setattr(calibration, "run_parallel_tempering", solve)
    result = calibration.calibrate_ladder(
        torch.zeros((2, 4, 4)),
        temperatures=resolved.temperatures,
        config=config,
        seeds=resolved.seeds[4]["calibration_pt"],
        recording=resolved.calibration_recording,
    )
    assert result.selected_round == 2 and result.status == "adapted_ladder_selected"
    torch.testing.assert_close(result.temperatures, measured[1])
    assert not torch.equal(result.temperatures, measured[0])


@pytest.mark.parametrize("policy", ["latest_proposal", "best_measured"])
def test_zero_completed_trips_do_not_invalidate_complete_flow(policy):
    config = settings(
        calibration_rounds=1,
        calibration_steps=4,
        calibration_burn_in_fraction=0,
        calibration_selection=policy,
    )
    resolved = resolve(config)
    counts = []
    result = calibration.calibrate_ladder(
        torch.zeros((2, 4, 4)),
        temperatures=resolved.temperatures,
        config=config,
        seeds=resolved.seeds[4]["calibration_pt"],
        recording=resolved.calibration_recording,
        on_round=lambda row, r: counts.append(
            int(r.diagnostics["post_burn_in"]["aggregate"]["round_trip_count"])
        ),
    )
    assert counts == [0]
    assert (result.selected_round == 1) == (policy == "best_measured")
    assert (result.selected_proposal_round == 1) == (policy == "latest_proposal")
    assert result.rounds[0]["flow_coverage_fraction"] == 1
    assert "zero_completed_trips" in result.rounds[0]["health"]["flags"]
    assert result.rounds[0]["proposed_temperatures"] is not None


@pytest.fixture
def controlled_flow(monkeypatch):
    """Small real PT runs with prescribed feedback, independent of mixing noise."""

    def run(flows, **updates):
        config = settings(calibration_rounds=len(flows), **updates)
        resolved = resolve(config)
        observed = []

        def solve(j, **kwargs):
            result = run_parallel_tempering(j, **kwargs)
            flow = flows[len(observed)]
            observed.append(kwargs["temperatures"].clone())
            window = result.diagnostics["post_burn_in"]
            window["per_instance"]["labelled_count"].fill_(100)
            if flow is None:
                flow = [1, torch.nan, 0.5, 0]
                window["per_instance"]["labelled_count"][0, 1] = 0
            window["aggregate"]["mean_instance_flow"] = torch.tensor(flow, dtype=torch.float64)
            return result

        monkeypatch.setattr(calibration, "run_parallel_tempering", solve)
        return calibration.calibrate_ladder(
            torch.zeros((2, 4, 4)),
            temperatures=resolved.temperatures,
            config=config,
            seeds=resolved.seeds[4]["calibration_pt"],
            recording=resolved.calibration_recording,
        )

    return run


@pytest.mark.parametrize("rounds", [1, 2])
@pytest.mark.parametrize("policy", ["latest_proposal", "best_measured"])
def test_measure_then_propose_and_select(controlled_flow, rounds, policy):
    result = controlled_flow(
        [[1, 0.95, 0.8, 0], [1, 0.75, 0.25, 0]][:rounds],
        calibration_selection=policy,
    )
    initial = temperature_ladder(4)
    first = feedback_ladder(initial, torch.tensor([1, 0.95, 0.8, 0], dtype=torch.float64))
    final = (
        first
        if rounds == 1
        else feedback_ladder(first, torch.tensor([1, 0.75, 0.25, 0], dtype=torch.float64))
    )
    assert result.work["pt_steps"] == 12 * rounds  # No extra validation run.
    assert all(row["proposed_temperatures"] is not None for row in result.rounds)
    if rounds == 2:
        torch.testing.assert_close(result.rounds[1]["temperatures"], first)
    if policy == "latest_proposal":
        torch.testing.assert_close(result.temperatures, final)
        assert result.selected_origin == "proposal"
        assert result.selected_proposal_round == rounds and result.selected_round is None
        assert result.measured_rounds == []
        assert all(
            not torch.equal(row["temperatures"], result.temperatures) for row in result.rounds
        )
    else:
        torch.testing.assert_close(result.temperatures, initial if rounds == 1 else first)
        assert result.selected_origin == "measured"
        assert result.selected_round == rounds and result.selected_proposal_round is None
        assert result.measured_rounds == [rounds]
    assert result.fallback_reason is None


@pytest.mark.parametrize("failure", ["incomplete_flow", "invalid_proposal"])
def test_latest_proposal_survives_a_failed_later_update(controlled_flow, monkeypatch, failure):
    propose = feedback_ladder
    calls = []

    def fail_second(*args):
        calls.append(None)
        if len(calls) == 2:
            raise ValueError("test invalid second proposal")
        return propose(*args)

    monkeypatch.setattr(calibration, "feedback_ladder", fail_second)
    result = controlled_flow(
        [[1, 0.95, 0.8, 0], None if failure == "incomplete_flow" else [1, 0.75, 0.25, 0]]
    )
    torch.testing.assert_close(result.temperatures, result.rounds[0]["proposed_temperatures"])
    assert result.selected_proposal_round == 1 and result.selected_round is None
    assert result.selected_origin == "proposal" and result.measured_rounds == [2]
    assert failure in result.fallback_reason
    assert result.rounds[1]["update_status"] == failure
    assert result.rounds[1]["update_reason"] is not None
    assert result.rounds[1]["proposed_temperatures"] is None


def test_unchanged_proposal_identifies_all_matching_measurements(controlled_flow, monkeypatch):
    monkeypatch.setattr(calibration, "feedback_ladder", lambda t, f: t.clone())
    result = controlled_flow([[1, 0.75, 0.25, 0]] * 2)
    assert result.status == "initial_ladder_selected"
    assert result.selected_origin == "proposal" and result.selected_proposal_round == 2
    assert result.selected_round is None and result.measured_rounds == [1, 2]
    assert all(row["update_status"] == "unchanged" for row in result.rounds)


def test_round_health_distinguishes_zero_swaps_from_missing_attempts():
    window = _Window(2, 4, 4, 10, "cpu", 0)
    window.labelled_count.fill_(10)
    window.labelled_count[0, 1] = 0
    window.swap_attempted[:] = torch.tensor([2, 2, 0])
    window.swap_accepted[:] = torch.tensor([0, 1, 0])
    health = calibration._round_health(window.summary(10))
    assert health["flow_coverage_fraction"] == 7 / 8
    assert health["instances_with_complete_flow"] == 1
    assert health["round_trip_count"] == 0 and health["zero_trip_instance_fraction"] == 1
    assert health["min_swap_acceptance"] == 0
    assert health["zero_swap_edges"] == [0] and health["unattempted_swap_edges"] == [2]
    assert set(health["flags"]) == {
        "incomplete_flow",
        "zero_completed_trips",
        "zero_observed_swaps",
        "unattempted_swap_edges",
    }


def test_calibration_does_not_mask_solver_numerical_failure(monkeypatch):
    config = settings()
    resolved = resolve(config)

    def fail(*args, **kwargs):
        raise FloatingPointError("test solver arithmetic failure")

    monkeypatch.setattr(calibration, "run_parallel_tempering", fail)
    with pytest.raises(FloatingPointError, match="arithmetic failure"):
        calibration.calibrate_ladder(
            torch.zeros((2, 4, 4)),
            temperatures=resolved.temperatures,
            config=config,
            seeds=resolved.seeds[4]["calibration_pt"],
            recording=resolved.calibration_recording,
        )


@pytest.mark.parametrize("ensemble", ["wpe", "gaussian_sk"])
@pytest.mark.parametrize("study", [False, True])
@pytest.mark.parametrize("policy", ["latest_proposal", "best_measured"])
def test_adaptive_workflow_restarts_production_and_separates_artifacts(
    tmp_path, monkeypatch, ensemble, study, policy
):
    common = {
        "ensemble": ensemble,
        "batch_size": 3,
        "num_replicas": 4,
        "ladder_mode": "adaptive",
        "calibration_batch_size": 2,
        "calibration_rounds": 2,
        "calibration_selection": policy,
        "calibration_steps": 8,
        "calibration_burn_in_fraction": 0.25,
        "device": "cpu",
        "generate_plots": False,
        "show_progress": False,
        "output_root": tmp_path,
        "branch_label": "test",
        "stop_check_interval": 1,
    }
    config = (
        StudyConfig(**common, num_nodes=4, num_steps=5)
        if study
        else ScalingConfig(**common, sizes=(4, 8), budgets=5)
    )
    resolved = resolve(config)
    actual_generate = workflows._generate_batch
    batches = {}

    def generate(c, r, n, *, calibration=False):
        result = actual_generate(c, r, n, calibration=calibration)
        batches[n, calibration] = result.couplings.clone()
        return result

    original = workflows.run_parallel_tempering
    calls = []

    def production(j, **kwargs):
        assert kwargs.get("initial_spins") is None
        assert kwargs["seed"] == resolved.seeds[j.shape[1]]["pt"]
        assert kwargs.get("stop_fraction") == (None if study or ensemble == "gaussian_sk" else 0.5)
        calls.append((j.clone(), kwargs.copy()))
        return original(j, **kwargs)

    monkeypatch.setattr(workflows, "_generate_batch", generate)
    monkeypatch.setattr(workflows, "run_parallel_tempering", production)
    location = workflows.run(config)
    for j, kwargs in calls:
        n = j.shape[1]
        directory = location if study else location / f"N{n}"
        saved = torch.load(directory / "records.pt", weights_only=True)
        fresh = original(j, **kwargs)
        for name in ("best_energy", "best_step", "best_spins", "swap_accepted"):
            torch.testing.assert_close(saved[name], getattr(fresh, name), rtol=0, atol=0)
        assert not torch.equal(batches[n, True], batches[n, False][:2])
        summary = json.loads((directory / "summary.json").read_text())
        cal = json.loads((directory / "calibration" / "summary.json").read_text())
        assert cal["selection_policy"] == policy
        for key in (
            "selected_origin",
            "selected_round",
            "selected_proposal_round",
            "measured_rounds",
            "round_health",
        ):
            assert summary["calibration"][key] == cal[key]
        assert cal["temperatures"] == summary["temperatures"] == saved["temperatures"].tolist()
        torch.testing.assert_close(saved["temperatures"], kwargs["temperatures"])
        assert cal["work"]["pt_steps"] == 16
        assert summary["work"]["pt_steps"] == fresh.executed_steps
        assert fresh.executed_steps <= 5
        if study or ensemble == "gaussian_sk":
            assert fresh.executed_steps == 5
        torch.testing.assert_close(
            saved["temperatures"],
            torch.load(directory / "calibration" / "ladder.pt", weights_only=True),
        )
        for i in (1, 2):
            round_dir = directory / "calibration" / f"round_{i:02d}"
            records = torch.load(round_dir / "records.pt", weights_only=True)
            assert records["executed_steps"] == 8
            assert records["diagnostics"]["post_burn_in"]["start_step"] == 2
            assert (round_dir / "trajectories.pt").exists() == study
            assert "final_spins" not in records


def test_cli_seeds_defaults_and_adaptive_dry_run(tmp_path):
    config, dry = parse_args(
        settings(),
        [
            "--dry-run",
            "--calibration-rounds",
            "2",
            "--calibration-sample-count",
            "0",
            "--calibration-selection",
            "best_measured",
        ],
    )
    assert dry and config.calibration_rounds == 2 and config.calibration_sample_count == 0
    assert StudyConfig().stop_mode == "budget"
    assert config.calibration_selection == "best_measured"
    assert StudyConfig().calibration_rounds == 1
    assert StudyConfig().calibration_selection == "latest_proposal"
    assert StudyConfig().calibration_steps == 5000 and StudyConfig().calibration_batch_size == 100
    a = resolve(config)
    b = resolve(
        replace(
            config,
            calibration_seed=19,
            calibration_rounds=4,
            calibration_batch_size=5,
            calibration_selection="latest_proposal",
        )
    )
    fixed = resolve(replace(config, ladder_mode="fixed"))
    for purpose in ("pt", "instance", "recording"):
        assert a.seeds[4][purpose] == b.seeds[4][purpose] == fixed.seeds[4][purpose]
    assert a.seeds[4]["calibration_instance"] != b.seeds[4]["calibration_instance"]
    assert a.seeds[4]["calibration_instance"] != a.seeds[4]["instance"]
    with torch.device("meta"):
        payload = workflows.preview(replace(config, output_root=tmp_path, branch_label="test"))
    assert payload["size_budgets"][0]["calibration"]["total_pt_steps"] == 24
    assert payload["size_budgets"][0]["calibration"]["selection_policy"] == "best_measured"
    assert payload["initial_temperatures"] == a.temperatures.tolist()
    assert payload["initial_inverse_temperatures"] == a.temperatures.reciprocal().tolist()
    assert "temperatures" not in payload and "inverse_temperatures" not in payload
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("script", ["run_pt_study.py", "run_pt_scaling.py"])
def test_script_defaults_and_overrides(script):
    root = Path(__file__).resolve().parents[1]
    config = runpy.run_path(str(root / "scripts" / "parallel_tempering" / script))["SETTINGS"]
    assert config.dtype == "float64" and StudyConfig().dtype == "float32"
    assert config.calibration_rounds == 1 and config.calibration_steps == 5000
    assert config.calibration_selection == "latest_proposal" and config.ladder_mode == "adaptive"
    assert config.num_replicas == 64 and config.temperature_min == 0.125
    override, _ = parse_args(
        config,
        [
            "--dtype",
            "float32",
            "--calibration-rounds",
            "3",
            "--calibration-selection",
            "best_measured",
            "--ladder-mode",
            "fixed",
        ],
    )
    assert override.dtype == "float32" and override.calibration_rounds == 3
    assert override.calibration_selection == "best_measured"
    assert override.ladder_mode == "fixed"
    with pytest.raises(SystemExit):
        parse_args(config, ["--calibration-selection", "unknown"])


@pytest.mark.parametrize(
    "update",
    [
        {"calibration_rounds": 0},
        {"calibration_steps": 0},
        {"calibration_batch_size": 0},
        {"calibration_burn_in_fraction": 1},
        {"calibration_burn_in_fraction": float("nan")},
        {"calibration_sample_count": 3},
        {"calibration_recording_interval": 0},
        {"ladder_mode": "unknown"},
        {"calibration_selection": "unknown"},
    ],
)
def test_invalid_configuration(update):
    with pytest.raises((ValueError, TypeError)):
        resolve(settings(**update))


@pytest.mark.parametrize("policy", ["latest_proposal", "best_measured"])
def test_adaptive_study_plots_and_inconclusive_status(tmp_path, policy):
    config = settings(
        output_root=tmp_path,
        branch_label="test",
        calibration_rounds=1,
        calibration_selection=policy,
        calibration_steps=2,
        swap_interval=100,
        generate_plots=True,
    )
    location = workflows.run(config)
    cal = json.loads((location / "calibration" / "summary.json").read_text())
    assert cal["status"] == "inconclusive"
    for name in ("flows", "ladders", "scores", "round_trip_rates"):
        assert (
            (location / "calibration" / "figures" / f"{name}.png")
            .read_bytes()
            .startswith(b"\x89PNG")
        )
    assert (
        location / "calibration" / "round_01" / "figures" / "instance_0_paths.png"
    ).exists() or (
        location / "calibration" / "round_01" / "figures" / "instance_1_paths.png"
    ).exists()
    assert (location / "figures" / "mean_instance_flow.png").exists()


@pytest.mark.parametrize("policy", ["latest_proposal", "best_measured"])
def test_calibration_figures_separate_production_from_measurements(
    tmp_path, monkeypatch, controlled_flow, policy
):
    import matplotlib.pyplot as plt

    from dense_ising_dynamics.parallel_tempering import plots

    result = controlled_flow([[1, 0.95, 0.8, 0]], calibration_selection=policy)
    summary = workflows.json_tree(workflows.cpu_tree(result)) | {
        "num_spins": 4,
        "burn_in_steps": 3,
        "round_diagnostics": [
            {
                window: {"aggregate": {"round_trip_rate_per_instance_step": 0.0}}
                for window in ("whole_run", "post_burn_in")
            }
        ],
    }
    captured = {}
    save = plots._save

    def capture(fig, path):
        ax = fig.axes[0]
        captured[path.name] = {
            "lines": [(list(line.get_xdata()), list(line.get_ydata())) for line in ax.lines],
            "labels": [label.get_text() for label in ax.get_xticklabels()],
            "text": " ".join(text.get_text() for text in fig.texts),
        }
        save(fig, path)

    monkeypatch.setattr(plots, "_save", capture)
    plots.calibration_figures(tmp_path / "figures", settings(calibration_selection=policy), summary)
    assert captured["ladders.png"]["labels"] == ["Round 1", "Production"]
    for slot in range(4):
        xs, ys = captured["ladders.png"]["lines"][slot]
        assert xs == [1, 2]
        assert ys == [summary["rounds"][0]["temperatures"][slot], summary["temperatures"][slot]]
    assert captured["scores.png"]["lines"][0][0] == [1]
    assert len(captured["flows.png"]["lines"]) == 3  # Raw, smoothed, ideal; no proposal flow.
    assert ("unmeasured" in captured["ladders.png"]["text"]) == (policy == "latest_proposal")
    assert not plt.get_fignums()
