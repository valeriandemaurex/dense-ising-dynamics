"""Retirement changes active work, not first-passage measurements or random draws."""

import importlib
import json
from dataclasses import replace

import pytest
import torch

from dense_ising_dynamics.cac import CAC
from dense_ising_dynamics.cac import search as cac_search
from dense_ising_dynamics.dynamics import (
    AdaptiveEuler,
    BaselineSpinMemory,
    ForwardEuler,
    Recording,
    search,
)
from dense_ising_dynamics.dynamics._thresholds import best_threshold, pooled_threshold
from dense_ising_dynamics.instances import generate_wpe
from dense_ising_dynamics.parallel_tempering import run_parallel_tempering, temperature_ladder

pt = importlib.import_module("dense_ising_dynamics.parallel_tempering.core")
MODEL = BaselineSpinMemory(chi=0.0, kappa=1.0, gamma=0.02, delta=0.04, eta=1.0, zeta=0.0, rho=0.0)


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def batch(device, dtype=torch.float64):
    return generate_wpe(num_spins=8, batch_size=6, alpha=1, seed=7, device=device, dtype=dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("configurations", [1, 2])
@pytest.mark.parametrize("interval", [1, 100, 1000])
@pytest.mark.parametrize(
    "integrator", [ForwardEuler(0.05), AdaptiveEuler(0.03, 0, 1e-12, 1e-4, 0.2)]
)
@pytest.mark.parametrize("mode", ["pooled_any_member", "best_single_config"])
def test_baseline_retirement_preserves_real_trajectories(
    device, interval, integrator, mode, dtype, configurations
):
    data = batch(device, dtype)
    target = data.planted_energy.clone()
    target[:2] = 1e8  # Known initial successes guarantee a removable prefix.
    target[-1] = -1e8  # Keep a long tail running through the budget.
    common = {
        "model": replace(MODEL, gamma=(0.02, 0.1) if configurations == 2 else 0.02),
        "integrator": integrator,
        "num_steps": 123,
        "seed": 8,
        "target_energy": target,
        "planted_spins": data.planted_spins,
        "stop_fraction": 1.0,
        "stop_check_interval": 7,
        "time_metric": "ode_time",
        "evaluation_mode": mode,
    }
    reference = search(data.couplings, **common)
    compacted = search(data.couplings, retirement_interval=interval, **common)
    for name in (
        "first_hit_step",
        "first_hit_time",
        "first_hit_energy",
        "first_hit_gap",
        "planted_match",
    ):
        torch.testing.assert_close(
            getattr(compacted, name), getattr(reference, name), equal_nan=True
        )
    assert compacted.executed_steps == reference.executed_steps == 123
    assert compacted.stop_reason == reference.stop_reason
    for metric in ("first_hit_step", "first_hit_time"):
        for fraction in (0.5, 1.0):
            function = pooled_threshold if mode == "pooled_any_member" else best_threshold
            a = function(getattr(compacted, metric), fraction, compacted.checked_time)
            b = function(getattr(reference, metric), fraction, reference.checked_time)
            if isinstance(a, tuple):
                torch.testing.assert_close(a[1], b[1])
                a, b = a[0], b[0]
            torch.testing.assert_close(a.value, b.value)
            torch.testing.assert_close(a.resolved, b.resolved)
    if interval < 123:
        first_poll = ((interval + 6) // 7) * 7
        assert compacted.retirement_step[:2].tolist() == [first_poll] * 2
        assert compacted.instance_steps.sum() < reference.instance_steps.sum()
    else:
        assert (compacted.retirement_step == -1).all()
    alive = compacted.retirement_step < 0
    torch.testing.assert_close(compacted.checked_time[:, alive], reference.checked_time[:, alive])


@pytest.mark.parametrize("mode", ["pooled_any_member", "best_single_config"])
@pytest.mark.parametrize("metric", ["integration_steps", "ode_time"])
def test_baseline_all_configurations_and_slow_clocks(monkeypatch, mode, metric):
    j = torch.zeros(4, 2, 2, dtype=torch.float64)
    j[:, 0, 1] = j[:, 1, 0] = torch.arange(1, 5)
    hits = torch.tensor([[2, 3, 6, 7], [4, 7, 9, 11]])
    seen = []
    original_bind = ForwardEuler._bind

    def bind(self, reference, n):
        stepper = original_bind(self, reference, n)
        step = 0

        def advance(model, state):
            nonlocal step
            step += 1
            ids = model.couplings[:, 0, 1].long() - 1
            seen.append(ids.tolist())
            state["spins"][..., 0] = 1
            state["spins"][..., 1] = torch.where(hits[:, ids] == step, 1.0, -1.0)
            return torch.tensor([[0.5], [0.1]]).expand(2, len(ids))

        stepper.advance = advance
        return stepper

    monkeypatch.setattr(ForwardEuler, "_bind", bind)
    common = {
        "model": replace(MODEL, gamma=(0.02, 0.1)),
        "integrator": ForwardEuler(0.1),
        "num_steps": 20,
        "seed": 1,
        "target_energy": -j[:, 0, 1],
        "stop_fraction": 0.75,
        "evaluation_mode": mode,
        "time_metric": metric,
        "stop_check_interval": 3,
        "track_best": True,
        "record_best_spins": True,
        "accumulate_time": True,
        "initial_state": {"spins": torch.tensor([1.0, -1.0]).double().expand(4, 2)},
    }
    reference = search(j, **common)
    seen.clear()
    result = search(j, retirement_interval=2, **common)
    assert result.executed_steps == reference.executed_steps
    torch.testing.assert_close(result.first_hit_step, reference.first_hit_step)
    for name in ("best_energy", "best_step", "best_time", "best_spins"):
        torch.testing.assert_close(getattr(result, name), getattr(reference, name), rtol=0, atol=0)
    if metric == "ode_time":
        torch.testing.assert_close(result.first_hit_time, reference.first_hit_time)
    # At step 3 configuration 1 still needs instance 0; never remove it prematurely.
    assert 0 in seen[min(3, len(seen) - 1)]
    if result.executed_steps > 6:
        assert 0 not in seen[6]


@pytest.mark.parametrize("interval", [1, 100, 1000])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("order", ["fixed", "random"])
@pytest.mark.parametrize("swap_interval", [1, 3])
def test_pt_retirement_preserves_rng_and_first_hits(
    monkeypatch, device, interval, order, swap_interval, dtype
):
    data = batch(device, dtype)
    target = data.planted_energy.clone()
    target[:2] = 1e8
    target[-1] = -1e8
    original = pt._local_sweep
    draws = []
    comparing = False
    step = 0

    def sweep(j, spins, fields, beta, permutation, uniforms):
        nonlocal step
        ids = (j[:, None, 0, 1] == data.couplings[None, :, 0, 1]).long().argmax(1)
        if not comparing:
            draws.append((uniforms.clone(), permutation.clone()))
        else:
            torch.testing.assert_close(uniforms, draws[step][0][:, ids], atol=0, rtol=0)
            torch.testing.assert_close(permutation, draws[step][1])
        step += 1
        return original(j, spins, fields, beta, permutation, uniforms)

    monkeypatch.setattr(pt, "_local_sweep", sweep)
    common = {
        "temperatures": temperature_ladder(4, device=device),
        "num_steps": 123,
        "seed": 8,
        "target_energy": target,
        "planted_spins": data.planted_spins,
        "stop_fraction": 1.0,
        "stop_check_interval": 7,
        "spin_order": order,
        "swap_interval": swap_interval,
    }
    reference = run_parallel_tempering(data.couplings, **common)
    comparing, step = True, 0
    result = run_parallel_tempering(data.couplings, retirement_interval=interval, **common)
    for name in (
        "first_hit_step",
        "first_hit_proposal",
        "first_hit_walker",
        "first_hit_energy",
        "first_hit_gap",
        "first_hit_spins",
        "planted_match",
    ):
        torch.testing.assert_close(getattr(result, name), getattr(reference, name), equal_nan=True)
    assert result.executed_steps == reference.executed_steps == 123
    assert result.stop_reason == reference.stop_reason
    alive = result.work["retirement_step"] < 0
    for name in ("swap_accepted", "swap_attempted", "best_energy", "best_step"):
        torch.testing.assert_close(getattr(result, name)[alive], getattr(reference, name)[alive])
    assert result.work["replica_sweeps_per_instance"] == 123 * 4
    assert result.work["batch_spin_proposals"] == result.work["instance_steps"].sum() * 4 * 8
    if interval < 123:
        assert result.work["batch_spin_proposals"] < reference.work["batch_spin_proposals"]
    else:
        assert (result.work["retirement_step"] == -1).all()


@pytest.mark.parametrize("all_solved", [False, True])
@pytest.mark.parametrize("progress", [False, True])
def test_pt_budget_retirement_saves_new_hits_and_observation_endpoints(all_solved, progress):
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]] * 3, dtype=torch.float64)
    target = torch.full((3,), -1.0, dtype=torch.float64)
    if not all_solved:
        target[-1] = -10.0
    common = {
        "temperatures": torch.tensor([0.01, 0.02]),
        "num_steps": 6,
        "seed": 0,
        "initial_spins": torch.tensor([[[1, -1], [1, -1]]] * 3),
        "target_energy": target,
        "planted_spins": torch.ones((3, 2), dtype=torch.int8),
        "stop_fraction": None,
        "stop_check_interval": 2,
        "progress_callback": (lambda update: None) if progress else None,
        "progress_interval_seconds": 1e6,
    }
    reference = run_parallel_tempering(j, **common)
    endpoint = run_parallel_tempering(j, **(common | {"num_steps": 2}))
    result = run_parallel_tempering(j, retirement_interval=2, **common)
    for name in (
        "first_hit_step",
        "first_hit_proposal",
        "first_hit_walker",
        "first_hit_energy",
        "first_hit_gap",
        "first_hit_spins",
        "planted_match",
    ):
        torch.testing.assert_close(getattr(result, name), getattr(reference, name), equal_nan=True)
    retired = result.work["retirement_step"] >= 0
    assert retired.tolist() == [True, True, all_solved]
    for name in (
        "best_energy",
        "best_spins",
        "best_step",
        "best_proposal",
        "best_walker",
        "swap_accepted",
        "swap_attempted",
    ):
        torch.testing.assert_close(getattr(result, name)[retired], getattr(endpoint, name)[retired])
        torch.testing.assert_close(
            getattr(result, name)[~retired], getattr(reference, name)[~retired]
        )
    assert result.executed_steps == (2 if all_solved else 6)
    assert result.stop_reason == ("all_instances_solved" if all_solved else "budget_exhausted")


@pytest.mark.parametrize("interval", [1, 4, 7, 100])
@pytest.mark.parametrize("restarts", [3, (3, 5), (3, None)])
def test_cac_compaction_cadence_preserves_attempts_and_scores(interval, restarts):
    data = batch("cpu")
    target = data.planted_energy.clone()
    target[:2] = 1e8
    target[-1] = -1e8
    common = {
        "model": CAC(coupling_gain=(0.5, 0.7)),
        "num_steps": 19,
        "seed": 9,
        "dt": 0.05,
        "target_energy": target,
        "stop_fraction": None,
        "restart_interval": restarts,
        "stop_check_interval": 2,
        "failure_policy": "disqualify",
    }
    reference = cac_search(data.couplings, retirement_interval=1, **common)
    result = cac_search(data.couplings, retirement_interval=interval, **common)
    for name in (
        "first_hit_step",
        "first_hit_time",
        "first_hit_attempt",
        "first_hit_energy",
        "restart_counts",
        "trajectory_updates",
        "valid_configurations",
    ):
        torch.testing.assert_close(getattr(result, name), getattr(reference, name), equal_nan=True)
    assert result.trajectory_updates[:, 0].tolist() == (
        [3, 3] if restarts == 3 else [3, 19] if restarts == (3, None) else [3, 5]
    )


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_interval_validation_is_shared(value):
    data = batch("cpu")
    calls = [
        (search, {"model": MODEL, "integrator": ForwardEuler(0.1)}),
        (cac_search, {}),
        (run_parallel_tempering, {"temperatures": temperature_ladder(2)}),
    ]
    for function, kwargs in calls:
        with pytest.raises((TypeError, ValueError), match="retirement_interval"):
            function(data.couplings, num_steps=1, seed=1, retirement_interval=value, **kwargs)


def test_retirement_rejects_observation_requests():
    data = batch("cpu")
    with pytest.raises(ValueError, match="recording"):
        search(
            data.couplings,
            model=MODEL,
            integrator=ForwardEuler(0.1),
            num_steps=1,
            seed=1,
            retirement_interval=1,
            recording=Recording(interval=1, spins=2, memories=2),
        )
    with pytest.raises(ValueError, match="final-state"):
        run_parallel_tempering(
            data.couplings,
            temperatures=temperature_ladder(2),
            num_steps=1,
            seed=1,
            retirement_interval=1,
            return_final_spins=True,
        )


@pytest.mark.parametrize("value", ["none", "1", "1000"])
def test_scaling_and_tuning_share_cli_control(value):
    from dense_ising_dynamics.cac.config import ScalingConfig as CACConfig
    from dense_ising_dynamics.cac.config import parse_args as cac_parse
    from dense_ising_dynamics.cac.tuning_config import TuningConfig
    from dense_ising_dynamics.cac.tuning_config import parse_args as tune_parse
    from dense_ising_dynamics.parallel_tempering.config import ScalingConfig as PTConfig
    from dense_ising_dynamics.parallel_tempering.config import parse_args as pt_parse
    from dense_ising_dynamics.scaling.config import RunConfig
    from dense_ising_dynamics.scaling.config import parse_args as baseline_parse

    for config, parse in (
        (CACConfig(), cac_parse),
        (TuningConfig(), tune_parse),
        (PTConfig(), pt_parse),
        (RunConfig(), baseline_parse),
    ):
        assert config.retirement_interval == 100
        updated, _ = parse(config, ["--retirement-interval", value])
        assert updated.retirement_interval == (None if value == "none" else int(value))


@pytest.mark.parametrize("solver", ["baseline", "pt", "cac"])
@pytest.mark.parametrize("budget", [0, 3, 12])
@pytest.mark.parametrize("target_kind", ["none", "unreachable", "initial"])
def test_retirement_edge_cases(solver, budget, target_kind):
    data = batch("cpu")
    common = {"num_steps": budget, "seed": 8, "stop_check_interval": 2, "stop_fraction": 1.0}
    if target_kind != "none":
        common["target_energy"] = torch.full_like(
            data.planted_energy, 1e8 if target_kind == "initial" else -1e8
        )
    if solver == "baseline":
        function = search
        common.update(model=MODEL, integrator=ForwardEuler(0.05))
    elif solver == "pt":
        function = run_parallel_tempering
        common.update(temperatures=temperature_ladder(4))
    else:
        function = cac_search
        common.update(dt=0.05, restart_interval=4)
    reference = function(data.couplings, **common)
    result = function(data.couplings, retirement_interval=2, **common)
    assert result.executed_steps == reference.executed_steps
    assert result.stop_reason == reference.stop_reason
    for name in ("first_hit_step", "first_hit_energy", "best_energy"):
        a, b = getattr(result, name), getattr(reference, name)
        if a is not None:
            torch.testing.assert_close(a, b, equal_nan=True)


def test_cac_compacts_only_at_scheduled_regular_polls(monkeypatch):
    from dense_ising_dynamics.cac.model import BoundCAC

    data = batch("cpu")
    sizes = []
    original = BoundCAC.advance

    def advance(self, *args, **kwargs):
        sizes.append(self.couplings.shape[0])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(BoundCAC, "advance", advance)
    target = torch.full_like(data.planted_energy, -1e8)
    target[:2] = 1e8
    cac_search(
        data.couplings,
        model=CAC(coupling_gain=(0.5, 0.7)),
        num_steps=15,
        seed=4,
        dt=0.05,
        target_energy=target,
        stop_fraction=None,
        restart_interval=(3, 5),
        stop_check_interval=2,
        retirement_interval=3,
        progress_callback=lambda progress: None,
        progress_interval_seconds=1e-12,
    )
    # Check due at 3 executes at poll 4, but configuration 1 is still in its attempt.
    # Its boundary at 5 enables removal at the next scheduled check/poll: step 6.
    assert sizes == [6] * 6 + [4] * 9


@pytest.mark.parametrize("solver", ["baseline", "pt"])
def test_all_retired_instances_end_without_empty_batch(solver):
    data = batch("cpu")
    common = {
        "num_steps": 20,
        "seed": 1,
        "target_energy": torch.full_like(data.planted_energy, 1e8),
        "stop_fraction": None,
        "stop_check_interval": 3,
        "retirement_interval": 4,
    }
    if solver == "baseline":
        result = search(data.couplings, model=MODEL, integrator=ForwardEuler(0.01), **common)
        steps, retirement = result.instance_steps, result.retirement_step
    else:
        result = run_parallel_tempering(
            data.couplings, temperatures=temperature_ladder(2), **common
        )
        steps, retirement = result.work["instance_steps"], result.work["retirement_step"]
    assert result.executed_steps == 6
    assert result.stop_reason == "all_instances_solved"
    assert (result.first_hit_step == 0).all()
    assert (steps == 6).all() and (retirement == 6).all()


@pytest.mark.parametrize(
    "solver,mode",
    [
        (solver, mode)
        for solver in ("baseline", "cac")
        for mode in ("pooled_any_member", "best_single_config")
    ]
    + [("pt", None)],
)
def test_scaling_artifacts_preserve_statistics_after_retirement(tmp_path, solver, mode):
    common = {
        "sizes": (6, 8),
        "budgets": 37,
        "batch_size": 12,
        "dtype": "float64",
        "device": "cpu",
        "band_half_width": 0.5,
        "stop_check_interval": 2,
        "output_root": tmp_path,
        "show_progress": False,
        "generate_plots": False,
    }
    if solver == "baseline":
        from dense_ising_dynamics.scaling.config import RunConfig
        from dense_ising_dynamics.scaling.runner import run

        config = RunConfig(**common, evaluation_mode=mode, chi=(0.0, 0.4))
    elif solver == "cac":
        from dense_ising_dynamics.cac.config import ScalingConfig
        from dense_ising_dynamics.cac.workflows import run

        config = ScalingConfig(
            **common, evaluation_mode=mode, coupling_gain=(0.5, 0.7), restart_interval=5
        )
    else:
        from dense_ising_dynamics.parallel_tempering.config import ScalingConfig
        from dense_ising_dynamics.parallel_tempering.workflows import run

        config = ScalingConfig(**common, num_replicas=2)
    reference = run(replace(config, retirement_interval=None, run_name="full"))
    compacted = run(replace(config, retirement_interval=4, run_name="compacted"))
    saved_work = 0
    for n in common["sizes"]:
        left = reference / f"N{n}"
        right = compacted / f"N{n}"
        before = torch.load(left / "records.pt", weights_only=True)
        after = torch.load(right / "records.pt", weights_only=True)
        for name in before:
            if name.startswith("first_hit_") or name == "planted_match":
                torch.testing.assert_close(after[name], before[name], equal_nan=True)
        a = json.loads((left / "summary.json").read_text())
        b = json.loads((right / "summary.json").read_text())
        assert a["metrics"] == b["metrics"]
        assert a["executed_steps"] == b["executed_steps"]
        assert a["stop_reason"] == b["stop_reason"]
        if solver == "pt":
            assert a["solved_fraction"] == b["solved_fraction"]
            saved_work += a["work"]["batch_spin_proposals"] - b["work"]["batch_spin_proposals"]
        else:
            assert a["selected_configuration"] == b["selected_configuration"]
            for old, new in zip(a["per_configuration"], b["per_configuration"], strict=True):
                for name in (
                    "solved_count",
                    "solved_fraction",
                    "planted_match_count",
                    "nonplanted_success_count",
                ):
                    assert old[name] == new[name]
            work = (
                "trajectory_updates" if solver == "cac" else "actual_configuration_instance_updates"
            )
            saved_work += a[work] - b[work]
        fit_name = "fit.json" if solver == "pt" else "fits.json"
        assert json.loads((left / fit_name).read_text()) == json.loads(
            (right / fit_name).read_text()
        )
    assert saved_work > 0


@pytest.mark.parametrize("split", ["train", "validation"])
@pytest.mark.parametrize("interval", [4, 100])
def test_tuning_retirement_preserves_finite_candidate_scores(split, interval):
    from dense_ising_dynamics.cac import tuning
    from dense_ising_dynamics.cac.tuning_config import TuningConfig, resolve

    config = TuningConfig(
        num_nodes=8,
        batch_size=12,
        validation_batch_size=12,
        num_steps=37,
        device="cpu",
        stop_check_interval=2,
    )
    resolved = resolve(config)
    data = tuning._generate(config, resolved, split)
    # Synthetic targets guarantee both retired work and a full-budget tail in each split.
    target = data.planted_energy.clone()
    target[:2] = 1e8
    target[-1] = -1e8
    data = replace(data, planted_energy=target)
    parameters = [
        {
            "pump": 0.2,
            "coupling_gain": gain,
            "target_squared_amplitude": 0.2,
            "control_rate": 0.05,
            "restart_interval": interval,
        }
        for gain, interval in ((0.5, 3), (0.7, 5))
    ]
    reference, before = tuning.evaluate(
        data, parameters, replace(config, retirement_interval=None), resolved, split=split
    )
    scores, after = tuning.evaluate(
        data, parameters, replace(config, retirement_interval=interval), resolved, split=split
    )
    assert before["valid_configurations"].all() and after["valid_configurations"].all()
    torch.testing.assert_close(before["first_hit_step"], after["first_hit_step"])
    for old, new in zip(reference, scores, strict=True):
        for key in ("objective", "solved_count", "solved_fraction", "mean_first_hit_step"):
            assert old[key] == new[key]
    assert after["trajectory_updates"].sum() < before["trajectory_updates"].sum()
