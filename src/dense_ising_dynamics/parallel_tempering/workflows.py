"""Study/scaling orchestration, compact summaries, and exclusive local artifacts."""

import json
import math
import platform
import sys
from contextlib import contextmanager
from dataclasses import fields, is_dataclass, replace
from time import perf_counter

import torch
from tqdm import tqdm

from .._workflow import _jsonable, run_location, write_csv, write_json
from ..dynamics._thresholds import member_thresholds
from ..instances import _resolve_density, generate_gaussian_sk, generate_wpe
from ..scaling.reporting import fit_scaling
from .calibration import calibrate_ladder
from .config import ScalingConfig, resolve
from .core import run_parallel_tempering


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if is_dataclass(value):
        return {f.name: cpu_tree(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [cpu_tree(item) for item in value]
    return value


def json_tree(value):
    if isinstance(value, torch.Tensor):
        return json_tree(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {key: json_tree(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_tree(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def preview(config, resolved=None, *, project_root=None, location=None):
    r = resolved or resolve(config)
    kind = "pt_scaling" if isinstance(config, ScalingConfig) else "pt_study"
    if location is None:
        location, _ = run_location(config, project_root=project_root, experiment=kind)
    sizes = []
    for n, budget in zip(r.sizes, r.budgets, strict=True):
        # Couplings + double energy cache (aliased for double inputs) + triangular cache.
        matrix_bytes = config.batch_size * n * n * (16 if r.dtype == torch.float64 else 20)
        row = {
            "size": n,
            "budget_pt_steps": budget,
            "budget_replica_sweeps": budget * config.num_replicas,
            "coupling_and_energy_cache_bytes": matrix_bytes,
            "additional_state_storage": "O(instances * replicas * spins); histories additional",
            "seeds": r.seeds[n],
        }
        if config.ladder_mode == "adaptive":
            steps = config.calibration_rounds * config.calibration_steps
            row["calibration"] = {
                "batch_size": config.calibration_batch_size,
                "selection_policy": config.calibration_selection,
                "total_pt_steps": steps,
                "replica_sweeps_per_training_instance": steps * config.num_replicas,
                "feedback_steps_per_round": config.calibration_steps
                - r.calibration_recording.burn_in_steps,
                "coupling_and_energy_cache_bytes": config.calibration_batch_size
                * n
                * n
                * (16 if r.dtype == torch.float64 else 20),
                "excluded_from_production_budget": True,
            }
        if config.ensemble == "wpe":
            _, m = _resolve_density(n, config.alpha, None)
            row.update(num_constraints=m, realized_alpha=m / n)
        sizes.append(row)
    payload = {
        "config": config,
        "device": str(r.device),
        "dtype": str(r.dtype),
        "initial_temperatures": r.temperatures.tolist(),
        "retirement_interval": getattr(config, "retirement_interval", None)
        if config.ensemble == "wpe"
        else None,
        "initial_inverse_temperatures": r.temperatures.reciprocal().tolist(),
        "size_budgets": sizes,
        "recording": r.recording,
        "calibration_recording": r.calibration_recording,
        "budget_unit": "PT steps",
        "plotted_time_unit": "replica-sweeps per instance",
        "measurement": "All visited spin states; float64 verified event energies",
        "output_directory": str(location),
    }
    if r.recording is not None:
        payload["maximum_history_snapshots"] = (
            config.num_steps // config.recording_interval
            + 1
            + bool(config.num_steps % config.recording_interval)
        )
    print(json.dumps(_jsonable(payload), indent=2, allow_nan=False), flush=True)
    return payload


@contextmanager
def _progress(config, n, budget, phase="production"):
    if not config.show_progress:
        yield None
        return
    with tqdm(
        total=budget,
        desc=f"N={n} PT {phase}",
        unit="PT steps",
        dynamic_ncols=True,
        mininterval=0,
        bar_format="{desc}: {n_fmt}/{total_fmt} |{bar}| [{elapsed}, {rate_noinv_fmt}] {postfix}",
    ) as bar:

        def callback(p):
            description = p.status.replace("_", " ")
            if p.observed_solved is not None:
                description += f"; solved={p.observed_solved}/{p.total_instances}"
                if p.required_solved is not None:
                    description += f"; target={p.required_solved}"
            bar.set_postfix_str(description, refresh=False)
            if p.step > bar.n:
                bar.update(p.step - bar.n)
            else:
                bar.refresh()

        yield callback


def summarize(config, n, budget, data):
    energy = data["best_energy"]
    r = config.num_replicas
    summary = {
        "ensemble": config.ensemble,
        "num_spins": n,
        "batch_size": config.batch_size,
        "num_replicas": r,
        "budget_pt_steps": budget,
        "executed_steps": data["executed_steps"],
        "stop_reason": data["stop_reason"],
        "mean_best_energy_per_spin": float(energy.mean() / n),
        "std_best_energy_per_spin": float(energy.std(correction=0) / n),
        "lowest_observed_energy": float(energy.min()),
        "work": json_tree(data["work"]),
        "metrics": {},
    }
    per_instance = []
    for i in range(config.batch_size):
        row = {
            "instance": i,
            "best_energy": float(energy[i]),
            "best_energy_per_spin": float(energy[i] / n),
            "best_step": int(data["best_step"][i]),
            "best_replica_sweeps": int(data["best_step"][i]) * r,
            "best_proposal": int(data["best_proposal"][i]),
            "best_walker": int(data["best_walker"][i]),
        }
        if config.ensemble == "wpe":
            solved = int(data["first_hit_step"][i]) >= 0
            row["solved"] = solved
            for name in (
                "first_hit_step",
                "first_hit_proposal",
                "first_hit_walker",
                "planted_match",
            ):
                row[name] = int(data[name][i]) if solved else None
            for name in ("first_hit_energy", "first_hit_gap"):
                row[name] = float(data[name][i]) if solved else None
            row["first_hit_replica_sweeps"] = row["first_hit_step"] * r if solved else None
            row["planted_energy"] = float(data["planted_energy"][i])
            row["best_energy_excess"] = float(energy[i] - data["planted_energy"][i])
        per_instance.append(row)
    if config.ensemble == "wpe":
        if isinstance(config, ScalingConfig):
            fractions = {
                "lower": 0.5 - config.band_half_width,
                "median": 0.5,
                "upper": 0.5 + config.band_half_width,
            }
        else:
            fractions = {"median": 0.5, "target": config.stop_fraction}
        hits = data["first_hit_step"]
        for metric, multiplier in (("pt_steps", 1), ("replica_sweeps", r)):
            summary["metrics"][metric] = {}
            for label, q in fractions.items():
                threshold = member_thresholds(hits[None, :], q)
                resolved = bool(threshold.resolved[0])
                summary["metrics"][metric][label] = {
                    "fraction": q,
                    "resolved": resolved,
                    "value": int(threshold.value[0]) * multiplier if resolved else None,
                }
        summary.update(
            solved_count=int((hits >= 0).sum()),
            solved_fraction=float((hits >= 0).double().mean()),
            planted_match_count=int((data["planted_match"] == 1).sum()),
            nonplanted_success_count=int((data["planted_match"] == 0).sum()),
        )
    if data["diagnostics"] is not None:
        summary["diagnostics"] = {
            name: None
            if window is None
            else {
                "start_step": window["start_step"],
                "end_step": window["end_step"],
                "aggregate": json_tree(window["aggregate"]),
            }
            for name, window in data["diagnostics"].items()
            if name != "burn_in_steps"
        }
        summary["diagnostics"]["burn_in_steps"] = data["diagnostics"]["burn_in_steps"]
    return summary, per_instance


def _flat_summary(summary):
    row = {key: value for key, value in summary.items() if not isinstance(value, dict)}
    for metric, bands in summary["metrics"].items():
        for name, item in bands.items():
            row[f"{metric}_{name}"] = item["value"]
            row[f"{metric}_{name}_resolved"] = item["resolved"]
    for key, value in summary["work"].items():
        if isinstance(value, (int, float)):
            row[key] = value
    return row


def _save_tensor(path, data):
    with path.open("xb") as stream:
        torch.save(data, stream)


def _generate_batch(config, resolved, n, *, calibration=False):
    kwargs = {
        "num_spins": n,
        "batch_size": config.calibration_batch_size if calibration else config.batch_size,
        "device": resolved.device,
        "dtype": resolved.dtype,
        "seed": resolved.seeds[n]["calibration_instance" if calibration else "instance"],
    }
    return (
        generate_wpe(**kwargs, alpha=config.alpha)
        if config.ensemble == "wpe"
        else generate_gaussian_sk(**kwargs)
    )


def _planted_records(data, batch, ensemble):
    if ensemble == "wpe":
        for name in (
            "planted_spins",
            "planted_energy",
            "analytic_planted_energy",
            "max_constraint_residual",
        ):
            data[name] = cpu_tree(getattr(batch, name))


def _calibrate(config, resolved, n, directory):
    directory.mkdir(exist_ok=False)
    batch = _generate_batch(config, resolved, n, calibration=True)
    round_config = replace(config, batch_size=config.calibration_batch_size)
    round_summaries = []

    def save_round(feedback, result):
        destination = directory / f"round_{feedback['round']:02d}"
        destination.mkdir(exist_ok=False)
        data = cpu_tree(result)
        data.pop("final_spins")
        history, data["history"] = data["history"], None
        _planted_records(data, batch, config.ensemble)
        data["feedback"] = feedback
        summary, rows = summarize(round_config, n, config.calibration_steps, data)
        summary.update(
            feedback, phase=f"calibration round {feedback['round']}", device=str(resolved.device)
        )
        summary = json_tree(summary)
        round_summaries.append(summary)
        _save_tensor(destination / "records.pt", data)
        if history is not None:
            _save_tensor(destination / "trajectories.pt", history)
        write_json(destination / "summary.json", summary)
        write_csv(destination / "instances.csv", rows)
        health = feedback["health"]
        print(
            f"N={n} calibration round {feedback['round']}: {feedback['update_status']}; "
            f"post-settling coverage={health['flow_coverage_fraction']:.3f}; "
            f"trips={health['round_trip_count']}; "
            f"min swap acceptance={health['min_swap_acceptance']}; "
            f"zero-swap edges={health['zero_swap_edges']}; "
            f"unattempted edges={health['unattempted_swap_edges']}"
            + (f"; {feedback['update_reason']}" if feedback["update_reason"] else ""),
            flush=True,
        )
        if config.generate_plots and history is not None:
            from .plots import calibration_round_figures

            calibration_round_figures(destination / "figures", round_config, summary, data, history)

    target = (
        {"target_energy": batch.planted_energy, "planted_spins": batch.planted_spins}
        if config.ensemble == "wpe"
        else {}
    )
    start = perf_counter()
    result = calibrate_ladder(
        batch.couplings,
        temperatures=resolved.temperatures,
        config=config,
        seeds=resolved.seeds[n]["calibration_pt"],
        recording=resolved.calibration_recording,
        progress_factory=lambda i: _progress(
            config, n, config.calibration_steps, f"calibration {i}/{config.calibration_rounds}"
        ),
        on_round=save_round,
        **target,
    )
    summary = json_tree(cpu_tree(result))
    summary.update(
        initial_temperatures=resolved.temperatures.tolist(),
        ensemble=config.ensemble,
        num_spins=n,
        batch_size=config.calibration_batch_size,
        calibration_rounds=config.calibration_rounds,
        calibration_steps=config.calibration_steps,
        burn_in_steps=resolved.calibration_recording.burn_in_steps,
        seeds={k: v for k, v in resolved.seeds[n].items() if k.startswith("calibration_")},
        excluded_from_production_budget=True,
        wall_seconds_including_round_outputs=perf_counter() - start,
        round_diagnostics=[row["diagnostics"] for row in round_summaries],
        round_health=[
            {key: row[key] for key in ("round", "update_status", "update_reason")} | row["health"]
            for row in result.rounds
        ],
    )
    if config.ensemble == "wpe":
        summary.update(
            requested_alpha=batch.requested_alpha,
            realized_alpha=batch.realized_alpha,
            num_constraints=batch.num_constraints,
        )
    write_json(directory / "summary.json", summary)
    _save_tensor(directory / "ladder.pt", result.temperatures)
    if config.generate_plots and resolved.calibration_recording.store_history:
        from .plots import calibration_figures

        calibration_figures(directory / "figures", config, summary)
    print(
        f"N={n} calibration: {result.status}; policy={result.selection_policy}; "
        f"production origin={result.selected_origin}; selected round={result.selected_round}; "
        f"proposal after round={result.selected_proposal_round}; "
        f"measured in rounds={result.measured_rounds or 'none (unmeasured)'}; "
        + (f"{result.fallback_reason} " if result.fallback_reason else "")
        + f"{result.work['pt_steps']} PT steps excluded from production",
        flush=True,
    )
    return result.temperatures, {
        key: summary[key]
        for key in (
            "status",
            "selection_policy",
            "selected_origin",
            "selected_round",
            "selected_proposal_round",
            "measured_rounds",
            "fallback_reason",
            "round_health",
            "temperatures",
            "search_wall_seconds",
            "work",
        )
    }


def run(config, *, project_root=None):
    resolved = resolve(config)
    plot = None
    if config.generate_plots:
        try:
            from .plots import make_figures
        except ImportError as error:
            raise RuntimeError(
                "Install project dependencies with uv sync --locked or python -m pip install ."
            ) from error
        plot = make_figures
    scaling = isinstance(config, ScalingConfig)
    experiment = "pt_scaling" if scaling else "pt_study"
    location, provenance = run_location(config, project_root=project_root, experiment=experiment)
    preview(config, resolved, project_root=project_root, location=location)
    location.mkdir(parents=True, exist_ok=False)
    environment = {
        "python": sys.version,
        "pytorch": str(torch.__version__),
        "platform": platform.platform(),
        "device": str(resolved.device),
        "dtype": str(resolved.dtype),
        "cuda_runtime": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(resolved.device)
        if resolved.device.type == "cuda"
        else platform.machine(),
    }
    write_json(
        location / "config.json",
        {
            "config": config,
            "resolved_sizes": resolved.sizes,
            "resolved_budgets": resolved.budgets,
            "initial_temperatures": resolved.temperatures.tolist(),
            "initial_inverse_temperatures": resolved.temperatures.reciprocal().tolist(),
            "seeds": resolved.seeds,
            "recording": resolved.recording,
            "calibration_recording": resolved.calibration_recording,
            "provenance": provenance,
            "environment": environment,
            "seed_derivation": "SHA256 dense-ising-scaling-v1:base:ensemble:N:purpose; first 8 bytes, big-endian, masked to 63 bits",
        },
    )
    summaries = []
    for size_index, (n, budget) in enumerate(zip(resolved.sizes, resolved.budgets, strict=True)):
        directory = location / f"N{n}" if scaling else location
        if scaling:
            directory.mkdir(exist_ok=False)
        temperatures, calibration = resolved.temperatures, None
        if config.ladder_mode == "adaptive":
            temperatures, calibration = _calibrate(config, resolved, n, directory / "calibration")
        batch = _generate_batch(config, resolved, n)
        target = {}
        if config.ensemble == "wpe":
            fraction = (
                0.5 + config.band_half_width
                if scaling
                else config.stop_fraction
                if config.stop_mode == "fraction"
                else None
            )
            target = {
                "target_energy": batch.planted_energy,
                "planted_spins": batch.planted_spins,
                "energy_tolerance": config.energy_tolerance,
                "stop_fraction": fraction,
                "retirement_interval": config.retirement_interval if scaling else None,
            }
        if resolved.device.type == "cuda":
            torch.cuda.synchronize(resolved.device)
        start = perf_counter()
        with _progress(config, n, budget) as callback:
            result = run_parallel_tempering(
                batch.couplings,
                temperatures=temperatures,
                num_steps=budget,
                seed=resolved.seeds[n]["pt"],
                swap_interval=config.swap_interval,
                spin_order=config.spin_order,
                stop_check_interval=config.stop_check_interval,
                recording=resolved.recording,
                progress_callback=callback,
                progress_interval_seconds=config.progress_interval_seconds,
                **target,
            )
        if resolved.device.type == "cuda":
            torch.cuda.synchronize(resolved.device)
        elapsed = perf_counter() - start
        data = cpu_tree(result)
        data.pop("final_spins")
        history = data.pop("history")
        data["history"] = None
        _planted_records(data, batch, config.ensemble)
        summary, rows = summarize(config, n, budget, data)
        summary["device"] = str(resolved.device)
        summary["search_wall_seconds"] = elapsed
        summary["retirement_interval"] = (
            getattr(config, "retirement_interval", None) if config.ensemble == "wpe" else None
        )
        summary["ladder_mode"] = config.ladder_mode
        summary["temperatures"] = temperatures.tolist()
        if calibration is not None:
            summary["calibration"] = calibration
        if config.ensemble == "wpe":
            summary.update(
                num_constraints=batch.num_constraints,
                requested_alpha=batch.requested_alpha,
                realized_alpha=batch.realized_alpha,
            )
        summaries.append(summary)
        _save_tensor(directory / "records.pt", data)
        if history is not None:
            _save_tensor(directory / "trajectories.pt", history)
        write_json(directory / "summary.json", summary)
        write_csv(directory / "instances.csv", rows)
        fit = None
        if scaling:
            next_size = (
                resolved.sizes[size_index + 1] if size_index + 1 < len(resolved.sizes) else None
            )
            fit = (
                fit_scaling(summaries, "replica_sweeps", next_size)
                if config.ensemble == "wpe"
                else None
            )
            write_json(directory / "fit.json", fit)
            write_csv(directory / "scaling_so_far.csv", [_flat_summary(row) for row in summaries])
        if plot is not None:
            plot(directory / "figures", config, summary, data, history, summaries, fit)
        print(
            f"N={n}: {result.stop_reason} after {result.executed_steps} PT steps "
            f"({result.executed_steps * config.num_replicas} replica-sweeps); "
            f"{elapsed:.3f}s; saved {directory}",
            flush=True,
        )
        if fit is not None and fit["prediction"] is not None:
            print(
                f"Next N={fit['next_size']}: estimated median {fit['prediction']:.6g} replica-sweeps",
                flush=True,
            )
        del batch, result, data, history
    if scaling:
        write_json(location / "summary.json", summaries)
        write_csv(location / "summary.csv", [_flat_summary(row) for row in summaries])
    return location
