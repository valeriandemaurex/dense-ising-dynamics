"""Single-size study orchestration and summaries, outside the dynamics loop."""

import json
import platform
import sys
from dataclasses import asdict, fields
from pathlib import Path
from time import perf_counter

import torch

from .._workflow import _jsonable, run_location, write_csv, write_json
from ..dynamics import search
from ..dynamics._thresholds import member_thresholds, required_count
from ..instance_io import save_instances, storage_preview
from ..instances import _resolve_density, generate_gaussian_sk, generate_wpe
from ..scaling._progress import progress_display
from .config import RunConfig, resolve
from .occupancy import summarize_occupancy


def preview(config: RunConfig, resolved=None, *, project_root=None, location=None):
    r = resolve(config) if resolved is None else resolved
    if location is None:
        location, _ = run_location(config, project_root=project_root, experiment="baseline_study")
    payload = {
        **storage_preview(config.save_couplings, (config.num_nodes,), config.batch_size, r.dtype),
        "config": config,
        "device": str(r.device),
        "dtype": str(r.dtype),
        "integrator_settings": asdict(r.integrator),
        "resolved_seeds": r.seeds,
        "sampled_instance_ids": r.instance_ids,
        "initialization": "per-instance uniform [-1,1] spins; zero memories",
        "measurements": "float64 discrete energy every step; step and ODE-time event records",
        "maximum_recorded_snapshots": (
            config.num_steps // config.recording_interval
            + 1
            + bool(config.num_steps % config.recording_interval)
        )
        if r.recording is not None
        else 0,
        "output_directory": str(location),
        "stopping": {
            "mode": config.stop_mode,
            "metric": config.time_metric,
            "fraction": config.stop_fraction,
            "required_instances": required_count(config.batch_size, config.stop_fraction),
        }
        if config.ensemble == "wpe"
        else "Full step budget; WPE stopping controls inactive",
    }
    if config.ensemble == "wpe":
        _, count = _resolve_density(config.num_nodes, config.alpha, None)
        payload.update(num_constraints=count, realized_alpha=count / config.num_nodes)
    print(json.dumps(_jsonable(payload), indent=2, allow_nan=False), flush=True)
    return payload


def summarize(config, result, records):
    """Quantiles include all instances; missing hits are not replaced by the budget."""
    energy = records["best_energy"][0]
    summary = {
        "ensemble": config.ensemble,
        "num_nodes": config.num_nodes,
        "batch_size": config.batch_size,
        "budget": config.num_steps,
        "executed_steps": result.executed_steps,
        "stop_reason": result.stop_reason,
        "stop_mode": config.stop_mode if config.ensemble == "wpe" else "budget",
        "mean_best_energy_per_spin": float(energy.mean() / config.num_nodes),
        "lowest_observed_energy": float(energy.min()),
    }
    rows = [
        {
            "instance": i,
            "best_energy": float(energy[i]),
            "best_energy_per_spin": float(energy[i] / config.num_nodes),
            "best_step": int(records["best_step"][0, i]),
            "best_time": float(records["best_time"][0, i]),
        }
        for i in range(config.batch_size)
    ]
    if config.ensemble == "gaussian_sk":
        return summary, rows
    summary.update(
        primary_metric=config.time_metric,
        stop_fraction=config.stop_fraction,
        required_instances=required_count(config.batch_size, config.stop_fraction),
        solved_count=int((records["first_hit_step"] >= 0).sum()),
        metrics={},
    )
    summary["solved_fraction"] = summary["solved_count"] / config.batch_size
    for metric, key in (("integration_steps", "first_hit_step"), ("ode_time", "first_hit_time")):
        hits = records[key]
        clocks = records["checked_time"] if metric == "ode_time" else None
        stats = {}
        for label, fraction in (("median", 0.5), ("target", config.stop_fraction)):
            threshold = member_thresholds(hits, fraction, clocks)
            established = bool(threshold.resolved[0])
            stats[label] = {
                "fraction": fraction,
                "resolved": established,
                "value": float(threshold.value[0]) if established else None,
            }
        missing = hits < 0
        horizon = (
            float(result.executed_steps)
            if clocks is None
            else (float(clocks[missing].min()) if missing.any() else float(hits.max()))
        )
        stats.update(
            observation_horizon=horizon,
            visible_hit_count=int(((hits >= 0) & (hits <= horizon)).sum()),
        )
        summary["metrics"][metric] = stats
    for i, row in enumerate(rows):
        solved = bool(records["first_hit_step"][0, i] >= 0)
        reference = float(records["planted_energy"][i])
        row.update(
            solved=solved, planted_energy=reference, best_energy_excess=float(energy[i]) - reference
        )
        for key in ("first_hit_step", "first_hit_time", "first_hit_energy", "first_hit_gap"):
            value = records[key][0, i]
            row[key] = (int(value) if key == "first_hit_step" else float(value)) if solved else None
    return summary, rows


def run(config: RunConfig, *, project_root=None) -> Path:
    r = resolve(config)
    make_figures = None
    if config.generate_plots:
        try:
            from .plots import make_figures
        except ImportError as error:
            raise RuntimeError(
                "Install project dependencies with uv sync --locked or python -m pip install ."
            ) from error
    location, provenance = run_location(
        config, project_root=project_root, experiment="baseline_study"
    )
    preview(config, r, location=location)
    location.mkdir(parents=True, exist_ok=False)
    environment = {
        "python": sys.version,
        "pytorch": str(torch.__version__),
        "platform": platform.platform(),
        "device": str(r.device),
        "dtype": str(r.dtype),
        "cuda_runtime": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(r.device)
        if r.device.type == "cuda"
        else platform.machine(),
    }
    write_json(
        location / "config.json",
        {
            "config": config,
            "resolved_seeds": r.seeds,
            "sampled_instance_ids": r.instance_ids,
            "integrator_settings": asdict(r.integrator),
            "provenance": provenance,
            "environment": environment,
            "output_directory": location,
            "seed_derivation": "SHA256 dense-ising-scaling-v1:base:ensemble:N:purpose; first 8 bytes, big-endian, masked to 63 bits",
        },
    )
    kwargs = {
        "num_spins": config.num_nodes,
        "batch_size": config.batch_size,
        "device": r.device,
        "dtype": r.dtype,
        "seed": r.seeds["instance"],
    }
    batch = (
        generate_wpe(**kwargs, alpha=config.alpha)
        if config.ensemble == "wpe"
        else generate_gaussian_sk(**kwargs)
    )
    if config.save_couplings:
        save_instances(location / "instances", batch)
    target = (
        {}
        if config.ensemble == "gaussian_sk"
        else {
            "target_energy": batch.planted_energy,
            "energy_tolerance": config.energy_tolerance,
            "stop_fraction": config.stop_fraction if config.stop_mode == "fraction" else None,
            "stop_check_interval": config.stop_check_interval,
            "time_metric": config.time_metric,
        }
    )
    if r.device.type == "cuda":
        torch.cuda.synchronize(r.device)
    start = perf_counter()
    with progress_display(config, config.num_nodes, config.num_steps) as callback:
        result = search(
            batch.couplings,
            model=r.model,
            integrator=r.integrator,
            num_steps=config.num_steps,
            seed=r.seeds["initialization"],
            recording=r.recording,
            retirement_interval=None,
            ground_state_occupancy=config.ground_state_occupancy,
            planted_spins=batch.planted_spins if config.ground_state_occupancy else None,
            accumulate_time=True,
            track_best=True,
            record_best_spins=True,
            progress_callback=callback,
            progress_interval_seconds=config.progress_interval_seconds,
            **target,
        )
    if r.device.type == "cuda":
        torch.cuda.synchronize(r.device)
    elapsed = perf_counter() - start
    records = {
        field.name: value.detach().cpu() if isinstance(value, torch.Tensor) else value
        for field in fields(result)
        if field.name not in ("history", "ground_state_occupancy")
        and (value := getattr(result, field.name)) is not None
    }
    if config.ensemble == "wpe":
        for name in ("planted_energy", "analytic_planted_energy", "max_constraint_residual"):
            records[name] = getattr(batch, name).detach().cpu()
    summary, rows = summarize(config, result, records)
    occupancy = result.ground_state_occupancy
    if occupancy is not None:
        occupancy.update(
            first_hit_step=records["first_hit_step"][0],
            first_hit_time=records["first_hit_time"][0],
            final_step=result.executed_steps,
            final_time=records["checked_time"][0],
            energy_tolerance=config.energy_tolerance,
            planted_energy=batch.planted_energy.detach().cpu(),
        )
        summary["ground_state_occupancy"], occupancy_rows = summarize_occupancy(occupancy)
        for row, extra in zip(rows, occupancy_rows):
            row.update(extra)
        with (location / "ground_state_occupancy.pt").open("xb") as stream:
            torch.save(occupancy, stream)
    summary["search_wall_seconds"] = elapsed
    if config.ensemble == "wpe":
        summary.update(
            requested_alpha=batch.requested_alpha,
            num_constraints=batch.num_constraints,
            realized_alpha=batch.realized_alpha,
        )
    with (location / "records.pt").open("xb") as stream:
        torch.save(records, stream)
    if result.history is not None:
        history = {
            field.name: value.detach().cpu() if isinstance(value, torch.Tensor) else value
            for field in fields(result.history)
            for value in (getattr(result.history, field.name),)
        }
        with (location / "trajectories.pt").open("xb") as stream:
            torch.save(history, stream)
    write_json(location / "summary.json", summary)
    write_csv(location / "instances.csv", rows)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    print(f"Saved study: {location}", flush=True)
    if make_figures is not None:
        make_figures(location / "figures", config, r, summary, records, result.history)
        if occupancy is not None:
            from .plots import occupancy_figures

            occupancy_figures(location / "figures", config, r, summary, occupancy)
    return location
