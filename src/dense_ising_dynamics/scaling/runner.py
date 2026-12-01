"""Scaling orchestration and exclusive artifact creation, outside the solver."""

import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from .._workflow import _jsonable, run_location, write_csv, write_json
from ..dynamics import search
from ..instance_io import save_instances, storage_preview
from ..instances import _resolve_density, generate_gaussian_sk, generate_wpe
from ._progress import progress_display
from .config import Ladder, RunConfig, resolve
from .reporting import cpu_records, fit_scaling, summarize


def preview(config: RunConfig, resolved=None, *, location=None, project_root=None):
    r = resolve(config) if resolved is None else resolved
    if location is None:
        location, _ = run_location(config, project_root=project_root)
    payload = {
        **storage_preview(config.save_couplings, r.sizes, config.batch_size, r.dtype),
        "ensemble": config.ensemble,
        "batch_size": config.batch_size,
        "generate_plots": config.generate_plots,
        "show_progress": config.show_progress,
        "progress_interval_seconds": config.progress_interval_seconds,
        "initialization": "zero memories; per-instance spins shared across configurations",
        "device": str(r.device),
        "dtype": str(r.dtype),
        "requested_size_count": (
            config.sizes.count if isinstance(config.sizes, Ladder) else len(config.sizes)
        ),
        "resolved_size_count": len(r.sizes),
        "size_budgets": [
            {"size": n, "steps": k, "seeds": r.seeds[n]}
            for n, k in zip(r.sizes, r.budgets, strict=True)
        ],
        "configuration_count": len(r.configurations),
        "swept_parameters": r.active_parameters,
        "parameter_values": r.parameter_values,
        "integrator": config.integrator,
        "integrator_settings": asdict(r.integrator),
        "evaluation_mode": config.evaluation_mode,
        "retirement_interval": config.retirement_interval if config.ensemble == "wpe" else None,
        "energy_evaluation": "initialization and every step, float64",
        "output_directory": str(location),
        "wpe_settings": {
            "alpha": config.alpha,
            "time_metric": config.time_metric,
            "band_half_width": config.band_half_width,
            "energy_tolerance": config.energy_tolerance,
            "stop_check_interval": config.stop_check_interval,
        }
        if config.ensemble == "wpe"
        else "inactive; SK uses the full step budget and records ODE time at its minimum",
    }
    if config.ensemble == "wpe":
        for row in payload["size_budgets"]:
            _, count = _resolve_density(row["size"], config.alpha, None)
            row.update(num_constraints=count, realized_alpha=count / row["size"])
    print(json.dumps(_jsonable(payload), indent=2, allow_nan=False), flush=True)
    return payload


def _flat_summary(row):
    result = {k: v for k, v in row.items() if not isinstance(v, (dict, list))}
    for metric, bands in row.get("metrics", {}).items():
        for kind in ("lower", "median", "upper"):
            result[f"{metric}_{kind}"] = bands[kind]["value"]
            result[f"{metric}_{kind}_resolved"] = bands[kind]["resolved"]
        for key in ("established_hit_count", "planted_match_count", "nonplanted_success_count"):
            result[f"{metric}_{key}"] = bands.get(key)
    return result


def run(config: RunConfig, *, project_root=None) -> Path:
    """Run in an explicit repository (default: current directory), never the install tree."""
    r = resolve(config)
    # Optional dependency errors occur before any expensive generation or output.
    make_figures = None
    if config.generate_plots:
        try:
            from .plots import make_figures
        except ImportError as error:
            raise RuntimeError(
                "Install project dependencies with uv sync --locked or python -m pip install ."
            ) from error
    location, provenance = run_location(config, project_root=project_root)
    preview(config, r, location=location)
    print(f"Creating run: {location}", flush=True)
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
            "resolved_sizes": r.sizes,
            "resolved_budgets": r.budgets,
            "parameter_values": r.parameter_values,
            "configurations": r.configurations,
            "parameter_spacing": r.spacing,
            "seeds": r.seeds,
            "provenance": provenance,
            "environment": environment,
            "output_directory": location,
            "seed_derivation": "SHA256 dense-ising-scaling-v1:base:ensemble:N:purpose; first 8 bytes, big-endian, masked to 63 bits",
        },
    )
    summaries = []
    for i, (n, budget) in enumerate(zip(r.sizes, r.budgets, strict=True)):
        print(
            f"N={n}: {config.batch_size} instances, {len(r.configurations)} configuration(s), budget={budget}",
            flush=True,
        )
        kwargs = {
            "num_spins": n,
            "batch_size": config.batch_size,
            "device": r.device,
            "dtype": r.dtype,
            "seed": r.seeds[n]["instance"],
        }
        batch = (
            generate_wpe(**kwargs, alpha=config.alpha)
            if config.ensemble == "wpe"
            else generate_gaussian_sk(**kwargs)
        )
        directory = location / f"N{n}"
        directory.mkdir(exist_ok=False)
        if config.save_couplings:
            save_instances(directory / "instances", batch)
        if r.device.type == "cuda":
            torch.cuda.synchronize(r.device)
        start = perf_counter()
        target = (
            {"accumulate_time": True, "record_best_spins": True}
            if config.ensemble == "gaussian_sk"
            else {
                "target_energy": batch.planted_energy,
                "planted_spins": batch.planted_spins,
                "energy_tolerance": config.energy_tolerance,
                "stop_fraction": 0.5 + config.band_half_width,
                "stop_check_interval": config.stop_check_interval,
                "retirement_interval": config.retirement_interval,
                "time_metric": config.time_metric,
            }
        )
        with progress_display(config, n, budget) as callback:
            result = search(
                batch.couplings,
                model=r.model,
                integrator=r.integrator,
                num_steps=budget,
                seed=r.seeds[n]["initialization"],
                evaluation_mode=config.evaluation_mode,
                progress_callback=callback,
                progress_interval_seconds=config.progress_interval_seconds,
                **target,
            )
        if r.device.type == "cuda":
            torch.cuda.synchronize(r.device)
        elapsed = perf_counter() - start
        summary, data = summarize(config, r, n, budget, result)
        summary["search_wall_seconds"] = elapsed
        summary["retirement_interval"] = (
            config.retirement_interval if config.ensemble == "wpe" else None
        )
        summary["actual_configuration_instance_updates"] = int(result.instance_steps.sum()) * len(
            r.configurations
        )
        records = cpu_records(result)
        if config.ensemble == "wpe":
            summary.update(
                requested_alpha=batch.requested_alpha,
                num_constraints=batch.num_constraints,
                realized_alpha=batch.realized_alpha,
            )
            for name in (
                "planted_spins",
                "planted_energy",
                "analytic_planted_energy",
                "max_constraint_residual",
            ):
                records[name] = getattr(batch, name).detach().cpu()
        if config.ensemble == "gaussian_sk":
            records["selected_winners"] = data["selected_winners"]
        else:
            records["pooled_or_selected"] = {
                metric: {
                    name: sample[name] for name in ("hits", "winners", "established", "visible")
                }
                for metric, sample in data["metrics"].items()
            }
        summaries.append(summary)
        next_size = r.sizes[i + 1] if i + 1 < len(r.sizes) else None
        fits = {
            metric: fit_scaling(summaries, metric, next_size)
            for metric in summary.get("metrics", {})
        }
        # Numerical artifacts precede plotting, so rendering failure loses no measurements.
        with (directory / "records.pt").open("xb") as stream:
            torch.save(records, stream)
        write_json(directory / "summary.json", summary)
        write_csv(directory / "configurations.csv", summary["per_configuration"])
        write_json(directory / "fits.json", fits)
        write_csv(directory / "scaling_so_far.csv", [_flat_summary(row) for row in summaries])
        if make_figures is not None:
            make_figures(directory / "figures", config, r, summary, data, summaries, fits)
        print(
            f"N={n}: {summary['stop_reason']} at step {summary['executed_steps']}; {elapsed:.3f}s; saved {directory}",
            flush=True,
        )
        for metric, fit in fits.items():
            if fit["prediction"] is not None:
                print(
                    f"  Next N={next_size}: estimated median {metric} = {fit['prediction']:.6g}",
                    flush=True,
                )
        del batch, result, records, data
    write_csv(location / "summary.csv", [_flat_summary(row) for row in summaries])
    write_json(location / "summary.json", summaries)
    return location
