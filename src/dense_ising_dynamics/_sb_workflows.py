"""Shared CAC/dSB study/scaling orchestration with solver-specific metadata."""

import json
import platform
import sys
from dataclasses import fields
from importlib import import_module
from time import perf_counter

import torch

from ._workflow import _jsonable, run_location, write_csv, write_json
from .instances import _resolve_density
from .scaling._progress import progress_display
from .scaling.reporting import fit_scaling
from .scaling.reporting import summarize as scaling_summary
from .scaling.runner import _flat_summary
from .study.runner import summarize as study_summary


def preview(config, resolved=None, *, backend, project_root=None, location=None):
    r = resolved or backend.resolve(config)
    study = isinstance(config, backend.StudyConfig)
    if location is None:
        location, _ = run_location(
            config,
            project_root=project_root,
            experiment=backend.STUDY_EXPERIMENT if study else backend.SCALING_EXPERIMENT,
        )
    sizes = []
    for n, budget in zip(r.sizes, r.budgets, strict=True):
        row = {"size": n, "cumulative_updates": budget, "seeds": r.seeds[n]}
        if config.ensemble == "wpe":
            _, m = _resolve_density(n, config.alpha, None)
            row.update(num_constraints=m, realized_alpha=m / n)
        sizes.append(row)
    payload = {
        "config": config,
        "size_budgets": sizes,
        "device": r.device,
        "dtype": r.dtype,
        "parameter_values": r.parameter_values,
        "configuration_count": len(r.configurations),
        "sampled_instance_ids": r.instance_ids,
        "output_directory": location,
        "initialization": backend.INITIALIZATION,
        "measurements": backend.MEASUREMENTS,
        "retirement_interval": getattr(config, "retirement_interval", None)
        if config.ensemble == "wpe"
        else None,
        "finish_attempt": False,
        "stopping": (
            "full update budget; solved trajectories continue"
            if config.ensemble == "gaussian_sk" or (study and config.stop_mode == "budget")
            else "stop when a poll establishes the target fraction"
        ),
        **backend.SOURCE_METADATA,
    }
    print(json.dumps(_jsonable(payload), indent=2, allow_nan=False), flush=True)
    return payload


def _cpu_fields(value, *, exclude=(), include_none=False):
    return {
        f.name: item.detach().cpu() if isinstance(item, torch.Tensor) else item
        for f in fields(value)
        if f.name not in exclude and ((item := getattr(value, f.name)) is not None or include_none)
    }


def _save_tensors(path, data):
    with path.open("xb") as stream:
        torch.save(data, stream)


def run(config, *, backend, project_root=None):
    r = backend.resolve(config)
    study = isinstance(config, backend.StudyConfig)
    stop_fraction = config.stop_fraction if study else 0.5 + config.band_half_width
    plot = None
    if config.generate_plots:
        try:
            from .scaling.plots import make_figures as scaling_figures

            plot = (
                import_module(backend.__package__ + ".plots").study_figures
                if study
                else scaling_figures
            )
        except ImportError as error:
            raise RuntimeError(
                "Install project dependencies with uv sync --locked or python -m pip install ."
            ) from error
    location, provenance = run_location(
        config,
        project_root=project_root,
        experiment=backend.STUDY_EXPERIMENT if study else backend.SCALING_EXPERIMENT,
    )
    preview(config, r, backend=backend, location=location)
    location.mkdir(parents=True, exist_ok=False)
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
            "sampled_instance_ids": r.instance_ids,
            "retirement_interval": getattr(config, "retirement_interval", None)
            if config.ensemble == "wpe"
            else None,
            "finish_attempt": False,
            "provenance": provenance,
            **backend.SOURCE_METADATA,
            "environment": {
                "python": sys.version,
                "pytorch": str(torch.__version__),
                "platform": platform.platform(),
                "device": str(r.device),
                "dtype": str(r.dtype),
                "cuda_runtime": torch.version.cuda,
                "device_name": torch.cuda.get_device_name(r.device)
                if r.device.type == "cuda"
                else platform.machine(),
            },
            "output_directory": location,
        },
    )
    summaries = []
    for size_index, (n, budget) in enumerate(zip(r.sizes, r.budgets, strict=True)):
        kwargs = {
            "num_spins": n,
            "batch_size": config.batch_size,
            "device": r.device,
            "dtype": r.dtype,
            "seed": r.seeds[n]["instance"],
        }
        batch = (
            backend.generate_wpe(**kwargs, alpha=config.alpha)
            if config.ensemble == "wpe"
            else backend.generate_gaussian_sk(**kwargs)
        )
        target = (
            {}
            if config.ensemble == "gaussian_sk"
            else {
                "target_energy": batch.planted_energy,
                "planted_spins": batch.planted_spins,
                "energy_tolerance": config.energy_tolerance,
                "stop_fraction": None if study and config.stop_mode == "budget" else stop_fraction,
            }
        )
        if r.device.type == "cuda":
            torch.cuda.synchronize(r.device)
        start = perf_counter()
        with progress_display(config, n, budget) as callback:
            result = backend.search(
                batch.couplings,
                model=r.model,
                num_steps=budget,
                seed=r.seeds[n]["initialization"],
                **backend._search_arguments(config),
                restart_interval=(
                    r.configurations[0]["restart_interval"]
                    if study
                    else tuple(row["restart_interval"] for row in r.configurations)
                ),
                time_metric=config.time_metric,
                stop_check_interval=config.stop_check_interval,
                evaluation_mode="pooled_any_member" if study else config.evaluation_mode,
                finish_attempt=False,
                retirement_interval=getattr(config, "retirement_interval", None)
                if config.ensemble == "wpe"
                else None,
                recording=r.recording,
                progress_callback=callback,
                progress_interval_seconds=config.progress_interval_seconds,
                **target,
            )
        if r.device.type == "cuda":
            torch.cuda.synchronize(r.device)
        elapsed = perf_counter() - start
        records = _cpu_fields(result, exclude=("history",))
        if config.ensemble == "wpe":
            for name in (
                "planted_spins",
                "planted_energy",
                "analytic_planted_energy",
                "max_constraint_residual",
            ):
                records[name] = getattr(batch, name).detach().cpu()
        if study:
            summary, rows = study_summary(config, result, records)
            backend._study_metadata(config, n, result, records, summary, rows)
            for i, row in enumerate(rows):
                row.update(
                    restart_count=int(records["restart_counts"][0, i]),
                    trajectory_updates=int(records["trajectory_updates"][0, i]),
                )
                if result.first_hit_attempt is not None:
                    row["first_hit_attempt"] = (
                        int(records["first_hit_attempt"][0, i]) if row["solved"] else None
                    )
                    row["planted_match"] = (
                        int(records["planted_match"][0, i]) if row["solved"] else None
                    )
        else:
            summary, data = scaling_summary(config, r, n, budget, result)
            for i, row in enumerate(summary["per_configuration"]):
                row.update(
                    restarts=int(records["restart_counts"][i].sum()),
                    trajectory_updates=int(records["trajectory_updates"][i].sum()),
                )
            backend._scaling_metadata(config, n, result, records, summary)
            if config.ensemble == "gaussian_sk":
                records["selected_winners"] = data["selected_winners"]
            else:
                records["pooled_or_selected"] = {
                    metric: {
                        name: sample[name] for name in ("hits", "winners", "established", "visible")
                    }
                    for metric, sample in data["metrics"].items()
                }
        summary.update(
            coupling_normalization=backend.COUPLING_NORMALIZATION,
            search_wall_seconds=elapsed,
            restart_interval=config.restart_interval,
            stop_fraction=stop_fraction if config.ensemble == "wpe" else None,
            total_restarts=int(records["restart_counts"].sum()),
            trajectory_updates=int(records["trajectory_updates"].sum()),
            clock_definition=backend.CLOCK_DEFINITION,
            remaining_instances=result.remaining_instances,
            retirement_interval=getattr(config, "retirement_interval", None)
            if config.ensemble == "wpe"
            else None,
            finish_attempt=False,
        )
        if config.ensemble == "wpe":
            summary.update(
                requested_alpha=batch.requested_alpha,
                num_constraints=batch.num_constraints,
                realized_alpha=batch.realized_alpha,
            )
        directory = location if study else location / f"N{n}"
        if not study:
            directory.mkdir(exist_ok=False)
        _save_tensors(directory / "records.pt", records)
        write_json(directory / "summary.json", summary)
        if study:
            write_csv(directory / "instances.csv", rows)
            if result.history is not None:
                _save_tensors(
                    directory / "trajectories.pt", _cpu_fields(result.history, include_none=True)
                )
            if plot is not None:
                plot(directory / "figures", config, r, summary, records, result.history)
        else:
            summaries.append(summary)
            next_size = r.sizes[size_index + 1] if size_index + 1 < len(r.sizes) else None
            fits = {
                metric: fit_scaling(summaries, metric, next_size)
                for metric in summary.get("metrics", {})
            }
            write_json(directory / "fits.json", fits)
            write_csv(directory / "configurations.csv", summary["per_configuration"])
            write_csv(directory / "scaling_so_far.csv", [_flat_summary(row) for row in summaries])
            if plot is not None:
                plot(directory / "figures", config, r, summary, data, summaries, fits)
            for metric, fit in fits.items():
                if fit["prediction"] is not None:
                    print(
                        f"Next N={next_size}: estimated median {metric}={fit['prediction']:.6g}",
                        flush=True,
                    )
        print(
            f"N={n}: {result.stop_reason}; executed={result.executed_steps}; {elapsed:.3f}s; saved {directory}",
            flush=True,
        )
        del batch, result, records
    if not study:
        write_json(location / "summary.json", summaries)
        write_csv(location / "summary.csv", [_flat_summary(row) for row in summaries])
    return location
