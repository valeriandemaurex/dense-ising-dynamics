"""Batched candidate evaluation and fresh-run Optuna studies for CAC."""

import json
import sys
from dataclasses import fields
from time import perf_counter

import torch
from tqdm import tqdm  # Re-exported for existing progress integrations.

from .._tuning import OBJECTIVES, metrics, rank_key, run_tuning
from .._tuning import finalists as _finalists
from .._workflow import _jsonable, run_location
from ..instances import generate_gaussian_sk, generate_wpe
from .model import CAC, COUPLING_NORMALIZATION, PARAMETERS, SOURCE, SOURCE_DETAILS
from .search import search
from .tuning_config import TUNING_PARAMETERS, resolve

INITIALIZATION = "Gaussian amplitudes with configured initialization_std; unit controls; shared seeded starts by attempt number, separate validation seeds"

__all__ = ["SOURCE", "evaluate", "finalists", "metrics", "preview", "rank_key", "run", "tqdm"]

METHOD_NAME = "CAC"
EXPERIMENT_NAME = "cac_tuning"

FAILURE_REASONS = {
    1: "nonfinite_amplitude",
    2: "nonfinite_control",
    4: "nonpositive_control",
    8: "nonfinite_energy",
}


def preview(config, *, project_root=None):
    resolved = resolve(config)
    location, provenance = run_location(config, project_root=project_root, experiment="cac_tuning")
    payload = {
        "config": config,
        "resolved": resolved,
        "output_directory": location,
        "provenance": provenance,
        "objective": OBJECTIVES[config.ensemble],
        "retirement_interval": config.retirement_interval if config.ensemble == "wpe" else None,
        "candidate_count": config.n_batches * config.configs_per_batch,
        "coupling_normalization": COUPLING_NORMALIZATION,
        "budget_unit": "cumulative updates per candidate and instance across restarts",
        "initialization": INITIALIZATION,
        "source": SOURCE,
        **SOURCE_DETAILS,
        "restart_search": {
            "mode": "fixed" if len(config.restart_interval_search.choices) == 1 else "categorical",
            "choices": config.restart_interval_search.choices,
            "preset": config.restart_interval,
        },
    }
    print(json.dumps(_jsonable(payload), indent=2, allow_nan=False), flush=True)
    return payload


def finalists(rows, *, ensemble, top_k):
    return _finalists(rows, ensemble=ensemble, top_k=top_k, parameters=TUNING_PARAMETERS)


def _training_leader_message(row, config):
    parameters = ", ".join(f"{name}={row[name]:.6g}" for name in PARAMETERS)
    parameters += f", restart_interval={row['restart_interval']}"
    if config.ensemble == "wpe":
        mean = row["mean_first_hit_step"]
        step = "n/a" if mean is None else f"{mean:.6g}"
        details = f"solved={row['solved_count']}/{config.batch_size}, mean_first_hit_step={step}"
    else:
        details = f"mean_best_step={row['mean_best_step']:.6g}"
    return (
        f"Best training configuration: trial={row['trial_number']}, {parameters}; "
        f"objective={row['objective']:.6g}, {details}"
    )


def _generate(config, resolved, split):
    arguments = {
        "num_spins": config.num_nodes,
        "batch_size": config.batch_size if split == "train" else config.validation_batch_size,
        "device": resolved.device,
        "dtype": resolved.dtype,
        "seed": resolved.seeds[split]["instance"],
    }
    if config.ensemble == "wpe":
        return generate_wpe(**arguments, alpha=config.alpha)
    return generate_gaussian_sk(**arguments)


def evaluate(batch, parameters, config, resolved, *, split):
    model = CAC(**{name: tuple(row[name] for row in parameters) for name in PARAMETERS})
    if resolved.device.type == "cuda":
        torch.cuda.synchronize(resolved.device)
    start = perf_counter()
    result = search(
        batch.couplings,
        model=model,
        num_steps=config.num_steps,
        seed=resolved.seeds[split]["initialization"],
        dt=config.dt,
        initialization_std=config.initialization_std,
        restart_interval=tuple(row["restart_interval"] for row in parameters),
        target_energy=batch.planted_energy if config.ensemble == "wpe" else None,
        planted_spins=batch.planted_spins if config.ensemble == "wpe" else None,
        energy_tolerance=config.energy_tolerance,
        stop_fraction=None,
        time_metric="integration_steps",
        stop_check_interval=config.stop_check_interval,
        retirement_interval=config.retirement_interval if config.ensemble == "wpe" else None,
        failure_policy="disqualify",
    )
    records = {
        field.name: value.detach().cpu() if isinstance(value, torch.Tensor) else value
        for field in fields(result)
        if (value := getattr(result, field.name)) is not None
    }
    elapsed = perf_counter() - start
    scores = metrics(
        records, ensemble=config.ensemble, num_nodes=config.num_nodes, budget=config.num_steps
    )
    for i, score in enumerate(scores):
        score.update(
            batch_wall_seconds=elapsed,
            executed_steps=result.executed_steps,
            trajectory_updates=int(records["trajectory_updates"][i].sum()),
            restarts=int(records["restart_counts"][i].sum()),
        )
    return scores, records


def run(config, *, project_root=None):
    return run_tuning(config, sys.modules[__name__], project_root=project_root)
