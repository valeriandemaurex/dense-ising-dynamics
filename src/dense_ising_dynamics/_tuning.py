"""Common objectives, selection, persistence, and Optuna orchestration for batched solvers."""

import json
import platform
import sys
from time import perf_counter

import torch
from tqdm import tqdm

from ._workflow import run_location, write_csv, write_json

OBJECTIVES = {
    "wpe": "maximize K + 0.5*(1 - mean_solved_first_hit_step/max(1,budget)); zero if K=0",
    "gaussian_sk": "minimize mean best-observed energy per spin; speed breaks exact ranking ties only",
}


def metrics(result, *, ensemble, num_nodes, budget):
    """Compute independent candidate scores from CPU records; never pool hits."""
    c = result["best_energy"].shape[0]
    valid = result["valid_configurations"]
    rows = []
    for i in range(c):
        row = {"valid": bool(valid[i]), "objective": None}
        if row["valid"]:
            if ensemble == "wpe":
                hits = result["first_hit_step"][i]
                solved = hits >= 0
                count = int(solved.sum())
                mean = float(hits[solved].double().mean()) if count else None
                row.update(
                    solved_count=count,
                    solved_fraction=count / hits.numel(),
                    mean_first_hit_step=mean,
                    objective=count + 0.5 * (1 - mean / max(1, budget)) if count else 0.0,
                )
            else:
                energy = float((result["best_energy"][i] / num_nodes).mean())
                row.update(
                    mean_best_energy_per_spin=energy,
                    mean_best_step=float(result["best_step"][i].double().mean()),
                    objective=energy,
                )
        steps = result["failure_step"][i]
        affected = (steps >= 0).nonzero().flatten()
        row["failure_count"] = affected.numel()
        row["first_failure_step"] = int(steps[affected].min()) if affected.numel() else None
        rows.append(row)
    return rows


def rank_key(row, ensemble):
    if not row["valid"]:
        return (1, 0, 0, row["trial_number"])
    if ensemble == "wpe":
        return (
            0,
            -row["solved_count"],
            row["mean_first_hit_step"] if row["solved_count"] else 0,
            row["trial_number"],
        )
    return (0, row["mean_best_energy_per_spin"], row["mean_best_step"], row["trial_number"])


def finalists(rows, *, ensemble, top_k, parameters):
    selected, seen = [], set()
    for row in sorted(rows, key=lambda row: rank_key(row, ensemble)):
        key = tuple(row[name] for name in parameters)
        if row["valid"] and key not in seen:
            selected.append(row)
            seen.add(key)
            if len(selected) == top_k:
                break
    return selected


def _save_batch(location, split, index, rows, records):
    location = location / "batches"
    location.mkdir(exist_ok=True)
    stem = f"{split}_{index:04d}"
    with (location / f"{stem}.pt").open("xb") as stream:
        torch.save({"trial_numbers": [row["trial_number"] for row in rows], **records}, stream)
    write_json(location / f"{stem}.json", rows)


def _ranked(rows, ensemble):
    return [
        dict(row, rank=i + 1 if row["valid"] else None)
        for i, row in enumerate(sorted(rows, key=lambda row: rank_key(row, ensemble)))
    ]


def run_tuning(config, backend, *, project_root=None):
    resolved = backend.resolve(config)
    try:
        import optuna
    except ImportError as error:
        raise RuntimeError(
            "Install project dependencies with uv sync --locked or python -m pip install ."
        ) from error
    plot = None
    if config.generate_plots:
        try:
            from importlib import import_module

            make_figures = import_module(backend.__package__ + ".tuning_plots").make_figures

            plot = make_figures
        except ImportError as error:
            raise RuntimeError(
                "Install project dependencies with uv sync --locked or python -m pip install ."
            ) from error
    location, provenance = run_location(
        config, project_root=project_root, experiment=backend.EXPERIMENT_NAME
    )
    location.mkdir(parents=True, exist_ok=False)
    write_json(
        location / "config.json",
        {
            "config": config,
            "resolved": resolved,
            "provenance": provenance,
            "source": backend.SOURCE,
            **getattr(backend, "SOURCE_DETAILS", {}),
            "coupling_normalization": backend.COUPLING_NORMALIZATION,
            "objective": OBJECTIVES[config.ensemble],
            "retirement_interval": config.retirement_interval if config.ensemble == "wpe" else None,
            "failure_reason_bits": backend.FAILURE_REASONS,
            "failure_policy": "disqualify entire candidate; Optuna FAIL; excluded from ranking",
            "initialization": getattr(
                backend,
                "INITIALIZATION",
                "shared seeded starts by attempt number, separate validation seeds",
            ),
            "environment": {
                "python": sys.version,
                "torch": torch.__version__,
                "optuna": optuna.__version__,
                "platform": platform.platform(),
                "device": str(resolved.device),
                "gpu": torch.cuda.get_device_name(resolved.device)
                if resolved.device.type == "cuda"
                else None,
            },
        },
    )
    started = perf_counter()
    sampler = optuna.samplers.TPESampler(
        seed=config.sampler_seed,
        n_startup_trials=config.n_startup_trials,
        multivariate=True,
        constant_liar=True,
    )
    study = optuna.create_study(
        sampler=sampler, direction="maximize" if config.ensemble == "wpe" else "minimize"
    )
    if config.initial_preset:
        study.enqueue_trial({name: getattr(config, name) for name in backend.TUNING_PARAMETERS})
    train = backend._generate(config, resolved, "train")
    training_rows = []
    reported_trial = None
    with tqdm(
        total=config.n_batches,
        desc=f"{backend.METHOD_NAME} tuning",
        unit="batch",
        disable=not config.show_progress,
    ) as progress:
        for batch_index in range(config.n_batches):
            trials, parameters = [], []
            for _ in range(config.configs_per_batch):
                trial = study.ask()
                # Register every parameter before asking again: constant liar
                # must see the pending candidate when proposing its neighbor.
                values = {}
                for name in backend.PARAMETERS:
                    spec = getattr(config, f"{name}_search")
                    values[name] = trial.suggest_float(
                        name, spec.low, spec.high, log=spec.scale == "log"
                    )
                values["restart_interval"] = trial.suggest_categorical(
                    "restart_interval", config.restart_interval_search.choices
                )
                trials.append(trial)
                parameters.append(values)
            scores, records = backend.evaluate(train, parameters, config, resolved, split="train")
            rows = []
            for trial, values, score in zip(trials, parameters, scores, strict=True):
                row = dict(
                    trial_number=trial.number,
                    batch_index=batch_index,
                    state="COMPLETE" if score["valid"] else "FAIL",
                    **values,
                    **score,
                )
                trial.set_user_attr("metrics", score)
                if score["valid"]:
                    study.tell(trial, score["objective"])
                else:
                    study.tell(trial, state=optuna.trial.TrialState.FAIL)
                rows.append(row)
            _save_batch(location, "train", batch_index, rows, records)
            training_rows.extend(rows)
            progress.update()
            best = backend.finalists(training_rows, ensemble=config.ensemble, top_k=1)
            progress.set_postfix(
                best=best[0]["objective"] if best else "none",
                failed=sum(not row["valid"] for row in training_rows),
            )
            if config.show_progress and best and best[0]["trial_number"] != reported_trial:
                tqdm.write(backend._training_leader_message(best[0], config))
                reported_trial = best[0]["trial_number"]
    del train
    training_ranked = _ranked(training_rows, config.ensemble)
    write_csv(location / "training.csv", training_ranked)
    selected = backend.finalists(
        training_rows, ensemble=config.ensemble, top_k=config.validation_top_k
    )
    validation_rows = []
    if selected:
        validation = backend._generate(config, resolved, "validation")
        with tqdm(
            total=len(selected),
            desc=f"{backend.METHOD_NAME} validation",
            unit="config",
            disable=not config.show_progress,
        ) as progress:
            for index, offset in enumerate(range(0, len(selected), config.configs_per_batch)):
                chunk = selected[offset : offset + config.configs_per_batch]
                parameters = [
                    {name: row[name] for name in backend.TUNING_PARAMETERS} for row in chunk
                ]
                scores, records = backend.evaluate(
                    validation, parameters, config, resolved, split="validation"
                )
                rows = [
                    dict(
                        trial_number=row["trial_number"],
                        batch_index=index,
                        state="COMPLETE" if score["valid"] else "FAIL",
                        **values,
                        **score,
                    )
                    for row, values, score in zip(chunk, parameters, scores, strict=True)
                ]
                _save_batch(location, "validation", index, rows, records)
                validation_rows.extend(rows)
                progress.update(len(chunk))
    validation_ranked = _ranked(validation_rows, config.ensemble)
    if validation_ranked:
        write_csv(location / "validation.csv", validation_ranked)
    winners = backend.finalists(validation_rows, ensemble=config.ensemble, top_k=1)
    winner = winners[0] if winners else None
    summary = {
        "status": "complete" if winner else "no_valid_winner",
        "winner": winner,
        "winning_parameters": None
        if winner is None
        else {name: winner[name] for name in backend.TUNING_PARAMETERS},
        "training_ranking": training_ranked,
        "validation_ranking": validation_ranked,
        "training_failures": sum(not row["valid"] for row in training_rows),
        "validation_failures": sum(not row["valid"] for row in validation_rows),
        "total_wall_seconds": perf_counter() - started,
        "validation_interpretation": "Used for selection, not an unbiased final benchmark.",
    }
    write_json(location / "summary.json", summary)
    print(f"{backend.METHOD_NAME} tuning: {summary['status']}; results: {location}", flush=True)
    if winner is not None:
        print(
            json.dumps(
                {
                    "winning_parameters": summary["winning_parameters"],
                    "validation_objective": winner["objective"],
                }
            ),
            flush=True,
        )
    if plot is not None:
        plot(location, training_rows, validation_rows, config)
    return location
