"""Post-run summaries from compact records; no new scientific measurements."""

import math
from dataclasses import fields

import torch

from ..dynamics._thresholds import (
    best_threshold,
    member_thresholds,
    pooled_hits,
    pooled_threshold,
)

LABELS = ("lower", "median", "upper")


def cpu_records(result):
    return {
        f.name: (value.detach().cpu() if isinstance(value, torch.Tensor) else value)
        for f in fields(result)
        if (value := getattr(result, f.name)) is not None
    }


def _value(threshold, index=None):
    value = threshold.value if index is None else threshold.value[index]
    resolved = threshold.resolved if index is None else threshold.resolved[index]
    return {"value": float(value) if bool(resolved) else None, "resolved": bool(resolved)}


def _selected_winner(hits, fraction, clocks):
    candidate, winner = best_threshold(hits, fraction, clocks)
    return int(winner) if hits.shape[0] == 1 or bool(candidate.resolved) else None


def _hit_summary(hits, fractions, clocks, winner, pooled):
    if not pooled and winner is None:
        return {
            label: {"value": 0.0 if q == 0 else None, "resolved": q == 0}
            for label, q in zip(LABELS, fractions, strict=True)
        }
    return {
        label: _value(pooled_threshold(hits, q, clocks))
        if pooled
        else _value(member_thresholds(hits, q, clocks), winner)
        for label, q in zip(LABELS, fractions, strict=True)
    }


def summarize(config, resolved, size, budget, result):
    """Return JSON-safe summary and compact CPU plotting data, after stepping.

    A best-config winner is selected once by the primary upper band threshold.
    In pooled ODE mode, only covered per-instance minima are labelled established.
    Unresolved observations remain available in the raw records.
    """
    raw = cpu_records(result)
    common = {
        "num_spins": size,
        "budget": budget,
        "executed_steps": result.executed_steps,
        "stop_reason": result.stop_reason,
        "ensemble": config.ensemble,
        "evaluation_mode": config.evaluation_mode,
        "configuration_count": len(resolved.configurations),
    }
    if config.ensemble == "gaussian_sk":
        energy = raw["best_energy"]
        means = energy.mean(dim=1) / size
        if energy.shape[0] == 1:
            winner, selected = 0, energy[0]
            winners = torch.zeros(energy.shape[1], dtype=torch.int64, device="cpu")
        elif config.evaluation_mode == "best_single_config":
            winner = int(means.argmin())
            selected = energy[winner]
            winners = torch.full((energy.shape[1],), winner, dtype=torch.int64, device="cpu")
        else:
            winner = None
            selected, winners = energy.min(dim=0)
        rows = [
            {"configuration": i, **values, "mean_best_energy_per_spin": float(means[i])}
            for i, values in enumerate(resolved.configurations)
        ]
        summary = common | {
            "selected_configuration": winner,
            "mean_best_energy_per_spin": float(selected.mean() / size),
            "per_configuration": rows,
        }
        return summary, {
            "mean_energy": means,
            "selected_energy": selected,
            "selected_winners": winners,
        }

    steps, times, clocks = raw["first_hit_step"], raw.get("first_hit_time"), raw.get("checked_time")
    fractions = (0.5 - config.band_half_width, 0.5, 0.5 + config.band_half_width)
    pooled = config.evaluation_mode == "pooled_any_member"
    primary = times if config.time_metric == "ode_time" else steps
    selection_clocks = clocks if config.time_metric == "ode_time" else None
    winner = None if pooled else _selected_winner(primary, fractions[-1], selection_clocks)
    summary = common | {
        "fractions": dict(zip(LABELS, fractions, strict=True)),
        "primary_metric": config.time_metric,
        "selected_configuration": winner,
        "selection_established": pooled or winner is not None,
        "metrics": {},
        "per_configuration": [],
    }
    plots = {"metrics": {}}
    match = raw.get("planted_match")
    member_metrics = {}
    for metric, hits, checked in (("integration_steps", steps, None), ("ode_time", times, clocks)):
        if hits is None:
            continue
        band = _hit_summary(hits, fractions, checked, winner, pooled)
        summary["metrics"][metric] = band
        member_metrics[metric] = {
            label: member_thresholds(hits, q, checked)
            for label, q in zip(LABELS, fractions, strict=True)
        }
        if pooled:
            selected, winners, established = pooled_hits(hits, checked)
            # A continuous observed fraction curve is complete only through the
            # smallest unhit checked clock. All-hit batches need no cutoff.
            missing_clocks = (
                None if checked is None else checked[(hits < 0) & ~established[None, :]]
            )
        elif winner is not None:
            selected = hits[winner].double()
            winners = torch.full_like(steps[winner], winner)
            established = selected >= 0
            missing_clocks = None if checked is None else checked[winner][hits[winner] < 0]
        else:
            continue
        horizon = (
            float(result.executed_steps)
            if checked is None
            else (
                float(missing_clocks.min())
                if missing_clocks.numel()
                else float(selected[selected >= 0].max())
                if (selected >= 0).any()
                else 0.0
            )
        )
        visible = established & (selected <= horizon)
        contributions = (
            torch.bincount(winners[visible], minlength=steps.shape[0]).double() / steps.shape[1]
        )
        recovered = (
            None
            if match is None
            else match[winners.clamp(min=0), torch.arange(steps.shape[1], device="cpu")]
        )
        summary["metrics"][metric] |= {
            "established_hit_count": int(established.sum()),
            "visible_hit_count": int(visible.sum()),
            "plot_horizon": horizon,
            "planted_match_count": None
            if recovered is None
            else int(((recovered == 1) & established).sum()),
            "nonplanted_success_count": None
            if recovered is None
            else int(((recovered == 0) & established).sum()),
        }
        plots["metrics"][metric] = {
            "hits": selected,
            "winners": winners,
            "established": established,
            "visible": visible,
            "horizon": horizon,
            "contributions": contributions,
            "member_median": member_metrics[metric]["median"],
            "member_upper": member_metrics[metric]["upper"],
        }
    solved = steps >= 0
    solved_counts = solved.sum(dim=1)
    solved_fractions = solved.double().mean(dim=1)
    planted_counts = None if match is None else (match == 1).sum(dim=1)
    nonplanted_counts = None if match is None else (match == 0).sum(dim=1)
    # Only serialization iterates over configurations; numerical reductions are batched.
    for i, values in enumerate(resolved.configurations):
        row = {
            "configuration": i,
            **values,
            "solved_count": int(solved_counts[i]),
            "solved_fraction": float(solved_fractions[i]),
            "planted_match_count": None if match is None else int(planted_counts[i]),
            "nonplanted_success_count": None if match is None else int(nonplanted_counts[i]),
        }
        for metric, bands in member_metrics.items():
            for label, threshold in bands.items():
                row[f"{metric}_{label}"] = _value(threshold, i)["value"]
        summary["per_configuration"].append(row)
    plots["solved_fraction"] = solved_fractions
    # Supply sweep thresholds even when no global best configuration is established.
    plots["member_metrics"] = member_metrics
    return summary, plots


def fit_scaling(summaries, metric, next_size=None):
    eligible = [
        (row["num_spins"], row["metrics"][metric]["median"]["value"])
        for row in summaries
        if metric in row.get("metrics", {})
        and row["metrics"][metric]["median"]["resolved"]
        and row["metrics"][metric]["median"]["value"] > 0
    ]
    fit = {
        "available": False,
        "metric": metric,
        "num_points": len(eligible),
        "exponent": None,
        "prefactor": None,
        "next_size": next_size,
        "prediction": None,
    }
    if len({n for n, _ in eligible}) < 2:
        return fit
    x, y = torch.tensor(eligible, dtype=torch.float64, device="cpu").T.log()
    centered = x - x.mean()
    exponent = (centered * (y - y.mean())).sum() / centered.square().sum()
    log_a = y.mean() - exponent * x.mean()
    a, exponent = float(log_a.exp()), float(exponent)
    if not math.isfinite(a) or a <= 0 or not math.isfinite(exponent):
        return fit
    prediction = None
    if next_size is not None:
        log_prediction = float(log_a) + exponent * math.log(next_size)
        try:
            prediction = math.exp(log_prediction)
        except OverflowError:
            pass
        if prediction is not None and not math.isfinite(prediction):
            prediction = None
    return fit | {"available": True, "prefactor": a, "exponent": exponent, "prediction": prediction}
