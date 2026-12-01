"""Derived occupancy statistics from compact per-instance totals."""

import torch

from ..dynamics._occupancy import CATEGORIES


def _ratio(numerator, denominator):
    return torch.where(denominator > 0, numerator / denominator, torch.nan)


def _mean(values):
    finite = values[torch.isfinite(values)]
    return float(finite.mean()) if finite.numel() else None


def _number(value):
    return float(value) if torch.isfinite(value) else None


def measurements(data):
    """CPU vectors used by summaries and figures; undefined fractions stay NaN."""
    b = len(data["category_steps"])
    distinct = torch.bincount(data["state_instance"], minlength=b)
    metrics = {}
    for metric, suffix in (("integration_steps", "steps"), ("ode_time", "time")):
        categories = data[f"category_{suffix}"].double()
        followup = categories.sum(-1)
        successful = categories[:, :3].sum(-1)
        dominant = torch.zeros(b, dtype=torch.float64)
        dominant.scatter_reduce_(
            0,
            data["state_instance"],
            data[f"state_{suffix}"].double(),
            reduce="amax",
            include_self=True,
        )
        metrics[metric] = {
            "category_totals": categories,
            "followup": followup,
            "ground_state_fraction": _ratio(successful, followup),
            "category_fractions": _ratio(categories, followup[:, None]),
            "successful_category_shares": _ratio(categories[:, :3], successful[:, None]),
            "dominant_state_share": _ratio(dominant, successful),
            # Invariant under relabelling the planted reference by its reversal.
            "parity_balance": _ratio(2 * categories[:, :2].amin(-1), categories[:, :2].sum(-1)),
        }
    return distinct, metrics


def summarize_occupancy(data):
    distinct, metrics = measurements(data)
    visited = data["visited_parities"]
    solved = data["first_hit_step"] >= 0
    # Version 1 retained durations but cannot recover separate visits.
    has_entries = data.get("format_version", 1) >= 2
    entries = data["entry_counts"] if has_entries else None
    exits = data["exit_counts"] if has_entries else None
    hits = entries.sum(-1) if has_entries else None
    returns = hits - solved.to(torch.int64) if has_entries else None
    positive = data["category_steps"].sum(-1) > 0
    other = (
        torch.bincount(data["state_instance"][data["state_category"] == 2], minlength=len(solved))
        > 0
    )
    summary = {
        "solved_count": int(solved.sum()),
        "unsolved_count": int((~solved).sum()),
        "positive_followup_count": int(positive.sum()),
        "zero_followup_solved_count": int((solved & ~positive).sum()),
        "both_parities_count": int(visited.all(-1).sum()),
        "nonplanted_success_count": int(other.sum()),
        "distinct_state_counts": {
            "one": int((distinct == 1).sum()),
            "two": int((distinct == 2).sum()),
            "more_than_two": int((distinct > 2).sum()),
        },
        "total_parity_switches": int(data["parity_switches"].sum()),
        "total_ground_state_hits": int(hits.sum()) if has_entries else None,
        "total_ground_state_returns": int(returns.sum()) if has_entries else None,
        "total_ground_state_exits": int(exits.sum()) if has_entries else None,
        "total_ground_state_entries_by_category": {
            name: int(entries[:, c].sum()) if has_entries else None
            for c, name in enumerate(CATEGORIES[:3])
        },
        "metrics": {},
    }
    rows = [
        {
            "occupancy_distinct_states": int(distinct[i]),
            "occupancy_visited_plus": bool(visited[i, 0]),
            "occupancy_visited_minus": bool(visited[i, 1]),
            "occupancy_visited_other": bool(other[i]),
            "occupancy_parity_switches": int(data["parity_switches"][i]),
            "occupancy_ground_state_hits": int(hits[i]) if has_entries else None,
            "occupancy_ground_state_returns": int(returns[i]) if has_entries else None,
            "occupancy_ground_state_exits": int(exits[i]) if has_entries else None,
            **{
                f"occupancy_entries_{name}": int(entries[i, c]) if has_entries else None
                for c, name in enumerate(CATEGORIES[:3])
            },
        }
        for i in range(len(solved))
    ]
    for metric, values in metrics.items():
        totals = values["category_totals"].sum(0)
        total, successful = totals.sum(), totals[:3].sum()
        followup = values["followup"][solved]
        summary["metrics"][metric] = {
            "mean_ground_state_fraction": _mean(values["ground_state_fraction"]),
            "pooled_ground_state_fraction": _number(_ratio(successful, total)),
            "mean_category_fractions": {
                name: _mean(values["category_fractions"][:, c]) for c, name in enumerate(CATEGORIES)
            },
            "pooled_category_fractions": {
                name: _number(_ratio(totals[c], total)) for c, name in enumerate(CATEGORIES)
            },
            "mean_successful_category_shares": {
                name: _mean(values["successful_category_shares"][:, c])
                for c, name in enumerate(CATEGORIES[:3])
            },
            "pooled_successful_category_shares": {
                name: _number(_ratio(totals[c], successful))
                for c, name in enumerate(CATEGORIES[:3])
            },
            "mean_dominant_state_share": _mean(values["dominant_state_share"]),
            "mean_parity_balance": _mean(values["parity_balance"]),
            "parity_balance_defined_count": int(torch.isfinite(values["parity_balance"]).sum()),
            "followup_quantiles_solved": dict(
                zip(
                    ("min", "q25", "median", "q75", "max"),
                    torch.quantile(
                        followup, torch.tensor([0, 0.25, 0.5, 0.75, 1], dtype=torch.float64)
                    ).tolist()
                    if followup.numel()
                    else [None] * 5,
                )
            ),
        }
        for i, row in enumerate(rows):
            prefix = f"occupancy_{metric}_"
            row[prefix + "followup"] = float(values["followup"][i]) if solved[i] else None
            for name in ("ground_state_fraction", "dominant_state_share", "parity_balance"):
                row[prefix + name] = _number(values[name][i])
            for c, name in enumerate(CATEGORIES):
                row[prefix + name + "_total"] = float(values["category_totals"][i, c])
                row[prefix + name + "_fraction"] = _number(values["category_fractions"][i, c])
                if c < 3:
                    row[prefix + name + "_successful_share"] = _number(
                        values["successful_category_shares"][i, c]
                    )
    return summary, rows
