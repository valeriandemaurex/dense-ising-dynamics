"""Compact training and validation figures from saved candidate scores."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from ._tuning import rank_key
from .scaling.plots import _save


def make_figures(location, training, validation, config, *, parameters, caption=None):
    location = location / "figures"
    location.mkdir(exist_ok=True)
    valid = [row for row in training if row["valid"]]
    ylabel = (
        "Solved count + bounded speed bonus"
        if config.ensemble == "wpe"
        else "Mean best energy / spin"
    )
    choices = config.restart_interval_search.choices
    restart = (
        "tuned (categorical)"
        if len(choices) > 1
        else f"fixed {'none' if choices[0] is None else choices[0]}"
    )
    caption = caption or (
        f"{config.ensemble}; N={config.num_nodes}; {config.num_steps} updates; "
        f"dt={config.dt}; restart={restart}"
    )

    def save(fig, filename):
        fig.suptitle(caption, fontsize=9)
        _save(fig, location / filename)

    fig, ax = plt.subplots(layout="constrained")
    if valid:
        values = [row["objective"] for row in valid]
        best, running = values[0], []
        reduce = max if config.ensemble == "wpe" else min
        for value in values:
            best = reduce(best, value)
            running.append(best)
        x = [row["trial_number"] for row in valid]
        ax.scatter(x, values, s=10, alpha=0.4, label="Valid candidates")
        ax.plot(x, running, label="Best so far")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No valid training candidates", ha="center", transform=ax.transAxes)
    ax.set(xlabel="Trial", ylabel=ylabel)
    save(fig, "training.png")

    fig, ax = plt.subplots(layout="constrained")
    ordered = sorted(validation, key=lambda row: rank_key(row, config.ensemble))
    train_by_id = {row["trial_number"]: row for row in training}
    # Fractions remain comparable when training/validation batch sizes differ.
    validation_metric = "solved_fraction" if config.ensemble == "wpe" else "objective"
    for i, row in enumerate(ordered):
        ax.scatter(
            i - 0.12,
            train_by_id[row["trial_number"]][validation_metric],
            marker="x",
            color="tab:blue",
            label="Training" if i == 0 else None,
        )
        if row["valid"]:
            ax.scatter(
                i + 0.12,
                row[validation_metric],
                color="tab:orange",
                label="Validation" if i == 0 else None,
            )
        else:
            ax.text(i, 0.05, "failed", transform=ax.get_xaxis_transform(), ha="center")
    if ordered:
        ax.legend(loc="best", ncol=2)
    else:
        ax.text(0.5, 0.5, "No validation finalists", ha="center", transform=ax.transAxes)
    ax.set_xticks(range(len(ordered)), [str(row["trial_number"]) for row in ordered])
    if config.ensemble == "wpe":
        ax.set_ylabel("Solved fraction")
        ax.set_ylim(-0.05, 1.05)
    else:
        ax.set_ylabel(ylabel)
    ax.set_xlabel("Finalist trial (validation ranking)")
    save(fig, "validation.png")

    count = len(parameters) + 1
    rows = (count + 1) // 2
    fig, axes = plt.subplots(rows, 2, squeeze=False, layout="constrained", figsize=(10, 3.5 * rows))
    for name, ax in zip(parameters, list(axes.flat)[: len(parameters)], strict=True):
        ax.scatter(
            [row[name] for row in valid], [row["objective"] for row in valid], s=12, alpha=0.5
        )
        ax.set(xlabel=name, ylabel=ylabel)
        spec = getattr(config, name + "_search")
        if spec.scale == "log":
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
        if spec.low < spec.high:
            ax.set_xlim(spec.low, spec.high)
    ax = axes.flat[len(parameters)]
    positions = {value: i for i, value in enumerate(choices)}
    ax.scatter(
        [positions[row["restart_interval"]] for row in valid],
        [row["objective"] for row in valid],
        s=12,
        alpha=0.5,
    )
    ax.set_xticks(
        range(len(choices)), ["none" if value is None else str(value) for value in choices]
    )
    ax.set(xlabel="restart_interval (updates)", ylabel=ylabel)
    for unused in list(axes.flat)[count:]:
        unused.set_visible(False)
    save(fig, "parameters.png")
