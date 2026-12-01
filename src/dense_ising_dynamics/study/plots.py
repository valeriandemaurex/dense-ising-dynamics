"""Aligned instance dashboards and batch first-hit figures from saved measurements."""

import math
import textwrap
from dataclasses import asdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import MaxNLocator

from ..scaling.plots import _figure, _save
from .config import PARAMETERS

METRICS = {"integration_steps": "Integration step", "ode_time": "ODE time"}


def setup_context(config, resolved, summary):
    ensemble = (
        "Gaussian SK"
        if config.ensemble == "gaussian_sk"
        else (
            f"WPE; alpha={config.alpha:g}; M={summary['num_constraints']}; "
            f"realized alpha={summary['realized_alpha']:g}"
        )
    )
    integration = ", ".join(
        f"{key}={value:g}" for key, value in asdict(resolved.integrator).items()
    )
    stopping = "SK: full step budget; no ground-state claim"
    if config.ensemble == "wpe":
        policy = (
            f"stop at {100 * config.stop_fraction:g}% by {config.time_metric}"
            if config.stop_mode == "fraction"
            else f"full step budget; reported percentile={100 * config.stop_fraction:g}%"
        )
        stopping = (
            f"WPE: {policy}; "
            f"solved={summary['solved_count']}/{config.batch_size}; "
            f"total-energy tolerance={config.energy_tolerance:g}; "
            f"host polls every {config.stop_check_interval} steps"
        )
    return (
        f"{ensemble}; N={config.num_nodes}; B={config.batch_size}; "
        f"{config.dtype}; device={resolved.device}\n"
        + ", ".join(f"{name}={getattr(config, name):g}" for name in PARAMETERS)
        + f"\n{config.integrator} Euler: {integration}\n"
        "Initialization: uniform [-1,1] spins, zero memories; discrete energy checked every step\n"
        f"Maximum budget={config.num_steps}; executed steps={summary['executed_steps']}; "
        f"status={summary['stop_reason'].replace('_', ' ')}\n{stopping}"
    )


def zoom_bounds(executed_steps, event_step, fraction, explicit=None):
    """Integer step window, shifted rather than shortened near endpoints."""
    if explicit is not None:
        return tuple(min(value, executed_steps) for value in explicit)
    if executed_steps == 0:
        return 0, 0
    width = max(1, min(executed_steps, math.ceil(fraction * executed_steps)))
    start = min(max(0, event_step - width // 2), executed_steps - width)
    return start, start + width


def zoom_slice(steps, bounds):
    """Bracket the requested window with saved states, identically in both views."""
    left = max(0, int(torch.searchsorted(steps, bounds[0], right=True)) - 1)
    right = min(len(steps) - 1, int(torch.searchsorted(steps, bounds[1])))
    if left == right and len(steps) > 1:
        left, right = max(0, left - 1), min(len(steps) - 1, right + 1)
    return slice(left, right + 1)


def _dashboard_canvas(title, context, rows):
    lines = [line for paragraph in context.splitlines() for line in textwrap.wrap(paragraph, 128)]
    footer = 0.18 + 0.145 * len(lines)
    bottom, top = footer + 0.55, 0.55
    height = 2.0 * rows + bottom + top
    fig, axes = plt.subplots(rows, 1, sharex=True, figsize=(11.2, height), squeeze=False)
    fig.suptitle(textwrap.fill(title, 100), fontsize=12, y=1 - 0.12 / height)
    fig.text(0.055, 0.12 / height, "\n".join(lines), fontsize=8, va="bottom")
    fig.subplots_adjust(
        left=0.10, right=0.965, bottom=bottom / height, top=1 - top / height, hspace=0.22
    )
    return fig, axes[:, 0]


def _events(records, instance):
    best = (int(records["best_step"][0, instance]), float(records["best_time"][0, instance]))
    events = [("First best energy", *best, "tab:purple")]
    hit = records.get("first_hit_step")
    if hit is not None and hit[0, instance] >= 0:
        solved = (int(hit[0, instance]), float(records["first_hit_time"][0, instance]))
        if solved == best:
            events[0] = ("First solution / best energy", *best, "tab:green")
        else:
            events.append(("First solution", *solved, "tab:green"))
    return events


def dashboard(config, resolved, summary, records, history, slot, metric, *, zoomed):
    instance = int(history.instance_indices[slot])
    hit = records.get("first_hit_step")
    solved = hit is not None and hit[0, instance] >= 0
    anchor = int(hit[0, instance] if solved else records["best_step"][0, instance])
    bounds = zoom_bounds(summary["executed_steps"], anchor, config.zoom_fraction, config.zoom_steps)
    selection = zoom_slice(history.steps, bounds) if zoomed else slice(0, len(history.steps))
    steps = history.steps[selection]
    x = steps if metric == "integration_steps" else history.time[selection, 0, slot]
    spin_count = 0 if history.spin_indices is None else len(history.spin_indices)
    memory_count = 0 if history.memory_indices is None else len(history.memory_indices)
    view = "zoom" if zoomed else "full history"
    context = setup_context(config, resolved, summary) + (
        f"\nInstance {instance}; spins={spin_count}/{config.num_nodes}; "
        f"memory pairs={memory_count}/{config.num_nodes * (config.num_nodes - 1) // 2}; "
        f"recording interval={config.recording_interval}; axis={METRICS[metric]}\n"
        f"Displayed steps={int(steps[0])} to {int(steps[-1])}"
    )
    if zoomed:
        context += (
            f"; requested zoom={bounds[0]} to {bounds[1]}; centered on "
            + ("first solution" if solved else "first best energy")
            if config.zoom_steps is None
            else f"; explicit zoom={bounds[0]} to {bounds[1]}"
        )
    if config.recording_interval > 1:
        context += "\nTrajectories are sampled; event markers use every-step measurements."
    best_energy = float(records["best_energy"][0, instance])
    context += f"\nBest discrete E/N={best_energy / config.num_nodes:.9g}"
    if config.ensemble == "wpe":
        gap = best_energy - float(records["planted_energy"][instance])
        context += f"; best total-energy excess={gap:.9g}"
    events = _events(records, instance)
    context += "; " + "; ".join(
        f"{label}: step {step}, ODE time {time:.8g}" for label, step, time, _ in events
    )
    adaptive = config.integrator == "adaptive"
    fig, axes = _dashboard_canvas(
        f"Instance {instance} — {view} — {METRICS[metric]}", context, 4 if adaptive else 3
    )
    palette = plt.get_cmap("tab20")
    for ax, name, values, limits in (
        (axes[0], "Spins", history.spins, (-1.05, 1.05)),
        (axes[1], "Memories", history.memories, (-0.05, 1.05)),
    ):
        if values is None:
            ax.text(0.5, 0.5, f"No {name.lower()} selected", ha="center", transform=ax.transAxes)
        else:
            traces = values[selection, 0, slot]
            for i in range(traces.shape[-1]):
                ax.plot(
                    x,
                    traces[:, i],
                    color=palette(i % 20),
                    linewidth=0.7,
                    alpha=0.8,
                    marker="." if len(x) == 1 else None,
                )
        ax.set(ylabel=name, ylim=limits)
    energy_ax = axes[2]
    for values, label, color in (
        (history.continuous_energy, "Continuous", "tab:blue"),
        (history.discrete_energy, "Discrete", "tab:orange"),
    ):
        energy_ax.plot(
            x,
            values[selection, 0, slot] / config.num_nodes,
            label=label,
            color=color,
            linewidth=1.2,
            marker="." if len(x) == 1 else None,
        )
    if config.ensemble == "wpe":
        reference = float(records["planted_energy"][instance]) / config.num_nodes
        energy_ax.axhline(reference, color="black", linestyle=":", label="Planted E/N")
    energy_ax.set_ylabel("Energy / spin")
    if adaptive:
        ax = axes[3]
        positions = torch.arange(len(history.steps), device="cpu")[selection]
        transitions = positions[positions > 0]
        if transitions.numel():
            tx = (
                history.steps[transitions]
                if metric == "integration_steps"
                else history.time[transitions, 0, slot]
            )
            mean = history.timestep_mean[transitions, 0, slot]
            ax.plot(
                tx,
                mean,
                color="tab:brown",
                linewidth=1.1,
                label="Actual timestep" if config.recording_interval == 1 else "Interval mean",
                marker="." if len(tx) == 1 else None,
            )
            if config.recording_interval > 1:
                ax.fill_between(
                    tx,
                    history.timestep_min[transitions, 0, slot],
                    history.timestep_max[transitions, 0, slot],
                    color="tab:brown",
                    alpha=0.22,
                    label="Interval min–max",
                )
            ax.set_yscale("log")
            ax.legend(loc="best", fontsize=8)
        else:
            ax.text(
                0.5, 0.5, "No integration steps in this view", ha="center", transform=ax.transAxes
            )
        ax.set_ylabel("Timestep")
    for label, step, time, color in events:
        if not int(steps[0]) <= step <= int(steps[-1]):
            continue
        position = step if metric == "integration_steps" else time
        for ax in axes:
            ax.axvline(
                position,
                color=color,
                linestyle="--",
                linewidth=1,
                label=label if ax is energy_ax else None,
            )
        event_energy = (
            best_energy
            if "best energy" in label.lower()
            else float(records["first_hit_energy"][0, instance])
        )
        energy_ax.scatter(
            [position], [event_energy / config.num_nodes], color=color, s=22, zorder=4
        )
    energy_ax.legend(loc="best", fontsize=8, ncols=2)
    lo, hi = float(x[0]), float(x[-1])
    axes[-1].set(xlabel=METRICS[metric], xlim=(lo, hi if hi > lo else lo + 1))
    if metric == "integration_steps":
        axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes:
        ax.grid(alpha=0.2)
    return fig


def batch_figure(config, resolved, summary, records, metric, *, histogram, context=None):
    stats = summary["metrics"][metric]
    key = "first_hit_step" if metric == "integration_steps" else "first_hit_time"
    all_hits = records[key][0]
    horizon = stats["observation_horizon"]
    hits = all_hits[(all_hits >= 0) & (all_hits <= horizon)].sort().values
    context = (setup_context(config, resolved, summary) if context is None else context) + (
        f"\nMetric={METRICS[metric]}; displayed hits={len(hits)}/{config.batch_size}; "
        f"complete observation window through {horizon:.8g}; initial hits={int((hits == 0).sum())}"
    )
    thresholds = {}
    seen_fractions = set()
    for label in ("median", "target"):
        stat = stats[label]
        if stat["fraction"] in seen_fractions:
            continue
        seen_fractions.add(stat["fraction"])
        text = f"{100 * stat['fraction']:g}%"
        if not stat["resolved"]:
            context += f"\n{text} threshold unresolved."
        elif stat["value"] > horizon:
            context += (
                f"\n{text} threshold={stat['value']:.8g} established outside the displayed window."
            )
        else:
            thresholds.setdefault(stat["value"], set()).add(text)
    title = "WPE first-hit histogram" if histogram else "WPE cumulative solved fraction"
    fig, ax = _figure(f"{title} — {METRICS[metric]}", context)
    end = horizon if horizon > 0 else 1.0
    if histogram:
        if hits.numel():
            ax.hist(hits.tolist(), bins=min(20, len(hits)), range=(0, end), color="tab:blue")
        ax.set_ylabel("Instances")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    else:
        times, counts = hits.unique_consecutive(return_counts=True)
        fractions = counts.cumsum(0).double() / config.batch_size
        x, y = times.tolist(), fractions.tolist()
        if not x or x[0] != 0:
            x, y = [0.0, *x], [0.0, *y]
        if x[-1] < horizon:
            x.append(horizon)
            y.append(len(hits) / config.batch_size)
        ax.step(x, y, where="post", color="tab:blue")
        ax.plot([x[0], x[-1]], [y[0], y[-1]], linestyle="none", marker="o", markersize=3)
        ax.set(ylabel="Fraction of original batch", ylim=(0, 1.02))
    for value, labels in thresholds.items():
        ax.axvline(
            value,
            linestyle="--",
            linewidth=1.1,
            clip_on=False,
            label=f"{' / '.join(sorted(labels))} at {value:.6g}",
        )
    if thresholds:
        ax.legend(fontsize=8)
    if not hits.numel():
        ax.text(0.5, 0.5, "No hits in this observation window", ha="center", transform=ax.transAxes)
    ax.set(xlabel=METRICS[metric], xlim=(0, end * 1.04))
    ax.grid(alpha=0.2)
    return fig


def make_figures(directory, config, resolved, summary, records, history):
    directory.mkdir(exist_ok=False)
    if history is not None:
        for slot, instance in enumerate(history.instance_indices.tolist()):
            for metric in METRICS:
                for zoomed in (False, True):
                    fig = dashboard(
                        config, resolved, summary, records, history, slot, metric, zoomed=zoomed
                    )
                    view = "zoom" if zoomed else "full"
                    _save(fig, directory / f"instance_{instance}_{metric}_{view}.png")
    if config.ensemble == "wpe":
        for metric in METRICS:
            for histogram in (True, False):
                fig = batch_figure(config, resolved, summary, records, metric, histogram=histogram)
                name = "histogram" if histogram else "solved_fraction"
                _save(fig, directory / f"{metric}_{name}.png")


def occupancy_figures(directory, config, resolved, summary, data):
    """Aggregate views independent of trajectory sampling; both measured clocks."""
    from .occupancy import measurements

    _, metrics = measurements(data)
    overview = summary["ground_state_occupancy"]
    context = setup_context(config, resolved, summary) + (
        f"\nPost-first-energy-hit intervals use their starting state; unequal follow-up. "
        f"Solved={overview['solved_count']}; positive follow-up={overview['positive_followup_count']}."
        "\nZero-follow-up and unsolved instances have undefined occupancy and are omitted."
    )
    colors = ("tab:blue", "tab:orange", "tab:purple", "0.8")
    labels = ("Planted +", "Planted −", "Other successful", "Outside threshold")
    for metric, values in metrics.items():
        valid = values["followup"] > 0
        ids = torch.arange(len(valid))[valid]
        fractions = values["category_fractions"][valid]
        fig, ax = _figure(f"Post-hit occupancy — {METRICS[metric]}", context)
        bottom = torch.zeros(len(ids), dtype=torch.float64)
        for c, (label, color) in enumerate(zip(labels, colors)):
            ax.bar(
                ids.tolist(),
                fractions[:, c].tolist(),
                bottom=bottom.tolist(),
                label=label,
                color=color,
                width=0.9,
            )
            bottom += fractions[:, c]
        ax.set(
            xlabel="Original instance ID", ylabel="Fraction of post-hit observation", ylim=(0, 1.02)
        )
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(fontsize=8)
        if not len(ids):
            ax.text(
                0.5,
                0.5,
                "No positive post-hit observation windows",
                ha="center",
                transform=ax.transAxes,
            )
        _save(fig, directory / f"occupancy_{metric}_stacked.png")

        fig, ax = _figure(f"Occupancy versus follow-up — {METRICS[metric]}", context)
        ax.scatter(
            values["followup"][valid].tolist(),
            values["ground_state_fraction"][valid].tolist(),
            s=18,
        )
        stats = overview["metrics"][metric]
        for key, label, color in (
            ("mean_ground_state_fraction", "Equal-instance mean", "tab:blue"),
            ("pooled_ground_state_fraction", "Pooled duration", "tab:orange"),
        ):
            if stats[key] is not None:
                ax.axhline(
                    stats[key], label=f"{label}: {stats[key]:.3f}", color=color, linestyle="--"
                )
        if len(ids):
            ax.legend(fontsize=8)
        else:
            ax.text(
                0.5,
                0.5,
                "No positive post-hit observation windows",
                ha="center",
                transform=ax.transAxes,
            )
        ax.set(
            xlabel=f"Post-hit follow-up ({METRICS[metric]})",
            ylabel="Ground-state occupancy",
            ylim=(0, 1.02),
        )
        _save(fig, directory / f"occupancy_{metric}_followup.png")

        for key, title, xlabel in (
            (
                "parity_balance",
                "Planted parity balance",
                "Balance: 0 = one parity; 1 = equal occupancy",
            ),
            (
                "dominant_state_share",
                "Dominant successful configuration",
                "Largest configuration share of successful time",
            ),
        ):
            fig, ax = _figure(f"{title} — {METRICS[metric]}", context)
            samples = values[key][torch.isfinite(values[key])]
            ax.hist(samples.tolist(), bins=20, range=(0, 1), color="tab:blue")
            if not len(samples):
                ax.text(0.5, 0.5, "No defined observations", ha="center", transform=ax.transAxes)
            ax.set(xlabel=xlabel, ylabel="Instances", xlim=(0, 1))
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_ylim(0, max(1, ax.get_ylim()[1]))
            _save(fig, directory / f"occupancy_{metric}_{key}.png")
