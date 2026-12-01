"""CAC figures with the baseline workflow's layout and measurement conventions."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from ..scaling.plots import _save
from ..study.plots import _dashboard_canvas, _events, batch_figure, zoom_bounds, zoom_slice
from .model import PARAMETERS

METRICS = {
    "integration_steps": "Cumulative updates",
    "ode_time": "ODE time (dt × cumulative updates)",
}


def context(config, summary):
    stopping = (
        f"stop at {100 * config.stop_fraction:g}% by {config.time_metric}"
        if config.ensemble == "wpe" and config.stop_mode == "fraction"
        else "full update budget"
    )
    return (
        f"CAC; {config.ensemble}; N={config.num_nodes}; B={config.batch_size}; "
        f"alpha={config.alpha:g}; {config.dtype}; device={config.device}\n"
        + ", ".join(f"{name}={getattr(config, name):g}" for name in PARAMETERS)
        + f"; dt={config.dt:g}; initialization std={config.initialization_std:g}; restart interval={config.restart_interval}\n"
        "coupling_gain is scaled prefactor g; feedback=g/(J_rms*sqrt(N)); J_rms=off-diagonal RMS(J).\n"
        f"Budget={config.num_steps}; executed={summary['executed_steps']}; "
        f"stop={summary['stop_reason']}; {stopping}\n"
        "Gaussian amplitudes; unit controls; constant coefficients. Original-J energy checked every update.\n"
        "ODE time is dt times cumulative Euler updates. Dashed gray lines mark resets; traces do not connect across them."
    )


def dashboard(config, summary, records, history, slot, metric, *, zoomed):
    instance = int(history.instance_indices[slot])
    hits = records.get("first_hit_step")
    solved = hits is not None and hits[0, instance] >= 0
    anchor = int(hits[0, instance] if solved else records["best_step"][0, instance])
    bounds = zoom_bounds(summary["executed_steps"], anchor, config.zoom_fraction, config.zoom_steps)
    active_indices = history.active[:, 0, slot].nonzero().flatten()
    endpoint = int(active_indices[-1]) + 1 if active_indices.numel() else len(history.steps)
    view = zoom_slice(history.steps, bounds) if zoomed else slice(0, endpoint)
    steps = history.steps[view]
    x = steps if metric == "integration_steps" else history.time[view]
    reset = history.reset[view] & history.active[view, 0, slot]
    starts = [0, *reset.nonzero().flatten().tolist()]
    starts = sorted(set(starts))
    segments = list(zip(starts, [*starts[1:], len(x)], strict=True))
    events = _events(records, instance)
    details = context(config, summary) + (
        f"\nInstance={instance}; sampled every {config.recording_interval} updates; "
        "first-hit markers use every-update detection.\n"
        f"Displayed steps={int(steps[0])} to {int(steps[-1])}"
    )
    if zoomed:
        details += (
            f"; requested zoom={bounds[0]} to {bounds[1]}; centered on "
            + ("first solution" if solved else "first best energy")
            if config.zoom_steps is None
            else f"; explicit zoom={bounds[0]} to {bounds[1]}"
        )
    details += "\n" + "; ".join(
        f"{label}: step {step}, ODE time {time:.8g}" for label, step, time, _ in events
    )
    fig, axes = _dashboard_canvas(
        f"CAC instance {instance} — {'zoom' if zoomed else 'full history'} — {METRICS[metric]}",
        details,
        4,
    )
    for ax, label, values in (
        (axes[0], "Amplitudes x", history.amplitudes),
        (axes[1], "Spins sign(x)", history.spins),
        (axes[2], "Controls e", history.controls),
    ):
        if values is None:
            ax.text(0.5, 0.5, "No variables selected", ha="center", transform=ax.transAxes)
        else:
            selected = values[view, 0, slot]
            palette = plt.get_cmap("tab20")
            for start, end in segments:
                for i in range(selected.shape[-1]):
                    ax.plot(
                        x[start:end],
                        selected[start:end, i],
                        linewidth=0.7,
                        color=palette(i % 20),
                        alpha=0.8,
                        marker="." if end - start == 1 else None,
                    )
        ax.set_ylabel(label)
    axes[1].set_ylim(-1.05, 1.05)
    target = config.target_squared_amplitude**0.5
    for level in (-target, target):
        axes[0].axhline(level, color="gray", linestyle=":", linewidth=0.7)
    for name, label, color in (
        ("discrete_energy", "Discrete", "tab:orange"),
        ("continuous_energy", "Diagnostic E(x)", "tab:blue"),
        ("best_energy", "Best observed", "tab:purple"),
    ):
        values = getattr(history, name)[view, 0, slot] / config.num_nodes
        for j, (start, end) in enumerate(segments):
            axes[3].plot(
                x[start:end],
                values[start:end],
                color=color,
                linewidth=1,
                label=label if j == 0 else None,
                marker="." if end - start == 1 else None,
            )
    if config.ensemble == "wpe":
        axes[3].axhline(
            float(records["planted_energy"][instance]) / config.num_nodes,
            color="black",
            linestyle=":",
            label="Planted E/N",
        )
    axes[3].set_ylabel("Energy / spin")
    for ax in axes:
        for point in x[reset].tolist():
            ax.axvline(point, color="gray", linestyle="--", linewidth=0.7, alpha=0.6)
        ax.grid(alpha=0.2)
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
                label=label if ax is axes[3] else None,
            )
        event_energy = records[
            "best_energy" if "best energy" in label.lower() else "first_hit_energy"
        ][0, instance]
        axes[3].scatter(
            [position], [float(event_energy) / config.num_nodes], color=color, s=22, zorder=4
        )
    axes[3].legend(fontsize=8, ncol=2)
    lo, hi = float(x[0]), float(x[-1])
    axes[-1].set(xlabel=METRICS[metric], xlim=(lo, hi if hi > lo else lo + 1))
    if metric == "integration_steps":
        axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))
    return fig


def study_figures(directory, config, resolved, summary, records, history):
    directory.mkdir(exist_ok=False)
    if history is not None:
        for slot, instance in enumerate(history.instance_indices.tolist()):
            for metric in METRICS:
                for zoomed in (False, True):
                    fig = dashboard(config, summary, records, history, slot, metric, zoomed=zoomed)
                    _save(
                        fig,
                        directory
                        / f"instance_{instance}_{metric}_{'zoom' if zoomed else 'full'}.png",
                    )
    if config.ensemble == "wpe":
        for metric in METRICS:
            for histogram in (False, True):
                fig = batch_figure(
                    config,
                    resolved,
                    summary,
                    records,
                    metric,
                    histogram=histogram,
                    context=context(config, summary),
                )
                _save(
                    fig,
                    directory / f"{metric}_{'histogram' if histogram else 'solved_fraction'}.png",
                )
