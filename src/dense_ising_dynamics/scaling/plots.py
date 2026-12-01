"""Headless figures from completed search records; imported only when requested."""

import math
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import MaxNLocator

METRIC_LABELS = {"ode_time": "ODE time", "integration_steps": "Integration steps"}


def _save(fig, path):
    # A fixed canvas prevents off-axis annotations from expanding the PNG.
    # Keep exclusive creation, including when the file already exists.
    try:
        with Path(path).open("xb") as stream, matplotlib.rc_context({"savefig.bbox": None}):
            fig.savefig(stream, format="png", dpi=150, bbox_inches=None)
    finally:
        plt.close(fig)


def _context(config, resolved, summary):
    fixed = ", ".join(
        f"{k}=" + ("none" if v[0] is None else f"{v[0]:g}")
        for k, v in resolved.parameter_values.items()
        if len(v) == 1
    )
    ensemble = f"WPE; alpha={config.alpha:g}" if config.ensemble == "wpe" else "Gaussian SK"
    mode = config.evaluation_mode.replace("_", " ")
    return (
        f"{ensemble}; N={summary['num_spins']}; B={config.batch_size}; "
        f"{config.dtype}; {config.integrator}; {mode}\n"
        f"{fixed}\nMaximum budget={summary['budget']}; executed steps={summary['executed_steps']}; "
        + (
            f"energy tolerance={config.energy_tolerance:g}; energy every step"
            if config.ensemble == "wpe"
            else "Best observed discrete energy; full step budget"
        )
    )


def _figure(title, context, *, status_rows=0):
    lines = [line for paragraph in context.splitlines() for line in textwrap.wrap(paragraph, 108)]
    # Reserve physical space for the caption, axis labels, and optional status
    # rows. Long captions increase height, never width or annotation bounds.
    footer = 0.18 + 0.14 * len(lines)
    bottom = footer + 0.62 + 0.16 * status_rows
    height = max(5.5, bottom + 3.4 + 0.6)
    fig, ax = plt.subplots(figsize=(8.4, height))
    fig.suptitle(textwrap.fill(title, 74), fontsize=12, y=1 - 0.1 / height)
    fig.text(0.055, 0.12 / height, "\n".join(lines), fontsize=8, va="bottom")
    fig.subplots_adjust(left=0.11, right=0.96, bottom=bottom / height, top=1 - 0.62 / height)
    return fig, ax


def _legend(ax):
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=True))
    if unique:
        ax.legend(unique.values(), unique.keys(), fontsize=8, loc="best")


def _status_row(ax, x, label, *, row=0, marker="x", color="0.45"):
    # Axes-relative vertical coordinates are deliberately not measured times.
    height = ax.get_position().height * ax.figure.get_figheight()
    y = -(0.52 + 0.16 * row) / height
    ax.plot(
        x,
        [y] * len(x),
        linestyle="none",
        marker=marker,
        markersize=5,
        color=color,
        transform=ax.get_xaxis_transform(),
        clip_on=False,
        label=label,
    )


def _full_range(values, logarithmic=False):
    lo, hi = min(values), max(values)
    if logarithmic:
        lo, hi = math.log(lo), math.log(hi)
        pad = (hi - lo) * 0.05 if hi > lo else math.log(1.2)
        return math.exp(lo - pad), math.exp(hi + pad)
    pad = (hi - lo) * 0.05 if hi > lo else max(abs(lo) * 0.05, 0.05)
    return lo - pad, hi + pad


def _grid_labels(values):
    # Do not give distinct grid coordinates identical rounded labels.
    for precision in range(4, 18):
        labels = [f"{value:.{precision}g}" for value in values]
        if len(set(labels)) == len(set(values)):
            return labels
    return labels


def _grid_ticks(ax, axis, values):
    """Keep endpoints/zero, then fit additional labels into rendered space."""
    set_ticks = getattr(ax, f"set_{axis}ticks")
    get_labels = getattr(ax, f"get_{axis}ticklabels")
    labels = _grid_labels(values)
    required = sorted({0, len(values) - 1} | {i for i, value in enumerate(values) if value == 0})
    rotations = (0, 45, 90) if axis == "x" else (0,)
    for rotation in rotations:
        set_ticks(range(len(values)), labels, rotation=rotation)
        ax.figure.canvas.draw()
        renderer = ax.figure.canvas.get_renderer()
        boxes = [text.get_window_extent(renderer) for text in get_labels()]
        padding = renderer.points_to_pixels(5)
        intervals = [(box.x0, box.x1) if axis == "x" else (box.y0, box.y1) for box in boxes]

        def overlaps(i, j, intervals=intervals, padding=padding):
            a, b = intervals[i], intervals[j]
            return a[0] < b[1] + padding and b[0] < a[1] + padding

        # Thin optional labels before rotating any text.
        if not any(overlaps(i, j) for k, i in enumerate(required) for j in required[k + 1 :]):
            break
    selected = required.copy()
    remaining = set(range(len(values))) - set(selected)
    while remaining:
        # Fill the largest gaps first; deterministic ties favor the lower index.
        i = max(sorted(remaining), key=lambda i: min(abs(i - j) for j in selected))
        remaining.remove(i)
        if not any(overlaps(i, j) for j in selected):
            selected.append(i)
    selected.sort()
    set_ticks(selected, [labels[i] for i in selected], rotation=rotation)


def _heatmap_layout(fig, ax, x, y):
    # Measure at export resolution, including space taken by the colorbar.
    fig.set_dpi(150)
    for _ in range(3):
        _grid_ticks(ax, "x", x)
        _grid_ticks(ax, "y", y)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [axis.get_tightbbox(renderer) for axis in fig.axes]
        caption_top = fig.texts[1].get_window_extent(renderer).y1
        pad = renderer.points_to_pixels(10)
        left = max(0, pad - min(box.x0 for box in boxes)) / fig.bbox.width
        right = max(0, max(box.x1 for box in boxes) + pad - fig.bbox.width) / fig.bbox.width
        bottom = max(0, caption_top + pad - min(box.y0 for box in boxes)) / fig.bbox.height
        if max(left, right, bottom) < 1e-4:
            break
        margins = fig.subplotpars
        fig.subplots_adjust(
            left=margins.left + left, right=margins.right - right, bottom=margins.bottom + bottom
        )
    # Margin changes can reduce the space available to tick labels.
    _grid_ticks(ax, "x", x)
    _grid_ticks(ax, "y", y)


def _sweep_figure(resolved, values, *, title, label, context, fraction=False):
    active = resolved.active_parameters
    values = torch.as_tensor(values, dtype=torch.float64, device="cpu")
    finite = torch.isfinite(values)
    if len(active) == 2 and not finite.all():
        context += "\nGray cells: unresolved."
    fig, ax = _figure(title, context, status_rows=int(len(active) == 1 and not finite.all()))
    if len(active) == 1:
        name = active[0]
        x = torch.tensor(resolved.parameter_values[name], dtype=torch.float64, device="cpu")
        order = x.argsort()
        shown = torch.where(finite, values, torch.nan)
        ax.plot(x[order].tolist(), shown[order].tolist(), "o-", clip_on=False)
        logarithmic = resolved.spacing[name] == "log"
        if logarithmic:
            ax.set_xscale("log")
        ax.set_xlim(_full_range(x.tolist(), logarithmic))
        if not finite.all():
            _status_row(ax, x[~finite].tolist(), "Unresolved (status row)")
            _legend(ax)
        if fraction:
            ax.set_ylim(0, 1)
        if not finite.any():
            ax.text(0.5, 0.5, "No established values", transform=ax.transAxes, ha="center")
            if not fraction:
                ax.set_yticks([])
        ax.set(xlabel=name, ylabel=label)
        ax.grid(alpha=0.25)
    else:
        x_name, y_name = active
        x, y = resolved.parameter_values[x_name], resolved.parameter_values[y_name]
        # The later Cartesian parameter varies fastest. Positions are
        # categorical, preserving the actual grid rather than inventing spacing.
        matrix = torch.where(finite, values, torch.nan).reshape(len(x), len(y)).T
        cmap = plt.get_cmap("viridis").with_extremes(bad="#dddddd")
        established = values[finite]
        constant = bool(established.numel() and (established == established[0]).all())
        limits = {"vmin": 0, "vmax": 1} if fraction else {}
        if constant and not fraction:
            center = float(established[0])
            half = max(abs(center) * 0.05, 0.1)
            limits = {"vmin": center - half, "vmax": center + half}
        image = ax.imshow(
            matrix.numpy(),
            origin="lower",
            aspect="auto",
            interpolation="none",
            cmap=cmap,
            **limits,
        )

        ax.set(xlabel=f"{x_name} (grid values)", ylabel=f"{y_name} (grid values)")
        if established.numel():
            colorbar = fig.colorbar(image, ax=ax, label=label, pad=0.025)
            if constant and not fraction:
                colorbar.set_ticks([float(established[0])])
        else:
            ax.text(0.5, 0.5, "No established values", transform=ax.transAxes, ha="center")
        _heatmap_layout(fig, ax, x, y)
    return fig


def sweep_plot(path, resolved, values, *, title, label, context):
    if resolved.active_parameters:
        _save(_sweep_figure(resolved, values, title=title, label=label, context=context), path)


def _fraction_sweep(path, resolved, values, *, title, label, context):
    if resolved.active_parameters:
        _save(
            _sweep_figure(
                resolved, values, title=title, label=label, context=context, fraction=True
            ),
            path,
        )


def _value(band, kind):
    entry = band[kind]
    value = entry["value"]
    return value if entry["resolved"] and value is not None and math.isfinite(value) else None


def scaling_plot(path, summaries, metric, fit, config):
    label = METRIC_LABELS[metric]
    selected = (
        "pooled configurations"
        if config.evaluation_mode == "pooled_any_member"
        else f"{METRIC_LABELS[config.time_metric]}-selected configuration at each size"
    )
    context = (
        f"WPE; alpha={config.alpha:g}; {selected}; B={config.batch_size}; "
        f"{config.dtype}; {config.integrator}; energy tolerance={config.energy_tolerance:g}\n"
        "Bands: instance quantiles, not confidence intervals. Status rows mark zero or unresolved values.\n"
        "Next-size estimates come from the fit and never change budgets."
    )
    rows = sorted(summaries, key=lambda row: row["num_spins"])
    kinds = ("lower", "median", "upper") if config.band_half_width > 0 else ("median",)
    fractions = {
        "lower": 0.5 - config.band_half_width,
        "median": 0.5,
        "upper": 0.5 + config.band_half_width,
    }
    status_kinds = [
        kind
        for kind in kinds
        if any(_value(row["metrics"][metric], kind) in (None, 0) for row in rows)
    ]
    fig, ax = _figure(
        f"WPE median time to solution — {label}", context, status_rows=len(status_kinds)
    )
    ax.set(xscale="log", yscale="log", xlabel="Number of spins", ylabel=label)
    ns = [row["num_spins"] for row in rows]
    medians = [_value(row["metrics"][metric], "median") for row in rows]
    ys = [value if value is not None and value > 0 else math.nan for value in medians]
    ax.plot(ns, ys, "o-", label="Established median" if any(y > 0 for y in ys) else None)
    positive = [value for value in ys if value > 0]
    for row, median in zip(rows, medians, strict=True):
        n, band = row["num_spins"], row["metrics"][metric]
        for kind in kinds:
            value = _value(band, kind)
            name = f"{100 * fractions[kind]:g}% threshold"
            color = "tab:blue" if kind == "median" else "tab:purple"
            if value is None or value == 0:
                _status_row(
                    ax,
                    [n],
                    f"{name}: {'unresolved' if value is None else '0 (off log axis)'}",
                    row=status_kinds.index(kind),
                    marker="x" if value is None else "o",
                    color="0.45" if value is None else color,
                )
            elif kind != "median":
                positive.append(value)
                if median is not None and median > 0:
                    ax.plot([n, n], [median, value], color=color, linewidth=1)
                ax.plot([n], [value], marker="_", markersize=8, color=color, label=name)
    prediction = fit["prediction"]
    predicted = prediction is not None and math.isfinite(prediction) and prediction > 0
    if fit["available"]:
        valid_ns = [n for n, y in zip(ns, ys, strict=True) if y > 0]
        extent = valid_ns + ([fit["next_size"]] if predicted else [])
        x = torch.logspace(
            math.log10(min(extent)), math.log10(max(extent)), 200, dtype=torch.float64, device="cpu"
        )
        y = (math.log(fit["prefactor"]) + fit["exponent"] * x.log()).exp()
        y = torch.where(torch.isfinite(y) & (y > 0), y, torch.nan)
        ax.plot(
            x.tolist(),
            y.tolist(),
            "--",
            label=f"Fit: {fit['prefactor']:.3g} N^{fit['exponent']:.3f} ({fit['num_points']} points)",
        )
        if predicted:
            kind = (
                "interpolation"
                if min(valid_ns) <= fit["next_size"] <= max(valid_ns)
                else "extrapolation"
            )
            ax.scatter(
                [fit["next_size"]],
                [prediction],
                facecolors="none",
                edgecolors="tab:green",
                s=70,
                label=f"Next N={fit['next_size']}: {prediction:.4g} ({kind})",
            )
    if not positive:
        ax.set_ylim(0.1, 10)
        ax.set_yticks([])
        ax.set_yticks([], minor=True)
        ax.text(0.5, 0.5, "No positive established thresholds", transform=ax.transAxes, ha="center")
    display_ns = ns + ([fit["next_size"]] if predicted else [])
    ax.set_xlim(min(display_ns) / 1.2, max(display_ns) * 1.2)
    ax.grid(alpha=0.25, which="both")
    _legend(ax)
    _save(fig, path)


def _selected_context(context, config, resolved, summary):
    if config.evaluation_mode == "pooled_any_member":
        return context + "\nPooled first hits across configurations."
    winner = summary["selected_configuration"]
    if winner is None:
        return context + "\nBest configuration unresolved."
    values = resolved.configurations[winner]
    swept = ", ".join(f"{name}={values[name]:.6g}" for name in resolved.active_parameters)
    return context + f"\nSelected configuration {winner}" + (f": {swept}." if swept else ".")


def _hit_figures(directory, config, summary, metric, sample, context):
    label = METRIC_LABELS[metric]
    visible = sample["hits"][sample["visible"]].sort().values
    horizon = sample["horizon"]
    zeros = int((visible == 0).sum())
    note = (
        context
        + f"\nDisplayed hits: {visible.numel()}/{config.batch_size}; complete window through {horizon:.6g}."
    )
    if zeros:
        note += f" Hits at zero: {zeros}."
    # Group identical lines (e.g. median=upper) rather than hiding one under another.
    thresholds = {}
    outside = []
    for kind in summary["fractions"]:
        value = _value(summary["metrics"][metric], kind)
        if value is None:
            continue
        name = f"{100 * summary['fractions'][kind]:g}%"
        if value > horizon:
            outside.append(f"{name}={value:.6g}")
        else:
            names = thresholds.setdefault(value, [])
            if name not in names:
                names.append(name)
    hist_note = note
    if outside:
        hist_note += (
            "\nEstablished thresholds outside displayed window: " + ", ".join(outside) + "."
        )
    fig, ax = _figure(f"WPE first-hit histogram — {label}", hist_note)
    end = horizon if horizon > 0 else 1.0
    if visible.numel():
        ax.hist(
            visible.tolist(),
            bins=min(20, max(1, visible.numel())),
            range=(0, end),
            color="tab:blue",
        )
    else:
        ax.text(0.5, 0.5, "No established hits in this window", transform=ax.transAxes, ha="center")
    for value, names in thresholds.items():
        ax.axvline(
            value,
            linestyle="--" if "50%" in names else ":",
            linewidth=1.5,
            label=f"{' / '.join(names)} threshold",
            zorder=4,
            clip_on=False,
        )
    ax.set(xlabel=label, ylabel="Instances", xlim=(0, end * 1.04))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    _legend(ax)
    _save(fig, directory / f"{metric}_histogram.png")

    fig, ax = _figure(f"WPE solved fraction — {label}", note)
    times, counts = visible.unique_consecutive(return_counts=True)
    cumulative = counts.cumsum(0).double() / config.batch_size
    # F(0) includes initial hits; ties produce one jump. Do not extend beyond
    # the complete observation window or normalize by only the visible hits.
    if times.numel() and times[0] == 0:
        x, y = times.tolist(), cumulative.tolist()
    else:
        x, y = [0.0, *times.tolist()], [0.0, *cumulative.tolist()]
    if x[-1] < horizon:
        x.append(horizon)
        y.append(visible.numel() / config.batch_size)
    ax.step(x, y, where="post", color="tab:blue")
    ax.plot(
        [x[0], x[-1]],
        [y[0], y[-1]],
        linestyle="none",
        marker="o",
        markersize=3,
        color="tab:blue",
        clip_on=False,
    )
    ax.set(xlabel=label, ylabel="Fraction of original batch", ylim=(0, 1.02), xlim=(0, end * 1.04))
    if not visible.numel():
        ax.text(0.5, 0.5, "No established hits in this window", transform=ax.transAxes, ha="center")
    ax.grid(alpha=0.25)
    _save(fig, directory / f"{metric}_solved_fraction.png")


def make_figures(directory, config, resolved, summary, data, summaries, fits):
    directory.mkdir(exist_ok=False)
    context = _context(config, resolved, summary)
    if config.ensemble == "gaussian_sk":
        sweep_plot(
            directory / "mean_best_energy.png",
            resolved,
            data["mean_energy"],
            title="SK best-observed energy",
            label="Mean best energy per spin",
            context=context,
        )
        return
    for metric, bands in data["member_metrics"].items():
        for kind in ("median", "upper"):
            threshold = bands[kind]
            values = torch.where(threshold.resolved, threshold.value, torch.nan)
            sweep_plot(
                directory / f"{metric}_{kind}_sweep.png",
                resolved,
                values,
                title=f"Per-configuration time to solve {100 * summary['fractions'][kind]:g}%",
                label=METRIC_LABELS[metric],
                context=context,
            )
    _fraction_sweep(
        directory / "solved_fraction.png",
        resolved,
        data["solved_fraction"],
        title="Observed solved fraction at executed stop",
        label="Fraction of original batch",
        context=context,
    )
    selected = _selected_context(context, config, resolved, summary)
    for metric, sample in data["metrics"].items():
        _hit_figures(directory, config, summary, metric, sample, selected)
        if config.evaluation_mode == "pooled_any_member":
            _fraction_sweep(
                directory / f"{metric}_contributions.png",
                resolved,
                sample["contributions"],
                title=f"First-hit contributions — {METRIC_LABELS[metric]}",
                label="Share of original instance batch",
                context=selected + f"\nComplete displayed window through {sample['horizon']:.6g}.",
            )
    for metric in summary["metrics"].keys() - data["metrics"].keys():
        for kind in ("histogram", "solved_fraction"):
            fig, ax = _figure(f"WPE {kind.replace('_', ' ')} — {METRIC_LABELS[metric]}", selected)
            ax.text(
                0.5,
                0.5,
                "Best configuration unresolved.\nSee per-configuration summaries.",
                transform=ax.transAxes,
                ha="center",
            )
            ax.set_axis_off()
            _save(fig, directory / f"{metric}_{kind}.png")
    for metric, fit in fits.items():
        scaling_plot(directory / f"{metric}_scaling.png", summaries, metric, fit, config)
