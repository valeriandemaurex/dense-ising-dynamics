"""Headless PT figures from saved CPU records; no new solver measurements."""

import math

import torch

from ..scaling.plots import _figure, _legend, _save, _status_row
from .config import ScalingConfig
from .diagnostics import _ratio


def _cell_edges(centers, *, logarithmic=False):
    coordinates = centers.double().log() if logarithmic else centers.double()
    if coordinates.numel() == 1:
        half_width = 0.1 if logarithmic else 0.5
        edges = torch.cat((coordinates - half_width, coordinates + half_width))
    else:
        middle = (coordinates[1:] + coordinates[:-1]) / 2
        edges = torch.cat(
            (2 * coordinates[:1] - middle[:1], middle, 2 * coordinates[-1:] - middle[-1:])
        )
    return edges.exp() if logarithmic else edges


def _context(config, summary):
    ensemble = f"WPE alpha={config.alpha:g}" if config.ensemble == "wpe" else "Gaussian SK"
    return (
        f"{ensemble}; N={summary['num_spins']}; B={config.batch_size}; R={config.num_replicas}; "
        f"{config.dtype}; device={summary.get('device', config.device)}\n"
        f"T={config.temperature_min:g}..{config.temperature_max:g}; {config.ladder_mode} ladder "
        f"(initial {config.spacing}); {summary.get('phase', 'production')}; "
        f"{config.spin_order} spin order; one exchange parity every {config.swap_interval} PT steps\n"
        f"Budget={summary['budget_pt_steps']} PT steps; executed={summary['executed_steps']}; "
        f"{summary['stop_reason']}. One PT step = {config.num_replicas} replica-sweeps per instance."
    )


def _hit_figures(directory, config, summary, data):
    r = config.num_replicas
    all_hits = data["first_hit_step"]
    hits = all_hits[all_hits >= 0].sort().values * r
    context = _context(config, summary) + (
        f"\nStrict total-energy excess < {config.energy_tolerance:g}; fractions use all "
        f"{config.batch_size} instances. Unresolved thresholds are not replaced by the budget."
    )
    for histogram in (True, False):
        fig, ax = _figure(
            "WPE first-hit distribution" if histogram else "WPE solved fraction", context
        )
        if histogram:
            if hits.numel():
                ax.hist(hits.tolist(), bins=min(30, max(1, hits.numel())))
            else:
                ax.text(0.5, 0.5, "No observed hits", transform=ax.transAxes, ha="center")
            ax.set_ylabel("Instances")
        else:
            unique, counts = torch.unique_consecutive(hits, return_counts=True)
            xs = [0, *unique.tolist(), summary["executed_steps"] * r]
            ys = [
                0,
                *(counts.cumsum(0).double() / config.batch_size).tolist(),
                hits.numel() / config.batch_size,
            ]
            ax.step(xs, ys, where="post")
            ax.set(ylabel="Solved fraction", ylim=(0, 1))
        for item in summary["metrics"]["replica_sweeps"].values():
            if item["resolved"]:
                ax.axvline(
                    item["value"],
                    linestyle="--",
                    alpha=0.6,
                    label=f"{100 * item['fraction']:g}%: {item['value']:g}",
                )
        ax.set(
            xlabel="Replica-sweeps per instance", xlim=(0, max(1, summary["executed_steps"] * r))
        )
        ax.grid(alpha=0.2)
        _legend(ax)
        _save(fig, directory / ("first_hits.png" if histogram else "solved_fraction.png"))


def scaling_figure(path, config, summaries, fit):
    rows = sorted(summaries, key=lambda row: row["num_spins"])
    ns = [row["num_spins"] for row in rows]
    ensemble = f"WPE alpha={config.alpha:g}" if config.ensemble == "wpe" else "Gaussian SK"
    context = (
        f"{ensemble}; B={config.batch_size}; R={config.num_replicas}; {config.dtype}; "
        f"T={config.temperature_min:g}..{config.temperature_max:g}; {config.ladder_mode} ladder "
        f"(initial {config.spacing})\n"
        f"{config.spin_order} spin order; one exchange parity every {config.swap_interval} PT steps.\n"
        "One parameter configuration; replica-sweeps count every replica, without multiplying by instances."
    )
    budgets = {row["budget_pt_steps"] for row in rows}
    if config.ladder_mode == "adaptive":
        context += "\nIndependent calibration at each size; calibration work excluded."
    context += "\nBudget (PT steps): " + (
        f"{next(iter(budgets))} at every size."
        if len(budgets) == 1
        else "; ".join(f"N={row['num_spins']}: {row['budget_pt_steps']}" for row in rows) + "."
    )
    if config.ensemble == "gaussian_sk":
        fig, ax = _figure("Gaussian SK best observed energy", context)
        ax.plot(ns, [row["mean_best_energy_per_spin"] for row in rows], "o-")
        ax.set(xlabel="Number of spins", ylabel="Mean best energy per spin", xscale="log")
    else:
        kinds = ("lower", "median", "upper") if config.band_half_width else ("median",)
        fig, ax = _figure(
            "WPE median first-hit work",
            context + f"\nStrict total-energy excess < {config.energy_tolerance:g}. "
            "Bands describe instance quantiles, not confidence intervals. "
            "Status rows show zero and unresolved thresholds.",
            status_rows=len(kinds),
        )
        ax.set(
            xlabel="Number of spins",
            ylabel="Replica-sweeps per instance",
            xscale="log",
            yscale="log",
        )
        median = [row["metrics"]["replica_sweeps"]["median"]["value"] for row in rows]
        ax.plot(
            ns, [y if y is not None and y > 0 else math.nan for y in median], "o-", label="Median"
        )
        positives = []
        for row in rows:
            band = row["metrics"]["replica_sweeps"]
            center = band["median"]["value"]
            for slot, kind in enumerate(kinds):
                item = band[kind]
                value = item["value"]
                label = f"{100 * item['fraction']:g}%"
                if value is None or value == 0:
                    _status_row(
                        ax,
                        [row["num_spins"]],
                        label + (": unresolved" if value is None else ": zero"),
                        row=slot,
                        marker="x" if value is None else "o",
                    )
                else:
                    positives.append(value)
                    if kind != "median":
                        ax.plot([row["num_spins"]], [value], "_", color="tab:purple", label=label)
                        if center is not None and center > 0:
                            ax.plot([row["num_spins"]] * 2, [center, value], color="tab:purple")
        extent = list(ns)
        if fit["available"]:
            if fit["prediction"] is not None and fit["prediction"] > 0:
                extent.append(fit["next_size"])
                fitted_sizes = [
                    row["num_spins"]
                    for row in rows
                    if (row["metrics"]["replica_sweeps"]["median"]["value"] or 0) > 0
                ]
                kind = (
                    "interpolation"
                    if min(fitted_sizes) <= fit["next_size"] <= max(fitted_sizes)
                    else "extrapolation"
                )
                ax.scatter(
                    [fit["next_size"]],
                    [fit["prediction"]],
                    facecolors="none",
                    edgecolors="green",
                    label=f"Next size: {fit['prediction']:.3g} ({kind})",
                )
            x = torch.logspace(
                math.log10(min(extent)),
                math.log10(max(extent)),
                100,
                dtype=torch.float64,
                device="cpu",
            )
            y = (math.log(fit["prefactor"]) + fit["exponent"] * x.log()).exp()
            y = torch.where(torch.isfinite(y) & (y > 0), y, torch.nan)
            ax.plot(x, y, "--", label=f"Fit exponent={fit['exponent']:.3f}")
        if not positives:
            ax.set_ylim(0.1, 10)
            ax.set_yticks([])
            ax.set_yticks([], minor=True)
            ax.text(
                0.5, 0.5, "No positive established thresholds", transform=ax.transAxes, ha="center"
            )
        ax.set_xlim(min(extent) / 1.2, max(extent) * 1.2)
    ax.grid(alpha=0.2, which="both")
    _legend(ax)
    _save(fig, path)


def _diagnostic_figures(directory, config, summary, data, history):
    t = data["temperatures"]
    pair_t = (t[:-1] * t[1:]).sqrt()
    context = _context(config, summary)
    windows = {
        name: value
        for name, value in data["diagnostics"].items()
        if name != "burn_in_steps" and value is not None
    }
    for name, ylabel, x in (
        ("local_acceptance", "Local acceptance", t),
        ("swap_acceptance", "Swap acceptance", pair_t),
        ("flow", "Fraction last visiting cold endpoint", t),
    ):
        caption = "\nPooled counts across all instances."
        if name == "flow":
            caption += " Unlabelled flow samples are excluded."
        fig, ax = _figure(ylabel, context + caption)
        for label, window in windows.items():
            values = window["aggregate"][name]
            ax.plot(
                x,
                values,
                "o-",
                label=f"{label.replace('_', ' ')}: steps ({window['start_step']}, {window['end_step']}]",
            )
        ax.set(
            xlabel="Temperature"
            if name != "swap_acceptance"
            else "Neighboring-pair geometric-mean temperature",
            ylabel=ylabel,
            xscale="log",
            ylim=(0, 1.02),
        )
        ax.grid(alpha=0.2)
        _legend(ax)
        _save(fig, directory / f"{name}.png")
    fig, ax = _figure(
        "Equally weighted instance flow",
        context
        + "\nMissing instance coverage leaves gaps; no instances are omitted from the mean.",
    )
    indices = torch.arange(t.numel(), device="cpu")
    for label, window in windows.items():
        ax.plot(
            indices, window["aggregate"]["mean_instance_flow"], "o-", label=label.replace("_", " ")
        )
    ax.plot(indices, torch.linspace(1, 0, t.numel(), device="cpu"), "k--", label="Ideal flow")
    ax.set(
        xlabel="Temperature index (cold to hot)", ylabel="Mean cold-origin fraction", ylim=(0, 1.02)
    )
    _legend(ax)
    _save(fig, directory / "mean_instance_flow.png")
    for label, window in windows.items():
        aggregate = window["aggregate"]
        edges = aggregate["round_trip_bin_edges_steps"] * config.num_replicas
        fig, ax = _figure(
            "Completed cold–hot–cold round trips",
            context
            + f"\n{label.replace('_', ' ')}: steps ({window['start_step']}, {window['end_step']}]; "
            f"unfinished trips={int(aggregate['unfinished_trip_count'])}. "
            "Durations include waiting at endpoints; unfinished trips are excluded from the histogram.",
        )
        ax.stairs(aggregate["round_trip_histogram"].tolist(), edges.tolist())
        ax.set(xlabel="Replica-sweeps per instance", ylabel="Completed trips", xscale="log")
        _save(fig, directory / f"round_trips_{label}.png")
    x = history["steps"] * config.num_replicas
    fig, ax = _figure("Best observed energy across the batch", context)
    ax.plot(x, history["mean_best_energy"] / summary["num_spins"])
    ax.set(xlabel="Replica-sweeps per instance", ylabel="Mean best energy per spin")
    _save(fig, directory / "best_energy.png")
    for name, temps in (("local", t), ("swap", pair_t)):
        rate = _ratio(
            history[f"{name}_accepted"].diff(dim=0), history[f"{name}_attempted"].diff(dim=0)
        )
        fig, ax = _figure(
            f"{name.capitalize()} acceptance over time",
            context
            + "\nRates cover each recording interval; intervals with no attempts have no value.",
        )
        if rate.shape[0]:
            # Interval rates have known time edges, even with a single interval.
            edges = _cell_edges(temps, logarithmic=True)
            mesh = ax.pcolormesh(
                x.numpy(), edges.numpy(), rate.T.numpy(), shading="flat", vmin=0, vmax=1
            )
            fig.colorbar(mesh, ax=ax, label="Acceptance")
        else:
            ax.text(
                0.5, 0.5, "No completed recording interval", transform=ax.transAxes, ha="center"
            )
        ax.set(
            xlabel="Replica-sweeps per instance",
            ylabel="Temperature" if name == "local" else "Pair temperature",
            yscale="log",
        )
        _save(fig, directory / f"{name}_acceptance_history.png")
    n = summary["num_spins"]
    for slot, instance in enumerate(history["instance_ids"].tolist()):
        energies = history["energy"][:, slot, :] / n
        fig, ax = _figure(
            f"Instance {instance}: energy by temperature",
            context
            + "\nSampled completed-step states; transient event records are retained separately.",
        )
        if x.numel() == 1:
            mesh = ax.scatter(
                torch.zeros_like(t).numpy(), t.numpy(), c=energies[0].numpy(), marker="s"
            )
            ax.set_xticks([0])
        else:
            mesh = ax.pcolormesh(
                _cell_edges(x).numpy(),
                _cell_edges(t, logarithmic=True).numpy(),
                energies.T.numpy(),
                shading="flat",
            )
            ax.set_xlim(0, float(x[-1]))
        fig.colorbar(mesh, ax=ax, label="Energy per spin")
        ax.set(xlabel="Replica-sweeps per instance", ylabel="Temperature", yscale="log")
        _save(fig, directory / f"instance_{instance}_energy.png")
        fig, ax = _figure(
            f"Instance {instance}: walker temperature paths",
            context
            + "\nEach line follows one persistent walker; sparse recording can hide intervening exchanges.",
        )
        positions = history["walker_temperature_indices"][:, slot, :]
        ax.step(
            x,
            t[positions],
            where="post",
            linewidth=0.65,
            alpha=0.7,
            marker="o" if x.numel() == 1 else None,
        )
        if x.numel() == 1:
            ax.set_xticks([0])
        ax.set(xlabel="Replica-sweeps per instance", ylabel="Temperature", yscale="log")
        _save(fig, directory / f"instance_{instance}_paths.png")
        for label, window in windows.items():
            keep = history["steps"] > window["start_step"]
            samples = energies[keep]
            fig, ax = _figure(
                f"Instance {instance}: sampled energy distributions",
                context
                + f"\n{label.replace('_', ' ')}, samples after step {window['start_step']}; each temperature normalized separately.",
            )
            if samples.numel():
                lo, hi = float(samples.min()), float(samples.max())
                if lo == hi:
                    lo, hi = lo - 0.5, hi + 0.5
                indices = ((samples - lo) / (hi - lo) * 40).long().clamp(0, 39)
                offsets = torch.arange(t.numel(), device="cpu") * 40
                counts = torch.bincount(
                    (indices + offsets).reshape(-1), minlength=t.numel() * 40
                ).reshape(-1, 40)
                density = counts.double() / samples.shape[0] / ((hi - lo) / 40)
                edges = torch.linspace(lo, hi, 41, dtype=torch.float64, device="cpu")
                mesh = ax.pcolormesh(
                    edges.numpy(),
                    _cell_edges(t, logarithmic=True).numpy(),
                    density.numpy(),
                    shading="flat",
                )
                fig.colorbar(mesh, ax=ax, label="Density")
                if config.ensemble == "wpe":
                    ax.axvline(
                        float(data["planted_energy"][instance]) / n,
                        color="red",
                        linestyle="--",
                        label="Planted energy",
                    )
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No recorded states in this window",
                    transform=ax.transAxes,
                    ha="center",
                )
            ax.set(xlabel="Energy per spin", ylabel="Temperature", yscale="log")
            _legend(ax)
            _save(fig, directory / f"instance_{instance}_distributions_{label}.png")


def make_figures(directory, config, summary, data, history, summaries, fit):
    directory.mkdir(parents=True, exist_ok=False)
    if config.ensemble == "wpe":
        _hit_figures(directory, config, summary, data)
    if isinstance(config, ScalingConfig):
        scaling_figure(directory / "scaling.png", config, summaries, fit)
    if history is not None:
        _diagnostic_figures(directory, config, summary, data, history)


def calibration_round_figures(directory, config, summary, data, history):
    directory.mkdir(parents=True, exist_ok=False)
    _diagnostic_figures(directory, config, summary, data, history)


def calibration_figures(directory, config, summary):
    """Training diagnostics only; improvements here do not establish solving gains."""
    directory.mkdir(parents=True, exist_ok=False)
    rows = summary["rounds"]
    rounds = [row["round"] for row in rows]
    selected = summary["selected_round"]
    origin = summary["selected_origin"]
    source = (
        f"proposal after round {summary['selected_proposal_round']}"
        if origin == "proposal"
        else f"measured round {selected}"
        if origin == "measured"
        else "initial ladder"
    )
    measured = summary["measured_rounds"]
    measurement = f"measured in rounds {measured}" if measured else "unmeasured"
    context = (
        f"{config.ensemble}; N={summary['num_spins']}; training B={config.calibration_batch_size}; "
        f"R={config.num_replicas}; {config.calibration_steps} PT steps/round\n"
        f"Fresh random spins each round; feedback excludes first {summary['burn_in_steps']} steps.\n"
        f"{summary['selection_policy']}: production uses {source} ({measurement}).\n"
        "Production uses independent instances. Calibration work is excluded."
    )
    fig, ax = _figure("Measured ladders and production selection", context)
    columns = [*rounds, rounds[-1] + 1]
    ax.plot(
        columns,
        [*[row["temperatures"] for row in rows], summary["temperatures"]],
        "o-",
        linewidth=0.8,
    )
    if selected is not None:
        ax.axvline(selected, color="black", linestyle="--", label="Selected measurement")
    ax.set(ylabel="Temperature", yscale="log", xticks=columns)
    ax.set_xticklabels([*[f"Round {r}" for r in rounds], "Production"])
    _legend(ax)
    _save(fig, directory / "ladders.png")

    fig, ax = _figure(
        "Mean flow used for feedback",
        context + "\nRaw curves score measured ladders; fits propose updates.",
    )
    indices = list(range(config.num_replicas))
    for row in rows:
        raw = [math.nan if value is None else value for value in row["raw_mean_flow"]]
        (line,) = ax.plot(indices, raw, "o-", label=f"Round {row['round']}: raw")
        if row["smoothed_mean_flow"] is not None:
            ax.plot(indices, row["smoothed_mean_flow"], "--", color=line.get_color(), alpha=0.6)
    ax.plot(indices, torch.linspace(1, 0, config.num_replicas, device="cpu"), "k:", label="Ideal")
    ax.set(
        xlabel="Temperature index (cold to hot)", ylabel="Mean cold-origin fraction", ylim=(0, 1.02)
    )
    _legend(ax)
    _save(fig, directory / "flows.png")

    fig, ax = _figure(
        "Measured flow scores",
        context + "\nIncomplete flow and unmeasured proposals have no score.",
    )
    ax.plot(
        rounds,
        [math.nan if row["flow_rms_error"] is None else row["flow_rms_error"] for row in rows],
        "o-",
    )
    ax.set(xlabel="Calibration round", ylabel="Raw mean-flow RMS error", xticks=rounds)
    _save(fig, directory / "scores.png")

    fig, ax = _figure(
        "Calibration round-trip rate",
        context + "\nZero means no completed trips; unfinished trips are censored.",
    )
    for name in ("whole_run", "post_burn_in"):
        values = [
            row[name]["aggregate"]["round_trip_rate_per_instance_step"]
            for row in summary["round_diagnostics"]
        ]
        ax.plot(
            rounds,
            [math.nan if value is None else value * 1000 for value in values],
            "o-",
            label=name.replace("_", " "),
        )
    ax.set(
        xlabel="Calibration round",
        ylabel="Completed trips / instance / 1000 PT steps",
        xticks=rounds,
    )
    _legend(ax)
    _save(fig, directory / "round_trip_rates.png")
