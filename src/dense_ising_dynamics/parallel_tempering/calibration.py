"""Shared-ladder feedback from equally weighted, endpoint-labelled instance flows."""

from contextlib import nullcontext
from dataclasses import dataclass
from time import perf_counter

import torch

from .core import run_parallel_tempering


def monotone_flow(flow):
    """Unweighted decreasing isotonic regression (pool adjacent violators), on CPU.

    Flow fractions are in [0,1] with exact endpoint values 1 and 0, so neither
    endpoint can participate in a violating block. They remain fixed.
    """
    values = flow.detach().to(device="cpu", dtype=torch.float64)
    if (
        values.ndim != 1
        or values.numel() < 2
        or not torch.isfinite(values).all()
        or not ((values >= 0) & (values <= 1)).all()
        or values[0] != 1
        or values[-1] != 0
    ):
        raise ValueError("Flow must be finite in [0,1], with endpoints 1 and 0.")
    blocks = []
    for value in values.tolist():
        blocks.append((value, 1))
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            right, nr = blocks.pop()
            left, nl = blocks.pop()
            blocks.append(((nl * left + nr * right) / (nl + nr), nl + nr))
    return torch.tensor(
        [value for value, count in blocks for _ in range(count)],
        dtype=torch.float64,
        device="cpu",
    )


def feedback_ladder(temperatures, smoothed_flow):
    """Invert the CDF of density sqrt(flow drop) / interval width.

    Equal flow drops give equal interval masses and preserve any input ladder.
    Flat flow intervals carry zero mass; no arbitrary density floor is imposed.
    """
    t = temperatures.detach().to(device="cpu", dtype=torch.float64)
    f = smoothed_flow.detach().to(device="cpu", dtype=torch.float64)
    if (
        t.ndim != 1
        or t.numel() < 2
        or f.shape != t.shape
        or not torch.isfinite(t).all()
        or not (t > 0).all()
        or not (t.diff() > 0).all()
        or not torch.isfinite(f).all()
        or not (f[:-1] >= f[1:]).all()
        or f[0] != 1
        or f[-1] != 0
    ):
        raise ValueError("Invalid temperatures or monotone flow for feedback.")
    mass = (f[:-1] - f[1:]).sqrt()
    mass /= mass.sum()
    cumulative = torch.cat((torch.zeros(1, dtype=torch.float64, device="cpu"), mass.cumsum(0)))
    cumulative[-1] = 1
    quantiles = torch.linspace(0, 1, t.numel(), dtype=torch.float64, device="cpu")[1:-1]
    # At a zero-density plateau take the leftmost CDF inverse.
    intervals = torch.searchsorted(cumulative, quantiles, right=False) - 1
    fraction = (quantiles - cumulative[intervals]) / mass[intervals]
    proposed = t.clone()
    proposed[1:-1] = t[intervals] + fraction * t.diff()[intervals]
    if not torch.isfinite(proposed).all() or not (proposed.diff() > 0).all():
        raise ValueError("Feedback produced nonfinite or indistinguishable temperatures.")
    return proposed


@dataclass(frozen=True)
class CalibrationResult:
    temperatures: torch.Tensor
    selection_policy: str
    selected_origin: str
    selected_round: int | None
    selected_proposal_round: int | None
    measured_rounds: list[int]
    fallback_reason: str | None
    status: str
    rounds: list[dict]
    work: dict
    search_wall_seconds: float


def _round_health(window):
    """Describe observed transport without imposing extra selection thresholds."""
    aggregate = window["aggregate"]
    counts = window["per_instance"]["labelled_count"].cpu()
    attempted = aggregate["swap_attempted"].cpu()
    accepted = aggregate["swap_accepted"].cpu()
    observed = attempted > 0
    zero_edges = torch.nonzero(observed & (accepted == 0)).flatten().tolist()
    unattempted = torch.nonzero(~observed).flatten().tolist()
    trips = int(aggregate["round_trip_count"])
    complete = int((counts > 0).all(dim=1).sum())
    flags = []
    if complete < counts.shape[0]:
        flags.append("incomplete_flow")
    if trips == 0:
        flags.append("zero_completed_trips")
    if zero_edges:
        flags.append("zero_observed_swaps")
    if unattempted:
        flags.append("unattempted_swap_edges")
    return {
        "flow_coverage_fraction": float((counts > 0).double().mean()),
        "instances_with_complete_flow": complete,
        "round_trip_count": trips,
        "zero_trip_instance_fraction": float(aggregate["zero_trip_instance_fraction"]),
        "min_swap_acceptance": float((accepted[observed].double() / attempted[observed]).min())
        if observed.any()
        else None,
        "zero_swap_edges": zero_edges,
        "unattempted_swap_edges": unattempted,
        "flags": flags,
    }


def calibrate_ladder(
    couplings,
    *,
    temperatures,
    config,
    seeds,
    recording,
    target_energy=None,
    planted_spins=None,
    progress_factory=None,
    on_round=None,
):
    """Measure configured candidates; callbacks stream round artifacts to the workflow.

    Round numbers are one-based. Every round starts from fresh random spins,
    measures its ladder, and attempts an update, including the final round.
    Selection can use the latest proposal or the best measured raw flow score.
    """
    if config.calibration_selection not in ("latest_proposal", "best_measured"):
        raise ValueError("calibration_selection must be latest_proposal or best_measured.")
    current = temperatures.detach().to(device="cpu", dtype=torch.float64, copy=True)
    best = current.clone()
    best_round, best_score = None, float("inf")
    proposal_round = None
    rows, work = [], {}
    elapsed = 0.0
    ideal = torch.linspace(1, 0, current.numel(), dtype=torch.float64, device="cpu")
    for index in range(config.calibration_rounds):
        progress = nullcontext(None) if progress_factory is None else progress_factory(index + 1)
        with progress as callback:
            if couplings.is_cuda:
                torch.cuda.synchronize(couplings.device)
            start = perf_counter()
            result = run_parallel_tempering(
                couplings,
                temperatures=current,
                num_steps=config.calibration_steps,
                seed=seeds[index],
                swap_interval=config.swap_interval,
                spin_order=config.spin_order,
                target_energy=target_energy,
                planted_spins=planted_spins,
                energy_tolerance=config.energy_tolerance,
                stop_fraction=None,
                initial_spins=None,
                recording=recording,
                progress_callback=callback,
                progress_interval_seconds=config.progress_interval_seconds,
            )
            if couplings.is_cuda:
                torch.cuda.synchronize(couplings.device)
            seconds = perf_counter() - start
        window = result.diagnostics["post_burn_in"]
        counts = window["per_instance"]["labelled_count"].cpu()
        raw = window["aggregate"]["mean_instance_flow"].cpu()
        complete = bool((counts > 0).all())
        smoothed, score, proposed = None, None, None
        update_status = "incomplete_flow"
        reason = "Some instance/temperature pairs have no labelled observations."
        if complete:
            # A valid score is always based on raw observations, never the fit.
            score = float((raw - ideal).square().mean().sqrt())
            smoothed = monotone_flow(raw)
            if score < best_score:
                best, best_round, best_score = current.clone(), index + 1, score
            reason = None
            try:
                proposed = feedback_ladder(current, smoothed)
                inverse = proposed.reciprocal().to(couplings.dtype)
                if not torch.isfinite(inverse).all() or not (inverse > 0).all():
                    raise ValueError("Proposed inverse temperatures are not representable.")
                update_status = "updated" if not torch.equal(proposed, current) else "unchanged"
            except ValueError as error:
                proposed = None
                update_status, reason = "invalid_proposal", str(error)
        row = {
            "round": index + 1,
            "temperatures": current.clone(),
            "raw_mean_flow": raw,
            "smoothed_mean_flow": smoothed,
            "flow_rms_error": score,
            "flow_coverage_fraction": float((counts > 0).double().mean()),
            "instances_with_complete_flow": int((counts > 0).all(dim=1).sum()),
            "health": _round_health(window),
            "update_status": update_status,
            "update_reason": reason,
            "proposed_temperatures": proposed,
            "search_wall_seconds": seconds,
            "executed_steps": result.executed_steps,
            "seed": seeds[index],
        }
        rows.append(row)
        elapsed += seconds
        for name, value in result.work.items():
            value = value.cpu() if isinstance(value, torch.Tensor) else value
            work[name] = work.get(name, 0) + value
        if on_round is not None:
            on_round(row, result)
        if proposed is not None:
            current = proposed
            proposal_round = index + 1
        # Only compact CPU feedback survives this round; spins are discarded.
        del result, window
    selected_round = selected_proposal_round = fallback_reason = None
    if config.calibration_selection == "latest_proposal":
        selected = current
        selected_proposal_round = proposal_round
        origin = "proposal" if proposal_round is not None else "initial"
        if proposal_round != config.calibration_rounds:
            fallback_reason = f"Final round: {rows[-1]['update_status']}; retained " + (
                f"proposal after round {proposal_round}." if proposal_round else "initial ladder."
            )
    else:
        selected, selected_round = best, best_round
        origin = "measured" if best_round is not None else "initial"
        if best_round is None:
            fallback_reason = "No round had complete flow; retained initial ladder."
    measured_rounds = [row["round"] for row in rows if torch.equal(row["temperatures"], selected)]
    status = (
        "inconclusive"
        if best_round is None
        else "initial_ladder_selected"
        if torch.equal(selected, temperatures.cpu().double())
        else "adapted_ladder_selected"
    )
    return CalibrationResult(
        temperatures=selected,
        selection_policy=config.calibration_selection,
        selected_origin=origin,
        selected_round=selected_round,
        selected_proposal_round=selected_proposal_round,
        measured_rounds=measured_rounds,
        fallback_reason=fallback_reason,
        status=status,
        rounds=rows,
        work=work,
        search_wall_seconds=elapsed,
    )
