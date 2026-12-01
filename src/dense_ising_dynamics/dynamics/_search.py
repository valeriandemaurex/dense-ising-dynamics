"""Every-step discrete-energy search with optional sampled histories."""

import math
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from numbers import Real
from time import perf_counter

import torch

from .._precision import _full_precision
from ._energy import quadratic_energy as _discrete_energy
from ._flips import FlipRecording, _FlipRecorder
from ._integrators import AdaptiveEuler, ForwardEuler
from ._model import BaselineSpinMemory, _integer, _seed, _validate_couplings
from ._occupancy import _OccupancyRecorder
from ._recording import Recording, TraceHistory, _Recorder
from ._thresholds import best_threshold, pooled_threshold, required_count


@dataclass(frozen=True)
class SearchProgress:
    """Completed work at a host inspection boundary; contains no state tensors.

    observed_solved counts the union across configurations in pooled mode, or
    the largest count within one configuration in best-single mode (not a
    selected winner). These counts do not establish an ODE-time statistic.
    """

    step: int
    num_steps: int
    total_instances: int
    status: str
    observed_solved: int | None = None
    required_solved: int | None = None
    ode_pending: bool = False


@dataclass(frozen=True)
class SearchResult:
    """Compact device-resident records [configuration, instance].

    Target search has first_hit_step/energy/gap, optional first_hit_time and
    checked_time, and optional planted_match (-1 unknown, 0 no, 1 yes up to Z2).
    Search without a target has best_energy and best_step unless energy is disabled;
    target search can opt into them.
    Optional best_spins are int8 [configuration, instance, spin].
    best_time and checked_time are present when a clock is enabled. Missing hit
    steps/times are -1 and missing hit energies/gaps are NaN. No final states are retained.
    executed_steps is the actual loop endpoint, not a solution-time statistic.
    """

    executed_steps: int
    stop_reason: str
    first_hit_step: torch.Tensor | None = None
    first_hit_energy: torch.Tensor | None = None
    first_hit_gap: torch.Tensor | None = None
    first_hit_time: torch.Tensor | None = None
    checked_time: torch.Tensor | None = None
    planted_match: torch.Tensor | None = None
    best_energy: torch.Tensor | None = None
    best_step: torch.Tensor | None = None
    best_time: torch.Tensor | None = None
    history: TraceHistory | None = None
    instance_steps: torch.Tensor | None = None
    retirement_step: torch.Tensor | None = None
    best_spins: torch.Tensor | None = None
    ground_state_occupancy: dict | None = None


def search(
    couplings: torch.Tensor,
    *,
    model: BaselineSpinMemory,
    integrator: ForwardEuler | AdaptiveEuler,
    num_steps: int,
    seed: int,
    target_energy: torch.Tensor | None = None,
    planted_spins: torch.Tensor | None = None,
    energy_tolerance: float = 1e-7,
    stop_fraction: float | None = 0.5,
    evaluation_mode: str = "pooled_any_member",
    time_metric: str = "integration_steps",
    stop_check_interval: int = 10,
    retirement_interval: int | None = None,
    initial_state: Mapping[str, torch.Tensor] | None = None,
    progress_callback: Callable[[SearchProgress], None] | None = None,
    progress_interval_seconds: float = 1.0,
    recording: Recording | None = None,
    accumulate_time: bool = False,
    track_best: bool = False,
    record_best_spins: bool = False,
    compute_energy: bool = True,
    stop_when_all_solved: bool = False,
    flip_recording: FlipRecording | None = None,
    ground_state_occupancy: bool = False,
) -> SearchResult:
    """Search every computed state, using the existing model and Euler steppers.

    Supply float64 target_energy [B] on the coupling device for strict
    E < target_energy + energy_tolerance first-hit search. Optional integer
    planted_spins [B,N] checks target recovery up to global reversal. Without a
    target, run the complete budget and, by default, return per-trajectory best energies.
    With a target, stop_fraction=None disables early stopping while retaining
    first-hit measurements. Target-only settings are inactive without a target.
    retirement_interval periodically removes instances solved by every configuration
    at regular stopping polls. None disables retirement. Original-sized records
    preserve IDs; instance_steps and retirement_step are [B] actual work endpoints
    and removal steps (-1 if not removed). Recording requires retirement disabled.
    A clock is enabled by a target with time_metric="ode_time", accumulate_time,
    or recording. track_best also retains best energies during target search.
    record_best_spins retains the first discrete state at each recorded minimum;
    it requires best-energy tracking and adds no trajectory history.
    Recording samples initialization, interval multiples, and the actual final
    step. Energy-event detection is always every step, including between snapshots.

    Energy arithmetic uses one shared float64 coupling cache prepared before
    stepping (aliasing float64 input); evolution keeps the coupling precision. Zero
    spins map to +1 before conversion. Detection includes initialization and every
    completed step. Host stopping polls include step zero, interval multiples,
    and the final budget step, without coarsening first-hit records. Adaptive ODE
    statistics require coverage of slower clocks before stopping.

    Numerical failure flags are latched on device before spin projection and
    clipping; memory scans are omitted only when preparation bounds its
    arithmetic against overflow. Invalid updates cannot create solutions. Target runs
    inspect them at stopping polls, including with stop_fraction=None. Runs
    without a target inspect them at the end and,
    when progress is enabled, at throttled reporting points. The optional
    callback receives an initial/final status and wall-time-throttled updates;
    target updates occur only at existing stopping polls. Reporting does not
    coarsen energy detection or add an ODE clock. With no callback, it adds no
    reporting reductions, wall-clock reads, or synchronization.
    Without recording there is no per-step tensor-to-Python conversion or history.
    CPU trajectory recording transfers selected data only at snapshots. The search
    owns no files; a streaming flip sink may write output. Matching settings are needed for
    reproducibility; cross-device/version/batch-shape equality is not promised.

    ground_state_occupancy retains CPU occupancy totals and an exact unordered
    successful-state catalogue, without trajectories. It requires one configuration,
    planted spins, target energy, full-budget execution and no retirement. Intervals
    use their starting classification; final endpoint visits have zero duration.
    Exceptional states are transferred in bounded blocks of 128 intervals.

    compute_energy=False is available only without a target, track_best, or
    energy histories. It skips all energy work and the float64 coupling cache.
    flip_recording streams one configuration's every-step flips with an ODE
    clock, supports retirement, and ends each target trajectory at its first hit.
    stop_when_all_solved ends target runs at the first poll with all trajectories
    solved, including budget mode. These opt-ins do not affect existing callers.
    """
    if not isinstance(ground_state_occupancy, bool):
        raise TypeError("ground_state_occupancy must be boolean.")
    if ground_state_occupancy and (
        target_energy is None
        or planted_spins is None
        or stop_fraction is not None
        or stop_when_all_solved
        or retirement_interval is not None
    ):
        raise ValueError(
            "Occupancy requires target energy, planted spins, full budget, no retirement."
        )
    _validate_couplings(couplings)
    _integer("num_steps", num_steps, 0)
    if num_steps > 2**53 - 1:
        raise ValueError("num_steps exceeds exact float64 threshold-index representation.")
    _seed(seed)
    if retirement_interval is not None:
        _integer("retirement_interval", retirement_interval, 1)
        if recording is not None:
            raise ValueError("Retirement cannot be combined with trajectory recording.")
    if recording is not None and not isinstance(recording, Recording):
        raise TypeError("recording must be Recording or None.")
    if not isinstance(accumulate_time, bool) or not isinstance(track_best, bool):
        raise TypeError("accumulate_time and track_best must be booleans.")
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("progress_callback must be callable or None.")
    if (
        isinstance(progress_interval_seconds, bool)
        or not isinstance(progress_interval_seconds, Real)
        or not math.isfinite(progress_interval_seconds)
        or progress_interval_seconds <= 0
    ):
        raise ValueError("progress_interval_seconds must be finite and positive.")
    if not isinstance(model, BaselineSpinMemory):
        raise TypeError("model must be BaselineSpinMemory.")
    if not isinstance(integrator, (ForwardEuler, AdaptiveEuler)):
        raise TypeError("Use ForwardEuler or AdaptiveEuler.")
    if evaluation_mode not in ("pooled_any_member", "best_single_config"):
        raise ValueError("Unknown evaluation_mode.")
    if not isinstance(record_best_spins, bool):
        raise TypeError("record_best_spins must be boolean.")
    if record_best_spins and (not compute_energy or (target_energy is not None and not track_best)):
        raise ValueError("record_best_spins requires best-energy tracking.")
    target_run = target_energy is not None
    target_stopping = target_run and stop_fraction is not None
    if not isinstance(compute_energy, bool) or not isinstance(stop_when_all_solved, bool):
        raise TypeError("compute_energy and stop_when_all_solved must be booleans.")
    if not compute_energy and (
        target_run
        or track_best
        or (recording is not None and (recording.continuous_energy or recording.discrete_energy))
    ):
        raise ValueError("compute_energy=False cannot be combined with energy measurements.")
    if stop_when_all_solved and not target_run:
        raise ValueError("stop_when_all_solved requires target_energy.")
    if flip_recording is not None and not isinstance(flip_recording, FlipRecording):
        raise TypeError("flip_recording must be FlipRecording or None.")
    if not target_run and planted_spins is not None:
        raise ValueError("planted_spins requires target_energy.")
    if target_run:
        _integer("stop_check_interval", stop_check_interval, 1)
        for name, value in (
            ("energy_tolerance", energy_tolerance),
            ("stop_fraction", stop_fraction),
        ):
            if name == "stop_fraction" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite real number.")
        if energy_tolerance <= 0 or (stop_fraction is not None and not 0 < stop_fraction <= 1):
            raise ValueError("Require energy_tolerance > 0 and stop_fraction in (0,1] or None.")
        if time_metric not in ("integration_steps", "ode_time"):
            raise ValueError("Unknown time_metric.")
        if (
            not isinstance(target_energy, torch.Tensor)
            or target_energy.shape != couplings.shape[:1]
            or target_energy.device != couplings.device
            or target_energy.dtype != torch.float64
            or target_energy.layout != torch.strided
            or not torch.isfinite(target_energy).all().item()
        ):
            raise ValueError("target_energy must be finite float64 [B] on the coupling device.")
        if planted_spins is not None and (
            not isinstance(planted_spins, torch.Tensor)
            or planted_spins.shape != couplings.shape[:2]
            or planted_spins.device != couplings.device
            or planted_spins.layout != torch.strided
            or planted_spins.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64)
            or not ((planted_spins == 1) | (planted_spins == -1)).all().item()
        ):
            raise ValueError("planted_spins must be integer +/-1 [B,N] on the coupling device.")
    with _full_precision(couplings.device), ExitStack() as stack:
        dynamics = model._bind(couplings)
        stepper = integrator._bind(couplings, couplings.shape[-1])
        state = dynamics.initialize(seed, initial_state)
        if dynamics.prepare_euler(stepper.max_step):
            stepper.unchecked_variables = ("memories",)
        shape = state["spins"].shape[:2]
        if ground_state_occupancy and shape[0] != 1:
            raise ValueError("Occupancy requires a single configuration.")
        occupancy = _OccupancyRecorder(planted_spins) if ground_state_occupancy else None
        energy_couplings = couplings.to(dtype=torch.float64) if compute_energy else None
        ids = torch.arange(shape[1], device=couplings.device)
        retiring = target_run and retirement_interval is not None
        next_retirement = retirement_interval
        instance_steps = torch.zeros(shape[1], dtype=torch.int64, device=couplings.device)
        retirement_step = torch.full_like(instance_steps, -1)

        def get(tensor):
            return tensor if ids.numel() == shape[1] else tensor.index_select(1, ids)

        def put(tensor, value):
            if ids.numel() == shape[1]:
                tensor.copy_(value)
            else:
                tensor.index_copy_(1, ids, value)

        def filled(value, dtype=torch.float64):
            return torch.full(shape, value, dtype=dtype, device=couplings.device)

        ode_metric = target_run and time_metric == "ode_time"
        ode_stopping = target_stopping and ode_metric
        clock = (
            filled(0)
            if (
                ode_metric
                or accumulate_time
                or recording is not None
                or flip_recording is not None
                or ground_state_occupancy
            )
            else None
        )
        flips = (
            None
            if flip_recording is None
            else stack.enter_context(_FlipRecorder(flip_recording, state["spins"], num_steps))
        )
        recorder = (
            None
            if recording is None
            else _Recorder(
                recording, couplings, state, num_steps, energy_couplings=energy_couplings
            )
        )
        failed = torch.zeros((), device=couplings.device, dtype=torch.bool)
        stepper.failed = failed
        if target_run:
            reference = target_energy.detach().clone()
            target = None if planted_spins is None else planted_spins.detach().clone()
            hit_step, hit_energy, hit_gap = (
                filled(-1, torch.int64),
                filled(torch.nan),
                filled(torch.nan),
            )
            hit_time = None if clock is None else filled(-1)
            match = None if target is None else filled(-1, torch.int8)
        keep_best = compute_energy and (not target_run or track_best)
        best_energy = best_step = best_time = best_spins = None
        if keep_best:
            best_energy, best_step = filled(torch.inf), filled(-1, torch.int64)
            best_time = None if clock is None else filled(-1)
            if record_best_spins:
                best_spins = torch.zeros(
                    (*shape, couplings.shape[-1]), dtype=torch.int8, device=couplings.device
                )

        def inspect_state(step):
            nonlocal failed
            # Initial states are validated, and the stepper checks spin rates
            # and updates before clipping. Clipping cannot introduce nonfinite
            # values, so another spin scan here would be redundant.
            # A latched failure invalidates even a subsequently finite state.
            # Form signs before promotion, preserving tiny float64 negative spins.
            signs = (
                (state["spins"] >= 0).to(torch.int8).mul_(2).sub_(1)
                if compute_energy or flips is not None
                else None
            )
            energy = _discrete_energy(energy_couplings, signs) if compute_energy else None
            if compute_energy:
                valid = ~failed & torch.isfinite(energy)
                failed |= (~valid).any()
            if target_run:
                gap = energy - reference
                new = valid & (get(hit_step) < 0) & (gap < energy_tolerance)
                put(hit_step, torch.where(new, step, get(hit_step)))
                put(hit_energy, torch.where(new, energy, get(hit_energy)))
                put(hit_gap, torch.where(new, gap, get(hit_gap)))
                if clock is not None:
                    put(hit_time, torch.where(new, get(clock), get(hit_time)))
                if match is not None:
                    recovered = (signs == target).all(dim=-1) | (signs == -target).all(dim=-1)
                    put(match, torch.where(new, recovered.to(torch.int8), get(match)))
            if occupancy is not None:
                occupancy.observe(signs, valid & (gap < energy_tolerance))
            if keep_best:
                improved = valid & (energy < get(best_energy))
                put(best_energy, torch.where(improved, energy, get(best_energy)))
                put(best_step, torch.where(improved, step, get(best_step)))
                if best_spins is not None:
                    put(best_spins, torch.where(improved[..., None], signs, get(best_spins)))
                if clock is not None:
                    put(best_time, torch.where(improved, get(clock), get(best_time)))
            if flips is not None:
                flips.observe(
                    step,
                    signs,
                    clock,
                    ids,
                    hit_step if target_run else None,
                    hit_time if target_run else None,
                    failed,
                )
            return energy

        last_report = None
        required = (
            required_count(shape[1], stop_fraction)
            if target_stopping and progress_callback is not None
            else None
        )

        def poll(step, *, final=False):
            nonlocal last_report
            if target_stopping:
                hits = hit_time if ode_stopping else hit_step
                coverage = clock if ode_stopping else None
                threshold = (
                    pooled_threshold(hits, stop_fraction, coverage)
                    if evaluation_mode == "pooled_any_member"
                    else best_threshold(hits, stop_fraction, coverage)[0]
                )
                status = failed.to(torch.int8) * 2 + threshold.resolved.to(torch.int8)
            else:
                status = failed.to(torch.int8) * 2
                if stop_when_all_solved:
                    status += (hit_step >= 0).all().to(torch.int8)
            value = status.item()
            if progress_callback is not None and (
                last_report is None
                or final
                or value != 0
                or perf_counter() - last_report >= progress_interval_seconds
            ):
                observed = None
                if target_run:
                    solved = hit_step >= 0
                    if shape[0] == 1:
                        count = solved[0].sum()
                    elif evaluation_mode == "pooled_any_member":
                        count = solved.any(dim=0).sum()
                    else:
                        count = solved.sum(dim=1).max()
                    observed = int(count.item())
                progress_callback(
                    SearchProgress(
                        step=step,
                        num_steps=num_steps,
                        total_instances=shape[1],
                        status=(
                            "numerical_failure"
                            if value >= 2
                            else (
                                "target_established" if target_stopping else "all_instances_solved"
                            )
                            if value == 1
                            else "budget_exhausted"
                            if final
                            else "running"
                        ),
                        observed_solved=observed,
                        required_solved=required,
                        ode_pending=(ode_stopping and value == 0 and observed >= required),
                    )
                )
                last_report = perf_counter()
            if value >= 2:
                raise FloatingPointError(
                    "Nonfinite search derivative/state/energy or invalid ODE clock detected."
                )
            return value == 1

        def capture(step, energy):
            cached = energy if recording.energy_dtype == torch.float64 else None
            recorder.capture(state, clock, step, discrete_energy=cached)

        def compact(step):
            nonlocal ids, state, energy_couplings, reference, target, next_retirement
            next_retirement = (step // retirement_interval + 1) * retirement_interval
            keep_mask = ~(get(hit_step) >= 0).all(dim=0)
            keep = keep_mask.nonzero().flatten()
            if keep.numel() == ids.numel():
                return False
            removed = ids[~keep_mask]
            instance_steps[removed] = step
            retirement_step[removed] = step
            if not keep.numel():
                return True
            aliased = energy_couplings is dynamics.couplings
            dynamics.select_instances(keep)
            energy_couplings = (
                dynamics.couplings if aliased else energy_couplings.index_select(0, keep)
            )
            state = {name: value.index_select(1, keep) for name, value in state.items()}
            reference = reference.index_select(0, keep)
            if target is not None:
                target = target.index_select(0, keep)
            ids = ids[keep]
            return False

        energy = inspect_state(0)
        if recorder is not None:
            capture(0, energy)
        done = (
            poll(0, final=num_steps == 0)
            if target_run or num_steps == 0 or progress_callback is not None
            else False
        )
        step = 0
        exhausted_active = False
        if not done:
            for step in range(1, num_steps + 1):
                dt = stepper.advance(dynamics, state)
                if occupancy is not None:
                    occupancy.advance(dt)
                if recorder is not None:
                    recorder.observe_step(dt)
                failed |= (~torch.isfinite(dt) | (dt <= 0)).any()
                if clock is not None:
                    updated = get(clock) + dt.to(torch.float64)
                    failed |= (~torch.isfinite(updated) | (updated <= get(clock))).any()
                    put(clock, updated)
                energy = inspect_state(step)
                if recorder is not None and step % recording.interval == 0:
                    capture(step, energy)
                if target_run and (step % stop_check_interval == 0 or step == num_steps):
                    done = poll(step, final=step == num_steps)
                    if done:
                        break
                    if retiring and step >= next_retirement and step < num_steps:
                        exhausted_active = compact(step)
                        if exhausted_active:
                            break
                elif (
                    not target_run
                    and progress_callback is not None
                    and step < num_steps
                    and perf_counter() - last_report >= progress_interval_seconds
                ):
                    poll(step)
        if recorder is not None and recorder.last_step != step:
            capture(step, energy)
        if not exhausted_active:
            instance_steps[ids] = step
        if flips is not None:
            flips.finish(
                step,
                clock,
                hit_step if target_run else None,
                hit_time if target_run else None,
                failed,
            )
        common = {
            "ground_state_occupancy": None if occupancy is None else occupancy.finish(),
            "instance_steps": instance_steps,
            "retirement_step": retirement_step,
            "checked_time": clock,
            "best_energy": best_energy,
            "best_step": best_step,
            "best_time": best_time,
            "best_spins": best_spins,
            "history": None if recorder is None else recorder.history,
        }
        if not target_run:
            if num_steps > 0:
                poll(step, final=True)
            return SearchResult(step, "budget_exhausted", **common)
        return SearchResult(
            step,
            ("target_established" if target_stopping else "all_instances_solved")
            if done
            else "all_instances_solved"
            if exhausted_active
            else "budget_exhausted",
            first_hit_step=hit_step,
            first_hit_energy=hit_energy,
            first_hit_gap=hit_gap,
            first_hit_time=hit_time,
            planted_match=match,
            **common,
        )
