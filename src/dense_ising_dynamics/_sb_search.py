"""Shared CAC/dSB restart scheduling and first-passage bookkeeping."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from numbers import Real
from time import perf_counter

import torch

from ._precision import _full_precision
from .dynamics import SearchProgress, SearchResult
from .dynamics._energy import quadratic_energy
from .dynamics._model import _integer, _seed, _validate_couplings
from .dynamics._thresholds import required_count


@dataclass(frozen=True)
class AnnealResult(SearchResult):
    restart_counts: torch.Tensor | None = None
    first_hit_attempt: torch.Tensor | None = None
    trajectory_updates: torch.Tensor | None = None
    remaining_instances: int = 0
    valid_configurations: torch.Tensor | None = None
    failure_step: torch.Tensor | None = None
    failure_reason: torch.Tensor | None = None


def finite(name, value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite and real.")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive.")


class _RestartSchedule:
    """One RNG per distinct interval; starts depend on attempt ordinal, not neighbors."""

    def __init__(self, intervals, rng, budget, reference, initialize, names):
        self.initialize, self.names = initialize, names
        self.lengths = torch.tensor(
            [max(1, budget) if v is None else v for v in intervals],
            device=reference.device,
            dtype=torch.int64,
        )[:, None, None]
        self.dtype = reference.dtype
        self.denominator = (self.lengths - 1).clamp_min(1).to(self.dtype)
        groups = {}
        for i, interval in enumerate(intervals):
            if interval is not None and interval < budget:
                groups.setdefault(interval, []).append(i)
        self.groups = []
        rng_state = rng.get_state() if groups else None
        for interval, members in groups.items():
            generator = torch.Generator(device=reference.device).set_state(rng_state)
            indices = torch.tensor(members, dtype=torch.int64, device=reference.device)
            self.groups.append((interval, indices, generator))
        self.next_step = min(groups, default=budget)
        self.budget = budget

    def pump(self, step):
        return (step % self.lengths).to(self.dtype) / self.denominator

    def draw(self, step, state, ids, batch_size, n, reference):
        initial = type(state)(*(torch.zeros_like(getattr(state, name)) for name in self.names))
        due = torch.zeros(
            getattr(state, self.names[0]).shape[0], dtype=torch.bool, device=reference.device
        )
        for interval, indices, rng in self.groups:
            if step % interval == 0:
                values = self.initialize(rng, batch_size, n, reference)
                for name in self.names:
                    selected = getattr(values, name)[ids]
                    getattr(initial, name).index_copy_(
                        0, indices, selected[None].expand(indices.numel(), -1, -1)
                    )
                due.index_fill_(0, indices, True)
        self.next_step = min((step // interval + 1) * interval for interval, _, _ in self.groups)
        self.next_step = min(self.next_step, self.budget)
        return initial, due[:, None]


@torch.no_grad()
def run_search(
    couplings,
    *,
    solver,
    model=None,
    num_steps,
    seed,
    dt=0.75,
    restart_interval=1000,
    target_energy=None,
    planted_spins=None,
    energy_tolerance=1e-7,
    stop_fraction=1.0,
    evaluation_mode="pooled_any_member",
    time_metric="ode_time",
    stop_check_interval=10,
    finish_attempt=False,
    retirement_interval: int | None = None,
    recording=None,
    initial_state=None,
    initialize=None,
    progress_callback=None,
    progress_interval_seconds=1.0,
    failure_policy="raise",
):
    """Search with complete anneals, fresh starts, and cumulative measurements.

    A restart interval also defines the anneal schedule. None anneals across the
    whole budget; a final partial attempt keeps its configured schedule.
    Scalar or per-configuration intervals support either fraction-selection mode.
    Recording and finish_attempt require a scalar interval. Studies retain solved
    trajectories; optional retirement freezes solved pairs at their own boundaries.
    Numerical failures raise, or disqualify a whole candidate during tuning.
    """
    _validate_couplings(couplings)
    if failure_policy not in ("raise", "disqualify"):
        raise ValueError("Unknown failure_policy.")
    disqualify = failure_policy == "disqualify"
    _integer("num_steps", num_steps, 0)
    _seed(seed)
    finite("dt", dt, positive=True)
    if num_steps > 2**53 - 1 or not math.isfinite(num_steps * dt):
        raise ValueError("Budget or accumulated time is not representable.")
    vector_restarts = isinstance(restart_interval, Sequence) and not isinstance(
        restart_interval, (str, bytes)
    )
    if vector_restarts:
        restart_interval = tuple(restart_interval)
        for interval in restart_interval:
            if interval is not None:
                _integer("restart_interval entry", interval, 1)
                if interval > 2**53 - 1:
                    raise ValueError("Restart interval exceeds exact event indexing.")
        if finish_attempt or recording is not None:
            raise ValueError("Restart sequences require finish_attempt=False, and recording=None.")
    elif restart_interval is not None:
        _integer("restart_interval", restart_interval, 1)
        if restart_interval > 2**53 - 1:
            raise ValueError("Restart interval exceeds exact event indexing.")
    _integer("stop_check_interval", stop_check_interval, 1)
    finite("progress_interval_seconds", progress_interval_seconds, positive=True)
    if time_metric not in ("integration_steps", "ode_time"):
        raise ValueError("Unknown time_metric.")
    if evaluation_mode not in ("pooled_any_member", "best_single_config"):
        raise ValueError("Unknown evaluation_mode.")
    if not isinstance(finish_attempt, bool):
        raise TypeError("finish_attempt must be boolean.")
    if retirement_interval is not None:
        _integer("retirement_interval", retirement_interval, 1)
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("progress_callback must be callable.")
    if recording is not None and not isinstance(recording, solver.Recording):
        raise TypeError("recording must be the solver Recording or None.")
    b, n = couplings.shape[:2]
    target_run = target_energy is not None
    retiring = target_run and retirement_interval is not None
    if target_run:
        finite("energy_tolerance", energy_tolerance, positive=True)
        if stop_fraction is not None:
            finite("stop_fraction", stop_fraction, positive=True)
            if stop_fraction > 1:
                raise ValueError("stop_fraction must be at most one.")
        if (
            not isinstance(target_energy, torch.Tensor)
            or target_energy.shape != (b,)
            or target_energy.dtype != torch.float64
            or target_energy.device != couplings.device
            or target_energy.layout != torch.strided
            or not torch.isfinite(target_energy).all()
        ):
            raise ValueError("target_energy must be finite float64 [B] on the coupling device.")
    if planted_spins is not None and (
        not target_run
        or not isinstance(planted_spins, torch.Tensor)
        or planted_spins.shape != (b, n)
        or planted_spins.device != couplings.device
        or planted_spins.layout != torch.strided
        or planted_spins.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64)
        or not ((planted_spins == 1) | (planted_spins == -1)).all()
    ):
        raise ValueError("planted_spins requires a target and integer +/-1 [B,N].")
    model = solver.MODEL() if model is None else model
    if not isinstance(model, solver.MODEL):
        raise TypeError(f"model must be {solver.METHOD_NAME}.")
    with _full_precision(couplings.device):
        dynamics = model.bind(couplings)
        if (
            not math.isfinite(float(torch.tensor(dt, dtype=couplings.dtype, device="cpu")))
            or float(torch.tensor(dt, dtype=couplings.dtype, device="cpu")) == 0
        ):
            raise ValueError("dt must be positive and representable in the working precision.")
        c = dynamics.count
        if vector_restarts and len(restart_interval) != c:
            raise ValueError("restart_interval must have one entry per configuration.")
        if c * b * num_steps > 2**63 - 1:
            raise ValueError("Work counters exceed int64.")
        device = couplings.device
        ids = torch.arange(b, device=device)
        energy_j = couplings.to(torch.float64)
        active_target, active_plant = target_energy, planted_spins
        rng = torch.Generator(device=device).manual_seed(seed)
        initializer = solver._initial_state if initialize is None else initialize
        initial = initializer(rng, b, n, couplings)
        names = tuple(f.name for f in fields(solver.State))
        state = solver.State(
            *(getattr(initial, name)[None].expand(c, -1, -1).clone() for name in names)
        )
        intervals = restart_interval if vector_restarts else (restart_interval,) * c
        schedule = _RestartSchedule(intervals, rng, num_steps, couplings, initializer, names)
        if initial_state is not None:
            if not isinstance(initial_state, solver.State):
                raise TypeError("initial_state must be State.")
            for name in names:
                value = getattr(initial_state, name)
                if (
                    not isinstance(value, torch.Tensor)
                    or value.layout != torch.strided
                    or value.shape != (c, b, n)
                    or value.device != device
                    or value.dtype != couplings.dtype
                    or not torch.isfinite(value).all()
                ):
                    raise ValueError(
                        "Initial state must contain finite [C,B,N] tensors matching J."
                    )
            solver._validate_initial(initial_state)
            state = solver.State(*(getattr(initial_state, name).clone() for name in names))
        recorder = None if recording is None else solver.Recorder(recording, couplings, c)
        # Retain only shared active coupling storage inside the search.
        del couplings
        shape = (c, b)

        def filled(value, dtype=torch.float64):
            return torch.full(shape, value, dtype=dtype, device=device)

        best_energy, best_step = filled(torch.inf), filled(-1, torch.int64)
        hit_step = filled(-1, torch.int64) if target_run else None
        hit_energy = filled(torch.nan) if target_run else None
        hit_gap = filled(torch.nan) if target_run else None
        hit_attempt = filled(-1, torch.int64) if target_run else None
        match = filled(-1, torch.int8) if planted_spins is not None else None
        restarts = filled(0, torch.int64)
        work = filled(0, torch.int64)
        evolving = torch.ones(shape, dtype=torch.bool, device=device)
        failed = torch.zeros((), dtype=torch.bool, device=device)
        valid_configs = torch.ones(c, dtype=torch.bool, device=device)
        failure_step = filled(-1, torch.int64) if disqualify else None
        failure_reason = filled(0, torch.int8) if disqualify else None
        terminal_reason = "target_established"
        attempt, step = 0, 0
        required = (
            required_count(b, stop_fraction) if target_run and stop_fraction is not None else None
        )
        last_report = None

        def get(tensor):
            return tensor if ids.numel() == b else tensor.index_select(1, ids)

        def put(tensor, values):
            if ids.numel() == b:
                tensor.copy_(values)
            else:
                tensor.index_copy_(1, ids, values)

        def disqualify_failures(codes):
            nonlocal evolving
            affected = (codes != 0) & evolving & valid_configs[:, None]
            first = affected & (get(failure_step) < 0)
            put(failure_step, torch.where(first, step, get(failure_step)))
            put(failure_reason, torch.where(first, codes, get(failure_reason)))
            valid_configs.logical_and_(~affected.any(1))
            evolving = evolving & valid_configs[:, None]

        def inspect(*, initializing=False):
            nonlocal failed
            if initializing and hasattr(solver, "_initial_failure_codes"):
                codes = solver._initial_failure_codes(state)
                if disqualify:
                    disqualify_failures(codes)
                else:
                    failed |= (codes != 0).any()
            signs = (getattr(state, names[0]) >= 0).to(torch.int8).mul_(2).sub_(1)
            energy = quadratic_energy(energy_j, signs)
            if disqualify:
                disqualify_failures((~torch.isfinite(energy)).to(torch.int8) * 8)
                valid = torch.isfinite(energy) & valid_configs[:, None]
            else:
                valid = torch.isfinite(energy) & ~failed
                failed |= (~valid).any()
            previous_best = get(best_energy)
            improved = valid & (energy < previous_best)
            put(best_energy, torch.where(improved, energy, previous_best))
            put(best_step, torch.where(improved, step, get(best_step)))
            if target_run:
                gap = energy - active_target
                old = get(hit_step)
                new = valid & (old < 0) & (gap < energy_tolerance)
                put(hit_step, torch.where(new, step, old))
                put(hit_energy, torch.where(new, energy, get(hit_energy)))
                put(hit_gap, torch.where(new, gap, get(hit_gap)))
                attempts = get(restarts)
                put(hit_attempt, torch.where(new, attempts, get(hit_attempt)))
                if match is not None:
                    recovered = (signs == active_plant).all(-1) | (signs == -active_plant).all(-1)
                    put(match, torch.where(new, recovered.to(torch.int8), get(match)))
            return energy

        def poll(*, final=False):
            nonlocal last_report, terminal_reason
            solved = None if hit_step is None else hit_step >= 0
            if disqualify and solved is not None:
                solved = solved & valid_configs[:, None]
            count = (
                None
                if solved is None
                else (
                    solved.any(0).sum()
                    if evaluation_mode == "pooled_any_member"
                    else solved.sum(1).max()
                )
            )
            done = torch.zeros_like(failed) if required is None else count >= required
            status_tensor = failed.to(torch.int8) * 2 + done.to(torch.int8)
            if disqualify:
                status_tensor = status_tensor + (~valid_configs.any()).to(torch.int8) * 4
            status = int(status_tensor.item())
            terminal_reason = "all_configurations_failed" if status & 4 else "target_established"
            if progress_callback is not None and (
                last_report is None
                or final
                or status
                or perf_counter() - last_report >= progress_interval_seconds
            ):
                progress_callback(
                    SearchProgress(
                        step,
                        num_steps,
                        b,
                        "numerical_failure"
                        if status & 2
                        else terminal_reason
                        if status
                        else "budget_exhausted"
                        if final
                        else "running",
                        None if count is None else int(count),
                        required,
                    )
                )
                last_report = perf_counter()
            if status & 2:
                raise FloatingPointError(
                    getattr(
                        solver,
                        "FAILURE_MESSAGE",
                        f"Nonfinite {solver.METHOD_NAME} state or energy.",
                    )
                )
            return bool(status)

        def capture(*, reset=False):
            if recorder is not None:
                extras = (
                    {"pump": schedule.pump(0 if reset or step == 0 else step - 1)}
                    if getattr(solver, "RECORD_PUMP", True)
                    else {}
                )
                recorder.capture(
                    state,
                    ids,
                    energy,
                    best_energy,
                    step,
                    dt,
                    attempt,
                    **extras,
                    reset=reset,
                    evolving=evolving,
                )

        def compact(keep):
            nonlocal energy_j, state, ids, active_target, active_plant, evolving
            if keep.numel() == ids.numel():
                return
            aliased = energy_j is dynamics.couplings
            dynamics.select_instances(keep)
            energy_j = dynamics.couplings if aliased else energy_j.index_select(0, keep)
            state = solver.State(*(getattr(state, name)[:, keep] for name in names))
            ids = ids[keep]
            if active_target is not None:
                active_target = active_target.index_select(0, keep)
            if active_plant is not None:
                active_plant = active_plant.index_select(0, keep)
            evolving = evolving[:, keep]

        energy = inspect(initializing=True)
        capture()
        pending = poll(final=num_steps == 0)
        done = pending and (not finish_attempt or num_steps == 0)
        reason = terminal_reason if done else "budget_exhausted"
        next_retirement = retirement_interval
        while step < num_steps and not done:
            state, invalid = solver._advance(
                dynamics, state, dt, schedule, step, evolving, disqualify
            )
            step += 1
            put(work, get(work) + evolving.to(torch.int64))
            if disqualify:
                disqualify_failures(invalid)
            else:
                failed |= invalid
            energy = inspect()
            boundary = step == schedule.next_step or step == num_steps
            if recorder is not None and (step % recording.interval == 0 or boundary):
                capture()
            if boundary or step % stop_check_interval == 0:
                # First hits stay latched, but a candidate can lose validity
                # while finish_attempt waits for its boundary. Recheck the
                # current valid candidates instead of retaining an old stop.
                pending = poll(final=step == num_steps)
                if pending and (not finish_attempt or boundary):
                    reason, done = terminal_reason, True
                    break
            if step == schedule.next_step and step < num_steps:
                initial, due = schedule.draw(step, state, ids, b, n, dynamics.couplings)
                if retiring:
                    evolving = evolving & (~due | (get(hit_step) < 0))
                resetting = due & evolving
                mask = resetting[..., None]
                state = solver.State(
                    *(
                        torch.where(mask, getattr(initial, name), getattr(state, name))
                        for name in names
                    )
                )
                put(restarts, get(restarts) + resetting.to(torch.int64))
                if not vector_restarts:
                    attempt += 1
                energy = inspect(initializing=True)
                capture(reset=True)
                # Include solutions found in the new initial state immediately.
                pending = poll()
                if pending and not finish_attempt:
                    reason, done = terminal_reason, True
                    break
            if retiring and step % stop_check_interval == 0 and step < num_steps:
                keep = evolving.any(0).nonzero().flatten()
                if not keep.numel():
                    reason = "all_instances_solved"
                    break
                if step >= next_retirement:
                    compact(keep)
                    next_retirement = (step // retirement_interval + 1) * retirement_interval
        if recorder is not None and (recorder.last is None or recorder.last[0] != step):
            capture()
        poll(final=True)
        unresolved = (
            torch.ones(shape, dtype=torch.bool, device=device) if hit_step is None else hit_step < 0
        )
        if disqualify:
            unresolved = unresolved & valid_configs[:, None]
        return solver.RESULT(
            executed_steps=step,
            stop_reason=reason,
            first_hit_step=hit_step,
            first_hit_time=None
            if hit_step is None
            else torch.where(hit_step >= 0, hit_step.double() * dt, -1),
            first_hit_energy=hit_energy,
            first_hit_gap=hit_gap,
            planted_match=match,
            checked_time=filled(step * dt),
            best_energy=best_energy,
            best_step=best_step,
            best_time=best_step.double() * dt,
            history=None if recorder is None else recorder.finish(),
            restart_counts=restarts,
            first_hit_attempt=hit_attempt,
            trajectory_updates=work,
            remaining_instances=int(unresolved.any(0).sum()),
            valid_configurations=valid_configs if disqualify else None,
            failure_step=failure_step,
            failure_reason=failure_reason,
        )
