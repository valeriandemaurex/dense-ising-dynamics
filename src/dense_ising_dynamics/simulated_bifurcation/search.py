"""Discrete SB search using shared anneal bookkeeping."""

import sys
from dataclasses import dataclass

import torch

from .._sb_search import AnnealResult, finite, run_search
from .model import DSB, State
from .recording import Recorder, Recording, TraceHistory


@dataclass(frozen=True)
class DSBResult(AnnealResult):
    history: TraceHistory | None = None


__all__ = ["DSB", "DSBResult", "Recorder", "Recording", "State", "TraceHistory", "finite", "search"]

MODEL, RESULT, METHOD_NAME = DSB, DSBResult, "DSB"


def _initial_state(rng, batch_size, n, reference):
    # Draw both variables in original instance order, even after compaction.
    values = (
        torch.rand(
            (2, batch_size, n), generator=rng, device=reference.device, dtype=reference.dtype
        )
        .mul_(0.2)
        .sub_(0.1)
    )
    return State(values[0], values[1])


def _validate_initial(state):
    pass


def _advance(dynamics, state, dt, schedule, step, evolving, details):
    return dynamics.advance(state, dt, schedule.pump(step), evolving, failure_details=details)


@torch.no_grad()
def search(
    couplings,
    *,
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
    progress_callback=None,
    progress_interval_seconds=1.0,
    failure_policy="raise",
):
    """Search repeated linear dSB anneals with cumulative measurements.

    None uses one anneal across the budget. A partial attempt retains its ramp.
    Numerical failures raise, or disqualify the whole configuration during tuning.
    """
    return run_search(
        couplings,
        solver=sys.modules[__name__],
        model=model,
        num_steps=num_steps,
        seed=seed,
        dt=dt,
        restart_interval=restart_interval,
        target_energy=target_energy,
        planted_spins=planted_spins,
        energy_tolerance=energy_tolerance,
        stop_fraction=stop_fraction,
        evaluation_mode=evaluation_mode,
        time_metric=time_metric,
        stop_check_interval=stop_check_interval,
        finish_attempt=finish_attempt,
        retirement_interval=retirement_interval,
        recording=recording,
        initial_state=initial_state,
        progress_callback=progress_callback,
        progress_interval_seconds=progress_interval_seconds,
        failure_policy=failure_policy,
    )
