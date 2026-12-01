"""Cubic CAC search using shared restart and first-passage bookkeeping."""

import sys
from dataclasses import dataclass
from functools import partial

import torch

from .._sb_search import AnnealResult, finite, run_search
from .model import CAC, State
from .recording import Recorder, Recording, TraceHistory


@dataclass(frozen=True)
class CACResult(AnnealResult):
    history: TraceHistory | None = None


__all__ = ["CAC", "CACResult", "Recorder", "Recording", "State", "TraceHistory", "finite", "search"]

MODEL, RESULT, METHOD_NAME = CAC, CACResult, "CAC"
RECORD_PUMP = False
FAILURE_MESSAGE = "Nonfinite CAC state/energy or nonpositive controls."


def _initial_state(rng, batch_size, n, reference, *, initialization_std=1e-4):
    # Draw in original instance order, including after retirement compaction.
    x = torch.randn(
        (batch_size, n), generator=rng, device=reference.device, dtype=reference.dtype
    ).mul_(initialization_std)
    return State(x, torch.ones_like(x))


def _validate_initial(state):
    if not (state.controls > 0).all().item():
        raise ValueError("Initial controls must be strictly positive.")


def _initial_failure_codes(state):
    # Gaussian initialization can overflow for an extreme but finite width.
    return (
        (~torch.isfinite(state.amplitudes).all(-1)).to(torch.int8)
        | ((~torch.isfinite(state.controls).all(-1)).to(torch.int8) * 2)
        | ((state.controls <= 0).any(-1).to(torch.int8) * 4)
    )


def _advance(dynamics, state, dt, schedule, step, evolving, details):
    return dynamics.advance(state, dt, evolving, failure_details=details)


@torch.no_grad()
def search(
    couplings,
    *,
    model=None,
    num_steps,
    seed,
    dt=0.05,
    initialization_std=1e-4,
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
    """Search repeated constant-coefficient CAC trajectories.

    None uses one trajectory across the budget. Restarts reset x and e, not records.
    Numerical failures raise, or disqualify the whole configuration during tuning.
    """
    finite("dt", dt, positive=True)
    finite("initialization_std", initialization_std, positive=True)
    if isinstance(couplings, torch.Tensor):
        finite(
            "rounded initialization_std",
            float(torch.tensor(initialization_std, dtype=couplings.dtype)),
            positive=True,
        )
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
        initialize=partial(_initial_state, initialization_std=initialization_std),
        progress_callback=progress_callback,
        progress_interval_seconds=progress_interval_seconds,
        failure_policy=failure_policy,
    )
