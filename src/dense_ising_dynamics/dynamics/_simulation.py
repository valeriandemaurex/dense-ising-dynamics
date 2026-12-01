"""Fixed-budget simulation and optional recording."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from .._precision import _full_precision
from ._integrators import AdaptiveEuler, ForwardEuler
from ._model import BaselineSpinMemory, State, _integer, _seed, _validate_couplings
from ._recording import Recording, TraceHistory, _Recorder


@dataclass(frozen=True)
class SimulationResult:
    """Final model state, optional float64 clock [C,B], and optional histories.

    The baseline state has ``spins`` [C,B,N] and ``memories`` [C,B,N,N], owned by
    the result. ``time`` is present when explicitly accumulated or recorded.
    Histories are independent snapshots; modifying final state cannot alter them.
    """

    state: State
    time: torch.Tensor | None
    history: TraceHistory | None


def simulate(
    couplings: torch.Tensor,
    *,
    model: BaselineSpinMemory,
    integrator: ForwardEuler | AdaptiveEuler,
    num_steps: int,
    seed: int,
    initial_state: Mapping[str, torch.Tensor] | None = None,
    recording: Recording | None = None,
    accumulate_time: bool = False,
) -> SimulationResult:
    """Run projected dynamics for a fixed number of steps, without autograd.

    Couplings [B,N,N] must be finite, symmetric, zero-diagonal CPU/CUDA float32
    or float64 tensors. Their device and dtype govern the dynamics. Scientific
    parameters belong to ``model``; scalar integration settings belong to
    ``integrator``. Validation happens before stepping. Inputs are never modified.

    ``seed`` is explicit, even with fully supplied initial states. Optional
    initial_state keys are 'spins' and 'memories', with shared [B,N]/[B,N,N] or
    full [C,B,N]/[C,B,N,N] shapes. Omitted spins are uniform [-1,1], independently
    drawn per instance and shared across configurations. Omitted memories are
    zero. All parameter vectors must have the same length C; all scalars mean C=1.

    By default there are no energy evaluations, histories, or clock. Recording
    enables a float64 clock and includes initial/final snapshots. accumulate_time
    enables only the clock when recording is None. CPU histories transfer data
    only at sampling points. No files, stopping rules, or solution claims result.

    Repeated inputs under matching execution settings are reproducible; bitwise
    cross-device, cross-version, and cross-batch-shape equality is not promised.
    Autocast and reduced-precision matmul are disabled temporarily. The latter
    setting is process-wide: do not concurrently change the matmul precision
    policy from another thread.
    """
    _validate_couplings(couplings)
    _integer("num_steps", num_steps, 0)
    _seed(seed)
    if not isinstance(accumulate_time, bool):
        raise TypeError("accumulate_time must be a boolean.")
    if not isinstance(model, BaselineSpinMemory):
        raise TypeError("model must be a BaselineSpinMemory instance.")
    if not isinstance(integrator, (ForwardEuler, AdaptiveEuler)):
        raise TypeError("integrator must be ForwardEuler or AdaptiveEuler.")
    if recording is not None and not isinstance(recording, Recording):
        raise TypeError("recording must be a Recording instance or None.")
    with _full_precision(couplings.device):
        dynamics = model._bind(couplings)
        stepper = integrator._bind(couplings, couplings.shape[-1])
        state = dynamics.initialize(seed, initial_state)
        if dynamics.prepare_euler(stepper.max_step):
            stepper.unchecked_variables = ("memories",)
        clock = (
            torch.zeros(state["spins"].shape[:2], device=couplings.device, dtype=torch.float64)
            if accumulate_time or recording is not None
            else None
        )
        recorder = None if recording is None else _Recorder(recording, couplings, state, num_steps)
        if recorder is not None:
            recorder.capture(state, clock)
        for step in range(1, num_steps + 1):
            dt = stepper.advance(dynamics, state)
            if recorder is not None:
                recorder.observe_step(dt)
            if clock is not None:
                clock.add_(dt.to(torch.float64))
            if recorder is not None and (step % recording.interval == 0 or step == num_steps):
                recorder.capture(state, clock)
        return SimulationResult(state, clock, None if recorder is None else recorder.history)
