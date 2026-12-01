"""Batched single-spin Metropolis, temperature exchanges, and verified event records."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Real
from time import perf_counter

import torch

from .._precision import _full_precision
from ..dynamics._model import _integer, _seed, _validate_couplings
from ..dynamics._thresholds import required_count
from .diagnostics import Recorder, Recording


def _finite(name, value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number.")


def temperature_ladder(
    num_replicas=32, temperature_min=0.1, temperature_max=2.0, spacing="geometric", *, device="cpu"
):
    """Ascending positive temperatures, always returned in float64."""
    _integer("num_replicas", num_replicas, 2)
    for name, value in (("temperature_min", temperature_min), ("temperature_max", temperature_max)):
        _finite(name, value)
    if not 0 < temperature_min < temperature_max:
        raise ValueError("Require 0 < temperature_min < temperature_max.")
    opts = {"dtype": torch.float64, "device": device}
    if spacing == "geometric":
        values = torch.linspace(
            math.log(temperature_min), math.log(temperature_max), num_replicas, **opts
        ).exp()
    elif spacing == "linear_temperature":
        values = torch.linspace(temperature_min, temperature_max, num_replicas, **opts)
    elif spacing == "linear_beta":
        values = torch.linspace(
            1 / temperature_min, 1 / temperature_max, num_replicas, **opts
        ).reciprocal()
    else:
        raise ValueError("spacing must be geometric, linear_temperature, or linear_beta.")
    values[0], values[-1] = temperature_min, temperature_max
    if not torch.isfinite(values).all() or not (values[1:] > values[:-1]).all():
        raise ValueError("The temperature ladder must remain finite and distinct in float64.")
    return values


@dataclass(frozen=True)
class PTProgress:
    step: int
    num_steps: int
    status: str
    observed_solved: int | None
    required_solved: int | None
    total_instances: int


@dataclass(frozen=True)
class PTResult:
    """Event tensors are per instance; spins [B,N] are int8, energies float64.

    Missing hit indices/matches are -1, energies NaN, and spins zero. Proposal
    indices are 1..N within a step, or zero for an initial event. Walker indices
    are persistent identities, not temperature slots. Histories are on CPU.
    """

    executed_steps: int
    stop_reason: str
    temperatures: torch.Tensor
    best_energy: torch.Tensor
    best_spins: torch.Tensor
    best_step: torch.Tensor
    best_proposal: torch.Tensor
    best_walker: torch.Tensor
    first_hit_step: torch.Tensor | None
    first_hit_proposal: torch.Tensor | None
    first_hit_walker: torch.Tensor | None
    first_hit_energy: torch.Tensor | None
    first_hit_gap: torch.Tensor | None
    first_hit_spins: torch.Tensor | None
    planted_match: torch.Tensor | None
    swap_accepted: torch.Tensor
    swap_attempted: torch.Tensor
    work: dict
    diagnostics: dict | None
    history: dict | None
    final_spins: torch.Tensor | None = None


def _fields_energy(j, spins):
    fields = torch.bmm(j, spins.to(j.dtype))
    return fields, -0.5 * (spins * fields).sum(dim=1)


def _local_sweep(j, spins, fields, beta_by_walker, order, uniforms):
    """Mutate [B,N,R] spins/fields; return signed changes and [B,R] accepts.

    All spin identities are device indices, including shuffled order; no device
    scalar is read by Python. Random draws are supplied to permit reference tests.
    """
    # Each node is visited once, so its net change is its proposal's change.
    changes = -spins
    invalid = torch.zeros((), device=j.device, dtype=torch.bool)
    for k in range(spins.shape[1]):
        node = order[k : k + 1]
        old = spins.index_select(1, node)
        delta_e = 2 * old * fields.index_select(1, node)
        invalid |= ~torch.isfinite(delta_e).all()
        accept = (
            uniforms[k, :, None, :] < (-beta_by_walker[:, None, :] * delta_e).clamp(max=0).exp()
        )
        change = torch.where(accept, -2 * old, 0)
        spins.index_copy_(1, node, old + change)
        fields.addcmul_(j.index_select(2, node), change)
    changes.add_(spins)
    # One proposal per node makes this count exact, with one batched reduction
    # instead of an integer update in every sequential spin proposal.
    accepted = torch.count_nonzero(changes, dim=1)
    invalid |= ~torch.isfinite(fields).all()
    return changes, accepted, invalid


def _visited_energies(lower, start_fields, start_energy, changes, order):
    """Energy after every proposal in update order: [B,N,R], float64."""
    delta = changes.double()
    increments = -delta * (start_fields + torch.bmm(lower, delta))
    return start_energy[:, None, :] + increments.index_select(1, order).cumsum(dim=1)


def _recover(start, changes, rank, proposal, walker):
    indices = walker[:, None, None].expand(-1, start.shape[1], 1)
    initial = start.gather(2, indices).squeeze(2)
    delta = changes.gather(2, indices).squeeze(2)
    return (initial + delta * (rank[None, :] < proposal[:, None])).to(torch.int8)


def _first_equivalent_event(start, changes, order, candidate):
    """First visit to candidate or its global reversal within this sweep.

    Reconstructed energies of identical states in different walkers can differ
    by roundoff. Integer overlaps resolve these ties without an energy tolerance
    or storing all intermediate spin states.
    """
    overlap = (start * candidate[:, :, None]).sum(dim=1, dtype=torch.int64)[:, None, :]
    increments = (changes * candidate[:, :, None]).to(torch.int64)
    overlap = overlap + increments.index_select(1, order).cumsum(dim=1)
    equivalent = overlap.abs() == start.shape[1]
    index = equivalent.flatten(1).to(torch.int8).argmax(dim=1)
    proposal, walker = index // start.shape[2] + 1, index % start.shape[2]
    sign = overlap.flatten(1).gather(1, index[:, None]).sign().to(torch.int8)
    return candidate * sign, proposal, walker


def _swap(energy, betas, slot_to_walker, walker_to_slot, left, uniforms):
    """Exchange assignments for disjoint temperature pairs; no state copies."""
    right = left + 1
    lw, rw = slot_to_walker.index_select(1, left), slot_to_walker.index_select(1, right)
    log_accept = (betas[left] - betas[right]) * (energy.gather(1, lw) - energy.gather(1, rw))
    accept = uniforms < log_accept.clamp(max=0).exp()
    slot_to_walker.index_copy_(1, left, torch.where(accept, rw, lw))
    slot_to_walker.index_copy_(1, right, torch.where(accept, lw, rw))
    walker_to_slot.scatter_(1, lw, torch.where(accept, right[None, :], left[None, :]))
    walker_to_slot.scatter_(1, rw, torch.where(accept, left[None, :], right[None, :]))
    return accept


def run_parallel_tempering(
    couplings: torch.Tensor,
    *,
    temperatures: torch.Tensor,
    num_steps: int,
    seed: int,
    swap_interval: int = 1,
    spin_order: str = "fixed",
    target_energy: torch.Tensor | None = None,
    planted_spins: torch.Tensor | None = None,
    energy_tolerance: float = 1e-7,
    stop_fraction: float | None = 0.5,
    stop_check_interval: int = 10,
    retirement_interval: int | None = None,
    initial_spins: torch.Tensor | None = None,
    return_final_spins: bool = False,
    recording: Recording | None = None,
    progress_callback: Callable[[PTProgress], None] | None = None,
    progress_interval_seconds: float = 1.0,
) -> PTResult:
    """Optimize all replicas and instances together on CPU/CUDA.

    A step is one sweep per replica and, when scheduled, one exchange parity.
    stop_fraction=None disables target-based stopping. Without target_energy the
    full budget is always executed. Optional initial_spins have shape [B,R,N].
    return_final_spins returns int8 states in temperature-slot order, also [B,R,N].
    retirement_interval removes solved instances at regular stopping polls; None
    disables it. Uniform draws retain original batch assignments after compaction.
    Work records distinguish nominal global horizons from actual per-instance work.
    Host reads occur during preparation, stopping polls, progress, recording,
    and completion, never inside the spin-proposal loop.
    """
    _validate_couplings(couplings)
    _seed(seed)
    if retirement_interval is not None:
        _integer("retirement_interval", retirement_interval, 1)
        if recording is not None or return_final_spins:
            raise ValueError("Retirement cannot be combined with recording or final-state output.")
    if not isinstance(return_final_spins, bool):
        raise TypeError("return_final_spins must be boolean.")
    for name, value, minimum in (
        ("num_steps", num_steps, 0),
        ("swap_interval", swap_interval, 1),
        ("stop_check_interval", stop_check_interval, 1),
    ):
        _integer(name, value, minimum)
    if num_steps > 2**53 - 1:
        raise ValueError("num_steps exceeds exact float64 index representation.")
    _finite("energy_tolerance", energy_tolerance)
    _finite("progress_interval_seconds", progress_interval_seconds)
    if energy_tolerance <= 0 or progress_interval_seconds <= 0:
        raise ValueError("Energy tolerance and progress interval must be positive.")
    if spin_order not in ("fixed", "random"):
        raise ValueError("spin_order must be fixed or random.")
    if stop_fraction is not None:
        _finite("stop_fraction", stop_fraction)
        if not 0 < stop_fraction <= 1:
            raise ValueError("stop_fraction must be in (0,1] or None.")
    j = couplings.detach()
    b, n, _ = j.shape
    if not isinstance(temperatures, torch.Tensor) or temperatures.ndim != 1:
        raise ValueError("temperatures must be a one-dimensional tensor.")
    if temperatures.is_complex() or temperatures.dtype == torch.bool:
        raise ValueError("temperatures must be real.")
    t = temperatures.detach().to(device=j.device, dtype=torch.float64, copy=True)
    r = t.numel()
    if r < 2 or not torch.isfinite(t).all() or not (t > 0).all() or not (t[1:] > t[:-1]).all():
        raise ValueError("Require at least two finite, positive, increasing temperatures.")
    beta = t.reciprocal()
    local_beta = beta.to(j.dtype)
    if not torch.isfinite(local_beta).all() or not (local_beta > 0).all():
        raise ValueError("Inverse temperatures must be finite and positive in the working dtype.")
    if b * r * n * num_steps > 2**63 - 1:
        raise ValueError("Work counters would overflow int64.")
    target = None
    if target_energy is not None:
        if not isinstance(target_energy, torch.Tensor) or target_energy.shape != (b,):
            raise ValueError("target_energy must have shape [instances].")
        if target_energy.is_complex():
            raise ValueError("target_energy must be real.")
        target = target_energy.detach().to(device=j.device, dtype=torch.float64)
        if not torch.isfinite(target).all():
            raise ValueError("target_energy must be finite.")
    planted = None
    if planted_spins is not None:
        if target is None or planted_spins.shape != (b, n):
            raise ValueError("planted_spins needs target_energy and shape [instances, spins].")
        if not ((planted_spins == 1) | (planted_spins == -1)).all():
            raise ValueError("planted_spins must contain +/-1.")
        planted = planted_spins.to(device=j.device, dtype=torch.int8)
    if initial_spins is not None and (
        initial_spins.shape != (b, r, n) or not ((initial_spins == 1) | (initial_spins == -1)).all()
    ):
        raise ValueError("initial_spins must have shape [B,R,N] and contain +/-1.")
    if recording is not None:
        recording.validate(b, num_steps)
    with _full_precision(j.device):
        return _run(
            j,
            t,
            beta,
            local_beta,
            num_steps,
            seed,
            swap_interval,
            spin_order,
            target,
            planted,
            energy_tolerance,
            stop_fraction,
            stop_check_interval,
            initial_spins,
            recording,
            progress_callback,
            progress_interval_seconds,
            return_final_spins,
            retirement_interval,
        )


def _run(
    j,
    t,
    beta,
    local_beta,
    budget,
    seed,
    swap_interval,
    spin_order,
    target,
    planted,
    tolerance,
    stop_fraction,
    poll,
    initial,
    recording,
    callback,
    progress_interval,
    return_final_spins,
    retirement_interval,
):
    b, n, _ = j.shape
    original_b = b
    ids = torch.arange(b, device=j.device)
    retiring = target is not None and retirement_interval is not None
    next_retirement = retirement_interval
    instance_steps = torch.zeros(b, dtype=torch.int64, device=j.device)
    retirement_step = torch.full_like(instance_steps, -1)
    r = t.numel()
    generator = torch.Generator(device=j.device).manual_seed(seed)
    spins = (
        (
            torch.randint(2, (b, n, r), device=j.device, generator=generator, dtype=torch.int8) * 2
            - 1
        ).to(j.dtype)
        if initial is None
        else initial.permute(0, 2, 1).to(device=j.device, dtype=j.dtype, copy=True)
    )
    j64 = j.double()
    order = torch.arange(n, device=j.device)
    lower = j64.tril(diagonal=-1) if spin_order == "fixed" else None
    # A conservative forward-error scale for consistency checks, never success slack.
    error_scale = 64 * torch.finfo(torch.float64).eps * n * j64.abs().sum(dim=(1, 2))
    fields, energy = _fields_energy(j64, spins)
    slot_to_walker = torch.arange(r, device=j.device).expand(b, -1).clone()
    walker_to_slot = slot_to_walker.clone()
    pairs = tuple(torch.arange(parity, r - 1, 2, device=j.device) for parity in (0, 1))
    swap_accepted = torch.zeros((b, r - 1), device=j.device, dtype=torch.int64)
    swap_attempted = torch.zeros_like(swap_accepted)
    best_energy, best_walker = energy.min(dim=1)
    best_spins = (
        spins.gather(2, best_walker[:, None, None].expand(-1, n, 1)).squeeze(2).to(torch.int8)
    )
    best_step = torch.zeros(b, device=j.device, dtype=torch.int64)
    best_proposal = torch.zeros_like(best_step)
    hit_step = hit_proposal = hit_walker = hit_energy = hit_gap = hit_spins = match = None
    verify_states = [best_spins]
    if target is not None:
        found = energy - target[:, None] < tolerance
        hit_walker = found.to(torch.int64).argmax(dim=1)
        hit_spins = (
            spins.gather(2, hit_walker[:, None, None].expand(-1, n, 1)).squeeze(2).to(torch.int8)
        )
        verify_states.append(hit_spins)
    # Match later event checks' matrix shape and reduction order. Verifying one
    # column here but two later can make an unchanged state look slightly better.
    verified = _fields_energy(j64, torch.stack(verify_states, dim=2))[1]
    best_energy = verified[:, 0]
    if target is not None:
        hit_energy = verified[:, 1]
        hit = found.any(dim=1)
        consistent_initial = ~hit | (hit_energy - target < tolerance)
        hit_step = torch.where(hit, 0, -1)
        hit_proposal = hit_step.clone()
        hit_walker = torch.where(hit, hit_walker, -1)
        hit_spins = torch.where(hit[:, None], hit_spins, 0)
        hit_energy = torch.where(hit, hit_energy, torch.nan)
        hit_gap = hit_energy - target
        if planted is not None:
            recovered = (hit_spins.to(torch.int64) * planted).sum(dim=1).abs() == n
            match = torch.where(hit, recovered.to(torch.int8), -1)
    invalid = (
        ~torch.isfinite(fields).all()
        | ~torch.isfinite(energy).all()
        | ~torch.isfinite(error_scale).all()
        | ~torch.isfinite(verified).all()
    )
    if target is not None:
        invalid |= ~consistent_initial.all()
    needed = (
        required_count(b, stop_fraction)
        if target is not None and stop_fraction is not None
        else None
    )
    recorder = None if recording is None else Recorder(recording, b, n, r, budget, j.device)
    if recorder is not None:
        recorder.initialize(slot_to_walker)
        recorder.capture(0, energy, slot_to_walker, walker_to_slot, best_energy, hit_step)
    record_names = (
        "best_energy",
        "best_spins",
        "best_step",
        "best_proposal",
        "best_walker",
        "hit_step",
        "hit_proposal",
        "hit_walker",
        "hit_energy",
        "hit_gap",
        "hit_spins",
        "match",
        "swap_accepted",
        "swap_attempted",
    )

    def active_records():
        return (
            best_energy,
            best_spins,
            best_step,
            best_proposal,
            best_walker,
            hit_step,
            hit_proposal,
            hit_walker,
            hit_energy,
            hit_gap,
            hit_spins,
            match,
            swap_accepted,
            swap_attempted,
        )

    # Retain original-sized measurements; active arrays may shrink or be replaced.
    records = dict(zip(record_names, active_records(), strict=True))

    def save_records():
        for name, value in zip(record_names, active_records(), strict=True):
            if value is not None and value is not records[name]:
                records[name].index_copy_(0, ids, value)

    last_report = -math.inf
    stopped = False

    def inspect(step, *, force=False, check_stop=False):
        nonlocal last_report, stopped
        now = perf_counter()
        report = callback is not None and (force or now - last_report >= progress_interval)
        if not (force or check_stop or report):
            return
        if retiring and ids.numel():
            save_records()
        failed = bool(invalid.item())
        observed_hits = records["hit_step"] if retiring else hit_step
        solved = None if observed_hits is None else int((observed_hits >= 0).sum().item())
        stopped = check_stop and needed is not None and solved >= needed
        status = (
            "numerical_failure"
            if failed
            else "target_reached"
            if stopped
            else "budget_exhausted"
            if step == budget
            else "running"
        )
        if report:
            callback(PTProgress(step, budget, status, solved, needed, original_b))
            last_report = now
        if failed:
            raise FloatingPointError(
                "Nonfinite PT arithmetic or inconsistent reconstructed/verified energies."
            )

    inspect(0, force=True, check_stop=True)
    step, phases = 0, 0
    for step in range(1, 0 if stopped else budget + 1):
        start = spins.clone()
        if spin_order == "random":
            order = torch.randperm(n, device=j.device, generator=generator)
            rank = order.argsort()
            lower = j64 * (rank[:, None] > rank[None, :])
        else:
            rank = order
        uniforms = torch.rand(
            (n, original_b, r), device=j.device, dtype=j.dtype, generator=generator
        )
        if b != original_b:
            uniforms = uniforms.index_select(1, ids)
        changes, accepted, bad = _local_sweep(
            j, spins, fields.to(j.dtype, copy=True), local_beta[walker_to_slot], order, uniforms
        )
        invalid |= bad
        visited = _visited_energies(lower, fields, energy, changes, order)
        invalid |= ~torch.isfinite(visited).all()
        value, index = visited.reshape(b, -1).min(dim=1)
        proposal, walker = index // r + 1, index % r
        candidate = _recover(start, changes, rank, proposal, walker)
        candidate, proposal, walker = _first_equivalent_event(start, changes, order, candidate)
        verify_states = [candidate]
        if target is not None:
            found = (visited - target[:, None, None] < tolerance).reshape(b, -1)
            first = found.to(torch.int64).argmax(dim=1)
            hp, hw = first // r + 1, first % r
            candidate_hit = _recover(start, changes, rank, hp, hw)
            verify_states.append(candidate_hit)
        verified = _fields_energy(j64, torch.stack(verify_states, dim=2))[1]
        invalid |= ~torch.isfinite(verified).all()
        invalid |= ((verified[:, 0] - value).abs() > error_scale).any()
        improved = verified[:, 0] < best_energy
        best_energy = torch.where(improved, verified[:, 0], best_energy)
        best_spins = torch.where(improved[:, None], candidate, best_spins)
        best_step = torch.where(improved, step, best_step)
        best_proposal = torch.where(improved, proposal, best_proposal)
        best_walker = torch.where(improved, walker, best_walker)
        if target is not None:
            new_hit = (hit_step < 0) & found.any(dim=1)
            verified_hit = verified[:, 1] - target < tolerance
            invalid |= (new_hit & ~verified_hit).any()
            new_hit &= verified_hit
            hit_step = torch.where(new_hit, step, hit_step)
            hit_proposal = torch.where(new_hit, hp, hit_proposal)
            hit_walker = torch.where(new_hit, hw, hit_walker)
            hit_energy = torch.where(new_hit, verified[:, 1], hit_energy)
            hit_gap = hit_energy - target
            hit_spins = torch.where(new_hit[:, None], candidate_hit, hit_spins)
            if planted is not None:
                recovered = (candidate_hit.to(torch.int64) * planted).sum(dim=1).abs() == n
                match = torch.where(new_hit, recovered.to(torch.int8), match)
        fields, energy = _fields_energy(j64, spins)
        invalid |= ~torch.isfinite(fields).all() | ~torch.isfinite(energy).all()
        invalid |= ((energy - visited[:, -1, :]).abs() > error_scale[:, None]).any()
        if recorder is not None:
            recorder.local(step, accepted.gather(1, slot_to_walker))
        if step % swap_interval == 0:
            left = pairs[0 if r == 2 else phases % 2]
            draw = torch.rand(
                (original_b, left.numel()),
                device=j.device,
                dtype=torch.float64,
                generator=generator,
            )
            if b != original_b:
                draw = draw.index_select(0, ids)
            accept = _swap(energy, beta, slot_to_walker, walker_to_slot, left, draw)
            swap_accepted.index_add_(1, left, accept.to(torch.int64))
            swap_attempted[:, left] += 1
            phases += 1
            if recorder is not None:
                recorder.exchange(step, left, accept, slot_to_walker)
        if recorder is not None:
            recorder.boundary(step, slot_to_walker, energy)
            if step % recording.interval == 0:
                recorder.capture(
                    step, energy, slot_to_walker, walker_to_slot, best_energy, hit_step
                )
        inspect(
            step,
            force=step == budget,
            # Budget searches also need to validate and save records before retirement.
            check_stop=target is not None and (step % poll == 0 or step == budget),
        )
        if stopped:
            break
        if retiring and step % poll == 0 and step >= next_retirement and step < budget:
            next_retirement = (step // retirement_interval + 1) * retirement_interval
            keep_mask = hit_step < 0
            keep = keep_mask.nonzero().flatten()
            if keep.numel() == b:
                continue
            removed = ids[~keep_mask]
            instance_steps[removed] = step
            retirement_step[removed] = step
            if not keep.numel():
                ids = ids[:0]
                break
            j = j.index_select(0, keep)
            j64 = j64.index_select(0, keep)
            lower = lower.index_select(0, keep)
            error_scale = error_scale.index_select(0, keep)
            spins = spins.index_select(0, keep)
            fields = fields.index_select(0, keep)
            energy = energy.index_select(0, keep)
            slot_to_walker = slot_to_walker.index_select(0, keep)
            walker_to_slot = walker_to_slot.index_select(0, keep)
            target = target.index_select(0, keep)
            if planted is not None:
                planted = planted.index_select(0, keep)
            best_energy = best_energy.index_select(0, keep)
            best_spins = best_spins.index_select(0, keep)
            best_step = best_step.index_select(0, keep)
            best_proposal = best_proposal.index_select(0, keep)
            best_walker = best_walker.index_select(0, keep)
            hit_step = hit_step.index_select(0, keep)
            hit_proposal = hit_proposal.index_select(0, keep)
            hit_walker = hit_walker.index_select(0, keep)
            hit_energy = hit_energy.index_select(0, keep)
            hit_gap = hit_gap.index_select(0, keep)
            hit_spins = hit_spins.index_select(0, keep)
            if match is not None:
                match = match.index_select(0, keep)
            swap_accepted = swap_accepted.index_select(0, keep)
            swap_attempted = swap_attempted.index_select(0, keep)
            ids = ids[keep]
            b = ids.numel()
    inspect(step, force=True, check_stop=True)
    if recorder is not None:
        recorder.capture(step, energy, slot_to_walker, walker_to_slot, best_energy, hit_step)
    instance_steps[ids] = step
    if retiring:
        best_energy, best_spins, best_step, best_proposal, best_walker = (
            records[name] for name in record_names[:5]
        )
        hit_step, hit_proposal, hit_walker, hit_energy, hit_gap, hit_spins, match = (
            records[name] for name in record_names[5:12]
        )
        swap_accepted, swap_attempted = records["swap_accepted"], records["swap_attempted"]
    work = {
        "instance_steps": instance_steps,
        "retirement_step": retirement_step,
        "actual_replica_sweeps_per_instance": instance_steps * r,
        "actual_spin_proposals_per_instance": instance_steps * r * n,
        "pt_steps": step,
        "replica_sweeps_per_instance": step * r,
        "spin_proposals_per_instance": step * r * n,
        "batch_spin_proposals": int(instance_steps.sum()) * r * n,
        "exchange_phases": phases,
        "swap_attempts_per_instance": swap_attempted.sum(dim=1),
        "swap_accepts_per_instance": swap_accepted.sum(dim=1),
    }
    return PTResult(
        step,
        "target_reached"
        if stopped
        else "all_instances_solved"
        if not ids.numel()
        else "budget_exhausted",
        t,
        best_energy,
        best_spins,
        best_step,
        best_proposal,
        best_walker,
        hit_step,
        hit_proposal,
        hit_walker,
        hit_energy,
        hit_gap,
        hit_spins,
        match,
        swap_accepted,
        swap_attempted,
        work,
        None if recorder is None else recorder.summaries(step),
        None if recorder is None else recorder.history(),
        spins.gather(2, slot_to_walker[:, None, :].expand(-1, n, -1))
        .permute(0, 2, 1)
        .to(torch.int8)
        if return_final_spins
        else None,
    )
