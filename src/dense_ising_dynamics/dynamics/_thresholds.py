"""Device-resident first-hit statistics, including unequal ODE-clock coverage."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Threshold:
    """Candidate value and whether unobserved hits can no longer change it."""

    value: torch.Tensor
    resolved: torch.Tensor


def required_count(total: int, fraction: float) -> int:
    """Ceiling rank, allowing one ULP at an integer decimal-percentage boundary."""
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("fraction must be finite and in [0, 1].")
    # The ULP allowance must not turn a positive fraction into the zero target.
    minimum = 1 if total > 0 and fraction > 0 else 0
    return max(minimum, math.ceil(math.nextafter(total * fraction, -math.inf)))


def _hits(hits):
    return torch.where((hits >= 0) & torch.isfinite(hits), hits.double(), torch.inf)


def member_thresholds(hits, fraction, clocks=None) -> Threshold:
    """One threshold per configuration; missing observations are never timeouts.

    hits is [C,B], negative for unobserved. Optional float64 clocks [C,B] give
    the last energy-checked ODE time. No host reads occur here.
    """
    values = _hits(hits)
    rank = required_count(values.shape[1], fraction)
    if rank == 0:
        zeros = values.new_zeros(values.shape[0])
        return Threshold(zeros, torch.ones_like(zeros, dtype=torch.bool))
    cutoff = values.kthvalue(rank, dim=1).values
    resolved = torch.isfinite(cutoff)
    if clocks is not None:
        # Unknown hits occur strictly after their last checked clock. The kth
        # value is fixed if fewer than k entries can ever fall below it; ties
        # can establish it without complete clock coverage.
        can_precede = (values < cutoff[:, None]) | (
            ~torch.isfinite(values) & (clocks < cutoff[:, None])
        )
        resolved &= can_precede.sum(dim=1) < rank
    return Threshold(cutoff, resolved)


def pooled_hits(hits, clocks=None):
    """Return observed minima, winner indices, and per-instance coverage flags."""
    values = _hits(hits)
    if values.shape[0] == 1:
        minimum = values[0]
        winners = torch.zeros_like(minimum, dtype=torch.int64)
    else:
        minimum, winners = values.min(dim=0)
    valid = torch.isfinite(minimum)
    resolved = valid
    if clocks is not None:
        resolved = valid & (torch.isfinite(values) | (clocks >= minimum[None, :])).all(dim=0)
    return torch.where(valid, minimum, -1), torch.where(valid, winners, -1), resolved


def pooled_threshold(hits, fraction, clocks=None) -> Threshold:
    if hits.shape[0] == 1:
        result = member_thresholds(hits, fraction, clocks)
        return Threshold(result.value[0], result.resolved[0])
    values = _hits(hits)
    pooled = values.min(dim=0).values
    rank = required_count(pooled.numel(), fraction)
    if rank == 0:
        return Threshold(pooled.new_zeros(()), pooled.new_ones((), dtype=torch.bool))
    cutoff = pooled.kthvalue(rank).values
    resolved = torch.isfinite(cutoff)
    if clocks is not None:
        # Earlier pooled minima may still decrease without changing this rank.
        can_precede = (pooled < cutoff) | (
            ~torch.isfinite(values) & (clocks < cutoff)
        ).any(dim=0)
        resolved &= can_precede.sum() < rank
    return Threshold(cutoff, resolved)


def best_threshold(hits, fraction, clocks=None):
    """Return the fastest upper-target candidate and deterministic winning index.

    The index is provisional unless resolved. A single configuration needs no
    competition and can be identified even when its target is not yet reached.
    A zero target is immediate for every configuration, so index zero wins.
    """
    members = member_thresholds(hits, fraction, clocks)
    if hits.shape[0] == 1 or fraction == 0:
        return Threshold(members.value[0], members.resolved[0]), hits.new_zeros(
            (), dtype=torch.int64
        )
    cutoff, winner = members.value.min(dim=0)
    resolved = members.resolved[winner]
    if clocks is not None:
        values = _hits(hits)
        indices = torch.arange(hits.shape[0], device=hits.device)
        observed_can_win = torch.where(
            (indices < winner)[:, None], values <= cutoff, values < cutoff
        ) & torch.isfinite(values)
        unobserved_can_win = ~torch.isfinite(values) & (clocks < cutoff)
        possible = (observed_can_win | unobserved_can_win).sum(dim=1)
        excluded = (indices == winner) | (possible < required_count(hits.shape[1], fraction))
        resolved &= excluded.all()
    return Threshold(cutoff, resolved), winner
