"""Waiting-time windows and different-spin avalanche components on CPU.

Times are float64 ODE times, not integration-step indices. All observed flips
participate in grouping, including singletons and observation-boundary events.
Sparse connectivity uses union-find; numerical reductions use PyTorch.
"""

import math
from itertools import pairwise
from numbers import Real

import torch


def _vector(value, name, dtype):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a tensor.")
    if (
        value.device.type != "cpu"
        or value.dtype != dtype
        or value.layout != torch.strided
        or value.ndim != 1
    ):
        raise ValueError(f"{name} must be a one-dimensional CPU {dtype} tensor.")


def _events(time, spin):
    _vector(time, "time", torch.float64)
    _vector(spin, "spin", torch.int64)
    if time.shape != spin.shape:
        raise ValueError("Times and spin IDs must have equal lengths.")
    if not time.isfinite().all() or (time.diff() < 0).any() or (spin < 0).any():
        raise ValueError("Times must be finite and ordered; spin IDs must be nonnegative.")
    order = spin.argsort(stable=True)
    if ((spin[order[1:]] == spin[order[:-1]]) & (time[order[1:]] == time[order[:-1]])).any():
        raise ValueError("Duplicate spin/time events.")


def _num_spins(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("num_spins must be a positive integer.")


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number.")


def paired_waits(time, spin):
    """Return (next-other waits, next-same waits, excluded-event counts).

    Only events with both future observations contribute to the paired arrays.
    Simultaneous different-spin flips give a zero other wait, regardless of
    their storage order. The three censor counts partition the excluded events.
    """
    _events(time, spin)
    count = len(time)
    other = torch.full_like(time, torch.inf)
    same = other.clone()
    if count:
        ends = torch.cat(
            (torch.where(spin[1:] != spin[:-1])[0] + 1, torch.tensor([count], device="cpu"))
        )
        target = ends[torch.searchsorted(ends, torch.arange(count, device="cpu"), right=True)]
        valid = target < count
        other[valid] = time[target[valid]] - time[valid]
        _, row, multiplicity = time.unique_consecutive(return_inverse=True, return_counts=True)
        other[multiplicity[row] > 1] = 0
        order = spin.argsort(stable=True)
        match = spin[order[:-1]] == spin[order[1:]]
        source, destination = order[:-1][match], order[1:][match]
        same[source] = time[destination] - time[source]
    observed_other, observed_same = other.isfinite(), same.isfinite()
    valid = observed_other & observed_same
    excluded = {
        "missing_same_only": int((~observed_same & observed_other).sum()),
        "missing_other_only": int((observed_same & ~observed_other).sum()),
        "missing_both": int((~observed_same & ~observed_other).sum()),
    }
    return other[valid], same[valid], excluded


def select_window(pairs):
    """Pool paired waits and choose the smallest maximizer of F_other - F_same.

    Items are (other, same) CPU float64 vectors, one pair per instance. CDFs
    include waits equal to their argument. Returned counts share the pooled
    paired-event denominator. No pairs or no positive separation is unresolved
    and raises ValueError; a zero window can be valid.
    """
    pairs = list(pairs)
    for other, same in pairs:
        _vector(other, "other waits", torch.float64)
        _vector(same, "same waits", torch.float64)
        if (
            other.shape != same.shape
            or not other.isfinite().all()
            or not same.isfinite().all()
            or (other < 0).any()
            or (same <= 0).any()
        ):
            raise ValueError("Expected paired finite nonnegative other and positive same waits.")
    if not pairs or not any(len(other) for other, _ in pairs):
        raise ValueError("No paired waiting times; window is unresolved.")
    other = torch.cat([a for a, _ in pairs]).sort().values
    same = torch.cat([b for _, b in pairs]).sort().values
    times = torch.cat((torch.zeros(1, dtype=torch.float64, device="cpu"), other, same))
    times = times.unique(sorted=True)
    other_count = torch.searchsorted(other, times, right=True)
    same_count = torch.searchsorted(same, times, right=True)
    difference = other_count - same_count
    index = int(difference.argmax())
    if difference[index] <= 0:
        raise ValueError("No positive CDF separation; window is unresolved.")
    return float(times[index]), {
        "time": times,
        "other_count": other_count,
        "same_count": same_count,
        "count_difference": difference,
    }


def group_avalanches(time, spin, window, *, num_spins, start, end):
    """Return chronological components of the different-spin threshold graph.

    Edges include equality at window; transitive links can yield durations
    exceeding window. Size counts distinct spins, while flips counts all events.
    Events must lie in (start, end]. Boundary flags indicate proximity within
    window to either observation bound and never remove a component. Membership
    maps each input event to its component; gaps preserve original adjacency.
    """
    _events(time, spin)
    _num_spins(num_spins)
    for value, name in ((window, "window"), (start, "start"), (end, "end")):
        _finite(value, name)
    if window < 0 or start > end:
        raise ValueError("Require a nonnegative window and start <= end.")
    if len(time) and ((spin >= num_spins).any() or (time <= start).any() or (time > end).any()):
        raise ValueError("Events outside spin range or observation interval.")
    count = len(time)
    parent = list(range(count))
    rank = [0] * count

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    if count > 1:
        # Nearest different-spin neighbors in each direction preserve the full
        # graph's components: longer edges have paths through intervening runs
        # of equal spin labels with no larger time separation.
        starts = torch.cat((torch.tensor([0], device="cpu"), torch.where(spin.diff() != 0)[0] + 1))
        ends = torch.cat((starts[1:], torch.tensor([count], device="cpu")))
        lengths = ends - starts
        previous = torch.repeat_interleave(starts - 1, lengths)
        following = torch.repeat_interleave(ends, lengths)
        index = torch.arange(count, device="cpu")
        edges = torch.cat(
            (
                torch.stack((previous[previous >= 0], index[previous >= 0]), 1),
                torch.stack((index[following < count], following[following < count]), 1),
            )
        )
        edges = edges[time[edges[:, 1]] - time[edges[:, 0]] <= window]
        for u, v in edges.tolist():
            u, v = find(u), find(v)
            if u == v:
                continue
            if rank[u] < rank[v]:
                u, v = v, u
            parent[v] = u
            if rank[u] == rank[v]:
                rank[u] += 1
    labels = torch.tensor([find(i) for i in range(count)], dtype=torch.int64, device="cpu")
    _, membership, flips = labels.unique(return_inverse=True, return_counts=True)
    size = torch.bincount(
        torch.unique(membership * num_spins + spin) // num_spins, minlength=len(flips)
    )
    first = torch.full((len(flips),), torch.inf, dtype=torch.float64, device="cpu")
    last = -first.clone()
    first.scatter_reduce_(0, membership, time, reduce="amin", include_self=True)
    last.scatter_reduce_(0, membership, time, reduce="amax", include_self=True)
    order = first.argsort(stable=True)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(len(order), device="cpu")
    first, last = first[order], last[order]
    gaps = first[1:] - last[:-1]
    if (gaps < 0).any():
        raise ValueError("Overlapping avalanche spans; chronological gaps are unresolved.")
    return {
        "membership": inverse[membership],
        "size": size[order],
        "flips": flips[order],
        "first": first,
        "last": last,
        "duration": last - first,
        "gap": gaps,
        "boundary": (first - start <= window) | (end - last <= window),
    }


def paper_size_bins(num_spins):
    """Integer bins: individual sizes 1..10, then ten logarithmic bins/decade.

    Log edges are floor(10.5 * 10**(k/10)) + 0.5 for k >= 1. The final edge
    is N+0.5; larger-size edges at N-0.5 are omitted to avoid isolating N.
    Bin centers are geometric means of their covered minimum/maximum sizes.
    """
    _num_spins(num_spins)
    edges = [i + 0.5 for i in range(min(num_spins, 10) + 1)]
    if num_spins > 10:
        steps = math.ceil(10 * math.log10((num_spins + 0.5) / 10.5)) + 1
        powers = torch.arange(1, steps + 1, dtype=torch.float64, device="cpu") / 10
        logarithmic = 10.5 * torch.tensor(10.0, dtype=torch.float64, device="cpu").pow(powers)
        logarithmic = logarithmic.floor().add(0.5).unique(sorted=True)
        edges.extend(logarithmic[logarithmic < num_spins - 0.5].tolist())
        edges.append(num_spins + 0.5)
    bins = []
    for index, (lower, upper) in enumerate(pairwise(edges)):
        minimum, maximum = math.ceil(lower), math.floor(upper)
        bins.append(
            {
                "N": num_spins,
                "bin": index,
                "lower_edge": lower,
                "upper_edge": upper,
                "minimum_integer_size": minimum,
                "maximum_integer_size": maximum,
                "integer_width": maximum - minimum + 1,
                "plot_size": math.sqrt(minimum * maximum),
            }
        )
    return bins


def size_distribution(sizes, *, num_spins):
    """Pool avalanche counts, returning integer probabilities and paper bins.

    Binned densities divide counts by all avalanches and the integer bin width.
    Empty bins remain zero. An empty catalogue has no normalized distribution
    and raises ValueError. Input sizes are a one-dimensional CPU int64 tensor.
    """
    _num_spins(num_spins)
    _vector(sizes, "sizes", torch.int64)
    if not len(sizes):
        raise ValueError("No avalanches; a normalized size distribution is unresolved.")
    if ((sizes < 1) | (sizes > num_spins)).any():
        raise ValueError("Avalanche sizes must lie in 1..num_spins.")
    counts = torch.bincount(sizes, minlength=num_spins + 1)[1:]
    total = len(sizes)
    bins = paper_size_bins(num_spins)
    for row in bins:
        minimum, maximum = row["minimum_integer_size"], row["maximum_integer_size"]
        count = int(counts[minimum - 1 : maximum].sum())
        row.update(
            count=count,
            probability_mass=count / total,
            probability_density=count / total / row["integer_width"],
        )
    return {"counts": counts, "probability": counts.double() / total, "bins": bins, "total": total}
