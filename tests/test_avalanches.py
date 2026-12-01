"""Independent waiting-time, graph, and integer-probability reference cases."""

import math

import pytest
import torch

from dense_ising_dynamics.activity.avalanches import (
    group_avalanches,
    paired_waits,
    paper_size_bins,
    select_window,
    size_distribution,
)


def events(times, spins):
    return torch.tensor(times, dtype=torch.float64), torch.tensor(spins, dtype=torch.int64)


def direct_components(times, spins, window):
    groups = [{i} for i in range(len(times))]
    for i in range(len(times)):
        for j in range(i):
            if spins[i] != spins[j] and times[i] - times[j] <= window:
                a = next(g for g in groups if i in g)
                b = next(g for g in groups if j in g)
                if a is not b:
                    a.update(b)
                    groups.remove(b)
    return sorted(groups, key=min)


def check_reference(times, spins, window):
    time, spin = events(times, spins)
    other, same, excluded = paired_waits(time, spin)
    reference_other, reference_same = [], []
    censor = {key: 0 for key in excluded}
    for origin, label in zip(times, spins, strict=True):
        a = min(
            (t - origin for t, s in zip(times, spins, strict=True) if t >= origin and s != label),
            default=math.inf,
        )
        b = min(
            (t - origin for t, s in zip(times, spins, strict=True) if t > origin and s == label),
            default=math.inf,
        )
        if math.isfinite(a) and math.isfinite(b):
            reference_other.append(a)
            reference_same.append(b)
        else:
            key = (
                "missing_same_only"
                if math.isfinite(a)
                else ("missing_other_only" if math.isfinite(b) else "missing_both")
            )
            censor[key] += 1
    assert other.tolist() == reference_other
    assert same.tolist() == reference_same
    assert excluded == censor
    assert len(other) + sum(excluded.values()) == len(time)
    comp = group_avalanches(time, spin, window, num_spins=5, start=0, end=40)
    expected = direct_components(times, spins, window)
    actual = [
        set(torch.where(comp["membership"] == k)[0].tolist()) for k in range(len(comp["size"]))
    ]
    assert actual == expected
    assert comp["size"].tolist() == [len({spins[i] for i in g}) for g in expected]
    assert comp["flips"].tolist() == [len(g) for g in expected]
    assert comp["first"].tolist() == [min(times[i] for i in g) for g in expected]
    assert comp["last"].tolist() == [max(times[i] for i in g) for g in expected]
    assert comp["duration"].tolist() == [
        max(times[i] for i in g) - min(times[i] for i in g) for g in expected
    ]


@pytest.mark.parametrize(
    "times,spins",
    [
        ([], []),
        ([1], [0]),
        ([1, 3, 4], [0, 0, 0]),
        ([1, 1, 3, 4], [0, 1, 0, 1]),
        ([1, 2, 3, 4], [0, 1, 0, 0]),
        ([1, 1, 1, 4, 4, 9], [2, 0, 1, 1, 0, 2]),
    ],
)
def test_waits_and_graph_against_direct_reference(times, spins):
    for window in (0, 0.5, 1, 2, 10):
        check_reference(times, spins, window)


def test_random_sparse_graph_and_waits_with_simultaneous_order_permutations():
    generator = torch.Generator().manual_seed(11)
    for _ in range(25):
        raw = list(
            set(
                zip(
                    torch.randint(1, 30, (40,), generator=generator).tolist(),
                    torch.randint(0, 5, (40,), generator=generator).tolist(),
                    strict=True,
                )
            )
        )
        # Shuffle before sorting only by time, so equal-time spin order varies.
        raw = [raw[i] for i in torch.randperm(len(raw), generator=generator).tolist()]
        raw.sort(key=lambda item: item[0])
        times, spins = zip(*raw, strict=True)
        for window in (0, 1, 3, 9):
            check_reference(times, spins, window)


def pair(other, same):
    return torch.tensor(other, dtype=torch.float64), torch.tensor(same, dtype=torch.float64)


def test_pooled_cdf_counts_ties_and_zero_window():
    # Unequal paired-event counts distinguish pooling from equal-instance weighting.
    window, curve = select_window([pair([1, 1, 1], [2, 2, 2]), pair([10], [20]), pair([], [])])
    assert window == 1
    assert curve["time"].tolist() == [0, 1, 2, 10, 20]
    assert curve["other_count"].tolist() == [0, 3, 3, 4, 4]
    assert curve["same_count"].tolist() == [0, 0, 3, 3, 4]
    assert curve["count_difference"].tolist() == [0, 3, 0, 1, 0]
    assert select_window([pair([1, 3], [2, 4])])[0] == 1
    assert select_window([pair([0, 0], [1, 2])])[0] == 0


@pytest.mark.parametrize("pairs", [[], [pair([], [])], [pair([2], [1])], [pair([1], [1])]])
def test_unresolved_window_has_no_fallback(pairs):
    with pytest.raises(ValueError, match="unresolved"):
        select_window(pairs)


def test_transitive_components_distinct_spins_and_observation_boundaries():
    time, spin = events([1, 2, 3, 9, 9, 15], [0, 1, 0, 1, 2, 2])
    comp = group_avalanches(time, spin, 1, num_spins=3, start=0, end=15)
    assert comp["size"].tolist() == [2, 2, 1]
    assert comp["flips"].tolist() == [3, 2, 1]
    assert comp["duration"].tolist() == [2, 0, 0]
    assert comp["gap"].tolist() == [6, 6]
    assert comp["boundary"].tolist() == [True, False, True]
    # Same-spin events remain separate despite their short gap.
    time, spin = events([1, 2], [0, 0])
    comp = group_avalanches(time, spin, 10, num_spins=1, start=0, end=20)
    assert comp["size"].tolist() == [1, 1]
    assert comp["gap"].tolist() == [1]
    empty = group_avalanches(*events([], []), 0, num_spins=1, start=0, end=0)
    assert all(value.numel() == 0 for value in empty.values())


@pytest.mark.parametrize(
    "times,spins",
    [([2, 1], [0, 1]), ([1, 1], [0, 0]), ([1], [-1]), ([float("nan")], [0]), ([1], [])],
)
def test_invalid_events(times, spins):
    with pytest.raises(ValueError):
        paired_waits(*events(times, spins))


@pytest.mark.parametrize(
    "change",
    [
        {"num_spins": True},
        {"num_spins": 1.5},
        {"num_spins": 0},
        {"window": -1},
        {"window": float("inf")},
        {"window": True},
        {"start": float("nan")},
        {"end": float("inf")},
        {"start": 3, "end": 2},
        {"start": 1},
        {"end": 0.5},
    ],
)
def test_invalid_grouping_bounds(change):
    kwargs = {"window": 1, "num_spins": 2, "start": 0, "end": 2} | change
    with pytest.raises(ValueError):
        group_avalanches(*events([1], [0]), **kwargs)


def test_tensor_type_precision_and_range_validation():
    time, spin = events([1, 2], [0, 1])
    for bad_time, bad_spin in ((time.float(), spin), (time, spin.int()), (time[:, None], spin)):
        with pytest.raises(ValueError):
            paired_waits(bad_time, bad_spin)
    with pytest.raises(TypeError):
        paired_waits([1, 2], spin)
    with pytest.raises(ValueError, match="spin range"):
        group_avalanches(time, spin, 1, num_spins=1, start=0, end=3)
    for a, b in ((time.float(), time), pair([-1], [2]), pair([1], [0]), pair([1], [2, 3])):
        with pytest.raises(ValueError):
            select_window([(a, b)])


@pytest.mark.parametrize("num_spins", [1, 2, 10, 11, 14, 100, 200, 400, 800, 1600])
def test_integer_bins_partition_support_and_normalize(num_spins):
    result = size_distribution(torch.arange(1, num_spins + 1), num_spins=num_spins)
    bins = result["bins"]
    covered = [
        size
        for row in bins
        for size in range(row["minimum_integer_size"], row["maximum_integer_size"] + 1)
    ]
    assert covered == list(range(1, num_spins + 1))
    assert [row["integer_width"] for row in bins[: min(num_spins, 10)]] == [1] * min(num_spins, 10)
    for row in bins:
        assert row["count"] == row["integer_width"]
        assert row["plot_size"] == math.sqrt(
            row["minimum_integer_size"] * row["maximum_integer_size"]
        )
        assert row["probability_density"] == pytest.approx(1 / num_spins)
    assert sum(row["probability_mass"] for row in bins) == pytest.approx(1)
    assert sum(row["probability_density"] * row["integer_width"] for row in bins) == pytest.approx(
        1
    )
    assert torch.equal(result["counts"], torch.ones(num_spins, dtype=torch.int64))


def test_frozen_paper_edges_and_empty_bins():
    expected = [i + 0.5 for i in range(11)] + [
        13.5,
        16.5,
        20.5,
        26.5,
        33.5,
        41.5,
        52.5,
        66.5,
        83.5,
        100.5,
    ]
    bins = paper_size_bins(100)
    assert [row["lower_edge"] for row in bins] + [bins[-1]["upper_edge"]] == expected
    assert bins[-1]["minimum_integer_size"] == 84
    assert bins[-1]["maximum_integer_size"] == 100
    assert paper_size_bins(14)[-1]["minimum_integer_size"] == 11  # Do not isolate N.
    result = size_distribution(torch.tensor([1, 1, 2, 100]), num_spins=100)
    assert result["total"] == 4 and result["counts"].sum() == 4
    assert result["probability"][[0, 1, 99]].tolist() == [0.5, 0.25, 0.25]
    assert result["bins"][2]["probability_density"] == 0
    assert result["bins"][-1]["probability_density"] == pytest.approx(0.25 / 17)


@pytest.mark.parametrize("sizes", [[], [0], [-1], [11]])
def test_empty_or_invalid_size_distributions(sizes):
    with pytest.raises(ValueError):
        size_distribution(torch.tensor(sizes, dtype=torch.int64), num_spins=10)
