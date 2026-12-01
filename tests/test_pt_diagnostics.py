"""Prescribed walker paths and independent acceptance/energy accounting."""

import pytest
import torch

from dense_ising_dynamics.parallel_tempering import (
    Recording,
    run_parallel_tempering,
    temperature_ladder,
)
from dense_ising_dynamics.parallel_tempering.core import _swap
from dense_ising_dynamics.parallel_tempering.diagnostics import Recorder, _Window


def test_round_trips_endpoint_labels_and_histograms():
    window = _Window(2, 3, 4, 16, "cpu", 0)
    slots = torch.arange(4).expand(2, -1).clone()
    positions = slots.clone()
    window.initialize(slots)
    for step in range(1, 17):
        left = torch.arange((step - 1) % 2, 3, 2)
        accepted = _swap(
            torch.zeros((2, 4)),
            torch.ones(4),
            slots,
            positions,
            left,
            torch.zeros((2, left.numel())),
        )
        window.exchange(step, left, accepted, slots)
        if step == 7:
            assert window.trip_count[0].tolist() == [1, 0, 0, 0]
            assert window.trip_sum[0, 0] == 7
    summary = window.summary(16)
    assert window.trip_count[0].tolist() == [2, 1, 1, 1]
    assert window.trip_sum[0].tolist() == [15, 8, 8, 8]
    assert summary["aggregate"]["round_trip_count"] == 10
    assert summary["aggregate"]["round_trip_min_steps"] == 7
    assert summary["aggregate"]["round_trip_max_steps"] == 8
    assert summary["aggregate"]["round_trip_mean_steps"] == pytest.approx(7.8)
    assert window.trip_histogram.sum() == window.trip_count.sum()
    flow = summary["aggregate"]["flow"]
    assert flow[0] == 1 and flow[-1] == 0


def test_unlabelled_flow_is_missing_and_attempt_rates_use_counts():
    window = _Window(3, 5, 4, 10, "cpu", 0)
    slots = torch.arange(4).expand(3, -1)
    window.initialize(slots)
    window.local(torch.tensor([[0, 1, 2, 3], [0, 2, 4, 5], [1, 2, 3, 4]]))
    window.exchange(1, torch.tensor([0, 2]), torch.zeros((3, 2), dtype=torch.bool), slots)
    aggregate = window.summary(1)["aggregate"]
    torch.testing.assert_close(
        aggregate["local_acceptance"], torch.tensor([1.0, 5.0, 9.0, 12.0], dtype=torch.float64) / 15
    )
    assert torch.isnan(aggregate["flow"][1:3]).all()
    assert aggregate["flow"][0] == 1 and aggregate["flow"][-1] == 0
    assert torch.isnan(aggregate["swap_acceptance"][1])
    assert torch.isnan(aggregate["round_trip_mean_steps"])


def test_burn_in_resets_transport_and_counts_exactly_between_snapshots():
    recorder = Recorder(
        Recording(interval=5, instance_ids=(1,), burn_in_steps=3), 2, 4, 4, 11, "cpu"
    )
    slots = torch.arange(4).expand(2, -1).clone()
    positions = slots.clone()
    recorder.initialize(slots)
    energies = []
    for step in range(1, 12):
        recorder.local(step, torch.full((2, 4), 2))
        left = torch.arange((step - 1) % 2, 3, 2)
        accepted = _swap(
            torch.zeros((2, 4)),
            torch.ones(4),
            slots,
            positions,
            left,
            torch.zeros((2, left.numel())),
        )
        recorder.exchange(step, left, accepted, slots)
        energy = torch.arange(8, dtype=torch.float64).reshape(2, 4) + step
        recorder.boundary(step, slots, energy)
        energies.append(energy.gather(1, slots))
        if step == 10:
            assert not recorder.windows[1].trip_count.any()
    summary = recorder.summaries(11)
    post = summary["post_burn_in"]["per_instance"]
    assert (post["local_attempted"] == 8 * 4).all()
    assert (post["local_accepted"] == 8 * 2).all()
    assert post["swap_attempted"][0].tolist() == [4, 4, 4]
    samples = torch.stack(energies[3:])
    torch.testing.assert_close(post["energy_mean"], samples.mean(0))
    torch.testing.assert_close(post["energy_variance"], samples.var(0, correction=0))
    aggregate = summary["post_burn_in"]["aggregate"]
    torch.testing.assert_close(aggregate["energy_std"], samples.flatten(0, 1).std(0, correction=0))
    # Walker 3 occupies cold at the reset (step 3), then hot at 7 and cold at 11.
    assert post["trip_count"][0].tolist() == [0, 0, 0, 1]


def test_statistics_independent_of_recording_frequency():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        kwargs = {
            "temperatures": temperature_ladder(4),
            "num_steps": 10,
            "seed": 2,
            "swap_interval": 2,
        }
        a = run_parallel_tempering(
            torch.zeros((2, 4, 4)), recording=Recording(1, (0,), 3), **kwargs
        )
        b = run_parallel_tempering(torch.zeros((2, 4, 4)), recording=Recording(7, (), 3), **kwargs)
        for window in ("whole_run", "post_burn_in"):
            for key, value in a.diagnostics[window]["aggregate"].items():
                other = b.diagnostics[window]["aggregate"][key]
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, other, equal_nan=True, atol=0, rtol=0)
                else:
                    assert value == other
        assert b.history["energy"].shape == (3, 0, 4)
    finally:
        torch.set_num_threads(original)
