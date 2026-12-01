"""Scientific update, annealing, and cumulative-search contracts for dSB."""

import importlib
import math

import pytest
import torch

from dense_ising_dynamics.instances import generate_gaussian_sk, generate_wpe
from dense_ising_dynamics.simulated_bifurcation import DSB, Recording, State, search
from dense_ising_dynamics.simulated_bifurcation.model import BoundDSB

sm = importlib.import_module("dense_ising_dynamics.simulated_bifurcation.search")


def couplings(n=5, b=4, dtype=torch.float64, device="cpu"):
    return generate_gaussian_sk(
        num_spins=n, batch_size=b, dtype=dtype, device=device, seed=13
    ).couplings


def pairs(b=4):
    return torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64).expand(b, -1, -1).clone()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_update_matches_scalar_reference(dtype, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    j = couplings(dtype=dtype, device=device)
    generator = torch.Generator(device=device).manual_seed(9)
    x = torch.rand((2, 4, 5), generator=generator, dtype=dtype, device=device) * 2 - 1
    y = torch.rand((2, 4, 5), generator=generator, dtype=dtype, device=device) * 3 - 1.5
    x[0, 0, 0] = 0
    gains, h = (0.3, 0.9), 0.75
    pump = torch.tensor([0.2, 0.7], dtype=dtype, device=device)[:, None, None]
    active = torch.ones((2, 4), dtype=torch.bool, device=device)
    active[1, 3] = False
    actual, failed = DSB(gains).bind(j).advance(State(x, y), h, pump, active)
    ex, ey = x.clone(), y.clone()
    for c in range(2):
        for b in range(4):
            norm = math.sqrt(sum(float(j[b, i, k]) ** 2 for i in range(5) for k in range(5)) / 20)
            for i in range(5):
                if not active[c, b]:
                    continue
                field = sum(
                    float(j[b, i, k]) * (1 if x[c, b, k] > 0 else -1 if x[c, b, k] < 0 else 0)
                    for k in range(5)
                )
                v = float(y[c, b, i]) + h * (
                    -(1 - float(pump[c, 0, 0])) * float(x[c, b, i])
                    + gains[c] / (norm * math.sqrt(5)) * field
                )
                z = float(x[c, b, i]) + h * v
                ex[c, b, i], ey[c, b, i] = (math.copysign(1, z), 0) if abs(z) > 1 else (z, v)
    assert not failed
    torch.testing.assert_close(actual.positions, ex)
    torch.testing.assert_close(actual.momenta, ey)
    assert (actual.positions.abs() <= 1).all()


def test_strict_wall_and_force_zero_convention():
    model = DSB().bind(pairs(1))
    state = State(
        torch.zeros((1, 1, 2), dtype=torch.float64),
        torch.tensor([[[1.0, 2.0]]], dtype=torch.float64),
    )
    result, _ = model.advance(
        state, 1.0, torch.zeros((1, 1, 1)), torch.ones((1, 1), dtype=torch.bool)
    )
    torch.testing.assert_close(result.positions, torch.ones_like(state.positions))
    torch.testing.assert_close(result.momenta, torch.tensor([[[1.0, 0.0]]], dtype=torch.float64))
    initial = search(pairs(1), seed=1, num_steps=0, initial_state=state)
    assert initial.best_energy.item() == -1  # readout zero is +1, force zero is 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_normalization_and_inputs(dtype):
    j = couplings(dtype=dtype)
    original = j.clone()
    a = search(j, num_steps=40, seed=3, restart_interval=13)
    b = search(7 * j, num_steps=40, seed=3, restart_interval=13)
    torch.testing.assert_close(a.best_energy, b.best_energy / 7, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(j, original)
    with pytest.raises(ValueError, match="nonzero"):
        DSB().bind(torch.zeros_like(j))


@pytest.mark.parametrize(
    "interval,budget,expected",
    [
        (4, 10, [0, 0, 1 / 3, 2 / 3, 1, 0, 0, 1 / 3, 2 / 3, 1, 0, 0, 1 / 3]),
        (None, 3, [0, 0, 0.5, 1]),
        (8, 3, [0, 0, 1 / 7, 2 / 7]),
        (1, 2, [0, 0, 0, 0]),
        (None, 0, [0]),
    ],
)
def test_exact_pump_boundaries_and_truncation(interval, budget, expected):
    r = search(
        pairs(1),
        seed=1,
        num_steps=budget,
        restart_interval=interval,
        recording=Recording(1, (0,), 2, 2),
    )
    torch.testing.assert_close(r.history.pump[:, 0], torch.tensor(expected, dtype=torch.float64))
    assert r.executed_steps == budget
    assert r.restart_counts.item() == (
        0 if interval is None or budget == 0 else (budget - 1) // interval
    )
    assert r.trajectory_updates.item() == budget
    assert not r.history.reset[-1]
    if interval is not None and interval < budget:
        ix = r.history.reset.nonzero().flatten()
        assert (r.history.steps[ix] == r.history.steps[ix - 1]).all()
        assert (r.history.attempts[ix] == r.history.attempts[ix - 1] + 1).all()


@pytest.mark.parametrize("ensemble", ["wpe", "gaussian_sk"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mixed_schedules_match_individual_and_reordered(ensemble, dtype, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    args = {"num_spins": 8, "batch_size": 5, "seed": 4, "device": device, "dtype": dtype}
    batch = generate_wpe(**args, alpha=1) if ensemble == "wpe" else generate_gaussian_sk(**args)
    targets = (
        {}
        if ensemble == "gaussian_sk"
        else {"target_energy": batch.planted_energy, "planted_spins": batch.planted_spins}
    )
    intervals = (3, 7, None, 50)
    gains = (0.3, 0.5, 0.8, 0.6)
    kwargs = dict(num_steps=31, seed=7, stop_fraction=None, stop_check_interval=5, **targets)
    joint = search(batch.couplings, model=DSB(gains), restart_interval=intervals, **kwargs)
    order = (2, 0, 3, 1)
    reordered = search(
        batch.couplings,
        model=DSB(tuple(gains[i] for i in order)),
        restart_interval=tuple(intervals[i] for i in order),
        **kwargs,
    )
    for c in range(4):
        single = search(
            batch.couplings, model=DSB(gains[c]), restart_interval=intervals[c], **kwargs
        )
        for name in [
            "best_energy",
            "best_step",
            "restart_counts",
            "trajectory_updates",
            "first_hit_step",
            "first_hit_attempt",
        ]:
            value = getattr(joint, name)
            if value is not None:
                torch.testing.assert_close(value[c], getattr(single, name)[0])
                torch.testing.assert_close(value[c], getattr(reordered, name)[order.index(c)])


def test_compaction_preserves_starts_and_original_records():
    j = couplings(n=8, b=5)
    target = torch.tensor([1e6, -1e6, 1e6, -1e6, -1e6], dtype=torch.float64)
    kwargs = {
        "model": DSB((0.3, 0.7)),
        "num_steps": 37,
        "seed": 7,
        "restart_interval": (3, 8),
        "target_energy": target,
        "stop_fraction": None,
        "stop_check_interval": 2,
    }
    full = search(j, **kwargs)
    compact = search(j, retirement_interval=2, **kwargs)
    torch.testing.assert_close(compact.first_hit_step, full.first_hit_step)
    for name in ("best_energy", "best_step", "restart_counts"):
        torch.testing.assert_close(
            getattr(compact, name)[:, [1, 3, 4]], getattr(full, name)[:, [1, 3, 4]]
        )
    assert compact.remaining_instances == 3
    assert compact.trajectory_updates[:, 0].tolist() == [3, 8]
    assert compact.restart_counts[:, 0].tolist() == [0, 0]


def force_events(monkeypatch, hits):
    calls = 0

    def initialize(rng, b, n, reference):
        return State(
            torch.tensor([0.1, -0.1], dtype=reference.dtype, device=reference.device)
            .expand(b, 2)
            .clone(),
            torch.zeros((b, 2), dtype=reference.dtype, device=reference.device),
        )

    def advance(self, state, dt, pump, evolving, *, failure_details=False):
        nonlocal calls
        calls += 1
        x = state.positions.clone()
        x[..., 0] = 0.1
        x[..., 1] = -0.1
        for c, b, step in hits:
            if step == calls:
                x[c, b, 1] = 0.1
        return State(x, state.momenta), torch.zeros_like(
            evolving, dtype=torch.int8
        ) if failure_details else torch.tensor(False)

    monkeypatch.setattr(sm, "_initial_state", initialize)
    monkeypatch.setattr(BoundDSB, "advance", advance)


@pytest.mark.parametrize("mode,expected", [("pooled_any_member", 3), ("best_single_config", 8)])
def test_mixed_fraction_stopping_latches_transient_hits(monkeypatch, mode, expected):
    force_events(monkeypatch, [(0, 0, 2), (1, 1, 3), (0, 1, 8)])
    r = search(
        pairs(),
        model=DSB((0.3, 0.5)),
        num_steps=12,
        seed=1,
        restart_interval=(5, 7),
        target_energy=-torch.ones(4, dtype=torch.float64),
        stop_fraction=0.5,
        evaluation_mode=mode,
        stop_check_interval=1,
    )
    assert r.executed_steps == expected
    assert r.first_hit_step[0, 0] == 2
    assert r.first_hit_step[1, 1] == 3
    assert r.first_hit_time[0, 0] == 1.5


def test_restart_initial_solution_and_final_hit(monkeypatch):
    draws = 0

    def initialize(rng, b, n, reference):
        nonlocal draws
        draws += 1
        x = (
            torch.tensor([0.1, -0.1 if draws == 1 else 0.1], dtype=reference.dtype)
            .expand(b, n)
            .clone()
        )
        return State(x, torch.zeros_like(x))

    def identity(self, state, dt, pump, evolving, *, failure_details=False):
        return state, torch.tensor(False)

    monkeypatch.setattr(sm, "_initial_state", initialize)
    monkeypatch.setattr(BoundDSB, "advance", identity)
    r = search(
        pairs(1),
        num_steps=7,
        seed=1,
        restart_interval=3,
        target_energy=torch.tensor([-1.0], dtype=torch.float64),
        stop_fraction=None,
    )
    assert r.first_hit_step.item() == 3
    assert r.first_hit_attempt.item() == 1
    assert r.best_step.item() == 3
    force_events(monkeypatch, [(0, 0, 7)])
    r = search(
        pairs(1),
        num_steps=7,
        seed=1,
        restart_interval=3,
        target_energy=torch.tensor([-1.0], dtype=torch.float64),
    )
    assert r.first_hit_step.item() == 7
    assert r.first_hit_attempt.item() == 2


def test_nonfinite_intermediate_is_not_hidden_by_walls():
    j = torch.ones((1, 3, 3), dtype=torch.float32) - torch.eye(3)
    state = State(torch.ones((2, 1, 3)), torch.zeros((2, 1, 3)))
    r = search(
        j,
        model=DSB((0.5, 3e38)),
        num_steps=3,
        seed=1,
        dt=2,
        initial_state=state,
        failure_policy="disqualify",
    )
    assert r.valid_configurations.tolist() == [True, False]
    assert r.failure_step[1, 0] == 1
    assert r.failure_reason[1, 0] != 0
    assert r.trajectory_updates[0, 0] == 3
    with pytest.raises(FloatingPointError):
        search(j, model=DSB((0.5, 3e38)), num_steps=3, seed=1, dt=2, initial_state=state)


def test_recording_preserves_search_and_batched_interaction(monkeypatch):
    j = couplings()
    plain = search(j, model=DSB((0.3, 0.5)), num_steps=11, seed=2, restart_interval=4)
    calls = []
    original = torch.bmm

    def bmm(a, b):
        calls.append(tuple(b.shape))
        return original(a, b)

    monkeypatch.setattr(torch, "bmm", bmm)
    recorded = search(
        j,
        model=DSB((0.3, 0.5)),
        num_steps=11,
        seed=2,
        restart_interval=4,
        recording=Recording(2, (0,), 2, 2),
    )
    torch.testing.assert_close(recorded.best_energy, plain.best_energy)
    torch.testing.assert_close(recorded.best_step, plain.best_step)
    assert calls.count((4, 5, 2)) >= 11  # evolution and every-state energy are batched
    assert recorded.history.steps[-1] == 11


@pytest.mark.parametrize("interval", [0, -1, True, 1.5, (), (3,), (3, None, 5)])
def test_invalid_restart_intervals(interval):
    with pytest.raises((ValueError, TypeError)):
        search(pairs(1), model=DSB((0.3, 0.5)), num_steps=2, seed=1, restart_interval=interval)
