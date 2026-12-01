"""CAC common starts, event detection and retirement across repeated attempts."""

import importlib

import pytest
import torch

from dense_ising_dynamics.cac import CAC, Recording, State, search
from dense_ising_dynamics.cac.model import BoundCAC
from dense_ising_dynamics.instances import generate_wpe


@pytest.mark.parametrize(
    "interval,budget,count", [(None, 11, 0), (20, 11, 0), (3, 11, 3), (3, 9, 2), (1, 4, 3)]
)
def test_restart_counts_and_gaussian_initializations(interval, budget, count):
    batch = generate_wpe(
        num_spins=6, batch_size=3, alpha=1, seed=11, device="cpu", dtype=torch.float64
    )
    r = search(
        batch.couplings,
        num_steps=budget,
        seed=17,
        restart_interval=interval,
        initialization_std=0.02,
        recording=Recording(1, None, "all", "all"),
    )
    assert (r.restart_counts == count).all() and (r.trajectory_updates == budget).all()
    h = r.history
    assert h.steps[-1] == budget and not h.reset[-1]
    rng = torch.Generator().manual_seed(17)
    expected = torch.randn((3, 6), generator=rng, dtype=torch.float64) * 0.02
    torch.testing.assert_close(h.amplitudes[0, 0], expected, rtol=0, atol=0)
    for at in h.reset.nonzero().flatten():
        expected = torch.randn((3, 6), generator=rng, dtype=torch.float64) * 0.02
        torch.testing.assert_close(h.amplitudes[at, 0], expected, rtol=0, atol=0)
        assert h.steps[at] == h.steps[at - 1]
        assert (h.controls[at] == 1).all()


def test_mixed_restart_trajectories_match_standalone(monkeypatch):
    batch = generate_wpe(
        num_spins=6, batch_size=4, alpha=1, seed=11, device="cpu", dtype=torch.float64
    )
    original = BoundCAC.advance
    captured = []

    def capture(self, state, *args, **kwargs):
        result = original(self, state, *args, **kwargs)
        captured.append(State(result[0].amplitudes.clone(), result[0].controls.clone()))
        return result

    monkeypatch.setattr(BoundCAC, "advance", capture)
    search(
        batch.couplings,
        model=CAC(coupling_gain=(0.3, 0.7, 1.0)),
        num_steps=14,
        seed=17,
        restart_interval=(3, 7, None),
        initialization_std=0.02,
    )
    together = captured[:]
    for c, (gain, interval) in enumerate(zip((0.3, 0.7, 1.0), (3, 7, None), strict=True)):
        captured.clear()
        search(
            batch.couplings,
            model=CAC(coupling_gain=gain),
            num_steps=14,
            seed=17,
            restart_interval=interval,
            initialization_std=0.02,
        )
        for joint, single in zip(together, captured, strict=True):
            torch.testing.assert_close(joint.amplitudes[c], single.amplitudes[0])
            torch.testing.assert_close(joint.controls[c], single.controls[0])


def test_nonfinite_restart_disqualifies_only_resetting_candidate(monkeypatch):
    sm = importlib.import_module("dense_ising_dynamics.cac.search")
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)
    draws = 0

    def initialize(rng, b, n, reference, **kwargs):
        nonlocal draws
        draws += 1
        x = torch.full((b, n), 0.1 if draws == 1 else torch.inf, dtype=reference.dtype)
        return State(x, torch.ones_like(x))

    monkeypatch.setattr(sm, "_initial_state", initialize)
    r = search(
        j,
        model=CAC(pump=(0.2, 0.2)),
        num_steps=4,
        seed=1,
        restart_interval=(2, None),
        failure_policy="disqualify",
    )
    assert r.valid_configurations.tolist() == [False, True]
    assert r.failure_step.tolist() == [[2], [-1]]
    assert r.failure_reason.tolist() == [[1], [0]]
    assert r.trajectory_updates.tolist() == [[2], [4]]
    assert r.restart_counts.tolist() == [[1], [0]]
    assert torch.isfinite(r.best_energy).all()


def test_energy_failure_disqualifies_only_affected_candidate(monkeypatch):
    from dense_ising_dynamics import _sb_search

    original = _sb_search.quadratic_energy

    def energy(j, signs):
        result = original(j, signs)
        result[0, 1] = torch.inf
        return result

    monkeypatch.setattr(_sb_search, "quadratic_energy", energy)
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64).repeat(3, 1, 1)
    result = search(
        j,
        model=CAC(pump=(0.2, 0.2)),
        num_steps=5,
        seed=2,
        failure_policy="disqualify",
        retirement_interval=1,
    )
    assert result.valid_configurations.tolist() == [False, True]
    assert result.failure_step.tolist() == [[-1, 0, -1], [-1, -1, -1]]
    assert result.failure_reason.tolist() == [[0, 8, 0], [0, 0, 0]]
    assert result.trajectory_updates.tolist() == [[0, 0, 0], [5, 5, 5]]
    assert torch.isfinite(result.best_energy[1]).all()


@pytest.mark.parametrize("intervals", [3, (2, 3)])
def test_failure_after_compaction_preserves_original_instance_ids(monkeypatch, intervals):
    sm = importlib.import_module("dense_ising_dynamics.cac.search")
    hit_steps = torch.tensor([[2, 8, -1], [2, 5, 7]])
    step = 0
    active_sizes = []

    def initialize(rng, b, n, reference, **kwargs):
        x = reference.new_tensor([[0.1, -0.1]]).expand(b, n).clone()
        return State(x, torch.ones_like(x))

    def advance(self, state, dt, evolving, *, failure_details=False):
        nonlocal step
        step += 1
        active_sizes.append(self.couplings.shape[0])
        ids = self.couplings[:, 0, 1].long() - 1
        x = state.amplitudes.clone()
        x[..., 1] = torch.where(hit_steps[:, ids] == step, 0.1, -0.1)
        codes = torch.zeros_like(evolving, dtype=torch.int8)
        if step == 4:
            codes[0, ids == 2] = 1
        return State(x, state.controls), codes

    monkeypatch.setattr(sm, "_initial_state", initialize)
    monkeypatch.setattr(BoundCAC, "advance", advance)
    j = torch.zeros((3, 2, 2), dtype=torch.float64)
    j[:, 0, 1] = j[:, 1, 0] = torch.arange(1, 4, dtype=torch.float64)
    result = search(
        j,
        model=CAC(pump=(0.2, 0.2)),
        num_steps=9,
        seed=3,
        target_energy=-j[:, 0, 1],
        stop_fraction=None,
        restart_interval=intervals,
        stop_check_interval=1,
        failure_policy="disqualify",
        retirement_interval=1,
    )
    assert active_sizes[:4] == [3, 3, 3, 2]
    assert result.valid_configurations.tolist() == [False, True]
    assert result.failure_step.tolist() == [[-1, -1, 4], [-1, -1, -1]]
    assert result.failure_reason.tolist() == [[0, 0, 1], [0, 0, 0]]
    assert result.first_hit_step.tolist() == [[2, -1, -1], [2, 5, 7]]
    torch.testing.assert_close(result.best_energy[1], -j[:, 0, 1])


def test_every_update_hit_latches_across_recording_and_restarts(monkeypatch):
    sm = importlib.import_module("dense_ising_dynamics.cac.search")
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)

    def initialize(rng, b, n, reference, **kwargs):
        x = torch.tensor([[1.0, -1.0]], dtype=reference.dtype).expand(b, n).clone()
        return State(x, torch.ones_like(x))

    monkeypatch.setattr(sm, "_initial_state", initialize)
    step = 0

    def advance(self, state, *args, **kwargs):
        nonlocal step
        step += 1
        x = state.amplitudes.clone()
        x[..., 1] = 1 if step == 2 else -1
        return State(x, state.controls), torch.tensor(False)

    monkeypatch.setattr(BoundCAC, "advance", advance)
    r = search(
        j,
        num_steps=7,
        seed=1,
        restart_interval=3,
        target_energy=torch.tensor([-1.0], dtype=torch.float64),
        stop_fraction=None,
        recording=Recording(4, None, "all", "all"),
    )
    assert r.first_hit_step.item() == 2 and r.first_hit_attempt.item() == 0
    assert r.best_step.item() == 2 and r.best_energy.item() == -1
    assert 2 not in r.history.steps and r.restart_counts.item() == 2


def test_retirement_compaction_keeps_original_ids_and_random_starts():
    batch = generate_wpe(
        num_spins=6, batch_size=12, alpha=1, seed=19, device="cpu", dtype=torch.float64
    )
    args = {
        "model": CAC(coupling_gain=(0.3, 0.7)),
        "num_steps": 35,
        "seed": 23,
        "restart_interval": (3, 7),
        "target_energy": batch.planted_energy,
        "planted_spins": batch.planted_spins,
        "stop_fraction": None,
        "stop_check_interval": 1,
        "initialization_std": 0.02,
    }
    full = search(batch.couplings, **args)
    retired = search(batch.couplings, retirement_interval=1, **args)
    assert (retired.trajectory_updates <= full.trajectory_updates).all()
    assert (retired.trajectory_updates < full.trajectory_updates).any()
    torch.testing.assert_close(retired.first_hit_step, full.first_hit_step)
    torch.testing.assert_close(retired.best_energy, full.best_energy)
    torch.testing.assert_close(retired.first_hit_attempt, full.first_hit_attempt)


def test_finish_attempt_does_not_stop_on_a_disqualified_candidates_hit(monkeypatch):
    sm = importlib.import_module("dense_ising_dynamics.cac.search")
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)

    def initialize(rng, b, n, reference, **kwargs):
        # The healthy configuration remains in the antisymmetric mode and never
        # solves this ferromagnet, including after each restart.
        x = reference.new_tensor([[0.1, -0.1]]).expand(b, n).clone()
        return State(x, torch.ones_like(x))

    monkeypatch.setattr(sm, "_initial_state", initialize)
    x = j.new_tensor([[[5.0, 5.0]], [[0.1, -0.1]]])
    r = search(
        j,
        model=CAC(control_rate=(1.0, 0.05)),
        initial_state=State(x, torch.ones_like(x)),
        num_steps=7,
        seed=1,
        restart_interval=3,
        target_energy=j.new_tensor([-1.0]),
        finish_attempt=True,
        failure_policy="disqualify",
        stop_check_interval=1,
    )
    assert r.valid_configurations.tolist() == [False, True]
    assert r.first_hit_step.tolist() == [[0], [-1]]
    assert r.failure_step.tolist() == [[1], [-1]]
    assert r.executed_steps == 7 and r.stop_reason == "budget_exhausted"
    assert r.trajectory_updates.tolist() == [[1], [7]]
