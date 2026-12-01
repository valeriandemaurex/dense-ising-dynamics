"""Bounded memory arithmetic and equivalence to fully projected Euler steps."""

from dataclasses import replace

import pytest
import torch

from dense_ising_dynamics.dynamics import (
    AdaptiveEuler,
    BaselineSpinMemory,
    ForwardEuler,
    Recording,
    derivatives,
    search,
    simulate,
)
from dense_ising_dynamics.dynamics._integrators import _EulerStep
from dense_ising_dynamics.dynamics._model import _BoundSpinMemory

DTYPES = [torch.float32, torch.float64]
INTEGRATORS = [ForwardEuler(0.7), AdaptiveEuler(0.1, 0, 1e-12, 0.01, 0.7)]
MODEL = BaselineSpinMemory(chi=0.0, kappa=1.0, gamma=0.02, delta=0.04, zeta=0.0, eta=1.0, rho=0.0)


def coupling_batch(dtype, batch=2):
    return (
        torch.tensor([[0, 0.7, -0.4], [0.7, 0, 0.2], [-0.4, 0.2, 0]], dtype=dtype)
        .expand(batch, 3, 3)
        .clone()
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("step_limit", [0.1, 2.3, "largest"])
def test_guard_cutoff_and_mixed_configurations(dtype, adaptive, step_limit):
    j = coupling_batch(dtype)
    maximum = torch.finfo(dtype).max
    h = maximum if step_limit == "largest" else step_limit
    integrator = AdaptiveEuler(0.01, 0, 1e-12, 1e-4, h) if adaptive else ForwardEuler(h)
    step = integrator._bind(j, 3)
    # The realized, dtype-rounded step bound is what the update actually uses.
    assert torch.equal(step.max_step, j.new_tensor(h))
    cutoff = j.new_tensor(maximum / 8) / step.max_step.clamp_min(1)
    below = torch.nextafter(cutoff, j.new_tensor(0)).item()
    above = torch.nextafter(cutoff, j.new_tensor(torch.inf)).item()
    for rates, expected in (
        ([0, below], True),
        ([below, cutoff.item()], True),
        ([0, above], False),
    ):
        bound = replace(MODEL, gamma=rates, eta=0)._bind(j)
        assert bound.prepare_euler(step.max_step) is expected
        assert bound.memory_updates_bounded is expected


@pytest.mark.parametrize("dtype", DTYPES)
def test_guard_uses_effective_size_scaled_rate(dtype):
    j = coupling_batch(dtype)
    # gamma alone exceeds the cutoff; multiplying by N**(-eta) makes it safe.
    bound = replace(MODEL, gamma=torch.finfo(dtype).max / 4, eta=2)._bind(j)
    assert bound.prepare_euler(j.new_tensor(1))
    # A large size factor can instead make a small gamma unsafe.
    eta = -80.0 if dtype == torch.float32 else -645.0
    bound = replace(MODEL, gamma=1, eta=eta)._bind(j)
    assert not bound.prepare_euler(j.new_tensor(1))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("step_limit", [2.0, "largest"])
def test_update_at_guard_cutoff_stays_finite(dtype, adaptive, step_limit):
    maximum = torch.finfo(dtype).max
    h = maximum if step_limit == "largest" else step_limit
    j = torch.ones((1, 3, 3), dtype=dtype)
    j.diagonal(dim1=-2, dim2=-1).zero_()
    integrator = AdaptiveEuler(0.01, 0, 1e-12, h, h) if adaptive else ForwardEuler(h)
    r = (j.new_tensor(maximum / 8) / j.new_tensor(h)).item()
    p = replace(MODEL, gamma=r, eta=0, delta=-1, kappa=2)
    # Exactly cancel the spin force, isolating the large memory increment.
    state = {"spins": j.new_full((1, 3), 0.5), "memories": j * 0.5}
    bound = p._bind(j)
    assert bound.prepare_euler(integrator._bind(j, 3).max_step)
    result = simulate(j, model=p, integrator=integrator, num_steps=1, seed=0, initial_state=state)
    torch.testing.assert_close(result.state["memories"], j.unsqueeze(0), rtol=0, atol=0)
    # No false overflow report from search's still-active spin/energy checks.
    search(j, model=p, integrator=integrator, num_steps=1, seed=0, initial_state=state)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("integrator", INTEGRATORS)
@pytest.mark.parametrize("chi", [[0, 0], [0.3, -0.4], [0, -0.4]])
def test_multistep_matches_fully_projected_reference(dtype, integrator, chi, monkeypatch):
    j = coupling_batch(dtype)
    p = replace(MODEL, chi=chi, gamma=[0, 4], delta=[-1.2, 0.2], eta=0, rho=[0.5, -0.5])
    state = {
        "spins": torch.tensor(
            [[[1, -1, 0.3], [-1, 1, -0.8]], [[1, 1, -0.9], [-1, 0.5, 1]]], dtype=dtype
        ),
        "memories": torch.tensor([[0, 0, 1], [0, 0, 0.4], [1, 0.4, 0]], dtype=dtype)
        .expand(2, 2, 3, 3)
        .clone(),
    }
    options = {
        "model": p,
        "integrator": integrator,
        "num_steps": 12,
        "seed": 1,
        "initial_state": state,
        "recording": Recording(interval=1, spins="all", memories="all", discrete_energy=True),
    }
    actual = simulate(j, **options)
    monkeypatch.setattr(_BoundSpinMemory, "prepare_euler", lambda self, h: False)
    expected = simulate(j, **options)
    for name in state:
        torch.testing.assert_close(actual.state[name], expected.state[name], rtol=0, atol=0)
        torch.testing.assert_close(
            getattr(actual.history, name), getattr(expected.history, name), rtol=0, atol=0
        )
    torch.testing.assert_close(actual.time, expected.time, rtol=0, atol=0)
    torch.testing.assert_close(actual.history.discrete_energy, expected.history.discrete_energy)
    x = actual.state["memories"]
    assert torch.equal(x, x.transpose(-1, -2))
    assert not x.diagonal(dim1=-2, dim2=-1).count_nonzero()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("integrator", INTEGRATORS)
@pytest.mark.parametrize("batch,configs", [(1, 1), (3, 4)])
@pytest.mark.parametrize("safe", [True, False])
def test_memory_operations_only_omitted_when_proven(
    dtype, integrator, batch, configs, safe, monkeypatch
):
    j = coupling_batch(dtype, batch)
    gamma = [0.02] * configs
    if not safe:
        gamma[-1] = torch.finfo(dtype).max / 4
    p = replace(MODEL, chi=[0] * configs, gamma=gamma, eta=0)
    inside_step = False
    counts = {"isfinite": 0, "masked_fill_": 0, "clamp_": 0}
    original_advance = _EulerStep.advance

    def advance(self, model, state):
        nonlocal inside_step
        assert model.memory_updates_bounded is safe
        inside_step = True
        try:
            return original_advance(self, model, state)
        finally:
            inside_step = False

    monkeypatch.setattr(_EulerStep, "advance", advance)
    for name in counts:
        owner = torch if name == "isfinite" else torch.Tensor
        original = getattr(owner, name)

        def tracked(value, *args, _name=name, _original=original, **kwargs):
            if inside_step and value.ndim == 4:
                counts[_name] += 1
            return _original(value, *args, **kwargs)

        monkeypatch.setattr(owner, name, tracked)
    search(j, model=p, integrator=integrator, num_steps=3, seed=1)
    assert counts == {"isfinite": 0 if safe else 6, "masked_fill_": 0 if safe else 6, "clamp_": 3}
    counts.update({name: 0 for name in counts})
    simulate(j, model=p, integrator=integrator, num_steps=3, seed=1)
    # Fixed-budget simulation must not acquire search's numerical scans.
    assert counts == {"isfinite": 0, "masked_fill_": 0 if safe else 6, "clamp_": 3}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("integrator", INTEGRATORS)
@pytest.mark.parametrize("overflow", ["derivative", "update"])
def test_spin_overflow_still_detected_with_bounded_memories(dtype, integrator, overflow):
    j = torch.ones((1, 3, 3), dtype=dtype)
    j.diagonal(dim1=-2, dim2=-1).zero_()
    factor = 0.9 if overflow == "derivative" else 0.4
    p = replace(MODEL, kappa=torch.finfo(dtype).max * factor, gamma=0)
    if overflow == "update":
        integrator = (
            ForwardEuler(2)
            if isinstance(integrator, ForwardEuler)
            else replace(integrator, dt_min=2, dt_max=2)
        )
    assert p._bind(j).prepare_euler(integrator._bind(j, 3).max_step)
    with pytest.raises(FloatingPointError):
        search(
            j,
            model=p,
            integrator=integrator,
            num_steps=1,
            seed=0,
            initial_state={"spins": j.new_full((1, 3), 0.9), "memories": j.clone()},
        )


def test_standalone_derivatives_still_project_memory_boundaries():
    j = coupling_batch(torch.float64, 1)
    s = j.new_tensor([[1, 1, -1]])
    x = j.new_zeros((1, 3, 3))
    raw = derivatives(j, model=MODEL, spins=s, memories=x)
    projected = derivatives(j, model=MODEL, spins=s, memories=x, projected=True)
    assert (raw["memories"] < 0).any()
    assert (projected["memories"] >= 0).all()
