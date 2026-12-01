"""CPU checks of batching, cache lifetime, and energy precision contracts."""

from dataclasses import replace

import pytest
import torch

from dense_ising_dynamics.dynamics import (
    AdaptiveEuler,
    BaselineSpinMemory,
    ForwardEuler,
    Recording,
    _search,
    search,
)
from dense_ising_dynamics.dynamics._energy import quadratic_energy
from dense_ising_dynamics.dynamics._integrators import _EulerStep
from dense_ising_dynamics.dynamics._recording import _Recorder
from dense_ising_dynamics.instances import generate_wpe

MODEL = BaselineSpinMemory(chi=0.0, kappa=1.0, gamma=0.02, delta=0.04, zeta=0.0, eta=1.0, rho=0.0)


def couplings(batch, n, dtype):
    rng = torch.Generator(device="cpu").manual_seed(19)
    j = torch.randn((batch, n, n), generator=rng, dtype=dtype)
    j = (j + j.transpose(-1, -2)) / 2
    j.diagonal(dim1=-2, dim2=-1).zero_()
    return j


def edge_energy(j, s):
    """Independent edge sum in double, after rounding to the energy dtype."""
    s = s.to(dtype=j.dtype).double()
    return sum(
        -j[:, i, k].double() * s[..., i] * s[..., k]
        for i in range(j.shape[-1])
        for k in range(i + 1, j.shape[-1])
    )


@pytest.fixture
def matrix_calls(monkeypatch):
    calls = []
    original = torch.bmm

    def bmm(j, columns):
        calls.append((j.shape, columns.shape))
        return original(j, columns)

    def mm(*args, **kwargs):
        raise AssertionError("Numerical paths must not dispatch one matrix product per instance.")

    monkeypatch.setattr(torch, "bmm", bmm)
    monkeypatch.setattr(torch, "mm", mm)
    return calls


@pytest.mark.parametrize("batch,configs", [(1, 1), (5, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("discrete", [False, True])
def test_energy_batches_all_trajectories(batch, configs, dtype, discrete, matrix_calls):
    n = 5
    j = couplings(batch, n, dtype)
    # A noncontiguous configuration axis also exercises the matrix-column layout.
    s = torch.linspace(-0.9, 0.7, batch * configs * n, dtype=torch.float64)
    s = s.reshape(batch, configs, n).transpose(0, 1)
    if discrete:
        s = (s >= 0).to(torch.int8) * 2 - 1
    expected = edge_energy(j, s)
    actual = quadratic_energy(j, s)
    tol = 40 * torch.finfo(dtype).eps
    torch.testing.assert_close(actual.double(), expected, atol=tol, rtol=tol)
    assert actual.dtype == dtype and actual.shape == (configs, batch)
    assert matrix_calls == [((batch, n, n), (batch, n, configs))]


@pytest.mark.parametrize("batch,configs", [(1, 1), (5, 4)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_search_reuses_one_energy_cache(batch, configs, dtype, matrix_calls, monkeypatch):
    n, steps = 5, 3
    j = couplings(batch, n, dtype)
    original_energy, original_to = _search._discrete_energy, torch.Tensor.to
    seen, conversions = [], []

    def energy(cache, signs):
        seen.append(cache)
        assert cache.dtype == torch.float64 and cache.shape == (batch, n, n)
        return original_energy(cache, signs)

    def to(self, *args, **kwargs):
        if self is j:
            conversions.append((args, kwargs))
        return original_to(self, *args, **kwargs)

    monkeypatch.setattr(_search, "_discrete_energy", energy)
    monkeypatch.setattr(torch.Tensor, "to", to)
    result = search(
        j,
        model=replace(MODEL, chi=[0.0] * configs),
        integrator=AdaptiveEuler(0.01, 0.0, 1e-12, 1e-4, 0.5),
        num_steps=steps,
        seed=7,
        target_energy=torch.full((batch,), -1e9, dtype=torch.float64),
        time_metric="ode_time",
    )
    assert result.executed_steps == steps
    assert len(conversions) == 1 and len(seen) == steps + 1
    assert all(cache is seen[0] for cache in seen)
    assert (seen[0].data_ptr() == j.data_ptr()) == (dtype == torch.float64)
    # One force contraction per step, one energy contraction per checked state.
    assert matrix_calls == [((batch, n, n), (batch, n, configs))] * (2 * steps + 1)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("energy_dtype", [torch.float32, torch.float64])
def test_recorded_energies_batch_reordered_selections(
    state_dtype, energy_dtype, matrix_calls, monkeypatch
):
    batch, configs, n = 5, 4, 6
    j = couplings(batch, n, state_dtype)
    s = torch.linspace(-0.9, 0.9, configs * batch * n, dtype=state_dtype)
    state = {"spins": s.reshape(configs, batch, n)}
    selected_configs, selected_instances = [3, 0], [4, 1, 3]
    selected_j = j[selected_instances].to(dtype=energy_dtype)
    conversions = []
    original_to = torch.Tensor.to

    def to(self, *args, **kwargs):
        if self.ndim == 3 and self.shape[-2:] == (n, n):
            conversions.append(self.shape)
        return original_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to)
    recorder = _Recorder(
        Recording(
            1,
            continuous_energy=True,
            discrete_energy=True,
            configurations=selected_configs,
            instances=selected_instances,
            energy_dtype=energy_dtype,
            destination="cpu",
        ),
        j,
        state,
        2,
    )
    cache = recorder.energy_couplings
    torch.testing.assert_close(cache, selected_j, rtol=0, atol=0)
    expected_continuous, expected_discrete = [], []
    for step in range(3):
        selected_s = state["spins"][selected_configs][:, selected_instances]
        signs = (selected_s >= 0).to(torch.int8) * 2 - 1
        expected_continuous.append(edge_energy(selected_j, selected_s))
        expected_discrete.append(edge_energy(selected_j, signs))
        recorder.capture(state, torch.full((configs, batch), float(step), dtype=torch.float64))
        assert recorder.energy_couplings is cache
        state["spins"] = state["spins"] * -0.8 + 0.1
    tol = 40 * torch.finfo(energy_dtype).eps
    h = recorder.history
    torch.testing.assert_close(
        h.continuous_energy.double(), torch.stack(expected_continuous), atol=tol, rtol=tol
    )
    torch.testing.assert_close(
        h.discrete_energy.double(), torch.stack(expected_discrete), atol=tol, rtol=tol
    )
    assert h.configuration_indices.tolist() == selected_configs
    assert h.instance_indices.tolist() == selected_instances
    assert conversions == [(3, n, n)]
    assert matrix_calls == [((3, n, n), (3, n, 2))] * 6


def test_recording_allocates_energy_cache_only_when_needed():
    j = couplings(3, 5, torch.float64)
    state = {"spins": torch.zeros((4, 3, 5), dtype=torch.float64)}
    plain = _Recorder(Recording(1), j, state, 1)
    assert plain.energy_couplings is None
    recorded = _Recorder(Recording(1, discrete_energy=True), j, state, 1)
    assert recorded.energy_couplings is j


@pytest.mark.parametrize("batch", [1, 5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_wpe_diagnostics_reduce_whole_batch(batch, dtype, monkeypatch):
    squared_shapes = []
    original = torch.Tensor.square

    def square(self):
        squared_shapes.append(self.shape)
        assert self.dtype == torch.float64
        return original(self)

    monkeypatch.setattr(torch.Tensor, "square", square)
    generate_wpe(
        num_spins=7, batch_size=batch, num_constraints=4, seed=19, device="cpu", dtype=dtype
    )
    assert squared_shapes == [(batch, 7, 4)]


@pytest.mark.parametrize("chi,expected_calls", [([0.0, 0.0], 0), ([0.0, 0.3], 1), ([0.2, 0.3], 1)])
def test_zero_chi_skips_only_inactive_modulation(chi, expected_calls, monkeypatch):
    j = couplings(3, 5, torch.float64)
    bound = replace(MODEL, chi=chi)._bind(j)
    state = bound.initialize(7, None)
    calls = []
    original = torch.matmul

    def matmul(left, right):
        calls.append((left.shape, right.shape))
        return original(left, right)

    monkeypatch.setattr(torch, "matmul", matmul)
    bound.derivatives(state)
    assert len(calls) == expected_calls
    if calls:
        assert calls[0] == ((2, 3, 5, 5), (2, 3, 5, 1))


@pytest.mark.parametrize("batch,configs", [(1, 1), (5, 4)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "integrator", [ForwardEuler(0.1), AdaptiveEuler(0.01, 0, 1e-12, 1e-4, 0.5)]
)
def test_step_avoids_redundant_tensor_passes(batch, configs, dtype, integrator, monkeypatch):
    j = couplings(batch, 5, dtype)
    steps, inside_step = 0, False
    scans = {"before_clipping": 0, "after_clipping": 0}
    memory_ops = {"mul_": 0, "sub_": 0}
    offsets = []
    original_advance = _EulerStep.advance
    original_finite, original_addcmul = torch.isfinite, torch.addcmul

    def advance(self, model, state):
        nonlocal steps, inside_step
        steps += 1
        inside_step = True
        try:
            return original_advance(self, model, state)
        finally:
            inside_step = False

    def finite(value):
        if steps and value.shape == (configs, batch, 5):
            scans["before_clipping" if inside_step else "after_clipping"] += 1
        return original_finite(value)

    def addcmul(offset, product, signs, *, out):
        assert out is product  # Reuse the outer-product buffer.
        assert offset.shape == (configs, 1, 1, 1)
        offsets.append(offset)
        return original_addcmul(offset, product, signs, out=out)

    monkeypatch.setattr(_EulerStep, "advance", advance)
    monkeypatch.setattr(torch, "isfinite", finite)
    monkeypatch.setattr(torch, "addcmul", addcmul)
    for name in memory_ops:
        original = getattr(torch.Tensor, name)

        def tracked(value, *args, _name=name, _original=original, **kwargs):
            if inside_step and value.ndim == 4:
                memory_ops[_name] += 1
            return _original(value, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, name, tracked)
    search(
        j,
        model=replace(MODEL, chi=[0] * configs),
        integrator=integrator,
        num_steps=3,
        seed=1,
    )
    assert scans == {"before_clipping": 6, "after_clipping": 0}
    assert memory_ops == {"mul_": 3, "sub_": 0}
    assert len(offsets) == 3 and all(offset is offsets[0] for offset in offsets)
