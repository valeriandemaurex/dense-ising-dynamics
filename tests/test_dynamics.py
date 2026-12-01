"""Independent scientific and numerical checks for the baseline simulator."""

import itertools
from dataclasses import replace

import pytest
import torch

from dense_ising_dynamics.dynamics import (
    AdaptiveEuler,
    BaselineSpinMemory,
    ForwardEuler,
    Recording,
    _integrators,
    _model,
    _recording,
    derivatives,
    simulate,
)
from dense_ising_dynamics.instances import generate_gaussian_sk, generate_wpe


@pytest.fixture(
    params=[
        ("cpu", torch.float32),
        ("cpu", torch.float64),
        pytest.param(
            ("cuda", torch.float32),
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
        ),
        pytest.param(
            ("cuda", torch.float64),
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
        ),
    ],
    ids=["cpu-f32", "cpu-f64", "cuda-f32", "cuda-f64"],
)
def execution(request):
    device, dtype = request.param
    return {"device": torch.device(device), "dtype": dtype}


def parameters(**overrides):
    return BaselineSpinMemory(
        **(
            {
                "chi": 0.3,
                "kappa": 0.6,
                "gamma": 0.4,
                "delta": 0.1,
                "zeta": 0.2,
                "eta": 0.1,
                "rho": 0.0,
            }
            | overrides
        )
    )


def case(execution):
    j = generate_gaussian_sk(num_spins=4, batch_size=2, seed=45, **execution).couplings
    rng = torch.Generator(device=j.device).manual_seed(78)
    s = torch.rand((2, 2, 4), generator=rng, **execution).mul_(1.6).sub_(0.8)
    x = torch.rand((2, 2, 4, 4), generator=rng, **execution)
    x = x.triu(1) + x.triu(1).transpose(-1, -2)
    p = parameters(
        chi=[0.25, -0.4],
        kappa=[0.6, 0.2],
        gamma=[0.1, 0.4],
        delta=[0.2, -0.1],
        zeta=[0, 0.7],
        eta=[0.3, 0],
        rho=[0.5, -0.25],
    )
    return j, {"spins": s, "memories": x}, p


def reference_rates(j, state, p, projected=False):
    # Direct scalar edge sums, independent of all production tensor contractions.
    s, x = state["spins"].cpu().double(), state["memories"].cpu().double()
    j = j.cpu().double()
    force, memory = torch.zeros_like(s), torch.zeros_like(x)
    c_count, b_count, n = s.shape
    for c in range(c_count):

        def value(name, c=c):
            v = getattr(p, name)
            vector = isinstance(v, (list, tuple)) or isinstance(v, torch.Tensor) and v.ndim == 1
            return float(v[c] if vector else v)

        chi, kappa, gamma, delta, zeta, eta, rho = [
            value(k) for k in ("chi", "kappa", "gamma", "delta", "zeta", "eta", "rho")
        ]
        for b in range(b_count):
            for i in range(n):
                si = float(s[c, b, i])
                for k in range(n):
                    if i == k:
                        continue
                    coupling, sj, mem = float(j[b, i, k]), float(s[c, b, k]), float(x[c, b, i, k])
                    q = (coupling > 0) - (coupling < 0)
                    force[c, b, i] += coupling * (1 - chi * mem) * sj
                    force[c, b, i] -= kappa * n ** (-zeta) * si * abs(coupling) * mem
                    g = gamma * n ** (-eta) * (q * si * sj - delta * n ** (-rho))
                    memory[c, b, i, k] = (
                        0 if projected and ((mem == 0 and g < 0) or (mem == 1 and g > 0)) else g
                    )
                f = float(force[c, b, i])
                if projected and ((si == -1 and f < 0) or (si == 1 and f > 0)):
                    force[c, b, i] = 0
    return {"spins": force, "memories": memory}


def close(actual, expected, multiplier=40):
    tol = multiplier * torch.finfo(actual.dtype).eps
    torch.testing.assert_close(actual, expected.to(actual), atol=tol, rtol=tol)


@pytest.mark.parametrize("chi", [[0.0, 0.0], [0.25, -0.4], [0.0, -0.4]])
def test_derivatives_against_scalar_reference(execution, chi):
    j, state, p = case(execution)
    p = replace(p, chi=chi)
    for projected in (False, True):
        actual = derivatives(j, model=p, **state, projected=projected)
        expected = reference_rates(j, state, p, projected)
        for name in state:
            close(actual[name], expected[name])
            assert actual[name].dtype == j.dtype
            assert actual[name].device == j.device
            assert not actual[name].requires_grad
        assert torch.equal(actual["memories"], actual["memories"].transpose(-1, -2))
        assert torch.count_nonzero(actual["memories"].diagonal(0, -2, -1)) == 0


@pytest.mark.parametrize("n", [4, 16])
@pytest.mark.parametrize("tensor_exponent", [False, True])
def test_size_scaled_threshold_against_scalar_reference(execution, n, tensor_exponent):
    j = generate_gaussian_sk(num_spins=n, batch_size=2, seed=45, **execution).couplings
    s = torch.linspace(-1, 1, 6 * n, **execution).reshape(3, 2, n)
    x = torch.zeros((3, 2, n, n), **execution)
    # Include both memory bounds and interior values in the projection check.
    x[..., ::2, 1::2] = 1
    x[..., 1::2, ::2] = 1
    x[..., 0, 1] = x[..., 1, 0] = 0.5
    rho = [0, 0.5, -0.5]
    p = parameters(
        delta=[0.4, 1.2, -0.1], rho=torch.tensor(rho, **execution) if tensor_exponent else rho
    )
    state = {"spins": s, "memories": x}
    for projected in (False, True):
        actual = derivatives(j, model=p, **state, projected=projected)
        expected = reference_rates(j, state, p, projected)
        for name in state:
            close(actual[name], expected[name])


@pytest.mark.parametrize("rho,delta", [(0.5, 1.2), (-0.5, 0.3)])
@pytest.mark.parametrize(
    "integrator", [ForwardEuler(0.05), AdaptiveEuler(0.1, 0, 1e-12, 0.01, 0.2)]
)
def test_equal_effective_thresholds_give_equal_trajectories(execution, rho, delta, integrator):
    j, state, p = case(execution)
    p = replace(p, delta=delta, rho=rho)
    base = replace(p, delta=0.6, rho=0)
    options = {
        "integrator": integrator,
        "num_steps": 10,
        "seed": 0,
        "initial_state": state,
        "recording": Recording(1, spins="all", memories="all"),
    }
    actual = simulate(j, model=p, **options)
    expected = simulate(j, model=base, **options)
    for name in state:
        torch.testing.assert_close(
            getattr(actual.history, name), getattr(expected.history, name), rtol=0, atol=0
        )
    torch.testing.assert_close(actual.time, expected.time, rtol=0, atol=0)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("rho,coefficient", [(0, 1), (0.5, 2), (-0.5, 0.5)])
def test_effective_threshold_bounds(execution, sign, rho, coefficient):
    j = torch.zeros((1, 4, 4), **execution)
    p = parameters(delta=sign * coefficient, rho=rho)
    bound = p._bind(j)
    assert bound.threshold.item() == sign
    with pytest.raises(ValueError, match="Effective threshold.*N=4"):
        replace(p, delta=sign * coefficient * 1.001)._bind(j)
    with pytest.raises(ValueError, match="Effective threshold"):
        replace(p, delta=sign * coefficient * (1 + 1e-10))._bind(j)


@pytest.mark.parametrize("rho", [True, float("nan"), float("inf"), [], [[0]], -1e30])
def test_invalid_threshold_exponents(execution, rho):
    j = torch.zeros((1, 4, 4), **execution)
    with pytest.raises((TypeError, ValueError)):
        parameters(rho=rho)._bind(j)


def test_exponent_broadcasting_and_tensor_validation(execution):
    j = torch.zeros((1, 4, 4), **execution)
    bound = parameters(delta=1.2, rho=torch.tensor([0.5, 1], **execution))._bind(j)
    close(bound.threshold.flatten(), j.new_tensor([0.6, 0.3]))
    with pytest.raises(ValueError, match="configuration count"):
        parameters(delta=[0.1, 0.2], rho=[0, 0.5, 1])._bind(j)
    with pytest.raises(ValueError, match="device and dtype"):
        parameters(rho=torch.tensor([0, 1], device=j.device, dtype=torch.int64))._bind(j)


def test_zero_couplings_and_extreme_memory_thresholds(execution):
    j, state, p = case(execution)
    j[:, 0, 1] = j[:, 1, 0] = 0
    p = replace(p, gamma=[0, 0.4], delta=[-1, 1], rho=0)
    actual = derivatives(j, model=p, **state)
    expected = reference_rates(j, state, p)
    for name in state:
        close(actual[name], expected[name])
    assert not actual["memories"][0].count_nonzero()
    # A zero coupling has sign zero, but its memory still evolves with -delta.
    close(actual["memories"][1, :, 0, 1], j.new_full((2,), -0.4))


def test_projection_and_clipping_allow_inward_motion(execution):
    j = torch.tensor([[[0, 2], [2, 0]]], **execution)
    s = torch.tensor([[[1, 1]], [[1, -1]]], **execution)
    x = torch.tensor([[[[0, 1], [1, 0]]], [[[0, 0], [0, 0]]]], **execution)
    p = parameters(chi=[0, 0], kappa=0, gamma=1, delta=0, zeta=0, eta=0)
    rates = derivatives(j, model=p, spins=s, memories=x, projected=True)
    assert torch.equal(rates["spins"][0], torch.zeros_like(s[0]))
    close(rates["spins"][1], torch.tensor([[-2, 2.0]]))
    assert torch.count_nonzero(rates["memories"]) == 0
    inward = derivatives(
        j, model=p, spins=s, memories=1 - x - torch.eye(2, **execution), projected=True
    )
    assert inward["memories"][0, 0, 0, 1] > 0
    assert inward["memories"][1, 0, 0, 1] < 0
    result = simulate(
        j,
        model=p,
        integrator=ForwardEuler(2),
        num_steps=1,
        seed=0,
        initial_state={"spins": s, "memories": x},
    )
    close(result.state["spins"], torch.tensor([[[1, 1]], [[-1, 1.0]]]))
    assert result.state["memories"].min() >= 0
    assert result.state["memories"].max() <= 1


@pytest.mark.parametrize("kappa", [0.2, 0.5, 1.0, 1.7])
@pytest.mark.parametrize("rho", [0, 0.5])
def test_complemented_memory_gradient_rigidity_identity(execution, kappa, rho):
    j, state, _ = case(execution)
    s, x = state["spins"], state["memories"]
    rate, threshold, eta = 0.8, 0.3, 0.7
    p = parameters(
        chi=[1 - kappa] * 2,
        kappa=kappa,
        gamma=rate / 2,
        delta=(1 - 2 * threshold) * j.shape[-1] ** rho,
        zeta=0,
        eta=eta,
        rho=rho,
    )
    rhs = derivatives(j, model=p, **state)
    u = 1 - x
    q = j.sign()
    # Direct pairwise unsatisfaction formulation, independent of matrix products.
    f = (
        j * u * s.unsqueeze(-2)
        - kappa * j.abs() * (1 - u) * (s.unsqueeze(-1) - q * s.unsqueeze(-2))
    ).sum(dim=-1)
    du = (
        rate * j.shape[-1] ** (-eta) * ((1 - q * s.unsqueeze(-1) * s.unsqueeze(-2)) / 2 - threshold)
    )
    du.diagonal(0, -2, -1).zero_()
    close(rhs["spins"], f)
    close(rhs["memories"], -du)
    result = simulate(
        j, model=p, integrator=ForwardEuler(0.03), num_steps=1, seed=0, initial_state=state
    )
    close(result.state["spins"], (s + 0.03 * f).clamp(-1, 1))
    expected_x = 1 - (u + 0.03 * du).clamp(0, 1)
    expected_x.diagonal(0, -2, -1).zero_()
    close(result.state["memories"], expected_x)


@pytest.mark.parametrize(
    "integrator", [ForwardEuler(0.02), AdaptiveEuler(0.08, 0.4, 0.01, 0.005, 0.2)]
)
@pytest.mark.parametrize("chi", [[0.0, 0.0], [0.25, -0.4], [0.0, -0.4]])
@pytest.mark.parametrize("num_steps", [1, 8])
def test_evolution_and_actual_clock_against_reference(execution, integrator, chi, num_steps):
    j, state, p = case(execution)
    p = replace(p, chi=chi)
    expected = {name: value.clone() for name, value in state.items()}
    clock = torch.zeros((2, 2), device=j.device, dtype=torch.float64)
    for _ in range(num_steps):
        rates = reference_rates(j, expected, p, projected=True)
        rates = {k: v.to(j) for k, v in rates.items()}
        if isinstance(integrator, ForwardEuler):
            dt = j.new_full((2, 2), integrator.dt)
        else:
            # Scalar calculation per trajectory, then round to the simulation dtype.
            dt = j.new_empty((2, 2))
            for c, b in itertools.product(range(2), repeat=2):
                f = float(rates["spins"][c, b].abs().max())
                dt[c, b] = max(
                    integrator.dt_min,
                    min(
                        integrator.dt_max,
                        integrator.h0 * 4 ** (-integrator.nu) / (f + integrator.epsilon),
                    ),
                )
        for name, low in (("spins", -1), ("memories", 0)):
            step = dt[..., None] if name == "spins" else dt[..., None, None]
            expected[name] = (expected[name] + step * rates[name]).clamp(low, 1)
        clock += dt.double()
    result = simulate(
        j,
        model=p,
        integrator=integrator,
        num_steps=num_steps,
        seed=0,
        initial_state=state,
        accumulate_time=True,
    )
    for name in state:
        close(result.state[name], expected[name])
    assert result.time.dtype == torch.float64
    torch.testing.assert_close(
        result.time,
        clock,
        atol=1e-7 if j.dtype == torch.float32 else 1e-15,
        rtol=1e-6 if j.dtype == torch.float32 else 1e-14,
    )
    assert result.history is None


def test_adaptive_limits_projected_force_and_unscaled_limits(execution):
    j = torch.tensor([[[0, 2], [2, 0]]], **execution)
    initial = {"spins": torch.tensor([[[1, 1]], [[1, -1]], [[0.01, 0.01]]], **execution)}
    p = parameters(chi=[0, 0, 0], kappa=0, gamma=0)
    for nu in (0, 1):
        result = simulate(
            j,
            model=p,
            integrator=AdaptiveEuler(0.1, nu, 0.01, 0.04, 0.5),
            num_steps=1,
            seed=0,
            initial_state=initial,
            accumulate_time=True,
        )
        close(
            result.time.to(j.dtype),
            j.new_tensor([[0.5], [max(0.04, 0.1 * 2 ** (-nu) / 2.01)], [0.5]]),
        )
    # Very fast memories do not enter the spin-only controller.
    zero = torch.zeros_like(j)
    result = simulate(
        zero,
        model=parameters(gamma=1000, delta=-1),
        integrator=AdaptiveEuler(0.1, 0, 0.01, 0.01, 0.5),
        num_steps=1,
        seed=0,
        accumulate_time=True,
    )
    assert result.time.item() == 0.5
    assert result.state["memories"][0, 0, 0, 1] == 1


def test_euler_converges_to_exact_frozen_memory_flow(execution):
    j, state, p = case(execution)
    p = replace(p, gamma=0)
    j = j * 0.4
    state["spins"] *= 0.1
    s, x = state["spins"].double(), state["memories"].double()
    # With frozen memories the interior spin ODE is linear. Its matrix
    # exponential supplies an exact solution independent of Euler stepping.
    chi = s.new_tensor(p.chi)[:, None, None, None]
    damping = s.new_tensor(p.kappa) * 4 ** (-s.new_tensor(p.zeta))
    matrix = j.double() * (1 - chi * x)
    matrix -= torch.diag_embed(damping[:, None, None] * (j.double().abs() * x).sum(-1))
    exact = (torch.matrix_exp(matrix) @ s.unsqueeze(-1)).squeeze(-1)
    assert exact.abs().max() < 0.2  # No boundary crossing in this reference case.
    errors = []
    for steps in (16, 32, 64):
        result = simulate(
            j,
            model=p,
            integrator=ForwardEuler(1 / steps),
            num_steps=steps,
            seed=0,
            initial_state=state,
            accumulate_time=True,
        )
        assert result.state["spins"].abs().max() < 0.2
        assert torch.equal(result.state["memories"], state["memories"])
        assert torch.equal(result.time, torch.ones_like(result.time))
        errors.append(float((result.state["spins"].double() - exact).abs().max()))
    assert 1.8 < errors[0] / errors[1] < 2.2
    assert 1.8 < errors[1] / errors[2] < 2.2


@pytest.mark.parametrize(
    "integrator", [ForwardEuler(0.02), AdaptiveEuler(0.08, 0.4, 0.01, 0.005, 0.2)]
)
def test_trajectories_and_clocks_are_gauge_covariant(execution, integrator):
    j, state, p = case(execution)
    gauge = j.new_tensor([[1, -1, 1, -1], [-1, 1, 1, -1]])
    kwargs = {
        "model": p,
        "integrator": integrator,
        "num_steps": 25,
        "seed": 0,
        "accumulate_time": True,
    }
    original = simulate(j, initial_state=state, **kwargs)
    transformed = simulate(
        j * gauge.unsqueeze(-1) * gauge.unsqueeze(-2),
        initial_state={"spins": state["spins"] * gauge, "memories": state["memories"]},
        **kwargs,
    )
    close(transformed.state["spins"], original.state["spins"] * gauge)
    close(transformed.state["memories"], original.state["memories"])
    torch.testing.assert_close(transformed.time, original.time, rtol=0, atol=0)


@pytest.mark.parametrize(
    "integrator", [ForwardEuler(0.01), AdaptiveEuler(0.1, 0.2, 0.001, 0.002, 0.05)]
)
def test_batched_matches_separate_runs_and_preserves_inputs(execution, integrator):
    j, state, p = case(execution)
    original = {k: v.clone() for k, v in state.items()}
    saved_j = j.clone()
    result = simulate(
        j,
        model=p,
        integrator=integrator,
        num_steps=7,
        seed=16,
        initial_state=state,
        accumulate_time=True,
    )
    for c, b in itertools.product(range(2), repeat=2):
        params = {
            k: getattr(p, k)[c] for k in ("chi", "kappa", "gamma", "delta", "zeta", "eta", "rho")
        }
        single = simulate(
            j[b : b + 1],
            model=BaselineSpinMemory(**params),
            integrator=integrator,
            num_steps=7,
            seed=16,
            initial_state={k: v[c : c + 1, b : b + 1] for k, v in state.items()},
            accumulate_time=True,
        )
        for name in state:
            close(result.state[name][c, b], single.state[name][0, 0], multiplier=80)
        torch.testing.assert_close(
            result.time[c, b],
            single.time[0, 0],
            atol=1e-6 if j.dtype == torch.float32 else 1e-14,
            rtol=1e-6,
        )
    assert torch.equal(j, saved_j)
    for name in state:
        assert torch.equal(state[name], original[name])
        assert result.state[name].data_ptr() != state[name].data_ptr()
    assert torch.equal(result.state["memories"], result.state["memories"].transpose(-1, -2))


def test_seeded_shared_initialization_rng_isolation_and_zero_steps(execution):
    j, _, p = case(execution)
    cpu_rng = torch.random.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    kwargs = {"model": p, "integrator": ForwardEuler(0.1), "num_steps": 0, "seed": 79}
    a, b = simulate(j, **kwargs), simulate(j, **kwargs)
    different = simulate(j, **(kwargs | {"seed": 80}))
    assert a.time is None and a.history is None
    assert torch.equal(a.state["spins"], b.state["spins"])
    assert torch.equal(a.state["spins"][0], a.state["spins"][1])
    assert not torch.equal(a.state["spins"][0, 0], a.state["spins"][0, 1])
    assert not torch.equal(a.state["spins"], different.state["spins"])
    assert torch.count_nonzero(a.state["memories"]) == 0
    assert torch.equal(cpu_rng, torch.random.get_rng_state())
    for old, new in zip(cuda_rng, torch.cuda.get_rng_state_all() if cuda_rng else []):
        assert torch.equal(old, new)
    rng = torch.Generator(device=j.device).manual_seed(79)
    expected = torch.rand((2, 4), device=j.device, dtype=j.dtype, generator=rng) * 2 - 1
    assert torch.equal(a.state["spins"][0], expected)
    a.state["spins"][0].zero_()
    assert torch.equal(a.state["spins"][1], expected)


@pytest.mark.parametrize("flags", list(itertools.product((False, True), repeat=4)))
def test_independent_record_fields_and_unchanged_trajectories(execution, flags):
    j, state, p = case(execution)
    spin, memory, continuous, discrete = flags
    kwargs = {
        "model": p,
        "integrator": AdaptiveEuler(0.1, 0.2, 0.01, 0.001, 0.1),
        "num_steps": 5,
        "seed": 8,
        "initial_state": state,
    }
    options = Recording(
        interval=2,
        spins=[3, 0] if spin else None,
        memories=[(3, 1), (0, 2)] if memory else None,
        continuous_energy=continuous,
        discrete_energy=discrete,
        configurations=[1, 0],
        instances=[1],
        destination="cpu",
    )
    bare = simulate(j, **kwargs)
    timed = simulate(j, **kwargs, accumulate_time=True)
    recorded = simulate(j, **kwargs, recording=options)
    h = recorded.history
    assert h.steps.tolist() == [0, 2, 4, 5]
    assert h.time.shape == (4, 2, 1)
    assert h.configuration_indices.tolist() == [1, 0] and h.instance_indices.tolist() == [1]
    assert h.time.dtype == torch.float64 and h.time.device.type == "cpu"
    assert torch.count_nonzero(h.time[0]) == 0
    assert (h.time[1:] > h.time[:-1]).all()
    for name in state:
        assert torch.equal(bare.state[name], recorded.state[name])
        assert torch.equal(bare.state[name], timed.state[name])
    assert torch.equal(timed.time, recorded.time)
    assert (h.spins is not None) == spin and (h.memories is not None) == memory
    assert (h.continuous_energy is not None) == continuous
    assert (h.discrete_energy is not None) == discrete
    if spin:
        assert h.spin_indices.tolist() == [3, 0]
        assert h.spins.shape == (4, 2, 1, 2) and h.spins.dtype == j.dtype
        close(h.spins[-1, :, 0], recorded.state["spins"][[1, 0], 1][:, [3, 0]].cpu())
    if memory:
        assert h.memory_indices.tolist() == [[1, 3], [0, 2]]
        assert h.memories.shape == (4, 2, 1, 2) and h.memories.dtype == j.dtype
        close(h.memories[-1, :, 0, 0], recorded.state["memories"][[1, 0], 1, 1, 3].cpu())
    # Re-run to each sampled step and independently evaluate direct edge energies.
    for slot, step in enumerate(h.steps.tolist()):
        partial = simulate(j, **(kwargs | {"num_steps": step}), accumulate_time=True)
        assert torch.equal(h.time[slot, :, 0], partial.time[[1, 0], 1].cpu())
        for is_discrete, values in ((False, h.continuous_energy), (True, h.discrete_energy)):
            if values is None:
                continue
            assert values.dtype == torch.float64
            s = partial.state["spins"][[1, 0], 1].double()
            if is_discrete:
                s = torch.where(s >= 0, torch.ones_like(s), -torch.ones_like(s))
            energy = sum(
                -j[1, i, k].double() * s[:, i] * s[:, k] for i in range(4) for k in range(i + 1, 4)
            )
            torch.testing.assert_close(values[slot, :, 0], energy.cpu(), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("num_steps,expected", [(0, [0]), (1, [0, 1]), (4, [0, 2, 4])])
def test_initial_final_only_once_and_device_histories(execution, num_steps, expected):
    j, _, p = case(execution)
    result = simulate(
        j,
        model=p,
        integrator=ForwardEuler(0.01),
        num_steps=num_steps,
        seed=2,
        recording=Recording(interval=2, spins="all", memories="all"),
    )
    h = result.history
    assert h.steps.tolist() == expected
    assert h.spins.device == j.device and h.memories.device == j.device
    assert h.spins.shape == (len(expected), 2, 2, 4)
    assert h.memories.shape == (len(expected), 2, 2, 6)
    assert h.memory_indices.tolist() == [list(pair) for pair in itertools.combinations(range(4), 2)]
    expected_time = j.new_tensor(0.01).double() * num_steps
    torch.testing.assert_close(result.time, expected_time.expand(2, 2), rtol=0, atol=1e-17)
    snapshot = h.spins[-1].clone()
    result.state["spins"].zero_()
    assert torch.equal(h.spins[-1], snapshot)


def test_subset_counts_fractions_separate_seed_and_no_global_rng_changes(execution):
    j, _, p = case(execution)
    kwargs = {"model": p, "integrator": ForwardEuler(0.02), "num_steps": 3, "seed": 91}
    rng_state = torch.random.get_rng_state().clone()
    a = simulate(j, **kwargs, recording=Recording(1, spins=2, memories=0.2, seed=45))
    b = simulate(j, **kwargs, recording=Recording(1, spins=0.5, memories=2, seed=45))
    c = simulate(j, **kwargs, recording=Recording(1, spins=3, memories=0, seed=11))
    assert len(a.history.spin_indices) == 2 and len(a.history.memory_indices) == 2
    assert a.history.memory_indices.unique(dim=0).shape[0] == 2
    assert torch.equal(a.history.spin_indices, b.history.spin_indices)
    assert torch.equal(a.history.memory_indices, b.history.memory_indices)
    assert c.history.memories is None and c.history.memory_indices is None
    for name in a.state:
        assert torch.equal(a.state[name], b.state[name])
        assert torch.equal(a.state[name], c.state[name])
    assert torch.equal(rng_state, torch.random.get_rng_state())


def test_energy_arithmetic_precision_and_zero_sign(execution):
    j = torch.tensor([[[0, 1e8, 1], [1e8, 0, -1e8], [1, -1e8, 0]]], **execution)
    s = torch.ones((1, 3), **execution)
    for dtype in (torch.float32, torch.float64):
        result = simulate(
            j,
            model=parameters(),
            integrator=ForwardEuler(0.1),
            num_steps=0,
            seed=0,
            initial_state={"spins": s},
            recording=Recording(
                1, continuous_energy=True, discrete_energy=True, energy_dtype=dtype
            ),
        )
        h = result.history
        assert h.continuous_energy.dtype == dtype and h.discrete_energy.dtype == dtype
        if dtype == torch.float64:
            assert h.continuous_energy.item() == -1
            assert h.discrete_energy.item() == -1
    j = j[:, :2, :2].contiguous()
    result = simulate(
        j,
        model=parameters(),
        integrator=ForwardEuler(0.1),
        num_steps=0,
        seed=0,
        initial_state={"spins": torch.tensor([[0, -1]], **execution)},
        recording=Recording(1, continuous_energy=True, discrete_energy=True),
    )
    assert result.history.continuous_energy.item() == 0
    assert result.history.discrete_energy.item() == 1e8


def test_energy_dtype_does_not_change_discrete_spin_sign():
    j = torch.tensor([[[0, 1], [1, 0]]], dtype=torch.float64)
    result = simulate(
        j,
        model=parameters(),
        integrator=ForwardEuler(0.1),
        num_steps=0,
        seed=0,
        initial_state={"spins": torch.tensor([[-1e-300, 1]], dtype=torch.float64)},
        recording=Recording(1, discrete_energy=True, energy_dtype=torch.float32),
    )
    assert result.history.discrete_energy.item() == 1


def test_wpe_planted_energy_consistency(execution):
    batch = generate_wpe(num_spins=7, batch_size=2, alpha=0.75, seed=17, **execution)
    result = simulate(
        batch.couplings,
        model=parameters(),
        integrator=ForwardEuler(0.1),
        num_steps=0,
        seed=0,
        initial_state={"spins": batch.planted_spins.to(execution["dtype"])},
        recording=Recording(1, continuous_energy=True, discrete_energy=True),
    )
    torch.testing.assert_close(
        result.history.discrete_energy[0, 0], batch.planted_energy, rtol=1e-14, atol=1e-14
    )
    assert torch.equal(result.history.continuous_energy, result.history.discrete_energy)


def test_no_autograd_no_recording_and_no_host_sync_during_steps(execution, monkeypatch):
    j, state, p = case(execution)
    j.requires_grad_(True)
    for value in state.values():
        value.requires_grad_(True)
    original_advance = _integrators._EulerStep.advance

    def forbidden(*args, **kwargs):
        raise AssertionError("Unrecorded stepping must not synchronize or construct histories.")

    def checked_advance(self, model, current):
        assert not torch.is_grad_enabled()
        with monkeypatch.context() as patch:
            for method in ("item", "cpu", "tolist", "__bool__"):
                patch.setattr(torch.Tensor, method, forbidden)
            return original_advance(self, model, current)

    monkeypatch.setattr(_integrators._EulerStep, "advance", checked_advance)
    monkeypatch.setattr(_recording._Recorder, "__init__", forbidden)
    for integrator in (ForwardEuler(0.01), AdaptiveEuler(0.1, 0.2, 0.001, 0.002, 0.05)):
        result = simulate(
            j, model=p, integrator=integrator, num_steps=3, seed=0, initial_state=state
        )
        assert result.time is None and result.history is None
        for value in result.state.values():
            assert value.dtype == j.dtype and not value.requires_grad


def test_precision_guard_restores_settings_and_disables_autocast(execution, monkeypatch):
    j, state, p = case(execution)
    backend = torch.backends.cuda.matmul if j.is_cuda else torch.backends.mkldnn.matmul
    previous = backend.fp32_precision
    original = _model._BoundSpinMemory.derivatives
    seen = []

    def checked(self, current):
        assert backend.fp32_precision == "ieee"
        assert not torch.is_autocast_enabled(j.device.type)
        result = original(self, current)
        assert all(v.dtype == j.dtype for v in result.values())
        seen.append(True)
        return result

    monkeypatch.setattr(_model._BoundSpinMemory, "derivatives", checked)
    try:
        backend.fp32_precision = "tf32" if j.is_cuda else "bf16"
        policy = backend.fp32_precision
        with torch.autocast(j.device.type, dtype=torch.float16 if j.is_cuda else torch.bfloat16):
            simulate(
                j, model=p, integrator=ForwardEuler(0.01), num_steps=2, seed=0, initial_state=state
            )
            assert backend.fp32_precision == policy
            assert torch.is_autocast_enabled(j.device.type)
        with pytest.raises(ValueError):
            simulate(j, model=replace(p, chi=2), integrator=ForwardEuler(0.1), num_steps=0, seed=0)
        assert backend.fp32_precision == policy
    finally:
        backend.fp32_precision = previous
    assert len(seen) == 2


def test_euler_update_does_not_require_memory_variables():
    class Oscillator:
        def derivatives(self, state):
            return {"position": state["velocity"].clone(), "velocity": -state["position"]}

        def project_derivatives_(self, state, rates):
            pass

        def project_state_(self, state):
            pass

    state = {"position": torch.tensor([[[1.0]]]), "velocity": torch.tensor([[[2.0]]])}
    step = ForwardEuler(0.1)._bind(state["position"], 1)
    step.advance(Oscillator(), state)
    close(state["position"], torch.tensor([[[1.2]]]))
    close(state["velocity"], torch.tensor([[[1.9]]]))


@pytest.mark.parametrize(
    "field,value",
    [
        ("chi", 1.01),
        ("chi", True),
        ("chi", float("inf")),
        ("kappa", -1),
        ("gamma", -1),
        ("delta", 1.01),
        ("delta", -1.01),
        ("eta", float("nan")),
        ("zeta", float("inf")),
        ("gamma", []),
        ("gamma", [[1, 2]]),
        ("gamma", [True]),
        ("zeta", -1e300),
    ],
)
def test_invalid_parameters(field, value):
    j = torch.zeros((1, 2, 2), dtype=torch.float64)
    with pytest.raises((TypeError, ValueError)):
        simulate(
            j, model=parameters(**{field: value}), integrator=ForwardEuler(0.1), num_steps=0, seed=0
        )


@pytest.mark.parametrize(
    "integrator",
    [
        ForwardEuler(0),
        ForwardEuler(-1),
        ForwardEuler(True),
        ForwardEuler(float("inf")),
        ForwardEuler([0.1, 0.2]),
        ForwardEuler(1e-100),
        AdaptiveEuler(1, 0, 0, 0.1, 1),
        AdaptiveEuler(1, 0, 1, 2, 1),
        AdaptiveEuler(1, float("nan"), 1, 0.1, 1),
        AdaptiveEuler(1, 1e10, 1, 0.1, 1),
    ],
)
def test_invalid_integrators(integrator):
    with pytest.raises((TypeError, ValueError)):
        simulate(
            torch.zeros((1, 2, 2)), model=parameters(), integrator=integrator, num_steps=0, seed=0
        )


@pytest.mark.parametrize(
    "options",
    [
        Recording(0),
        Recording(True),
        Recording(1, destination="cuda"),
        Recording(1, energy_dtype=torch.float16),
        Recording(1, continuous_energy=1),
        Recording(1, spins=1),
        Recording(1, spins=True),
        Recording(1, spins=4),
        Recording(1, spins=-0.1),
        Recording(1, spins=float("nan")),
        Recording(1, spins="some"),
        Recording(1, spins=[0, 0]),
        Recording(1, spins=[0.5]),
        Recording(1, spins=[-1]),
        Recording(1, memories=[(0, 0)]),
        Recording(1, memories=[(0, 1), (1, 0)]),
        Recording(1, memories=[0, 1]),
        Recording(1, configurations=[]),
        Recording(1, instances=[1]),
        Recording(1, seed=True),
        Recording(1, configurations=[0, 0]),
    ],
)
def test_invalid_recording(options):
    with pytest.raises((TypeError, ValueError)):
        simulate(
            torch.zeros((1, 3, 3)),
            model=parameters(),
            integrator=ForwardEuler(0.1),
            num_steps=0,
            seed=0,
            recording=options,
        )


def test_input_validation_and_parameter_vectors(execution):
    j, state, p = case(execution)
    kwargs = {"model": p, "integrator": ForwardEuler(0.1), "num_steps": 0, "seed": 0}
    bad_j = [j[0], j[:, :2, :3], j.to(torch.int64), j.to(torch.float16), j.to_sparse()]
    nonfinite, asymmetric, diagonal = j.clone(), j.clone(), j.clone()
    nonfinite[0, 0, 1] = float("nan")
    asymmetric[0, 0, 1] += 1
    diagonal[0, 0, 0] = 1
    for value in bad_j + [nonfinite, asymmetric, diagonal]:
        with pytest.raises((TypeError, ValueError)):
            simulate(value, **kwargs)
    for override in (
        {"num_steps": -1},
        {"num_steps": True},
        {"seed": True},
        {"seed": 2**64},
        {"accumulate_time": 1},
        {"model": None},
        {"integrator": None},
        {"recording": True},
    ):
        with pytest.raises((TypeError, ValueError)):
            simulate(j, **(kwargs | override))
    for name in state:
        bad_state = state[name].clone()
        bad_state.flatten()[0] = 2
        for value in (bad_state, state[name].to(torch.float16), state[name][:, :1], [1]):
            with pytest.raises((TypeError, ValueError)):
                simulate(j, **kwargs, initial_state={name: value})
    with pytest.raises(ValueError):
        simulate(j, **kwargs, initial_state={"unexpected": state["spins"]})
    with pytest.raises(ValueError):
        simulate(j, **(kwargs | {"model": replace(p, chi=[0, 1, 1])}))
    with pytest.raises(ValueError):
        simulate(j, **(kwargs | {"model": replace(p, chi=torch.tensor([0, 1], dtype=torch.int64))}))
    model = parameters(chi=torch.tensor([0.1, 0.2], **execution))
    shared = {k: v[0] for k, v in state.items()}
    result = simulate(j, **(kwargs | {"model": model}), initial_state=shared)
    for name in state:
        assert torch.equal(result.state[name][0], shared[name])
        assert torch.equal(result.state[name][1], shared[name])
    if j.is_cuda:
        with pytest.raises(ValueError):
            simulate(j, **kwargs, initial_state={"spins": state["spins"].cpu()})


def test_clock_sums_actual_native_steps_without_affecting_states(execution, monkeypatch):
    j, state, p = case(execution)
    observed = []
    advance = _integrators._EulerStep.advance

    def capture(self, model, current):
        dt = advance(self, model, current)
        assert dt.dtype == j.dtype and dt.device == j.device
        assert all(v.dtype == j.dtype for v in current.values())
        observed.append(dt.clone())
        return dt

    monkeypatch.setattr(_integrators._EulerStep, "advance", capture)
    result = simulate(
        j,
        model=p,
        integrator=AdaptiveEuler(0.05, 0, 0.001, 0.001, 0.5),
        num_steps=6,
        seed=0,
        initial_state=state,
        recording=Recording(4),
    )
    clock = torch.zeros((2, 2), dtype=torch.float64, device=j.device)
    snapshots = [clock.clone()]
    for step, dt in enumerate(observed, 1):
        clock += dt.double()
        if step in (4, 6):
            snapshots.append(clock.clone())
    assert not torch.equal(observed[0], observed[-1])
    assert torch.equal(result.time, clock)
    assert torch.equal(result.history.time, torch.stack(snapshots))
    assert result.history.steps.tolist() == [0, 4, 6]


def test_memory_validation_and_noncontiguous_states(execution):
    j, state, p = case(execution)
    kwargs = {"model": p, "integrator": ForwardEuler(0.1), "num_steps": 0, "seed": 0}
    for index in ((0, 0, 0, 0), (0, 0, 0, 1)):
        invalid = state["memories"].clone()
        invalid[index] = 0.4
        with pytest.raises(ValueError, match="symmetric with zero diagonal"):
            simulate(j, **kwargs, initial_state={"memories": invalid})
    alternate = {
        "spins": state["spins"].transpose(0, 1).contiguous().transpose(0, 1),
        "memories": state["memories"].transpose(-1, -2),
    }
    kwargs["num_steps"] = 2
    base = simulate(j, **kwargs, initial_state=state)
    other = simulate(j.transpose(-1, -2), **kwargs, initial_state=alternate)
    for name in state:
        close(base.state[name], other.state[name])
    with pytest.raises(ValueError, match="chi must be <= 1"):
        simulate(j, **(kwargs | {"model": parameters(chi=1 + 1e-10)}))


def test_explicit_tensor_selections_and_parameter_sequences(execution):
    j, _, _ = case(execution)
    result = simulate(
        j,
        model=parameters(chi=range(2)),
        integrator=ForwardEuler(0.01),
        num_steps=0,
        seed=2,
        recording=Recording(
            1,
            spins=torch.tensor([2, 1], device=j.device),
            memories=torch.tensor([[3, 0]], device=j.device),
            configurations=torch.tensor([1], device=j.device),
        ),
    )
    assert result.history.spin_indices.tolist() == [2, 1]
    assert result.history.memory_indices.tolist() == [[0, 3]]
    assert result.history.spins.shape == (1, 1, 2, 2)
