"""Scientific reference checks for dense Ising instance generation."""

import itertools
import math
from dataclasses import fields

import pytest
import torch

from dense_ising_dynamics.instances import (
    IsingBatch,
    WPEBatch,
    generate_gaussian_sk,
    generate_wpe,
)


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
    if device == "cuda":
        device = torch.device("cuda", torch.cuda.current_device())
    return {"device": torch.device(device), "dtype": dtype}


def make_batch(ensemble, **kwargs):
    if ensemble == "sk":
        return generate_gaussian_sk(**kwargs)
    return generate_wpe(alpha=0.75, **kwargs)


@pytest.mark.parametrize("ensemble", ["sk", "wpe"])
def test_structure_repeatability_and_rng_isolation(execution, ensemble):
    cpu_state = torch.random.get_rng_state().clone()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    kwargs = dict(num_spins=9, batch_size=4, seed=29, **execution)
    batch = make_batch(ensemble, **kwargs)
    repeat = make_batch(ensemble, **kwargs)
    different = make_batch(ensemble, **(kwargs | {"seed": 30}))
    assert isinstance(batch, IsingBatch)
    assert batch.couplings.shape == (4, 9, 9)
    assert batch.couplings.device == execution["device"]
    assert batch.couplings.dtype == execution["dtype"]
    assert not batch.couplings.requires_grad
    assert torch.isfinite(batch.couplings).all()
    assert torch.equal(batch.couplings, batch.couplings.transpose(1, 2))
    assert torch.count_nonzero(batch.couplings.diagonal(dim1=1, dim2=2)) == 0
    assert not torch.equal(batch.couplings, different.couplings)
    assert not torch.equal(batch.couplings[0], batch.couplings[1])
    for field in fields(batch):
        actual, expected = getattr(batch, field.name), getattr(repeat, field.name)
        if isinstance(actual, torch.Tensor):
            assert torch.equal(actual, expected)
        else:
            assert actual == expected
    assert torch.equal(torch.random.get_rng_state(), cpu_state)
    for actual, expected in zip(torch.cuda.get_rng_state_all() if cuda_states else [], cuda_states):
        assert torch.equal(actual, expected)
    if ensemble == "sk":
        assert type(batch) is IsingBatch
        assert not hasattr(batch, "planted_energy")
    else:
        assert isinstance(batch, WPEBatch)
        assert batch.planted_spins.shape == (4, 9)
        assert batch.planted_spins.dtype == torch.int8
        assert batch.planted_spins.device == execution["device"]
        assert torch.all(batch.planted_spins.abs() == 1)
        for name in ("planted_energy", "analytic_planted_energy", "max_constraint_residual"):
            value = getattr(batch, name)
            assert value.shape == (4,)
            assert value.dtype == torch.float64
            assert value.device == execution["device"]
            assert torch.isfinite(value).all()


def test_sk_matches_independent_gaussian_draws(execution):
    n, b, seed = 7, 3, 101
    batch = generate_gaussian_sk(num_spins=n, batch_size=b, seed=seed, **execution)
    rng = torch.Generator(device=execution["device"]).manual_seed(seed)
    expected = torch.randn((b, n * (n - 1) // 2), generator=rng, **execution) / math.sqrt(n)
    row, col = torch.triu_indices(n, n, 1, device=execution["device"])
    torch.testing.assert_close(batch.couplings[:, row, col], expected, rtol=0, atol=0)


def test_sk_gaussian_moments_and_independence(execution):
    n, b = 8, 8192
    batch = generate_gaussian_sk(num_spins=n, batch_size=b, seed=761, **execution)
    row, col = torch.triu_indices(n, n, 1, device=execution["device"])
    x = batch.couplings[:, row, col].double() * math.sqrt(n)
    count = x.numel()
    # Six standard errors for Gaussian raw moments; E[X^4]=3, Var(X^4)=96.
    assert abs(x.mean().item()) < 6 / math.sqrt(count)
    assert abs(x.square().mean().item() - 1) < 6 * math.sqrt(2 / count)
    assert abs(x.pow(4).mean().item() - 3) < 6 * math.sqrt(96 / count)
    assert abs((x > 0).double().mean().item() - 0.5) < 6 * math.sqrt(0.25 / count)
    # Independent standard normals have E[XY]=0 and Var(XY)=1.
    # Seven standard errors allow for checking all distinct edge pairs.
    products = x.T @ x / b
    products.diagonal().zero_()
    assert products.abs().max().item() < 7 / math.sqrt(b)
    across_instances = (x[0::2, 0] * x[1::2, 0]).mean()
    assert abs(across_instances.item()) < 7 / math.sqrt(b // 2)
    assert x.mean(dim=1).abs().max() > 0.1  # no per-instance centering
    assert (x.square().mean(dim=1) - 1).abs().max() > 0.1


def test_wpe_ensemble_moments(execution):
    # Distributional checks independent of the generator's random draws/projector.
    n, m, b = 8, 5, 16384
    batch = generate_wpe(num_spins=n, batch_size=b, num_constraints=m, seed=1029, **execution)
    target = batch.planted_spins.double()
    edge = batch.couplings[:, 0, 1].double() * target[:, 0] * target[:, 1]
    rho = -1 / (n - 1)
    mean = m / (n * (n - 1))
    variance = m * (1 + rho**2) / n**2
    # The gauged coupling is a sum of M products of correlated unit Gaussians.
    excess_kurtosis = 6 * (1 + 6 * rho**2 + rho**4) / (m * (1 + rho**2) ** 2)
    assert abs(float(edge.mean()) - mean) < 6 * math.sqrt(variance / b)
    assert abs(float((edge - mean).square().mean()) - variance) < (
        6 * variance * math.sqrt((2 + excess_kurtosis) / b)
    )
    # -2(N-1) H(target) is chi-squared with M(N-1) degrees of freedom.
    variance = m / (2 * (n - 1))
    centered = batch.planted_energy + m / 2
    assert abs(float(centered.mean())) < 6 * math.sqrt(variance / b)
    assert abs(float(centered.square().mean()) - variance) < (
        6 * variance * math.sqrt((2 + 12 / (m * (n - 1))) / b)
    )


@pytest.mark.parametrize("n,m", [(2, 1), (5, 1), (6, 3), (6, 5), (6, 6), (5, 8)])
def test_wpe_projection_and_exhaustive_energy_identity(execution, n, m):
    b, seed = 2, 173
    batch = generate_wpe(num_spins=n, batch_size=b, num_constraints=m, seed=seed, **execution)
    rng = torch.Generator(device=execution["device"]).manual_seed(seed)
    z = torch.randn((b, n, m), generator=rng, **execution).double()
    # Independent dense projector in float64, not the generator's mean subtraction.
    projection = (
        torch.eye(n, device=z.device, dtype=torch.float64)
        - torch.ones((n, n), device=z.device, dtype=torch.float64) / n
    )
    w = math.sqrt(n / (n - 1)) * (projection @ z)
    target = batch.planted_spins.double()
    w = w * target.unsqueeze(2)
    expected_j = -(w @ w.transpose(1, 2)) / n
    expected_j.diagonal(dim1=1, dim2=2).zero_()
    atol = 32 * torch.finfo(execution["dtype"]).eps * (n + m)
    torch.testing.assert_close(batch.couplings.double(), expected_j, atol=atol, rtol=0)
    torch.testing.assert_close(
        batch.analytic_planted_energy, -w.square().sum(dim=(1, 2)) / (2 * n), atol=atol, rtol=0
    )
    assert batch.max_constraint_residual.max() < atol
    assert batch.requested_alpha is None
    assert batch.num_constraints == m
    assert batch.realized_alpha == m / n

    # Enumerate with a direct upper-triangle Hamiltonian, independently of bmm.
    states = torch.tensor(
        list(itertools.product((-1, 1), repeat=n)), device=z.device, dtype=torch.float64
    )
    energy = torch.zeros((b, len(states)), device=z.device, dtype=torch.float64)
    planted_energy = torch.zeros(b, device=z.device, dtype=torch.float64)
    for i in range(n):
        for j in range(i + 1, n):
            coupling = batch.couplings[:, i, j].double()
            energy -= coupling[:, None] * states[:, i] * states[:, j]
            planted_energy -= coupling * target[:, i] * target[:, j]
    torch.testing.assert_close(batch.planted_energy, planted_energy, atol=atol, rtol=0)
    gaps = energy - batch.planted_energy[:, None]
    expected_gaps = (states @ w).square().sum(dim=2) / (2 * n)
    torch.testing.assert_close(gaps, expected_gaps, atol=atol, rtol=0)
    assert gaps.min() >= -atol
    torch.testing.assert_close(energy.min(dim=1).values, batch.planted_energy, atol=atol, rtol=0)
    for index in range(b):
        for sign in (-1, 1):
            match = (states == sign * target[index]).all(dim=1)
            assert match.sum() == 1
            assert abs(gaps[index, match].item()) <= atol


def test_wpe_gauge_and_target_ownership(execution):
    kwargs = dict(num_spins=7, batch_size=3, num_constraints=5, seed=97, **execution)
    ones = torch.ones((3, 7), dtype=torch.int8)
    explicit = torch.tensor([[1, -1, 1, -1, 1, 1, -1]] * 3, dtype=torch.float64, requires_grad=True)
    original = explicit.detach().clone()
    base = generate_wpe(planted_spins=ones, **kwargs)
    gauged = generate_wpe(planted_spins=explicit, **kwargs)
    random = generate_wpe(**kwargs)
    rng = torch.Generator(device=execution["device"]).manual_seed(97)
    torch.randn((3, 7, 5), generator=rng, **execution)
    expected_target = (
        torch.randint(0, 2, (3, 7), generator=rng, device=execution["device"], dtype=torch.int8) * 2
        - 1
    )
    assert torch.equal(random.planted_spins, expected_target)
    for batch in (gauged, random):
        t = batch.planted_spins
        expected = base.couplings * t.unsqueeze(1) * t.unsqueeze(2)
        assert torch.equal(batch.couplings, expected)
        assert torch.equal(batch.planted_energy, base.planted_energy)
        assert torch.equal(batch.analytic_planted_energy, base.analytic_planted_energy)
        assert torch.equal(batch.max_constraint_residual, base.max_constraint_residual)
    assert torch.equal(gauged.planted_spins.cpu(), original.to(torch.int8))
    gauged.planted_spins[0, 0] *= -1
    assert torch.equal(explicit, original)
    integer_target = original.to(torch.int8).to(execution["device"])
    copied = generate_wpe(planted_spins=integer_target, **kwargs)
    assert copied.planted_spins.data_ptr() != integer_target.data_ptr()


@pytest.mark.parametrize("alpha,expected_m", [(0.001, 1), (0.3125, 3), (0.5, 4), (0.75, 6), (1, 8)])
def test_density_rounding_and_equivalent_constraint_count(execution, alpha, expected_m):
    kwargs = dict(num_spins=8, batch_size=2, seed=22, **execution)
    density = generate_wpe(alpha=alpha, **kwargs)
    count = generate_wpe(num_constraints=expected_m, **kwargs)
    assert density.requested_alpha == alpha
    assert density.num_constraints == expected_m
    assert density.realized_alpha == expected_m / 8
    assert torch.equal(density.couplings, count.couplings)
    assert torch.equal(density.planted_spins, count.planted_spins)


def test_native_construction_and_float64_diagnostics(execution, monkeypatch):
    original_randn, original_bmm = torch.randn, torch.bmm
    captured = {}
    backend = (
        torch.backends.cuda.matmul
        if execution["device"].type == "cuda"
        else torch.backends.mkldnn.matmul
    )
    monkeypatch.setattr(
        backend, "fp32_precision", "tf32" if execution["device"].type == "cuda" else "bf16"
    )
    previous = backend.fp32_precision

    def randn(*args, **kwargs):
        assert torch.device(kwargs["device"]) == execution["device"]
        assert kwargs["dtype"] == execution["dtype"]
        assert not torch.is_autocast_enabled(execution["device"].type)
        return original_randn(*args, **kwargs)

    def bmm(left, right):
        assert left.device == execution["device"]
        assert left.dtype == right.dtype == execution["dtype"]
        assert backend.fp32_precision == "ieee"
        assert not torch.is_autocast_enabled(execution["device"].type)
        captured["w"] = left.double().clone()
        return original_bmm(left, right)

    monkeypatch.setattr(torch, "randn", randn)
    monkeypatch.setattr(torch, "bmm", bmm)
    with torch.autocast(device_type=execution["device"].type):
        generate_gaussian_sk(num_spins=11, batch_size=3, seed=91, **execution)
        batch = generate_wpe(num_spins=11, batch_size=3, alpha=0.75, seed=91, **execution)
        assert torch.is_autocast_enabled(execution["device"].type)
    assert backend.fp32_precision == previous
    w = captured["w"]
    torch.testing.assert_close(
        batch.analytic_planted_energy, -w.square().sum((1, 2)) / 22, rtol=1e-14, atol=1e-14
    )
    torch.testing.assert_close(
        batch.max_constraint_residual, w.sum(1).abs().amax(1), rtol=0, atol=1e-14
    )
    t = batch.planted_spins.double()
    expected = -0.5 * torch.einsum("bi,bij,bj->b", t, batch.couplings.double(), t)
    torch.testing.assert_close(batch.planted_energy, expected, rtol=1e-14, atol=1e-14)


def test_precision_settings_restored_on_error(execution, monkeypatch):
    backend = (
        torch.backends.cuda.matmul
        if execution["device"].type == "cuda"
        else torch.backends.mkldnn.matmul
    )
    monkeypatch.setattr(
        backend, "fp32_precision", "tf32" if execution["device"].type == "cuda" else "bf16"
    )
    previous = backend.fp32_precision

    def fail(*args):
        assert backend.fp32_precision == "ieee"
        raise RuntimeError("simulated matmul failure")

    monkeypatch.setattr(torch, "bmm", fail)
    with pytest.raises(RuntimeError, match="simulated matmul failure"):
        generate_wpe(num_spins=3, batch_size=1, alpha=1, seed=0, **execution)
    assert backend.fp32_precision == previous


@pytest.mark.parametrize("ensemble", ["sk", "wpe"])
@pytest.mark.parametrize(
    "override",
    [
        {"num_spins": 1},
        {"num_spins": True},
        {"num_spins": 3.5},
        {"batch_size": 0},
        {"batch_size": -1},
        {"batch_size": True},
        {"batch_size": 2.5},
        {"dtype": torch.float16},
        {"dtype": torch.bfloat16},
        {"dtype": torch.int64},
        {"dtype": "float32"},
        {"seed": None},
        {"seed": True},
        {"seed": 1.5},
        {"seed": -(2**63) - 1},
        {"seed": 2**64},
        {"device": "mps"},
        {"device": "meta"},
        {"device": "cpu:1"},
        {"device": "invalid"},
        {"device": None},
        {"device": 0},
        {"device": "cuda:99999"},
    ],
)
def test_invalid_common_inputs(ensemble, override):
    kwargs = {"num_spins": 4, "batch_size": 2, "device": "cpu", "dtype": torch.float32, "seed": 1}
    with pytest.raises((TypeError, ValueError)):
        make_batch(ensemble, **(kwargs | override))


@pytest.mark.parametrize(
    "density",
    [
        {},
        {"alpha": 1, "num_constraints": 2},
        {"alpha": 0},
        {"alpha": -1},
        {"alpha": float("nan")},
        {"alpha": float("inf")},
        {"alpha": 1e308},
        {"alpha": True},
        {"alpha": "0.5"},
        {"num_constraints": 0},
        {"num_constraints": -1},
        {"num_constraints": 2.5},
        {"num_constraints": True},
    ],
)
def test_invalid_density(density):
    with pytest.raises((TypeError, ValueError)):
        generate_wpe(
            num_spins=4, batch_size=2, device="cpu", dtype=torch.float64, seed=1, **density
        )


@pytest.mark.parametrize(
    "target",
    [
        [[1, 1, 1]],
        torch.ones(3),
        torch.ones((2, 3)),
        torch.zeros((1, 3)),
        torch.tensor([[1.0, -1.0, float("nan")]]),
        torch.full((1, 3), float("inf")),
        torch.ones((1, 3), dtype=torch.bool),
        torch.ones((1, 3), dtype=torch.complex64),
        torch.ones((1, 3), device="meta"),
        torch.ones((1, 3)).to_sparse(),
    ],
)
def test_invalid_targets(target):
    with pytest.raises((TypeError, ValueError)):
        generate_wpe(
            num_spins=3,
            batch_size=1,
            num_constraints=2,
            device="cpu",
            dtype=torch.float32,
            seed=1,
            planted_spins=target,
        )
