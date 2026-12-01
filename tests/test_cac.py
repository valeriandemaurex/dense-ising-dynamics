"""Independent scientific checks for the constant-coefficient cubic CAC core."""

import math

import pytest
import torch

from dense_ising_dynamics.cac import CAC, Recording, State, search
from dense_ising_dynamics.cac.model import PARAMETERS
from dense_ising_dynamics.instances import generate_gaussian_sk, generate_wpe
from dense_ising_dynamics.simulated_bifurcation import DSB


def matrix(dtype=torch.float64, batch=1):
    return torch.tensor([[[0, 1, -2], [1, 0, 3], [-2, 3, 0]]], dtype=dtype).repeat(batch, 1, 1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_trajectory_against_scalar_forward_euler(dtype):
    j = matrix(dtype, 2)
    j[1] *= 2
    original = j.clone()
    parameters = [(-0.2, 0.3, 0.2, 0.05), (0.4, 0.8, 0.5, 0.1)]
    model = CAC(**{name: tuple(row[k] for row in parameters) for k, name in enumerate(PARAMETERS)})
    rng = torch.Generator().manual_seed(7)
    x = torch.randn((2, 2, 3), generator=rng, dtype=dtype) * 0.2
    e = torch.rand((2, 2, 3), generator=rng, dtype=dtype) + 0.8
    result = search(
        j,
        model=model,
        num_steps=9,
        seed=13,
        dt=0.02,
        restart_interval=None,
        initial_state=State(x, e),
        recording=Recording(1, None, "all", "all"),
    )
    expected_x, expected_e = [x.double()], [e.double()]
    for _ in range(9):
        old_x, old_e = expected_x[-1], expected_e[-1]
        next_x, next_e = torch.empty_like(old_x), torch.empty_like(old_e)
        for c, (p, g, a, beta) in enumerate(parameters):
            for b in range(2):
                rms = math.sqrt(
                    sum(float(j[b, i, k]) ** 2 for i in range(3) for k in range(3) if i != k) / 6
                )
                for i in range(3):
                    u, control = float(old_x[c, b, i]), float(old_e[c, b, i])
                    field = sum(float(j[b, i, k]) * float(old_x[c, b, k]) for k in range(3))
                    next_x[c, b, i] = u + 0.02 * (
                        (p - 1) * u - u**3 + g * control * field / (rms * math.sqrt(3))
                    )
                    next_e[c, b, i] = control + 0.02 * beta * (a - u * u) * control
        expected_x.append(next_x)
        expected_e.append(next_e)
    tolerance = 2e-7 if dtype == torch.float32 else 1e-14
    torch.testing.assert_close(
        result.history.amplitudes.double(), torch.stack(expected_x), rtol=tolerance, atol=tolerance
    )
    torch.testing.assert_close(
        result.history.controls.double(), torch.stack(expected_e), rtol=tolerance, atol=tolerance
    )
    torch.testing.assert_close(j, original, rtol=0, atol=0)
    torch.testing.assert_close(
        model.bind(j).gain,
        DSB(tuple(row[1] for row in parameters)).bind(j).gain,
        rtol=0,
        atol=0,
    )


def test_fixed_point_is_unclipped_and_controls_are_not_rescaled():
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)
    p, g, a, beta = 0.2, 0.7, 4.0, 0.05
    x = torch.full((1, 1, 2), math.sqrt(a), dtype=torch.float64)
    e = torch.full_like(x, (1 - p + a) * math.sqrt(2) / g)
    r = search(
        j,
        model=CAC(p, g, a, beta),
        num_steps=7,
        seed=2,
        dt=0.001,
        restart_interval=None,
        initial_state=State(x, e),
        recording=Recording(1, None, "all", "all"),
    )
    torch.testing.assert_close(r.history.amplitudes, x.expand(8, -1, -1, -1))
    torch.testing.assert_close(r.history.controls, e.expand(8, -1, -1, -1))
    assert (r.history.amplitudes > 1).all() and (r.history.controls > 1).all()


def test_fixed_point_jacobian_matches_amplitude_control_equations():
    j = matrix()
    p, g, a, beta = 0.2, 0.7, 0.2, 0.05
    k = j[0] / (math.sqrt(28 / 6) * math.sqrt(3))
    sigma = torch.tensor([1, -1, -1], dtype=torch.float64)
    x = sigma * math.sqrt(a)
    e = (1 - p + a) / (g * sigma * (k @ sigma))
    bound = CAC(p, g, a, beta).bind(j)
    evolving = torch.ones((1, 1), dtype=torch.bool)
    dt = 0.05

    def euler(values):
        state = State(values[:3].reshape(1, 1, 3), values[3:].reshape(1, 1, 3))
        updated, failed = bound.advance(state, dt, evolving)
        assert not failed
        return torch.cat((updated.amplitudes.flatten(), updated.controls.flatten()))

    point = torch.cat((x, e))
    torch.testing.assert_close(euler(point), point, rtol=0, atol=1e-15)
    # Independent analytic Jacobian at x_i^2 = A, with unequal controls.
    identity = torch.eye(3, dtype=torch.float64)
    jacobian = torch.cat(
        (
            torch.cat(
                ((p - 1 - 3 * a) * identity + g * torch.diag(e) @ k, g * torch.diag(k @ x)), dim=1
            ),
            torch.cat((-2 * beta * torch.diag(x * e), torch.zeros_like(k)), dim=1),
        ),
        dim=0,
    )
    observed = torch.autograd.functional.jacobian(euler, point)
    torch.testing.assert_close(
        observed, torch.eye(6, dtype=torch.float64) + dt * jacobian, rtol=0, atol=1e-15
    )


def test_forward_euler_converges_to_independent_rk4_reference():
    j = matrix()
    p, g, a, beta = 0.2, 0.7, 0.2, 0.05
    k = j[0] / math.sqrt(14)
    initial = torch.tensor([0.25, -0.4, 0.3, 0.8, 1.2, 1.4], dtype=torch.float64)

    def rhs(values):
        x, e = values[:3], values[3:]
        return torch.cat(((p - 1) * x - x**3 + g * e * (k @ x), beta * (a - x**2) * e))

    reference = initial.clone()
    h = 0.001
    for _ in range(2000):
        f1 = rhs(reference)
        f2 = rhs(reference + h * f1 / 2)
        f3 = rhs(reference + h * f2 / 2)
        f4 = rhs(reference + h * f3)
        reference += h * (f1 + 2 * f2 + 2 * f3 + f4) / 6
    errors = []
    for dt in (0.1, 0.05, 0.025):
        result = search(
            j,
            model=CAC(p, g, a, beta),
            num_steps=round(2 / dt),
            seed=1,
            dt=dt,
            restart_interval=None,
            initial_state=State(initial[:3].reshape(1, 1, 3), initial[3:].reshape(1, 1, 3)),
            recording=Recording(100, None, "all", "all"),
        )
        endpoint = torch.cat(
            (result.history.amplitudes[-1].flatten(), result.history.controls[-1].flatten())
        )
        errors.append(float(torch.linalg.vector_norm(endpoint - reference)))
    assert 1.8 < errors[0] / errors[1] < 2.2
    assert 1.8 < errors[1] / errors[2] < 2.2


def test_high_pump_can_lose_feedback_without_a_numerical_failure():
    # At the zero-control boundary p > 1+A supports arbitrary signs with
    # x^2=p-1. Approach it with strictly positive, small controls: the state
    # stays finite while e decays rather than restoring the target amplitude.
    p, a, beta, dt, steps = 2.0, 0.2, 0.05, 0.05, 1000
    x = matrix().new_tensor([[[1.0, 1.0, -1.0]]])
    e = torch.full_like(x, 1e-12)
    r = search(
        matrix(),
        model=CAC(pump=p, target_squared_amplitude=a, control_rate=beta),
        initial_state=State(x, e),
        num_steps=steps,
        seed=1,
        dt=dt,
        restart_interval=None,
        failure_policy="disqualify",
        recording=Recording(steps, None, "all", "all"),
    )
    assert r.valid_configurations.item()
    torch.testing.assert_close(r.history.amplitudes[-1], x, rtol=0, atol=1e-12)
    expected = e * (1 + dt * beta * (a - (p - 1))) ** steps
    torch.testing.assert_close(r.history.controls[-1], expected, rtol=1e-10, atol=0)
    assert (r.history.controls[-1] < e / 5).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gauge_covariance_and_positive_matrix_rescaling(dtype):
    j = matrix(dtype, 2)
    x = torch.tensor([[[0.2, -0.3, 0.4], [-0.1, 0.2, 0.3]]], dtype=dtype)
    e = torch.ones_like(x)
    gauge = torch.tensor([[1, -1, 1], [-1, -1, 1]], dtype=dtype)
    kwargs = {
        "seed": 11,
        "num_steps": 31,
        "restart_interval": None,
        "recording": Recording(1, None, "all", "all"),
    }
    plain = search(j, initial_state=State(x, e), **kwargs)
    gauged = search(
        j * gauge[:, :, None] * gauge[:, None, :], initial_state=State(x * gauge, e), **kwargs
    )
    scaled = search(8 * j, initial_state=State(x, e), **kwargs)
    torch.testing.assert_close(gauged.history.amplitudes, plain.history.amplitudes * gauge)
    torch.testing.assert_close(gauged.history.controls, plain.history.controls)
    torch.testing.assert_close(scaled.history.amplitudes, plain.history.amplitudes)
    torch.testing.assert_close(scaled.history.controls, plain.history.controls)
    torch.testing.assert_close(gauged.best_energy, plain.best_energy)
    torch.testing.assert_close(scaled.best_energy / 8, plain.best_energy)


@pytest.mark.parametrize(
    "change",
    [
        {"pump": float("nan")},
        {"coupling_gain": 0},
        {"control_rate": -1},
        {"target_squared_amplitude": 0},
        {"pump": True},
        {"pump": (1, 2), "coupling_gain": (1, 2, 3)},
    ],
)
def test_invalid_parameters(change):
    with pytest.raises((ValueError, TypeError)):
        CAC(**change).bind(matrix())


def test_parameter_broadcast_and_input_validation():
    bound = CAC(pump=(-2, 2)).bind(matrix())
    assert bound.count == 2
    with pytest.raises(ValueError):
        CAC().bind(torch.zeros_like(matrix()))
    with pytest.raises(ValueError):
        search(
            matrix(),
            num_steps=0,
            seed=1,
            initial_state=State(
                torch.ones((1, 1, 3), dtype=torch.float64),
                torch.zeros((1, 1, 3), dtype=torch.float64),
            ),
        )
    for change in (
        {"dt": None},
        {"initialization_std": 0},
        {"initialization_std": 1e-100, "couplings": matrix(torch.float32)},
    ):
        j = change.get("couplings", matrix())
        with pytest.raises(ValueError):
            search(j, num_steps=0, seed=1, **{k: v for k, v in change.items() if k != "couplings"})


def test_failure_freezes_whole_candidate_and_preserves_other_candidate():
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64).repeat(2, 1, 1)
    x = torch.full((2, 2, 2), 0.1, dtype=torch.float64)
    x[0, 0] = 5
    e = torch.ones_like(x)
    model = CAC(pump=(0.2, 0.2), control_rate=1)
    bound = model.bind(j)
    updated, codes = bound.advance(
        State(x, e), 0.05, torch.ones((2, 2), dtype=torch.bool), failure_details=True
    )
    assert codes.tolist() == [[4, 0], [0, 0]]
    torch.testing.assert_close(updated.amplitudes[0], x[0])
    torch.testing.assert_close(updated.controls[0], e[0])
    with pytest.raises(FloatingPointError, match="nonpositive"):
        search(
            j, model=model, num_steps=1, seed=1, initial_state=State(x, e), stop_check_interval=1
        )
    r = search(
        j,
        model=model,
        num_steps=4,
        seed=1,
        initial_state=State(x, e),
        failure_policy="disqualify",
        target_energy=torch.tensor([-1.0, -1.0], dtype=torch.float64),
        stop_fraction=None,
    )
    assert r.valid_configurations.tolist() == [False, True]
    assert r.failure_step[0].tolist() == [1, -1]
    assert r.failure_reason[0].tolist() == [4, 0]
    assert r.first_hit_step[0].tolist() == [
        0,
        0,
    ]  # retained diagnostics cannot make candidate valid
    from dense_ising_dynamics.cac.tuning import metrics

    records = {
        name: getattr(r, name)
        for name in (
            "best_energy",
            "valid_configurations",
            "first_hit_step",
            "failure_step",
            "failure_reason",
        )
    }
    scores = metrics(records, ensemble="wpe", num_nodes=2, budget=4)
    assert scores[0]["objective"] is None and scores[1]["valid"]


@pytest.mark.parametrize("x,e,code", [(1e300, 1.0, 7), (0.0, 1e308, 2)])
def test_nonfinite_failure_bits(x, e, code):
    bound = CAC(target_squared_amplitude=4, control_rate=10).bind(matrix())
    state = State(
        torch.full((1, 1, 3), x, dtype=torch.float64), torch.full((1, 1, 3), e, dtype=torch.float64)
    )
    _, codes = bound.advance(state, 1, torch.ones((1, 1), dtype=torch.bool), failure_details=True)
    assert codes.item() == code


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("ensemble", ["wpe", "gaussian_sk"])
def test_measurements_against_exhaustive_unordered_edge_energies(dtype, ensemble):
    n, b = 6, 4
    kwargs = {"num_spins": n, "batch_size": b, "seed": 19, "device": "cpu", "dtype": dtype}
    batch = generate_wpe(**kwargs, alpha=1) if ensemble == "wpe" else generate_gaussian_sk(**kwargs)
    target = (
        {"target_energy": batch.planted_energy, "planted_spins": batch.planted_spins}
        if ensemble == "wpe"
        else {}
    )
    r = search(
        batch.couplings,
        model=CAC(coupling_gain=(0.3, 0.8)),
        num_steps=29,
        seed=23,
        restart_interval=11,
        stop_fraction=None,
        recording=Recording(1, None, "all", "all"),
        **target,
    )
    h = r.history
    weights = 2 ** torch.arange(n)
    spins = ((torch.arange(2**n)[:, None] // weights) % 2) * 2 - 1
    table = torch.zeros((b, 2**n), dtype=torch.float64)
    for i in range(n):
        for k in range(i + 1, n):
            table -= batch.couplings[:, i, k].double()[:, None] * spins[:, i] * spins[:, k]
    codes = ((h.amplitudes >= 0).long() * weights).sum(-1)
    observed = table[torch.arange(b), codes]
    torch.testing.assert_close(h.discrete_energy, observed, rtol=0, atol=1e-14)
    best, first = observed.min(0)
    torch.testing.assert_close(r.best_energy, best, rtol=0, atol=1e-14)
    torch.testing.assert_close(r.best_step, h.steps[first])
    torch.testing.assert_close(h.best_energy, observed.cummin(0).values, rtol=0, atol=1e-14)
    torch.testing.assert_close(r.best_time, r.best_step.double() * 0.05)
    assert (r.restart_counts == 2).all() and h.steps[h.reset].tolist() == [11, 22]
    assert (h.controls[h.reset] == 1).all()
    if ensemble == "wpe":
        successful = observed - batch.planted_energy < 1e-7
        solved, first = successful.any(0), successful.long().argmax(0)
        torch.testing.assert_close(r.first_hit_step, torch.where(solved, h.steps[first], -1))
        torch.testing.assert_close(r.first_hit_attempt, torch.where(solved, h.attempts[first], -1))
    else:
        assert r.first_hit_step is None


@pytest.mark.parametrize("factor,hit", [(0.5, True), (1, False), (-2, True)])
def test_strict_tolerance_and_zero_readout(factor, hit):
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)
    tol = 2**-20
    r = search(
        j,
        num_steps=0,
        seed=1,
        initial_state=State(
            torch.zeros((1, 1, 2), dtype=torch.float64), torch.ones((1, 1, 2), dtype=torch.float64)
        ),
        target_energy=torch.tensor([-1 - factor * tol], dtype=torch.float64),
        energy_tolerance=tol,
    )
    assert r.first_hit_step.item() == (0 if hit else -1)
    assert r.best_energy.item() == -1 and r.restart_counts.item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_trajectory_parity():
    j = matrix()
    x = torch.tensor([[[0.1, -0.2, 0.3]]], dtype=torch.float64)
    kwargs = {
        "num_steps": 13,
        "seed": 1,
        "restart_interval": None,
        "recording": Recording(1, None, "all", "all"),
    }
    cpu = search(j, initial_state=State(x, torch.ones_like(x)), **kwargs)
    gpu = search(j.cuda(), initial_state=State(x.cuda(), torch.ones_like(x).cuda()), **kwargs)
    torch.testing.assert_close(cpu.history.amplitudes, gpu.history.amplitudes)
    torch.testing.assert_close(cpu.history.controls, gpu.history.controls)


def test_nonfinite_generated_initialization_is_disqualified(monkeypatch):
    import importlib

    sm = importlib.import_module("dense_ising_dynamics.cac.search")

    def initialize(rng, b, n, reference, **kwargs):
        x = torch.full((b, n), torch.inf, dtype=reference.dtype)
        return State(x, torch.ones_like(x))

    monkeypatch.setattr(sm, "_initial_state", initialize)
    with pytest.raises(FloatingPointError):
        search(matrix(), num_steps=0, seed=1)
    r = search(matrix(), num_steps=0, seed=1, failure_policy="disqualify")
    assert not r.valid_configurations.item() and r.failure_step.item() == 0
    assert r.failure_reason.item() == 1


def test_interaction_uses_one_bmm_and_shared_matrix(monkeypatch):
    j = matrix(batch=2)
    bound = CAC(pump=(0.1, 0.2, 0.3)).bind(j)
    assert bound.couplings is j
    original, shapes = torch.bmm, []

    def bmm(left, right):
        shapes.append((left.shape, right.shape))
        return original(left, right)

    monkeypatch.setattr(torch, "bmm", bmm)
    x = torch.full((3, 2, 3), 0.1, dtype=torch.float64)
    bound.advance(State(x, torch.ones_like(x)), 0.05, torch.ones((3, 2), dtype=torch.bool))
    assert shapes == [((2, 3, 3), (2, 3, 3))]
