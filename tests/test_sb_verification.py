"""Independent physical and measurement checks for the SB implementation audit."""

import math

import pytest
import torch

from dense_ising_dynamics.instances import generate_gaussian_sk, generate_wpe
from dense_ising_dynamics.simulated_bifurcation import DSB, Recording, State, search


@pytest.mark.parametrize("gap_factor,solved", [(0.5, True), (1, False), (-2, True)])
def test_success_uses_strict_total_energy_excess(gap_factor, solved):
    # Power-of-two tolerance keeps the boundary exact in float64.
    tolerance = 2**-20
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)
    result = search(
        j,
        seed=1,
        num_steps=0,
        initial_state=State(
            torch.ones((1, 1, 2), dtype=torch.float64), torch.zeros((1, 1, 2), dtype=torch.float64)
        ),
        target_energy=torch.tensor([-1 - gap_factor * tolerance], dtype=torch.float64),
        energy_tolerance=tolerance,
    )
    assert result.first_hit_step.item() == (0 if solved else -1)
    if solved:
        assert result.first_hit_gap.item() == gap_factor * tolerance


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("ensemble", ["wpe", "gaussian_sk"])
def test_every_recorded_measurement_against_exhaustive_energy_table(ensemble, dtype):
    """Check full anneals, resets and a partial anneal without the energy helper."""
    n, b, budget, interval = 6, 4, 29, 11
    arguments = {"num_spins": n, "batch_size": b, "seed": 19, "device": "cpu", "dtype": dtype}
    batch = (
        generate_wpe(**arguments, alpha=1)
        if ensemble == "wpe"
        else generate_gaussian_sk(**arguments)
    )
    targets = (
        {"target_energy": batch.planted_energy, "planted_spins": batch.planted_spins}
        if ensemble == "wpe"
        else {}
    )
    result = search(
        batch.couplings,
        model=DSB((0.3, 0.8)),
        num_steps=budget,
        seed=23,
        restart_interval=interval,
        stop_fraction=None,
        recording=Recording(1, None, "all", "all"),
        **targets,
    )
    history = result.history
    weights = 2 ** torch.arange(n)
    spins = ((torch.arange(2**n)[:, None] // weights) % 2) * 2 - 1
    # Direct sum over each unordered edge: no quadratic_energy/bmm dependency.
    table = torch.zeros((b, 2**n), dtype=torch.float64)
    for i in range(n):
        for j in range(i + 1, n):
            table -= batch.couplings[:, i, j].double()[:, None] * spins[:, i] * spins[:, j]
    codes = ((history.positions >= 0).long() * weights).sum(-1)
    observed = table[torch.arange(b), codes]
    torch.testing.assert_close(history.discrete_energy, observed, rtol=0, atol=1e-14)
    best, first_best = observed.min(0)
    torch.testing.assert_close(result.best_energy, best, rtol=0, atol=1e-14)
    torch.testing.assert_close(result.best_step, history.steps[first_best])
    torch.testing.assert_close(result.best_time, result.best_step.double() * 0.75)
    torch.testing.assert_close(history.best_energy, observed.cummin(0).values, rtol=0, atol=1e-14)
    assert result.executed_steps == budget
    assert (result.trajectory_updates == budget).all()
    assert (result.restart_counts == 2).all()
    assert history.steps[history.reset].tolist() == [11, 22]
    assert history.pump[-1, 0] == pytest.approx(0.6)
    if ensemble == "wpe":
        # Float32 construction can perturb the plant, so use its actual matrix energy.
        target_codes = (((batch.planted_spins + 1) // 2).long() * weights).sum(-1)
        target = table[torch.arange(b), target_codes]
        torch.testing.assert_close(batch.planted_energy, target, rtol=0, atol=1e-14)
        if dtype == torch.float64:
            torch.testing.assert_close(target, table.min(1).values, rtol=0, atol=1e-14)
        successful = observed - target < 1e-7
        solved = successful.any(0)
        first = successful.long().argmax(0)
        expected_steps = torch.where(solved, history.steps[first], -1)
        torch.testing.assert_close(result.first_hit_step, expected_steps)
        torch.testing.assert_close(
            result.first_hit_attempt, torch.where(solved, history.attempts[first], -1)
        )
        expected_energies = observed.gather(0, first[None]).squeeze(0)
        torch.testing.assert_close(result.first_hit_energy[solved], expected_energies[solved])
    else:
        assert result.first_hit_step is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_full_anneal_respects_gauge_symmetry_and_positive_matrix_rescaling(dtype):
    """Ising gauge changes must map the entire trajectory and preserve energies."""
    n, b = 6, 3
    j = generate_gaussian_sk(num_spins=n, batch_size=b, seed=17, device="cpu", dtype=dtype)
    j = j.couplings
    rng = torch.Generator().manual_seed(37)
    x, y = (torch.rand((2, 2, b, n), generator=rng, dtype=dtype) - 0.5) * 0.2
    gauge = torch.tensor([[1, -1, 1, -1, 1, -1], [-1] * n, [1] * n], dtype=dtype)
    kwargs = {
        "model": DSB((0.3, 0.7)),
        "seed": 11,
        "num_steps": 37,
        "restart_interval": None,
        "recording": Recording(1, None, "all", "all"),
    }
    plain = search(j, initial_state=State(x, y), **kwargs)
    gauged = search(
        j * gauge[:, :, None] * gauge[:, None, :],
        initial_state=State(x * gauge, y * gauge),
        **kwargs,
    )
    scaled = search(8 * j, initial_state=State(x, y), **kwargs)
    for name in ("positions", "momenta"):
        torch.testing.assert_close(
            getattr(gauged.history, name), getattr(plain.history, name) * gauge
        )
        torch.testing.assert_close(getattr(scaled.history, name), getattr(plain.history, name))
    torch.testing.assert_close(gauged.best_energy, plain.best_energy)
    torch.testing.assert_close(scaled.best_energy / 8, plain.best_energy)
    torch.testing.assert_close(gauged.best_step, plain.best_step)
    torch.testing.assert_close(scaled.best_step, plain.best_step)


def test_default_gain_is_the_published_off_diagonal_rms_coefficient():
    """Goto et al. Methods: c0 = 0.5 / (<J> sqrt(N)), <J>² = sum J²/[N(N-1)]."""
    j = torch.tensor([[[0, 1, -2], [1, 0, 3], [-2, 3, 0]]], dtype=torch.float64)
    coefficient = DSB().bind(j).gain.item()
    assert coefficient == pytest.approx(0.5 * math.sqrt(2 / 28))


def test_complete_anneal_matches_scalar_paper_updates():
    """Independent scalar integration of Goto et al. equations 17-18 and walls."""
    matrix = [[0.0, 1.0, -2.0], [1.0, 0.0, 3.0], [-2.0, 3.0, 0.0]]
    x, y = [0.08, -0.03, 0.02], [-0.04, 0.06, -0.01]
    j = torch.tensor([matrix], dtype=torch.float64)
    initial = State(
        torch.tensor([[x]], dtype=torch.float64), torch.tensor([[y]], dtype=torch.float64)
    )
    budget, dt = 100, 0.75
    result = search(
        j,
        seed=1,
        num_steps=budget,
        dt=dt,
        restart_interval=None,
        initial_state=initial,
        recording=Recording(1, None, "all", "all"),
    )
    coefficient = 0.5 * math.sqrt(2 / 28)
    xs, ys, collisions = [x.copy()], [y.copy()], 0
    for k in range(budget):
        # Simultaneous force from the old positions; drift uses the new momenta.
        signs = [1 if v > 0 else -1 if v < 0 else 0 for v in x]
        v = [
            y[i]
            + dt
            * (
                -(1 - k / (budget - 1)) * x[i]
                + coefficient * sum(matrix[i][l] * signs[l] for l in range(3))
            )
            for i in range(3)
        ]
        z = [x[i] + dt * v[i] for i in range(3)]
        x, y = z.copy(), v.copy()
        for i in range(3):
            if abs(z[i]) > 1:
                x[i], y[i] = math.copysign(1, z[i]), 0.0
                collisions += 1
        xs.append(x.copy())
        ys.append(y.copy())
    assert collisions > 0
    torch.testing.assert_close(
        result.history.positions[:, 0, 0], torch.tensor(xs, dtype=torch.float64), rtol=0, atol=1e-13
    )
    torch.testing.assert_close(
        result.history.momenta[:, 0, 0], torch.tensor(ys, dtype=torch.float64), rtol=0, atol=1e-13
    )
