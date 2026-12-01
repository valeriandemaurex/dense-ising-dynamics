"""Small independent references for dense Metropolis and replica exchange."""

import itertools
import math

import pytest
import torch

from dense_ising_dynamics.instances import generate_gaussian_sk, generate_wpe
from dense_ising_dynamics.parallel_tempering import (
    Recording,
    core,
    run_parallel_tempering,
    temperature_ladder,
)


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(
    params=[
        ("cpu", torch.float32),
        ("cpu", torch.float64),
        ("cuda", torch.float32),
        ("cuda", torch.float64),
    ]
)
def execution(request):
    device, dtype = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return device, dtype


def edge_energy(j, spins):
    # Independent reference: no dense matrix product or cached fields.
    return sum(
        -j[:, i, k].double()[:, None] * spins[:, i, :] * spins[:, k, :]
        for i in range(j.shape[1])
        for k in range(i + 1, j.shape[1])
    )


@pytest.mark.parametrize("spacing", ["geometric", "linear_temperature", "linear_beta"])
def test_ladders(spacing):
    t = temperature_ladder(7, 0.1, 2, spacing)
    assert t[0] == 0.1 and t[-1] == 2 and (t.diff() > 0).all()
    transformed = (
        t.log() if spacing == "geometric" else t.reciprocal() if spacing == "linear_beta" else t
    )
    torch.testing.assert_close(transformed.diff(), transformed.diff()[0].expand(6))
    if spacing == "geometric":
        torch.testing.assert_close(t.reciprocal().flip(0), temperature_ladder(7, 0.5, 10))


@pytest.mark.parametrize("random_order", [False, True])
def test_local_sweep_and_reconstruction_against_scalar_reference(execution, random_order):
    device, dtype = execution
    b, n, r = 3, 7, 4
    j = generate_gaussian_sk(
        num_spins=n, batch_size=b, device=device, dtype=dtype, seed=9
    ).couplings
    rng = torch.Generator(device=device).manual_seed(23)
    start = (2 * torch.randint(2, (b, n, r), device=device, generator=rng) - 1).to(dtype)
    order = (
        torch.randperm(n, generator=rng, device=device)
        if random_order
        else torch.arange(n, device=device)
    )
    uniforms = torch.rand((n, b, r), generator=rng, dtype=dtype, device=device)
    betas = temperature_ladder(r, device=device).reciprocal().to(dtype).expand(b, -1)
    spins = start.clone()
    fields64, energy64 = core._fields_energy(j.double(), start)
    fields = fields64.to(dtype, copy=True)
    changes, counts, bad = core._local_sweep(j, spins, fields, betas, order, uniforms)
    reference = start.cpu().clone()
    jc, uc, bc = j.cpu(), uniforms.cpu(), betas.cpu()
    accepts = torch.zeros((b, r), dtype=torch.int64)
    energies, states = [], []
    for k, node in enumerate(order.cpu().tolist()):
        for instance in range(b):
            for replica in range(r):
                h = sum(
                    jc[instance, node, neighbor] * reference[instance, neighbor, replica]
                    for neighbor in range(n)
                )
                delta = 2 * reference[instance, node, replica] * h
                if uc[k, instance, replica] < math.exp(
                    min(0, float(-bc[instance, replica] * delta))
                ):
                    reference[instance, node, replica] *= -1
                    accepts[instance, replica] += 1
        energies.append(edge_energy(jc, reference))
        states.append(reference.clone())
    assert not bad and torch.equal(spins.cpu(), reference)
    assert torch.equal(counts.cpu(), accepts)
    torch.testing.assert_close(
        fields, torch.bmm(j, spins), atol=5e-6 if dtype == torch.float32 else 1e-12, rtol=1e-6
    )
    rank = order.argsort()
    lower = j.double() * (rank[:, None] > rank[None, :])
    visited = core._visited_energies(lower, fields64, energy64, changes, order)
    torch.testing.assert_close(visited.cpu(), torch.stack(energies, dim=1), atol=1e-12, rtol=1e-12)
    selected_proposals = torch.tensor([1, 3, 7], device=device)
    selected_walkers = torch.tensor([3, 1, 0], device=device)
    recovered = core._recover(start, changes, rank, selected_proposals, selected_walkers)
    expected = torch.stack(
        [states[p - 1][i, :, w] for i, (p, w) in enumerate(zip([1, 3, 7], [3, 1, 0]))]
    )
    assert torch.equal(recovered.cpu(), expected.to(torch.int8))


def test_swap_vectorization_sign_and_assignment_permutation(execution):
    device, _ = execution
    energy = torch.tensor(
        [[4.0, -1.0, -2.0, 3.0, 0.0], [-4.0, 2.0, 3.0, -1.0, 2.0]],
        device=device,
        dtype=torch.float64,
    )
    betas = torch.tensor([10.0, 5.0, 2.0, 1.0, 0.5], device=device)
    slots = torch.tensor([[3, 0, 4, 1, 2], [1, 3, 0, 2, 4]], device=device)
    positions = slots.argsort(dim=1)
    left = torch.tensor([0, 2], device=device)
    uniforms = torch.tensor([[0.2, 0.7], [0.9, 0.1]], device=device)
    before = slots.clone()
    reference = slots.cpu().clone()
    for b in range(2):
        for pair, l in enumerate([0, 2]):
            lw, rw = int(before[b, l]), int(before[b, l + 1])
            log_p = float((betas[l] - betas[l + 1]) * (energy[b, lw] - energy[b, rw]))
            if float(uniforms[b, pair]) < math.exp(min(0, log_p)):
                reference[b, l], reference[b, l + 1] = rw, lw
    core._swap(energy, betas, slots, positions, left, uniforms)
    assert torch.equal(slots.cpu(), reference)
    assert torch.equal(positions.gather(1, slots), torch.arange(5, device=device).expand(2, -1))


def test_metropolis_sweep_and_exchange_preserve_boltzmann_distribution():
    # Enumerate exact transition probabilities using the implementation's kernel,
    # supplying uniforms on either side of each conditional acceptance boundary.
    j = torch.tensor([[[0.0, 0.7], [0.7, 0.0]]], dtype=torch.float64)
    states = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=2)), dtype=torch.float64)
    energies = edge_energy(j, states.T[None])[0]
    beta = 1.3
    pi = (-beta * energies).softmax(0)
    transition = torch.zeros((4, 4), dtype=torch.float64)
    for a, state in enumerate(states):
        for decisions in itertools.product([False, True], repeat=2):
            current, weight, draws = state.clone(), 1.0, []
            for node, accept in enumerate(decisions):
                delta = 2 * current[node] * (j[0, node] @ current)
                p = math.exp(min(0, -beta * float(delta)))
                weight *= p if accept else 1 - p
                draws.append(p / 2 if accept else (p + 1) / 2)
                if accept:
                    current[node] *= -1
            if weight == 0:
                continue
            s = state[None, :, None].clone()
            core._local_sweep(
                j,
                s,
                torch.bmm(j, s),
                torch.tensor([[beta]]),
                torch.arange(2),
                torch.tensor(draws)[:, None, None],
            )
            destination = int((states == s[0, :, 0]).all(dim=1).nonzero()[0, 0])
            transition[a, destination] += weight
    torch.testing.assert_close(pi @ transition, pi, atol=1e-7, rtol=1e-7)
    # Neighbor exchange obeys detailed balance under the product measure.
    betas = torch.tensor([1.3, 0.4], dtype=torch.float64)
    joint = (-betas[0] * energies).softmax(0)[:, None] * (-betas[1] * energies).softmax(0)[None, :]
    accept = ((betas[0] - betas[1]) * (energies[:, None] - energies[None, :])).clamp(max=0).exp()
    torch.testing.assert_close(joint * accept, (joint * accept).T)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("order_name", ["fixed", "random"])
@pytest.mark.parametrize("replicas,interval", [(2, 2), (5, 3)])
def test_complete_run_against_direct_energy_reference(dtype, order_name, replicas, interval):
    # Dyadic couplings make all reference energies exact in both working dtypes.
    # The reference recomputes edge energies for every proposed state and swaps
    # physical states between slots, independently of the production field cache.
    b, n, steps, seed = 3, 5, 9, 47
    rng = torch.Generator().manual_seed(19)
    upper = torch.randint(-5, 6, (b, n, n), generator=rng).to(dtype).triu(1) / 8
    j = upper + upper.transpose(1, 2)
    initial = 2 * torch.randint(2, (b, replicas, n), generator=rng) - 1
    temperatures = temperature_ladder(replicas, 0.3, 2)
    beta = temperatures.reciprocal()
    states = initial.clone()
    walkers = torch.arange(replicas).expand(b, -1).clone()
    all_states = torch.tensor(list(itertools.product([-1, 1], repeat=n)))
    ground = edge_energy(j, all_states.T[None].expand(b, -1, -1)).min(1).values
    # Include a hit at initialization and an impossible target in the same batch.
    target = ground.clone()
    target[0] = edge_energy(j, initial.transpose(1, 2))[0].max() + 1
    target[-1] -= 1
    best, hits = [None] * b, [None] * b

    def energies():
        return edge_energy(j, states.transpose(1, 2))

    def observe(step, proposal):
        energy = energies()
        for instance in range(b):
            for slot in walkers[instance].argsort().tolist():
                record = (
                    float(energy[instance, slot]),
                    step,
                    proposal,
                    int(walkers[instance, slot]),
                    states[instance, slot].clone(),
                )
                if best[instance] is None or record[0] < best[instance][0]:
                    best[instance] = record
                if hits[instance] is None and record[0] - target[instance] < 1e-7:
                    hits[instance] = record

    observe(0, 0)
    history, paths = [energies()], [walkers.argsort(1)]
    local_counts = torch.zeros((b, replicas), dtype=torch.int64)
    swap_counts = torch.zeros((b, replicas - 1), dtype=torch.int64)
    rng.manual_seed(seed)
    phase = 0
    for step in range(1, steps + 1):
        order = torch.randperm(n, generator=rng) if order_name == "random" else torch.arange(n)
        draws = torch.rand((n, b, replicas), generator=rng, dtype=dtype)
        for proposal, node in enumerate(order.tolist(), 1):
            before = energies()
            states[:, :, node] *= -1
            delta = energies() - before
            for instance in range(b):
                for slot in range(replicas):
                    log_p = -float(beta[slot].to(dtype) * delta[instance, slot].to(dtype))
                    walker = int(walkers[instance, slot])
                    if draws[proposal - 1, instance, walker] < math.exp(min(0, log_p)):
                        local_counts[instance, slot] += 1
                    else:
                        states[instance, slot, node] *= -1
            observe(step, proposal)
        if step % interval == 0:
            left = list(range(0 if replicas == 2 else phase % 2, replicas - 1, 2))
            draws = torch.rand((b, len(left)), generator=rng, dtype=torch.float64)
            energy = energies()
            for instance in range(b):
                for pair, slot in enumerate(left):
                    log_p = float(
                        (beta[slot] - beta[slot + 1])
                        * (energy[instance, slot] - energy[instance, slot + 1])
                    )
                    if draws[instance, pair] < math.exp(min(0, log_p)):
                        states[instance, [slot, slot + 1]] = states[instance, [slot + 1, slot]]
                        walkers[instance, [slot, slot + 1]] = walkers[instance, [slot + 1, slot]]
                        swap_counts[instance, slot] += 1
            phase += 1
        history.append(energies())
        paths.append(walkers.argsort(1))
    result = run_parallel_tempering(
        j,
        temperatures=temperatures,
        num_steps=steps,
        seed=seed,
        spin_order=order_name,
        swap_interval=interval,
        target_energy=target,
        stop_fraction=None,
        initial_spins=initial,
        recording=Recording(instance_ids=tuple(range(b))),
        return_final_spins=True,
    )
    assert torch.equal(result.final_spins, states.to(torch.int8))
    torch.testing.assert_close(result.history["energy"], torch.stack(history), atol=0, rtol=0)
    assert torch.equal(result.history["walker_temperature_indices"], torch.stack(paths))
    assert torch.equal(result.swap_accepted, swap_counts)
    assert torch.equal(
        result.diagnostics["whole_run"]["per_instance"]["local_accepted"], local_counts
    )
    for prefix, expected in (("best", best), ("first_hit", hits)):
        for instance, record in enumerate(expected):
            if record is None:
                assert getattr(result, f"{prefix}_step")[instance] == -1
                continue
            for name, value in zip(("energy", "step", "proposal", "walker", "spins"), record):
                actual = getattr(result, f"{prefix}_{name}")[instance]
                assert (
                    torch.equal(actual, value.to(torch.int8))
                    if name == "spins"
                    else actual == value
                )


@pytest.mark.parametrize("interval,replicas", [(1, 4), (4, 4), (4, 2)])
def test_exchange_interval_alternates_realized_phases(interval, replicas, monkeypatch):
    actual, original = [], core._swap

    def swap(*args):
        actual.append(args[-2].tolist())
        return original(*args)

    monkeypatch.setattr(core, "_swap", swap)
    result = run_parallel_tempering(
        torch.zeros((2, 3, 3)),
        temperatures=temperature_ladder(replicas),
        num_steps=16,
        seed=4,
        swap_interval=interval,
    )
    expected = (
        [[0]] * (16 // interval)
        if replicas == 2
        else [[0, 2] if phase % 2 == 0 else [1] for phase in range(16 // interval)]
    )
    assert actual == expected
    assert torch.equal(result.swap_accepted, result.swap_attempted)
    assert result.work["replica_sweeps_per_instance"] == replicas * 16
    assert result.work["batch_spin_proposals"] == 2 * 3 * replicas * 16


def test_transient_hit_recovery_strict_threshold_and_polling(monkeypatch):
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)
    initial = torch.tensor([[[-1, 1], [-1, 1]]], dtype=torch.int8)
    # Every proposed flip is accepted: ground state after spin 0, lost after spin 1.
    original_rand = torch.rand

    def zeros(*args, **kwargs):
        kwargs.pop("generator", None)
        return torch.zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "rand", zeros)
    r = run_parallel_tempering(
        j,
        temperatures=temperature_ladder(2),
        num_steps=9,
        seed=1,
        initial_spins=initial,
        target_energy=torch.tensor([-1.0]),
        planted_spins=torch.ones((1, 2)),
        stop_check_interval=4,
        recording=Recording(interval=3, burn_in_steps=6),
    )
    assert r.executed_steps == 4 and r.first_hit_step.item() == 1
    assert r.first_hit_proposal.item() == 1 and r.best_proposal.item() == 1
    assert r.first_hit_energy.item() == -1 and r.planted_match.item() == 1
    assert torch.equal(r.first_hit_spins, torch.ones((1, 2), dtype=torch.int8))
    assert r.history["steps"].tolist() == [0, 3, 4]
    assert r.diagnostics["post_burn_in"] is None
    # Exactly at the threshold is not a hit.
    r = run_parallel_tempering(
        j,
        temperatures=temperature_ladder(2),
        num_steps=0,
        seed=1,
        initial_spins=initial,
        target_energy=torch.tensor([0.0]),
        energy_tolerance=1.0,
    )
    assert r.first_hit_step.item() == -1
    monkeypatch.setattr(torch, "rand", original_rand)


def test_initial_success_and_best_ties():
    initial = torch.ones((3, 4, 2), dtype=torch.int8)
    r = run_parallel_tempering(
        torch.zeros((3, 2, 2)),
        temperatures=temperature_ladder(4),
        num_steps=10,
        seed=2,
        initial_spins=initial,
        target_energy=torch.zeros(3),
        planted_spins=torch.ones((3, 2)),
        recording=Recording(),
    )
    assert r.executed_steps == 0 and (r.first_hit_step == 0).all()
    assert (r.first_hit_proposal == 0).all() and torch.equal(r.first_hit_spins, initial[:, 0])
    assert r.history["steps"].tolist() == [0]
    r = run_parallel_tempering(
        torch.zeros((3, 2, 2)),
        temperatures=temperature_ladder(4),
        num_steps=5,
        seed=2,
        initial_spins=initial,
    )
    assert (r.best_step == 0).all() and (r.best_proposal == 0).all()
    assert torch.equal(r.best_spins, initial[:, 0])


def test_unchanged_float64_best_keeps_initial_event():
    batch = generate_wpe(
        num_spins=25, batch_size=8, alpha=1, device="cpu", dtype=torch.float64, seed=31
    )
    result = run_parallel_tempering(
        batch.couplings,
        temperatures=temperature_ladder(4, 1e-8, 2e-8),
        num_steps=2,
        seed=7,
        initial_spins=batch.planted_spins[:, None, :].expand(-1, 4, -1),
        target_energy=batch.planted_energy,
        planted_spins=batch.planted_spins,
        stop_fraction=None,
        recording=Recording(instance_ids=()),
    )
    assert result.diagnostics["whole_run"]["aggregate"]["local_accepted"].sum() == 0
    assert torch.equal(result.best_spins, batch.planted_spins)
    assert (result.best_step == 0).all() and (result.best_proposal == 0).all()


@pytest.mark.parametrize("n,seed", [(5, 4), (8, 0)])
@pytest.mark.parametrize("order", ["fixed", "random"])
def test_best_event_keeps_first_equivalent_state_visit(execution, n, seed, order, monkeypatch):
    device, dtype = execution
    b, r = 3, 4
    j = generate_gaussian_sk(
        num_spins=n, batch_size=b, device=device, dtype=dtype, seed=seed
    ).couplings
    initial = (
        2 * torch.randint(2, (b, r, n), generator=torch.Generator().manual_seed(seed + 70)) - 1
    )
    observed = [(0, 0, initial.transpose(1, 2).to(device))]
    original = core._local_sweep
    step = 0

    def observe_sweep(*args):
        nonlocal step
        states = args[1].clone()
        result = original(*args)
        step += 1
        for proposal, node in enumerate(args[4].tolist(), 1):
            states[:, node, :] += result[0][:, node, :]
            observed.append((step, proposal, states.clone()))
        return result

    monkeypatch.setattr(core, "_local_sweep", observe_sweep)
    result = run_parallel_tempering(
        j,
        temperatures=temperature_ladder(r, 0.3, 2),
        num_steps=3,
        seed=seed,
        spin_order=order,
        initial_spins=initial,
    )
    for instance in range(b):
        for step, proposal, states in observed:
            spins = states[instance]
            candidate = result.best_spins[instance, :, None]
            equivalent = (spins == candidate).all(0) | (spins == -candidate).all(0)
            if equivalent.any():
                walker = int(equivalent.long().argmax())
                assert result.best_step[instance] == step
                assert result.best_proposal[instance] == proposal
                assert result.best_walker[instance] == walker
                assert torch.equal(result.best_spins[instance], spins[:, walker].to(torch.int8))
                break
        else:
            pytest.fail("Returned best state was never visited")


def test_equivalent_event_requires_full_spin_match():
    # Only walker 1 visits the candidate, even though walker 0 shares two spins.
    start = torch.tensor([[[1, -1], [1, -1], [1, 1]]], dtype=torch.float64)
    changes = torch.tensor([[[0, 0], [0, 2], [0, 0]]], dtype=torch.float64)
    candidate = torch.tensor([[-1, 1, 1]], dtype=torch.int8)
    state, proposal, walker = core._first_equivalent_event(
        start, changes, torch.arange(3), candidate
    )
    assert proposal.item() == 2 and walker.item() == 1
    assert torch.equal(state, candidate)


@pytest.mark.parametrize("order", ["fixed", "random"])
def test_recording_progress_seed_isolation_and_verified_states(execution, order):
    device, dtype = execution
    batch = generate_wpe(num_spins=8, batch_size=4, alpha=0.75, device=device, dtype=dtype, seed=13)
    before = torch.random.get_rng_state().clone()
    before_cuda = torch.cuda.get_rng_state().clone() if device == "cuda" else None
    kwargs = {
        "temperatures": temperature_ladder(5),
        "num_steps": 12,
        "seed": 24,
        "spin_order": order,
        "swap_interval": 3,
        "target_energy": batch.planted_energy,
        "planted_spins": batch.planted_spins,
        "stop_fraction": None,
    }
    plain = run_parallel_tempering(batch.couplings, **kwargs)
    progress = []
    recorded = run_parallel_tempering(
        batch.couplings,
        recording=Recording(4, (3, 0), 5),
        progress_callback=progress.append,
        **kwargs,
    )
    for key in (
        "best_energy",
        "best_spins",
        "best_step",
        "first_hit_step",
        "first_hit_spins",
        "swap_accepted",
    ):
        torch.testing.assert_close(
            getattr(plain, key), getattr(recorded, key), rtol=0, atol=0, equal_nan=True
        )
    actual = edge_energy(batch.couplings, recorded.best_spins[:, :, None])[:, 0]
    torch.testing.assert_close(recorded.best_energy, actual, atol=1e-12, rtol=1e-12)
    hit = recorded.first_hit_step >= 0
    actual_hit = edge_energy(batch.couplings, recorded.first_hit_spins[:, :, None])[:, 0]
    torch.testing.assert_close(
        recorded.first_hit_energy[hit], actual_hit[hit], atol=1e-12, rtol=1e-12
    )
    assert ((actual_hit - batch.planted_energy)[hit] < 1e-7).all()
    assert torch.equal(before, torch.random.get_rng_state())
    if before_cuda is not None:
        assert torch.equal(before_cuda, torch.cuda.get_rng_state())
    assert progress[-1].step == 12 and recorded.history["instance_ids"].tolist() == [3, 0]
    assert recorded.history["energy"].shape == (4, 2, 5)


def test_nonfinite_intermediate_or_verification_contradiction_raises(monkeypatch):
    original = core._visited_energies

    def corrupt(*args):
        energies = original(*args)
        energies[:, 0, :] = -1e10
        return energies

    monkeypatch.setattr(core, "_visited_energies", corrupt)
    with pytest.raises(FloatingPointError):
        run_parallel_tempering(
            torch.zeros((1, 2, 2)), temperatures=temperature_ladder(2), num_steps=1, seed=1
        )


def test_float32_cancellation_is_measured_in_float64():
    j = torch.zeros((1, 4, 4), dtype=torch.float32)
    j[0, 0, 1:] = torch.tensor([1e8, 1, -1e8])
    j[0, 1:, 0] = j[0, 0, 1:]
    start = torch.ones((1, 4, 2))
    fields, energy = core._fields_energy(j.double(), start)
    changes = -2 * start
    visited = core._visited_energies(j.double().tril(-1), fields, energy, changes, torch.arange(4))
    assert visited.min() == -200000001
    assert visited[0, -1, 0] == -1
    chosen = core._recover(start, changes, torch.arange(4), torch.tensor([3]), torch.tensor([0]))
    assert chosen.tolist() == [[-1, -1, -1, 1]]
    assert edge_energy(j, chosen[:, :, None]).item() == -200000001


def test_energy_success_does_not_require_planted_state_match():
    initial = torch.tensor([[[1, 1, -1], [-1, 1, 1]]], dtype=torch.int8)
    result = run_parallel_tempering(
        torch.zeros((1, 3, 3)),
        temperatures=temperature_ladder(2),
        num_steps=1,
        seed=1,
        initial_spins=initial,
        target_energy=torch.zeros(1),
        planted_spins=torch.ones((1, 3), dtype=torch.int8),
    )
    assert result.first_hit_step.item() == 0
    assert result.planted_match.item() == 0
    assert torch.equal(result.first_hit_spins, initial[:, 0])


def test_spin_loop_has_no_host_reads(monkeypatch):
    j = torch.zeros((3, 5, 5))
    s = torch.ones((3, 5, 4))
    h = torch.zeros_like(s)
    beta = torch.ones((3, 4))
    order = torch.arange(5)
    draws = torch.full((5, 3, 4), 0.5)

    def fail(*args, **kwargs):
        raise AssertionError("host read in local sweep")

    for name in ("item", "__bool__", "cpu", "tolist"):
        monkeypatch.setattr(torch.Tensor, name, fail)
    core._local_sweep(j, s, h, beta, order, draws)


@pytest.mark.parametrize(
    "options",
    [
        {"swap_interval": 0},
        {"num_steps": -1},
        {"spin_order": "colored"},
        {"stop_fraction": 0},
        {"energy_tolerance": 0},
        {"temperatures": torch.tensor([1.0, 1.0])},
        {"temperatures": torch.tensor([0.0, 1.0])},
    ],
)
def test_invalid_settings(options):
    kwargs = {"temperatures": temperature_ladder(2), "num_steps": 1, "seed": 3}
    with pytest.raises((ValueError, TypeError)):
        run_parallel_tempering(torch.zeros((1, 2, 2)), **(kwargs | options))
