"""Search correctness against controlled arrivals and independent energy sums."""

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
    simulate,
)
from dense_ising_dynamics.dynamics._integrators import _FixedStep
from dense_ising_dynamics.dynamics._model import _BoundSpinMemory
from dense_ising_dynamics.dynamics._thresholds import (
    best_threshold,
    member_thresholds,
    pooled_hits,
    pooled_threshold,
    required_count,
)
from dense_ising_dynamics.instances import generate_gaussian_sk, generate_wpe

MODEL = BaselineSpinMemory(chi=0.0, kappa=1.0, gamma=0.02, delta=0.04, zeta=0.0, eta=1.0, rho=0.0)
EXECUTIONS = [
    (device, dtype) for device in ("cpu", "cuda") for dtype in (torch.float32, torch.float64)
]


@pytest.fixture(params=EXECUTIONS)
def execution(request):
    device, dtype = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return device, dtype


def controlled(
    monkeypatch,
    execution,
    arrivals,
    *,
    interval=10,
    budget=20,
    metric="integration_steps",
    mode="pooled_any_member",
    fraction=0.5,
    dt=None,
    transient=False,
    progress_callback=None,
    progress_interval_seconds=1.0,
):
    device, dtype = execution
    arrivals = torch.tensor(arrivals, device=device)
    c, b = arrivals.shape
    j = torch.tensor([[0.0, 1.0], [1.0, 0.0]], device=device, dtype=dtype).expand(b, 2, 2).clone()
    initial = torch.tensor([1.0, -1.0], device=device, dtype=dtype).expand(c, b, 2).clone()
    initial[arrivals == 0] = 1
    delta = (
        torch.ones((c, b), device=device, dtype=dtype)
        if dt is None
        else torch.tensor(dt, device=device, dtype=dtype)
    )

    class Stepper(_FixedStep):
        step = 0

        def advance(self, dynamics, state):
            self.step += 1
            success = (
                arrivals == self.step if transient else (arrivals >= 0) & (arrivals <= self.step)
            )
            state["spins"][..., 0] = 1
            state["spins"][..., 1] = torch.where(success, 1.0, -1.0)
            return delta

    stepper = Stepper(j.new_tensor(0.1))
    monkeypatch.setattr(ForwardEuler, "_bind", lambda *args: stepper)
    result = search(
        j,
        model=replace(MODEL, chi=[0.0] * c),
        integrator=ForwardEuler(0.1),
        num_steps=budget,
        seed=0,
        target_energy=torch.full((b,), -1.0, device=device, dtype=torch.float64),
        planted_spins=torch.ones((b, 2), device=device, dtype=torch.int8),
        stop_fraction=fraction,
        stop_check_interval=interval,
        time_metric=metric,
        evaluation_mode=mode,
        initial_state={"spins": initial},
        progress_callback=progress_callback,
        progress_interval_seconds=progress_interval_seconds,
    )
    return result


@pytest.mark.parametrize("metric", ["integration_steps", "ode_time"])
def test_transient_hit_between_host_polls(monkeypatch, execution, metric):
    r = controlled(monkeypatch, execution, [[7, -1]], transient=True, metric=metric)
    assert r.executed_steps == 10
    assert r.first_hit_step.tolist() == [[7, -1]]
    assert r.planted_match.tolist() == [[1, -1]]
    assert r.first_hit_energy[0, 0] == -1
    if metric == "ode_time":
        assert r.first_hit_time[0, 0] == 7
        assert r.checked_time[0, 0] == 10
    else:
        assert r.checked_time is None


def test_poll_interval_changes_execution_not_threshold(monkeypatch, execution):
    results = [controlled(monkeypatch, execution, [[3, 7, 14, -1]], interval=i) for i in (1, 10)]
    assert [r.executed_steps for r in results] == [7, 10]
    assert [pooled_threshold(r.first_hit_step, 0.5).value.item() for r in results] == [7, 7]


def test_final_nonmultiple_and_zero_step(monkeypatch, execution):
    r = controlled(monkeypatch, execution, [[3, -1]], budget=3)
    assert r.executed_steps == 3 and r.stop_reason == "target_established"
    r = controlled(monkeypatch, execution, [[0, -1]], budget=0)
    assert r.executed_steps == 0 and r.first_hit_step[0, 0] == 0


@pytest.mark.parametrize("mode", ["pooled_any_member", "best_single_config"])
def test_adaptive_ode_selection_waits_for_slower_clocks(monkeypatch, execution, mode):
    r = controlled(
        monkeypatch,
        execution,
        [[1, 2, -1, -1], [3, 4, -1, -1]],
        interval=1,
        metric="ode_time",
        mode=mode,
        dt=[[10] * 4, [1] * 4],
    )
    assert r.executed_steps == 4
    assert r.first_hit_step[:, :2].tolist() == [[1, 2], [3, 4]]
    threshold, winner = best_threshold(r.first_hit_time, 0.5, r.checked_time)
    assert threshold.resolved and threshold.value == 4 and winner == 1
    assert pooled_hits(r.first_hit_step)[0][:2].tolist() == [1, 2]


def test_single_configuration_still_needs_clock_coverage(monkeypatch, execution):
    r = controlled(
        monkeypatch,
        execution,
        [[1, 2, 3, -1]],
        metric="ode_time",
        interval=1,
        dt=[[10, 10, 1, 1]],
        budget=30,
    )
    assert r.executed_steps == 10
    assert member_thresholds(r.first_hit_time, 0.5, r.checked_time).value == 10
    partial = controlled(
        monkeypatch,
        execution,
        [[1, 1, -1, -1]],
        metric="ode_time",
        interval=1,
        dt=[[10, 10, 1, 1]],
        budget=2,
    )
    assert partial.stop_reason == "budget_exhausted"
    assert not pooled_threshold(partial.first_hit_time, 0.5, partial.checked_time).resolved


@pytest.mark.parametrize(
    "fraction,expected", [(0, 0), (0.5, 50), (0.5 + 0.05, 55), (0.555, 56), (1, 100)]
)
def test_ranks(fraction, expected):
    assert required_count(100, fraction) == expected


def test_positive_fraction_always_requires_at_least_one_hit():
    fraction = float.fromhex("0x0.0000000000001p-1022")
    assert required_count(1, fraction) == 1
    missing = torch.tensor([[-1.0]])
    assert not pooled_threshold(missing, fraction).resolved


def test_zero_fraction_selects_first_configuration_without_clock_coverage():
    hits = torch.full((2, 3), -1.0, dtype=torch.float64)
    clocks = torch.zeros_like(hits)
    threshold, winner = best_threshold(hits, 0.0, clocks)
    assert threshold.resolved and threshold.value == 0 and winner == 0


def test_threshold_ties_and_missing_data():
    hits = torch.tensor([[1.0, 2.0, -1.0, -1.0], [1.0, 2.0, -1.0, -1.0]])
    for fraction in (0.25, 0.5):
        result, winner = best_threshold(hits, fraction)
        assert result.resolved and winner == 0
    assert not pooled_threshold(hits, 0.75).resolved
    assert pooled_threshold(hits, 0).value == 0
    assert not member_thresholds(hits, 1).resolved.any()
    assert pooled_hits(hits)[1].tolist() == [0, 0, -1, -1]
    clocks = torch.full_like(hits, 2.0)
    hits[0, 1] = -1
    result, winner = best_threshold(hits, 0.5, clocks)
    assert result.resolved and winner == 1
    clocks[0, 1] = 1.5
    assert not best_threshold(hits, 0.5, clocks)[0].resolved


def test_ode_quantile_does_not_require_every_earlier_hit_to_be_fixed():
    # The first pooled time may decrease, but the second order statistic stays 2.
    hits = torch.tensor([[1.0, 2.0, 10.0], [-1.0, -1.0, -1.0]]).double()
    clocks = torch.tensor([[12.0, 12.0, 12.0], [0.0, 3.0, 12.0]]).double()
    threshold = pooled_threshold(hits, 0.5, clocks)
    assert threshold.resolved and threshold.value == 2
    assert not pooled_hits(hits, clocks)[2][0]  # Its individual minimum is still provisional.


def test_ode_tied_quantile_can_be_fixed_before_all_clocks_cover_it():
    hits = torch.tensor([[1.0, 1.0, -1.0], [2.0, 2.0, -1.0]]).double()
    clocks = torch.tensor([[2.0, 2.0, 0.0], [3.0, 3.0, 0.0]]).double()
    threshold = member_thresholds(hits, 0.5, clocks)
    assert threshold.resolved.all()
    assert threshold.value.tolist() == [1.0, 2.0]
    best, winner = best_threshold(hits, 0.5, clocks)
    assert best.resolved and best.value == 1 and winner == 0


def test_search_stops_at_fixed_ode_quantile_with_provisional_minimum(monkeypatch, execution):
    r = controlled(
        monkeypatch,
        execution,
        [[1, 1, 1], [-1, -1, -1]],
        metric="ode_time",
        interval=1,
        dt=[[1, 2, 10], [0.1, 3, 12]],
        budget=2,
    )
    assert r.executed_steps == 1 and r.stop_reason == "target_established"


@pytest.mark.parametrize(
    "integrator", [ForwardEuler(0.05), AdaptiveEuler(0.01, 0.0, 1e-12, 1e-4, 0.5)]
)
def test_sk_minimum_matches_full_history_and_preserves_inputs(execution, integrator):
    device, dtype = execution
    j = generate_gaussian_sk(
        num_spins=5, batch_size=3, device=device, dtype=dtype, seed=1
    ).couplings
    original = j.clone()
    rng = torch.random.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state().clone() if device == "cuda" else None
    model = replace(MODEL, chi=[0.0, 0.5])
    kwargs = {"model": model, "integrator": integrator, "num_steps": 12, "seed": 9}
    r = search(j, **kwargs, time_metric="ode_time")
    history = simulate(j, **kwargs, recording=Recording(1, discrete_energy=True)).history
    energies = history.discrete_energy
    torch.testing.assert_close(r.best_energy, energies.min(dim=0).values, rtol=0, atol=0)
    torch.testing.assert_close(r.best_step, energies.argmin(dim=0), rtol=0, atol=0)
    assert r.checked_time is None and r.first_hit_time is None
    observed = search(j, **kwargs, accumulate_time=True, record_best_spins=True)
    full = simulate(j, **kwargs, recording=Recording(1, spins="all", discrete_energy=True)).history
    expected_spins = torch.where(full.spins >= 0, 1, -1).to(torch.int8)
    c = torch.arange(r.best_step.shape[0], device=device)[:, None]
    b = torch.arange(r.best_step.shape[1], device=device)[None, :]
    assert torch.equal(observed.best_spins, expected_spins[r.best_step, c, b])
    torch.testing.assert_close(observed.best_time, full.time[r.best_step, c, b], rtol=0, atol=0)
    torch.testing.assert_close(observed.best_energy, r.best_energy, rtol=0, atol=0)
    assert torch.equal(observed.best_step, r.best_step)
    assert observed.stop_reason == r.stop_reason and observed.executed_steps == r.executed_steps
    assert torch.equal(j, original) and torch.equal(rng, torch.random.get_rng_state())
    if cuda_rng is not None:
        assert torch.equal(cuda_rng, torch.cuda.get_rng_state())


@pytest.mark.parametrize(
    "integrator", [ForwardEuler(0.1), AdaptiveEuler(0.05, 0.0, 1e-12, 1e-4, 0.5)]
)
@pytest.mark.parametrize("mode", ["pooled_any_member", "best_single_config"])
def test_wpe_first_hits_match_independent_edge_sums(execution, integrator, mode):
    device, dtype = execution
    batch = generate_wpe(num_spins=5, batch_size=4, alpha=0.8, device=device, dtype=dtype, seed=19)
    kwargs = {
        "model": replace(MODEL, chi=[0.0, 0.5]),
        "integrator": integrator,
        "num_steps": 30,
        "seed": 9,
    }
    history = simulate(batch.couplings, **kwargs, recording=Recording(1, spins="all")).history
    z = torch.where(history.spins >= 0, 1.0, -1.0).double()
    # Independent upper-triangle sum, without the production energy contraction.
    energy = sum(
        -batch.couplings[:, i, j].double() * z[..., i] * z[..., j]
        for i in range(5)
        for j in range(i + 1, 5)
    )
    result = search(
        batch.couplings,
        **kwargs,
        target_energy=batch.planted_energy,
        planted_spins=batch.planted_spins,
        evaluation_mode=mode,
        time_metric="ode_time",
        stop_check_interval=7,
    )
    success = energy[: result.executed_steps + 1] - batch.planted_energy < 1e-7
    first = success.to(torch.int64).argmax(dim=0)
    first = torch.where(success.any(dim=0), first, -1)
    torch.testing.assert_close(result.first_hit_step, first, rtol=0, atol=0)
    for c, b in (first >= 0).nonzero().tolist():
        step = int(first[c, b])
        torch.testing.assert_close(result.first_hit_time[c, b], history.time[step, c, b])
        torch.testing.assert_close(result.first_hit_energy[c, b], energy[step, c, b])


def test_sk_transient_minimum(monkeypatch, execution):
    device, dtype = execution
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], device=device, dtype=dtype)
    energies = iter([3.0, 1.0, -2.0, 4.0])
    monkeypatch.setattr(
        _search,
        "_discrete_energy",
        lambda j, s: torch.full(s.shape[:2], next(energies), device=device, dtype=torch.float64),
    )
    r = search(j, model=MODEL, integrator=ForwardEuler(0.1), num_steps=3, seed=0)
    assert r.best_energy == -2 and r.best_step == 2


def test_energy_float64_cancellation_and_zero_sign(execution):
    device, dtype = execution
    j = torch.tensor(
        [[[0.0, 1e8, 1.0], [1e8, 0.0, -1e8], [1.0, -1e8, 0.0]]], device=device, dtype=dtype
    )
    r = search(
        j,
        model=MODEL,
        integrator=ForwardEuler(0.1),
        num_steps=0,
        seed=1,
        initial_state={"spins": torch.zeros((1, 3), device=device, dtype=dtype)},
    )
    assert r.best_energy.dtype == torch.float64 and r.best_energy == -1


def test_strict_threshold_and_global_reversal(execution):
    device, dtype = execution
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], device=device, dtype=dtype)
    kwargs = {
        "model": MODEL,
        "integrator": ForwardEuler(0.1),
        "num_steps": 0,
        "seed": 1,
        "planted_spins": torch.ones((1, 2), device=device, dtype=torch.int8),
        "initial_state": {"spins": -torch.ones((1, 2), device=device, dtype=dtype)},
    }
    reference = torch.tensor([-2.0], device=device, dtype=torch.float64)
    r = search(j, **kwargs, target_energy=reference, energy_tolerance=1.0)
    assert r.first_hit_step == -1
    r = search(j, **kwargs, target_energy=reference, energy_tolerance=1.01)
    assert r.first_hit_step == 0 and r.planted_match == 1


def test_wpe_reference_and_single_config_modes(execution):
    device, dtype = execution
    b = generate_wpe(num_spins=7, batch_size=3, alpha=0.75, device=device, dtype=dtype, seed=19)
    results = [
        search(
            b.couplings,
            model=MODEL,
            integrator=ForwardEuler(0.1),
            num_steps=4,
            seed=2,
            target_energy=b.planted_energy,
            planted_spins=b.planted_spins,
            initial_state={"spins": b.planted_spins.to(dtype)},
            evaluation_mode=mode,
        )
        for mode in ("best_single_config", "pooled_any_member")
    ]
    for r in results:
        assert r.executed_steps == 0 and r.planted_match.eq(1).all()
        torch.testing.assert_close(r.first_hit_energy[0], b.planted_energy, atol=1e-12, rtol=1e-12)
    assert torch.equal(results[0].first_hit_step, results[1].first_hit_step)


@pytest.mark.parametrize(
    "integrator", [ForwardEuler(0.1), AdaptiveEuler(0.01, 0, 1e-12, 1e-4, 0.5)]
)
@pytest.mark.parametrize("bad_rate", [float("nan"), float("inf")])
@pytest.mark.parametrize("target,fraction", [(False, 0.5), (True, 0.5), (True, None)])
def test_latched_numerical_failure(monkeypatch, execution, integrator, bad_rate, target, fraction):
    device, dtype = execution
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], device=device, dtype=dtype).repeat(2, 1, 1)
    count = 0
    events = []
    original = _BoundSpinMemory.derivatives

    def rates(self, state):
        nonlocal count
        count += 1
        if count > 1:
            # Recover to a finite solution: the earlier failure must still win.
            state["spins"].fill_(1)
            state["memories"].zero_()
        result = original(self, state)
        if count == 1:
            result["spins"].fill_(bad_rate)
        return result

    # Inject before the real stepper's checks, rather than replacing advance().
    monkeypatch.setattr(_BoundSpinMemory, "derivatives", rates)
    kwargs = {"target_energy": j.new_full((2,), -1.0, dtype=torch.float64)} if target else {}
    with pytest.raises(FloatingPointError):
        search(
            j,
            model=replace(MODEL, chi=[0.0, 0.0]),
            integrator=integrator,
            num_steps=3,
            seed=0,
            initial_state={"spins": j.new_tensor([[1.0, -1.0], [1.0, -1.0]])},
            stop_check_interval=3,
            stop_fraction=fraction,
            progress_callback=events.append,
            progress_interval_seconds=1e6,
            **kwargs,
        )
    assert count == 3
    assert events[-1].step == 3 and events[-1].status == "numerical_failure"
    if target:
        assert events[-1].observed_solved == 0


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_search_rejects_nonfinite_initial_spins(execution, value):
    device, dtype = execution
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], device=device, dtype=dtype)
    with pytest.raises(ValueError, match="finite values"):
        search(
            j,
            model=MODEL,
            integrator=ForwardEuler(0.1),
            num_steps=0,
            seed=0,
            initial_state={"spins": j.new_full((1, 2), value)},
        )


@pytest.mark.parametrize(
    "integrator", [ForwardEuler(0.1), AdaptiveEuler(0.01, 0, 1e-12, 1e-4, 0.5)]
)
@pytest.mark.parametrize("overflow", ["derivative", "update"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_search_rejects_overflow_hidden_by_state_clipping(integrator, overflow, dtype):
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=dtype)
    # All inputs are representable, but gamma * (s_i*s_j - delta) overflows.
    model = replace(MODEL, gamma=torch.finfo(dtype).max * 0.9, eta=0.0, delta=-1.0)
    if overflow == "update":
        # Here the derivative is finite; multiplying it by dt=2 overflows.
        model = replace(model, delta=0.0)
        integrator = (
            ForwardEuler(2.0)
            if isinstance(integrator, ForwardEuler)
            else replace(integrator, dt_min=2.0, dt_max=2.0)
        )
    with pytest.raises(FloatingPointError):
        search(
            j,
            model=model,
            integrator=integrator,
            num_steps=1,
            seed=0,
            initial_state={"spins": j.new_full((1, 2), 0.9)},
        )


@pytest.mark.parametrize("batch,configs", [(1, 1), (5, 4)])
@pytest.mark.parametrize("fraction", [0.5, None])
def test_no_host_reads_between_polls(monkeypatch, batch, configs, fraction):
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]]).expand(batch, 2, 2).clone()
    step = 0
    from dense_ising_dynamics.dynamics._integrators import _FixedStep

    original = _FixedStep.advance

    def advance(self, dynamics, state):
        nonlocal step
        step += 1
        return original(self, dynamics, state)

    monkeypatch.setattr(_FixedStep, "advance", advance)
    for name in ("item", "__bool__", "cpu", "tolist"):
        old = getattr(torch.Tensor, name)

        def guarded(self, *args, _old=old, **kwargs):
            if step not in (0, 5, 8):
                raise AssertionError("Host read outside poll")
            return _old(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, name, guarded)
    search(
        j,
        model=replace(MODEL, chi=[0.0] * configs),
        integrator=ForwardEuler(0.1),
        num_steps=8,
        seed=0,
        target_energy=torch.full((batch,), -100.0, dtype=torch.float64),
        stop_check_interval=5,
        stop_fraction=fraction,
    )


@pytest.mark.parametrize(
    "updates",
    [
        {"num_steps": -1},
        {"stop_check_interval": 0},
        {"energy_tolerance": 0},
        {"energy_tolerance": float("nan")},
        {"stop_fraction": 0},
        {"stop_fraction": 1.1},
        {"evaluation_mode": "bad"},
        {"time_metric": "bad"},
        {"target_energy": torch.zeros(1)},
        {"planted_spins": torch.zeros((1, 2), dtype=torch.int8)},
    ],
)
def test_validation(updates):
    kwargs = {
        "model": MODEL,
        "integrator": ForwardEuler(0.1),
        "num_steps": 1,
        "seed": 0,
        "target_energy": torch.tensor([-1.0], dtype=torch.float64),
    }
    with pytest.raises((ValueError, TypeError)):
        search(torch.tensor([[[0.0, 1.0], [1.0, 0.0]]]), **(kwargs | updates))


@pytest.mark.parametrize("metric", ["integration_steps", "ode_time"])
def test_success_without_planted_match(monkeypatch, execution, metric):
    device, dtype = execution
    # A frustrated triangle has several distinct ground states, beyond global reversal.
    j = -torch.ones((1, 3, 3), device=device, dtype=dtype)
    j.diagonal(0, -2, -1).zero_()
    r = search(
        j,
        model=MODEL,
        integrator=ForwardEuler(0.1),
        num_steps=0,
        seed=1,
        target_energy=torch.tensor([-1.0], device=device, dtype=torch.float64),
        planted_spins=torch.tensor([[1, 1, -1]], device=device, dtype=torch.int8),
        initial_state={"spins": torch.tensor([[1.0, -1.0, 1.0]], device=device, dtype=dtype)},
        time_metric=metric,
    )
    assert r.first_hit_step == 0 and r.planted_match == 0


def test_ode_poll_interval_preserves_measurement(monkeypatch, execution):
    outputs = [
        controlled(
            monkeypatch,
            execution,
            [[3, 7, -1, -1]],
            interval=interval,
            metric="ode_time",
            dt=[[0.1] * 4],
        )
        for interval in (1, 10)
    ]
    assert [r.executed_steps for r in outputs] == [7, 10]
    torch.testing.assert_close(outputs[0].first_hit_time, outputs[1].first_hit_time, rtol=0, atol=0)


def test_certified_ode_statistics_cannot_be_changed_by_possible_future_hits():
    import itertools
    import math

    # Exhaustively complete the unknown first hits with selected later times or no hit.
    # Lower-index ties are included; certification must preserve winner identity.
    cases = [
        ([[1.0, 3.0, -1.0], [2.0, -1.0, 4.0]], [[5.0, 5.0, 1.0], [5.0, 1.0, 5.0]]),
        ([[1.0, 3.0, -1.0], [2.0, -1.0, 4.0]], [[5.0, 5.0, 4.0], [5.0, 4.0, 5.0]]),
        ([[1.0, -1.0, -1.0], [1.0, 2.0, 4.0]], [[5.0, 3.0, 3.0], [5.0, 5.0, 5.0]]),
        ([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
        ([[1.0, 2.0, 4.0], [-1.0, -1.0, -1.0]], [[5.0] * 3, [0.0, 3.0, 5.0]]),
        ([[1.0, 1.0, -1.0], [2.0, 2.0, -1.0]], [[2.0, 2.0, 0.0], [3.0, 3.0, 0.0]]),
    ]
    for raw, checked in cases:
        hits, clocks = torch.tensor(raw).double(), torch.tensor(checked).double()
        missing = [(c, b) for c in range(2) for b in range(3) if raw[c][b] < 0]
        choices = [
            [t for t in (checked[c][b] + 0.1, 2.0, 3.0, 4.0, 5.0, math.inf) if t > checked[c][b]]
            for c, b in missing
        ]
        for fraction in (0.5, 1.0):
            rank = required_count(3, fraction)
            pooled = pooled_threshold(hits, fraction, clocks)
            best, winner = best_threshold(hits, fraction, clocks)
            pooled_outcomes, best_outcomes = set(), set()
            for future in itertools.product(*choices):
                completed = [row.copy() for row in raw]
                for (c, b), t in zip(missing, future, strict=True):
                    completed[c][b] = t
                expected = sorted(min(completed[c][b] for c in range(2)) for b in range(3))[
                    rank - 1
                ]
                pooled_outcomes.add(expected)
                if pooled.resolved:
                    assert pooled.value == expected
                expected, identity = min(
                    (sorted(row)[rank - 1], c) for c, row in enumerate(completed)
                )
                best_outcomes.add((expected, identity))
                if best.resolved:
                    assert best.value == expected and winner == identity
            # These choices include earlier hits, ties, later hits, and no hit.
            # Also reject false censoring when every possible outcome agrees.
            assert bool(pooled.resolved) == (
                len(pooled_outcomes) == 1 and math.isfinite(next(iter(pooled_outcomes)))
            )
            assert bool(best.resolved) == (
                len(best_outcomes) == 1 and math.isfinite(next(iter(best_outcomes))[0])
            )


@pytest.fixture
def progress_clock(monkeypatch):
    """One artificial wall second per inspected step, without sleeping."""
    current = [-1]
    original = _search._discrete_energy

    def energy(*args):
        current[0] += 1
        return original(*args)

    monkeypatch.setattr(_search, "_discrete_energy", energy)
    monkeypatch.setattr(_search, "perf_counter", lambda: float(current[0]))
    return current


@pytest.mark.parametrize(
    "mode,count,reason",
    [
        ("pooled_any_member", 2, "target_established"),
        ("best_single_config", 1, "budget_exhausted"),
    ],
)
def test_progress_counts_transient_hits_without_changing_records(
    monkeypatch, execution, mode, count, reason
):
    from dataclasses import fields

    events = []
    options = {
        "mode": mode,
        "fraction": 1.0,
        "budget": 10,
        "transient": True,
        "progress_interval_seconds": 1e9,
    }
    plain = controlled(monkeypatch, execution, [[7, -1], [-1, 7]], **options)
    shown = controlled(
        monkeypatch,
        execution,
        [[7, -1], [-1, 7]],
        **options,
        progress_callback=events.append,
    )
    assert [p.step for p in events] == [0, 10]
    assert events[-1].observed_solved == count
    assert events[-1].required_solved == 2
    assert events[-1].status == reason
    for field in fields(plain):
        left, right = getattr(plain, field.name), getattr(shown, field.name)
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True)
        else:
            assert left == right


def test_wpe_progress_throttles_only_at_stop_polls(monkeypatch, progress_clock):
    events = []
    controlled(
        monkeypatch,
        ("cpu", torch.float32),
        [[-1, -1]],
        budget=23,
        interval=5,
        progress_callback=events.append,
        progress_interval_seconds=10.0,
    )
    assert [p.step for p in events] == [0, 10, 20, 23]
    assert events[-1].status == "budget_exhausted"


@pytest.mark.parametrize("mode", ["pooled_any_member", "best_single_config"])
@pytest.mark.parametrize("budget", [3, 80])
def test_progress_distinguishes_observed_hits_from_ode_coverage(
    monkeypatch, progress_clock, mode, budget
):
    events = []
    result = controlled(
        monkeypatch,
        ("cpu", torch.float64),
        [[1, -1], [-1, -1]],
        mode=mode,
        metric="ode_time",
        dt=[[10, 10], [0.125, 0.125]],
        interval=1,
        budget=budget,
        progress_callback=events.append,
    )
    assert events[1].observed_solved == events[1].required_solved == 1
    assert events[1].ode_pending and events[1].status == "running"
    assert events[-1].ode_pending == (budget == 3)
    assert events[-1].status == result.stop_reason
    assert result.stop_reason == ("budget_exhausted" if budget == 3 else "target_established")


@pytest.mark.parametrize("arrival,reason", [(0, "target_established"), (-1, "budget_exhausted")])
def test_zero_step_target_progress_once(monkeypatch, arrival, reason):
    events = []
    controlled(
        monkeypatch,
        ("cpu", torch.float32),
        [[arrival]],
        budget=0,
        progress_callback=events.append,
    )
    assert len(events) == 1 and events[0].step == 0 and events[0].status == reason


@pytest.mark.parametrize("enabled", [False, True])
def test_sk_progress_host_reads_only_at_reporting_points(monkeypatch, progress_clock, enabled):
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
    events = []
    allowed = {-1, 0, 2, 4, 5} if enabled else {-1, 0, 5}
    for name in ("item", "__bool__", "cpu", "tolist"):
        original = getattr(torch.Tensor, name)

        def guarded(self, *args, _original=original, **kwargs):
            assert progress_clock[0] in allowed, "Unexpected host read"
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, name, guarded)
    if not enabled:

        def no_wall_reads():
            raise AssertionError("Disabled progress read the wall clock")

        monkeypatch.setattr(_search, "perf_counter", no_wall_reads)
    result = search(
        j,
        model=MODEL,
        integrator=ForwardEuler(0.1),
        num_steps=5,
        seed=0,
        progress_callback=events.append if enabled else None,
        progress_interval_seconds=2,
    )
    assert [p.step for p in events] == ([0, 2, 4, 5] if enabled else [])
    assert result.checked_time is None and result.executed_steps == 5
    assert all(p.observed_solved is None for p in events)


@pytest.mark.parametrize("target", [False, True])
def test_progress_reports_numerical_failure(monkeypatch, progress_clock, target):
    events = []
    original = _search._discrete_energy

    def broken(*args):
        energy = original(*args)
        if progress_clock[0] == 2:
            energy.fill_(torch.nan)
        return energy

    monkeypatch.setattr(_search, "_discrete_energy", broken)
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
    kwargs = {"target_energy": torch.tensor([-100.0], dtype=torch.float64)} if target else {}
    with pytest.raises(FloatingPointError):
        search(
            j,
            model=MODEL,
            integrator=ForwardEuler(0.1),
            num_steps=8,
            seed=0,
            stop_check_interval=2,
            progress_callback=events.append,
            progress_interval_seconds=2,
            **kwargs,
        )
    assert events[-1].status == "numerical_failure" and events[-1].step == 2


@pytest.mark.parametrize(
    "integrator", [ForwardEuler(0.1), AdaptiveEuler(0.01, 0, 1e-12, 1e-4, 0.5)]
)
@pytest.mark.parametrize("target", [False, True])
def test_progress_preserves_real_evolution_and_rng(execution, integrator, target):
    from dataclasses import fields

    device, dtype = execution
    batch = generate_wpe(num_spins=4, batch_size=3, device=device, dtype=dtype, seed=10, alpha=1)
    options = {"target_energy": batch.planted_energy, "time_metric": "ode_time"} if target else {}
    kwargs = dict(
        model=replace(MODEL, chi=[0.0, 0.5]), integrator=integrator, num_steps=7, seed=3, **options
    )
    events = []
    cpu_rng = torch.random.get_rng_state().clone()
    device_rng = torch.cuda.get_rng_state().clone() if device == "cuda" else None
    plain = search(batch.couplings, **kwargs)
    shown = search(
        batch.couplings, **kwargs, progress_callback=events.append, progress_interval_seconds=1e-9
    )
    assert events and events[-1].step == shown.executed_steps
    assert torch.equal(cpu_rng, torch.random.get_rng_state())
    if device_rng is not None:
        assert torch.equal(device_rng, torch.cuda.get_rng_state())
    for field in fields(plain):
        left, right = getattr(plain, field.name), getattr(shown, field.name)
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True)
        else:
            assert left == right


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), True, "1"])
def test_invalid_progress_interval(value):
    with pytest.raises(ValueError, match="progress_interval_seconds"):
        search(
            torch.tensor([[[0.0, 1.0], [1.0, 0.0]]]),
            model=MODEL,
            integrator=ForwardEuler(0.1),
            num_steps=0,
            seed=0,
            progress_interval_seconds=value,
        )


def test_invalid_progress_callback():
    with pytest.raises(TypeError, match="progress_callback"):
        search(
            torch.tensor([[[0.0, 1.0], [1.0, 0.0]]]),
            model=MODEL,
            integrator=ForwardEuler(0.1),
            num_steps=0,
            seed=0,
            progress_callback=True,
        )


@pytest.mark.parametrize("budget", [0, 3])
def test_best_spins_retain_initial_state_on_ties(monkeypatch, budget):
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)
    original_bind = ForwardEuler._bind

    def bind(*args):
        stepper = original_bind(*args)

        def advance(model, state):
            state["spins"].neg_()  # Global reversal preserves energy, changes the state.
            return j.new_full((1, 1), 0.1)

        stepper.advance = advance
        return stepper

    monkeypatch.setattr(ForwardEuler, "_bind", bind)
    result = search(
        j,
        model=MODEL,
        integrator=ForwardEuler(0.1),
        num_steps=budget,
        seed=0,
        initial_state={"spins": torch.ones((1, 2), dtype=torch.float64)},
        record_best_spins=True,
        accumulate_time=True,
    )
    assert result.best_spins.tolist() == [[[1, 1]]]
    assert result.best_spins.dtype == torch.int8
    assert result.best_energy.item() == -1
    assert result.best_step.item() == 0 and result.best_time.item() == 0


def test_best_spin_recording_requires_energy_tracking():
    j = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)
    kwargs = {
        "model": MODEL,
        "integrator": ForwardEuler(0.1),
        "num_steps": 0,
        "seed": 0,
        "record_best_spins": True,
    }
    with pytest.raises(ValueError, match="best-energy tracking"):
        search(j, **kwargs, compute_energy=False)
    with pytest.raises(ValueError, match="best-energy tracking"):
        search(j, **kwargs, target_energy=torch.tensor([-1.0], dtype=torch.float64))


@pytest.mark.parametrize("with_target", [False, True])
def test_best_state_keeps_transient_improvement_after_target_hit(
    monkeypatch, execution, with_target
):
    device, dtype = execution
    j = torch.tensor([[[0, 1, 2], [1, 0, 4], [2, 4, 0]]], device=device, dtype=dtype)
    states = torch.tensor(
        [[1, -1, 1], [1, 1, -1], [-1, 1, 1], [1, 1, 1], [-1, -1, -1], [1, -1, 1]],
        device=device,
        dtype=dtype,
    )
    # Independent edge sums: the first target hit is not the eventual minimum.
    energies = sum(
        -j[0, i, k] * states[:, i] * states[:, k] for i in range(3) for k in range(i + 1, 3)
    )
    assert energies.tolist() == [3, 5, -1, -7, -7, 3]
    original_bind = ForwardEuler._bind

    def bind(*args):
        stepper = original_bind(*args)
        step = 0

        def advance(model, state):
            nonlocal step
            step += 1
            state["spins"].copy_(states[step])
            return j.new_full((1, 1), step / 8)

        stepper.advance = advance
        return stepper

    monkeypatch.setattr(ForwardEuler, "_bind", bind)
    result = search(
        j,
        model=MODEL,
        integrator=ForwardEuler(0.1),
        num_steps=5,
        seed=0,
        initial_state={"spins": states[0][None]},
        accumulate_time=True,
        record_best_spins=True,
        **(
            {
                "target_energy": j.new_zeros(1, dtype=torch.float64),
                "stop_fraction": None,
                "track_best": True,
            }
            if with_target
            else {}
        ),
    )
    assert result.best_spins.tolist() == [[[1, 1, 1]]]
    assert result.best_energy.item() == -7
    assert result.best_step.item() == 3
    assert result.best_time.item() == 6 / 8
    assert result.checked_time.item() == 15 / 8
    if with_target:
        assert result.first_hit_step.item() == 2
        assert result.first_hit_energy.item() == -1
