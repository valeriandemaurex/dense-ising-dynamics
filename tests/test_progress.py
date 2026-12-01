"""Human-readable progress rendering without real experiments or wall-time waits."""

import io
from dataclasses import replace
from functools import partial

import pytest
from tqdm import tqdm

from dense_ising_dynamics.dynamics import SearchProgress
from dense_ising_dynamics.scaling import RunConfig, _progress


@pytest.fixture
def output(monkeypatch):
    stream = io.StringIO()
    monkeypatch.setattr(_progress, "tqdm", partial(tqdm, file=stream, ascii=True, ncols=240))
    return stream


@pytest.mark.parametrize(
    "mode,label",
    [
        ("pooled_any_member", "observed solved"),
        ("best_single_config", "max within one config"),
    ],
)
def test_wpe_display_counts_steps_and_pending_ode(output, mode, label):
    config = RunConfig(batch_size=4, evaluation_mode=mode)
    with _progress.progress_display(config, 25, 100) as update:
        update(SearchProgress(0, 100, 4, "running", 0, 2))
        update(SearchProgress(10, 100, 4, "running", 3, 2, True))
        update(SearchProgress(100, 100, 4, "budget_exhausted", 3, 2, True))
    rendered = output.getvalue()
    assert f"{label}=3/4" in rendered and "target=2" in rendered
    assert "100/100 steps" in rendered and "checking ODE coverage" in rendered
    assert "budget exhausted" in rendered and "steps/s" in rendered
    assert "target established" not in rendered
    assert "it/s" not in rendered and "instance/s" not in rendered
    assert "remaining" not in rendered and "ETA" not in rendered


@pytest.mark.parametrize("steps", [0, 10])
def test_sk_display_budget_without_solved_claim(output, steps):
    with _progress.progress_display(RunConfig(ensemble="gaussian_sk"), 25, steps) as update:
        update(SearchProgress(steps, steps, 100, "budget_exhausted"))
    rendered = output.getvalue()
    assert f"{steps}/{steps} steps" in rendered and "budget exhausted" in rendered
    assert "observed solved" not in rendered and "target=" not in rendered


@pytest.mark.parametrize("error", [RuntimeError("test"), KeyboardInterrupt()])
def test_progress_closes_and_reports_errors(output, error):
    existing = set(tqdm._instances)
    with pytest.raises(type(error)), _progress.progress_display(RunConfig(), 25, 100) as update:
        update(SearchProgress(10, 100, 100, "running", 5, 50))
        raise error
    assert set(tqdm._instances) == existing
    text = output.getvalue()
    assert ("interrupted" if isinstance(error, KeyboardInterrupt) else "error") in text
    assert "10/100 steps" in text


@pytest.mark.parametrize("ensemble", ["wpe", "gaussian_sk"])
def test_step_rate_without_new_successes(monkeypatch, ensemble):
    stream = io.StringIO()
    now = [100.0]
    bars = []

    def make_bar(**kwargs):
        bar = tqdm(file=stream, ascii=True, ncols=240, **kwargs)
        bar._time = lambda: now[0]
        bar.start_t = bar.last_print_t = now[0]
        bars.append(bar)
        return bar

    monkeypatch.setattr(_progress, "tqdm", make_bar)
    with _progress.progress_display(RunConfig(ensemble=ensemble), 25, 100) as update:
        update(SearchProgress(0, 100, 100, "running", 0, 50))
        now[0] += 2
        update(SearchProgress(10, 100, 100, "running", 0, 50))
        assert bars[0].n == 10
        assert bars[0].format_dict["rate"] == pytest.approx(5)
        now[0] += 2
        update(SearchProgress(30, 100, 100, "running", 0, 50))
        # tqdm's default exponential smoothing, rather than a solved-instance rate.
        assert 5 < bars[0].format_dict["rate"] < 10
        assert bars[0].n == 30
    rendered = stream.getvalue()
    assert "5.00steps/s" in rendered and "30/100 steps" in rendered
    assert "remaining" not in rendered and "ETA" not in rendered


def test_slow_rate_stays_in_steps_per_second(monkeypatch, output):
    with _progress.progress_display(RunConfig(), 25, 100) as update:
        bar = next(iter(tqdm._instances))
        monkeypatch.setattr(bar, "_time", lambda: bar.start_t + 10)
        update(SearchProgress(1, 100, 100, "running", 0, 50))
    assert "0.10steps/s" in output.getvalue()
    assert "s/steps" not in output.getvalue()


@pytest.mark.parametrize("step", [0, 10])
def test_wpe_early_success_keeps_actual_steps(output, step):
    with _progress.progress_display(RunConfig(), 25, 100) as update:
        update(SearchProgress(step, 100, 100, "target_established", 50, 50))
        assert next(iter(tqdm._instances)).n == step
    rendered = output.getvalue()
    assert f"{step}/100 steps" in rendered and "target established" in rendered
    assert "100/100 steps" not in rendered


def test_wpe_budget_progress_has_solved_count_without_target(output):
    from dense_ising_dynamics.study import RunConfig as StudyConfig

    with _progress.progress_display(StudyConfig(stop_mode="budget"), 25, 100) as update:
        update(SearchProgress(0, 100, 100, "running", 100))
        update(SearchProgress(100, 100, 100, "budget_exhausted", 100))
    rendered = output.getvalue()
    assert "observed solved=100/100" in rendered and "100/100 steps" in rendered
    assert "budget exhausted" in rendered
    assert "target=" not in rendered and "checking ODE coverage" not in rendered


def test_disabled_progress_creates_no_bar(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Created a disabled bar")

    monkeypatch.setattr(_progress, "tqdm", forbidden)
    with _progress.progress_display(replace(RunConfig(), show_progress=False), 25, 100) as callback:
        assert callback is None
