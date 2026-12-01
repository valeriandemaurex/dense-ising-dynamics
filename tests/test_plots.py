"""Figure data and layout regressions using synthetic records, never experiments."""

import copy
import itertools
import math
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dense_ising_dynamics.dynamics import SearchResult
from dense_ising_dynamics.scaling import RunConfig
from dense_ising_dynamics.scaling.reporting import fit_scaling, summarize


@pytest.fixture
def plots():
    from dense_ising_dynamics.scaling import plots

    return plots


@pytest.fixture
def captured(plots, monkeypatch):
    figures = {}
    monkeypatch.setattr(plots, "_save", lambda fig, path: figures.__setitem__(Path(path).name, fig))
    yield figures
    for fig in figures.values():
        plots.plt.close(fig)


def resolved(**axes):
    values = {
        "chi": (0.0,),
        "kappa": (1.0,),
        "gamma": (0.02,),
        "delta": (0.04,),
        "eta": (1.0,),
        "zeta": (0.0,),
        "rho": (0.0,),
    }
    values.update(axes)
    return SimpleNamespace(
        active_parameters=tuple(name for name in values if name in axes),
        parameter_values=values,
        spacing={name: "linear" for name in values},
        configurations=tuple(
            dict(zip(values, row, strict=True)) for row in itertools.product(*values.values())
        ),
    )


def raw(steps, times=None, clocks=None, executed=10):
    return SearchResult(
        executed,
        "budget_exhausted",
        first_hit_step=torch.tensor(steps, dtype=torch.int64),
        first_hit_time=None if times is None else torch.tensor(times, dtype=torch.float64),
        checked_time=None if clocks is None else torch.tensor(clocks, dtype=torch.float64),
    )


def point(n, lower, median, upper, metric="integration_steps"):
    return {
        "num_spins": n,
        "metrics": {
            metric: {
                name: {"value": value, "resolved": value is not None}
                for name, value in zip(
                    ("lower", "median", "upper"), (lower, median, upper), strict=True
                )
            }
        },
    }


@pytest.mark.parametrize("spacing", ["linear", "log"])
@pytest.mark.parametrize("count", [0, 1, 2, 31])
def test_sweep_keeps_full_range_and_gaps(plots, captured, spacing, count):
    x = (
        tuple(-1 + 2 * i / 30 for i in range(31))
        if spacing == "linear"
        else tuple(10 ** (-3 + i / 10) for i in range(31))
    )
    r = resolved(delta=x)
    r.spacing["delta"] = spacing
    values = torch.full((31,), torch.nan, dtype=torch.float64)
    indices = list(range(31)) if count == 31 else list(range(15, 15 + count))
    values[indices] = torch.arange(1, count + 1, dtype=torch.float64)
    plots.sweep_plot(
        "sweep.png", r, values, title="Sparse thresholds", label="ODE time", context="Synthetic"
    )
    ax = captured["sweep.png"].axes[0]
    assert ax.get_xlim()[0] < min(x) and ax.get_xlim()[1] > max(x)
    assert ax.get_xscale() == spacing
    assert torch.isnan(torch.as_tensor(ax.lines[0].get_ydata())).sum() == 31 - count
    if count < 31:
        status = next(line for line in ax.lines if "Unresolved" in line.get_label())
        assert len(status.get_xdata()) == 31 - count
        assert max(status.get_ydata()) < 0
    assert all(text.get_text() != "unresolved" for text in ax.texts)


@pytest.mark.parametrize("count", [0, 1, 2])
def test_sparse_export_has_bounded_dimensions(plots, tmp_path, count):
    x = tuple(-1 + 2 * i / 30 for i in range(31))
    values = [math.nan] * 31
    values[16 : 16 + count] = [1208.2, 1190.0][:count]
    path = tmp_path / "sweep.png"
    plots.sweep_plot(
        path,
        resolved(delta=x),
        values,
        title="Per-configuration time to solve 100%",
        label="ODE time",
        context="Synthetic regression for the 26,679-pixel-wide figure.",
    )
    width, height = struct.unpack(">II", path.read_bytes()[16:24])
    assert width == 1260 and 800 <= height < 1100


def test_manual_sweep_pairs_sorted_and_single_value_valid(plots, captured):
    r = resolved(gamma=(1.0, 0.01, 0.1))
    r.spacing["gamma"] = "log"
    plots.sweep_plot("manual.png", r, [30, 10, 20], title="Manual", label="Steps", context="")
    line = captured["manual.png"].axes[0].lines[0]
    assert list(line.get_xdata()) == [0.01, 0.1, 1.0]
    assert list(line.get_ydata()) == [10, 20, 30]
    plots.sweep_plot(
        "one.png", resolved(delta=(0.2,)), [math.nan], title="One", label="Steps", context=""
    )
    lo, hi = captured["one.png"].axes[0].get_xlim()
    assert lo < 0.2 < hi


def test_heatmap_mapping_and_neutral_missing_cells(plots, captured):
    r = resolved(chi=(-0.5, 0.5), gamma=(0.01, 0.1, 1.0))
    plots.sweep_plot(
        "grid.png", r, [10, 20, math.nan, 40, 0, 60], title="Grid", label="Steps", context=""
    )
    fig = captured["grid.png"]
    image = fig.axes[0].images[0]
    array = image.get_array()
    assert array.shape == (3, 2) and array[0, 1] == 40 and array[1, 1] == 0
    assert array.mask[2, 0]
    assert list(image.cmap.get_bad()[:3]) == pytest.approx([221 / 255] * 3)
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == ["-0.5", "0.5"]
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ["0.01", "0.1", "1"]
    assert any("Gray cells" in text.get_text() for text in fig.texts)


@pytest.mark.parametrize(
    "x,y",
    [
        (tuple(10 ** (-3 + i / 5) for i in range(11)), tuple(-1 + i / 5 for i in range(11))),
        (tuple(10 ** (-6 + i / 10) for i in range(61)), tuple(-1 + i / 30 for i in range(61))),
        (tuple(1 + i * 1e-9 for i in range(11)), tuple(-1 - i * 1e-9 for i in range(11))),
        ((0.123456789012341, 0.123456789012342), (-0.123456789012342, -0.123456789012341)),
        # A long endpoint beside the mandatory zero label needs rotation.
        ((-0.123456789012341, 0, *(1 + i * 1e-15 for i in range(9))), (-1, 0, 1)),
    ],
)
@pytest.mark.parametrize("availability", ["all", "sparse", "none"])
def test_heatmap_labels_fit_at_export_resolution(plots, x, y, availability):
    values = [float(i) for i in range(len(x) * len(y))]
    if availability != "all":
        values = [math.nan] * len(values)
        if availability == "sparse":
            values[len(values) // 2] = 1
    fig = plots._sweep_figure(
        resolved(chi=x, gamma=y),
        values,
        title="Grid layout regression",
        label="Integration steps",
        context="Caption with experiment context. " * 10,
    )
    try:
        fig.set_dpi(150)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ax = fig.axes[0]
        for axis, coordinates in ((ax.xaxis, x), (ax.yaxis, y)):
            labels = axis.get_ticklabels()
            boxes = [label.get_window_extent(renderer) for label in labels]
            for i, box in enumerate(boxes):
                assert not any(box.overlaps(other) for other in boxes[i + 1 :])
            shown = list(axis.get_ticklocs())
            assert 0 in shown and len(coordinates) - 1 in shown
            if 0 in coordinates:
                assert coordinates.index(0) in shown
            assert len({label.get_text() for label in labels}) == len(labels)
            for position, label in zip(shown, labels, strict=True):
                assert float(label.get_text()) == pytest.approx(
                    coordinates[int(position)], rel=5e-4
                )
        texts = list(fig.texts)
        for axis in fig.axes:
            texts.extend(
                [
                    axis.xaxis.label,
                    axis.yaxis.label,
                    *axis.get_xticklabels(),
                    *axis.get_yticklabels(),
                    axis.xaxis.get_offset_text(),
                    axis.yaxis.get_offset_text(),
                ]
            )
        for text in texts:
            if not text.get_text() or not text.get_visible():
                continue
            box = text.get_window_extent(renderer)
            assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)
        assert (
            ax.xaxis.label.get_window_extent(renderer).y0
            > fig.texts[1].get_window_extent(renderer).y1
        )
    finally:
        plots.plt.close(fig)


def test_pooled_contributions_and_solved_fraction_match_records(plots, captured, tmp_path):
    cfg = RunConfig(
        batch_size=4,
        chi=(0, 0.5),
        gamma=(0.01, 0.1),
        evaluation_mode="pooled_any_member",
        time_metric="integration_steps",
    )
    r = resolved(chi=(0, 0.5), gamma=(0.01, 0.1))
    records = raw([[1, -1, -1, -1], [2, 3, -1, -1], [-1, -1, 4, -1], [-1, -1, 5, -1]])
    summary, data = summarize(cfg, r, 25, 10, records)
    plots.make_figures(
        tmp_path / "figures",
        cfg,
        r,
        summary,
        data,
        [summary],
        {"integration_steps": fit_scaling([summary], "integration_steps")},
    )
    fractions = captured["solved_fraction.png"].axes[0].images[0].get_array()
    shares = captured["integration_steps_contributions.png"].axes[0].images[0].get_array()
    assert fractions.tolist() == [[0.25, 0.25], [0.5, 0.25]]
    assert shares.tolist() == [[0.25, 0.25], [0.25, 0.0]]
    assert float(shares.sum()) == 0.75


@pytest.mark.parametrize("mode", ["pooled_any_member", "best_single_config"])
def test_sk_heatmap_is_mean_best_energy_per_spin(plots, captured, tmp_path, mode):
    cfg = RunConfig(
        ensemble="gaussian_sk", batch_size=2, chi=(0, 0.5), gamma=(0.01, 0.1), evaluation_mode=mode
    )
    r = resolved(chi=(0, 0.5), gamma=(0.01, 0.1))
    records = SearchResult(
        10,
        "budget_exhausted",
        best_energy=torch.tensor([[-2.0, -6.0], [-4.0, -8.0], [-8.0, -12.0], [-6.0, -10.0]]),
    )
    summary, data = summarize(cfg, r, 4, 10, records)
    plots.make_figures(tmp_path / "figures", cfg, r, summary, data, [summary], {})
    ax = captured["mean_best_energy.png"].axes[0]
    assert ax.images[0].get_array().tolist() == [[-1.0, -2.5], [-1.5, -2.0]]
    assert summary["mean_best_energy_per_spin"] == -2.5
    assert list(captured) == ["mean_best_energy.png"]


@pytest.mark.parametrize("value", [0.0, -0.5, 3.0])
def test_constant_heatmap_colorbar_has_only_measured_value(plots, captured, value):
    plots.sweep_plot(
        "constant.png",
        resolved(chi=(0, 0.5), gamma=(0.01, 0.1)),
        [value, math.nan, value, math.nan],
        title="Constant",
        label="Value",
        context="",
    )
    fig = captured["constant.png"]
    assert list(fig.axes[1].get_yticks()) == [value]


@pytest.mark.parametrize("dimensions", [1, 2])
def test_fraction_axes_use_same_zero_one_scale(plots, captured, dimensions):
    r = (
        resolved(delta=(-0.2, 0.2))
        if dimensions == 1
        else resolved(chi=(0, 0.5), gamma=(0.01, 0.1))
    )
    values = [0.2, 0.3] if dimensions == 1 else [0.2, 0.3, 0.2, 0.3]
    plots._fraction_sweep(
        "fraction.png", r, values, title="Fractions", label="Fraction", context=""
    )
    ax = captured["fraction.png"].axes[0]
    assert (ax.get_ylim() if dimensions == 1 else ax.images[0].get_clim()) == (0, 1)


@pytest.mark.parametrize(
    "lower,median,upper",
    [
        (0, 600, 1208),
        (None, 600, 1208),
        (300, 600, None),
        (0, 0, 1208),
        (0, None, 1208),
        (0, 0, 0),
        (None, None, None),
    ],
)
@pytest.mark.parametrize("metric", ["integration_steps", "ode_time"])
def test_independent_quantiles_and_status_rows(plots, captured, lower, median, upper, metric):
    row = point(25, lower, median, upper, metric)
    original = copy.deepcopy(row)
    plots.scaling_plot(
        "bands.png", [row], metric, fit_scaling([row], metric), RunConfig(band_half_width=0.5)
    )
    ax = captured["bands.png"].axes[0]
    for kind, q, value in (("lower", "0%", lower), ("upper", "100%", upper)):
        if value is not None and value > 0:
            line = next(line for line in ax.lines if line.get_label() == f"{q} threshold")
            assert list(line.get_ydata()) == [value]
        else:
            line = next(line for line in ax.lines if line.get_label().startswith(f"{q} threshold:"))
            assert max(line.get_ydata()) < 0  # Status coordinates, not substitute times.
    assert row == original
    if median is None or median == 0:
        assert math.isnan(ax.lines[0].get_ydata()[0])


@pytest.mark.parametrize(
    "next_size,kind", [(5, "extrapolation"), (15, "interpolation"), (40, "extrapolation")]
)
def test_scaling_sorted_without_mutation_and_estimate_label(plots, captured, next_size, kind):
    rows = [point(n, t / 2, t, t * 2) for n, t in ((20, 40), (10, 20), (30, 60))]
    before = copy.deepcopy(rows)
    fit = fit_scaling(rows, "integration_steps", next_size)
    plots.scaling_plot("scale.png", rows, "integration_steps", fit, RunConfig())
    ax = captured["scale.png"].axes[0]
    assert list(ax.lines[0].get_xdata()) == [10, 20, 30]
    assert list(ax.lines[0].get_ydata()) == [20, 40, 60]
    assert any(kind in label for label in ax.get_legend_handles_labels()[1])
    curve = next(line for line in ax.lines if line.get_label().startswith("Fit:"))
    assert min(curve.get_xdata()) <= next_size * (1 + 1e-14)
    assert max(curve.get_xdata()) >= next_size * (1 - 1e-14)
    assert rows == before


@pytest.mark.parametrize("mode", ["pooled_any_member", "best_single_config"])
@pytest.mark.parametrize("metric", ["integration_steps", "ode_time"])
def test_histogram_and_cdf_counts_ties_zeros_and_denominator(
    plots, captured, tmp_path, mode, metric
):
    cfg = RunConfig(batch_size=5, evaluation_mode=mode, time_metric=metric, band_half_width=0.25)
    r = resolved()
    records = raw(
        [[0, 1, 1, 3, -1]],
        [[0, 1, 1, 3, -1]] if metric == "ode_time" else None,
        [[10] * 5] if metric == "ode_time" else None,
    )
    summary, data = summarize(cfg, r, 25, 10, records)
    fits = {name: fit_scaling([summary], name) for name in summary["metrics"]}
    plots.make_figures(tmp_path / "figures", cfg, r, summary, data, [summary], fits)
    hist = captured[f"{metric}_histogram.png"]
    ax = hist.axes[0]
    assert sum(p.get_height() for p in ax.patches) == 4
    assert all(p.get_x() >= 0 for p in ax.patches)
    assert "Hits at zero: 1" in " ".join(text.get_text() for text in hist.texts)
    curve = captured[f"{metric}_solved_fraction.png"].axes[0].lines[0]
    assert list(curve.get_xdata()) == [0, 1, 3, 10]
    assert list(curve.get_ydata()) == pytest.approx([0.2, 0.6, 0.8, 0.8])


def test_outside_window_thresholds_are_notes_not_invisible_legend_lines(plots, captured, tmp_path):
    cfg = RunConfig(batch_size=4, chi=(0, 0.5), band_half_width=0.25)
    r = resolved(chi=(0, 0.5))
    records = raw(
        [[1, 1, 1, -1], [2, 2, 2, -1]], [[2, 2, 2, -1], [3, 3, 3, -1]], [[4, 4, 4, 1], [4, 4, 4, 1]]
    )
    summary, data = summarize(cfg, r, 25, 10, records)
    plots.make_figures(
        tmp_path / "figures",
        cfg,
        r,
        summary,
        data,
        [summary],
        {m: fit_scaling([summary], m) for m in summary["metrics"]},
    )
    fig = captured["ode_time_histogram.png"]
    assert not fig.axes[0].lines
    assert any("outside displayed window: 50%=2, 75%=2" in text.get_text() for text in fig.texts)
    curve = captured["ode_time_solved_fraction.png"].axes[0].lines[0]
    assert max(curve.get_xdata()) == 1 and max(curve.get_ydata()) == 0


@pytest.mark.parametrize("hits", [[0, 0], [-1, -1]])
def test_zero_window_and_repeated_threshold_labels(plots, captured, tmp_path, hits):
    cfg = RunConfig(batch_size=2)
    r = resolved()
    summary, data = summarize(cfg, r, 25, 0, raw([hits], [hits], [[0, 0]], executed=0))
    plots.make_figures(
        tmp_path / "figures",
        cfg,
        r,
        summary,
        data,
        [summary],
        {m: fit_scaling([summary], m) for m in summary["metrics"]},
    )
    fig = captured["ode_time_histogram.png"]
    if hits[0] == 0:
        assert fig.axes[0].get_legend_handles_labels()[1] == ["50% threshold"]
    curve = captured["ode_time_solved_fraction.png"].axes[0].lines[0]
    assert list(curve.get_xdata()) == [0]
    assert list(curve.get_ydata()) == [1 if hits[0] == 0 else 0]


def test_titles_and_selected_parameter_caption(plots, captured, tmp_path):
    cfg = RunConfig(
        batch_size=2, delta=(-0.2, 0.2), evaluation_mode="best_single_config", band_half_width=0.5
    )
    r = resolved(delta=(-0.2, 0.2))
    summary, data = summarize(
        cfg, r, 25, 10, raw([[1, 3], [1, -1]], [[1, 3], [1, -1]], [[10, 10], [10, 10]])
    )
    plots.make_figures(
        tmp_path / "figures",
        cfg,
        r,
        summary,
        data,
        [summary],
        {m: fit_scaling([summary], m) for m in summary["metrics"]},
    )
    assert "100%" in captured["ode_time_upper_sweep.png"]._suptitle.get_text()
    assert captured["ode_time_upper_sweep.png"].axes[0].get_ylabel() == "ODE time"
    assert "Selected configuration 0: delta=-0.2" in " ".join(
        t.get_text() for t in captured["ode_time_histogram.png"].texts
    )
    assert "rho=0" in " ".join(t.get_text() for t in captured["ode_time_histogram.png"].texts)


def test_threshold_exponent_heatmap_axes(plots, captured):
    r = resolved(delta=(0.8, 1.2), rho=(0.4, 0.5, 0.6))
    plots.sweep_plot(
        "threshold.png", r, list(range(1, 7)), title="Threshold sweep", label="Steps", context=""
    )
    ax = captured["threshold.png"].axes[0]
    assert ax.get_xlabel() == "delta (grid values)"
    assert ax.get_ylabel() == "rho (grid values)"


def test_export_closes_figures_on_collision_and_failure(plots, tmp_path, monkeypatch):
    path = tmp_path / "existing.png"
    path.write_bytes(b"preserve")
    fig = plots.plt.figure()
    with pytest.raises(FileExistsError):
        plots._save(fig, path)
    assert not plots.plt.fignum_exists(fig.number) and path.read_bytes() == b"preserve"
    fig = plots.plt.figure()

    def fail(*args, **kwargs):
        raise RuntimeError("failed export")

    monkeypatch.setattr(fig, "savefig", fail)
    with pytest.raises(RuntimeError, match="failed export"):
        plots._save(fig, tmp_path / "new.png")
    assert not plots.plt.fignum_exists(fig.number)


def test_caption_and_unresolved_markers_stay_inside_canvas(plots):
    from matplotlib.text import Text

    values = [math.nan] * 31
    values[16:18] = [1208.2, 1190]
    fig = plots._sweep_figure(
        resolved(delta=tuple(-1 + 2 * i / 30 for i in range(31))),
        values,
        title="Per-configuration time to solve 100%",
        label="ODE time",
        context="Synthetic caption with deliberately long content. " * 12,
    )
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bounds = fig.bbox
        ax = fig.axes[0]
        texts = [*fig.texts, ax.xaxis.label, ax.yaxis.label]
        texts.extend(ax.get_legend().findobj(Text))
        for text in texts:
            box = text.get_window_extent(renderer)
            assert bounds.contains(box.x0, box.y0) and bounds.contains(box.x1, box.y1)
        status = next(line for line in ax.lines if "Unresolved" in line.get_label())
        for x, y in status.get_transform().transform(status.get_xydata()):
            assert bounds.contains(x, y)
    finally:
        plots.plt.close(fig)
