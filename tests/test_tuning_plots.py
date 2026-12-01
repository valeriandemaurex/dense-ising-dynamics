"""Tuning figures must preserve existing artifacts, like study/scaling figures."""

import importlib

import pytest


@pytest.mark.parametrize("method", ["cac", "simulated_bifurcation"])
@pytest.mark.parametrize("filename", ["training.png", "validation.png", "parameters.png"])
def test_tuning_figures_never_overwrite_existing_outputs(tmp_path, method, filename):
    plots = importlib.import_module(f"dense_ising_dynamics.{method}.tuning_plots")
    config = importlib.import_module(f"dense_ising_dynamics.{method}.tuning_config").TuningConfig()
    import matplotlib.pyplot as plt

    directory = tmp_path / "figures"
    directory.mkdir()
    existing = directory / filename
    existing.write_bytes(b"existing research figure")
    open_figures = plt.get_fignums()

    with pytest.raises(FileExistsError):
        plots.make_figures(tmp_path, [], [], config)

    assert existing.read_bytes() == b"existing research figure"
    assert plt.get_fignums() == open_figures
