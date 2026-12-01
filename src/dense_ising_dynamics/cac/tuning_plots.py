"""Training, validation and parameter figures using shared reporting."""

from .._tuning_plots import make_figures as _make_figures
from .model import PARAMETERS


def make_figures(location, training, validation, config):
    return _make_figures(location, training, validation, config, parameters=PARAMETERS)
