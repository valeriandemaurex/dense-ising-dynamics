"""CAC study/scaling workflows using shared reporting and orchestration."""

import math
import sys

from .._sb_workflows import _cpu_fields, _save_tensors
from .._sb_workflows import preview as _preview
from .._sb_workflows import run as _run
from ..instances import generate_gaussian_sk, generate_wpe
from .config import StudyConfig, resolve
from .model import COUPLING_NORMALIZATION, PARAMETERS, SOURCE, SOURCE_DETAILS
from .search import search

__all__ = [
    "StudyConfig",
    "_cpu_fields",
    "_save_tensors",
    "generate_gaussian_sk",
    "generate_wpe",
    "preview",
    "resolve",
    "run",
    "search",
]

STUDY_EXPERIMENT, SCALING_EXPERIMENT = "cac_study", "cac_scaling"
INITIALIZATION = "Gaussian amplitudes with configured initialization_std; unit controls; shared starts by attempt ordinal"
MEASUREMENTS = "float64 original-J energy every update; cumulative steps and dt*steps"
CLOCK_DEFINITION = "ode_time = dt * cumulative updates; reset overhead excluded"
SOURCE_METADATA = {
    "source": SOURCE,
    "coupling_normalization": COUPLING_NORMALIZATION,
    **SOURCE_DETAILS,
    "failure_policy": "raise for nonfinite states/energy or nonpositive controls",
}


def _search_arguments(config):
    return {"dt": config.dt, "initialization_std": config.initialization_std}


def _study_metadata(config, n, result, records, summary, rows):
    summary.update(
        **{name: getattr(config, name) for name in PARAMETERS},
        coupling_prefactor_before_rms=config.coupling_gain / math.sqrt(n),
    )


def _scaling_metadata(config, n, result, records, summary):
    for row in summary["per_configuration"]:
        row["coupling_prefactor_before_rms"] = row["coupling_gain"] / math.sqrt(n)


def preview(config, resolved=None, *, project_root=None, location=None):
    return _preview(
        config,
        resolved,
        backend=sys.modules[__name__],
        project_root=project_root,
        location=location,
    )


def run(config, *, project_root=None):
    return _run(config, backend=sys.modules[__name__], project_root=project_root)
