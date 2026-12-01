"""DSB study/scaling workflows using shared reporting and orchestration."""

import math
import sys

from .._sb_workflows import _cpu_fields, _save_tensors
from .._sb_workflows import preview as _preview
from .._sb_workflows import run as _run
from ..instances import generate_gaussian_sk, generate_wpe
from .config import StudyConfig, resolve
from .model import COUPLING_NORMALIZATION, REFERENCE_IMPLEMENTATION, SOURCE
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

STUDY_EXPERIMENT, SCALING_EXPERIMENT = "sb_study", "sb_scaling"
INITIALIZATION = (
    "independent uniform [-0.1,0.1] positions and momenta; shared starts by attempt ordinal"
)
MEASUREMENTS = "float64 original-J energy every update; cumulative steps and dt*steps"
CLOCK_DEFINITION = "ode_time = dt * cumulative updates; reset overhead excluded"
SOURCE_METADATA = {
    "source": SOURCE,
    "reference_implementation": REFERENCE_IMPLEMENTATION,
    "pump_schedule": "linspace(0,1,L); one-step attempt uses zero; no hold",
    "coupling_normalization": COUPLING_NORMALIZATION,
    "parameterization": "dSB kick-drift-walls; feedback g/(J_rms*sqrt(N)); coupling_gain is g",
}


def _search_arguments(config):
    return {"dt": config.dt}


def _study_metadata(config, n, result, records, summary, rows):
    summary.update(
        coupling_gain=config.coupling_gain,
        effective_coupling_gain=config.coupling_gain / math.sqrt(n),
    )


def _scaling_metadata(config, n, result, records, summary):
    for row in summary["per_configuration"]:
        row["effective_coupling_gain"] = row["coupling_gain"] / math.sqrt(n)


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
