"""Scalar collection settings, consistent with the baseline study workflow."""

import argparse
from dataclasses import dataclass, fields, replace
from pathlib import Path

from ..dynamics._model import _integer
from ..study.config import RunConfig as StudyConfig
from ..study.config import resolve as resolve_study


@dataclass(frozen=True)
class RunConfig:
    ensemble: str = "wpe"
    num_nodes: int = 100
    alpha: float = 1.0
    batch_size: int = 100
    num_steps: int = 50_000
    dtype: str = "float64"
    device: str = "auto"
    instance_seed: int = 0
    initialization_seed: int = 1
    chi: float = 0.0
    kappa: float = 1.0
    gamma: float = 0.02
    delta: float = 0.04
    eta: float = 1.0
    zeta: float = 0.0
    rho: float = 0.0
    integrator: str = "adaptive"
    dt: float = 0.5
    h0: float = 0.01
    nu: float = 0.0
    epsilon: float = 1e-12
    dt_min: float = 1e-4
    dt_max: float = 0.5
    time_metric: str = "ode_time"
    stop_mode: str = "fraction"
    stop_fraction: float = 0.5
    stop_check_interval: int = 10
    retirement_interval: int | None = 100
    energy_tolerance: float = 1e-7
    burn_in_steps: int = 500
    chunk_steps: int = 5000
    save_couplings: bool = False
    show_progress: bool = True
    progress_interval_seconds: float = 0.1
    output_root: Path | None = None
    branch_label: str | None = None
    run_name: str | None = None


def resolve(config):
    _integer("burn_in_steps", config.burn_in_steps, 0)
    _integer("chunk_steps", config.chunk_steps, 1)
    if config.retirement_interval is not None:
        _integer("retirement_interval", config.retirement_interval, 1)
    if max(config.num_nodes, config.batch_size) > 2**31 - 1:
        raise ValueError("Spin and instance IDs must fit int32.")
    # Reuse parameter, integrator, generator, precision and seed conventions;
    # no sampled trajectories or study-specific products are requested.
    shared = {field.name for field in fields(StudyConfig)}
    values = {
        field.name: getattr(config, field.name) for field in fields(config) if field.name in shared
    }
    return resolve_study(
        StudyConfig(**values, sample_count=0, spin_count=0, memory_count=0, generate_plots=False)
    )


def _retirement(text):
    return None if text.lower() == "none" else int(text)


def parse_args(defaults, argv=None):
    parser = argparse.ArgumentParser(description="Collect baseline spin flips without analysis.")
    parser.add_argument("--dry-run", action="store_true")
    choices = {
        "ensemble": ("wpe", "gaussian_sk"),
        "dtype": ("float32", "float64"),
        "integrator": ("fixed", "adaptive"),
        "time_metric": ("integration_steps", "ode_time"),
        "stop_mode": ("fraction", "budget"),
    }
    converters = {
        "output_root": Path,
        "branch_label": str,
        "run_name": str,
        "retirement_interval": _retirement,
    }
    for field in fields(defaults):
        name = field.name
        if name in ("show_progress", "save_couplings"):
            parser.add_argument(
                "--progress" if name == "show_progress" else "--save-couplings",
                dest=name,
                action=argparse.BooleanOptionalAction,
                default=argparse.SUPPRESS,
            )
        else:
            parser.add_argument(
                f"--{name.replace('_', '-')}",
                choices=choices.get(name),
                type=converters.get(name, type(field.default)),
                default=argparse.SUPPRESS,
            )
    args = vars(parser.parse_args(argv))
    dry_run = args.pop("dry_run")
    return replace(defaults, **args), dry_run
