"""Scalar study settings, deterministic sampling, and command-line overrides."""

import argparse
import math
from dataclasses import dataclass, fields, replace
from numbers import Real
from pathlib import Path

import torch

from .._workflow import derived_seed
from ..dynamics import AdaptiveEuler, BaselineSpinMemory, ForwardEuler, Recording
from ..dynamics._model import PARAMETERS, _integer, _seed
from ..dynamics._recording import _axis_indices
from ..instances import _resolve_density, _validate_inputs


@dataclass(frozen=True)
class RunConfig:
    ensemble: str = "wpe"
    num_nodes: int = 100
    alpha: float = 1.0
    batch_size: int = 100
    num_steps: int = 20_000
    dtype: str = "float32"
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
    energy_tolerance: float = 1e-7
    recording_interval: int = 1
    sample_count: int = 1
    instance_ids: tuple[int, ...] | None = None
    spin_count: int | str = 50
    memory_count: int | str = 50
    recording_seed: int = 2
    zoom_fraction: float = 0.1
    zoom_steps: tuple[int, int] | None = None
    ground_state_occupancy: bool = False
    generate_plots: bool = True
    save_couplings: bool = False
    show_progress: bool = True
    progress_interval_seconds: float = 0.1
    output_root: Path | None = None
    branch_label: str | None = None
    run_name: str | None = None


@dataclass(frozen=True)
class ResolvedConfig:
    device: torch.device
    dtype: torch.dtype
    model: BaselineSpinMemory
    integrator: ForwardEuler | AdaptiveEuler
    seeds: dict[str, int]
    instance_ids: tuple[int, ...]
    recording: Recording | None


def _finite(name, value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite scalar.")


def resolve(config: RunConfig) -> ResolvedConfig:
    if not isinstance(config.ground_state_occupancy, bool):
        raise TypeError("ground_state_occupancy must be boolean.")
    if config.ground_state_occupancy and (config.ensemble != "wpe" or config.stop_mode != "budget"):
        raise ValueError("ground_state_occupancy requires WPE and stop_mode=budget.")
    if config.stop_mode not in ("fraction", "budget"):
        raise ValueError("stop_mode must be fraction or budget.")
    if config.ensemble not in ("wpe", "gaussian_sk"):
        raise ValueError("ensemble must be wpe or gaussian_sk.")
    if config.dtype not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64.")
    dtype = getattr(torch, config.dtype)
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if config.device == "auto"
        else config.device
    )
    device = _validate_inputs(
        config.num_nodes, config.batch_size, device, dtype, config.instance_seed
    )
    _seed(config.initialization_seed)
    _seed(config.recording_seed)
    _integer("num_steps", config.num_steps, 0)
    if config.num_steps > 2**53 - 1:
        raise ValueError("num_steps exceeds exact float64 threshold-index representation.")
    _integer("recording_interval", config.recording_interval, 1)
    _integer("sample_count", config.sample_count, 0)
    if config.instance_ids is None and config.sample_count > config.batch_size:
        raise ValueError("sample_count exceeds batch_size.")
    for name, total in (
        ("spin_count", config.num_nodes),
        ("memory_count", config.num_nodes * (config.num_nodes - 1) // 2),
    ):
        count = getattr(config, name)
        if count != "all":
            _integer(name, count, 0)
            if count > total:
                raise ValueError(f"{name} exceeds the {total} available variables.")
    _finite("zoom_fraction", config.zoom_fraction)
    if not 0 < config.zoom_fraction <= 1:
        raise ValueError("zoom_fraction must be in (0,1].")
    if config.zoom_steps is not None:
        if not isinstance(config.zoom_steps, (tuple, list)) or len(config.zoom_steps) != 2:
            raise ValueError("zoom_steps requires (start, end).")
        for value in config.zoom_steps:
            _integer("zoom step", value, 0)
        if config.zoom_steps[0] >= config.zoom_steps[1]:
            raise ValueError("zoom_steps requires start < end.")
    for name in ("generate_plots", "show_progress", "save_couplings"):
        if not isinstance(getattr(config, name), bool):
            raise TypeError(f"{name} must be boolean.")
    _finite("progress_interval_seconds", config.progress_interval_seconds)
    if config.progress_interval_seconds <= 0:
        raise ValueError("progress_interval_seconds must be positive.")
    if config.ensemble == "wpe":
        _resolve_density(config.num_nodes, config.alpha, None)
        _integer("stop_check_interval", config.stop_check_interval, 1)
        _finite("stop_fraction", config.stop_fraction)
        _finite("energy_tolerance", config.energy_tolerance)
        if not 0 < config.stop_fraction <= 1 or config.energy_tolerance <= 0:
            raise ValueError("Require stop_fraction in (0,1] and energy_tolerance > 0.")
        if config.time_metric not in ("integration_steps", "ode_time"):
            raise ValueError("Unknown time_metric.")
    values = {name: getattr(config, name) for name in PARAMETERS}
    for name, value in values.items():
        _finite(name, value)
    model = BaselineSpinMemory(**values)
    if config.integrator == "fixed":
        integrator = ForwardEuler(config.dt)
    elif config.integrator == "adaptive":
        integrator = AdaptiveEuler(
            config.h0, config.nu, config.epsilon, config.dt_min, config.dt_max
        )
    else:
        raise ValueError("integrator must be fixed or adaptive.")
    scalar = torch.zeros((), device=device, dtype=dtype)
    model._prepare_parameters(scalar, config.num_nodes)
    integrator._bind(scalar, config.num_nodes)
    seeds = {
        purpose: derived_seed(base, config.ensemble, config.num_nodes, purpose)
        for purpose, base in (
            ("instance", config.instance_seed),
            ("initialization", config.initialization_seed),
            ("study_instances", config.recording_seed),
            ("study_variables", config.recording_seed),
        )
    }
    if config.instance_ids is None:
        rng = torch.Generator(device="cpu").manual_seed(seeds["study_instances"])
        ids = tuple(
            sorted(
                torch.randperm(config.batch_size, generator=rng, device="cpu")[
                    : config.sample_count
                ].tolist()
            )
        )
    else:
        ids = tuple(_axis_indices(config.instance_ids, config.batch_size, "instance_ids").tolist())
    recording = (
        None
        if not ids
        else Recording(
            config.recording_interval,
            spins=config.spin_count,
            memories=config.memory_count,
            continuous_energy=True,
            discrete_energy=True,
            instances=ids,
            seed=seeds["study_variables"],
            destination="cpu",
            timestep=config.integrator == "adaptive",
        )
    )
    return ResolvedConfig(device, dtype, model, integrator, seeds, ids, recording)


def _indices(text):
    try:
        return tuple(int(x.strip()) for x in text.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use comma-separated integers.") from error


def _count(text):
    if text == "all":
        return text
    try:
        return int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use an integer count or 'all'.") from error


def parse_args(defaults: RunConfig, argv=None):
    parser = argparse.ArgumentParser(description="Study one baseline dynamics configuration.")
    parser.add_argument("--dry-run", action="store_true")
    choices = {
        "ensemble": ("wpe", "gaussian_sk"),
        "dtype": ("float32", "float64"),
        "integrator": ("fixed", "adaptive"),
        "time_metric": ("integration_steps", "ode_time"),
        "stop_mode": ("fraction", "budget"),
    }
    converters = {
        "instance_ids": _indices,
        "zoom_steps": _indices,
        "spin_count": _count,
        "memory_count": _count,
        "output_root": Path,
        "branch_label": str,
        "run_name": str,
    }
    for field in fields(defaults):
        name = field.name
        if name in ("generate_plots", "show_progress", "save_couplings", "ground_state_occupancy"):
            flag = {
                "ground_state_occupancy": "ground-state-occupancy",
                "generate_plots": "plots",
                "show_progress": "progress",
                "save_couplings": "save-couplings",
            }[name]
            parser.add_argument(f"--{flag}", dest=name, action=argparse.BooleanOptionalAction)
        else:
            parser.add_argument(
                f"--{name.replace('_', '-')}",
                choices=choices.get(name),
                type=converters.get(name, type(field.default)),
            )
    args = vars(parser.parse_args(argv))
    dry_run = args.pop("dry_run")
    return replace(defaults, **{k: v for k, v in args.items() if v is not None}), dry_run
