"""Editable settings and CLI for a single-size CAC tuning study."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path

import torch

from .._workflow import derived_seed
from ..dynamics._model import _integer, _seed
from ..instances import _resolve_density, _validate_inputs
from .model import CAC, PARAMETERS
from .search import finite

TUNING_PARAMETERS = (*PARAMETERS, "restart_interval")


@dataclass(frozen=True)
class SearchSpec:
    low: float
    high: float
    scale: str = "linear"


@dataclass(frozen=True)
class CategoricalSearchSpec:
    choices: tuple[int | None, ...]


@dataclass(frozen=True)
class TuningConfig:
    ensemble: str = "wpe"
    num_nodes: int = 100
    alpha: float = 1.0
    batch_size: int = 100
    validation_batch_size: int = 100
    num_steps: int = 5000
    dt: float = 0.05
    initialization_std: float = 1e-4
    energy_tolerance: float = 1e-7
    retirement_interval: int | None = 100
    stop_check_interval: int = 10
    dtype: str = "float64"
    device: str = "auto"
    instance_seed: int = 0
    initialization_seed: int = 1
    validation_instance_seed: int = 2
    validation_initialization_seed: int = 3
    sampler_seed: int = 4
    configs_per_batch: int = 16
    n_batches: int = 100
    n_startup_trials: int = 64
    validation_top_k: int = 8
    pump_search: SearchSpec = SearchSpec(-2.0, 2.0)
    coupling_gain_search: SearchSpec = SearchSpec(0.1, 4.0, "log")
    target_squared_amplitude_search: SearchSpec = SearchSpec(0.05, 4.0, "log")
    control_rate_search: SearchSpec = SearchSpec(0.001, 1.0, "log")
    restart_interval_search: CategoricalSearchSpec = CategoricalSearchSpec(
        choices=(100, 250, 500, 1000, 2000)
    )
    # Initial candidate only; search specifications determine what is fixed or tuned.
    pump: float = 0.2
    coupling_gain: float = 0.7
    target_squared_amplitude: float = 0.2
    control_rate: float = 0.05
    restart_interval: int | None = 1000
    initial_preset: bool = True
    generate_plots: bool = True
    show_progress: bool = True
    output_root: Path | None = None
    branch_label: str | None = None
    run_name: str | None = None


@dataclass(frozen=True)
class ResolvedTuning:
    device: torch.device
    dtype: torch.dtype
    seeds: dict


def resolve(config):
    if config.retirement_interval is not None:
        _integer("retirement_interval", config.retirement_interval, 1)
    if config.ensemble not in ("wpe", "gaussian_sk"):
        raise ValueError("Unknown ensemble.")
    if config.dtype not in ("float32", "float64"):
        raise ValueError("Unknown dtype.")
    dtype = getattr(torch, config.dtype)
    selected = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if config.device == "auto"
        else config.device
    )
    device = _validate_inputs(
        config.num_nodes, config.batch_size, selected, dtype, config.instance_seed
    )
    if config.ensemble == "wpe":
        _resolve_density(config.num_nodes, config.alpha, None)
        finite("energy_tolerance", config.energy_tolerance, positive=True)
    for name in (
        "validation_batch_size",
        "configs_per_batch",
        "n_batches",
        "validation_top_k",
        "stop_check_interval",
    ):
        _integer(name, getattr(config, name), 1)
    _integer("num_steps", config.num_steps, 0)
    _integer("n_startup_trials", config.n_startup_trials, 0)
    if config.restart_interval is not None:
        _integer("restart_interval", config.restart_interval, 1)
    if not isinstance(config.restart_interval_search, CategoricalSearchSpec):
        raise TypeError("restart_interval_search must be a CategoricalSearchSpec.")
    choices = config.restart_interval_search.choices
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)) or not choices:
        raise ValueError("Restart choices must be a nonempty sequence of integers or None.")
    for interval in choices:
        if interval is not None:
            _integer("restart_interval choice", interval, 1)
            if interval > 2**53 - 1:
                raise ValueError("Restart interval exceeds exact event indexing.")
    if len(set(choices)) != len(choices):
        raise ValueError("Restart choices must be distinct.")
    if config.initial_preset and config.restart_interval not in choices:
        raise ValueError("Initial restart_interval must belong to restart_interval_search.choices.")
    finite("initialization_std", config.initialization_std, positive=True)
    finite(
        "rounded initialization_std",
        float(torch.tensor(config.initialization_std, dtype=dtype)),
        positive=True,
    )
    finite("dt", config.dt, positive=True)
    finite("rounded dt", float(torch.tensor(config.dt, dtype=dtype)), positive=True)
    finite("accumulated time", config.num_steps * config.dt)
    if config.num_steps > 2**53 - 1:
        raise ValueError("Budget exceeds exact float64 step representation.")
    if (
        config.configs_per_batch
        * max(config.batch_size, config.validation_batch_size)
        * config.num_steps
        > 2**63 - 1
    ):
        raise ValueError("Work counters exceed int64.")
    for name in ("initial_preset", "generate_plots", "show_progress"):
        if not isinstance(getattr(config, name), bool):
            raise TypeError(f"{name} must be boolean.")
    for name in (
        "instance_seed",
        "initialization_seed",
        "validation_instance_seed",
        "validation_initialization_seed",
        "sampler_seed",
    ):
        _seed(getattr(config, name))
    if not 0 <= config.sampler_seed < 2**32:
        raise ValueError("sampler_seed must be in [0, 2**32).")
    if config.instance_seed == config.validation_instance_seed:
        raise ValueError("Training and validation instance seeds must differ.")
    if config.initialization_seed == config.validation_initialization_seed:
        raise ValueError("Training and validation initialization seeds must differ.")
    for name in PARAMETERS:
        spec = getattr(config, f"{name}_search")
        if not isinstance(spec, SearchSpec) or spec.scale not in ("linear", "log"):
            raise ValueError(f"Invalid search specification for {name}.")
        finite(f"{name} low", spec.low)
        finite(f"{name} high", spec.high)
        if spec.low > spec.high or (spec.scale == "log" and spec.low <= 0):
            raise ValueError(f"Invalid search bounds for {name}.")
        for endpoint in (spec.low, spec.high):
            CAC(**{name: endpoint}).parameters(torch.empty((), dtype=dtype, device=device))
        finite(name, getattr(config, name))
        if config.initial_preset and not spec.low <= getattr(config, name) <= spec.high:
            raise ValueError(f"Initial {name} must lie inside its search range.")
    seeds = {
        split: {
            purpose: derived_seed(
                getattr(config, prefix + field), config.ensemble, config.num_nodes, purpose
            )
            for purpose, field in (
                ("instance", "instance_seed"),
                ("initialization", "initialization_seed"),
            )
        }
        for split, prefix in (("train", ""), ("validation", "validation_"))
    }
    return ResolvedTuning(device, dtype, seeds)


def _restart(value):
    return None if value.lower() == "none" else int(value)


def parse_args(base, argv=None):
    parser = argparse.ArgumentParser(description="Tune CAC with batched Optuna TPE.")
    parser.add_argument("--dry-run", action="store_true")
    integers = {
        "num_nodes",
        "batch_size",
        "validation_batch_size",
        "num_steps",
        "stop_check_interval",
        "instance_seed",
        "initialization_seed",
        "validation_instance_seed",
        "validation_initialization_seed",
        "sampler_seed",
        "configs_per_batch",
        "n_batches",
        "n_startup_trials",
        "validation_top_k",
    }
    booleans = {
        "initial_preset": "initial-preset",
        "generate_plots": "plots",
        "show_progress": "progress",
    }
    choices = {"ensemble": ("wpe", "gaussian_sk"), "dtype": ("float32", "float64")}
    floats = {*PARAMETERS, "alpha", "dt", "initialization_std", "energy_tolerance"}
    for field in fields(base):
        name = field.name
        flag = "--" + name.replace("_", "-")
        if name == "restart_interval_search":
            parser.add_argument(
                "--restart-interval-choices",
                dest=name,
                type=_restart,
                nargs="+",
                default=argparse.SUPPRESS,
            )
        elif name.endswith("_search"):
            parameter = name.removesuffix("_search").replace("_", "-")
            for bound in ("low", "high"):
                parser.add_argument(f"--{parameter}-{bound}", type=float)
            parser.add_argument(f"--{parameter}-scale", choices=("linear", "log"))
        elif name in booleans:
            group = parser.add_mutually_exclusive_group()
            group.add_argument("--" + booleans[name], dest=name, action="store_true")
            group.add_argument("--no-" + booleans[name], dest=name, action="store_false")
            parser.set_defaults(**{name: None})
        else:
            kind = int if name in integers else float if name in floats else str
            if name in ("restart_interval", "retirement_interval"):
                kind = _restart
            elif name == "output_root":
                kind = Path
            parser.add_argument(
                flag, type=kind, choices=choices.get(name), default=argparse.SUPPRESS
            )
    args = vars(parser.parse_args(argv))
    dry = args.pop("dry_run")
    updates = {}
    for field in fields(base):
        name = field.name
        if name == "restart_interval_search":
            if name in args:
                updates[name] = CategoricalSearchSpec(choices=tuple(args[name]))
        elif name.endswith("_search"):
            parameter = name.removesuffix("_search")
            changes = {
                part: args[f"{parameter}_{part}"]
                for part in ("low", "high", "scale")
                if args.get(f"{parameter}_{part}") is not None
            }
            updates[name] = replace(getattr(base, name), **changes)
        elif name in args and (
            args[name] is not None or name in ("restart_interval", "retirement_interval")
        ):
            updates[name] = args[name]
    return replace(base, **updates), dry
