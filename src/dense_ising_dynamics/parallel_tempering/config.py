"""Editable PT workflow settings and scalar/list/ladder resolution."""

import argparse
import math
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import torch

from .._workflow import derived_seed
from ..dynamics._model import _integer, _seed
from ..instances import _resolve_density, _validate_inputs
from ..scaling.config import Ladder, _csv_numbers, _integers, _optional_int, _resolve_sizes
from .core import _finite, temperature_ladder
from .diagnostics import Recording


@dataclass(frozen=True)
class CommonConfig:
    ensemble: str = "wpe"
    alpha: float = 1.0
    batch_size: int = 100
    dtype: str = "float32"
    device: str = "auto"
    instance_seed: int = 0
    pt_seed: int = 1
    num_replicas: int = 32
    temperature_min: float = 0.1
    temperature_max: float = 2.0
    spacing: str = "geometric"
    ladder_mode: str = "fixed"
    calibration_batch_size: int = 100
    calibration_rounds: int = 1
    calibration_steps: int = 5000
    calibration_selection: str = "latest_proposal"
    calibration_burn_in_fraction: float = 0.1
    calibration_seed: int = 2
    swap_interval: int = 1
    spin_order: str = "fixed"
    energy_tolerance: float = 1e-7
    stop_check_interval: int = 10
    generate_plots: bool = True
    show_progress: bool = True
    progress_interval_seconds: float = 0.1
    output_root: Path | None = None
    branch_label: str | None = None
    run_name: str | None = None


@dataclass(frozen=True)
class StudyConfig(CommonConfig):
    num_nodes: int = 100
    num_steps: int = 20_000
    stop_mode: str = "budget"
    stop_fraction: float = 0.5
    burn_in_fraction: float = 0.1
    recording_interval: int = 1
    sample_count: int = 1
    instance_ids: tuple[int, ...] | None = None
    recording_seed: int = 2
    calibration_sample_count: int = 1
    calibration_recording_interval: int = 1


@dataclass(frozen=True)
class ScalingConfig(CommonConfig):
    retirement_interval: int | None = 100
    sizes: int | tuple[int, ...] | Ladder = field(
        default_factory=lambda: Ladder(25, 1600, 16, "log")
    )
    budgets: int | tuple[int, ...] | Ladder = 20_000
    band_half_width: float = 0.0


@dataclass(frozen=True)
class Resolved:
    sizes: tuple[int, ...]
    budgets: tuple[int, ...]
    device: torch.device
    dtype: torch.dtype
    temperatures: torch.Tensor
    seeds: dict[int, dict]
    recording: Recording | None
    calibration_recording: Recording | None


def resolve(config):
    retirement_interval = getattr(config, "retirement_interval", None)
    if retirement_interval is not None:
        _integer("retirement_interval", retirement_interval, 1)
    if config.ensemble not in ("wpe", "gaussian_sk"):
        raise ValueError("ensemble must be wpe or gaussian_sk.")
    if config.dtype not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64.")
    dtype = getattr(torch, config.dtype)
    selected = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if config.device == "auto"
        else config.device
    )
    device = _validate_inputs(2, config.batch_size, selected, dtype, config.instance_seed)
    _seed(config.pt_seed)
    for name in ("swap_interval", "stop_check_interval"):
        _integer(name, getattr(config, name), 1)
    for name in ("energy_tolerance", "progress_interval_seconds"):
        _finite(name, getattr(config, name))
        if getattr(config, name) <= 0:
            raise ValueError(f"{name} must be positive.")
    for name in ("generate_plots", "show_progress"):
        if not isinstance(getattr(config, name), bool):
            raise TypeError(f"{name} must be boolean.")
    if config.spin_order not in ("fixed", "random"):
        raise ValueError("spin_order must be fixed or random.")
    if config.ladder_mode not in ("fixed", "adaptive"):
        raise ValueError("ladder_mode must be fixed or adaptive.")
    if config.calibration_selection not in ("latest_proposal", "best_measured"):
        raise ValueError("calibration_selection must be latest_proposal or best_measured.")
    for name in ("calibration_batch_size", "calibration_rounds", "calibration_steps"):
        _integer(name, getattr(config, name), 1)
    _seed(config.calibration_seed)
    _finite("calibration_burn_in_fraction", config.calibration_burn_in_fraction)
    if not 0 <= config.calibration_burn_in_fraction < 1:
        raise ValueError("calibration_burn_in_fraction must be in [0,1).")
    # Keep preview resolution on CPU, without allocating a coupling batch.
    temperatures = temperature_ladder(
        config.num_replicas, config.temperature_min, config.temperature_max, config.spacing
    )
    inverse = temperatures.reciprocal().to(dtype)
    if not torch.isfinite(inverse).all() or not (inverse > 0).all():
        raise ValueError("Inverse temperatures are not representable in the working dtype.")
    recording = None
    if isinstance(config, ScalingConfig):
        spec = replace(config, sizes=(config.sizes,)) if isinstance(config.sizes, int) else config
        sizes = _resolve_sizes(spec)
        if isinstance(config.budgets, Ladder):
            budgets = _integers(
                config.budgets.values(count=len(sizes)), "budgets", 0, round_values=True
            )
        elif isinstance(config.budgets, (tuple, list)):
            budgets = _integers(config.budgets, "budgets", 0)
        else:
            _integer("budgets", config.budgets, 0)
            budgets = (config.budgets,) * len(sizes)
        if len(budgets) != len(sizes):
            raise ValueError("Provide one budget per resolved size.")
        _finite("band_half_width", config.band_half_width)
        if not 0 <= config.band_half_width <= 0.5:
            raise ValueError("band_half_width must be in [0,0.5].")
    else:
        _integer("num_nodes", config.num_nodes, 2)
        _integer("num_steps", config.num_steps, 0)
        sizes, budgets = (config.num_nodes,), (config.num_steps,)
        if config.ensemble == "wpe":
            _resolve_density(config.num_nodes, config.alpha, None)
        if config.stop_mode not in ("fraction", "budget"):
            raise ValueError("stop_mode must be fraction or budget.")
        _finite("stop_fraction", config.stop_fraction)
        _finite("burn_in_fraction", config.burn_in_fraction)
        if not 0 < config.stop_fraction <= 1 or not 0 <= config.burn_in_fraction < 1:
            raise ValueError("Require stop_fraction in (0,1] and burn_in_fraction in [0,1).")
        _seed(config.recording_seed)
        _integer("sample_count", config.sample_count, 0)
        if config.instance_ids is None:
            if config.sample_count > config.batch_size:
                raise ValueError("sample_count exceeds the batch size.")
            seed = derived_seed(
                config.recording_seed, config.ensemble, config.num_nodes, "study_instances"
            )
            generator = torch.Generator(device="cpu").manual_seed(seed)
            ids = tuple(
                sorted(
                    torch.randperm(config.batch_size, generator=generator, device="cpu")[
                        : config.sample_count
                    ].tolist()
                )
            )
        else:
            ids = tuple(config.instance_ids)
        recording = Recording(
            config.recording_interval, ids, math.floor(config.burn_in_fraction * config.num_steps)
        )
        recording.validate(config.batch_size, config.num_steps)
    for n, budget in zip(sizes, budgets, strict=True):
        if budget > 2**53 - 1 or config.batch_size * n * config.num_replicas * budget > 2**63 - 1:
            raise ValueError("Budget exceeds representable event indices or work counters.")
        if config.ladder_mode == "adaptive" and (
            config.calibration_steps > 2**53 - 1
            or config.calibration_batch_size
            * n
            * config.num_replicas
            * config.calibration_steps
            * config.calibration_rounds
            > 2**63 - 1
        ):
            raise ValueError("Calibration budget exceeds representable indices or work counters.")
    seeds = {
        n: {
            "instance": derived_seed(config.instance_seed, config.ensemble, n, "instance"),
            "pt": derived_seed(config.pt_seed, config.ensemble, n, "pt"),
        }
        for n in sizes
    }
    if isinstance(config, StudyConfig):
        seeds[sizes[0]]["recording"] = derived_seed(
            config.recording_seed, config.ensemble, sizes[0], "study_instances"
        )
    calibration_recording = None
    if config.ladder_mode == "adaptive":
        for n in sizes:
            seeds[n].update(
                calibration_instance=derived_seed(
                    config.calibration_seed, config.ensemble, n, "calibration_instance"
                ),
                calibration_pt=[
                    derived_seed(config.calibration_seed, config.ensemble, n, f"calibration_pt_{i}")
                    for i in range(config.calibration_rounds)
                ],
            )
        ids, interval = (), 1
        study = isinstance(config, StudyConfig)
        if study:
            _integer("calibration_sample_count", config.calibration_sample_count, 0)
            if config.calibration_sample_count > config.calibration_batch_size:
                raise ValueError("calibration_sample_count exceeds the calibration batch size.")
            sample_seed = derived_seed(
                config.calibration_seed, config.ensemble, sizes[0], "calibration_recording"
            )
            seeds[sizes[0]]["calibration_recording"] = sample_seed
            generator = torch.Generator(device="cpu").manual_seed(sample_seed)
            ids = tuple(
                sorted(
                    torch.randperm(
                        config.calibration_batch_size, generator=generator, device="cpu"
                    )[: config.calibration_sample_count].tolist()
                )
            )
            interval = config.calibration_recording_interval
        calibration_recording = Recording(
            interval,
            ids,
            math.floor(config.calibration_burn_in_fraction * config.calibration_steps),
            store_history=study,
        )
        calibration_recording.validate(config.calibration_batch_size, config.calibration_steps)
    return Resolved(
        sizes, budgets, device, dtype, temperatures, seeds, recording, calibration_recording
    )


def parse_args(defaults, argv=None):
    parser = argparse.ArgumentParser(
        description="Fixed or calibrated-ladder dense parallel tempering."
    )
    parser.add_argument("--dry-run", action="store_true")
    choices = {
        "ensemble": ("wpe", "gaussian_sk"),
        "dtype": ("float32", "float64"),
        "spacing": ("geometric", "linear_temperature", "linear_beta"),
        "ladder_mode": ("fixed", "adaptive"),
        "calibration_selection": ("latest_proposal", "best_measured"),
        "spin_order": ("fixed", "random"),
        "stop_mode": ("fraction", "budget"),
    }
    for setting in fields(defaults):
        name = setting.name
        if name == "retirement_interval":
            parser.add_argument(
                "--retirement-interval", type=_optional_int, default=argparse.SUPPRESS
            )
            continue
        if name in ("sizes", "budgets"):
            continue
        if name in ("show_progress", "generate_plots"):
            flag = "progress" if name == "show_progress" else "plots"
            parser.add_argument(f"--{flag}", dest=name, action=argparse.BooleanOptionalAction)
            continue
        converter = {
            "output_root": Path,
            "branch_label": str,
            "run_name": str,
            "instance_ids": lambda s: _csv_numbers(s, int),
        }.get(name, type(setting.default))
        parser.add_argument(
            f"--{name.replace('_', '-')}", type=converter, choices=choices.get(name)
        )
    if isinstance(defaults, ScalingConfig):
        parser.add_argument("--sizes", type=lambda s: _csv_numbers(s, int))
        budget_group = parser.add_mutually_exclusive_group()
        budget_group.add_argument("--num-steps", type=int, help="Common budget in PT steps.")
        budget_group.add_argument("--budgets", type=lambda s: _csv_numbers(s, int))
        for prefix in ("size", "budget"):
            for suffix in ("min", "max", "count"):
                parser.add_argument(f"--{prefix}-{suffix}", type=int)
            parser.add_argument(f"--{prefix}-spacing", choices=("linear", "log"))
    args = vars(parser.parse_args(argv))
    dry_run = args.pop("dry_run")
    updates = {f.name: args[f.name] for f in fields(defaults) if args.get(f.name) is not None}
    if "retirement_interval" in args:
        updates["retirement_interval"] = args["retirement_interval"]
    if isinstance(defaults, ScalingConfig):
        if args["budgets"] is not None and len(args["budgets"]) == 1:
            updates["budgets"] = args["budgets"][0]
        if args["num_steps"] is not None:
            updates["budgets"] = args["num_steps"]
        for prefix, name in (("size", "sizes"), ("budget", "budgets")):
            ladder = {
                key: args[f"{prefix}_{flag}"]
                for key, flag in (
                    ("minimum", "min"),
                    ("maximum", "max"),
                    ("count", "count"),
                    ("spacing", "spacing"),
                )
                if args[f"{prefix}_{flag}"] is not None
            }
            if not ladder:
                continue
            if name in updates:
                parser.error(f"Do not mix explicit {prefix} values with ladder flags.")
            base = getattr(defaults, name)
            if isinstance(base, Ladder):
                updates[name] = replace(base, **ladder)
            else:
                required = {"minimum", "maximum"} | ({"count"} if prefix == "size" else set())
                if not required.issubset(ladder):
                    parser.error(
                        f"New {prefix} ladder requires min/max"
                        + (" and count." if prefix == "size" else ".")
                    )
                updates[name] = Ladder(**ladder)
    return replace(defaults, **updates), dry_run
