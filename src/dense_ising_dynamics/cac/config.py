"""CAC study/scaling settings with the existing ladder and CLI conventions."""

import argparse
import itertools
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import torch

from .._workflow import derived_seed
from ..dynamics._model import _integer, _seed
from ..dynamics._recording import _axis_indices
from ..instances import _resolve_density, _validate_inputs
from ..scaling.config import Ladder, _csv_numbers, _integers, _resolve_sizes
from .model import CAC, PARAMETERS, SWEEP_PARAMETERS
from .recording import Recording
from .search import finite


@dataclass(frozen=True)
class CommonConfig:
    ensemble: str = "wpe"
    alpha: float = 1.0
    batch_size: int = 100
    dtype: str = "float64"
    device: str = "auto"
    instance_seed: int = 0
    initialization_seed: int = 1
    pump: float | tuple[float, ...] | Ladder = 0.2
    coupling_gain: float | tuple[float, ...] | Ladder = 0.7
    target_squared_amplitude: float | tuple[float, ...] | Ladder = 0.2
    control_rate: float | tuple[float, ...] | Ladder = 0.05
    dt: float = 0.05
    initialization_std: float = 1e-4
    restart_interval: int | None | tuple[int, ...] | Ladder = 1000
    time_metric: str = "ode_time"
    stop_check_interval: int = 10
    energy_tolerance: float = 1e-7
    generate_plots: bool = True
    show_progress: bool = True
    progress_interval_seconds: float = 0.1
    output_root: Path | None = None
    branch_label: str | None = None
    run_name: str | None = None

    @property
    def integrator(self):
        return (
            f"CAC forward Euler dt={self.dt:g}; restart={self.restart_interval}; ODE time=dt*steps; "
            "coupling_gain=g; feedback=g/(J_rms*sqrt(N))"
        )


@dataclass(frozen=True)
class ScalingConfig(CommonConfig):
    retirement_interval: int | None = 100
    sizes: tuple[int, ...] | Ladder = field(default_factory=lambda: Ladder(25, 1600, 16, "log"))
    budgets: int | tuple[int, ...] | Ladder = 200_000_000
    evaluation_mode: str = "pooled_any_member"
    band_half_width: float = 0.0


@dataclass(frozen=True)
class StudyConfig(CommonConfig):
    num_nodes: int = 100
    num_steps: int = 3000
    stop_mode: str = "budget"
    stop_fraction: float = 1.0
    recording_interval: int = 1
    sample_count: int = 1
    instance_ids: tuple[int, ...] | None = None
    spin_count: int | str = 50
    control_count: int | str = 50
    recording_seed: int = 2
    zoom_fraction: float = 0.1
    zoom_steps: tuple[int, int] | None = None


@dataclass(frozen=True)
class ResolvedConfig:
    sizes: tuple[int, ...]
    budgets: tuple[int, ...]
    device: torch.device
    dtype: torch.dtype
    parameter_values: dict
    configurations: tuple[dict, ...]
    active_parameters: tuple[str, ...]
    spacing: dict
    model: CAC
    seeds: dict
    recording: Recording | None
    instance_ids: tuple[int, ...]


def resolve(config):
    retirement_interval = getattr(config, "retirement_interval", None)
    if retirement_interval is not None:
        _integer("retirement_interval", retirement_interval, 1)
    if not isinstance(config, (StudyConfig, ScalingConfig)):
        raise TypeError("Use CAC StudyConfig or ScalingConfig.")
    study = isinstance(config, StudyConfig)
    if config.ensemble not in ("wpe", "gaussian_sk") or config.dtype not in ("float32", "float64"):
        raise ValueError("Unknown ensemble or dtype.")
    dtype = getattr(torch, config.dtype)
    selected = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if config.device == "auto"
        else config.device
    )
    device = _validate_inputs(2, config.batch_size, selected, dtype, config.instance_seed)
    _seed(config.initialization_seed)
    finite("dt", config.dt, positive=True)
    finite("initialization_std", config.initialization_std, positive=True)
    finite(
        "rounded initialization_std",
        float(torch.tensor(config.initialization_std, dtype=dtype)),
        positive=True,
    )
    rounded_dt = float(torch.tensor(config.dt, dtype=dtype, device="cpu"))
    finite("rounded dt", rounded_dt, positive=True)
    _integer("stop_check_interval", config.stop_check_interval, 1)
    finite("progress_interval_seconds", config.progress_interval_seconds, positive=True)
    for name in ("generate_plots", "show_progress"):
        if not isinstance(getattr(config, name), bool):
            raise TypeError(f"{name} must be boolean.")
    if config.time_metric not in ("integration_steps", "ode_time"):
        raise ValueError("Unknown time_metric.")
    if config.ensemble == "wpe":
        finite("energy_tolerance", config.energy_tolerance, positive=True)
    if study:
        if config.ensemble == "wpe":
            finite("stop_fraction", config.stop_fraction, positive=True)
            if config.stop_fraction > 1:
                raise ValueError("stop_fraction must be at most one.")
        _integer("num_nodes", config.num_nodes, 2)
        _integer("num_steps", config.num_steps, 0)
        sizes, budgets = (config.num_nodes,), (config.num_steps,)
        if config.ensemble == "wpe":
            _resolve_density(config.num_nodes, config.alpha, None)
        if config.stop_mode not in ("fraction", "budget"):
            raise ValueError("Unknown stop_mode.")
    else:
        sizes = _resolve_sizes(config)
        spec = config.budgets
        budgets = (
            _integers(spec.values(count=len(sizes)), "budgets", 0, round_values=True)
            if isinstance(spec, Ladder)
            else _integers(spec, "budgets", 0)
            if isinstance(spec, (list, tuple))
            else (spec,) * len(sizes)
        )
        if config.evaluation_mode not in ("pooled_any_member", "best_single_config"):
            raise ValueError("Unknown evaluation_mode.")
        finite("band_half_width", config.band_half_width)
        if not 0 <= config.band_half_width <= 0.5:
            raise ValueError("band_half_width must be in [0,0.5].")
    if len(budgets) != len(sizes):
        raise ValueError("Provide one budget per resolved size.")
    for budget in budgets:
        _integer("budget", budget, 0)
        if budget > 2**53 - 1:
            raise ValueError("Budget exceeds exact event index representation.")
        finite("accumulated time", budget * config.dt)
    values, spacing = {}, {}
    for name in SWEEP_PARAMETERS:
        spec = getattr(config, name)
        if study and isinstance(spec, (list, tuple, Ladder)):
            raise ValueError("Studies require scalar equation parameters and restart interval.")
        if name == "restart_interval":
            if spec is None:
                axis = (None,)
            elif isinstance(spec, Ladder):
                axis = _integers(spec.values(), name, 1, round_values=True)
            elif isinstance(spec, (list, tuple)):
                axis = _integers(spec, name, 1)
            else:
                _integer(name, spec, 1)
                axis = (spec,)
            if any(v is not None and v > 2**53 - 1 for v in axis):
                raise ValueError("Restart interval exceeds exact event indexing.")
        else:
            axis = (
                spec.values()
                if isinstance(spec, Ladder)
                else (spec if isinstance(spec, (list, tuple)) else (spec,))
            )
            for value in axis:
                finite(name, value, positive=name != "pump")
            if torch.tensor(axis, dtype=dtype, device="cpu").unique().numel() != len(axis):
                raise ValueError(f"{name} contains precision-collapsed values.")
            axis = tuple(float(x) for x in axis)
        if not axis or len(set(axis)) != len(axis):
            raise ValueError(f"{name} must contain distinct values.")
        values[name] = tuple(axis)
        spacing[name] = spec.spacing if isinstance(spec, Ladder) else "linear"
    active = tuple(name for name in SWEEP_PARAMETERS if len(values[name]) > 1)
    if len(active) > 2:
        raise ValueError("Sweep at most two CAC settings, including restart_interval.")
    rows = tuple(
        dict(zip(SWEEP_PARAMETERS, row, strict=True)) for row in itertools.product(*values.values())
    )
    model = CAC(**{name: tuple(row[name] for row in rows) for name in PARAMETERS})
    model.parameters(torch.zeros((), dtype=dtype, device=device))
    if max(budgets) * len(rows) * config.batch_size > 2**63 - 1:
        raise ValueError("Work counters exceed int64.")
    seeds = {
        n: {
            purpose: derived_seed(base, config.ensemble, n, purpose)
            for purpose, base in (
                ("instance", config.instance_seed),
                ("initialization", config.initialization_seed),
            )
        }
        for n in sizes
    }
    recording, ids = None, ()
    if study:
        _seed(config.recording_seed)
        _integer("recording_interval", config.recording_interval, 1)
        _integer("sample_count", config.sample_count, 0)
        for name in ("spin_count", "control_count"):
            value = getattr(config, name)
            if value != "all":
                _integer(name, value, 0)
                if value > config.num_nodes:
                    raise ValueError(f"{name} exceeds the node count.")
        finite("zoom_fraction", config.zoom_fraction, positive=True)
        if config.zoom_fraction > 1:
            raise ValueError("zoom_fraction must be at most one.")
        if config.zoom_steps is not None:
            if len(config.zoom_steps) != 2:
                raise ValueError("zoom_steps requires start,end.")
            for x in config.zoom_steps:
                _integer("zoom step", x, 0)
            if config.zoom_steps[0] >= config.zoom_steps[1]:
                raise ValueError("zoom start must precede end.")
        s = seeds[config.num_nodes]
        for purpose in ("study_instances", "study_variables"):
            s[purpose] = derived_seed(
                config.recording_seed, config.ensemble, config.num_nodes, purpose
            )
        if config.instance_ids is None:
            if config.sample_count > config.batch_size:
                raise ValueError("sample_count exceeds batch size.")
            rng = torch.Generator(device="cpu").manual_seed(s["study_instances"])
            ids = tuple(
                sorted(
                    torch.randperm(config.batch_size, generator=rng, device="cpu")[
                        : config.sample_count
                    ].tolist()
                )
            )
        else:
            ids = tuple(
                _axis_indices(config.instance_ids, config.batch_size, "instance_ids").tolist()
            )
        if ids:
            recording = Recording(
                config.recording_interval,
                ids,
                config.spin_count,
                config.control_count,
                s["study_variables"],
            )
    return ResolvedConfig(
        sizes, budgets, device, dtype, values, rows, active, spacing, model, seeds, recording, ids
    )


def _count(text):
    return "all" if text == "all" else int(text)


def _restart(text):
    return None if text.lower() == "none" else int(text)


def _restart_axis(text):
    return None if text.lower() == "none" else _csv_numbers(text, int)


def parse_args(defaults, argv=None):
    study = isinstance(defaults, StudyConfig)
    parser = argparse.ArgumentParser(
        description="Study CAC trajectories." if study else "Scale CAC with restarts."
    )
    gain_help = "Scaled prefactor g in feedback g/(J_rms*sqrt(N)); J_rms=off-diagonal RMS(J)."
    parser.add_argument("--dry-run", action="store_true")
    choices = {
        "ensemble": ("wpe", "gaussian_sk"),
        "dtype": ("float32", "float64"),
        "time_metric": ("integration_steps", "ode_time"),
        "evaluation_mode": ("pooled_any_member", "best_single_config"),
        "stop_mode": ("fraction", "budget"),
    }
    converters = {
        "instance_ids": lambda x: _csv_numbers(x, int),
        "zoom_steps": lambda x: _csv_numbers(x, int),
        "spin_count": _count,
        "control_count": _count,
        "restart_interval": _restart,
        "retirement_interval": _restart,
        "output_root": Path,
        "branch_label": str,
        "run_name": str,
    }
    skip = set() if study else {"sizes", "budgets", *SWEEP_PARAMETERS}
    for f in fields(defaults):
        if f.name in skip:
            continue
        flag = f.name.replace("_", "-")
        if f.name in ("generate_plots", "show_progress"):
            parser.add_argument(
                "--plots" if f.name == "generate_plots" else "--progress",
                dest=f.name,
                action=argparse.BooleanOptionalAction,
            )
        else:
            parser.add_argument(
                f"--{flag}",
                choices=choices.get(f.name),
                type=converters.get(f.name, type(f.default)),
                default=argparse.SUPPRESS,
                help=gain_help if f.name == "coupling_gain" else None,
            )
    prefixes = () if study else ("size", "budget", *SWEEP_PARAMETERS)
    if not study:
        parser.add_argument("--sizes", type=lambda x: _csv_numbers(x, int))
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--num-steps", type=int)
        group.add_argument("--budgets", type=lambda x: _csv_numbers(x, int))
    for prefix in prefixes:
        flag = prefix.replace("_", "-")
        if prefix in SWEEP_PARAMETERS:
            parser.add_argument(
                f"--{flag}",
                type=_restart_axis
                if prefix == "restart_interval"
                else lambda x: _csv_numbers(x, float),
                default=argparse.SUPPRESS,
                help=gain_help if prefix == "coupling_gain" else None,
            )
        for suffix in ("min", "max"):
            parser.add_argument(
                f"--{flag}-{suffix}",
                type=int if prefix in ("size", "budget", "restart_interval") else float,
                help=f"{suffix.capitalize()} scaled prefactor g."
                if prefix == "coupling_gain"
                else None,
            )
        if prefix != "budget":
            parser.add_argument(f"--{flag}-count", type=int)
        parser.add_argument(f"--{flag}-spacing", choices=("linear", "log"))
    args = vars(parser.parse_args(argv))
    updates = {
        f.name: args[f.name]
        for f in fields(defaults)
        if f.name in args and args[f.name] is not None
    }
    for name in ("restart_interval", "retirement_interval"):
        if name in args:
            updates[name] = args[name]
    for prefix in prefixes:
        name = "sizes" if prefix == "size" else "budgets" if prefix == "budget" else prefix
        spec = {
            key: args[f"{prefix}_{suffix}"]
            for key, suffix in (
                ("minimum", "min"),
                ("maximum", "max"),
                ("count", "count"),
                ("spacing", "spacing"),
            )
            if args.get(f"{prefix}_{suffix}") is not None
        }
        explicit = args.get(name)
        if prefix == "budget" and args.get("num_steps") is not None:
            explicit = args["num_steps"]
            updates[name] = explicit
        if spec and (explicit is not None or (prefix == "restart_interval" and name in args)):
            parser.error(f"Do not mix explicit {prefix} values and ladder flags.")
        if spec:
            base = getattr(defaults, name)
            if isinstance(base, Ladder):
                updates[name] = replace(base, **spec)
            else:
                if not {"minimum", "maximum"}.issubset(spec) or (
                    prefix != "budget" and "count" not in spec
                ):
                    parser.error(
                        f"A new {prefix} ladder requires min/max and a count (except budgets)."
                    )
                updates[name] = Ladder(**spec)
    return replace(defaults, **updates), args["dry_run"]
