"""Readable scaling configuration, range resolution, and command-line overrides."""

import argparse
import itertools
import math
from dataclasses import dataclass, field, replace
from fractions import Fraction
from numbers import Real
from pathlib import Path

import torch

from .._workflow import derived_seed
from ..dynamics import AdaptiveEuler, BaselineSpinMemory, ForwardEuler
from ..dynamics._model import PARAMETERS, _integer, _seed
from ..instances import _resolve_density, _validate_inputs


@dataclass(frozen=True)
class Ladder:
    """Inclusive endpoints; count=None uses the resolved size count for budgets."""

    minimum: float
    maximum: float
    count: int | None = None
    spacing: str = "linear"

    def values(self, *, count=None):
        count = self.count if self.count is not None else count
        _integer("ladder count", count, 1)
        for x in (self.minimum, self.maximum):
            if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
                raise ValueError("Ladder endpoints must be finite real numbers.")
        if self.minimum > self.maximum or self.spacing not in ("linear", "log"):
            raise ValueError("Ladders require minimum <= maximum and linear/log spacing.")
        if self.spacing == "log" and self.minimum <= 0:
            raise ValueError("Logarithmic ladders require strictly positive endpoints.")
        if count == 1:
            if self.minimum != self.maximum:
                raise ValueError(
                    "A one-value ladder needs equal endpoints; use a scalar otherwise."
                )
            return (float(self.minimum),)
        lo, hi = self.minimum, self.maximum
        if self.spacing == "log":
            lo, hi = math.log(lo), math.log(hi)
        values = [lo + (hi - lo) * i / (count - 1) for i in range(count)]
        if self.spacing == "log":
            values = [math.exp(x) for x in values]
        values[0], values[-1] = float(self.minimum), float(self.maximum)
        return tuple(values)


@dataclass(frozen=True)
class RunConfig:
    retirement_interval: int | None = 100
    ensemble: str = "wpe"
    sizes: tuple[int, ...] | Ladder = Ladder(25, 1600, 16, "log")
    budgets: int | tuple[int, ...] | Ladder = 200_000_000
    alpha: float = 1.0
    batch_size: int = 100
    dtype: str = "float32"
    device: str = "auto"
    instance_seed: int = 0
    initialization_seed: int = 1
    chi: float | tuple[float, ...] | Ladder = 0.0
    kappa: float | tuple[float, ...] | Ladder = 1.0
    gamma: float | tuple[float, ...] | Ladder = 0.02
    delta: float | tuple[float, ...] | Ladder = 0.04
    eta: float | tuple[float, ...] | Ladder = 1.0
    zeta: float | tuple[float, ...] | Ladder = 0.0
    rho: float | tuple[float, ...] | Ladder = 0.0
    integrator: str = "adaptive"
    dt: float = 0.5
    h0: float = 0.01
    nu: float = 0.0
    epsilon: float = 1e-12
    dt_min: float = 1e-4
    dt_max: float = 0.5
    evaluation_mode: str = "pooled_any_member"
    time_metric: str = "ode_time"
    stop_check_interval: int = 10
    band_half_width: float = 0.0
    energy_tolerance: float = 1e-7
    generate_plots: bool = True
    save_couplings: bool = False
    show_progress: bool = True
    progress_interval_seconds: float = 0.1
    output_root: Path | None = None
    branch_label: str | None = None
    run_name: str | None = None


@dataclass(frozen=True)
class ResolvedConfig:
    sizes: tuple[int, ...]
    budgets: tuple[int, ...]
    device: torch.device
    dtype: torch.dtype
    parameter_values: dict[str, tuple[float, ...]]
    configurations: tuple[dict[str, float], ...]
    active_parameters: tuple[str, ...]
    spacing: dict[str, str]
    model: BaselineSpinMemory = field(repr=False)
    integrator: ForwardEuler | AdaptiveEuler = field(repr=False)
    seeds: dict[int, dict[str, int]]


def _integers(values, name, minimum, *, round_values=False):
    if not isinstance(values, (tuple, list)) or not values:
        raise ValueError(f"{name} must be a nonempty sequence.")
    if round_values:
        values = tuple(math.floor(x + 0.5) for x in values)
    for value in values:
        _integer(name, value, minimum)
    return tuple(values)


def _resolve_sizes(config):
    ladder = isinstance(config.sizes, Ladder)
    values = config.sizes.values() if ladder else config.sizes
    sizes = _integers(values, "sizes", 2, round_values=ladder)
    if config.ensemble == "wpe":
        alpha, _ = _resolve_density(2, config.alpha, None)
        ratio = Fraction(alpha).limit_denominator(1_000_000)
        if float(ratio) != alpha:
            raise ValueError(
                "WPE scaling alpha must match a fraction with denominator at most "
                "1,000,000 exactly when converted back to float."
            )
        p, q = ratio.numerator, ratio.denominator
        if ladder:
            # Snap the original points, without an intermediate integer rounding.
            minimum_multiple = (2 + q - 1) // q
            sizes = tuple(
                dict.fromkeys(q * max(minimum_multiple, math.floor(x / q + 0.5)) for x in values)
            )
        incompatible = tuple(n for n in sizes if n % q)
        if incompatible:
            raise ValueError(
                f"WPE scaling sizes {incompatible} are incompatible with alpha={alpha}; "
                f"sizes must be multiples of {q}."
            )
        for n in sizes:
            _, constraints = _resolve_density(n, config.alpha, None)
            if constraints != p * (n // q):
                raise ValueError(
                    f"Generator rounding at size {n} does not preserve alpha={alpha}; "
                    "choose sizes and alpha with representable constraint counts."
                )
    if len(set(sizes)) != len(sizes):
        raise ValueError(
            "Sizes must be unique after rounding; reduce ladder count or widen bounds."
        )
    return sizes


def resolve(config: RunConfig) -> ResolvedConfig:
    retirement_interval = getattr(config, "retirement_interval", None)
    if retirement_interval is not None:
        _integer("retirement_interval", retirement_interval, 1)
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
    device = _validate_inputs(2, config.batch_size, device, dtype, config.instance_seed)
    _seed(config.initialization_seed)
    sizes = _resolve_sizes(config)
    if isinstance(config.budgets, Ladder):
        budgets = _integers(
            config.budgets.values(count=len(sizes)), "budgets", 0, round_values=True
        )
    elif isinstance(config.budgets, (tuple, list)):
        budgets = _integers(config.budgets, "budgets", 0)
    else:
        _integer("budgets", config.budgets, 0)
        budgets = (config.budgets,) * len(sizes)
    if len(budgets) != len(sizes) or any(x > 2**53 - 1 for x in budgets):
        raise ValueError("Provide one representable step budget per resolved size.")
    if config.evaluation_mode not in ("pooled_any_member", "best_single_config"):
        raise ValueError("Unknown evaluation_mode.")
    if config.ensemble == "wpe":
        _integer("stop_check_interval", config.stop_check_interval, 1)
        if config.time_metric not in ("integration_steps", "ode_time"):
            raise ValueError("Unknown time_metric.")
        for name in ("band_half_width", "energy_tolerance"):
            x = getattr(config, name)
            if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
                raise ValueError(f"{name} must be a finite real number.")
        if not 0 <= config.band_half_width <= 0.5 or config.energy_tolerance <= 0:
            raise ValueError("Require band_half_width in [0,0.5] and energy_tolerance > 0.")
    if not isinstance(config.save_couplings, bool):
        raise TypeError("save_couplings must be boolean.")
    if not isinstance(config.generate_plots, bool):
        raise TypeError("generate_plots must be boolean.")
    if not isinstance(config.show_progress, bool):
        raise TypeError("show_progress must be boolean.")
    interval = config.progress_interval_seconds
    if (
        isinstance(interval, bool)
        or not isinstance(interval, Real)
        or not math.isfinite(interval)
        or interval <= 0
    ):
        raise ValueError("progress_interval_seconds must be finite and positive.")
    values, spacing = {}, {}
    for name in PARAMETERS:
        spec = getattr(config, name)
        spacing[name] = spec.spacing if isinstance(spec, Ladder) else "linear"
        axis = (
            spec.values()
            if isinstance(spec, Ladder)
            else spec
            if isinstance(spec, (list, tuple))
            else (spec,)
        )
        if not axis or any(
            isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) for x in axis
        ):
            raise ValueError(f"{name} must have finite real values.")
        if len(set(axis)) != len(axis):
            raise ValueError(f"{name} has repeated values.")
        values[name] = tuple(float(x) for x in axis)
        rounded = torch.tensor(axis, dtype=dtype, device="cpu")
        if rounded.unique().numel() != len(axis):
            raise ValueError(f"{name} values collapse in {config.dtype}.")
    active = tuple(name for name in PARAMETERS if len(values[name]) > 1)
    if len(active) > 2:
        raise ValueError("Sweep at most two dynamics parameters.")
    if not active:
        rows = ({name: values[name][0] for name in PARAMETERS},)
        model = BaselineSpinMemory(**rows[0])
    else:
        rows = tuple(
            dict(zip(PARAMETERS, v, strict=True))
            for v in itertools.product(*(values[n] for n in PARAMETERS))
        )
        model = BaselineSpinMemory(**{n: tuple(row[n] for row in rows) for n in PARAMETERS})
    if config.integrator == "fixed":
        integrator = ForwardEuler(config.dt)
    elif config.integrator == "adaptive":
        integrator = AdaptiveEuler(
            config.h0, config.nu, config.epsilon, config.dt_min, config.dt_max
        )
    else:
        raise ValueError("integrator must be fixed or adaptive.")
    # Use the model's preparation path to validate every size without allocating J.
    dummy_scalar = torch.zeros((), dtype=dtype, device=device)
    for n in sizes:
        integrator._bind(dummy_scalar, n)
        model._prepare_parameters(dummy_scalar, n)
    seeds = {
        n: {
            "instance": derived_seed(config.instance_seed, config.ensemble, n, "instance"),
            "initialization": derived_seed(
                config.initialization_seed, config.ensemble, n, "initialization"
            ),
        }
        for n in sizes
    }
    return ResolvedConfig(
        sizes, budgets, device, dtype, values, rows, active, spacing, model, integrator, seeds
    )


def _optional_int(text):
    return None if text.lower() == "none" else int(text)


def _csv_numbers(text, converter):
    try:
        return tuple(converter(x.strip()) for x in text.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use comma-separated numbers.") from error


def parse_args(defaults: RunConfig, argv=None):
    """Return (configuration, dry_run); explicit CLI modes replace editable modes."""
    parser = argparse.ArgumentParser(description="Scale baseline dynamics on WPE or Gaussian SK.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retirement-interval", type=_optional_int, default=argparse.SUPPRESS)
    choices = {
        "ensemble": ("wpe", "gaussian_sk"),
        "dtype": ("float32", "float64"),
        "integrator": ("fixed", "adaptive"),
        "evaluation-mode": ("pooled_any_member", "best_single_config"),
        "time-metric": ("integration_steps", "ode_time"),
    }
    for name, values in choices.items():
        parser.add_argument(f"--{name}", choices=values)
    for name in ("device", "branch-label", "run-name"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--save-couplings", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--plots", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=None)
    for name in ("batch-size", "instance-seed", "initialization-seed", "stop-check-interval"):
        parser.add_argument(f"--{name}", type=int)
    for name in (
        "alpha",
        "dt",
        "h0",
        "nu",
        "epsilon",
        "dt-min",
        "dt-max",
        "band-half-width",
        "energy-tolerance",
        "progress-interval-seconds",
    ):
        parser.add_argument(f"--{name}", type=float)
    parser.add_argument("--sizes", type=lambda x: _csv_numbers(x, int))
    budget_group = parser.add_mutually_exclusive_group()
    budget_group.add_argument("--num-steps", type=int)
    budget_group.add_argument("--budgets", type=lambda x: _csv_numbers(x, int))
    for prefix in ("size", "budget", *PARAMETERS):
        if prefix in PARAMETERS:
            parser.add_argument(
                f"--{prefix}",
                type=lambda x: _csv_numbers(x, float),
                help="Scalar or comma-separated values.",
            )
        for suffix in ("min", "max"):
            parser.add_argument(
                f"--{prefix}-{suffix}", type=int if prefix in ("size", "budget") else float
            )
        if prefix != "budget":
            parser.add_argument(f"--{prefix}-count", type=int)
        parser.add_argument(f"--{prefix}-spacing", choices=("linear", "log"))
    args = vars(parser.parse_args(argv))
    updates = {
        name: args[name]
        for name in defaults.__dataclass_fields__
        if name in args and args[name] is not None
    }
    if "retirement_interval" in args:
        updates["retirement_interval"] = args["retirement_interval"]
    if args["progress"] is not None:
        updates["show_progress"] = args["progress"]
    if args["plots"] is not None:
        updates["generate_plots"] = args["plots"]
    for prefix in ("size", "budget", *PARAMETERS):
        fields = {
            name: args.get(f"{prefix}_{suffix}")
            for name, suffix in (
                ("minimum", "min"),
                ("maximum", "max"),
                ("count", "count"),
                ("spacing", "spacing"),
            )
            if args.get(f"{prefix}_{suffix}") is not None
        }
        explicit = args.get(
            "sizes" if prefix == "size" else "budgets" if prefix == "budget" else prefix
        )
        if prefix == "budget" and args["num_steps"] is not None:
            explicit = args["num_steps"]
        if fields and explicit is not None:
            parser.error(f"Do not mix explicit {prefix} values with its ladder flags.")
        if fields:
            base = (
                defaults.sizes
                if prefix == "size"
                else defaults.budgets
                if prefix == "budget"
                else getattr(defaults, prefix)
            )
            if isinstance(base, Ladder):
                ladder = replace(base, **fields)
            else:
                if not {"minimum", "maximum"}.issubset(fields) or (
                    prefix != "budget" and "count" not in fields
                ):
                    parser.error(
                        f"A new {prefix} ladder requires min/max"
                        + (" and count." if prefix != "budget" else ".")
                    )
                ladder = Ladder(**fields)
            if prefix == "size":
                updates["sizes"] = ladder
            else:
                updates["budgets" if prefix == "budget" else prefix] = ladder
    if args["num_steps"] is not None:
        updates["budgets"] = args["num_steps"]
    return replace(defaults, **updates), args["dry_run"]
