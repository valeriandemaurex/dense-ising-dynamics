"""Euler updates, independent of the baseline model's equations and variables."""

import math
from dataclasses import dataclass
from numbers import Real

import torch

from ._model import BoundDynamics, State


def _scalar(name, value, reference, *, positive):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar shared by all trajectories.")
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{name} must be finite" + (" and positive." if positive else "."))
    result = reference.new_tensor(value)
    if not torch.isfinite(result).item() or (positive and result.item() <= 0):
        raise ValueError(f"{name} must be representable in the simulation dtype.")
    return result


class _EulerStep:
    # Search may attach a device-resident latch. Fixed-budget simulation keeps
    # its existing unchecked stepping path and pays no extra tensor scans.
    failed: torch.Tensor | None = None
    # Set only after the model has proved finite arithmetic during preparation.
    unchecked_variables: tuple[str, ...] = ()

    def advance(self, model: BoundDynamics, state: State) -> torch.Tensor:
        rates = model.derivatives(state)
        if self.failed is not None:
            for name, rate in rates.items():
                if name not in self.unchecked_variables:
                    self.failed.logical_or_(~torch.isfinite(rate).all())
        model.project_derivatives_(state, rates)
        dt = self.step_size(rates)
        for name, value in state.items():
            step = dt if dt.ndim == 0 else dt.reshape(*dt.shape, *([1] * (value.ndim - 2)))
            value.addcmul_(rates[name], step)
            if self.failed is not None and name not in self.unchecked_variables:
                self.failed.logical_or_(~torch.isfinite(value).all())
        model.project_state_(state)
        return dt

    def step_size(self, rates: State) -> torch.Tensor:
        raise NotImplementedError


@dataclass(frozen=True)
class ForwardEuler:
    """Fixed-step Euler; dt is a positive scalar shared by all trajectories."""

    dt: float

    def _bind(self, reference: torch.Tensor, num_spins: int):
        return _FixedStep(_scalar("dt", self.dt, reference, positive=True))


@dataclass
class _FixedStep(_EulerStep):
    dt: torch.Tensor

    @property
    def max_step(self) -> torch.Tensor:
        return self.dt

    def step_size(self, rates: State) -> torch.Tensor:
        return self.dt


@dataclass(frozen=True)
class AdaptiveEuler:
    """Spin-controlled Euler, with scalar settings shared by every trajectory.

    dt = clip(h0 * N**(-nu) / (max_i abs(projected_spin_rate) + epsilon),
              dt_min, dt_max).
    Limits are unscaled. This is not an error estimator or a stability guarantee;
    memory rates do not enter the controller. Requires a model with 'spins'.
    """

    h0: float
    nu: float
    epsilon: float
    dt_min: float
    dt_max: float

    def _bind(self, reference: torch.Tensor, num_spins: int):
        values = {
            name: _scalar(name, getattr(self, name), reference, positive=name != "nu")
            for name in ("h0", "nu", "epsilon", "dt_min", "dt_max")
        }
        if self.dt_min > self.dt_max:
            raise ValueError("dt_min must be <= dt_max.")
        scale = values["h0"] * reference.new_tensor(num_spins).pow(-values["nu"])
        if not torch.isfinite(scale).item() or scale.item() <= 0:
            raise ValueError("h0 * N**(-nu) must be finite and positive in the simulation dtype.")
        return _AdaptiveStep(scale, values["epsilon"], values["dt_min"], values["dt_max"])


@dataclass
class _AdaptiveStep(_EulerStep):
    scale: torch.Tensor
    epsilon: torch.Tensor
    dt_min: torch.Tensor
    dt_max: torch.Tensor

    @property
    def max_step(self) -> torch.Tensor:
        return self.dt_max

    def step_size(self, rates: State) -> torch.Tensor:
        return (self.scale / (rates["spins"].abs().amax(dim=-1) + self.epsilon)).clamp(
            min=self.dt_min, max=self.dt_max
        )
