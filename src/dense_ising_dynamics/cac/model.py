"""Constant-coefficient cubic chaotic amplitude control (Leleu et al., Eqs. 1–2)."""

import math
from dataclasses import dataclass

import torch

from ..dynamics._model import Parameter, _parameter, _validate_couplings

PARAMETERS = ("pump", "coupling_gain", "target_squared_amplitude", "control_rate")
SWEEP_PARAMETERS = (*PARAMETERS, "restart_interval")
COUPLING_NORMALIZATION = "off_diagonal_rms_times_sqrt_n"
SOURCE = "https://arxiv.org/html/1810.12565"
SOURCE_DETAILS = {
    "equations": "Leleu et al. Eqs. (1)-(2), constant coefficients",
    "integrator": "simultaneous fixed-step forward Euler; no clipping or control rescaling",
    "parameterization": "p=pump; epsilon=g/(J_rms*sqrt(N)); a=target_squared_amplitude; beta=control_rate",
    "restart_protocol": "project fixed-length fresh starts; not the original adaptive benchmark",
}


@dataclass(frozen=True)
class CAC:
    """Four equation coefficients; scalars broadcast across aligned parameter vectors."""

    pump: Parameter = 0.2
    coupling_gain: Parameter = 0.7
    target_squared_amplitude: Parameter = 0.2
    control_rate: Parameter = 0.05

    def parameters(self, reference):
        values = {name: _parameter(name, getattr(self, name), reference) for name in PARAMETERS}
        lengths = {v.numel() for v in values.values() if v.ndim == 1}
        if len(lengths) > 1:
            raise ValueError("Parameter vectors must have matching lengths; scalars broadcast.")
        count = next(iter(lengths), 1)
        result = {}
        for name, value in values.items():
            rounded = value.to(reference.dtype)
            for axis in (value, rounded):
                valid = torch.isfinite(axis)
                if name != "pump":
                    valid = valid & (axis > 0)
                if not valid.all().item():
                    raise ValueError(
                        f"{name} must be finite, representable, and positive except pump."
                    )
            result[name] = rounded.reshape(-1).expand(count)[:, None, None]
        return result

    def bind(self, couplings):
        _validate_couplings(couplings)
        n = couplings.shape[-1]
        # Same float64 accumulation and operation order as DSB.bind.
        rms = torch.linalg.vector_norm(couplings.double(), dim=(-2, -1)) / math.sqrt(n * (n - 1))
        if not (torch.isfinite(rms) & (rms > 0)).all().item():
            raise ValueError("CAC requires nonzero finite off-diagonal RMS per instance.")
        values = self.parameters(couplings)
        gain = (values["coupling_gain"].double() / (rms[None, :, None] * math.sqrt(n))).to(
            couplings.dtype
        )
        if not (torch.isfinite(gain) & (gain > 0)).all().item():
            raise ValueError("Normalized coupling gain is not positive and finite.")
        return BoundCAC(
            couplings,
            values["pump"],
            gain,
            values["target_squared_amplitude"],
            values["control_rate"],
        )


@dataclass
class State:
    amplitudes: torch.Tensor
    controls: torch.Tensor


@dataclass
class BoundCAC:
    couplings: torch.Tensor
    pump: torch.Tensor
    gain: torch.Tensor
    target_squared_amplitude: torch.Tensor
    control_rate: torch.Tensor

    @property
    def count(self):
        return self.pump.shape[0]

    def select_instances(self, indices):
        self.couplings = self.couplings.index_select(0, indices)
        self.gain = self.gain.index_select(1, indices)

    def advance(self, state, dt, evolving, *, failure_details=False):
        """One interaction bmm across [C,B,N]; both Euler RHS use the old state."""
        x, e = state.amplitudes, state.controls
        field = torch.bmm(self.couplings, x.permute(1, 2, 0)).permute(2, 0, 1)
        x_squared = x.square()
        next_x = x + dt * ((self.pump - 1) * x - x_squared * x + self.gain * e * field)
        next_e = e + dt * self.control_rate * (self.target_squared_amplitude - x_squared) * e
        codes = (
            (~torch.isfinite(next_x).all(-1)).to(torch.int8)
            | ((~torch.isfinite(next_e).all(-1)).to(torch.int8) * 2)
            | ((next_e <= 0).any(-1).to(torch.int8) * 4)
        ) * evolving.to(torch.int8)
        # Freeze the whole failed configuration, including otherwise healthy instances.
        mask = evolving[..., None] & ~(codes != 0).any(1)[:, None, None]
        return State(torch.where(mask, next_x, x), torch.where(mask, next_e, e)), (
            codes if failure_details else (codes != 0).any()
        )
