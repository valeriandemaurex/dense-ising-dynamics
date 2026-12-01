"""Discrete simulated bifurcation: momentum kick, position drift, inelastic walls."""

import math
from dataclasses import dataclass

import torch

from ..dynamics._model import Parameter, _parameter, _validate_couplings

PARAMETERS = ("coupling_gain",)
SWEEP_PARAMETERS = (*PARAMETERS, "restart_interval")
COUPLING_NORMALIZATION = "off_diagonal_rms_times_sqrt_n"
SOURCE = "https://doi.org/10.1126/sciadv.abe7953"
REFERENCE_IMPLEMENTATION = (
    "https://github.com/mindspore-ai/mindquantum/blob/master/mindquantum/algorithm/qaia/SB.py"
)


@dataclass(frozen=True)
class DSB:
    """The dimensionless gain g multiplies J / (off-diagonal RMS(J) * sqrt(N))."""

    coupling_gain: Parameter = 0.5

    def parameters(self, reference):
        gain = _parameter("coupling_gain", self.coupling_gain, reference).reshape(-1)
        gain = gain[:, None, None].to(reference.dtype)
        if not (torch.isfinite(gain) & (gain > 0)).all().item():
            raise ValueError("coupling_gain must be positive and representable.")
        return {"coupling_gain": gain}

    def bind(self, couplings):
        _validate_couplings(couplings)
        n = couplings.shape[-1]
        # Accumulate normalization in float64, even for float32 evolution.
        rms = torch.linalg.vector_norm(couplings.double(), dim=(-2, -1)) / math.sqrt(n * (n - 1))
        if not (torch.isfinite(rms) & (rms > 0)).all().item():
            raise ValueError("DSB requires nonzero finite off-diagonal RMS per instance.")
        gain = self.parameters(couplings)["coupling_gain"].double()
        gain = (gain / (rms[None, :, None] * math.sqrt(n))).to(couplings.dtype)
        if not (torch.isfinite(gain) & (gain > 0)).all().item():
            raise ValueError("Normalized coupling gain is not positive and finite.")
        return BoundDSB(couplings, gain)


@dataclass
class State:
    positions: torch.Tensor
    momenta: torch.Tensor


@dataclass
class BoundDSB:
    couplings: torch.Tensor
    gain: torch.Tensor

    @property
    def count(self):
        return self.gain.shape[0]

    def select_instances(self, indices):
        self.couplings = self.couplings.index_select(0, indices)
        self.gain = self.gain.index_select(1, indices)

    def advance(self, state, dt, pump, evolving, *, failure_details=False):
        """One interaction bmm for all configurations; pump has shape [C,1,1]."""
        x, y = state.positions, state.momenta
        field = torch.bmm(self.couplings, x.sign().permute(1, 2, 0)).permute(2, 0, 1)
        v = y + dt * (-(1 - pump) * x + self.gain * field)
        z = x + dt * v
        # Check before walls: inf could otherwise be silently mapped back to +/-1.
        bad_x, bad_y = ~torch.isfinite(z).all(-1), ~torch.isfinite(v).all(-1)
        codes = (bad_x.to(torch.int8) | (bad_y.to(torch.int8) * 2)) * evolving.to(torch.int8)
        mask = evolving[..., None] & ~(codes != 0).any(1)[:, None, None]
        wall = z.abs() > 1
        return State(
            torch.where(mask, torch.where(wall, z.sign(), z), x),
            torch.where(mask, torch.where(wall, 0, v), y),
        ), codes if failure_details else (codes != 0).any()
