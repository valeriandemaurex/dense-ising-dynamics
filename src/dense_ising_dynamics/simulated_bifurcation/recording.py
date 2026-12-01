"""Selected DSB histories; reset snapshots share a clock but not a trajectory segment."""

from dataclasses import dataclass

import torch

from ..dynamics._energy import quadratic_energy
from ..dynamics._model import _integer, _seed
from ..dynamics._recording import _axis_indices, _selection


@dataclass(frozen=True)
class Recording:
    interval: int = 1
    instances: tuple[int, ...] | None = None
    positions: int | str = 50
    momenta: int | str = 50
    seed: int = 2


@dataclass(frozen=True)
class TraceHistory:
    steps: torch.Tensor
    time: torch.Tensor
    attempts: torch.Tensor
    reset: torch.Tensor
    instance_indices: torch.Tensor
    position_indices: torch.Tensor | None
    momentum_indices: torch.Tensor | None
    positions: torch.Tensor | None
    spins: torch.Tensor | None
    momenta: torch.Tensor | None
    discrete_energy: torch.Tensor
    continuous_energy: torch.Tensor
    best_energy: torch.Tensor
    pump: torch.Tensor
    active: torch.Tensor


class Recorder:
    def __init__(self, options, couplings, count):
        _integer("recording interval", options.interval, 1)
        _seed(options.seed)
        rng = torch.Generator(device="cpu").manual_seed(options.seed)
        self.instances = _axis_indices(options.instances, len(couplings), "instances")
        self.positions = _selection(options.positions, couplings.shape[-1], edges=False, rng=rng)
        self.momenta = _selection(options.momenta, couplings.shape[-1], edges=False, rng=rng)
        self.options, self.count = options, count
        self.selected = self.instances.to(couplings.device)
        self.ai = None if self.positions is None else self.positions.to(couplings.device)
        self.ei = None if self.momenta is None else self.momenta.to(couplings.device)
        self.energy_couplings = (
            couplings if options.instances is None else couplings.index_select(0, self.selected)
        ).to(torch.float64)
        self.samples = []
        self.last = None

    def capture(
        self, state, ids, energy, best, step, dt, attempt, *, pump, reset=False, evolving=None
    ):
        # active original IDs are sorted, so matching needs no per-instance loop.
        positions = torch.searchsorted(ids, self.selected)
        positions = positions.clamp(max=ids.numel() - 1)
        present = ids[positions] == self.selected
        active = present[None, :].expand(self.count, -1)
        if evolving is not None:
            active = active & evolving[:, positions]
        u = state.positions[:, positions]
        e = state.momenta[:, positions]
        relaxed = quadratic_energy(self.energy_couplings, u)
        mask = active[..., None]

        def selected(values, indices):
            if indices is None:
                return None
            return torch.where(mask, values[..., indices], torch.nan).detach().cpu()

        self.samples.append(
            {
                "steps": step,
                "time": step * dt,
                "attempts": attempt,
                "reset": reset,
                "pump": pump[:, 0, 0].detach().cpu(),
                "positions": selected(u, self.ai),
                "spins": selected((u >= 0).to(u.dtype).mul(2).sub(1), self.ai),
                "momenta": selected(e, self.ei),
                "discrete_energy": torch.where(active, energy[:, positions], torch.nan).cpu(),
                "continuous_energy": torch.where(active, relaxed, torch.nan).cpu(),
                "best_energy": torch.where(active, best[:, self.selected], torch.nan).cpu(),
                "active": active.cpu(),
            }
        )
        self.last = (step, reset)

    def finish(self):
        data = {}
        for name, first in self.samples[0].items():
            values = [s[name] for s in self.samples]
            data[name] = (
                None
                if first is None
                else torch.stack(values)
                if isinstance(first, torch.Tensor)
                else torch.tensor(
                    values,
                    device="cpu",
                    dtype=torch.float64
                    if name == "time"
                    else torch.bool
                    if name == "reset"
                    else torch.int64,
                )
            )
        return TraceHistory(
            instance_indices=self.instances,
            position_indices=self.positions,
            momentum_indices=self.momenta,
            **data,
        )
