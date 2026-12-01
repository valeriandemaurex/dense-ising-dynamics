"""Optional sampled histories; no filesystem output or solver decisions."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral, Real

import torch

from ._energy import quadratic_energy
from ._model import State, _integer, _seed

Selection = str | int | float | Sequence | torch.Tensor | None


@dataclass(frozen=True)
class Recording:
    """Sample every ``interval`` steps, plus step zero and the final step.

    None/0 selects no variables; 'all' selects all. A count or a fraction in
    [0,1] selects a random subset without replacement (positive fractions round
    up), requiring a separate ``seed`` unless selecting none or all. Explicit
    spins are indices; explicit memories are (i,j) pairs, with reversed pairs
    canonicalized and duplicates rejected. Selections stay fixed for the run.

    ``configurations`` and ``instances`` are explicit unique index vectors;
    None includes all. ``destination`` is 'device' (the simulation device) or
    'cpu'. States retain their dtype, energies use ``energy_dtype``. Every
    history includes steps and float64 ODE times; with no fields selected this
    configuration requests a time-only history. No histories are requested by
    passing ``recording=None`` to simulate.

    ``timestep=True`` records interval mean/minimum/maximum actual timesteps,
    in float64, at each interval endpoint (NaN at initialization).
    """

    interval: int
    spins: Selection = None
    memories: Selection = None
    continuous_energy: bool = False
    discrete_energy: bool = False
    configurations: Sequence[int] | torch.Tensor | None = None
    instances: Sequence[int] | torch.Tensor | None = None
    seed: int | None = None
    destination: str = "device"
    energy_dtype: torch.dtype = torch.float64
    timestep: bool = False


@dataclass(frozen=True)
class TraceHistory:
    """Sample arrays [sample, selected configuration, selected instance, ...].

    Spin/memory arrays end in a selected-variable axis; energy/time arrays do
    not. steps is [sample], spin_indices is [spin], memory_indices is [edge,2].
    Missing fields and their variable indices are None. All tensors, including
    indices, reside on the requested recording destination.
    Timestep statistics share the energy/time shape, with NaN at initialization.
    """

    steps: torch.Tensor
    time: torch.Tensor
    configuration_indices: torch.Tensor
    instance_indices: torch.Tensor
    spin_indices: torch.Tensor | None
    memory_indices: torch.Tensor | None
    spins: torch.Tensor | None
    memories: torch.Tensor | None
    continuous_energy: torch.Tensor | None
    discrete_energy: torch.Tensor | None
    # Statistics over transitions since the preceding snapshot; NaN at step 0.
    timestep_mean: torch.Tensor | None = None
    timestep_min: torch.Tensor | None = None
    timestep_max: torch.Tensor | None = None


def _indices(value, name):
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided or value.device.type not in ("cpu", "cuda"):
            raise ValueError(f"{name} must be dense CPU or CUDA indices.")
        if value.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise TypeError(f"{name} must contain integers.")
        return value.detach().to(device="cpu", dtype=torch.int64, copy=True)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be an integer sequence or tensor.")
    flat = (
        [item for row in value for item in row]
        if value and isinstance(value[0], Sequence) and not isinstance(value[0], (str, bytes))
        else value
    )
    if any(isinstance(v, bool) or not isinstance(v, Integral) for v in flat):
        raise TypeError(f"{name} must contain integers.")
    return torch.tensor(value, dtype=torch.int64, device="cpu")


def _axis_indices(value, size, name):
    result = torch.arange(size, device="cpu") if value is None else _indices(value, name)
    if (
        result.ndim != 1
        or not result.numel()
        or (result < 0).any()
        or (result >= size).any()
        or result.unique().numel() != result.numel()
    ):
        raise ValueError(f"{name} must be a nonempty vector of unique indices in range.")
    return result


def _selection(value, n, *, edges, rng):
    total = n * (n - 1) // 2 if edges else n
    if value is None:
        return None
    if isinstance(value, str):
        if value != "all":
            raise ValueError("Variable selections accept only the string 'all'.")
        count = total
    elif isinstance(value, bool):
        raise TypeError("Variable selections must not be booleans.")
    elif isinstance(value, Integral):
        count = int(value)
        if not 0 <= count <= total:
            raise ValueError("Selected variable count is out of range.")
    elif isinstance(value, Real):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Selection fractions must be finite and in [0, 1].")
        count = math.ceil(value * total)
    else:
        indices = _indices(value, "memory pairs" if edges else "spin indices")
        if not indices.numel():
            return None
        if edges:
            if indices.ndim != 2 or indices.shape[1] != 2:
                raise ValueError("Explicit memory indices must have shape [edges, 2].")
            indices = indices.sort(dim=1).values
            if (indices[:, 0] == indices[:, 1]).any():
                raise ValueError("Memory indices cannot include diagonal entries.")
        elif indices.ndim != 1:
            raise ValueError("Explicit spin indices must be one-dimensional.")
        if (indices < 0).any() or (indices >= n).any():
            raise ValueError("Selected variable indices are out of range.")
        if indices.unique(dim=0).shape[0] != indices.shape[0]:
            raise ValueError("Selected variable indices must be unique.")
        return indices
    if count == 0:
        return None
    if count == total:
        selected = torch.arange(total, device="cpu")
    else:
        if rng is None:
            raise ValueError("Random variable selection requires an explicit recording seed.")
        selected = torch.randperm(total, generator=rng, device="cpu")[:count].clone()
    if not edges:
        return selected
    # Decode upper-triangle ordinals without allocating indices for every edge.
    rows = torch.arange(n, device="cpu")
    starts = rows * (2 * n - rows - 1) // 2
    row = torch.searchsorted(starts, selected, right=True) - 1
    col = row + 1 + selected - starts[row]
    return torch.stack((row, col), dim=1)


class _Recorder:
    def __init__(
        self, options: Recording, couplings, state: State, num_steps, *, energy_couplings=None
    ):
        _integer("recording interval", options.interval, 1)
        if any(
            not isinstance(value, bool)
            for value in (options.continuous_energy, options.discrete_energy, options.timestep)
        ):
            raise TypeError("Energy and timestep recording flags must be booleans.")
        if options.destination not in ("device", "cpu"):
            raise ValueError("Recording destination must be 'device' or 'cpu'.")
        if options.energy_dtype not in (torch.float32, torch.float64):
            raise ValueError("Recording energy_dtype must be float32 or float64.")
        rng = None
        if options.seed is not None:
            _seed(options.seed)
            rng = torch.Generator(device="cpu").manual_seed(options.seed)
        c, b, n = state["spins"].shape
        configs = _axis_indices(options.configurations, c, "configurations")
        instances = _axis_indices(options.instances, b, "instances")
        spins = _selection(options.spins, n, edges=False, rng=rng)
        memories = _selection(options.memories, n, edges=True, rng=rng)
        device = couplings.device
        destination = device if options.destination == "device" else torch.device("cpu")
        self.configs, self.instances = configs.to(device), instances.to(device)
        self.spins = None if spins is None else spins.to(device)
        self.memories = None if memories is None else memories.to(device)
        self.slot = 0
        self.last_step = -1
        self.options, self.num_steps = options, num_steps
        self.energy_couplings = None
        if options.continuous_energy or options.discrete_energy:
            source = couplings if energy_couplings is None else energy_couplings
            selected = (
                source if options.instances is None else source.index_select(0, self.instances)
            )
            self.energy_couplings = selected.to(dtype=options.energy_dtype)
        self.maximum_samples = (
            num_steps // options.interval + 1 + bool(num_steps % options.interval)
        )
        self.capacity = min(256, self.maximum_samples)
        shape = (self.capacity, len(configs), len(instances))

        def array(extra=(), dtype=couplings.dtype):
            return torch.empty((*shape, *extra), device=destination, dtype=dtype)

        self.indices = {
            "configuration_indices": configs.to(destination),
            "instance_indices": instances.to(destination),
            "spin_indices": None if spins is None else spins.to(destination),
            "memory_indices": None if memories is None else memories.to(destination),
        }
        self.buffers = {
            "steps": torch.empty(self.capacity, dtype=torch.int64, device=destination),
            "time": array(dtype=torch.float64),
            "spins": None if spins is None else array((len(spins),)),
            "memories": None if memories is None else array((len(memories),)),
            "continuous_energy": array(dtype=options.energy_dtype)
            if options.continuous_energy
            else None,
            "discrete_energy": array(dtype=options.energy_dtype)
            if options.discrete_energy
            else None,
            "timestep_mean": array(dtype=torch.float64) if options.timestep else None,
            "timestep_min": array(dtype=torch.float64) if options.timestep else None,
            "timestep_max": array(dtype=torch.float64) if options.timestep else None,
        }
        self.dt_count = 0
        if options.timestep:
            self.dt_sum = torch.zeros(shape[1:], dtype=torch.float64, device=device)
            self.dt_min = torch.full_like(self.dt_sum, torch.inf)
            self.dt_max = torch.full_like(self.dt_sum, -torch.inf)

    @property
    def history(self):
        # Compact storage is important for serialization after an early stop.
        return TraceHistory(
            **self.indices,
            **{
                name: None if value is None else value[: self.slot].clone()
                for name, value in self.buffers.items()
            },
        )

    def observe_step(self, dt):
        if not self.options.timestep:
            return
        selected = dt if dt.ndim == 0 else dt[self.configs[:, None], self.instances[None, :]]
        selected = selected.to(torch.float64)
        self.dt_sum.add_(selected)
        self.dt_min.copy_(torch.minimum(self.dt_min, selected))
        self.dt_max.copy_(torch.maximum(self.dt_max, selected))
        self.dt_count += 1

    def capture(self, state: State, time: torch.Tensor, step=None, *, discrete_energy=None):
        if step is None:
            step = min(self.slot * self.options.interval, self.num_steps)
        if self.slot == self.capacity:
            capacity = min(self.maximum_samples, 2 * self.capacity)
            if capacity <= self.capacity:
                raise RuntimeError("Recording exceeded its maximum sample count.")
            for name, value in self.buffers.items():
                if value is not None:
                    grown = value.new_empty((capacity, *value.shape[1:]))
                    grown[: self.slot].copy_(value[: self.slot])
                    self.buffers[name] = grown
            self.capacity = capacity
        h, slot = self.buffers, self.slot
        c, b = self.configs, self.instances
        h["steps"][slot] = step
        h["time"][slot].copy_(time[c[:, None], b[None, :]])
        if h["spins"] is not None:
            h["spins"][slot].copy_(state["spins"][c[:, None, None], b[None, :, None], self.spins])
        if h["memories"] is not None:
            row, col = self.memories.unbind(dim=1)
            h["memories"][slot].copy_(
                state["memories"][c[:, None, None], b[None, :, None], row, col]
            )
        if h["continuous_energy"] is not None or h["discrete_energy"] is not None:
            self.capture_energies(state["spins"], discrete_energy)
        if self.options.timestep:
            for name, value in (
                ("mean", self.dt_sum / max(1, self.dt_count)),
                ("min", self.dt_min),
                ("max", self.dt_max),
            ):
                if self.dt_count:
                    h[f"timestep_{name}"][slot].copy_(value)
                else:
                    h[f"timestep_{name}"][slot].fill_(torch.nan)
            self.dt_count = 0
            self.dt_sum.zero_()
            self.dt_min.fill_(torch.inf)
            self.dt_max.fill_(-torch.inf)
        self.last_step = step
        self.slot += 1

    def capture_energies(self, spins, discrete_energy=None):
        h = self.buffers
        source = spins[self.configs[:, None], self.instances[None, :]]
        if h["continuous_energy"] is not None:
            h["continuous_energy"][self.slot].copy_(quadratic_energy(self.energy_couplings, source))
        if h["discrete_energy"] is not None:
            if discrete_energy is None:
                signs = (source >= 0).to(torch.int8).mul_(2).sub_(1)
                energy = quadratic_energy(self.energy_couplings, signs)
            else:
                energy = discrete_energy[self.configs[:, None], self.instances[None, :]]
            h["discrete_energy"][self.slot].copy_(energy)
