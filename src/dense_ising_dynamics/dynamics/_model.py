"""Baseline equations, parameter preparation, and state boundaries."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Protocol

import torch

from .._precision import _full_precision

Parameter = float | Sequence[float] | torch.Tensor
State = dict[str, torch.Tensor]
PARAMETERS = ("chi", "kappa", "gamma", "delta", "eta", "zeta", "rho")


class BoundDynamics(Protocol):
    """Small interface used by Euler steppers; state variables are model-owned."""

    def derivatives(self, state: State) -> State: ...

    def project_derivatives_(self, state: State, rates: State) -> None: ...

    def project_state_(self, state: State) -> None: ...


def _integer(name: str, value: int, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")


def _seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")
    if not -(2**63) <= seed < 2**64:
        raise ValueError("seed must be in [-2**63, 2**64 - 1].")


def _validate_couplings(j: torch.Tensor) -> None:
    if not isinstance(j, torch.Tensor):
        raise TypeError("couplings must be a tensor.")
    if j.layout != torch.strided or j.device.type not in ("cpu", "cuda"):
        raise ValueError("couplings must be a dense CPU or CUDA tensor.")
    if j.dtype not in (torch.float32, torch.float64):
        raise ValueError("couplings must use float32 or float64.")
    if j.ndim != 3 or j.shape[0] < 1 or j.shape[1] < 2 or j.shape[1] != j.shape[2]:
        raise ValueError("couplings must have shape [instances >= 1, spins >= 2, spins].")
    if not torch.isfinite(j).all().item():
        raise ValueError("couplings must be finite.")
    if not torch.equal(j, j.transpose(-1, -2)) or torch.count_nonzero(j.diagonal(0, -2, -1)):
        raise ValueError("couplings must be exactly symmetric with zero diagonal.")


def _parameter(name: str, value: Parameter, reference: torch.Tensor) -> torch.Tensor:
    """Validate an input and retain its precision for joint parameter bounds."""
    if isinstance(value, torch.Tensor):
        if value.device != reference.device or value.dtype != reference.dtype:
            raise ValueError(f"{name} tensors must match the couplings' device and dtype.")
        if value.layout != torch.strided:
            raise ValueError(f"{name} must be dense.")
        source = value.detach()
    else:
        is_vector = isinstance(value, Sequence) and not isinstance(value, (str, bytes))
        values = list(value) if is_vector else [value]
        if not values or any(isinstance(v, bool) or not isinstance(v, Real) for v in values):
            raise TypeError(f"{name} must be a real scalar or a nonempty vector of real numbers.")
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"{name} must be finite.")
        # Validate the requested values before rounding them to the simulation dtype.
        source = torch.tensor(values if is_vector else value, dtype=torch.float64, device="cpu")
    if source.ndim > 1 or source.numel() == 0 or not torch.isfinite(source).all().item():
        raise ValueError(f"{name} must be a finite scalar or nonempty one-dimensional vector.")
    if name == "chi" and (source > 1).any().item():
        raise ValueError("chi must be <= 1.")
    if name in ("kappa", "gamma") and (source < 0).any().item():
        raise ValueError(f"{name} must be >= 0.")
    return source.to(device=reference.device, dtype=torch.float64, copy=True)


@dataclass(frozen=True)
class BaselineSpinMemory:
    """Memcomputing-inspired model; all seven scientific parameters are required.

    Parameters are real scalars or equally sized one-dimensional vectors. A
    vector sets the number of configurations; scalars broadcast to that count.
    All scalars mean one configuration. Tensor parameters must already match
    the couplings' device and dtype. Python values are converted at preparation.
    ``chi <= 1``, ``kappa, gamma >= 0``, and the effective satisfaction threshold
    ``delta * N**(-rho)`` lies in [-1, 1]. The exponent ``rho`` may be negative.
    """

    chi: Parameter
    kappa: Parameter
    gamma: Parameter
    delta: Parameter
    zeta: Parameter
    eta: Parameter
    rho: Parameter

    def _prepare_parameters(self, reference: torch.Tensor, num_spins: int):
        """Prepare broadcast parameters and size factors without allocating states."""
        parameters = {name: _parameter(name, getattr(self, name), reference) for name in PARAMETERS}
        lengths = {p.numel() for p in parameters.values() if p.ndim == 1}
        if len(lengths) > 1:
            raise ValueError("All parameter vectors must have the same configuration count.")
        count = next(iter(lengths), 1)
        p = {
            name: value.reshape(-1).expand(count)[:, None, None]
            for name, value in parameters.items()
        }
        # Check the requested threshold as well as the dtype-rounded value used
        # by the solver, so rounding cannot admit an out-of-domain request.
        requested_threshold = p["delta"] * p["delta"].new_tensor(num_spins).pow(-p["rho"])
        p = {name: value.to(dtype=reference.dtype) for name, value in p.items()}
        for name, value in p.items():
            if not torch.isfinite(value).all().item():
                raise ValueError(f"{name} is not representable in the simulation dtype.")
        n = reference.new_tensor(num_spins)
        damping = p["kappa"] * n.pow(-p["zeta"])
        rate = p["gamma"] * n.pow(-p["eta"])
        threshold = p["delta"] * n.pow(-p["rho"])
        if any(not torch.isfinite(value).all().item() for value in (damping, rate, threshold)):
            raise ValueError("Size-scaled parameters must be finite in the simulation dtype.")
        if any(
            not torch.isfinite(value).all().item() or (value.abs() > 1).any().item()
            for value in (requested_threshold, threshold)
        ):
            raise ValueError(
                f"Effective threshold delta * N**(-rho) must be in [-1, 1] at N={num_spins}."
            )
        return {
            "chi": p["chi"],
            "damping": damping,
            "rate": rate,
            "threshold": threshold,
            "count": count,
        }

    def _bind(self, couplings: torch.Tensor):
        return _BoundSpinMemory(
            couplings, **self._prepare_parameters(couplings, couplings.shape[-1])
        )


@dataclass
class _BoundSpinMemory:
    couplings: torch.Tensor
    chi: torch.Tensor
    damping: torch.Tensor
    rate: torch.Tensor
    threshold: torch.Tensor
    count: int

    def __post_init__(self):
        self.signs = self.couplings.sign()
        self.negative_threshold = -self.threshold.unsqueeze(-1)
        self.memory_updates_bounded = False
        # Resolve this once at preparation, never by reading device data in a step.
        self.modulates_interactions = bool(torch.count_nonzero(self.chi).item())

    def select_instances(self, indices):
        self.couplings = self.couplings.index_select(0, indices)
        self.signs = self.signs.index_select(0, indices)

    def prepare_euler(self, max_step: torch.Tensor) -> bool:
        """Prove finite memory arithmetic once, using the realized rate and step limit.

        With finite bounded spins and abs(threshold) <= 1, abs(dx) <= 2 * rate.
        The factor-eight margin keeps both dx and x + dt * dx far below overflow, including
        rounding. Divide by max(1, h) so constructing the bound cannot overflow.
        Spin failures and invalid timesteps remain checked by search.
        """
        limit = self.rate.new_tensor(torch.finfo(self.rate.dtype).max / 8)
        limit = limit / max_step.clamp_min(1)
        self.memory_updates_bounded = bool((self.rate <= limit).all().item())
        return self.memory_updates_bounded

    def initialize(self, seed: int, initial_state: Mapping[str, torch.Tensor] | None) -> State:
        initial_state = {} if initial_state is None else initial_state
        if not isinstance(initial_state, Mapping) or set(initial_state) - {"spins", "memories"}:
            raise ValueError("initial_state may contain only 'spins' and 'memories'.")
        b, n, _ = self.couplings.shape
        state = {}
        for name, tail, lower in (("spins", (b, n), -1), ("memories", (b, n, n), 0)):
            if name in initial_state:
                state[name] = self.validate_variable(name, initial_state[name], tail, lower).clone()
            elif name == "spins":
                rng = torch.Generator(device=self.couplings.device).manual_seed(seed)
                shared = (
                    torch.rand(
                        tail,
                        device=self.couplings.device,
                        dtype=self.couplings.dtype,
                        generator=rng,
                    )
                    .mul_(2)
                    .sub_(1)
                )
                state[name] = shared.unsqueeze(0).expand(self.count, *tail).clone()
            else:
                state[name] = self.couplings.new_zeros((self.count, *tail))
        return state

    def validate_variable(self, name, value, tail, lower):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a tensor.")
        if (
            value.layout != torch.strided
            or value.device != self.couplings.device
            or value.dtype != self.couplings.dtype
        ):
            raise ValueError(f"{name} must be dense and match the couplings' device and dtype.")
        if value.shape == tail:
            value = value.unsqueeze(0).expand(self.count, *tail)
        elif value.shape != (self.count, *tail):
            raise ValueError(f"{name} must have shape {tail} or {(self.count, *tail)}.")
        if not torch.isfinite(value).all().item() or ((value < lower) | (value > 1)).any().item():
            raise ValueError(f"{name} must contain finite values in [{lower}, 1].")
        if name == "memories" and (
            not torch.equal(value, value.transpose(-1, -2))
            or torch.count_nonzero(value.diagonal(0, -2, -1))
        ):
            raise ValueError("memories must be exactly symmetric with zero diagonal.")
        return value

    def derivatives(self, state: State) -> State:
        s, x = state["spins"], state["memories"]
        # Multiply each shared J by all configuration columns without expanding J.
        force = torch.bmm(self.couplings, s.permute(1, 2, 0)).permute(2, 0, 1)
        weighted = x * self.couplings
        if self.modulates_interactions:
            force.sub_(self.chi * torch.matmul(weighted, s.unsqueeze(-1)).squeeze(-1))
        # X >= 0, so abs(J * X) = abs(J) * X; reuse this matrix temporary.
        force.sub_(self.damping * s * weighted.abs_().sum(dim=-1))
        del weighted
        memory_rate = s.unsqueeze(-1) * s.unsqueeze(-2)
        # Combine sign multiplication and threshold subtraction in one memory pass.
        torch.addcmul(self.negative_threshold, memory_rate, self.signs, out=memory_rate)
        memory_rate.mul_(self.rate.unsqueeze(-1))
        memory_rate.diagonal(0, -2, -1).zero_()
        return {"spins": force, "memories": memory_rate}

    def project_derivatives_(self, state: State, rates: State) -> None:
        for name, lower in (("spins", -1), ("memories", 0)):
            if name == "memories" and self.memory_updates_bounded:
                # Finite positive-step Euler followed by clipping has the same
                # endpoint without masking outward memory rates at the bounds.
                continue
            value, rate = state[name], rates[name]
            rate.masked_fill_((value <= lower) & (rate < 0), 0)
            rate.masked_fill_((value >= 1) & (rate > 0), 0)

    def project_state_(self, state: State) -> None:
        state["spins"].clamp_(-1, 1)
        state["memories"].clamp_(0, 1)
        state["memories"].diagonal(0, -2, -1).zero_()


def derivatives(
    couplings: torch.Tensor,
    *,
    model: BaselineSpinMemory,
    spins: torch.Tensor,
    memories: torch.Tensor,
    projected: bool = False,
) -> State:
    """Evaluate the baseline RHS without changing inputs or constructing a trajectory.

    Return a dict with ``spins`` and ``memories`` derivatives, including the
    configuration axis. Inputs may be shared [B,N], [B,N,N] or full [C,B,N],
    [C,B,N,N]. ``projected=True`` suppresses outward derivatives at bounds;
    otherwise return the interior equations (always with zero memory diagonal).
    """
    _validate_couplings(couplings)
    if not isinstance(model, BaselineSpinMemory) or not isinstance(projected, bool):
        raise TypeError("Use a BaselineSpinMemory model and a boolean projected setting.")
    with _full_precision(couplings.device):
        bound = model._bind(couplings)
        b, n, _ = couplings.shape
        state = {
            "spins": bound.validate_variable("spins", spins, (b, n), -1),
            "memories": bound.validate_variable("memories", memories, (b, n, n), 0),
        }
        rates = bound.derivatives(state)
        if projected:
            bound.project_derivatives_(state, rates)
        return rates
