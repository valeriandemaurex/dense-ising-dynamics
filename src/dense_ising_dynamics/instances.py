"""Dense zero-field Gaussian SK and Wishart planted Ising instances."""

import math
from dataclasses import dataclass
from numbers import Real

import torch

from ._precision import _full_precision

__all__ = ["IsingBatch", "WPEBatch", "generate_gaussian_sk", "generate_wpe"]


@dataclass(frozen=True)
class IsingBatch:
    """Couplings [batch, spin, spin] for H(s) = -sum_{i<j} J_ij s_i s_j."""

    couplings: torch.Tensor


@dataclass(frozen=True)
class WPEBatch(IsingBatch):
    """WPE couplings, int8 targets [batch, spin], and float64 references [batch].

    ``planted_energy`` evaluates the returned couplings at the target.
    ``analytic_planted_energy`` is -||W||_F^2/(2N), using the constructed W.
    ``max_constraint_residual`` is max_mu |(W^T t)_mu|.
    The latter two diagnose construction roundoff; they do not certify the
    exact ground state of the rounded coupling matrix. W itself is not retained.
    """

    planted_spins: torch.Tensor
    planted_energy: torch.Tensor
    analytic_planted_energy: torch.Tensor
    max_constraint_residual: torch.Tensor
    requested_alpha: float | None
    num_constraints: int
    realized_alpha: float


def _require_integer(name: str, value: int, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")


def _validate_inputs(
    num_spins: int, batch_size: int, device: str | torch.device, dtype: torch.dtype, seed: int
) -> torch.device:
    _require_integer("num_spins", num_spins, 2)
    _require_integer("batch_size", batch_size, 1)
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be torch.float32 or torch.float64.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")
    if not -(2**63) <= seed < 2**64:
        raise ValueError("seed must be an integer in [-2**63, 2**64 - 1].")
    if not isinstance(device, (str, torch.device)):
        raise TypeError("device must explicitly select CPU or CUDA.")
    try:
        device = torch.device(device)
    except (RuntimeError, ValueError) as error:
        raise ValueError("device must explicitly select CPU or CUDA.") from error
    if device.type == "cpu":
        if device.index is not None:
            raise ValueError("CPU device must be specified as 'cpu', without an index.")
    elif device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable.")
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {index} is unavailable.")
        device = torch.device("cuda", index)
    else:
        raise ValueError("Only CPU and CUDA devices are supported.")
    return device


def _resolve_density(
    num_spins: int, alpha: float | None, num_constraints: int | None
) -> tuple[float | None, int]:
    if (alpha is None) == (num_constraints is None):
        raise ValueError("Specify exactly one of alpha or num_constraints.")
    if num_constraints is not None:
        _require_integer("num_constraints", num_constraints, 1)
        return None, num_constraints
    if isinstance(alpha, bool) or not isinstance(alpha, Real):
        raise TypeError("alpha must be a finite positive number.")
    alpha = float(alpha)
    if not math.isfinite(alpha) or alpha <= 0 or not math.isfinite(alpha * num_spins):
        raise ValueError("alpha and alpha * num_spins must be finite and positive.")
    return alpha, max(1, math.floor(alpha * num_spins + 0.5))


def _validate_target(planted_spins: torch.Tensor, batch_size: int, num_spins: int) -> None:
    if not isinstance(planted_spins, torch.Tensor):
        raise TypeError("planted_spins must be a tensor with shape [batch_size, num_spins].")
    if planted_spins.shape != (batch_size, num_spins):
        raise ValueError("planted_spins must have shape [batch_size, num_spins].")
    if (
        planted_spins.layout != torch.strided
        or planted_spins.device.type not in ("cpu", "cuda")
        or planted_spins.dtype == torch.bool
        or planted_spins.is_complex()
        or planted_spins.is_quantized
    ):
        raise ValueError("planted_spins must be a real, dense CPU or CUDA tensor of +/-1 values.")
    if not torch.all((planted_spins == -1) | (planted_spins == 1)).item():
        raise ValueError("planted_spins must contain only -1 and +1.")


@torch.no_grad()
def generate_gaussian_sk(
    *, num_spins: int, batch_size: int, device: str | torch.device, dtype: torch.dtype, seed: int
) -> IsingBatch:
    """Sample independent SK instances with off-diagonal variance 1/num_spins.

    All arguments are required. Sampling uses the selected device and dtype,
    with a private seeded generator. No sample centering or variance adjustment
    is applied. Equal seeds do not promise equal instances across devices,
    dtypes, batch shapes, or software versions. No ground-state data are supplied.
    """
    device = _validate_inputs(num_spins, batch_size, device, dtype, seed)
    rng = torch.Generator(device=device).manual_seed(seed)
    with _full_precision(device):
        row, col = torch.triu_indices(num_spins, num_spins, offset=1, device=device)
        values = torch.randn((batch_size, row.numel()), device=device, dtype=dtype, generator=rng)
        values.div_(math.sqrt(num_spins))
        couplings = torch.zeros((batch_size, num_spins, num_spins), device=device, dtype=dtype)
        couplings[:, row, col] = values
        couplings[:, col, row] = values
    return IsingBatch(couplings=couplings)


@torch.no_grad()
def generate_wpe(
    *,
    num_spins: int,
    batch_size: int,
    device: str | torch.device,
    dtype: torch.dtype,
    seed: int,
    alpha: float | None = None,
    num_constraints: int | None = None,
    planted_spins: torch.Tensor | None = None,
) -> WPEBatch:
    """Sample the canonical projected-Gaussian Wishart planted ensemble.

    Supply exactly one of ``alpha`` or ``num_constraints``. Density resolves to
    M = max(1, floor(alpha * num_spins + 0.5)). Gaussian draws are projected
    orthogonal to the all-ones target, scaled by sqrt(N/(N-1)), then gauged to
    the requested target. This has the canonical covariance N/(N-1)(I-tt^T/N).

    By default, independent random +/-1 targets are drawn after the Gaussian
    samples. An explicit [batch_size, num_spins] target is validated, copied to
    the selected device as int8, and never modified or aliased. Its sign changes
    leave the underlying Gaussian draw unchanged for the same seed and shape.

    Construction uses the requested dtype/device with autocast and TF32 off.
    Reference diagnostics use batched float64 reductions there. Promoted factors
    are temporary and released before coupling construction.
    See ``WPEBatch`` for the distinction between the two reference energies.
    Repeated identical calls under identical execution settings are reproducible;
    cross-device, cross-version, cross-dtype, or cross-batch-shape equality is not
    promised. Matmul precision settings are temporarily process-wide; see
    ``_full_precision`` regarding concurrent threads.
    """
    device = _validate_inputs(num_spins, batch_size, device, dtype, seed)
    requested_alpha, num_constraints = _resolve_density(num_spins, alpha, num_constraints)
    if planted_spins is not None:
        _validate_target(planted_spins, batch_size, num_spins)
    rng = torch.Generator(device=device).manual_seed(seed)

    with _full_precision(device):
        w = torch.randn(
            (batch_size, num_spins, num_constraints), device=device, dtype=dtype, generator=rng
        )
        w.sub_(w.mean(dim=1, keepdim=True))
        w.mul_(math.sqrt(num_spins / (num_spins - 1)))
        if planted_spins is None:
            target = torch.randint(
                0, 2, (batch_size, num_spins), device=device, dtype=torch.int8, generator=rng
            )
            target.mul_(2).sub_(1)
        else:
            target = planted_spins.to(device=device, dtype=torch.int8, copy=True)

        # Gauge signs cancel in ||W|| and W^T t, so these use the all-ones gauge.
        w64 = w.to(dtype=torch.float64)
        analytic_energy = -w64.square().sum(dim=(1, 2)) / (2 * num_spins)
        residual = w64.sum(dim=1).abs().amax(dim=1)
        del w64

        couplings = torch.bmm(w, w.transpose(1, 2))
        del w
        couplings.div_(-num_spins)
        couplings.diagonal(dim1=1, dim2=2).zero_()
        # Copy one triangle so symmetry is bitwise exact on every backend.
        row, col = torch.triu_indices(num_spins, num_spins, offset=1, device=device)
        couplings[:, col, row] = couplings[:, row, col]
        del row, col

        # Summing in float64 before exact +/-1 gauge changes gives H_J(target)
        # without allocating a float64 copy of the returned coupling matrix.
        planted_energy = -0.5 * couplings.sum(dim=(1, 2), dtype=torch.float64)
        couplings.mul_(target.unsqueeze(2))
        couplings.mul_(target.unsqueeze(1))

    return WPEBatch(
        couplings=couplings,
        planted_spins=target,
        planted_energy=planted_energy,
        analytic_planted_energy=analytic_energy,
        max_constraint_residual=residual,
        requested_alpha=requested_alpha,
        num_constraints=num_constraints,
        realized_alpha=num_constraints / num_spins,
    )
