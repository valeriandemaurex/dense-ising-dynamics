"""Batched Ising energy shared by search and sampled recording."""

import torch


def quadratic_energy(couplings: torch.Tensor, spins: torch.Tensor) -> torch.Tensor:
    """Return -s.T J s / 2 as [C,B], with J [B,N,N] and spins [C,B,N].

    Callers prepare couplings once in the energy dtype on the simulation device.
    Configuration columns share each coupling matrix; J is never expanded over C.
    Discrete callers must form signs before this function converts spin precision.
    """
    columns = spins.permute(1, 2, 0).to(dtype=couplings.dtype)
    fields = torch.bmm(couplings, columns)
    return (-0.5 * (columns * fields).sum(dim=1)).transpose(0, 1)
