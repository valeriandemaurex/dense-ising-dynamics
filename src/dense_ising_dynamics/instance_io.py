"""Lossless, opt-in instance archives, independent of solver outputs."""

import json
import os
from pathlib import Path

import torch

from .instances import IsingBatch, WPEBatch

__all__ = ["load_instances", "save_instances"]

FORMAT_VERSION = 1
PACKING = "strict_upper_triangle_row_major"
WPE_TENSORS = (
    "planted_spins",
    "planted_energy",
    "analytic_planted_energy",
    "max_constraint_residual",
)
WPE_SCALARS = ("requested_alpha", "num_constraints", "realized_alpha")


def storage_preview(enabled, sizes, batch_size, dtype):
    """Raw packed payload, excluding metadata and serialization overhead."""
    itemsize = torch.empty((), dtype=dtype, device="cpu").element_size()
    per_size = {str(n): batch_size * n * (n - 1) // 2 * itemsize for n in sizes}
    return {
        "save_couplings": enabled,
        "packed_coupling_bytes_per_size": per_size,
        "total_packed_coupling_bytes": sum(per_size.values()) if enabled else 0,
    }


def save_instances(directory, batch):
    """Save one CPU packed tensor file per instance; never overwrite a directory.

    Temporary storage is bounded by one instance plus CPU triangle indices.
    A manifest is published only after every instance file has been closed.
    WPE planting data describe the original returned couplings, without recomputation.
    """
    if not isinstance(batch, IsingBatch):
        raise TypeError("batch must be IsingBatch or WPEBatch.")
    j = batch.couplings
    if (
        j.layout != torch.strided
        or j.ndim != 3
        or j.shape[1] != j.shape[2]
        or j.shape[0] < 1
        or j.shape[1] < 2
        or j.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("Couplings must be float32/float64 [B,N,N], B >= 1, N >= 2.")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    b, n, _ = j.shape
    row, col = torch.triu_indices(n, n, offset=1, device="cpu")
    wpe = isinstance(batch, WPEBatch)
    for i in range(b):
        matrix = j[i].detach().cpu()
        if (
            not torch.isfinite(matrix).all()
            or not torch.equal(matrix, matrix.T)
            or torch.count_nonzero(matrix.diagonal())
        ):
            raise ValueError("Couplings must be finite, exactly symmetric, and zero diagonal.")
        data = {"instance_id": i, "upper_triangle": matrix[row, col]}
        if wpe:
            data.update(
                {name: getattr(batch, name)[i].detach().cpu().clone() for name in WPE_TENSORS}
            )
        with (directory / f"instance_{i:06d}.pt").open("xb") as stream:
            torch.save(data, stream)
        del matrix, data
    manifest = {
        "format_version": FORMAT_VERSION,
        "ensemble": "wpe" if wpe else "gaussian_sk",
        "num_spins": n,
        "batch_size": b,
        "dtype": str(j.dtype).removeprefix("torch."),
        "packing": PACKING,
        "instance_ids": list(range(b)),
        "energy_convention": "-0.5 * s.T @ J @ s; no external field",
    }
    if wpe:
        manifest.update({name: getattr(batch, name) for name in WPE_SCALARS})
    pending = directory / "manifest.json.pending"
    with pending.open("x") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    os.link(pending, directory / "manifest.json")
    pending.unlink()


def load_instances(directory, device="cpu"):
    """Reconstruct an original-order dense batch, retaining the stored dtype.

    The full dense batch is allocated on ``device``; files and triangle indices
    are read on CPU one instance at a time. Only completed archives are accepted.
    """
    directory = Path(directory)
    try:
        manifest = json.loads((directory / "manifest.json").read_text())
    except (OSError, ValueError) as error:
        raise ValueError("Missing or invalid instance manifest; archive is incomplete.") from error
    if (
        not isinstance(manifest, dict)
        or manifest.get("format_version") != FORMAT_VERSION
        or manifest.get("packing") != PACKING
        or manifest.get("ensemble") not in ("gaussian_sk", "wpe")
        or manifest.get("dtype") not in ("float32", "float64")
    ):
        raise ValueError("Unsupported instance archive format.")
    b, n = manifest.get("batch_size"), manifest.get("num_spins")
    if (
        type(b) is not int
        or type(n) is not int
        or b < 1
        or n < 2
        or manifest.get("instance_ids") != list(range(b))
    ):
        raise ValueError("Invalid instance dimensions or ordering.")
    paths = [directory / f"instance_{i:06d}.pt" for i in range(b)]
    if not all(path.is_file() for path in paths):
        raise ValueError("Incomplete instance archive: missing instance file.")
    dtype = getattr(torch, manifest["dtype"])
    couplings = torch.zeros((b, n, n), dtype=dtype, device=device)
    row, col = torch.triu_indices(n, n, offset=1, device="cpu")
    wpe = manifest["ensemble"] == "wpe"
    metadata = {name: [] for name in WPE_TENSORS}
    for i, path in enumerate(paths):
        try:
            data = torch.load(path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, EOFError) as error:
            raise ValueError(f"Unreadable instance file: {path.name}.") from error
        upper = data.get("upper_triangle") if isinstance(data, dict) else None
        if (
            not isinstance(upper, torch.Tensor)
            or upper.layout != torch.strided
            or upper.shape != (n * (n - 1) // 2,)
            or upper.dtype != dtype
            or data.get("instance_id") != i
            or not torch.isfinite(upper).all()
        ):
            raise ValueError(f"Invalid packed couplings in {path.name}.")
        matrix = (
            couplings[i]
            if couplings.device.type == "cpu"
            else torch.zeros((n, n), dtype=dtype, device="cpu")
        )
        matrix[row, col] = upper
        matrix[col, row] = upper
        if couplings.device.type != "cpu":
            couplings[i].copy_(matrix)
        if wpe:
            for name in WPE_TENSORS:
                value = data.get(name)
                spins = name == "planted_spins"
                if (
                    not isinstance(value, torch.Tensor)
                    or value.layout != torch.strided
                    or value.shape != ((n,) if spins else ())
                    or value.dtype != (torch.int8 if spins else torch.float64)
                    or not torch.isfinite(value).all()
                    or (spins and not ((value == -1) | (value == 1)).all())
                ):
                    raise ValueError(f"Invalid {name} in {path.name}.")
                metadata[name].append(value)
        del matrix, data, upper
    if not wpe:
        return IsingBatch(couplings)
    if any(name not in manifest for name in WPE_SCALARS):
        raise ValueError("Missing WPE generation metadata.")
    return WPEBatch(
        couplings=couplings,
        **{name: torch.stack(values).to(device) for name, values in metadata.items()},
        **{name: manifest[name] for name in WPE_SCALARS},
    )
