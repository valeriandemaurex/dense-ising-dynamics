"""Bounded CPU sparse encoding, atomic chunk commits, and streaming reads."""

import json
import os
from pathlib import Path

import torch

from .._workflow import _jsonable

FORMAT_VERSION = 1
SHARD_BYTES = 64 * 1024**2
DECODE_BYTES = 8 * 1024**2


def _atomic_write(path, write):
    """Publish a closed file exclusively; a failed write leaves only a .pending file."""
    path = Path(path)
    temporary = path.with_name(path.name + ".pending")
    with temporary.open("xb") as stream:
        write(stream)
    os.link(temporary, path)  # Atomic and fails rather than overwriting a destination.
    temporary.unlink()


def save_tensor_file(path, value):
    _atomic_write(path, lambda stream: torch.save(value, stream))


def save_json(path, value):
    data = (json.dumps(_jsonable(value), indent=2, allow_nan=False) + "\n").encode()
    _atomic_write(path, lambda stream: stream.write(data))


def _sparse_blocks(packed, times, first_step, num_nodes):
    batch_size = packed.shape[1]
    rows = packed.reshape(-1, packed.shape[-1])
    # Bound decoded masks and nonzero's index workspace even for all-spin flips.
    block_rows = min(4096, max(1, DECODE_BYTES // num_nodes))
    shifts = torch.arange(8, dtype=torch.uint8)
    for start in range(0, len(rows), block_rows):
        block = rows[start : start + block_rows]
        # Rare activity needs only a packed-byte scan; never expand quiet rows.
        active_rows = block.any(dim=-1).nonzero().flatten()
        if not len(active_rows):
            continue
        block = block[active_rows]
        mask = ((block.unsqueeze(-1) >> shifts) & 1).flatten(1)[:, :num_nodes]
        indices = mask.nonzero()
        if not len(indices):
            continue
        active, counts = torch.unique_consecutive(indices[:, 0], return_counts=True)
        global_rows = active_rows[active] + start
        yield {
            "instance": (global_rows % batch_size).to(torch.int32),
            "step": global_rows // batch_size + first_step,
            "time": times.reshape(-1)[global_rows],
            "counts": counts,
            "spin": indices[:, 1].to(torch.int32),
        }


class SparseFlipWriter:
    """One worker writes bounded shards; publishing the directory commits a whole chunk.

    Uncommitted directories are ignored by readers. No in-memory list grows
    with run length. shard_bytes is configurable here for small correctness tests.
    """

    def __init__(self, directory, *, shard_bytes=SHARD_BYTES):
        self.directory = Path(directory)
        self.chunks = self.directory / "chunks"
        self.chunks.mkdir(exist_ok=False)
        if shard_bytes < 1:
            raise ValueError("shard_bytes must be positive.")
        self.shard_bytes = shard_bytes
        self.chunk_count = 0
        self.output_bytes = 0
        self.num_nodes = None

    def initialize(self, metadata):
        self.num_nodes = metadata["num_nodes"]
        path = self.directory / "initial.pt"
        save_tensor_file(path, {"format_version": FORMAT_VERSION, **metadata})
        self.output_bytes += path.stat().st_size

    def write_chunk(self, packed, times, first_step, metadata):
        name = f"{self.chunk_count:08d}"
        pending = self.chunks / f".{name}.pending"
        pending.mkdir(exist_ok=False)
        parts, payload_bytes, shard_count = [], 0, 0

        def emit():
            nonlocal parts, payload_bytes, shard_count
            if not parts:
                return
            data = {key: torch.cat([part[key] for part in parts]) for key in parts[0]}
            counts = data.pop("counts")
            data["offsets"] = torch.cat((torch.zeros(1, dtype=torch.int64), counts.cumsum(0)))
            data["format_version"] = FORMAT_VERSION
            path = pending / f"events-{shard_count:06d}.pt"
            save_tensor_file(path, data)
            self.output_bytes += path.stat().st_size
            shard_count += 1
            parts, payload_bytes = [], 0

        for part in _sparse_blocks(packed, times, first_step, self.num_nodes):
            size = sum(value.numel() * value.element_size() for value in part.values())
            if parts and payload_bytes + size > self.shard_bytes:
                emit()
            parts.append(part)
            payload_bytes += size
            if payload_bytes >= self.shard_bytes:
                emit()
        emit()
        path = pending / "observation.pt"
        save_tensor_file(
            path,
            {
                "format_version": FORMAT_VERSION,
                "first_step": first_step,
                "last_step": first_step + len(packed) - 1,
                "shard_count": shard_count,
                **metadata,
            },
        )
        self.output_bytes += path.stat().st_size
        # The run directory is exclusively owned, so this destination cannot be
        # created by another writer. Never replace an existing committed chunk.
        destination = self.chunks / name
        if destination.exists():
            raise FileExistsError(destination)
        pending.rename(destination)
        self.chunk_count += 1

    def finalize(self, metadata):
        path = self.directory / "observation.pt"
        save_tensor_file(path, {"format_version": FORMAT_VERSION, **metadata})
        self.output_bytes += path.stat().st_size


def _load(path):
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if data.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"Unsupported flip format: {path}")
    return data


def _committed(directory):
    directory = Path(directory)
    chunks = directory / "chunks"
    # Generation can fail after config.json is published but before the writer
    # creates chunks/. Such an existing run has no published observation prefix.
    if directory.is_dir() and not chunks.exists():
        return []
    return sorted(
        path
        for path in chunks.iterdir()
        if path.is_dir() and path.name.isdigit()
    )


def iter_flip_chunks(directory):
    """Yield CPU sparse event shards, ordered by step then original instance ID.

    Group g owns spin[offsets[g]:offsets[g+1]]. Empty chunks are represented
    by observation metadata, not artificial zero-flip events. Pending chunks
    are ignored; a missing shard in a committed chunk is an error.
    """
    for chunk in _committed(directory):
        metadata = _load(chunk / "observation.pt")
        for index in range(metadata["shard_count"]):
            yield _load(chunk / f"events-{index:06d}.pt")


def read_observation(directory):
    """Read final boundaries, or the latest committed prefix of an interrupted run.

    Completion is indicated separately by complete.json. With no committed
    chunk or final boundaries, there is no published observation window.
    """
    directory = Path(directory)
    if (directory / "observation.pt").exists():
        return _load(directory / "observation.pt")
    chunks = _committed(directory)
    return _load(chunks[-1] / "observation.pt") if chunks else None
