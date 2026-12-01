"""Lossless, bounded, every-step flip collection independent of batch retirement."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F

from ._model import _integer


class FlipSink(Protocol):
    """CPU consumer. Chunk arguments are borrowed until write_chunk returns.

    initialize and finalize run on the caller; write_chunk runs on one worker.
    A sink must finish consuming a chunk before returning, or copy its tensors.
    Each chunk's rows are [step, ORIGINAL instance, packed spin byte].
    Metadata contains the complete observation boundaries through that chunk.
    """

    def initialize(self, metadata: dict) -> None: ...

    def write_chunk(
        self, packed: torch.Tensor, times: torch.Tensor, first_step: int, metadata: dict
    ) -> None: ...

    def finalize(self, metadata: dict) -> None: ...


@dataclass(frozen=True)
class FlipRecording:
    """Stream one configuration's flips; WPE recordings end at the first hit.

    Burn-in K excludes transitions 1..K, without resetting the ODE clock.
    chunk_steps controls storage only and never the detection cadence.
    """

    sink: FlipSink
    chunk_steps: int = 5000
    burn_in_steps: int = 500

    def __post_init__(self):
        _integer("chunk_steps", self.chunk_steps, 1)
        _integer("burn_in_steps", self.burn_in_steps, 0)
        if not all(
            callable(getattr(self.sink, name, None))
            for name in ("initialize", "write_chunk", "finalize")
        ):
            raise TypeError("sink must implement initialize, write_chunk, and finalize.")


def pack_flips(mask, weights=None):
    """Pack spin zero into the least significant bit; padding bits are zero."""
    padding = (-mask.shape[-1]) % 8
    values = F.pad(mask, (0, padding)) if padding else mask
    values = values.reshape(*mask.shape[:-1], -1, 8).to(torch.uint8)
    if weights is None:
        weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=mask.device)
    return (values * weights).sum(-1, dtype=torch.uint8)


class _FlipRecorder:
    def __init__(self, config, spins, num_steps):
        if spins.shape[0] != 1:
            raise ValueError("Flip recording supports exactly one configuration.")
        self.config = config
        self.device = spins.device
        self.previous = (spins[0] >= 0).to(torch.int8).mul_(2).sub_(1)
        self.batch_size, self.num_nodes = self.previous.shape
        if max(self.batch_size, self.num_nodes) > 2**31 - 1:
            raise ValueError("Spin and instance IDs must fit int32.")
        self.weights = torch.tensor(
            [1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=self.device
        )
        self.capacity = min(config.chunk_steps, max(0, num_steps - config.burn_in_steps))
        self.start_signs = torch.zeros_like(self.previous)
        self.start_time = torch.full(
            (self.batch_size,), -1.0, device=self.device, dtype=torch.float64
        )
        self.executor = None
        self.buffers = []
        self.futures = [None, None]
        self.slot = self.count = 0
        self.first_step = config.burn_in_steps + 1
        self.transfer_stream = None
        self.writer_error = None
        self.buffer_bytes = 2 * self.capacity * self.batch_size * ((self.num_nodes + 7) // 8 + 8)
        config.sink.initialize(
            {
                "num_nodes": self.num_nodes,
                "batch_size": self.batch_size,
                "burn_in_steps": config.burn_in_steps,
                "initial_signs": self.previous.cpu().clone(),
                "gpu_buffer_bytes": self.buffer_bytes if self.device.type == "cuda" else 0,
                "host_buffer_bytes": self.buffer_bytes,
            }
        )

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if self.executor is not None:
            self.executor.shutdown(wait=True)
        # Also cover queued copies whose consumers exited on an earlier error.
        if self.transfer_stream is not None:
            self.transfer_stream.synchronize()
        if kind is None:
            for future in self.futures:
                if future is not None:
                    future.result()
        return False

    def _allocate(self):
        # Lazy allocation avoids reserving recording buffers during burn-in.
        if self.buffers:
            return
        cuda = self.device.type == "cuda"
        if cuda:
            self.transfer_stream = torch.cuda.Stream(device=self.device)
        for _ in range(2):
            packed = torch.zeros(
                (self.capacity, self.batch_size, (self.num_nodes + 7) // 8),
                dtype=torch.uint8,
                device=self.device,
            )
            times = torch.empty(
                (self.capacity, self.batch_size), dtype=torch.float64, device=self.device
            )
            host_packed = (
                torch.empty_like(packed, device="cpu", pin_memory=True) if cuda else packed
            )
            host_times = torch.empty_like(times, device="cpu", pin_memory=True) if cuda else times
            self.buffers.append((packed, times, host_packed, host_times))
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flip-writer")

    def observe(self, step, signs, clock, ids, hit_step, hit_time, failed):
        signs = signs[0]
        hits = None if hit_step is None else hit_step[0]
        full_batch = ids.numel() == self.batch_size
        if step == self.config.burn_in_steps:
            eligible = (
                torch.ones_like(self.start_time, dtype=torch.bool) if hits is None else hits < 0
            )
            # previous is indexed by original ID, even after active-batch compaction.
            if full_batch:
                self.previous.copy_(signs)
            else:
                self.previous.index_copy_(0, ids, signs)
            self.start_signs.copy_(torch.where(eligible[:, None], self.previous, 0))
            self.start_time.copy_(torch.where(eligible, clock[0], -1.0))
        if step > self.config.burn_in_steps:
            self._allocate()
            previous = self.previous if full_batch else self.previous.index_select(0, ids)
            flips = signs != previous
            if hits is not None:
                active_hits = hits if full_batch else hits.index_select(0, ids)
                flips &= ((active_hits < 0) | (active_hits == step))[:, None]
            packed, times, _, _ = self.buffers[self.slot]
            bits = pack_flips(flips, self.weights)
            if full_batch:
                packed[self.count].copy_(bits)
            else:
                packed[self.count].index_copy_(0, ids, bits)
            times[self.count].copy_(clock[0])
            self.count += 1
        if full_batch:
            self.previous.copy_(signs)
        else:
            self.previous.index_copy_(0, ids, signs)
        if self.count and self.count == self.capacity:
            self.flush(step, clock, hit_step, hit_time, failed)

    def _metadata(self, step, clock, hit_step, hit_time):
        hits = (
            torch.full_like(self.start_time, -1, dtype=torch.int64)
            if hit_step is None
            else hit_step[0]
        )
        hit_times = torch.full_like(self.start_time, -1.0) if hit_time is None else hit_time[0]
        end_step = torch.where(hits >= 0, hits, step)
        end_time = torch.where(hits >= 0, hit_times, clock[0])
        observed = (end_step - self.config.burn_in_steps).clamp_min(0)
        data = {
            "covered_through_step": step,
            "recording_start_signs": self.start_signs,
            "recording_start_step": torch.where(
                self.start_time >= 0, self.config.burn_in_steps, -1
            ),
            "recording_start_time": self.start_time,
            "trajectory_end_step": end_step,
            "trajectory_end_time": end_time,
            "observed_steps": observed,
            "first_hit_step": hits,
            "first_hit_time": hit_times,
        }
        return {
            key: value.to("cpu", copy=True) if isinstance(value, torch.Tensor) else value
            for key, value in data.items()
        }

    def flush(self, step, clock, hit_step, hit_time, failed):
        # Commit only a numerically valid prefix, including for untargeted SK.
        if failed.item():
            raise FloatingPointError("Invalid dynamics or ODE clock in flip recording chunk.")
        if not self.count:
            return
        metadata = self._metadata(step, clock, hit_step, hit_time)
        packed, times, host_packed, host_times = self.buffers[self.slot]
        count, first_step = self.count, self.first_step
        ready = None
        if self.transfer_stream is not None:
            self.transfer_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.transfer_stream):
                host_packed[:count].copy_(packed[:count], non_blocking=True)
                host_times[:count].copy_(times[:count], non_blocking=True)
                ready = self.transfer_stream.record_event()

        def consume():
            # A failed chunk poisons the worker: queued later chunks must never
            # publish a discontinuous prefix, even for a transient I/O failure.
            if self.writer_error is not None:
                raise self.writer_error
            try:
                if ready is not None:
                    ready.synchronize()
                self.config.sink.write_chunk(
                    host_packed[:count], host_times[:count], first_step, metadata
                )
            except BaseException as error:
                self.writer_error = error
                raise

        self.futures[self.slot] = self.executor.submit(consume)
        self.slot = 1 - self.slot
        # Do not reuse either GPU or host storage while its worker still owns it.
        if self.futures[self.slot] is not None:
            self.futures[self.slot].result()
        self.buffers[self.slot][0].zero_()
        self.count = 0
        self.first_step = step + 1

    def finish(self, step, clock, hit_step, hit_time, failed):
        self.flush(step, clock, hit_step, hit_time, failed)
        for future in self.futures:
            if future is not None:
                future.result()
        self.config.sink.finalize(self._metadata(step, clock, hit_step, hit_time))
