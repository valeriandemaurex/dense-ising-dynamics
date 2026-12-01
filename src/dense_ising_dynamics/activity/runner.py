"""Run one baseline configuration and save flip records, without analysis."""

import json
import platform
import sys
from dataclasses import asdict
from time import perf_counter

import torch

from .._workflow import _jsonable, run_location
from ..dynamics import FlipRecording, search
from ..instance_io import save_instances, storage_preview
from ..instances import generate_gaussian_sk, generate_wpe
from ..scaling._progress import progress_display
from .artifacts import FORMAT_VERSION, SparseFlipWriter, save_json
from .config import resolve


def preview(config, resolved=None, *, project_root=None, location=None):
    r = resolve(config) if resolved is None else resolved
    if location is None:
        location, _ = run_location(
            config, project_root=project_root, experiment="baseline_activity"
        )
    capacity = min(config.chunk_steps, max(0, config.num_steps - config.burn_in_steps))
    buffer_bytes = 2 * capacity * config.batch_size * ((config.num_nodes + 7) // 8 + 8)
    payload = {
        **storage_preview(config.save_couplings, (config.num_nodes,), config.batch_size, r.dtype),
        "config": config,
        "device": str(r.device),
        "dtype": str(r.dtype),
        "resolved_seeds": {k: r.seeds[k] for k in ("instance", "initialization")},
        "integrator_settings": asdict(r.integrator),
        "output_directory": str(location),
        "first_recorded_step": config.burn_in_steps + 1,
        "gpu_buffer_bytes": buffer_bytes if r.device.type == "cuda" else 0,
        "host_buffer_bytes": buffer_bytes,
        "buffer_memory_note": "Additional bounded sparse workspace; excludes dense dynamics state",
        "measurements": "every-step flips; endpoint float64 ODE times; no analysis",
        "stopping": {
            "mode": config.stop_mode,
            "metric": config.time_metric,
            "fraction": config.stop_fraction,
            "per_instance": "first solution hit",
        }
        if config.ensemble == "wpe"
        else "Full step budget; no energy evaluations",
    }
    print(json.dumps(_jsonable(payload), indent=2, allow_nan=False), flush=True)
    return payload


def search_arguments(config, resolved, batch):
    """Resolve numerical and stopping settings for flip collection."""
    arguments = {
        "model": resolved.model,
        "integrator": resolved.integrator,
        "num_steps": config.num_steps,
        "seed": resolved.seeds["initialization"],
        "accumulate_time": True,
        "compute_energy": config.ensemble == "wpe",
        "progress_interval_seconds": config.progress_interval_seconds,
    }
    if config.ensemble == "wpe":
        arguments.update(
            target_energy=batch.planted_energy,
            energy_tolerance=config.energy_tolerance,
            stop_fraction=config.stop_fraction if config.stop_mode == "fraction" else None,
            time_metric=config.time_metric,
            stop_check_interval=config.stop_check_interval,
            retirement_interval=config.retirement_interval,
            stop_when_all_solved=True,
        )
    return arguments


def generate_batch(config, resolved):
    arguments = {
        "num_spins": config.num_nodes,
        "batch_size": config.batch_size,
        "device": resolved.device,
        "dtype": resolved.dtype,
        "seed": resolved.seeds["instance"],
    }
    if config.ensemble == "wpe":
        return generate_wpe(**arguments, alpha=config.alpha)
    return generate_gaussian_sk(**arguments)


def run(config, *, project_root=None):
    r = resolve(config)
    location, provenance = run_location(
        config, project_root=project_root, experiment="baseline_activity"
    )
    preview(config, r, location=location)
    location.mkdir(parents=True, exist_ok=False)
    save_json(
        location / "config.json",
        {
            "format_version": FORMAT_VERSION,
            "config": config,
            "provenance": provenance,
            "resolved_seeds": {k: r.seeds[k] for k in ("instance", "initialization")},
            "integrator_settings": asdict(r.integrator),
            "conventions": {
                "sign": "+1 for s >= 0; -1 otherwise",
                "spin_and_instance_ids": "zero-based",
                "flip": "sign change from step k-1 to k, timestamped at endpoint t[k]",
                "burn_in": "exclude transitions 1..K; retain transition K to K+1",
                "wpe_window": "through first hit inclusive; including detection during burn-in",
                "success": "discrete energy minus planted energy < energy_tolerance",
            },
            "environment": {
                "python": sys.version,
                "pytorch": str(torch.__version__),
                "platform": platform.platform(),
                "device": str(r.device),
                "dtype": str(r.dtype),
                "cuda_runtime": torch.version.cuda,
                "device_name": torch.cuda.get_device_name(r.device)
                if r.device.type == "cuda"
                else platform.machine(),
            },
        },
    )
    start = perf_counter()
    try:
        batch = generate_batch(config, r)
        if config.save_couplings:
            save_instances(location / "instances", batch)
        sink = SparseFlipWriter(location)
        if r.device.type == "cuda":
            torch.cuda.synchronize(r.device)
        start = perf_counter()
        with progress_display(config, config.num_nodes, config.num_steps) as callback:
            result = search(
                batch.couplings,
                **search_arguments(config, r, batch),
                flip_recording=FlipRecording(sink, config.chunk_steps, config.burn_in_steps),
                progress_callback=callback,
            )
        if r.device.type == "cuda":
            torch.cuda.synchronize(r.device)
        completion = {
            "format_version": FORMAT_VERSION,
            "status": "complete",
            "executed_steps": result.executed_steps,
            "stop_reason": result.stop_reason,
            "collection_wall_seconds": perf_counter() - start,
            "committed_chunks": sink.chunk_count,
            "recording_bytes": sink.output_bytes,
        }
        save_json(location / "complete.json", completion)
    except BaseException as error:
        try:
            save_json(
                location / "failed.json",
                {
                    "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                    "error_type": type(error).__name__,
                    "message": str(error),
                },
            )
        except OSError as marker_error:
            # A full or unavailable filesystem must not hide the original failure.
            error.add_note(f"Could not write failed.json: {marker_error}")
        raise
    print(f"Saved flip recording: {location}", flush=True)
    return location
