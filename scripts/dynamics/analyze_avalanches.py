"""Measure avalanche windows and size distributions from completed activity runs.

Pass explicit recording directories; --dry-run checks metadata without reading
event shards or creating outputs. Analysis never writes into an input recording.
"""

import argparse
import csv
import gzip
import hashlib
import json
import platform
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch

from dense_ising_dynamics._workflow import run_location, write_json
from dense_ising_dynamics.activity import iter_flip_chunks, read_observation
from dense_ising_dynamics.activity.artifacts import FORMAT_VERSION
from dense_ising_dynamics.activity.avalanches import (
    group_avalanches,
    paired_waits,
    select_window,
    size_distribution,
)


@dataclass(frozen=True)
class Source:
    source_id: int
    path: Path
    metadata: dict
    completion: dict
    observation: dict
    config_sha256: str

    @property
    def config(self):
        return self.metadata["config"]


def _compatibility(metadata):
    """Compare scientific settings, excluding seeds, batch size and storage choices."""
    c = metadata["config"]
    names = (
        "ensemble",
        "dtype",
        "chi",
        "kappa",
        "gamma",
        "delta",
        "eta",
        "zeta",
        "rho",
        "integrator",
        "burn_in_steps",
        "num_steps",
    )
    settings = {name: c[name] for name in names}
    settings["integrator_settings"] = metadata["integrator_settings"]
    settings["conventions"] = metadata["conventions"]
    if c["ensemble"] == "wpe":
        for name in (
            "alpha",
            "energy_tolerance",
            "stop_mode",
            "time_metric",
            "stop_check_interval",
        ):
            settings[name] = c[name]
        if c["stop_mode"] == "fraction":
            settings["stop_fraction"] = c["stop_fraction"]
    return settings


def inspect_inputs(paths):
    """Validate completed inputs and pooling compatibility without reading events."""
    paths = [Path(path).resolve(strict=True) for path in paths]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate recording directories are not allowed.")
    if not paths:
        raise ValueError("Provide at least one activity recording.")
    groups = defaultdict(list)
    for source_id, path in enumerate(sorted(paths)):
        raw = (path / "config.json").read_bytes()
        metadata = json.loads(raw)
        completion = json.loads((path / "complete.json").read_text())
        if (
            metadata.get("format_version") != FORMAT_VERSION
            or completion.get("format_version") != FORMAT_VERSION
            or completion.get("status") != "complete"
            or not (path / "observation.pt").is_file()
        ):
            raise ValueError(f"A completed activity recording is required: {path}")
        chunk_count = completion.get("committed_chunks")
        if type(chunk_count) is not int or chunk_count < 0:
            raise ValueError(f"Invalid committed chunk count: {path}")
        chunks = sorted(
            chunk.name
            for chunk in (path / "chunks").iterdir()
            if chunk.is_dir() and chunk.name.isdigit()
        )
        if chunks != [f"{index:08d}" for index in range(chunk_count)]:
            raise ValueError(f"Missing or unexpected committed event chunks: {path}")
        c = metadata["config"]
        for name in ("num_nodes", "batch_size"):
            if type(c[name]) is not int or c[name] < 1:
                raise ValueError(f"Invalid {name} in recording: {path}")
        observation = read_observation(path)
        if observation["covered_through_step"] != completion["executed_steps"]:
            raise ValueError(f"Final observation does not match completion: {path}")
        for name, dtype in (
            ("recording_start_time", torch.float64),
            ("trajectory_end_time", torch.float64),
            ("observed_steps", torch.int64),
            ("first_hit_step", torch.int64),
        ):
            value = observation[name]
            if value.shape != (c["batch_size"],) or value.dtype != dtype:
                raise ValueError(f"Invalid observation field {name}: {path}")
        start = observation["recording_start_time"]
        end = observation["trajectory_end_time"]
        observed = observation["observed_steps"]
        if (
            not start.isfinite().all()
            or not end.isfinite().all()
            or (end < 0).any()
            or (observed < 0).any()
            or ((start < 0) & (start != -1)).any()
            or ((start < 0) & (observed != 0)).any()
            or ((start >= 0) & (end < start)).any()
        ):
            raise ValueError(f"Invalid observation boundaries: {path}")
        source = Source(
            source_id, path, metadata, completion, observation, hashlib.sha256(raw).hexdigest()
        )
        signature = _compatibility(metadata)
        peers = groups[c["num_nodes"]]
        if peers and _compatibility(peers[0].metadata) != signature:
            raise ValueError(f"Incompatible recordings at N={c['num_nodes']}: {path}")
        peers.append(source)
    return dict(sorted(groups.items()))


def load_trajectories(source):
    """Join shards per original instance while retaining stored float64 ODE times."""
    batch = source.config["batch_size"]
    times, spins = [[] for _ in range(batch)], [[] for _ in range(batch)]
    for shard in iter_flip_chunks(source.path):
        counts = shard["offsets"].diff()
        if (
            shard["time"].dtype != torch.float64
            or shard["time"].shape != shard["instance"].shape
            or len(counts) != len(shard["instance"])
            or int(shard["offsets"][0]) != 0
            or int(shard["offsets"][-1]) != len(shard["spin"])
            or (counts <= 0).any()
            or (shard["instance"] < 0).any()
            or (shard["instance"] >= batch).any()
        ):
            raise ValueError(f"Invalid sparse event shard: {source.path}")
        instance = torch.repeat_interleave(shard["instance"].long(), counts)
        time = torch.repeat_interleave(shard["time"], counts)
        order = instance.argsort(stable=True)
        time, spin = time[order], shard["spin"][order].long()
        offset = 0
        for instance_id, count in enumerate(torch.bincount(instance, minlength=batch).tolist()):
            if count:
                times[instance_id].append(time[offset : offset + count])
                spins[instance_id].append(spin[offset : offset + count])
            offset += count
    observation = source.observation
    for instance_id in range(batch):
        time = (
            torch.cat(times[instance_id])
            if times[instance_id]
            else torch.empty(0, dtype=torch.float64)
        )
        spin = (
            torch.cat(spins[instance_id])
            if spins[instance_id]
            else torch.empty(0, dtype=torch.int64)
        )
        start = float(observation["recording_start_time"][instance_id])
        end = float(observation["trajectory_end_time"][instance_id])
        if (start < 0 and len(time)) or (len(time) and ((time <= start) | (time > end)).any()):
            raise ValueError(f"Events outside observation window: {source.path}, {instance_id}")
        yield {
            "source_id": source.source_id,
            "instance_id": instance_id,
            "start": start if start >= 0 else None,
            "end": end,
            "observed_steps": int(observation["observed_steps"][instance_id]),
            "first_hit_step": int(observation["first_hit_step"][instance_id]),
            "time": time,
            "spin": spin,
        }


def _write_rows(path, fields, rows):
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "xt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze_size(num_spins, sources, directory):
    trajectories = [trajectory for source in sources for trajectory in load_trajectories(source)]
    pairs, censored = [], []
    for trajectory in trajectories:
        other, same, excluded = paired_waits(trajectory["time"], trajectory["spin"])
        pairs.append((other, same))
        censored.append(excluded)
    paired_count = sum(len(other) for other, _ in pairs)
    try:
        window, curve = select_window(pairs)
    except ValueError as error:
        raise ValueError(f"N={num_spins}: {error}") from error
    pair_counts = [len(other) for other, _ in pairs]
    del pairs
    directory.mkdir(exist_ok=False)
    _write_rows(
        directory / "window_cdf.csv",
        curve.keys(),
        (
            dict(zip(curve, values, strict=True))
            for values in zip(*(value.tolist() for value in curve.values()), strict=True)
        ),
    )
    instance_rows, sizes = [], []
    fields = (
        "source_id",
        "instance_id",
        "component",
        "distinct_spins",
        "flip_count",
        "first_time",
        "last_time",
        "duration",
        "boundary_flag",
    )
    with gzip.open(directory / "avalanches.csv.gz", "xt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for trajectory, count, excluded in zip(trajectories, pair_counts, censored, strict=True):
            components = group_avalanches(
                trajectory["time"],
                trajectory["spin"],
                window,
                num_spins=num_spins,
                start=trajectory["start"] if trajectory["start"] is not None else trajectory["end"],
                end=trajectory["end"],
            )
            identity = {key: trajectory[key] for key in ("source_id", "instance_id")}
            values = [
                components[key].tolist()
                for key in (
                    "size",
                    "flips",
                    "first",
                    "last",
                    "duration",
                    "boundary",
                )
            ]
            writer.writerows(
                identity | dict(zip(fields[2:], (index, *values), strict=True))
                for index, values in enumerate(zip(*values, strict=True))
            )
            instance_rows.append(
                identity
                | {
                    "recording_start_time": trajectory["start"],
                    "trajectory_end_time": trajectory["end"],
                    "observed_steps": trajectory["observed_steps"],
                    "first_hit_step": trajectory["first_hit_step"],
                    "flips": len(trajectory["time"]),
                    "paired_waits": count,
                    **excluded,
                    "avalanches": len(components["size"]),
                }
            )
            sizes.append(components["size"])
    distribution = size_distribution(torch.cat(sizes), num_spins=num_spins)
    _write_rows(directory / "instances.csv", instance_rows[0].keys(), instance_rows)
    _write_rows(
        directory / "size_probabilities.csv",
        ("size", "count", "probability"),
        (
            {"size": i + 1, "count": count, "probability": probability}
            for i, (count, probability) in enumerate(
                zip(
                    distribution["counts"].tolist(),
                    distribution["probability"].tolist(),
                    strict=True,
                )
            )
        ),
    )
    _write_rows(
        directory / "binned_distribution.csv", distribution["bins"][0].keys(), distribution["bins"]
    )
    summary = {
        "num_spins": num_spins,
        "recordings": len(sources),
        "instances": len(trajectories),
        "flips": sum(row["flips"] for row in instance_rows),
        "paired_waits": paired_count,
        "window": window,
        "avalanches": distribution["total"],
        "singletons": int(distribution["counts"][0]),
    }
    write_json(directory / "summary.json", summary)
    return summary, distribution


def plot_distributions(distributions, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for size, distribution in distributions.items():
        bins = [row for row in distribution["bins"] if row["count"]]
        ax.loglog(
            [row["plot_size"] for row in bins],
            [row["probability_density"] for row in bins],
            marker="o",
            markersize=3,
            label=f"N={size}",
        )
    ax.set(xlabel="Avalanche size (distinct spins)", ylabel="Probability per integer size")
    ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(args, *, project_root=None):
    groups = inspect_inputs(args.recordings)
    location, provenance = run_location(
        args, project_root=project_root, experiment="avalanche_analysis"
    )
    sources = [source for group in groups.values() for source in group]
    if any(location.is_relative_to(source.path) for source in sources):
        raise ValueError("Analysis outputs must be outside every input recording.")
    preview = {
        "output_directory": str(location),
        "sizes": {
            str(size): {
                "recordings": len(group),
                "instances": sum(source.config["batch_size"] for source in group),
            }
            for size, group in groups.items()
        },
    }
    print(json.dumps(preview, indent=2), flush=True)
    if args.dry_run:
        return location
    location.mkdir(parents=True, exist_ok=False)
    write_json(
        location / "config.json",
        {
            "format_version": 1,
            "provenance": provenance,
            "environment": {
                "python": sys.version,
                "pytorch": str(torch.__version__),
                "platform": platform.platform(),
            },
            "sources": [
                {
                    "source_id": source.source_id,
                    "path": str(source.path),
                    "config_sha256": source.config_sha256,
                    "metadata": source.metadata,
                    "completion": source.completion,
                }
                for source in sources
            ],
            "conventions": {
                "time": "stored float64 ODE endpoint time; observation (start, end]",
                "window": "smallest maximizer of pooled paired F_other - F_same",
                "links": "different spins with time separation <= window; transitive components",
                "size": "distinct participating spins; retain singleton and boundary components",
                "pooling": "event-weighted paired waits; component-weighted size distribution",
                "binning": "individual sizes 1..10, then 10 integer bins per decade",
                "exponent_fit": "not performed",
            },
        },
    )
    summaries, distributions = [], {}
    try:
        for size, group in groups.items():
            summary, distribution = analyze_size(size, group, location / f"N{size}")
            summaries.append(summary)
            distributions[size] = distribution
            print(
                f"N={size}: window={summary['window']:g}, avalanches={summary['avalanches']}",
                flush=True,
            )
        if args.plots:
            plot_distributions(distributions, location / "size_distributions.png")
        write_json(location / "summary.json", {"status": "complete", "sizes": summaries})
    except Exception as error:
        write_json(location / "failed.json", {"status": "failed", "error": str(error)})
        raise
    print(f"Saved avalanche analysis: {location}", flush=True)
    return location


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path, nargs="+")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--branch-label")
    parser.add_argument("--run-name")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True)
    return run(parser.parse_args(argv), project_root=Path(__file__).resolve().parents[2])


if __name__ == "__main__":
    main()
