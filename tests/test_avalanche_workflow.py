"""Analysis of complete synthetic activity recordings with independent event truth."""

import csv
import gzip
import importlib.util
import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dense_ising_dynamics.activity import RunConfig
from dense_ising_dynamics.activity.artifacts import SparseFlipWriter
from dense_ising_dynamics.activity.config import resolve
from dense_ising_dynamics.dynamics import FlipRecording
from dense_ising_dynamics.dynamics._flips import _FlipRecorder

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/dynamics/analyze_avalanches.py"
SPEC = importlib.util.spec_from_file_location("avalanche_cli_tests", SCRIPT)
analysis = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = analysis
SPEC.loader.exec_module(analysis)


def recording(path, *, chunk_steps=3, seed=0, gamma=0.001, sparse=False):
    path.mkdir()
    config = RunConfig(
        num_nodes=4,
        batch_size=3,
        num_steps=8,
        dtype="float64",
        device="cpu",
        gamma=gamma,
        instance_seed=seed,
        integrator="adaptive",
        burn_in_steps=1,
        chunk_steps=chunk_steps,
        stop_mode="budget",
        show_progress=False,
    )
    (path / "config.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "config": asdict(config),
                "integrator_settings": asdict(resolve(config).integrator),
                "conventions": {},
            }
        )
    )
    sink = SparseFlipWriter(path, shard_bytes=32)
    state = torch.ones((1, 3, 4), dtype=torch.float64)
    clock = torch.zeros((1, 3), dtype=torch.float64)
    hits = torch.full((1, 3), -1, dtype=torch.int64)
    hit_time = torch.full_like(clock, -1)
    ids = torch.arange(3)
    failed = torch.tensor(False)
    changes = {1: [3], 2: [0], 3: [1], 4: [0], 5: [1, 2], 6: [0], 7: [2], 8: [1]}
    dt = [0.2, 0.5, 0.25, 1.0, 0.25, 1.0, 0.25, 0.5]
    expected = []
    with _FlipRecorder(FlipRecording(sink, chunk_steps, 1), state, 8) as recorder:
        for step in range(9):
            if step:
                clock += dt[step - 1]
                changed = changes[step] if not sparse or step <= 5 else []
                state[0, 0, changed] *= -1
                if 1 < step <= 7:
                    expected.extend((float(clock[0, 0]), spin) for spin in changed)
            if step == 1:
                hits[0, 1], hit_time[0, 1] = 1, clock[0, 1]
            if step == 7:
                hits[0, 0], hit_time[0, 0] = 7, clock[0, 0]
            recorder.observe(
                step, (state >= 0).to(torch.int8) * 2 - 1, clock, ids, hits, hit_time, failed
            )
        recorder.finish(8, clock, hits, hit_time, failed)
    (path / "complete.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "status": "complete",
                "executed_steps": 8,
                "committed_chunks": sink.chunk_count,
            }
        )
    )
    return expected


def options(tmp_path, paths, **changes):
    return SimpleNamespace(
        **(
            {
                "recordings": paths,
                "output_root": tmp_path / "outputs",
                "branch_label": "test",
                "run_name": "analysis",
                "dry_run": False,
                "plots": False,
            }
            | changes
        )
    )


def rows(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        return list(csv.DictReader(stream))


def direct_reference(events, window):
    groups = [{i} for i in range(len(events))]
    for i, (time, spin) in enumerate(events):
        for j, (other_time, other_spin) in enumerate(events):
            if spin != other_spin and abs(time - other_time) <= window:
                a = next(group for group in groups if i in group)
                b = next(group for group in groups if j in group)
                if a is not b:
                    a.update(b)
                    groups.remove(b)
    return sorted(groups, key=lambda group: (min(events[i][0] for i in group), min(group)))


def direct_waits(events):
    pairs = []
    for time, spin in events:
        other = [t - time for t, s in events if s != spin and t >= time]
        same = [t - time for t, s in events if s == spin and t > time]
        if other and same:
            pairs.append((min(other), min(same)))
    return pairs


def test_shards_pooling_boundaries_and_catalogue(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    expected = [recording(a, chunk_steps=2), recording(b, chunk_steps=5, seed=42, sparse=True)]
    groups = analysis.inspect_inputs([b, a])
    assert [source.path for source in groups[4]] == [a, b]
    for source, events in zip(groups[4], expected, strict=True):
        loaded = list(analysis.load_trajectories(source))
        assert list(zip(loaded[0]["time"].tolist(), loaded[0]["spin"].tolist())) == events
        assert loaded[1]["start"] is None  # Solved during excluded burn-in.
        assert len(loaded[1]["time"]) == len(loaded[2]["time"]) == 0
        assert loaded[0]["end"] == pytest.approx(3.45)
    # Select the window independently from every eligible event, not instance averages.
    pairs = [pair for events in expected for pair in direct_waits(events)]
    candidates = sorted({value for pair in pairs for value in pair})
    window = max(
        candidates,
        key=lambda value: sum(a <= value for a, _ in pairs) - sum(b <= value for _, b in pairs),
    )
    location = analysis.run(options(tmp_path, [b, a], plots=True), project_root=ROOT)
    summary = json.loads((location / "summary.json").read_text())["sizes"][0]
    assert summary["window"] == window
    assert summary["paired_waits"] == len(pairs)
    assert summary["instances"] == 6
    assert summary["flips"] == sum(map(len, expected))
    catalogue = rows(location / "N4/avalanches.csv.gz")
    count_by_size = [0] * 4
    for source_id, events in enumerate(expected):
        reference = direct_reference(events, window)
        actual = [row for row in catalogue if int(row["source_id"]) == source_id]
        assert len(actual) == len(reference)
        for row, members in zip(actual, reference, strict=True):
            size = len({events[i][1] for i in members})
            count_by_size[size - 1] += 1
            assert int(row["instance_id"]) == 0
            assert int(row["distinct_spins"]) == size
            assert int(row["flip_count"]) == len(members)
            assert float(row["first_time"]) == min(events[i][0] for i in members)
            assert float(row["last_time"]) == max(events[i][0] for i in members)
    raw = rows(location / "N4/size_probabilities.csv")
    assert [int(row["count"]) for row in raw] == count_by_size
    assert sum(float(row["probability"]) for row in raw) == pytest.approx(1)
    instances = rows(location / "N4/instances.csv")
    assert len(instances) == 6
    assert sum(int(row["avalanches"]) for row in instances) == len(catalogue)
    for row in instances:
        assert int(row["flips"]) == sum(
            int(row[key])
            for key in (
                "paired_waits",
                "missing_same_only",
                "missing_other_only",
                "missing_both",
            )
        )
    assert (location / "size_distributions.png").is_file()
    with pytest.raises(FileExistsError):
        analysis.run(options(tmp_path, [a, b]), project_root=ROOT)


def test_dry_run_reads_no_events_and_creates_no_outputs(tmp_path, monkeypatch):
    path = tmp_path / "input"
    recording(path)
    monkeypatch.setattr(analysis, "iter_flip_chunks", lambda _: pytest.fail("Read event shards"))
    args = options(tmp_path, [path], dry_run=True)
    location = analysis.run(args, project_root=ROOT)
    assert not location.exists()
    assert not args.output_root.exists()


@pytest.mark.parametrize(
    "problem", ["duplicate", "incompatible", "incomplete", "missing_chunk", "inside"]
)
def test_input_errors_precede_output_creation(tmp_path, problem):
    a, b = tmp_path / "a", tmp_path / "b"
    recording(a)
    args = options(tmp_path, [a])
    if problem == "duplicate":
        args.recordings = [a, a / "."]
    elif problem == "incompatible":
        recording(b, gamma=4)
        args.recordings.append(b)
    elif problem == "incomplete":
        (a / "complete.json").write_text('{"format_version": 1, "status": "failed"}')
    elif problem == "missing_chunk":
        shutil.rmtree(a / "chunks/00000000")
    else:
        args.output_root = a / "analysis"
    with pytest.raises(ValueError):
        analysis.run(args, project_root=ROOT)
    assert not args.output_root.exists()


def test_unresolved_window_has_failure_marker_without_success(tmp_path, monkeypatch):
    path = tmp_path / "input"
    recording(path)
    original = analysis.load_trajectories

    def empty(source):
        for trajectory in original(source):
            yield trajectory | {
                "time": torch.empty(0, dtype=torch.float64),
                "spin": torch.empty(0, dtype=torch.int64),
            }

    monkeypatch.setattr(analysis, "load_trajectories", empty)
    with pytest.raises(ValueError, match="N=4.*unresolved"):
        analysis.run(options(tmp_path, [path]), project_root=ROOT)
    failures = list((tmp_path / "outputs").rglob("failed.json"))
    assert len(failures) == 1
    assert not (failures[0].parent / "summary.json").exists()


def test_cli_from_outside_repository(tmp_path):
    path = tmp_path / "input"
    recording(path)
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(path),
            "--branch-label",
            "paper-demo",
            "--output-root",
            str(tmp_path / "out"),
            "--dry-run",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert '"instances": 3' in completed.stdout
    assert not (tmp_path / "out").exists()
