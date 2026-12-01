"""Shared reproducibility metadata and exclusive local experiment outputs."""

import csv
import hashlib
import json
import re
import subprocess
import uuid
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path

import torch


def derived_seed(base, ensemble, size, purpose):
    """Versioned SHA256 mapping; independent of sweep and size-list ordering."""
    payload = f"dense-ising-scaling-v1:{base}:{ensemble}:{size}:{purpose}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & (2**63 - 1)


def _jsonable(value):
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (Path, torch.device, torch.dtype)):
        return str(value)
    return value


def write_json(path, data):
    payload = json.dumps(_jsonable(data), indent=2, allow_nan=False) + "\n"
    with path.open("x") as stream:
        stream.write(payload)


def write_csv(path, rows):
    names = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def _git(*args, project_root=None):
    process = subprocess.run(
        ["git", "-C", str(project_root or Path.cwd()), *args],
        text=True,
        capture_output=True,
        check=False,
    )
    return process.stdout.strip() if process.returncode == 0 else None


def _component(name, label):
    if (
        not isinstance(name, str)
        or name in ("", ".", "..")
        or not re.fullmatch(r"[A-Za-z0-9_.-]+", name)
    ):
        raise ValueError(
            f"{label} must be a nonempty filename component (letters, digits, _, -, .)."
        )
    return name


def run_location(config, *, project_root=None, experiment="baseline_scaling"):
    project_root = Path(project_root or Path.cwd()).resolve()
    branch = _git("symbolic-ref", "--quiet", "--short", "HEAD", project_root=project_root)
    label = config.branch_label or branch
    if not label:
        raise ValueError(
            "Detached HEAD or unavailable Git branch: provide branch_label / --branch-label."
        )
    folder = _component(label.replace("/", "_"), "branch label")
    now = datetime.now().astimezone()
    name = config.run_name or f"{now:%H%M%S-%f}-{uuid.uuid4().hex[:8]}"
    _component(name, "run name")
    root = Path(config.output_root) if config.output_root is not None else project_root / "results"
    location = (
        root.resolve()
        / folder
        / _component(experiment, "experiment")
        / now.date().isoformat()
        / name
    )
    status = _git("status", "--porcelain", project_root=project_root)
    return location, {
        "branch": branch,
        "branch_label": label,
        "commit": _git("rev-parse", "HEAD", project_root=project_root),
        "dirty": None if status is None else bool(status),
        "created_at": now.isoformat(),
    }
