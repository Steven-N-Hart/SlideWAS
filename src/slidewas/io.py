"""Configuration, output directories and provenance files.

Every input and output lies below one data root, `$SLIDEWAS_DATA` (default: `data/` in this repository).
`configs/pilot.yaml` writes its paths as `${SLIDEWAS_DATA}/...`, and `load_config` expands them.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "pilot.yaml"
DATA = Path(os.environ.get("SLIDEWAS_DATA", REPO / "data"))

_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand(value, env=None):
    """`${NAME}` replaced by the environment variable NAME in every string of `value` (SLIDEWAS_DATA has a default)."""
    env = {"SLIDEWAS_DATA": str(DATA), **(os.environ if env is None else env)}
    if isinstance(value, dict):
        return {k: expand(v, env) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v, env) for v in value]
    if isinstance(value, str):
        def replace(match):
            if match.group(1) not in env:
                raise KeyError(f"${{{match.group(1)}}} is not set. Source configs/env.sh first.")
            return env[match.group(1)]
        return _VARIABLE.sub(replace, value)
    return value


def load_config(path: Path = CONFIG) -> dict:
    return expand(yaml.safe_load(Path(path).read_text()))


def out_dir(cfg: dict, step: str) -> Path:
    """A new directory for one step below $S. An existing one is never reused."""
    d = Path(cfg["paths"]["S"]) / step
    if d.exists():
        raise FileExistsError(f"{d} exists. Write a new version, do not overwrite.")
    d.mkdir(parents=True)
    return d


def step_dir(cfg: dict, step: str) -> Path:
    d = Path(cfg["paths"]["S"]) / step
    if not d.is_dir():
        raise FileNotFoundError(f"{d} is missing: run step {step} first.")
    return d


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _git(repo: Path) -> dict:
    """The commit of `repo` and whether it has uncommitted changes; None for both without git or outside a clone."""
    def run(*args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    try:
        head = run("rev-parse", "HEAD")
    except FileNotFoundError:          # no git executable
        return {"commit": None, "dirty": None}
    if head.returncode != 0:           # not a git clone (e.g. an unpacked archive)
        return {"commit": None, "dirty": None}
    return {"commit": head.stdout.strip(), "dirty": bool(run("status", "--porcelain").stdout.strip())}


def write_provenance(output: str | Path, inputs=(), extra: dict | None = None) -> Path:
    """`x.provenance.json` beside the output x, with the commit of this repository."""
    output = Path(output)
    record = {
        "output": str(output),
        "slidewas_git": _git(REPO),
        "config_sha256": sha256(CONFIG),
        "inputs": {str(p): sha256(p) for p in inputs},
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": [sys.executable, *sys.argv],
    }
    if extra:
        record["extra"] = extra
    path = output.with_name(output.name + ".provenance.json")
    path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    return path


def write_json(path: Path, obj, inputs=(), extra=None) -> None:
    path.write_text(json.dumps(obj, indent=2, default=float) + "\n")
    write_provenance(path, inputs, extra)
