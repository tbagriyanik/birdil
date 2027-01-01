"""Model versioning: metadata files, archive snapshots and report paths.

Every training run writes ``version.json`` next to the model artifacts
(``model.pt``, ``tokenizer.json``, ``config.json``, ``calibration.json``,
``aggregator.pt``). With ``train.py --archive`` the same artifacts are also
copied into ``runs/versions/<version>/`` so older checkpoints stay usable via
``load_model`` and ``evaluate.py --model``.
"""

import json
import os
import shutil
import subprocess
import time

VERSION_FILE = "version.json"
ARCHIVE_DIRNAME = "versions"
REPORTS_DIRNAME = "reports"

# Files copied when a model directory is archived. settings.json and
# history.txt are user/runtime state, not model artifacts, so they stay out.
ARCHIVE_ARTIFACTS = [
    "model.pt",
    "tokenizer.json",
    "label_names.json",
    "config.json",
    "calibration.json",
    "aggregator.pt",
    VERSION_FILE,
]

def new_version() -> str:
    """Timestamped version id, e.g. ``v20270101-174530``."""
    return "v" + time.strftime("%Y%m%d-%H%M%S")


def version_path(model_dir: str) -> str:
    return os.path.join(model_dir, VERSION_FILE)


def read_version(model_dir: str) -> dict:
    """Return the stored version metadata, or an empty dict."""
    try:
        with open(version_path(model_dir), "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def write_version(model_dir: str, payload: dict):
    os.makedirs(model_dir, exist_ok=True)
    with open(version_path(model_dir), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def git_revision(cwd: str = None) -> str:
    """Short git SHA of the working tree, or "" when unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd, capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def versions_dir(runs_dir: str) -> str:
    return os.path.join(runs_dir, ARCHIVE_DIRNAME)


def reports_dir(runs_dir: str) -> str:
    return os.path.join(runs_dir, REPORTS_DIRNAME)


def archive_model(model_dir: str, archive_root: str,
                  version: str = None) -> str:
    """Copy model artifacts into ``archive_root/<version>/``.

    Returns the archive directory path. Missing optional artifacts
    (aggregator.pt, calibration.json) are skipped silently.
    """
    version = version or new_version()
    target = os.path.join(archive_root, version)
    if os.path.isdir(target):
        target = os.path.join(archive_root, f"{version}-{int(time.time())}")
    os.makedirs(target, exist_ok=True)
    for name in ARCHIVE_ARTIFACTS:
        src = os.path.join(model_dir, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(target, name))
    return target


def report_paths(report_dir: str, kind: str, version: str = "",
                 timestamp: str = None) -> tuple:
    """Return (json_path, md_path) for a report of ``kind`` (train/eval)."""
    timestamp = timestamp or time.strftime("%Y%m%d-%H%M%S")
    stem = f"{kind}_{version}_{timestamp}" if version else f"{kind}_{timestamp}"
    stem = stem.strip("_")
    return (os.path.join(report_dir, stem + ".json"),
            os.path.join(report_dir, stem + ".md"))
