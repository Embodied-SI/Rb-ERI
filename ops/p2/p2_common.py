"""Plumbing shared by the P2 entry points: paths, JSON, receipts, the read boundary and worker sizing.

No experiment algorithm lives here (those are in ``src/identity_revision``).  The machine probe is the frozen
``ops/vsmt/s2_06_manifest.resources`` (cgroup ``cpu.max`` and ``memory.max``), imported, not copied.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
for item in (ROOT / "src", ROOT / "ops" / "vsmt"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

from identity_revision import boundary  # noqa: E402

GIB = 2 ** 30


class EntryRefusal(Exception):
    """A precondition of a step is not met; nothing was read or written."""


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path | str, value: Any) -> Path:
    """Atomic write (temporary file, then rename), so a reader never sees half a receipt."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + f".tmp{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=1, sort_keys=False) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, target)
    return target


def write_json_gz(path: Path | str, value: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + f".tmp{os.getpid()}")
    with gzip.open(temporary, "wb", compresslevel=6) as handle:
        handle.write(json.dumps(value).encode("utf-8"))
    os.replace(temporary, target)
    return target


def load_json_gz(path: Path | str) -> Any:
    with gzip.open(path, "rb") as handle:
        return json.loads(handle.read().decode("utf-8"))


def file_sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(*arguments: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", *arguments], cwd=str(cwd), capture_output=True, text=True, check=True).stdout.strip()


def code_state(cwd: Path = ROOT) -> dict[str, Any]:
    """The commit and whether tracked files differ from it (a formal run refuses a dirty checkout)."""

    try:
        return {"commit": git("rev-parse", "HEAD", cwd=cwd),
                "dirty": bool(git("status", "--porcelain", "--untracked-files=no", cwd=cwd))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def refuse_paths(paths: Iterable[Any], *, reader: str) -> list[str]:
    """D-225-P read boundary: ``/test/`` and ``s3-05-run`` are refused by name, then any path a test-root marker covers."""

    from vsmt import lean_test_seal

    items = [path for path in paths if path is not None]
    try:
        texts = boundary.refuse_forbidden_paths(items)
    except boundary.P2BoundaryError as exc:
        raise EntryRefusal(f"{reader}: {exc}") from exc
    message = lean_test_seal.refusal(items, reader=reader)
    if message is not None:
        raise EntryRefusal(message)
    return texts


def resources() -> dict[str, Any]:
    """The frozen S2-06 probe (cgroup cpu.max / memory.max, else os.cpu_count / MemTotal) plus the visible cores."""

    import s2_06_manifest

    info = dict(s2_06_manifest.resources())
    visible = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    info["visible_cores"] = visible
    info["vcpu"] = int(min(int(info["cpu_quota"]), int(visible or info["cpu_quota"])))
    return info


def cpu_workers(info: dict[str, Any], *, reserve: int = 2) -> int:
    """vCPU - 2 (at least 1)."""

    return max(1, int(info["vcpu"]) - reserve)


def memory_workers(info: dict[str, Any], *, reserve_gib: float, per_worker_gib: float) -> int | None:
    """floor((memory - reserve) / per worker), or None when the memory is unknown."""

    if info.get("memory_bytes") is None:
        return None
    return max(1, int((int(info["memory_bytes"]) / GIB - reserve_gib) // per_worker_gib))


def receipt_succeeded(path: Path, outputs: Iterable[str]) -> bool:
    """A receipt counts only if it says succeeded and every output it lists still has the digest it recorded."""

    if not path.is_file():
        return False
    receipt = load_json(path)
    if receipt.get("status") != "succeeded":
        return False
    digests = receipt.get("outputs") or {}
    for name in outputs:
        file = path.parent / name
        if name not in digests or not file.is_file() or file_sha256(file) != digests[name]:
            return False
    return True


def keep_failed_receipt(path: Path) -> Path | None:
    """Move a failed receipt aside (``receipt.failed-N.json``) before an explicit retry; it is never overwritten."""

    if not path.is_file():
        return None
    n = 1
    while (target := path.with_name(f"{path.stem}.failed-{n}{path.suffix}")).exists():
        n += 1
    os.replace(path, target)
    return target


__all__ = ["EntryRefusal", "ROOT", "code_state", "cpu_workers", "file_sha256", "git", "keep_failed_receipt",
           "load_json", "load_json_gz", "memory_workers", "receipt_succeeded", "refuse_paths", "resources",
           "utc_now", "write_json", "write_json_gz"]
