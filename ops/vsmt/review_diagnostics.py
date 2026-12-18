#!/usr/bin/env python3
"""D-224-REV: two validation diagnostics asked for by the 2026-12-07 review of the SCI draft.

Part A (event paths).  The frozen node audit of ``dea8c20`` runs in full mode (without ``--metrics-only``) on the 43
validation houses for Rb-ERI (arm key ``VSMT-lean``), AssocOnly and HandCost at their S3-04 configurations, both front
ends, every seed.  Its ``identity_attribution`` block (v7, ruling 86-0) files each moved object's first labelled
re-observation as kept, carrier gone, carrier not recalled, chose BIRTH, chose another entity, or no prior carrier.
Check C1: every full audit must equal the S3-03 metrics-only audit of the same run under the frozen ``compare``.

Part B (runtime).  Rb-ERI at seed 7 replays each validation episode from its sealed cache through
``vsmt_memory.VSMTMemory.step_cache_frame``; the CPU time of that call, the entity counts by state and (every 50
frames) the size of the memory record are kept per frame.  Check C3: the replay's trajectory digest must equal the
S3-03 reference audit of the same episode.

Step IDs and subcommands (the registered values are in ``configs/vsmt/lean_review_diagnostics.json``):

  REV-0  fetch-list       print the hf_fetch and fetch_extras commands for --data-root and --t2-dest (fetches nothing)
  REV-1  plan             build both job lists and check every input: the 43 episodes of each front end, the head
                          files against the S3-04 freeze receipt, the ReID heads, the reference audits and the frozen
                          worktree; writes <out>/plan.json; exit 3 with the missing items listed
  REV-2  trial            the three part A jobs of the registered trial (SAM 2.1, the median episode, seed 7, one per
                          arm) with check C1; writes <out>/trial.json with CPU-s per frame, peak memory, the predicted
                          CPU-hours and the derived worker count; exit 3 when C1 fails
  REV-3  paths            every part A job (resume rules below), each followed by check C1
  REV-4  report-paths     the part A reading into --export (results/vsmt_lean_review_idc_paths_<commit>.json); refused
                          unless every job succeeded
  REV-5  runtime          the part B jobs, one process per (front end, episode), 8 workers; refused when the one-minute
                          load average exceeds 2.0 at the start unless --shared-host, which marks the reading
  REV-6  report-runtime   the part B reading into --export (results/vsmt_lean_review_runtime_<commit>.json)

Resume: a job whose receipt says succeeded with the recorded output digests is kept; a failed job is skipped unless
--retry-failed, which first renames its receipt to ``receipt.failed-N.json``; a job directory without a receipt (an
interrupted run) is renamed ``<name>.interrupted-N`` and run again.  Nothing is deleted.  New jobs stop starting when
the output disk falls below --min-free-gib.

Read boundary: every path a job reads is refused when it contains ``/test/`` or ``s3-05-run`` or lies under a sealed
test root (``vsmt.lean_test_seal``).  Every child process runs with one BLAS/OpenMP thread, as the S3-03 audits did.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
for item in (ROOT / "src", HERE.parent, ROOT):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

CONFIG_PATH = ROOT / "configs" / "vsmt" / "lean_review_diagnostics.json"
FREEZE_RECEIPT = ROOT / "results" / "vsmt_lean_s3_04_freeze_dea8c20.json"
SERVER_ROOT = "/root/autodl-tmp"
SCHEMA = "lean-review-diagnostics-v1"
GIB = 2 ** 30
FRONTS = ("instance", "sam2")
AUDIT_FILE = "node_audit.json"
COMPARE_FILE = "compare.json"
PATHS_FILE = "paths.json"
FRAMES_FILE = "frames.json.gz"
RECEIPT_FILE = "receipt.json"


class EntryRefusal(Exception):
    """A precondition of a step is not met; the step stops before it starts any job."""


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def say(text: str) -> None:
    print(f"[review-diag {time.strftime('%H:%M:%S')}] {text}", flush=True)


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path | str, value: Any) -> Path:
    """Atomic write (temporary file, then rename), so a reader never sees half a receipt."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + f".tmp{os.getpid()}.{threading.get_ident()}")
    temporary.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, target)
    return target


def file_sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*arguments: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", *arguments], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def code_state(cwd: Path = ROOT) -> dict[str, Any]:
    try:
        return {"commit": git("rev-parse", "HEAD", cwd=cwd), "dirty": bool(git("status", "--porcelain", cwd=cwd))}
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"commit": None, "dirty": None, "error": str(exc)}


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    config = load_json(path)
    if config.get("schema_version") != SCHEMA:
        raise EntryRefusal(f"{path}: schema_version is not {SCHEMA}")
    return config


def refuse_paths(paths: Iterable[Any], config: Mapping[str, Any], *, reader: str) -> None:
    """The read boundary: refused name parts first, then any path a sealed test root covers."""

    items = [str(p) for p in paths if p is not None]
    for text in items:
        normal = text.replace("\\", "/")
        for part in config["refused_path_parts"]:
            if part in normal:
                raise EntryRefusal(f"{reader}: refused path {text} (contains {part})")
    from vsmt import lean_test_seal

    message = lean_test_seal.refusal(items, reader=reader)
    if message is not None:
        raise EntryRefusal(message)


def run_child(argv: Sequence[str], *, cwd: Path, env: Mapping[str, str], log: Path) -> dict[str, Any]:
    """Run one child to completion; its own CPU seconds and peak RSS come from ``wait4`` where the OS has it."""

    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with open(log, "ab") as handle:
        process = subprocess.Popen(list(argv), cwd=str(cwd), env=dict(env), stdout=handle, stderr=subprocess.STDOUT)
        if hasattr(os, "wait4"):
            _, status, usage = os.wait4(process.pid, 0)
            process.returncode = os.waitstatus_to_exitcode(status)
            cpu = usage.ru_utime + usage.ru_stime
            peak_mib = usage.ru_maxrss / 1024.0
        else:  # pragma: no cover - the servers are Linux; this branch serves local tests only
            process.wait()
            cpu, peak_mib = None, None
    return {"returncode": process.returncode, "wall_seconds": round(time.time() - started, 2),
            "cpu_seconds": None if cpu is None else round(cpu, 2),
            "peak_rss_mib": None if peak_mib is None else round(peak_mib, 1)}


def resources() -> dict[str, Any]:
    """The frozen S2-06 probe (cgroup cpu.max / memory.max) plus the visible cores and the load average."""

    import s2_06_manifest

    info = dict(s2_06_manifest.resources())
    visible = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    info["visible_cores"] = visible
    info["vcpu"] = int(min(int(info["cpu_quota"]), int(visible or info["cpu_quota"])))
    info["load_average"] = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
    return info


def worker_count(info: Mapping[str, Any], config: Mapping[str, Any], *, per_worker_gib: float, jobs: int) -> dict[str, Any]:
    rule = config["workers"]
    cpu = max(1, int(info["vcpu"]) - int(rule["reserve_vcpu"]))
    per = max(float(rule["per_worker_gib"]), float(per_worker_gib))
    memory = None if info.get("memory_bytes") is None else max(1, int((int(info["memory_bytes"]) / GIB - float(rule["reserve_gib"])) // per))
    workers = max(1, min(cpu, memory if memory is not None else cpu, jobs))
    return {"cpu_cap": cpu, "memory_cap": memory, "per_worker_gib": per, "jobs": jobs, "workers": workers, "rule": rule["rule"]}


# --------------------------------------------------------------------------
# job lists
# --------------------------------------------------------------------------

def episodes(config: Mapping[str, Any], front: str) -> dict[str, int]:
    """The 43 validation episodes of one front end with their frame counts (the S3-03 inputs record)."""

    rows = load_json(ROOT / config["inputs"]["episodes"])["episodes"][front]["validation"]
    return {str(row["episode_id"]): int(row["frames"]) for row in rows}


def check_selection(config: Mapping[str, Any]) -> list[str]:
    """The registered configurations must be the S3-04 test runs of the selection records (arm, index, config, seeds)."""

    problems = []
    for front in FRONTS:
        runs = load_json(ROOT / config["fronts"][front]["selection_record"])["test_runs"]
        for arm, spec in config["paths"]["arms"].items():
            mine = spec["configs"][front]
            found = [r for r in runs if r["arm"] == arm]
            seeds = sorted(r["seed"] for r in found if r["seed"] is not None)
            if not found or {int(r["config_index"]) for r in found} != {int(mine["index"])}:
                problems.append(f"selection:{front}:{arm}:index")
            elif any(dict(r["config"]) != dict(mine["config"]) for r in found):
                problems.append(f"selection:{front}:{arm}:config")
            elif spec["seeded"] and seeds != sorted(config["seeds"]):
                problems.append(f"selection:{front}:{arm}:seeds")
            elif not spec["seeded"] and any(r["seed"] is not None for r in found):
                problems.append(f"selection:{front}:{arm}:unexpected_seed")
    return problems


def heads_relative(config: Mapping[str, Any], front: str, arm: str, seed: int) -> str | None:
    spec = config["paths"]["arms"][arm]
    if not spec["heads_file"]:
        return None
    return config["inputs"]["restore"]["training"].format(front=front, arm=arm, seed=seed) + "/" + spec["heads_file"]


def reference_relative(config: Mapping[str, Any], front: str, arm: str, index: int, seed: int | None, episode: str) -> str:
    return config["inputs"]["restore"]["reference_audit"].format(
        front=front, arm=arm, index=index, seed_suffix="" if seed is None else f"-s{seed}", episode=episode)


def paths_jobs(config: Mapping[str, Any], *, data_root: Path, t2_dest: Path, frozen_root: Path, out: Path,
               python: str = sys.executable) -> list[dict[str, Any]]:
    """Every part A job: (front end, arm, seed, episode), with the frozen audit's arguments and the reference audit."""

    restore = config["inputs"]["restore"]
    jobs = []
    for front in FRONTS:
        mask_source = config["fronts"][front]["mask_source"]
        cache_root, raw_root, geometry_root = (data_root / restore["cache"][front], data_root / restore["raw"],
                                               data_root / restore["geometry"])
        reid = data_root / restore["reid"][front]
        for episode, frames in episodes(config, front).items():
            for arm, spec in config["paths"]["arms"].items():
                chosen = spec["configs"][front]
                for seed in (config["seeds"] if spec["seeded"] else [None]):
                    name = f"{arm}-c{int(chosen['index']):02d}" + ("" if seed is None else f"-s{seed}")
                    job_out = out / "paths" / front / name / episode
                    heads = heads_relative(config, front, arm, seed) if seed is not None else None
                    entries = [{"config": dict(chosen["config"]), "output_root": str(job_out / "audit")}]
                    argv = ["run", "--cache-root", str(cache_root), "--episode-root", str(raw_root / episode),
                            "--geometry-root", str(geometry_root), "--episode-id", episode, "--arm", arm,
                            "--descriptor", config["frozen"]["descriptor"], "--weights", str(reid),
                            "--mask-source", mask_source, "--device", "cpu", "--manifest-split", "validation",
                            "--configs", json.dumps(entries)]
                    if heads is not None:
                        argv += ["--heads", str(data_root / heads)]
                    jobs.append({
                        "job_id": f"paths/{front}/{name}/{episode}", "part": "A", "front_end": front, "arm": arm,
                        "seed": seed, "config_index": int(chosen["index"]), "config": dict(chosen["config"]),
                        "episode_id": episode, "frames": frames, "out": str(job_out), "python": python,
                        "frozen_root": str(frozen_root), "node_audit": str(frozen_root / config["frozen"]["node_audit"]),
                        "audit_argv": argv, "audit_file": str(job_out / "audit" / episode / arm / AUDIT_FILE),
                        "heads": None if heads is None else str(data_root / heads), "heads_relative": heads,
                        "reference": str(t2_dest / reference_relative(config, front, arm, int(chosen["index"]), seed, episode)),
                        "read_paths": [str(cache_root / episode), str(raw_root / episode), str(geometry_root), str(reid),
                                       *([] if heads is None else [str(data_root / heads)])],
                    })
    return jobs


def runtime_jobs(config: Mapping[str, Any], *, data_root: Path, t2_dest: Path, out: Path,
                 python: str = sys.executable) -> list[dict[str, Any]]:
    """Every part B job: (front end, episode) for Rb-ERI at the registered seed."""

    restore = config["inputs"]["restore"]
    spec = config["runtime"]
    arm, seed = spec["arm"], int(spec["seed"])
    jobs = []
    for front in FRONTS:
        chosen = config["paths"]["arms"][arm]["configs"][front]
        for episode, frames in episodes(config, front).items():
            job_out = out / "runtime" / front / episode
            jobs.append({
                "job_id": f"runtime/{front}/{episode}", "part": "B", "front_end": front, "arm": arm, "seed": seed,
                "config": dict(chosen["config"]), "config_index": int(chosen["index"]), "episode_id": episode,
                "frames": frames, "out": str(job_out), "python": python, "data_root": str(data_root),
                "raw_dir": str(data_root / restore["raw"] / episode), "cache_dir": str(data_root / restore["cache"][front] / episode),
                "reference": str(t2_dest / reference_relative(config, front, arm, int(chosen["index"]), seed, episode)),
                "memory_bytes_every_frames": int(spec["memory_bytes_every_frames"]),
                "read_paths": [str(data_root / restore["raw"] / episode), str(data_root / restore["cache"][front] / episode)],
            })
    return jobs


def ordered(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Start order: largest episode first, then front end, arm, seed (None last) and episode ID."""

    return sorted(jobs, key=lambda j: (-int(j["frames"]), j["front_end"], j["arm"], 10 ** 6 if j["seed"] is None else j["seed"],
                                       j["episode_id"]))


# --------------------------------------------------------------------------
# REV-1 preflight
# --------------------------------------------------------------------------

def preflight(config: Mapping[str, Any], *, data_root: Path, t2_dest: Path, frozen_root: Path,
              paths: list[dict[str, Any]], runtime: list[dict[str, Any]]) -> dict[str, Any]:
    """Every input both parts read, and the frozen worktree; the problems found (empty when ready)."""

    problems = list(check_selection(config))
    frozen = load_json(FREEZE_RECEIPT)["frozen_bytes"]["heads"]
    state = code_state(frozen_root)
    if state.get("commit") != config["frozen"]["commit"] or state.get("dirty"):
        problems.append(f"frozen_worktree:{frozen_root}:{state}")
    seen_heads: set[str] = set()
    for job in paths:
        if job["heads_relative"] and job["heads_relative"] not in seen_heads:
            seen_heads.add(job["heads_relative"])
            path = Path(job["heads"])
            expected = frozen.get(f"{SERVER_ROOT}/{job['heads_relative']}")
            if expected is None:
                problems.append(f"heads_not_in_freeze_receipt:{job['heads_relative']}")
            elif not path.is_file():
                problems.append(f"heads_missing:{path}")
            elif file_sha256(path) != expected:
                problems.append(f"heads_digest:{path}")
    from vsmt import lean_assignment as la

    for front in FRONTS:
        reid = data_root / config["inputs"]["restore"]["reid"][front]
        if not reid.is_file():
            problems.append(f"reid_missing:{reid}")
        else:
            if load_json(reid).get("sha256") != la.reid_weights_sha256_for(config["fronts"][front]["mask_source"]):
                problems.append(f"reid_digest:{reid}")
    for job in [*paths, *runtime]:
        for read in job["read_paths"]:
            if not Path(read).exists():
                problems.append(f"input_missing:{read}")
        if not Path(job["reference"]).is_file():
            problems.append(f"reference_missing:{job['reference']}")
    try:
        refuse_paths([p for j in [*paths, *runtime] for p in j["read_paths"]] + [j["reference"] for j in [*paths, *runtime]],
                     config, reader="review-diagnostics")
    except EntryRefusal as exc:
        problems.append(f"read_boundary:{exc}")
    unique = sorted(set(problems))
    return {"problems": unique, "problem_count": len(unique), "frozen_worktree": state}


# --------------------------------------------------------------------------
# running jobs
# --------------------------------------------------------------------------

def job_state(out: Path) -> str:
    receipt = out / RECEIPT_FILE
    if not receipt.is_file():
        return "interrupted" if out.exists() and any(out.iterdir()) else "new"
    payload = load_json(receipt)
    if payload.get("status") != "succeeded":
        return "failed"
    for name, digest in (payload.get("outputs") or {}).items():
        if not (out / name).is_file() or file_sha256(out / name) != digest:
            return "stale"
    return "succeeded"


def set_aside(path: Path, kind: str) -> Path:
    n = 1
    while (target := path.with_name(f"{path.name}.{kind}-{n}")).exists():
        n += 1
    os.replace(path, target)
    return target


def keep_failed_receipt(out: Path) -> Path:
    receipt = out / RECEIPT_FILE
    n = 1
    while (target := out / f"receipt.failed-{n}.json").exists():
        n += 1
    os.replace(receipt, target)
    return target


_EXTRACT_LOCK = threading.Lock()


def extract_paths(audit: Mapping[str, Any], job: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a full audit the reading needs: the attribution records and the identity-continuity counts."""

    block = (audit.get("audit") or {}).get("identity_attribution") or {}
    records = list(block.get("records") or [])
    judged = [r for r in records if r.get("judged")]
    return {"job_id": job["job_id"], "front_end": job["front_end"], "arm": job["arm"], "seed": job["seed"],
            "episode_id": job["episode_id"], "records": records, "counts": dict(block.get("counts") or {}),
            "judged": len(judged), "kept": sum(1 for r in judged if r.get("category") == "kept"),
            "trajectory_sha256": audit.get("trajectory_sha256")}


def run_paths_job(job: dict[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    """One part A job: the frozen full audit, the frozen compare against the S3-03 reference (C1), the extract."""

    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **config["thread_env"]}
    receipt: dict[str, Any] = {"schema_version": SCHEMA, "job_id": job["job_id"], "started_utc": utc_now(),
                               "frames": job["frames"], "code": code_state(), "frozen_root": job["frozen_root"]}
    audit = run_child([job["python"], "-X", "utf8", job["node_audit"], *job["audit_argv"]], cwd=Path(job["frozen_root"]),
                      env=env, log=out / "audit.log")
    receipt["audit"] = audit
    status, outputs = "failed", {}
    if audit["returncode"] == 0 and Path(job["audit_file"]).is_file():
        compare = run_child([job["python"], "-X", "utf8", job["node_audit"], "compare", "--full", job["audit_file"],
                             "--metrics-only", job["reference"], "--out", str(out / COMPARE_FILE)],
                            cwd=Path(job["frozen_root"]), env=env, log=out / "compare.log")
        receipt["compare"] = compare
        identical = (out / COMPARE_FILE).is_file() and bool(load_json(out / COMPARE_FILE).get("identical"))
        receipt["c1_identical"] = identical
        if compare["returncode"] in (0, 3) and (out / COMPARE_FILE).is_file():
            with _EXTRACT_LOCK:
                extract = extract_paths(load_json(job["audit_file"]), job)
            write_json(out / PATHS_FILE, extract)
            outputs = {name: file_sha256(out / name) for name in (COMPARE_FILE, PATHS_FILE)}
            status = "succeeded"
    receipt.update({"status": status, "outputs": outputs, "finished_utc": utc_now()})
    write_json(out / RECEIPT_FILE, receipt)
    return receipt


def run_runtime_job(job: dict[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    """One part B job in its own process (``runtime-job``), so that its CPU time and memory are its own."""

    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "job_spec.json", job)
    env = {**os.environ, **config["thread_env"]}
    child = run_child([job["python"], "-X", "utf8", str(HERE), "runtime-job", "--spec", str(out / "job_spec.json")],
                      cwd=ROOT, env=env, log=out / "runtime.log")
    receipt = load_json(out / RECEIPT_FILE) if (out / RECEIPT_FILE).is_file() else {"status": "failed", "outputs": {}}
    receipt["process"] = child
    if child["returncode"] != 0:
        receipt["status"] = "failed"
    write_json(out / RECEIPT_FILE, receipt)
    return receipt


def run_pool(jobs: list[dict[str, Any]], config: Mapping[str, Any], *, workers: int, retry_failed: bool,
             min_free_gib: float, out: Path, runner: Any = None) -> dict[str, Any]:
    """Run the jobs not yet succeeded, largest first, on ``workers`` threads each driving one child process.

    ``runner`` (job, config) -> receipt replaces the part A and part B job functions (part D, ``review_hybrid.py``).
    """

    todo, kept, blocked, set_aside_dirs = [], [], [], []
    for job in ordered(jobs):
        path = Path(job["out"])
        state = job_state(path)
        if state == "succeeded":
            kept.append(job["job_id"])
            continue
        if state == "failed" and not retry_failed:
            blocked.append(job["job_id"])
            continue
        if state == "failed":
            keep_failed_receipt(path)
        elif state in ("interrupted", "stale"):
            set_aside_dirs.append(str(set_aside(path, state)))
        todo.append(job)
    say(f"{len(todo)} to run, {len(kept)} kept, {len(blocked)} failed and skipped, {len(set_aside_dirs)} set aside; "
        f"{workers} workers")
    stop = threading.Event()
    results = []

    def one(job: dict[str, Any]) -> dict[str, Any]:
        if stop.is_set() or shutil.disk_usage(out).free / GIB < min_free_gib:
            stop.set()
            return {"job_id": job["job_id"], "status": "not_started", "reason": "disk_floor"}
        run_job = runner or (run_paths_job if job["part"] == "A" else run_runtime_job)
        try:
            receipt = run_job(job, config)
        except Exception as exc:  # recorded, never raised: one failing job does not stop the others
            receipt = {"status": "failed", "error": repr(exc)}
            write_json(Path(job["out"]) / RECEIPT_FILE, {**receipt, "job_id": job["job_id"]})
        return {"job_id": job["job_id"], "status": receipt.get("status"), "c1_identical": receipt.get("c1_identical"),
                "c3_identical": receipt.get("c3_identical")}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, job): job for job in todo}
        for n, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            say(f"[{n}/{len(todo)}] {result['job_id']}: {result['status']}"
                + ("" if result.get("c1_identical") in (None, True) else " C1 DIFFERS")
                + ("" if result.get("c3_identical") in (None, True) else " C3 DIFFERS"))
    return {"planned": len(jobs), "kept": kept, "blocked": blocked, "set_aside": set_aside_dirs,
            "results": sorted(results, key=lambda r: r["job_id"]), "stopped_by_disk_floor": stop.is_set()}


# --------------------------------------------------------------------------
# part B worker
# --------------------------------------------------------------------------

def runtime_job_main(spec_path: Path) -> int:
    """Replay one episode through the plug-in and time each ``step_cache_frame`` call (process CPU time)."""

    from collections import Counter

    from vsmt_memory import VSMTMemory
    from vsmt_memory.episodes import HfEpisode
    from vsmt_memory.weights import load_pretrained

    job = load_json(spec_path)
    out = Path(job["out"])
    started = utc_now()
    weights = load_pretrained(job["front_end"], int(job["seed"]), restored_root=Path(job["data_root"]))
    if float(weights.tau_r) != float(job["config"]["tau_r"]):
        raise EntryRefusal(f"released tau_r {weights.tau_r} is not the registered {job['config']['tau_r']}")
    memory = VSMTMemory(weights, episode_id=job["episode_id"])
    episode = HfEpisode(Path(job["raw_dir"]), Path(job["cache_dir"]))
    every = int(job["memory_bytes_every_frames"])
    rows = []
    for index in range(episode.frame_count):
        frame = episode.cache_frame(index)
        fragments = len(frame["fragments"])
        cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
        result = memory.step_cache_frame(frame)
        cpu, wall = time.process_time_ns() - cpu0, time.perf_counter_ns() - wall0
        states = Counter(entity.state for entity in result.entities)
        size = None
        if index % every == 0 or index == episode.frame_count - 1:
            size = len(json.dumps(memory._state["memory"], separators=(",", ":")).encode("utf-8"))
        rows.append([index, round(cpu / 1e6, 3), round(wall / 1e6, 3), fragments, states.get("active", 0),
                     states.get("dormant", 0), states.get("retracted", 0), len(result.program), size])
    reference = load_json(job["reference"])
    c3 = memory.trajectory_sha256() == reference.get("trajectory_sha256")
    with gzip.open(out / FRAMES_FILE, "wb", compresslevel=6) as handle:
        handle.write(json.dumps({"columns": ["frame", "cpu_ms", "wall_ms", "fragments", "active", "dormant", "retracted",
                                             "operations", "memory_bytes"], "rows": rows}).encode("utf-8"))
    import resource

    receipt = {"schema_version": SCHEMA, "job_id": job["job_id"], "status": "succeeded", "started_utc": started,
               "finished_utc": utc_now(), "frames": episode.frame_count, "tau_r": weights.tau_r,
               "weights": weights.provenance, "trajectory_sha256": memory.trajectory_sha256(),
               "reference_trajectory_sha256": reference.get("trajectory_sha256"), "c3_identical": c3,
               "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
               "code": code_state(), "outputs": {FRAMES_FILE: file_sha256(out / FRAMES_FILE)}}
    write_json(out / RECEIPT_FILE, receipt)
    return 0


# --------------------------------------------------------------------------
# readings
# --------------------------------------------------------------------------

def tally(records: Iterable[Mapping[str, Any]], field: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for record in records:
        value = record.get(field)
        values = value if isinstance(value, list) else [value]
        for item in values:
            key = "none" if item is None else str(item)
            out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def rank_band(rank: Any) -> str:
    if rank is None:
        return "carrier_absent"
    rank = int(rank)
    return "1-3" if rank <= 3 else ("4-10" if rank <= 10 else ("11-50" if rank <= 50 else ">50"))


def paths_reading(extracts: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> dict[str, Any]:
    """Per front end and arm: category counts summed over seeds and per seed, shares of judged events, and the
    sub-tallies that say where each loss happened (carrier state, teacher target, global rank of the carrier)."""

    judged_names = list(config["paths"]["judged_categories"])
    unjudged = config["paths"]["unjudged_category"]
    reading: dict[str, Any] = {}
    for front in FRONTS:
        reading[front] = {}
        for arm in config["paths"]["arms"]:
            rows = [e for e in extracts if e["front_end"] == front and e["arm"] == arm]
            if not rows:
                continue
            records = [r for e in rows for r in e["records"]]
            judged = [r for r in records if r.get("judged")]
            counts = {name: sum(1 for r in judged if r["category"] == name) for name in judged_names}
            seeds = sorted({e["seed"] for e in rows}, key=lambda s: (s is None, s))
            per_seed = {}
            for seed in seeds:
                seed_records = [r for e in rows if e["seed"] == seed for r in e["records"] if r.get("judged")]
                per_seed["none" if seed is None else str(seed)] = {
                    "judged": len(seed_records),
                    **{name: sum(1 for r in seed_records if r["category"] == name) for name in judged_names}}
            by_category = {}
            for name in judged_names:
                subset = [r for r in judged if r["category"] == name]
                by_category[name] = {
                    "events": len(subset),
                    "teacher_target_kind": tally(subset, "teacher_target_kind"),
                    "best_carrier_state": tally(subset, "best_carrier_state"),
                    "chosen_carrier_state": tally(subset, "chosen_carrier_state"),
                    "carrier_states": tally(subset, "carrier_states"),
                    "carriers_gone_by": tally(subset, "carriers_gone_by"),
                    "carrier_ever_retracted": tally(subset, "carrier_ever_retracted"),
                    "original_carrier_global_rank": {band: sum(1 for r in subset if rank_band(r.get("original_carrier_global_rank")) == band)
                                                     for band in ("1-3", "4-10", "11-50", ">50", "carrier_absent")},
                }
            total = len(judged)
            reading[front][arm] = {
                "runs": len(seeds), "episodes": len({e["episode_id"] for e in rows}), "judged": total,
                "judged_per_run": None if not seeds else total / len(seeds),
                "counts": counts, "shares": {k: (None if total == 0 else v / total) for k, v in counts.items()},
                "identity_continuity_pooled": None if total == 0 else counts["kept"] / total,
                "unjudged": {unjudged: sum(1 for r in records if r["category"] == unjudged),
                             "no_prior_reason": tally([r for r in records if r["category"] == unjudged], "no_prior_reason")},
                "per_seed": per_seed, "by_category": by_category,
            }
    return reading


def percentile(sorted_values: Sequence[float], q: float) -> float | None:
    if not sorted_values:
        return None
    position = (len(sorted_values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def least_squares(xs: Sequence[float], ys: Sequence[float]) -> dict[str, float | None]:
    n = len(xs)
    if n < 2:
        return {"slope": None, "intercept": None}
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return {"slope": None, "intercept": my}
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return {"slope": slope, "intercept": my - slope * mx}


def runtime_reading(frames_by_episode: Mapping[str, Mapping[str, Any]], receipts: Mapping[str, Mapping[str, Any]],
                    config: Mapping[str, Any]) -> dict[str, Any]:
    """Per front end: CPU time per frame (quantiles), by bins of kept records, its slope on kept records, the memory
    record's size, peak RSS; episodes failing C3 are listed and left out."""

    bins = list(config["runtime"]["kept_record_bins"])
    reading: dict[str, Any] = {}
    for front in FRONTS:
        keys = sorted(k for k in frames_by_episode if k.startswith(f"{front}/"))
        differing = [k for k in keys if not receipts[k].get("c3_identical")]
        used = [k for k in keys if k not in differing]
        cpu, kept, size_rows, last_sizes = [], [], [], []
        for key in used:
            columns = frames_by_episode[key]["columns"]
            at = {name: i for i, name in enumerate(columns)}
            for row in frames_by_episode[key]["rows"]:
                records = row[at["active"]] + row[at["dormant"]] + row[at["retracted"]]
                cpu.append(float(row[at["cpu_ms"]]))
                kept.append(records)
                if row[at["memory_bytes"]] is not None:
                    size_rows.append((records, int(row[at["memory_bytes"]]), int(row[at["frame"]])))
            last = [r for r in frames_by_episode[key]["rows"] if r[at["memory_bytes"]] is not None][-1]
            last_sizes.append({"episode": key, "frames": len(frames_by_episode[key]["rows"]),
                               "memory_bytes": int(last[at["memory_bytes"]]),
                               "kept_records": last[at["active"]] + last[at["dormant"]] + last[at["retracted"]],
                               "retracted": last[at["retracted"]]})
        ordered_cpu = sorted(cpu)
        by_bin = []
        for low, high in zip(bins, bins[1:] + [None]):
            inside = sorted(c for c, k in zip(cpu, kept) if k >= low and (high is None or k < high))
            by_bin.append({"kept_records": f"{low}-{'' if high is None else high - 1}", "frames": len(inside),
                           "median_cpu_ms": percentile(inside, 0.5), "p90_cpu_ms": percentile(inside, 0.9)})
        fit = least_squares(kept, cpu)
        size_fit = least_squares([r[0] for r in size_rows], [r[1] for r in size_rows])
        reading[front] = {
            "episodes": len(keys), "episodes_used": len(used), "c3_differing": differing, "frames": len(cpu),
            "cpu_ms_per_frame": {"mean": None if not cpu else sum(cpu) / len(cpu), "median": percentile(ordered_cpu, 0.5),
                                 "p90": percentile(ordered_cpu, 0.9), "p99": percentile(ordered_cpu, 0.99),
                                 "max": None if not cpu else ordered_cpu[-1]},
            "by_kept_records": by_bin,
            "cpu_ms_on_kept_records": fit,
            "memory_bytes_on_kept_records": size_fit,
            "largest_final_memory": max(last_sizes, key=lambda r: r["memory_bytes"]) if last_sizes else None,
            "final_memory_bytes_median": None if not last_sizes else statistics.median(r["memory_bytes"] for r in last_sizes),
            "peak_rss_mib_max": max((float(receipts[k].get("peak_rss_mib") or 0) for k in used), default=None),
        }
    return reading


# --------------------------------------------------------------------------
# subcommands
# --------------------------------------------------------------------------

def _roots(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    return Path(args.data_root), Path(args.t2_dest), Path(args.frozen_root), Path(args.out)


def _jobs(args: argparse.Namespace, config: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data_root, t2_dest, frozen_root, out = _roots(args)
    return (paths_jobs(config, data_root=data_root, t2_dest=t2_dest, frozen_root=frozen_root, out=out),
            runtime_jobs(config, data_root=data_root, t2_dest=t2_dest, out=out))


def cmd_fetch_list(args: argparse.Namespace, config: Mapping[str, Any]) -> int:
    fetch = config["inputs"]["fetch"]
    for tier, dest in (("T1", args.data_root), ("T0", args.data_root), ("T2", args.t2_dest)):
        spec = fetch[tier]
        print(f"python ops/vsmt/hf_fetch.py --repo {spec['repo']} --repo-type {spec['repo_type']} --revision {spec['revision']} "
              f"--dest {dest} --select {' '.join(spec['selects'])}")
    print(fetch["T0_addendum"].replace("<data root>", str(args.data_root)))
    return 0


def cmd_plan(args: argparse.Namespace, config: Mapping[str, Any]) -> int:
    paths, runtime = _jobs(args, config)
    data_root, t2_dest, frozen_root, out = _roots(args)
    check = preflight(config, data_root=data_root, t2_dest=t2_dest, frozen_root=frozen_root, paths=paths, runtime=runtime)
    plan = {"schema_version": SCHEMA, "step": "REV-1", "written_utc": utc_now(), "code": code_state(),
            "config_sha256": file_sha256(CONFIG_PATH), "paths_jobs": len(paths), "runtime_jobs": len(runtime),
            "frames": {"paths": sum(j["frames"] for j in paths), "runtime": sum(j["frames"] for j in runtime)},
            "resources": resources(), **check}
    write_json(out / "plan.json", plan)
    say(f"plan: {len(paths)} part A jobs, {len(runtime)} part B jobs, {check['problem_count']} problems -> {out / 'plan.json'}")
    for problem in check["problems"][:20]:
        say(f"  {problem}")
    return 0 if not check["problems"] else 3


def _require_plan(out: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    path = out / "plan.json"
    if not path.is_file():
        raise EntryRefusal("run plan first")
    plan = load_json(path)
    if plan["problems"]:
        raise EntryRefusal(f"plan.json lists {plan['problem_count']} problems; fix the inputs and run plan again")
    if plan["config_sha256"] != file_sha256(CONFIG_PATH):
        raise EntryRefusal("the configuration changed after plan; run plan again")
    return plan


def cmd_trial(args: argparse.Namespace, config: Mapping[str, Any]) -> int:
    _, _, _, out = _roots(args)
    _require_plan(out, config)
    paths, _ = _jobs(args, config)
    trial = config["paths"]["trial"]
    chosen = [j for j in paths if j["front_end"] == trial["front_end"] and j["episode_id"] == trial["episode"]
              and j["seed"] in (trial["seed"], None)]
    pool = run_pool(chosen, config, workers=len(chosen), retry_failed=args.retry_failed, min_free_gib=args.min_free_gib, out=out)
    rows, rate, peak = [], {}, 0.0
    for job in chosen:
        receipt = load_json(Path(job["out"]) / RECEIPT_FILE)
        audit = receipt.get("audit") or {}
        per_frame = None if not audit.get("cpu_seconds") else audit["cpu_seconds"] / job["frames"]
        rate[job["arm"]] = per_frame
        peak = max(peak, float(audit.get("peak_rss_mib") or 0.0))
        rows.append({"job_id": job["job_id"], "status": receipt.get("status"), "c1_identical": receipt.get("c1_identical"),
                     "cpu_seconds_per_frame": per_frame, "peak_rss_mib": audit.get("peak_rss_mib")})
    known = [r for r in rate.values() if r]
    cpu_hours = None if len(known) != len(rate) else sum(rate[j["arm"]] * j["frames"] for j in paths) / 3600
    sizing = worker_count(resources(), config, per_worker_gib=peak / 1024.0, jobs=len(paths))
    passed = all(r["status"] == "succeeded" and r["c1_identical"] for r in rows)
    write_json(out / "trial.json", {"schema_version": SCHEMA, "step": "REV-2", "written_utc": utc_now(), "code": code_state(),
                                    "jobs": rows, "pool": pool, "predicted_cpu_hours": cpu_hours, "sizing": sizing,
                                    "passed": passed})
    say(f"trial: {'passed' if passed else 'FAILED'}; predicted {cpu_hours and round(cpu_hours, 1)} CPU-h, "
        f"{sizing['workers']} workers")
    return 0 if passed else 3


def cmd_paths(args: argparse.Namespace, config: Mapping[str, Any]) -> int:
    _, _, _, out = _roots(args)
    _require_plan(out, config)
    trial = out / "trial.json"
    if not trial.is_file() or not load_json(trial).get("passed"):
        raise EntryRefusal("trial.json missing or not passed")
    paths, _ = _jobs(args, config)
    sizing = load_json(trial)["sizing"]
    workers = int(args.workers) if args.workers else int(sizing["workers"])
    pool = run_pool(paths, config, workers=workers, retry_failed=args.retry_failed, min_free_gib=args.min_free_gib, out=out)
    write_json(out / "run_paths.json", {"schema_version": SCHEMA, "step": "REV-3", "written_utc": utc_now(),
                                        "code": code_state(), "workers": workers, "sizing": sizing, "pool": pool})
    failed = [r for r in pool["results"] if r["status"] != "succeeded"] + [{"job_id": j} for j in pool["blocked"]]
    say(f"paths: {len(pool['results'])} run, {len(failed)} not succeeded")
    return 0 if not failed else 3


def cmd_report_paths(args: argparse.Namespace, config: Mapping[str, Any]) -> int:
    _, _, _, out = _roots(args)
    paths, _ = _jobs(args, config)
    states = {j["job_id"]: job_state(Path(j["out"])) for j in paths}
    missing = sorted(k for k, v in states.items() if v != "succeeded")
    if missing:
        raise EntryRefusal(f"{len(missing)} part A jobs not succeeded (first: {missing[0]})")
    extracts, differing, blocked = [], [], set()
    for job in paths:
        receipt = load_json(Path(job["out"]) / RECEIPT_FILE)
        if not receipt.get("c1_identical"):
            differing.append(job["job_id"])
            blocked.add(f"{job['front_end']}/{job['arm']}")
        extracts.append(load_json(Path(job["out"]) / PATHS_FILE))
    usable = [e for e in extracts if f"{e['front_end']}/{e['arm']}" not in blocked]
    export = {"schema_version": SCHEMA, "step": "REV-4", "decision": config["decision"], "written_utc": utc_now(),
              "code": code_state(), "config_sha256": file_sha256(CONFIG_PATH), "frozen_commit": config["frozen"]["commit"],
              "jobs": len(paths), "c1": {"identical": len(paths) - len(differing), "differing": differing,
                                         "not_read": sorted(blocked)},
              "reading": paths_reading(usable, config),
              "note": "validation only; descriptive; counts are first labelled re-observations of moved objects"}
    write_json(args.export, export)
    say(f"report-paths: {len(differing)} C1 differences; export {args.export}")
    return 0


def cmd_runtime(args: argparse.Namespace, config: Mapping[str, Any]) -> int:
    _, _, _, out = _roots(args)
    _require_plan(out, config)
    _, runtime = _jobs(args, config)
    info = resources()
    load = (info.get("load_average") or [0.0])[0]
    if load > float(config["runtime"]["max_load_1min_at_start"]) and not args.shared_host:
        raise EntryRefusal(f"one-minute load {load:.1f} exceeds {config['runtime']['max_load_1min_at_start']}; "
                           "wait for an idle host or pass --shared-host (the reading is then marked)")
    samples: list[dict[str, Any]] = []
    done = threading.Event()

    def sample() -> None:
        while not done.wait(float(config["runtime"]["load_sample_seconds"])):
            samples.append({"utc": utc_now(), "load_average": list(os.getloadavg()) if hasattr(os, "getloadavg") else None})

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        pool = run_pool(runtime, config, workers=int(config["runtime"]["workers"]), retry_failed=args.retry_failed,
                        min_free_gib=args.min_free_gib, out=out)
    finally:
        done.set()
    write_json(out / "run_runtime.json", {"schema_version": SCHEMA, "step": "REV-5", "written_utc": utc_now(),
                                          "code": code_state(), "resources_at_start": info, "shared_host": bool(args.shared_host),
                                          "load_samples": samples, "pool": pool})
    failed = [r for r in pool["results"] if r["status"] != "succeeded"] + [{"job_id": j} for j in pool["blocked"]]
    say(f"runtime: {len(pool['results'])} run, {len(failed)} not succeeded")
    return 0 if not failed else 3


def cmd_report_runtime(args: argparse.Namespace, config: Mapping[str, Any]) -> int:
    _, _, _, out = _roots(args)
    _, runtime = _jobs(args, config)
    states = {j["job_id"]: job_state(Path(j["out"])) for j in runtime}
    missing = sorted(k for k, v in states.items() if v != "succeeded")
    if missing:
        raise EntryRefusal(f"{len(missing)} part B jobs not succeeded (first: {missing[0]})")
    frames, receipts = {}, {}
    for job in runtime:
        key = f"{job['front_end']}/{job['episode_id']}"
        with gzip.open(Path(job["out"]) / FRAMES_FILE, "rb") as handle:
            frames[key] = json.loads(handle.read().decode("utf-8"))
        receipts[key] = load_json(Path(job["out"]) / RECEIPT_FILE)
    run = load_json(out / "run_runtime.json")
    export = {"schema_version": SCHEMA, "step": "REV-6", "decision": config["decision"], "written_utc": utc_now(),
              "code": code_state(), "config_sha256": file_sha256(CONFIG_PATH), "timed_call": config["runtime"]["timed_call"],
              "host": {"resources_at_start": run["resources_at_start"], "shared_host": run["shared_host"],
                       "load_samples": run["load_samples"], "workers": config["runtime"]["workers"]},
              "reading": runtime_reading(frames, receipts, config),
              "front_end_cost_on_record": config["front_end_cost_on_record"]}
    write_json(args.export, export)
    say(f"report-runtime: export {args.export}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def roots(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data-root", default=SERVER_ROOT, help="restore root of T1 and T0")
        p.add_argument("--t2-dest", default=f"{SERVER_ROOT}/rev-t2", help="restore root of T2 (its own destination)")
        p.add_argument("--frozen-root", default="/root/p2-frozen-dea8c20", help="clean detached worktree of dea8c20")
        p.add_argument("--out", default=f"{SERVER_ROOT}/rev-diag")
        p.add_argument("--min-free-gib", type=float, default=20.0)
        p.add_argument("--retry-failed", action="store_true")

    for name in ("fetch-list", "plan", "trial", "paths", "report-paths", "runtime", "report-runtime"):
        p = sub.add_parser(name)
        roots(p)
        if name == "paths":
            p.add_argument("--workers", type=int, default=None, help="default: the trial's derived count")
        if name == "runtime":
            p.add_argument("--shared-host", action="store_true")
        if name.startswith("report"):
            p.add_argument("--export", required=True)
    job = sub.add_parser("runtime-job")
    job.add_argument("--spec", required=True)
    args = parser.parse_args(argv)
    if args.command == "runtime-job":
        return runtime_job_main(Path(args.spec))
    config = load_config()
    handlers = {"fetch-list": cmd_fetch_list, "plan": cmd_plan, "trial": cmd_trial, "paths": cmd_paths,
                "report-paths": cmd_report_paths, "runtime": cmd_runtime, "report-runtime": cmd_report_runtime}
    try:
        return handlers[args.command](args, config)
    except EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
