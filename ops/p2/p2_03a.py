#!/usr/bin/env python3
"""P2-03a (D-225-P3): multi-scale admission -- inputs, caches, trial, training, validation audits, report.

Step IDs (docs/PLAN.md section 10) and their subcommands:

  P2-03a-1  fetch-list   print the worktree, hf_fetch (all 252 T3 train episodes; restored episodes are skipped by
                         digest) and DINOv2 ViT-S/14 commands (fetches nothing)
            inputs       check every input on disk -> <out>/steps/inputs.json; exit 3 on any problem
  P2-03a-2  cache        MS and MS-F caches of the T3 train and T1 validation episodes: plan (CPU pool), encode (one
                         GPU process), write and check M1/M3 per variant (CPU pools) -> <out>/steps/cache.json;
                         exit 3 if M1 or M3 fails on any episode
  P2-03a-3  trial        M2 (the stripped MS cache of procthor10k-0.1.2-train-00269, seed 7, frozen scope, against the
                         S3-03 audit) and M4 (procthor10k-0.1.2-train-06630: its cache receipts, a round-0 pass and a
                         round-1-shaped pass on the MS cache) -> <out>/trial.json; exit 3 if M2 fails
  P2-03a-4  train        per variant: setup, round-0 passes, t0, round-1 passes, t1 (5 seeds), the frozen S3-03
                         commands on the variant's cache -> <out>/steps/train.json
  P2-03a-5  validate     audits of MS, MS-F (own heads) and frozen (released heads, frozen cache), 5 seeds x 43
                         validation episodes x 2 scopes -> <out>/steps/validate.json
  P2-03a-6  report       rows, scope consistency, rule A1/A2 and the reported comparisons, mechanism checks ->
                         --export (results/p2_03a_<commit>.json); prints the decision

Every step checks its preconditions (the earlier steps' receipts) and resumes from per-job receipts: a job whose
receipt says succeeded with matching output digests is kept; a failed job is skipped unless --retry-failed, which
first renames its outputs (``.failed-N``); a job directory without a receipt is renamed ``.interrupted-N`` and run
again; a training interrupted without a receipt resumes from its frozen checkpoint (as S3-03).  Nothing is deleted.
A pass output that is set aside moves to <out>/set-aside/, outside every pass root, so the trainer never reads it.
New jobs stop starting when the output disk falls below --min-free-gib.

Workers: min(vCPU - 2, floor((cgroup memory.max - 8 GiB) / per worker)), per worker = max(registered value, the
trial's measured peak); one thread per process (OMP/MKL/OPENBLAS/NUMEXPR = 1); jobs start largest episode first.
Readers refuse any path containing ``/test/`` or ``s3-05-run`` and any path a test-root marker covers.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)
import p2_02_replay as replay  # noqa: E402  (job_state, worker_count; its pool runs p2_02_job, so it is not reused)

from identity_revision import boundary  # noqa: E402
from identity_revision import p2_03_rule as rule  # noqa: E402

PROTOCOL_PATH = common.ROOT / "configs" / "p2" / "p2_03a_protocol.json"
CACHE_SCRIPT = HERE.parent / "p2_03_cache.py"
JOB_SCRIPT = HERE.parent / "p2_03_job.py"
JOB_THREAD_ENV = dict(replay.JOB_THREAD_ENV)
READER = "p2_03a"
RECEIPT = "receipt.json"
VARIANTS = ("MS", "MS-F")
SPLITS = ("train", "validation")
#: Registered in D-225-P3; the config must carry exactly these.
REGISTERED = {
    "frozen_commit": "dea8c20f58144882752f2bc3936b87fd6568ef45", "seeds": [7, 19, 31, 43, 59], "config_index": 8,
    "config": {"tau_r": 0.8}, "floor_px": 64, "frozen_floor_px": 196, "scopes": {"frozen": 196, "expanded": 64},
    "m2": {"episode": "procthor10k-0.1.2-train-00269", "set": "validation", "seed": 7, "scope": "frozen"},
    "m4": {"episode": "procthor10k-0.1.2-train-06630", "set": "train"},
    "bootstrap": {"iterations": 10000, "seed": 20261205, "confidence_one_sided": 0.95},
    "train_threads": 1, "validation_episodes": 43, "train_episodes": 252,
}
CACHE_ROOT = "p2_caches/p2-03a"


def say(text: str) -> None:
    print(f"[p2-03a] {text}", flush=True)


# --------------------------------------------------------------------------
# protocol, episodes and paths
# --------------------------------------------------------------------------

def check_protocol(protocol: dict[str, Any]) -> None:
    frozen, admission, checks = protocol["frozen"], protocol["admission"], protocol["mechanism_checks"]
    found = {
        "frozen_commit": frozen["commit"], "seeds": protocol["seeds"], "config_index": frozen["config_index"],
        "config": frozen["config"], "floor_px": admission["floor_px"], "frozen_floor_px": admission["frozen_floor_px"],
        "scopes": protocol["scopes"], "m2": {k: checks["M2"][k] for k in ("episode", "set", "seed", "scope")},
        "m4": {k: checks["M4"][k] for k in ("episode", "set")}, "bootstrap": protocol["rule"]["bootstrap"],
        "train_threads": frozen["train_threads"], "validation_episodes": REGISTERED["validation_episodes"],
        "train_episodes": REGISTERED["train_episodes"],
    }
    differing = sorted(key for key in REGISTERED if found[key] != REGISTERED[key])
    if differing:
        raise common.EntryRefusal(f"{PROTOCOL_PATH.name} differs from the registered constants: {differing}")
    if rule.BOOTSTRAP != protocol["rule"]["bootstrap"] or list(rule.SEEDS) != protocol["seeds"]:
        raise common.EntryRefusal("p2_03_rule and the protocol disagree on the bootstrap or the seeds")


def load_protocol() -> dict[str, Any]:
    protocol = common.load_json(PROTOCOL_PATH)
    check_protocol(protocol)
    return protocol


def episodes(protocol: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """The S3-03 episode rows ``{"train": [{"episode_id", "frames"}, ...] (252), "validation": [...] (43)}``."""

    rows = common.load_json(common.ROOT / protocol["inputs"]["episodes"])["episodes"]["instance"]
    out = {split: [{"episode_id": str(r["episode_id"]), "frames": int(r["frames"])} for r in rows[split]] for split in SPLITS}
    if (len(out["train"]), len(out["validation"])) != (REGISTERED["train_episodes"], REGISTERED["validation_episodes"]):
        raise common.EntryRefusal(f"S3-03 inputs list {len(out['train'])} train and {len(out['validation'])} validation episodes")
    return out


def frames_of(rows: dict[str, list[dict[str, Any]]]) -> dict[tuple[str, str], int]:
    return {(split, r["episode_id"]): r["frames"] for split in SPLITS for r in rows[split]}


class Paths:
    """Every path of the stage under --data-root, --out and --t2-dest."""

    def __init__(self, protocol: dict[str, Any], args: argparse.Namespace) -> None:
        self.data = Path(args.data_root)
        self.out = Path(args.out)
        self.t2 = Path(args.t2_dest) if getattr(args, "t2_dest", None) else None
        self.frozen_root = Path(args.frozen_root) if getattr(args, "frozen_root", None) else None
        self.restore = protocol["inputs"]["restore"]
        common.refuse_paths([self.data, self.out, self.t2, self.frozen_root], reader=READER)

    def raw(self, split: str) -> Path:
        return self.data / self.restore["raw"][split]

    def geometry(self, split: str) -> Path:
        return self.data / self.restore["geometry"][split]

    def frozen_cache(self, split: str) -> Path:
        return self.data / self.restore["cache"][split]

    def cache(self, variant: str, split: str) -> Path:
        return self.data / CACHE_ROOT / variant / split

    def reid(self) -> Path:
        return self.data / self.restore["reid"]

    def released_run(self) -> Path:
        return self.data / self.restore["released_run_root"]

    def released_heads(self, seed: int) -> Path:
        return self.released_run() / "instance" / "training" / "round1" / "VSMT-lean" / f"s{seed}" / "weights_grouped.json"

    def m2_reference(self, episode: str, seed: int, config_index: int) -> Path | None:
        if self.t2 is None:
            return None
        return (self.t2 / self.restore["s3_03_run_t2"] / "instance" / "audit" / f"VSMT-lean-c{config_index:02d}-s{seed}"
                / episode / "VSMT-lean" / "node_audit.json")

    def work(self, split: str, episode: str) -> Path:
        return self.out / "cache" / split / episode

    def run_root(self, variant: str) -> Path:
        return self.out / "runs" / variant

    def steps(self) -> Path:
        return self.out / "steps"


def run_inputs(paths: Paths, rows: dict[str, list[dict[str, Any]]], cache_roots: dict[str, Path]) -> dict[str, Any]:
    """The ``inputs`` of a frozen ``s3_03_manifest.RunContext`` over the given cache roots (one per split)."""

    return {"roots": {"raw": {s: str(paths.raw(s)) for s in SPLITS}, "geometry": {s: str(paths.geometry(s)) for s in SPLITS},
                      "cache": {"instance": {s: str(cache_roots[s]) for s in SPLITS}}},
            "reid": {"instance": {"file": str(paths.reid())}},
            "episodes": {"instance": {s: list(rows[s]) for s in SPLITS}}, "fronts": ["instance"]}


def step_receipt(paths: Paths, name: str) -> dict[str, Any] | None:
    path = paths.steps() / f"{name}.json"
    return common.load_json(path) if path.is_file() else None


def require_step(paths: Paths, name: str, *, flag: str = "passed") -> dict[str, Any]:
    receipt = step_receipt(paths, name)
    if receipt is None or receipt.get(flag) is not True:
        raise common.EntryRefusal(f"step {name} has not passed ({paths.steps() / (name + '.json')})")
    return receipt


def frozen_worktree(protocol: dict[str, Any], paths: Paths) -> dict[str, Any]:
    root = paths.frozen_root
    if root is None or not (root / protocol["frozen"]["s3_03_manifest"]).is_file():
        raise common.EntryRefusal(f"no frozen worktree at {root}; create it first (see fetch-list)")
    head = common.code_state(root)
    if head["commit"] != protocol["frozen"]["commit"] or head["dirty"]:
        raise common.EntryRefusal(f"{root} is at {head['commit']} (dirty {head['dirty']}), not clean at {protocol['frozen']['commit']}")
    return head


def our_commit(args: argparse.Namespace) -> str:
    state = common.code_state()
    if state["dirty"] and not getattr(args, "allow_dirty", False):
        raise common.EntryRefusal("tracked files differ from HEAD; commit first (or --allow-dirty for a dry check)")
    return str(state["commit"])


def per_worker_gib(protocol: dict[str, Any], paths: Paths, kind: str) -> float:
    """The registered value, raised to the trial's measured peak when the trial has run."""

    registered = float(protocol["workers"]["per_worker_gib"][kind])
    trial = paths.out / "trial.json"
    if trial.is_file():
        measured = (common.load_json(trial).get("peaks_gib") or {}).get(kind)
        if measured:
            return max(registered, float(measured) * 1.2)
    return registered


def workers_for(protocol: dict[str, Any], paths: Paths, kind: str, jobs: int, requested: int | None) -> dict[str, Any]:
    sizing = replay.worker_count(common.resources(), per_worker_gib=per_worker_gib(protocol, paths, kind), protocol=protocol,
                                 jobs=jobs)
    if requested:
        sizing["workers"] = max(1, min(int(requested), sizing["workers"]))
        sizing["requested"] = int(requested)
    return sizing


# --------------------------------------------------------------------------
# set aside, never delete
# --------------------------------------------------------------------------

def set_aside(path: Path, kind: str, *, into: Path | None = None) -> Path | None:
    """Rename ``path`` to ``<name>.<kind>-N`` (in ``into`` when given); returns the new path, None if nothing was there."""

    if not path.exists():
        return None
    parent = into if into is not None else path.parent
    parent.mkdir(parents=True, exist_ok=True)
    n = 1
    while (target := parent / f"{path.name}.{kind}-{n}").exists():
        n += 1
    os.replace(path, target)
    return target


# --------------------------------------------------------------------------
# P2-03a-1: fetch list and inputs
# --------------------------------------------------------------------------

def cmd_fetch_list(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    rows = episodes(protocol)
    t3 = protocol["inputs"]["fetch"]["T3"]
    common.refuse_paths([args.data_root], reader=READER)
    train = [r["episode_id"] for r in rows["train"]]
    selects = boundary.fetch_selects(train, split=t3["split"], kinds=t3["kinds"])
    print(f"git worktree add --detach {args.frozen_root or '<frozen worktree>'} {protocol['frozen']['commit']}"
          "  # skip if it exists (P2-02 made it)")
    listed = ' '.join(selects)
    if args.write:  # 756 prefixes: the command reads them from a file instead of one long line
        Path(args.write).parent.mkdir(parents=True, exist_ok=True)
        Path(args.write).write_text("\n".join(selects) + "\n", encoding="utf-8", newline="\n")
        listed = f"$(cat {args.write})"
    print(f"python ops/vsmt/hf_fetch.py --repo {t3['repo']} --repo-type {t3['repo_type']} --revision {t3['revision']} "
          f"--dest {args.data_root} --select {listed}")
    spec = protocol["inputs"]["dinov2"]["checkpoints"]["vits14"]
    print(f"# DINOv2 ViT-S/14 ({spec['bytes']} bytes, sha256 {spec['sha256']}); the ViT-B/14 checkpoint of P2-01 is reused")
    print(f"wget -O <checkpoint dir>/dinov2_vits14_pretrain.pth {spec['url']}")
    print(f"sha256sum <checkpoint dir>/dinov2_vits14_pretrain.pth  # must print {spec['sha256']}")
    say(f"T3 train: {len(train)} episodes, {sum(r['frames'] for r in rows['train'])} frames; "
        f"{protocol['inputs']['fetch']['already_on_disk']}")
    return 0


def protocol_elu_p_values(paths: Paths) -> dict[str, Any] | None:
    """The registered instance ELU-P values read from the frozen worktree's S0-05 contract (None without a worktree)."""

    contract = (paths.frozen_root or Path("/nonexistent")) / "configs" / "vsmt" / "lean_s0_arms_v2.json"
    if not contract.is_file():
        return None
    block = common.load_json(contract)["arms"]["ELU-P"]["fitted"]
    return {name: block[name] for name in ("initial_log_odds", "persistence_log_decay_per_tick", "match_gain")}


def cmd_inputs(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    paths = Paths(protocol, args)
    rows = episodes(protocol)
    problems: list[str] = []
    try:
        head = frozen_worktree(protocol, paths)
    except common.EntryRefusal as exc:
        head, problems = None, [str(exc)]
    present = {split: 0 for split in SPLITS}
    for split in SPLITS:
        for row in rows[split]:
            episode = row["episode_id"]
            raw = paths.raw(split) / episode
            cache = paths.frozen_cache(split) / episode
            missing = [name for name, path in (("raw receipt", raw / "receipt.json"), ("cache receipt", cache / "receipt.json"),
                                               ("cache seal", cache / "episode_seal.json"),
                                               ("geometry", paths.geometry(split) / episode)) if not path.exists()]
            if not missing and common.load_json(cache / "receipt.json").get("status") != "succeeded":
                missing.append("cache receipt not succeeded")
            if not missing and len(list((raw / "public").glob("*.frame.json"))) != row["frames"]:
                missing.append(f"public frames != {row['frames']}")
            if missing:
                problems.append(f"{split}/{episode}: {', '.join(missing)}")
            else:
                present[split] += 1
    checkpoints = {}
    for name, spec in protocol["inputs"]["dinov2"]["checkpoints"].items():
        path = Path(getattr(args, f"{name}_checkpoint") or "")
        if not path.is_file():
            problems.append(f"dinov2 {name} checkpoint missing: {path}")
            continue
        digest = common.file_sha256(path)
        checkpoints[name] = {"path": str(path), "sha256": digest, "matches": digest == spec["sha256"]}
        if digest != spec["sha256"]:
            problems.append(f"dinov2 {name} checkpoint digest {digest[:16]} is not the registered one")
    repository = Path(args.dinov2_repository or "")
    if not repository.is_dir() or common.code_state(repository)["commit"] != protocol["inputs"]["dinov2"]["repository_commit"]:
        problems.append(f"dinov2 repository {repository} is not at {protocol['inputs']['dinov2']['repository_commit'][:12]}")
    for path in [paths.reid(), *(paths.released_heads(seed) for seed in protocol["seeds"])]:
        if not path.is_file():
            problems.append(f"missing: {path}")
    m2 = protocol["mechanism_checks"]["M2"]
    reference = paths.m2_reference(m2["episode"], int(m2["seed"]), int(protocol["frozen"]["config_index"]))
    if reference is None or not reference.is_file():
        problems.append(f"M2 reference audit missing: {reference} (give --t2-dest)")
    released_fit = paths.released_run() / "instance" / "fit" / "elu_p_values.json"
    fit_matches = None  # T0 may not carry the fit file; when it does, its values must be the registered ones
    if released_fit.is_file():
        registered = protocol_elu_p_values(paths)
        fit_matches = registered is not None and common.load_json(released_fit).get("values") == registered
        if not fit_matches:
            problems.append(f"{released_fit} holds other ELU-P values than the registered S0-05 ones")
    free_gib = round(shutil.disk_usage(paths.data).free / common.GIB, 1) if paths.data.exists() else None
    receipt = {"step": "P2-03a-1", "checked_utc": common.utc_now(), "code_commit": common.code_state()["commit"],
               "frozen_worktree": head, "episodes_present": present, "checkpoints": checkpoints,
               "released_fit_values_match": fit_matches, "disk_free_gib": free_gib, "problems": problems,
               "passed": not problems}
    common.write_json(paths.steps() / "inputs.json", receipt)
    say(f"inputs: train {present['train']}/{len(rows['train'])}, validation {present['validation']}/{len(rows['validation'])}, "
        f"{len(problems)} problems, {free_gib} GiB free")
    for problem in problems[:20]:
        say(f"  {problem}")
    return 0 if not problems else 3


# --------------------------------------------------------------------------
# P2-03a-2: caches
# --------------------------------------------------------------------------

def cache_task(paths: Paths, split: str, episode: str, frames: int, commit: str, protocol: dict[str, Any],
               min_free_gib: float) -> dict[str, Any]:
    return {"split": split, "episode_id": episode, "frames": frames, "raw": str(paths.raw(split) / episode),
            "frozen_cache": str(paths.frozen_cache(split) / episode),
            "caches": {v: str(paths.cache(v, split) / episode) for v in VARIANTS},
            "stripped": str(paths.cache("MS-stripped", split) / episode), "work": str(paths.work(split, episode)),
            "commit": commit, "frozen_commit": protocol["frozen"]["commit"], "frozen_root": str(paths.frozen_root),
            "min_free_gib": min_free_gib}


def phase_receipt(task: dict[str, Any], phase: str, variant: str | None = None) -> Path:
    name = f"{phase}_receipt.json" if variant is None else f"{phase}_{variant}_receipt.json"
    return Path(task["work"]) / name


def phase_outputs(phase: str, variant: str | None) -> tuple[str, ...]:
    """Work-directory files a phase writes (set aside with its receipt before a rerun)."""

    return {"plan": ("plan.json.gz",), "encode": ("descriptors.npz", "encode.json"),
            "check": (f"check_{variant}.json",)}.get(phase, ())


def phase_target(task: dict[str, Any], phase: str, variant: str | None) -> Path | None:
    """The cache directory a phase writes (write: the variant's cache; strip: the stripped cache)."""

    return Path(task["caches"][variant]) if phase == "write" else Path(task["stripped"]) if phase == "strip" else None


def phase_state(task: dict[str, Any], phase: str, variant: str | None = None) -> str:
    """``done``, ``failed``, ``interrupted`` (a cache directory or its partial without a receipt) or ``new``.

    >>> phase_state({"work": "/nonexistent", "episode_id": "e"}, "plan")
    'new'
    """

    receipt = phase_receipt(task, phase, variant)
    target = phase_target(task, phase, variant)
    if not receipt.is_file():
        if target is not None and (target.exists() or target.with_name(target.name + ".partial").exists()):
            return "interrupted"
        return "new"
    body = common.load_json(receipt)
    if body.get("status") != "succeeded":
        return "failed"
    if phase == "write":
        seal = target / "p2_ms_seal.json"
        return "done" if seal.is_file() and common.load_json(seal).get("payload_sha256") == body.get("ms_seal_sha256") else "failed"
    if phase == "strip":
        strip = target / "p2_strip.json"
        return "done" if strip.is_file() and common.load_json(strip).get("episode_seal_sha256") == body.get("episode_seal_sha256") else "failed"
    names = list((body.get("outputs") or {}).keys()) or list(phase_outputs(phase, variant))
    return "done" if common.receipt_succeeded(receipt, names) else "failed"


def prepare_phase(tasks: list[dict[str, Any]], phase: str, variant: str | None, *, retry_failed: bool,
                  paths: Paths) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Tasks to run; failed tasks are blocked unless --retry-failed, which renames their outputs first."""

    todo, blocked, moved = [], [], []
    for task in tasks:
        state = phase_state(task, phase, variant)
        if state == "done":
            continue
        if state == "failed" and not retry_failed:
            blocked.append(f"{task['split']}/{task['episode_id']}")
            continue
        kind = "failed" if state == "failed" else "interrupted"
        if state in ("failed", "interrupted"):
            receipt = phase_receipt(task, phase, variant)
            kept = common.keep_failed_receipt(receipt) if receipt.is_file() else None
            moved += [str(kept)] if kept else []
            target = phase_target(task, phase, variant)
            if target is not None:  # outside the cache roots the runner reads
                aside = paths.data / CACHE_ROOT / "set-aside" / (variant or "MS-stripped") / task["split"]
                for path in (target, target.with_name(target.name + ".partial")):
                    renamed = set_aside(path, kind, into=aside)
                    moved += [str(renamed)] if renamed else []
            for name in phase_outputs(phase, variant):
                renamed = set_aside(Path(task["work"]) / name, kind)
                moved += [str(renamed)] if renamed else []
        todo.append({**task, "variant": variant} if variant else task)
    return todo, blocked, moved


def run_cache_phase(phase: str, tasks: list[dict[str, Any]], paths: Paths, args: argparse.Namespace, *,
                    variant: str | None, workers: int, loader_workers: int = 0) -> dict[str, Any]:
    tag = phase if variant is None else f"{phase}_{variant}"
    files = paths.steps() / "cache"
    files.mkdir(parents=True, exist_ok=True)
    tasks_file = common.write_json(files / f"{tag}_tasks.json", tasks)
    summary = files / f"{tag}_summary.json"
    argv = [sys.executable, "-X", "utf8", str(CACHE_SCRIPT), phase, "--tasks", str(tasks_file),
            "--frozen-root", str(paths.frozen_root), "--workers", str(workers), "--summary", str(summary)]
    if phase == "encode":
        argv += ["--dinov2-repository", str(args.dinov2_repository), "--vits14-checkpoint", str(args.vits14_checkpoint),
                 "--vitb14-checkpoint", str(args.vitb14_checkpoint), "--device", args.device,
                 "--loader-workers", str(loader_workers),
                 "--batch-size", str(args.batch_size)]
    say(f"{tag}: {len(tasks)} tasks on {workers} workers")
    started = time.time()
    code = subprocess.run(argv, cwd=str(common.ROOT), env={**os.environ, **JOB_THREAD_ENV}).returncode
    return {"phase": phase, "variant": variant, "tasks": len(tasks), "workers": workers, "returncode": int(code),
            "wall_seconds": round(time.time() - started, 1), "summary": str(summary) if summary.is_file() else None}


def cache_totals(tasks: list[dict[str, Any]], variants: list[str]) -> dict[str, Any]:
    """M1 and M3 over every task of each variant, from the check reports on disk."""

    out = {}
    for variant in variants:
        totals = {"episodes": len(tasks), "checked": 0, "passed": 0, "m1_frames": 0, "m1_identical": 0, "m3_frames": 0,
                  "m3_pure": 0, "small_fragments": 0, "failed_episodes": []}
        for task in tasks:
            path = Path(task["work"]) / f"check_{variant}.json"
            receipt = phase_receipt(task, "check", variant)
            if not (path.is_file() and receipt.is_file()):
                continue  # not checked yet, or the check raised before its report (its receipt names the error)
            if phase_state(task, "check", variant) != "done" and common.load_json(receipt).get("reason") != "mechanism_check_failed":
                continue
            report = common.load_json(path)
            totals["checked"] += 1
            totals["passed"] += int(bool(report["passed"]))
            totals["m1_frames"] += report["m1"]["frames"]
            totals["m1_identical"] += report["m1"]["identical"]
            totals["m3_frames"] += report["m3"]["frames"]
            totals["m3_pure"] += report["m3"]["pure"]
            totals["small_fragments"] += report["m1"]["small_fragments"]
            if not report["passed"]:
                totals["failed_episodes"].append(f"{task['split']}/{task['episode_id']}")
        totals["complete"] = totals["checked"] == totals["passed"] == totals["episodes"]
        out[variant] = totals
    return out


def cmd_cache(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    paths = Paths(protocol, args)
    commit = our_commit(args)
    frozen_worktree(protocol, paths)
    require_step(paths, "inputs")
    rows = episodes(protocol)
    splits = args.splits.split(",") if args.splits else list(SPLITS)
    variants = args.variants.split(",") if args.variants else list(VARIANTS)
    if set(variants) - set(VARIANTS) or set(splits) - set(SPLITS):
        raise common.EntryRefusal(f"variants {variants} or splits {splits} are not registered")
    only = set(args.episodes.split(",")) if args.episodes else None
    tasks = [cache_task(paths, split, r["episode_id"], r["frames"], commit, protocol, args.min_free_gib)
             for split in splits for r in rows[split] if only is None or r["episode_id"] in only]
    common.refuse_paths([p for t in tasks for p in (t["raw"], t["frozen_cache"], t["work"], *t["caches"].values())], reader=READER)
    phases: list[dict[str, Any]] = []
    blocked_all: dict[str, list[str]] = {}
    moved_all: list[str] = []

    def stage(phase: str, variant: str | None, kind: str, ready: Callable[[dict[str, Any]], bool]) -> bool:
        candidates = [t for t in tasks if ready(t)]
        todo, blocked, moved = prepare_phase(candidates, phase, variant, retry_failed=args.retry_failed, paths=paths)
        tag = phase if variant is None else f"{phase}_{variant}"
        blocked_all[tag] = blocked
        moved_all.extend(moved)
        if not todo:
            return True
        free = shutil.disk_usage(paths.out if paths.out.exists() else paths.data).free / common.GIB
        if free < args.min_free_gib:
            say(f"{tag}: only {free:.1f} GiB free, below --min-free-gib {args.min_free_gib}; stopping")
            return False
        loader = 0
        if phase == "encode":  # one GPU process; its data loader takes the CPU workers (sized like a plan worker)
            workers = 1
            loader = workers_for(protocol, paths, kind, 10 ** 6, args.loader_workers)["workers"]
        else:
            workers = workers_for(protocol, paths, kind, len(todo), args.workers)["workers"]
        phases.append(run_cache_phase(phase, todo, paths, args, variant=variant, workers=workers, loader_workers=loader))
        return True

    ok = stage("plan", None, "plan", lambda t: True)
    ok = ok and stage("encode", None, "plan", lambda t: phase_state(t, "plan") == "done")
    for variant in variants:
        ok = ok and stage("write", variant, "write", lambda t: phase_state(t, "encode") == "done")
        ok = ok and stage("check", variant, "write", lambda t, v=variant: phase_state(t, "write", v) == "done")
    totals = cache_totals(tasks, list(VARIANTS))  # both variants from disk, so one-variant runs add up to a pass
    mechanism_failed = any(totals[v]["failed_episodes"] for v in variants)
    complete = all(totals[v]["complete"] for v in variants)
    full = only is None and set(splits) == set(SPLITS)
    receipt = {"step": "P2-03a-2", "code_commit": commit, "finished_utc": common.utc_now(), "splits": splits,
               "variants_run": variants, "episodes": len(tasks), "subset": None if only is None else sorted(only),
               "phases": phases, "blocked": blocked_all, "set_aside": moved_all, "mechanism": totals,
               "passed": bool(full and all(totals[v]["complete"] for v in VARIANTS))}
    name = "cache" if full else f"cache_subset_{int(time.time())}"
    common.write_json(paths.steps() / f"{name}.json", receipt)
    for variant in VARIANTS:
        t = totals[variant]
        say(f"{variant}: {t['passed']}/{t['episodes']} episodes pass M1 and M3 (M1 {t['m1_identical']}/{t['m1_frames']} frames, "
            f"M3 {t['m3_pure']}/{t['m3_frames']}, {t['small_fragments']} small fragments)")
    if mechanism_failed:
        say("a mechanism check failed: stop and report (ruling 88)")
        return 3
    return 0 if complete else 1


# --------------------------------------------------------------------------
# jobs (passes, trainings, audits) and their pool
# --------------------------------------------------------------------------

def job_base(protocol: dict[str, Any], paths: Paths, commit: str) -> dict[str, Any]:
    frozen = protocol["frozen"]
    return {"frozen_root": str(paths.frozen_root), "frozen_commit": frozen["commit"], "our_commit": commit,
            "descriptor": frozen["descriptor"], "dedup_period": int(frozen["dedup_period_ticks"]),
            "config_index": int(frozen["config_index"]), "config": dict(frozen["config"])}


def variant_inputs(paths: Paths, rows: dict[str, list[dict[str, Any]]], variant: str) -> dict[str, Any]:
    roots = {"frozen": {s: paths.frozen_cache(s) for s in SPLITS},
             "stripped": {s: paths.cache("MS-stripped", s) for s in SPLITS}}.get(variant)
    return run_inputs(paths, rows, roots or {s: paths.cache(variant, s) for s in SPLITS})


def read_paths(paths: Paths, split: str, episode: str | None, cache_root: Path) -> list[str]:
    items = [paths.raw(split), paths.geometry(split), cache_root, paths.reid()]
    if episode is not None:
        items += [paths.raw(split) / episode, cache_root / episode]
    return [str(p) for p in items]


def job_outputs_state(job: dict[str, Any]) -> str:
    return replay.job_state(Path(job["out"]))


def set_aside_job(job: dict[str, Any], kind: str, paths: Paths) -> list[str]:
    moved = []
    renamed = set_aside(Path(job["out"]), kind)
    moved += [str(renamed)] if renamed else []
    for extra in job.get("set_aside_with", ()):  # pass outputs and training directories, moved out of the read roots
        source = Path(extra["path"])
        if job["kind"] == "train" and not (source / "training_receipt.json").is_file():
            continue  # an unfinished training resumes from its frozen checkpoint (S3-03 kept it after a crash)
        renamed = set_aside(source, kind, into=Path(extra["into"]))
        moved += [str(renamed)] if renamed else []
    return moved


def launch(job: dict[str, Any], *, stop: threading.Event, min_free_gib: float, disk_root: Path) -> dict[str, Any]:
    """One job process; a process that dies without a receipt gets a failure receipt."""

    if stop.is_set():
        return {"job_id": job["job_id"], "status": "not_started"}
    free_gib = shutil.disk_usage(disk_root).free / common.GIB
    if free_gib < min_free_gib:
        stop.set()
        return {"job_id": job["job_id"], "status": "not_started_low_disk", "free_gib": round(free_gib, 1)}
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    spec = common.write_json(out / "job_spec.json", job)
    started = time.time()
    with (out / "job.log").open("a", encoding="utf-8") as log:
        process = subprocess.run([sys.executable, "-X", "utf8", str(JOB_SCRIPT), "--spec", str(spec)], stdout=log,
                                 stderr=subprocess.STDOUT, cwd=str(common.ROOT), env={**os.environ, **JOB_THREAD_ENV})
    receipt = out / RECEIPT
    if not receipt.is_file():
        common.write_json(receipt, {"job_id": job["job_id"], "status": "failed", "code_commit": job["our_commit"],
                                    "error": f"the job process exited with {process.returncode} without a receipt",
                                    "returncode": process.returncode, "wall_seconds": round(time.time() - started, 1)})
    body = common.load_json(receipt)
    return {"job_id": job["job_id"], "status": body["status"], "returncode": process.returncode,
            "wall_seconds": body.get("wall_seconds"), "peak_rss_mib": body.get("peak_rss_mib"), "error": body.get("error")}


def run_jobs(jobs: list[dict[str, Any]], *, workers: int, retry_failed: bool, min_free_gib: float, paths: Paths) -> dict[str, Any]:
    plan, kept, blocked, moved = [], [], [], []
    for job in sorted(jobs, key=lambda j: (-int(j.get("frames", 0)), j["job_id"])):
        state = job_outputs_state(job)
        if state == "done":
            kept.append(job["job_id"])
            continue
        if state in ("failed", "corrupt"):
            if not retry_failed:
                blocked.append({"job_id": job["job_id"], "state": state})
                continue
            moved += set_aside_job(job, "failed", paths)
        else:  # interrupted, or new with pass output left on disk: set aside (an unfinished training stays to resume)
            moved += set_aside_job(job, "interrupted", paths)
        plan.append(job)
    say(f"{len(plan)} jobs to run on {workers} workers ({len(kept)} kept, {len(blocked)} failed and blocked, "
        f"{len(moved)} paths set aside)")
    paths.out.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    results = []
    if plan:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(launch, job, stop=stop, min_free_gib=min_free_gib, disk_root=paths.out) for job in plan]
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                say(f"{result['job_id']}: {result['status']} ({result.get('wall_seconds')} s) [{len(results)}/{len(plan)}]"
                    + (f" -- {result['error']}" if result.get("error") else ""))
    failed = [r for r in results if r["status"] != "succeeded"]
    return {"workers": workers, "planned": len(plan), "kept": len(kept), "blocked": blocked, "set_aside": moved,
            "results": sorted(results, key=lambda r: r["job_id"]), "failed": len(failed), "stopped_for_disk": stop.is_set(),
            "complete": not failed and not blocked and not stop.is_set()}


def pass_job(protocol: dict[str, Any], paths: Paths, rows: dict[str, list[dict[str, Any]]], commit: str, *, variant: str,
             round_index: int, episode: str, frames: int, run_root: Path, jobs_root: Path, heads_override: Path | None = None
             ) -> dict[str, Any]:
    arm = "ELU-P" if round_index == 0 else "VSMT-lean"
    output = run_root / "instance" / f"round{round_index}" / episode
    return {**job_base(protocol, paths, commit), "job_id": f"{variant}/r{round_index}/{episode}", "kind": "pass",
            "variant": variant, "cache_kind": variant, "round": round_index, "split": "train", "episode_id": episode,
            "frames": frames, "run_root": str(run_root), "inputs": variant_inputs(paths, rows, variant),
            "heads_override": str(heads_override) if heads_override else None,
            "read_paths": read_paths(paths, "train", episode, paths.cache(variant, "train")),
            "out": str(jobs_root / variant / f"r{round_index}" / episode),
            "set_aside_with": [{"path": str(output), "into": str(paths.out / "set-aside" / variant / f"round{round_index}")}],
            "pass_arm": arm}


def setup_job(protocol: dict[str, Any], paths: Paths, rows: dict[str, list[dict[str, Any]]], commit: str, *, variant: str,
              run_root: Path, jobs_root: Path) -> dict[str, Any]:
    return {**job_base(protocol, paths, commit), "job_id": f"{variant}/setup", "kind": "setup", "variant": variant,
            "cache_kind": variant, "run_root": str(run_root), "inputs": variant_inputs(paths, rows, variant),
            "read_paths": [], "out": str(jobs_root / variant / "setup")}


def train_job(protocol: dict[str, Any], paths: Paths, rows: dict[str, list[dict[str, Any]]], commit: str, *, variant: str,
              round_index: int, seed: int, run_root: Path, jobs_root: Path) -> dict[str, Any]:
    folder = run_root / "instance" / "training" / f"round{round_index}" / "VSMT-lean" / f"s{seed}"
    return {**job_base(protocol, paths, commit), "job_id": f"{variant}/t{round_index}/s{seed}", "kind": "train",
            "variant": variant, "cache_kind": variant, "round": round_index, "seed": seed, "run_root": str(run_root),
            "inputs": variant_inputs(paths, rows, variant), "read_paths": [str(run_root)],
            "out": str(jobs_root / variant / f"t{round_index}" / f"s{seed}"),
            "set_aside_with": [{"path": str(folder), "into": str(paths.out / "set-aside" / variant / "training" / f"round{round_index}")}],
            "frames": 10 ** 9}


def audit_job(protocol: dict[str, Any], paths: Paths, rows: dict[str, list[dict[str, Any]]], commit: str, *, arm: str,
              scope: str, episode: str, frames: int, seed: int, out: Path, cache_kind: str | None = None,
              run_root: Path | None = None, m2_reference: Path | None = None) -> dict[str, Any]:
    kind = cache_kind or arm
    root = run_root or (paths.released_run() if arm == "frozen" else paths.run_root(arm))
    inputs = variant_inputs(paths, rows, kind)
    cache_root = Path(inputs["roots"]["cache"]["instance"]["validation"])
    return {**job_base(protocol, paths, commit), "job_id": f"audit/{arm}/{scope}/{episode}/s{seed}", "kind": "audit",
            "arm": arm, "scope": scope, "episode_id": episode, "seed": seed, "frames": frames, "cache_kind": kind,
            "run_root": str(root), "inputs": inputs, "m2_reference": str(m2_reference) if m2_reference else None,
            "read_paths": read_paths(paths, "validation", episode, cache_root) + [str(root)], "out": str(out)}


# --------------------------------------------------------------------------
# P2-03a-3: trial (M2 and M4)
# --------------------------------------------------------------------------

def cmd_trial(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    paths = Paths(protocol, args)
    commit = our_commit(args)
    frozen_worktree(protocol, paths)
    rows = episodes(protocol)
    frames = frames_of(rows)
    m2, m4 = protocol["mechanism_checks"]["M2"], protocol["mechanism_checks"]["M4"]
    seed, config_index = int(m2["seed"]), int(protocol["frozen"]["config_index"])
    m2_task = cache_task(paths, m2["set"], m2["episode"], frames[(m2["set"], m2["episode"])], commit, protocol, args.min_free_gib)
    m4_task = cache_task(paths, m4["set"], m4["episode"], frames[(m4["set"], m4["episode"])], commit, protocol, args.min_free_gib)
    for task, variants in ((m2_task, ["MS"]), (m4_task, list(VARIANTS))):
        for variant in variants:
            if phase_state(task, "check", variant) != "done" or not common.load_json(
                    Path(task["work"]) / f"check_{variant}.json")["passed"]:
                raise common.EntryRefusal(f"run the cache step for {task['split']}/{task['episode_id']} ({variant}) first")
    reference = paths.m2_reference(m2["episode"], seed, config_index)
    if reference is None or not reference.is_file():
        raise common.EntryRefusal(f"M2 reference audit missing: {reference} (give --t2-dest)")
    trial_root = paths.out / "trial"
    # M2 input: the stripped MS cache
    if phase_state(m2_task, "strip") != "done":
        todo, blocked, _ = prepare_phase([m2_task], "strip", None, retry_failed=args.retry_failed, paths=paths)
        if blocked:
            raise common.EntryRefusal(f"the strip of {m2['episode']} failed; --retry-failed sets it aside")
        if todo:  # prepare_phase has set aside a failed or interrupted stripped cache
            run_cache_phase("strip", todo, paths, args, variant=None, workers=1)
    if phase_state(m2_task, "strip") != "done":
        raise common.EntryRefusal("the strip phase did not succeed; see its receipt")
    m2_job = audit_job(protocol, paths, rows, commit, arm="frozen", scope=m2["scope"], episode=m2["episode"],
                       frames=m2_task["frames"], seed=seed, out=trial_root / "m2", cache_kind="stripped",
                       run_root=paths.released_run(), m2_reference=reference)
    m2_job["job_id"] = f"trial/m2/{m2['episode']}/s{seed}"
    # M4: setup, a round-0 pass and a round-1-shaped pass (released seed-7 heads) on the MS cache of one train episode
    run_root, jobs_root = trial_root / "runs" / "MS", trial_root / "jobs"
    setup = setup_job(protocol, paths, rows, commit, variant="MS", run_root=run_root, jobs_root=jobs_root)
    r0 = pass_job(protocol, paths, rows, commit, variant="MS", round_index=0, episode=m4["episode"], frames=m4_task["frames"],
                  run_root=run_root, jobs_root=jobs_root)
    r1 = pass_job(protocol, paths, rows, commit, variant="MS", round_index=1, episode=m4["episode"], frames=m4_task["frames"],
                  run_root=run_root, jobs_root=jobs_root, heads_override=paths.released_heads(seed))
    pools = [run_jobs([setup], workers=1, retry_failed=args.retry_failed, min_free_gib=args.min_free_gib, paths=paths)]
    if pools[0]["complete"]:
        pools.append(run_jobs([m2_job, r0], workers=2, retry_failed=args.retry_failed, min_free_gib=args.min_free_gib, paths=paths))
    if all(p["complete"] for p in pools):
        pools.append(run_jobs([r1], workers=1, retry_failed=args.retry_failed, min_free_gib=args.min_free_gib, paths=paths))
    m2_receipt = common.load_json(Path(m2_job["out"]) / RECEIPT) if (Path(m2_job["out"]) / RECEIPT).is_file() else {}
    m2_result = common.load_json(Path(m2_job["out"]) / "p2_job.json")["m2"] if (Path(m2_job["out"]) / "p2_job.json").is_file() else None
    receipts = {name: (common.load_json(Path(job["out"]) / RECEIPT) if (Path(job["out"]) / RECEIPT).is_file() else {})
                for name, job in (("r0", r0), ("r1", r1))}
    cache_receipts = {}
    for name in ("plan", "encode", "write_MS", "write_MS-F", "check_MS", "check_MS-F"):
        path = Path(m4_task["work"]) / f"{name}_receipt.json"
        cache_receipts[name] = common.load_json(path) if path.is_file() else {}
    timings = trial_timings(m4_task["frames"], m2_task["frames"], cache_receipts, receipts, m2_receipt)
    predictions = predict(rows, protocol, timings)
    peaks = {"plan": _gib(cache_receipts["plan"].get("peak_rss_mib")),
             "write": _gib(max(cache_receipts[k].get("peak_rss_mib") or 0 for k in ("write_MS", "write_MS-F", "check_MS", "check_MS-F"))),
             "pass": _gib(max(receipts[k].get("peak_rss_mib") or 0 for k in receipts)),
             "audit": _gib(m2_receipt.get("peak_rss_mib"))}
    passed = bool(m2_result and m2_result["identical"] and all(p["complete"] for p in pools))
    trial = {"step": "P2-03a-3", "code_commit": commit, "finished_utc": common.utc_now(),
             "m2": {"episode": m2["episode"], "seed": seed, "reference": str(reference), "result": m2_result,
                    "receipt_status": m2_receipt.get("status")},
             "m4": {"episode": m4["episode"], "frames": m4_task["frames"], "timings": timings,
                    "pass_status": {k: v.get("status") for k, v in receipts.items()}},
             "predictions": predictions, "peaks_gib": peaks, "pools": pools, "passed": passed}
    common.write_json(paths.out / "trial.json", trial)
    say(f"M2: {'identical' if m2_result and m2_result['identical'] else 'NOT identical or not run'}; "
        f"M4 passes: {trial['m4']['pass_status']}")
    say(f"predicted: {json.dumps(predictions['summary'])}")
    if m2_result is not None and not m2_result["identical"]:
        say(f"M2 failed on {m2_result['differing_fields']}: stop and report (ruling 88)")
        return 3
    return 0 if passed else 1


def _gib(mib: Any) -> float | None:
    return None if not mib else round(float(mib) / 1024.0, 2)


def _rate(seconds: Any, frames: int) -> float | None:
    return None if seconds in (None, 0) or not frames else float(seconds) / float(frames)


def trial_timings(m4_frames: int, m2_frames: int, cache: dict[str, dict[str, Any]], passes: dict[str, dict[str, Any]],
                  audit: dict[str, Any]) -> dict[str, Any]:
    """Seconds per frame of each measured part (CPU seconds for CPU jobs: one thread each)."""

    return {"plan_s_per_frame": _rate(cache["plan"].get("wall_seconds"), m4_frames),
            "encode_gpu_s_per_frame": _rate(cache["encode"].get("gpu_seconds"), m4_frames),
            "encode_wall_s_per_frame": _rate(cache["encode"].get("wall_seconds"), m4_frames),
            "write_s_per_frame": {v: _rate(cache[f"write_{v}"].get("wall_seconds"), m4_frames) for v in VARIANTS},
            "check_s_per_frame": {v: _rate(cache[f"check_{v}"].get("wall_seconds"), m4_frames) for v in VARIANTS},
            "cache_bytes_per_frame": {v: _rate((cache[f"write_{v}"].get("bytes_written")), m4_frames) for v in VARIANTS},
            "r0_s_per_frame": _rate(passes["r0"].get("run_seconds"), m4_frames),
            "r1_s_per_frame": _rate(passes["r1"].get("run_seconds"), m4_frames),
            "audit_s_per_frame": _rate(audit.get("run_seconds"), m2_frames)}


def predict(rows: dict[str, list[dict[str, Any]]], protocol: dict[str, Any], timings: dict[str, Any]) -> dict[str, Any]:
    """CPU-hours, GPU-hours and disk of the full step from the trial rates (trainings: D-225-P3 item 8 estimates)."""

    train = sum(r["frames"] for r in rows["train"])
    validation = sum(r["frames"] for r in rows["validation"])
    every = train + validation

    def hours(rate: float | None, frames: int, times: int = 1) -> float | None:
        return None if rate is None else round(rate * frames * times / 3600.0, 1)

    variants = len(VARIANTS)
    seeds = len(protocol["seeds"])
    out = {
        "frames": {"train": train, "validation": validation},
        "cache_cpu_hours": {"plan": hours(timings["plan_s_per_frame"], every),
                            "write_and_check": None if None in (*timings["write_s_per_frame"].values(), *timings["check_s_per_frame"].values())
                            else round(sum((timings["write_s_per_frame"][v] + timings["check_s_per_frame"][v]) * every for v in VARIANTS) / 3600.0, 1)},
        "encode_gpu_hours": hours(timings["encode_gpu_s_per_frame"], every),
        "encode_wall_hours": hours(timings["encode_wall_s_per_frame"], every),
        "cache_disk_gib": None if None in timings["cache_bytes_per_frame"].values()
        else round(sum(timings["cache_bytes_per_frame"][v] for v in VARIANTS) * every / common.GIB, 1),
        "pass_cpu_hours": {"r0": hours(timings["r0_s_per_frame"], train, variants), "r1": hours(timings["r1_s_per_frame"], train, variants)},
        "training_cpu_hours_registered_estimate": {"t0": 5 * variants, "t1": 65 * variants, "source": "D-225-P3 item 8, per arm"},
        "audit_cpu_hours": hours(timings["audit_s_per_frame"], validation, 3 * 2 * seeds),
    }
    cpu = [v for v in (out["cache_cpu_hours"]["plan"], out["cache_cpu_hours"]["write_and_check"], out["pass_cpu_hours"]["r0"],
                       out["pass_cpu_hours"]["r1"], out["audit_cpu_hours"]) if v is not None]
    out["summary"] = {"cpu_hours_measured_parts": round(sum(cpu), 1), "training_cpu_hours_estimate": 70 * variants,
                      "gpu_hours": out["encode_gpu_hours"], "cache_disk_gib": out["cache_disk_gib"]}
    return out


# --------------------------------------------------------------------------
# P2-03a-4: training
# --------------------------------------------------------------------------

def cmd_train(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    paths = Paths(protocol, args)
    commit = our_commit(args)
    frozen_worktree(protocol, paths)
    require_step(paths, "cache")
    trial = paths.out / "trial.json"
    if not (trial.is_file() and common.load_json(trial).get("passed") is True):
        raise common.EntryRefusal("the trial (P2-03a-3) has not passed")
    rows = episodes(protocol)
    variants = args.variants.split(",") if args.variants else list(VARIANTS)
    if set(variants) - set(VARIANTS):
        raise common.EntryRefusal(f"variants {variants} are not registered")
    jobs_root = paths.out / "jobs"
    seeds = [int(s) for s in protocol["seeds"]]
    stages: list[tuple[str, Callable[[str], list[dict[str, Any]]], str]] = [
        ("setup", lambda v: [setup_job(protocol, paths, rows, commit, variant=v, run_root=paths.run_root(v), jobs_root=jobs_root)], "pass"),
        ("r0", lambda v: [pass_job(protocol, paths, rows, commit, variant=v, round_index=0, episode=r["episode_id"], frames=r["frames"],
                                   run_root=paths.run_root(v), jobs_root=jobs_root) for r in rows["train"]], "pass"),
        ("t0", lambda v: [train_job(protocol, paths, rows, commit, variant=v, round_index=0, seed=seeds[0],
                                    run_root=paths.run_root(v), jobs_root=jobs_root)], "train"),
        ("r1", lambda v: [pass_job(protocol, paths, rows, commit, variant=v, round_index=1, episode=r["episode_id"], frames=r["frames"],
                                   run_root=paths.run_root(v), jobs_root=jobs_root) for r in rows["train"]], "pass"),
        ("t1", lambda v: [train_job(protocol, paths, rows, commit, variant=v, round_index=1, seed=s, run_root=paths.run_root(v),
                                    jobs_root=jobs_root) for s in seeds], "train"),
    ]
    pools = {}
    complete = True
    for name, build, kind in stages:
        jobs = [job for variant in variants for job in build(variant)]
        sizing = workers_for(protocol, paths, kind, len(jobs), args.workers)
        say(f"{name}: {len(jobs)} jobs, workers {sizing['workers']} ({sizing['rule']})")
        pools[name] = {"sizing": sizing, **run_jobs(jobs, workers=sizing["workers"], retry_failed=args.retry_failed,
                                                    min_free_gib=args.min_free_gib, paths=paths)}
        if not pools[name]["complete"]:
            complete = False
            say(f"{name} is not complete; later stages wait (see {paths.steps() / 'train.json'})")
            break
    heads = {v: {s: str(paths.run_root(v) / "instance" / "training" / "round1" / "VSMT-lean" / f"s{s}" / "weights_grouped.json")
                 for s in seeds} for v in variants}
    receipt = {"step": "P2-03a-4", "code_commit": commit, "finished_utc": common.utc_now(), "variants": variants,
               "pools": {k: {**v, "results": v["results"][-50:]} for k, v in pools.items()}, "heads": heads,
               "complete": bool(complete), "passed": bool(complete and set(variants) == set(VARIANTS))}
    common.write_json(paths.steps() / f"{train_receipt_name(variants)}.json", receipt)
    return 0 if complete else 1


def train_receipt_name(variants: list[str]) -> str:
    """``train`` (steps/train.json) for both variants, ``train_MS`` for one (a run per variant when the disk is short)."""

    return "train" if set(variants) == set(VARIANTS) else f"train_{'_'.join(variants)}"


def trained(paths: Paths, arm: str) -> bool:
    """Every t1 training of ``arm`` finished (a both-variant or a one-variant receipt) and its five heads exist."""

    receipts = [step_receipt(paths, train_receipt_name(list(VARIANTS))), step_receipt(paths, train_receipt_name([arm]))]
    done = any(r and r.get("complete") is True and arm in r.get("variants", []) for r in receipts)
    heads = [paths.run_root(arm) / "instance" / "training" / "round1" / "VSMT-lean" / f"s{seed}" / "weights_grouped.json"
             for seed in REGISTERED["seeds"]]
    return bool(done and all(path.is_file() for path in heads))


# --------------------------------------------------------------------------
# P2-03a-5: validation audits
# --------------------------------------------------------------------------

def audit_jobs(protocol: dict[str, Any], paths: Paths, rows: dict[str, list[dict[str, Any]]], commit: str,
               arms: list[str]) -> list[dict[str, Any]]:
    out = []
    for arm in arms:
        for scope in rule.SCOPES:
            for row in rows["validation"]:
                for seed in protocol["seeds"]:
                    out.append(audit_job(protocol, paths, rows, commit, arm=arm, scope=scope, episode=row["episode_id"],
                                         frames=row["frames"], seed=int(seed),
                                         out=paths.out / "audits" / arm / scope / row["episode_id"] / f"s{seed}"))
    return out


def cmd_validate(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    paths = Paths(protocol, args)
    commit = our_commit(args)
    frozen_worktree(protocol, paths)
    require_step(paths, "cache")
    arms = args.arms.split(",") if args.arms else list(rule.ARMS)
    if set(arms) - set(rule.ARMS):
        raise common.EntryRefusal(f"arms {arms} are not registered")
    untrained = [arm for arm in arms if arm in VARIANTS and not trained(paths, arm)]
    if untrained:
        raise common.EntryRefusal(f"the trainings (P2-03a-4) of {untrained} have not completed, or heads are missing")
    if "frozen" in arms:
        missing = [str(paths.released_heads(int(seed))) for seed in protocol["seeds"] if not paths.released_heads(int(seed)).is_file()]
        if missing:
            raise common.EntryRefusal(f"released heads missing: {missing[:2]}")
    rows = episodes(protocol)
    jobs = audit_jobs(protocol, paths, rows, commit, arms)
    sizing = workers_for(protocol, paths, "audit", len(jobs), args.workers)
    say(f"validate: {len(jobs)} audits ({', '.join(arms)} x {len(rule.SCOPES)} scopes x {len(protocol['seeds'])} seeds x "
        f"{len(rows['validation'])} episodes), workers {sizing['workers']}")
    pool = run_jobs(jobs, workers=sizing["workers"], retry_failed=args.retry_failed, min_free_gib=args.min_free_gib, paths=paths)
    receipt = {"step": "P2-03a-5", "code_commit": commit, "finished_utc": common.utc_now(), "arms": arms, "sizing": sizing,
               "jobs": len(jobs), **{k: v for k, v in pool.items() if k != "results"},
               "failures": [r for r in pool["results"] if r["status"] != "succeeded"][:50],
               "passed": bool(pool["complete"] and set(arms) == set(rule.ARMS))}
    common.write_json(paths.steps() / ("validate.json" if set(arms) == set(rule.ARMS) else f"validate_{'_'.join(arms)}.json"), receipt)
    return 0 if pool["complete"] else 1


# --------------------------------------------------------------------------
# P2-03a-6: report
# --------------------------------------------------------------------------

def cmd_report(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    paths = Paths(protocol, args)
    commit = our_commit(args)
    rows_in = episodes(protocol)
    jobs = audit_jobs(protocol, paths, rows_in, commit, list(rule.ARMS))
    missing = [job["job_id"] for job in jobs if replay.job_state(Path(job["out"])) != "done"]
    if missing:
        raise common.EntryRefusal(f"{len(missing)} audits are not done (first: {missing[:3]})")
    payloads = [common.load_json(Path(job["out"]) / "p2_job.json") for job in jobs]
    rows = sorted((rule.rule_row(payload) for payload in payloads),
                  key=lambda r: (rule.ARMS.index(r["arm"]), list(rule.SCOPES).index(r["scope"]), r["episode_id"], r["seed"]))
    consistency = rule.scope_consistency(rows)
    evaluation = rule.evaluate(rows, expected_houses=REGISTERED["validation_episodes"])
    cache = step_receipt(paths, "cache") or {}
    trial = common.load_json(paths.out / "trial.json") if (paths.out / "trial.json").is_file() else {}
    mechanism = {"M1_M3": cache.get("mechanism"), "cache_step_passed": cache.get("passed"),
                 "M2": (trial.get("m2") or {}).get("result"), "M4": trial.get("m4"), "trial_passed": trial.get("passed"),
                 "scope_consistency": consistency}
    valid = bool(cache.get("passed") and trial.get("passed") and all(trained(paths, arm) for arm in VARIANTS)
                 and consistency["identical"])
    export = {"schema_version": "p2-03a-report-v1", "decision": "D-225-P3 item 7", "code_commit": commit,
              "frozen_commit": protocol["frozen"]["commit"], "created_utc": common.utc_now(),
              "protocol_sha256": common.file_sha256(PROTOCOL_PATH), "mechanism_checks": mechanism,
              "mechanism_checks_passed": valid, "rule": evaluation, "rows": rows,
              "status": "implemented and run; the reading is valid only if every mechanism check passed"}
    target = Path(args.export) if args.export else common.ROOT / "results" / f"p2_03a_{commit[:7]}.json"
    common.write_json(target, export)
    for criterion in evaluation["criteria"]:
        gate = criterion["gate"]
        say(f"{criterion['name']}: {criterion['metric']} {criterion['scope']} scope, MS - frozen lower bound "
            f"{gate.get('lower_bound_two_level')}, 82-1 {gate.get('stable_82_1')} -> {'pass' if criterion['passed'] else 'fail'}")
    say(f"P2-03a {'passes' if evaluation['passed'] else 'fails'} (mechanism checks {'passed' if valid else 'NOT all passed'}); "
        f"wrote {target}")
    return 0 if valid else 3


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common_args(p: argparse.ArgumentParser, *, frozen: bool = True) -> None:
        p.add_argument("--data-root", default="/root/autodl-tmp")
        p.add_argument("--out", default="/root/autodl-tmp/p2_runs/p2-03a")
        if frozen:
            p.add_argument("--frozen-root", required=True, help="clean detached worktree of the frozen commit")
        p.add_argument("--allow-dirty", action="store_true")

    def pool_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--workers", type=int, help="cap the derived worker count")
        p.add_argument("--retry-failed", action="store_true", help="set failed outputs aside (.failed-N) and run them again")
        p.add_argument("--min-free-gib", type=float, default=20.0)

    def dinov2_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--dinov2-repository")
        p.add_argument("--vits14-checkpoint")
        p.add_argument("--vitb14-checkpoint")

    p = sub.add_parser("fetch-list", help="P2-03a-1: print the fetch commands")
    p.add_argument("--data-root", default="/root/autodl-tmp")
    p.add_argument("--frozen-root")
    p.add_argument("--write", help="write the --select prefixes to this file and print the command reading it")
    p.set_defaults(func=cmd_fetch_list)
    p = sub.add_parser("inputs", help="P2-03a-1: check every input")
    common_args(p)
    dinov2_args(p)
    p.add_argument("--t2-dest", required=True)
    p.set_defaults(func=cmd_inputs)
    p = sub.add_parser("cache", help="P2-03a-2: MS and MS-F caches, M1 and M3")
    common_args(p)
    pool_args(p)
    dinov2_args(p)
    p.add_argument("--variants", help="MS,MS-F (default both; one at a time if the disk is short)")
    p.add_argument("--splits", help="train,validation (default both)")
    p.add_argument("--episodes", help="comma-separated subset (writes a subset receipt, never the step receipt)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--loader-workers", type=int, help="data-loader workers of the encode phase (default: the CPU worker count)")
    p.add_argument("--batch-size", type=int, default=64)
    p.set_defaults(func=cmd_cache)
    p = sub.add_parser("trial", help="P2-03a-3: M2 and M4")
    common_args(p)
    pool_args(p)
    p.add_argument("--t2-dest", required=True)
    p.set_defaults(func=cmd_trial)
    p = sub.add_parser("train", help="P2-03a-4: r0, t0, r1, t1 per variant")
    common_args(p)
    pool_args(p)
    p.add_argument("--variants")
    p.set_defaults(func=cmd_train)
    p = sub.add_parser("validate", help="P2-03a-5: validation audits on both scopes")
    common_args(p)
    pool_args(p)
    p.add_argument("--arms", help="MS,MS-F,frozen (default all)")
    p.set_defaults(func=cmd_validate)
    p = sub.add_parser("report", help="P2-03a-6: rule A1/A2 and the export")
    common_args(p, frozen=False)
    p.add_argument("--export", help="default results/p2_03a_<commit>.json")
    p.set_defaults(func=cmd_report)
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
