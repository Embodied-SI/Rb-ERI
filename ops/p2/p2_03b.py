#!/usr/bin/env python3
"""P2-03b (DECISIONS P2-03b-P; PLAN section 10, stages P2-S2 and P2-S3): the stage entry.

The C side files have their own entry (``ops/p2/p2_03b_side.py``: trial, run, check per front end and split).  This
entry runs the arm jobs (``ops/p2/p2_03b_job.py``, one process each), the trainings (in-process pool) and the
readings.  Subcommands, in order; each refuses until the receipts it depends on exist:

P2-S2 (P2-dev, seed 7; development choices, ending in the freeze record):
  p2-02i         --front-end F   observe arm with the P2-02i reading on every P2-dev episode (needs the P2-dev side
                                 files of F) -> <out>/jobs/p2_02i/F/...
  p2-02i-report  --front-end F   event rows, the P2-02h rule, the HC decision and the s1 decision
                                 -> <out>/steps/p2_02i_F.json; exit 3 when the front end needs a ruling
  ceilings       --part b1       instance T-B1 under initialisations a and b (C-B1, item 8)
                 --part hc       T-HC (instance) and the SAM 2.1 ceilings with the chosen initialisation, the cell and
                                 tau* of steps/p2_02i_<F>.json
  checks         --part b1|hc    C-B1 and the initialisation choice / C-HC -> <out>/steps/checks_<part>.json; exit 3
                                 when a check fails (then a ruling)
P2-S3 (after the freeze record ``configs/p2/p2_03b_freeze.json``, status approved):
  harvest        --front-end F --round r0|r1   training and selection houses, seed 7; r0 observes (labels on), r1
                                 runs B1 with the t0 B1 heads and B1+HC with the t0 HC heads
  train          --front-end F --round t0|t1   t0: seed 7 on r0 (with the coverage and imitation checks); t1: seeds
                                 7, 19, 31, 43, 59 (SAM 2.1: 7) on r0 + r1 -> <out>/heads/F/<round>/<set>/s<seed>.json
  validate       --front-end F   rule, rule+HC, B1, B1+HC, T-B1, T-HC on the 43 validation episodes (instance 5 seeds,
                                 SAM 2.1 seed 7)
  report                         rows (with the P2-02 frozen, O and OG jobs), R-B1 then R-HC, the SAM 2.1 column,
                                 recall_miss and amortization, r1 - r0 on the selection houses -> --export

The memory is the frozen one (configuration 8, tau_r 0.8; SAM 2.1 configuration 2, tau_r 0.25).  The MS memory of
item 3 is never wired: the user's P2-03a-P pilot ruling of 2026-12-07 stops the full P2-03a and skips P2-03b-2M, so a
freeze record naming any other memory is refused.  Readers refuse any path containing ``/test/`` or ``s3-05-run``.

Workers: min(vCPU - 2, floor((cgroup memory.max - 8 GiB) / per worker)), per worker = max(2.5 GiB, the trial's peak)
(the P2-02 rule); one thread per process; jobs start largest episode first.  A job whose receipt says succeeded with
matching output digests is kept; a failed job is skipped unless --retry-failed (its directory renamed .failed-N); a
directory without a receipt is renamed .interrupted-N.  Nothing is deleted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)
import p2_02_replay as replay  # noqa: E402  (protocol, episodes, job_state, set_aside, worker_count, preflight)
import p2_03b_side as side_entry  # noqa: E402  (episodes per split, side file paths)

PROTOCOL_PATH = common.ROOT / "configs" / "p2" / "p2_03b_protocol.json"
FREEZE_PATH = common.ROOT / "configs" / "p2" / "p2_03b_freeze.json"
JOB_SCRIPT = HERE.parent / "p2_03b_job.py"
JOB_THREAD_ENV = dict(replay.JOB_THREAD_ENV)
READER = "p2_03b"
RECEIPT = "receipt.json"
DEV_SEED = 7
SEEDS = {"instance": (7, 19, 31, 43, 59), "sam2": (7,)}
FRONT_ENDS = ("instance", "sam2")
VALIDATION_ARMS = ("rule", "rule_hc", "B1", "B1_HC", "T_B1", "T_HC")
HEAD_SET_OF = {"B1": "B1", "B1_HC": "HC"}


def say(text: str) -> None:
    print(f"[p2-03b {time.strftime('%H:%M:%S')}] {text}", flush=True)


def load_protocol() -> dict[str, Any]:
    from identity_revision import p2_02i_reading as p2_02i
    from identity_revision import p2_03b_candidates as cands
    from identity_revision import p2_03b_heads as heads
    from identity_revision import p2_03b_side as side

    protocol = common.load_json(PROTOCOL_PATH)
    try:
        cands.validate_protocol(protocol)
        heads.validate_protocol(protocol)
        side.validate_protocol(protocol)
        p2_02i.validate_protocol(protocol)
    except ValueError as exc:
        raise common.EntryRefusal(f"{PROTOCOL_PATH.name} differs from the registered constants: {exc}") from exc
    return protocol


def load_freeze() -> dict[str, Any]:
    """The P2-S2 freeze record (machine copy of the DECISIONS entry); P2-S3 steps refuse without it."""

    if not FREEZE_PATH.is_file():
        raise common.EntryRefusal(f"{FREEZE_PATH} is missing: P2-S3 starts after the freeze record")
    freeze = common.load_json(FREEZE_PATH)
    if freeze.get("status") != "approved":
        raise common.EntryRefusal("the freeze record is not approved")
    for front in FRONT_ENDS:
        entry = freeze.get(front) or {}
        missing = sorted({"hc_cell", "hc_tau", "s1_mode", "initialisation", "memory"} - set(entry))
        if missing:
            raise common.EntryRefusal(f"the freeze record lacks {missing} for {front}")
        if entry["memory"] != "frozen":
            raise common.EntryRefusal(f"memory {entry['memory']} for {front}: only the frozen memory is wired (MS is not wired, P2-03a-P pilot ruling)")
    return freeze


def step_path(out: Path, name: str) -> Path:
    return Path(out) / "steps" / f"{name}.json"


def require_step(out: Path, name: str) -> dict[str, Any]:
    path = step_path(out, name)
    if not path.is_file():
        raise common.EntryRefusal(f"step {name} has no receipt at {path}; run it first")
    return common.load_json(path)


# --------------------------------------------------------------------------
# job specs
# --------------------------------------------------------------------------

def split_roots(p02: dict[str, Any], protocol: dict[str, Any], data: Path, front: str, split: str) -> dict[str, Path]:
    restore = p02["inputs"]["restore"]
    roots = restore["validation"] if split == "validation" else restore["p2_dev"]  # p2_dev and train read the train roots
    cache_split = "validation" if split == "validation" else "train"
    return {"raw": data / roots["raw"], "geometry": data / roots["geometry"],
            "cache": data / protocol["side"]["restore"]["cache"][front][cache_split], "reid": data / restore["reid"][front],
            "heads_root": data / restore["heads"][front]}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def arm_job(ctx: dict[str, Any], *, phase: str, front: str, split: str, episode: str, frames: int, seed: int, arm: str,
            types: list[str] | None, s1_mode: str, hc_cell: str | None, hc_tau: float | None, initialisation: str,
            label_rows: bool, reading: bool, side_file: Path | None, heads_payload: Path | None = None,
            reference: Path | None = None, tag: str | None = None) -> dict[str, Any]:
    protocol, p02, args = ctx["protocol"], ctx["p02"], ctx["args"]
    frozen = protocol["frozen"]
    front_spec = frozen["front_ends"][front]
    roots = split_roots(p02, protocol, Path(args.data_root), front, split)
    heads = roots["heads_root"] / f"s{seed}" / frozen["heads_file"]
    name = arm if tag is None else f"{arm}-{tag}"
    out = Path(args.out) / "jobs" / phase / front / split / episode / f"s{seed}" / name
    entries = [{"config": dict(front_spec["config"]), "output_root": str(out / "audit")}]
    argv = ["--cache-root", str(roots["cache"]), "--episode-root", str(roots["raw"] / episode),
            "--geometry-root", str(roots["geometry"]), "--episode-id", episode, "--arm", frozen["arm"],
            "--descriptor", frozen["descriptor"], "--weights", str(roots["reid"]), "--mask-source", front_spec["mask_source"],
            "--device", "cpu", "--metrics-only", "--manifest-split", "validation" if split == "validation" else "train",
            "--configs", json.dumps(entries), "--heads", str(heads)]
    spec = {"job_id": f"{phase}/{front}/{split}/{episode}/s{seed}/{name}", "phase": phase, "arm": arm, "front_end": front,
            "split": split, "episode_id": episode, "seed": int(seed), "frames": int(frames),
            "config": dict(front_spec["config"]), "config_index": int(front_spec["config_index"]),
            "types": types, "s1_mode": s1_mode, "hc_cell": hc_cell, "hc_tau": hc_tau, "initialisation": initialisation,
            "label_rows": bool(label_rows), "reading": bool(reading),
            "side_file": None if side_file is None else str(side_file),
            "head_set": HEAD_SET_OF.get(arm), "heads_payload": None if heads_payload is None else str(heads_payload),
            "heads_payload_sha256": None if heads_payload is None or not heads_payload.is_file() else file_sha256(heads_payload),
            "reference_job": None if reference is None else str(reference),
            "frozen_root": str(Path(args.frozen_root)) if getattr(args, "frozen_root", None) else None,
            "frozen_commit": frozen["commit"], "node_audit": frozen["node_audit"], "arm_frozen": frozen["arm"],
            "descriptor": frozen["descriptor"], "heads": str(heads), "dedup_period": int(frozen["dedup_period_ticks"]),
            "audit_argv": argv,
            "read_paths": [str(roots["cache"]), str(roots["raw"] / episode), str(roots["geometry"]), str(roots["reid"]),
                           str(heads)],
            "out": str(out), "our_commit": ctx["commit"]}
    common.refuse_paths([p for p in spec["read_paths"]], reader=READER)
    return spec


def side_file(args: argparse.Namespace, front: str, split: str, episode: str) -> Path:
    return side_entry.side_path(Path(args.out), front, split, episode)


def p2_02_reference(args: argparse.Namespace, p02: dict[str, Any], front: str, split: str, episode: str, seed: int,
                    variant: str = "frozen") -> Path | None:
    """The released P2-02 job of (front, set, episode, seed, variant), when --p2-02-out is given."""

    if not getattr(args, "p2_02_out", None):
        return None
    reading = {"set": "validation" if split == "validation" else "p2_dev", "front_end": front}
    return replay.job_dir(Path(args.p2_02_out), reading, episode, seed, variant) / replay.JOB_FILE


def context(args: argparse.Namespace) -> dict[str, Any]:
    protocol = load_protocol()
    state = common.code_state()
    if state["dirty"] and not getattr(args, "allow_dirty", False):
        raise common.EntryRefusal("tracked files differ from HEAD; commit first (or --allow-dirty for a dry check)")
    return {"protocol": protocol, "p02": replay.load_protocol(), "args": args, "commit": state["commit"], "state": state}


def episodes(ctx: dict[str, Any], front: str, split: str) -> dict[str, int]:
    return side_entry.episodes_of(ctx["protocol"], front, split)


def s1_mode_of(ctx: dict[str, Any], front: str, *, from_step: dict[str, Any] | None = None) -> str:
    if front == "instance":
        return ctx["protocol"]["candidates"]["s1_mode"]["instance"]
    if from_step is not None:
        return from_step["s1"]["s1_mode"]
    return ctx["protocol"]["candidates"]["s1_mode"]["sam2"]


# --------------------------------------------------------------------------
# the pool
# --------------------------------------------------------------------------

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


def run_jobs(ctx: dict[str, Any], jobs: list[dict[str, Any]], *, step: str) -> dict[str, Any]:
    args = ctx["args"]
    for job in jobs:
        if job["side_file"] and not Path(job["side_file"]).is_file():
            raise common.EntryRefusal(f"{job['job_id']}: no side file at {job['side_file']} (run p2_03b_side.py first)")
    sizing = replay.worker_count(common.resources(), per_worker_gib=float(ctx["p02"]["workers"]["per_worker_gib"]),
                                 protocol=ctx["p02"], jobs=len(jobs))
    workers = min(sizing["workers"], args.workers) if args.workers else sizing["workers"]
    plan, kept, blocked, moved = [], [], [], []
    for job in sorted(jobs, key=lambda j: (-int(j["frames"]), j["job_id"])):
        path = Path(job["out"])
        state = replay.job_state(path)
        if state == "done":
            kept.append(job["job_id"])
            continue
        if state in ("failed", "corrupt"):
            if not args.retry_failed:
                blocked.append({"job_id": job["job_id"], "state": state})
                continue
            moved.append(str(replay.set_aside(path, "failed")))
        elif state == "interrupted":
            moved.append(str(replay.set_aside(path, "interrupted")))
        plan.append(job)
    say(f"{step}: {len(plan)} jobs on {workers} workers ({len(kept)} kept, {len(blocked)} blocked, {len(moved)} set aside)")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    results = []
    if plan:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(launch, job, stop=stop, min_free_gib=args.min_free_gib, disk_root=Path(args.out))
                       for job in plan]
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                say(f"{result['job_id']}: {result['status']} ({result.get('wall_seconds')} s) [{len(results)}/{len(plan)}]"
                    + (f" -- {result['error']}" if result.get("error") else ""))
    failed = [r for r in results if r["status"] != "succeeded"]
    receipt = {"step": step, "code": ctx["state"], "written_utc": common.utc_now(), "sizing": sizing, "workers": workers,
               "jobs": len(jobs), "planned": len(plan), "kept": len(kept), "blocked": blocked, "set_aside": moved,
               "results": sorted(results, key=lambda r: r["job_id"]), "failed": len(failed),
               "stopped_for_disk": stop.is_set(),
               "complete": all(replay.job_state(Path(job["out"])) == "done" for job in jobs)}
    common.write_json(step_path(Path(args.out), f"run_{step}"), receipt)
    say(f"{step}: complete {receipt['complete']} ({len(failed)} failed, {len(blocked)} blocked)")
    return receipt


def done_jobs(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    missing = [job["job_id"] for job in jobs if replay.job_state(Path(job["out"])) != "done"]
    if missing:
        raise common.EntryRefusal(f"{len(missing)} jobs are not done, e.g. {missing[:3]}")
    return jobs


# --------------------------------------------------------------------------
# P2-S2: P2-02i, ceilings and checks
# --------------------------------------------------------------------------

def p2_02i_jobs(ctx: dict[str, Any], front: str) -> list[dict[str, Any]]:
    args = ctx["args"]
    return [arm_job(ctx, phase="p2_02i", front=front, split="p2_dev", episode=episode, frames=frames, seed=DEV_SEED,
                    arm="observe", types=[], s1_mode=s1_mode_of(ctx, front), hc_cell=None, hc_tau=None, initialisation="a",
                    label_rows=False, reading=True, side_file=side_file(args, front, "p2_dev", episode),
                    reference=p2_02_reference(args, ctx["p02"], front, "p2_dev", episode, DEV_SEED))
            for episode, frames in episodes(ctx, front, "p2_dev").items()]


def cmd_p2_02i(args: argparse.Namespace) -> int:
    ctx = context(args)
    receipt = run_jobs(ctx, p2_02i_jobs(ctx, args.front_end), step=f"p2_02i_{args.front_end}")
    return 0 if receipt["complete"] else 1


def cmd_p2_02i_report(args: argparse.Namespace) -> int:
    from identity_revision import p2_02i_reading as p2_02i

    ctx = context(args)
    jobs = done_jobs(p2_02i_jobs(ctx, args.front_end))
    rows, tables = [], []
    for job in sorted(jobs, key=lambda j: j["episode_id"]):
        out = Path(job["out"])
        history = common.load_json_gz(out / "history.json.gz")
        stored = common.load_json_gz(out / "reading.json.gz")
        rows.extend(p2_02i.event_rows(history["continuity_events"], stored["ticks"], episode_id=job["episode_id"]))
        tables.append(stored["pairs"])
    hc = p2_02i.hc_reading(rows)
    hc["views"] = p2_02i.views_breakdown(rows, hc["rule"])  # descriptive; read by no rule
    decision = p2_02i.hc_decision(hc["rule"], front_end=args.front_end)
    pairs = {"frame": p2_02i.merge_pairs(t["frame"] for t in tables), "record": p2_02i.merge_pairs(t["record"] for t in tables)}
    s1 = p2_02i.s1_decision(pairs["record"])
    if args.front_end == "instance":
        s1 = {**s1, "s1_mode": ctx["protocol"]["candidates"]["s1_mode"]["instance"], "gating": False}
    report = {"step": f"P2-02i {args.front_end}", "code": ctx["state"], "written_utc": common.utc_now(),
              "episodes": len(jobs), "hc": hc, "decision": decision, "pairs": pairs, "s1": s1,
              "events": [{k: v for k, v in row.items() if k != "cells"} for row in rows]}
    common.write_json(step_path(Path(args.out), f"p2_02i_{args.front_end}"), report)
    say(f"P2-02i {args.front_end}: {hc['events']} events, carried {hc['rule']['carried']}, decision {decision['decision']} "
        f"{decision.get('cell')} {decision.get('tau_star')}; s1 {s1['s1_mode']}")
    return 3 if decision["decision"] == "ruling" else 0


def ceiling_jobs(ctx: dict[str, Any], part: str) -> list[dict[str, Any]]:
    args = ctx["args"]
    jobs = []
    if part == "b1":
        for episode, frames in episodes(ctx, "instance", "p2_dev").items():
            for init in ("a", "b"):
                jobs.append(arm_job(ctx, phase="ceilings", front="instance", split="p2_dev", episode=episode, frames=frames,
                                    seed=DEV_SEED, arm="T_B1", types=None, s1_mode=s1_mode_of(ctx, "instance"), hc_cell=None,
                                    hc_tau=None, initialisation=init, label_rows=True, reading=False,
                                    side_file=side_file(args, "instance", "p2_dev", episode), tag=init))
        return jobs
    init = require_step(Path(args.out), "checks_b1")["initialisation"]["chosen"]
    for front in FRONT_ENDS:
        step = require_step(Path(args.out), f"p2_02i_{front}")
        decision = step["decision"]
        s1_mode = s1_mode_of(ctx, front, from_step=step)
        arms = [] if front == "instance" else ["T_B1"]
        if decision["decision"] == "proceed":
            arms.append("T_HC")
        for episode, frames in episodes(ctx, front, "p2_dev").items():
            for arm in arms:
                hc = arm == "T_HC"
                jobs.append(arm_job(ctx, phase="ceilings", front=front, split="p2_dev", episode=episode, frames=frames,
                                    seed=DEV_SEED, arm=arm, types=None, s1_mode=s1_mode,
                                    hc_cell=decision["cell"] if hc else None, hc_tau=decision["tau_star"] if hc else None,
                                    initialisation=init, label_rows=True, reading=False,
                                    side_file=side_file(args, front, "p2_dev", episode), tag=init))
    return jobs


def cmd_ceilings(args: argparse.Namespace) -> int:
    ctx = context(args)
    receipt = run_jobs(ctx, ceiling_jobs(ctx, args.part), step=f"ceilings_{args.part}")
    return 0 if receipt["complete"] else 1


def rows_of(jobs: list[dict[str, Any]], *, arm_name: str | None = None) -> list[dict[str, Any]]:
    from identity_revision import p2_03b_report as report

    return [report.job_row(common.load_json(Path(job["out"]) / "p2_job.json"), arm=arm_name or job["arm"]) for job in jobs]


def frozen_dev_rows(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    from identity_revision import p2_03b_report as report

    args = ctx["args"]
    if not getattr(args, "p2_02_out", None):
        raise common.EntryRefusal("--p2-02-out is needed: the frozen P2-dev rows come from the released P2-02 jobs")
    rows = []
    for episode in episodes(ctx, "instance", "p2_dev"):
        path = p2_02_reference(args, ctx["p02"], "instance", "p2_dev", episode, DEV_SEED)
        if replay.job_state(path.parent) != "done":
            raise common.EntryRefusal(f"the P2-02 frozen job {path.parent} is not done")
        rows.append(report.job_row(common.load_json(path), arm="frozen"))
    return rows


def cmd_checks(args: argparse.Namespace) -> int:
    from identity_revision import p2_03b_report as report

    ctx = context(args)
    if args.part == "b1":
        jobs = done_jobs(ceiling_jobs(ctx, "b1"))
        by_init = {init: rows_of([j for j in jobs if j["initialisation"] == init]) for init in ("a", "b")}
        choice = report.initialisation_choice(by_init["a"], by_init["b"])
        c_b1 = report.check_c_b1(frozen_dev_rows(ctx) + by_init[choice["chosen"]])
        body = {"check": "C-B1 and item 8", "initialisation": choice, "c_b1": c_b1, "passed": c_b1["passed"]}
    else:
        jobs = done_jobs(ceiling_jobs(ctx, "hc"))
        init = require_step(Path(args.out), "checks_b1")["initialisation"]["chosen"]
        b1 = rows_of([j for j in done_jobs(ceiling_jobs(ctx, "b1")) if j["initialisation"] == init])
        hc = rows_of([j for j in jobs if j["front_end"] == "instance" and j["arm"] == "T_HC"])
        if not hc:
            raise common.EntryRefusal("no instance T-HC jobs: the instance HC arms are paused (P2-02i)")
        c_hc = report.check_c_hc(b1 + hc)
        sam2 = rows_of([j for j in jobs if j["front_end"] == "sam2"])
        body = {"check": "C-HC", "c_hc": c_hc, "passed": c_hc["passed"],
                "sam2_ceilings": {"rows": len(sam2), "column": report.sam2_column(sam2) if sam2 else None}}
    body.update({"code": ctx["state"], "written_utc": common.utc_now()})
    common.write_json(step_path(Path(args.out), f"checks_{args.part}"), body)
    say(f"checks {args.part}: passed {body['passed']}")
    return 0 if body["passed"] else 3


# --------------------------------------------------------------------------
# P2-S3: harvest, train, validate, report
# --------------------------------------------------------------------------

def train_houses(ctx: dict[str, Any], front: str) -> dict[str, list[str]]:
    from vsmt import lean_s3_03

    split = lean_s3_03.checkpoint_split(lean_s3_03.manifest_houses(lean_s3_03.load_manifest(), "train"))
    usable = set(episodes(ctx, front, "train"))
    return {"training": [h for h in split["training_houses"] if h in usable],
            "selection": [h for h in split["selection_houses"] if h in usable], "rule": split["rule"]}


def heads_path(args: argparse.Namespace, front: str, round_name: str, head_set: str, seed: int) -> Path:
    return Path(args.out) / "heads" / front / round_name / head_set / f"s{seed}.json"


def harvest_jobs(ctx: dict[str, Any], front: str, round_name: str) -> list[dict[str, Any]]:
    args, freeze = ctx["args"], load_freeze()[front]
    hc = freeze["hc_cell"] is not None
    types = ["split", "merge", "hc_m", "hc_s"] if hc else ["split", "merge"]
    jobs = []
    for episode, frames in episodes(ctx, front, "train").items():
        common_kwargs = dict(phase=f"harvest_{round_name}", front=front, split="train", episode=episode, frames=frames,
                             seed=DEV_SEED, s1_mode=freeze["s1_mode"], hc_cell=freeze["hc_cell"], hc_tau=freeze["hc_tau"],
                             initialisation=freeze["initialisation"], label_rows=True, reading=False,
                             side_file=side_file(args, front, "train", episode))
        if round_name == "r0":
            jobs.append(arm_job(ctx, arm="observe", types=types, **common_kwargs))
            continue
        for arm in (["B1", "B1_HC"] if hc else ["B1"]):
            jobs.append(arm_job(ctx, arm=arm, types=None, heads_payload=heads_path(args, front, "t0", HEAD_SET_OF[arm], DEV_SEED),
                                **common_kwargs))
    return jobs


def cmd_harvest(args: argparse.Namespace) -> int:
    ctx = context(args)
    if args.round == "r1":
        require_step(Path(args.out), f"train_t0_{args.front_end}")
    receipt = run_jobs(ctx, harvest_jobs(ctx, args.front_end, args.round), step=f"harvest_{args.round}_{args.front_end}")
    return 0 if receipt["complete"] else 1


def harvest_groups(ctx: dict[str, Any], front: str, round_name: str, *, arm: str | None = None) -> list[dict[str, Any]]:
    from identity_revision import p2_03b_heads as heads

    groups = []
    for job in done_jobs(harvest_jobs(ctx, front, round_name)):
        if arm is not None and job["arm"] != arm:
            continue
        out = Path(job["out"])
        outputs = {"candidates": common.load_json_gz(out / "candidates.json.gz"),
                   "labels": common.load_json_gz(out / "labels.json.gz")}
        groups.extend({**g, "round": round_name, "arm": job["arm"]}
                      for g in heads.groups_from_outputs(outputs, episode=job["episode_id"], house=job["episode_id"]))
    return groups


def _train_task(task: dict[str, Any]) -> dict[str, Any]:
    from identity_revision import p2_03b_heads as heads

    import torch

    torch.set_num_threads(1)
    started = time.time()
    payload = heads.train_head_set(task["train"], task["select"], head_set=task["head_set"], seed=task["seed"])
    path = Path(task["path"])
    common.write_json(path, payload)
    return {"head_set": task["head_set"], "seed": task["seed"], "path": str(path), "sha256": file_sha256(path),
            "best_epochs": {h: payload["heads"][h]["best_epoch"] for h in heads.HEADS},
            "wall_seconds": round(time.time() - started, 1)}


def cmd_train(args: argparse.Namespace) -> int:
    from multiprocessing import get_context

    from identity_revision import p2_03b_heads as heads

    ctx = context(args)
    front, freeze = args.front_end, load_freeze()[args.front_end]
    houses = train_houses(ctx, front)
    sets = ["B1", "HC"] if freeze["hc_cell"] is not None else ["B1"]
    r0 = harvest_groups(ctx, front, "r0")
    receipt: dict[str, Any] = {"step": f"train {args.round} {front}", "code": ctx["state"], "houses": houses}
    if args.round == "t0":
        train, select = heads.split_groups(r0, train_houses=houses["training"], select_houses=houses["selection"])
        receipt["coverage"] = {s: heads.coverage(train, s) for s in sets}
        receipt["imitation"] = {s: heads.imitation(train, select, head_set=s, seed=DEV_SEED) for s in sets}
        failed = [f"coverage {s}" for s, c in receipt["coverage"].items() if c["status"] != "pass"]
        # imitation: below 0.95 a ruling; partial is reported; not_applicable (one-class target) is neither
        failed += [f"imitation {s}" for s, c in receipt["imitation"].items() if c["status"] == "ruling"]
        if failed and not args.accept_checks:
            common.write_json(step_path(Path(args.out), f"checks_train_{front}"), receipt)
            say(f"{', '.join(failed)} failed: a ruling is needed (rerun with --accept-checks once ruled)")
            return 3
        tasks = [{"head_set": s, "seed": DEV_SEED, "train": train, "select": select,
                  "path": str(heads_path(args, front, "t0", s, DEV_SEED))} for s in sets]
    else:
        require_step(Path(args.out), f"run_harvest_r1_{front}")
        tasks = []
        for s in sets:
            arm = "B1" if s == "B1" else "B1_HC"
            r1 = harvest_groups(ctx, front, "r1", arm=arm)
            train, select = heads.split_groups(r0 + r1, train_houses=houses["training"], select_houses=houses["selection"])
            tasks += [{"head_set": s, "seed": seed, "train": train, "select": select,
                       "path": str(heads_path(args, front, "t1", s, seed))} for seed in SEEDS[front]]
    # review of 2026-12-07, item 16: a head with no selection rows stops for a ruling (no --accept-checks bypass)
    receipt["selection_rows"] = {f"{t['head_set']}:{t['seed']}": heads.selection_rows(t["select"], t["head_set"]) for t in tasks}
    empty = sorted(f"{key}:{head}" for key, rows in receipt["selection_rows"].items() for head, n in rows.items() if n == 0)
    if empty:
        receipt["no_selection_rows"] = empty
        common.write_json(step_path(Path(args.out), f"checks_train_{args.round}_{front}"), receipt)
        say(f"no selection rows for {', '.join(empty)}: a ruling is needed (no checkpoint is selected on the training loss)")
        return 3
    context_mp = get_context("fork" if hasattr(os, "fork") else "spawn")
    workers = max(1, min(len(tasks), common.cpu_workers(common.resources())))
    with context_mp.Pool(workers) as pool:
        receipt["trainings"] = sorted(pool.map(_train_task, tasks), key=lambda r: (r["head_set"], r["seed"]))
    receipt.update({"workers": workers, "written_utc": common.utc_now()})
    common.write_json(step_path(Path(args.out), f"train_{args.round}_{front}"), receipt)
    say(f"train {args.round} {front}: {len(tasks)} trainings")
    return 0


def validation_jobs(ctx: dict[str, Any], front: str) -> list[dict[str, Any]]:
    args, freeze = ctx["args"], load_freeze()[front]
    hc = freeze["hc_cell"] is not None
    arms = [a for a in VALIDATION_ARMS if hc or a not in ("rule_hc", "B1_HC", "T_HC")]
    jobs = []
    for episode, frames in episodes(ctx, front, "validation").items():
        for seed in SEEDS[front]:
            for arm in arms:
                payload = heads_path(args, front, "t1", HEAD_SET_OF[arm], seed) if arm in HEAD_SET_OF else None
                uses_hc = arm in ("rule_hc", "B1_HC", "T_HC")
                jobs.append(arm_job(ctx, phase="validate", front=front, split="validation", episode=episode, frames=frames,
                                    seed=seed, arm=arm, types=None, s1_mode=freeze["s1_mode"],
                                    hc_cell=freeze["hc_cell"] if uses_hc else None, hc_tau=freeze["hc_tau"] if uses_hc else None,
                                    initialisation=freeze["initialisation"], label_rows=True, reading=False,
                                    side_file=side_file(args, front, "validation", episode), heads_payload=payload))
    return jobs


def cmd_validate(args: argparse.Namespace) -> int:
    ctx = context(args)
    require_step(Path(args.out), f"train_t1_{args.front_end}")
    receipt = run_jobs(ctx, validation_jobs(ctx, args.front_end), step=f"validate_{args.front_end}")
    return 0 if receipt["complete"] else 1


def p2_02_rows(ctx: dict[str, Any], front: str) -> list[dict[str, Any]]:
    from identity_revision import p2_03b_report as report

    args = ctx["args"]
    if not getattr(args, "p2_02_out", None):
        raise common.EntryRefusal("--p2-02-out is needed for the frozen, O and OG validation rows")
    rows = []
    for episode in episodes(ctx, front, "validation"):
        for seed in SEEDS[front]:
            for variant in ("frozen", "O", "OG"):
                path = p2_02_reference(args, ctx["p02"], front, "validation", episode, seed, variant)
                if replay.job_state(path.parent) != "done":
                    raise common.EntryRefusal(f"the P2-02 job {path.parent} is not done")
                rows.append(report.job_row(common.load_json(path), arm=variant))
    return rows


def cmd_report(args: argparse.Namespace) -> int:
    from identity_revision import p2_03b_heads as heads
    from identity_revision import p2_03b_report as report

    ctx = context(args)
    out: dict[str, Any] = {"step": "P2-03b report", "code": ctx["state"], "written_utc": common.utc_now(),
                           "freeze": load_freeze(), "fronts": {}}
    for front in FRONT_ENDS:
        jobs = done_jobs(validation_jobs(ctx, front))
        rows = p2_02_rows(ctx, front) + rows_of(jobs)
        block: dict[str, Any] = {"rows": rows}
        block["rules" if front == "instance" else "column"] = (report.evaluate_rules(rows) if front == "instance"
                                                              else report.sam2_column(rows))
        amortization, recall_miss, excluded = {}, [], []
        for job in jobs:
            path = Path(job["out"])
            if job["arm"] in HEAD_SET_OF:
                amortization[job["job_id"]] = report.amortization(common.load_json_gz(path / "candidates.json.gz"),
                                                                  common.load_json_gz(path / "labels.json.gz"),
                                                                  common.load_json_gz(path / "decisions.json.gz"))
            summary = common.load_json(path / "p2_job.json")["observer"]["summary"]
            recall_miss.append(summary.get("recall_miss", {}))
            excluded.append(summary.get("excluded_shared_key", {}))
        block["amortization"] = {"per_job": amortization, "total": report.sum_counts(amortization.values())}
        block["recall_miss"] = report.sum_counts(recall_miss)
        # records with a shared evidence key get no split or hc_s candidate: distinct records per job, summed
        block["excluded_shared_key"] = report.sum_counts(excluded)
        train = require_step(Path(args.out), f"train_t1_{front}")
        houses = train["houses"]
        gap = {}
        r0 = harvest_groups(ctx, front, "r0")
        for head_set in sorted({t["head_set"] for t in train["trainings"]}):
            payload = common.load_json(heads_path(args, front, "t0", head_set, DEV_SEED))
            r1 = harvest_groups(ctx, front, "r1", arm="B1" if head_set == "B1" else "B1_HC")
            _, select0 = heads.split_groups(r0, train_houses=houses["training"], select_houses=houses["selection"])
            _, select1 = heads.split_groups(r1, train_houses=houses["training"], select_houses=houses["selection"])
            gap[head_set] = {head: {"r0": heads.held_out_loss(payload["heads"][head], select0),
                                    "r1": heads.held_out_loss(payload["heads"][head], select1)} for head in heads.HEADS}
        block["open_closed_loop_gap"] = gap
        out["fronts"][front] = block
    export = Path(args.export or common.ROOT / "results" / f"p2_03b_{str(ctx['commit'])[:7]}.json")
    common.write_json(export, out)
    rules = out["fronts"]["instance"]["rules"]
    say(f"report: R-B1 {rules['r_b1']['passed']}, R-HC {rules['r_hc']['passed']} (evaluated {rules['r_hc']['evaluated']}) "
        f"-> {export}")
    return 0


# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def base_args(p: argparse.ArgumentParser, *, jobs: bool = True) -> None:
        p.add_argument("--data-root", default="/root/autodl-tmp")
        p.add_argument("--out", default="/root/autodl-tmp/p2_runs/p2-03b")
        p.add_argument("--frozen-root", help="clean detached worktree of the frozen commit (jobs)")
        p.add_argument("--p2-02-out", help="the P2-02 output root (reference and frozen, O and OG rows)")
        p.add_argument("--allow-dirty", action="store_true")
        if jobs:
            p.add_argument("--workers", type=int, help="cap the derived worker count")
            p.add_argument("--retry-failed", action="store_true")
            p.add_argument("--min-free-gib", type=float, default=20.0)

    for name, func, extra in (("p2-02i", cmd_p2_02i, "front"), ("p2-02i-report", cmd_p2_02i_report, "front"),
                              ("ceilings", cmd_ceilings, "part"), ("checks", cmd_checks, "part"),
                              ("harvest", cmd_harvest, "front_round_r"), ("train", cmd_train, "front_round_t"),
                              ("validate", cmd_validate, "front"), ("report", cmd_report, "export")):
        p = sub.add_parser(name)
        base_args(p, jobs=name in ("p2-02i", "ceilings", "harvest", "validate"))
        if extra.startswith("front"):
            p.add_argument("--front-end", choices=FRONT_ENDS, required=True)
        if extra == "part":
            p.add_argument("--part", choices=("b1", "hc"), required=True)
        if extra == "front_round_r":
            p.add_argument("--round", choices=("r0", "r1"), required=True)
        if extra == "front_round_t":
            p.add_argument("--round", choices=("t0", "t1"), required=True)
            p.add_argument("--accept-checks", action="store_true", help="train after a ruling on a failed coverage check")
        if extra == "export":
            p.add_argument("--export", help="default results/p2_03b_<commit7>.json")
        p.set_defaults(func=func)
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
