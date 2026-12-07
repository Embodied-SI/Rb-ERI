#!/usr/bin/env python3
"""P2-03a-P breakdown (DECISIONS, "P2-03a-P small-only entity breakdown"): what the pilot's small-only entities are.

Descriptive, outside the P2 stage chain (an input to P2-04, PLAN Section 10.1); it changes no P2-03b item.  It reads
only the pilot's frozen-scope audit jobs of the 20 evaluation episodes (P2-dev 41 to 60, seed 7) and their inputs;
validation and test are not read.

Subcommands:

  run     replay the frozen-scope pilot audit of every evaluation episode for MS-P and F-P (40 jobs,
          ``p2_03p_breakdown_job.py``, one process and one thread each) -> <out>/jobs/<arm>/<episode>/; a job whose
          receipt says succeeded with matching output digests is kept; a failed one is skipped unless --retry-failed
          (its receipt moved aside); exit 0 when all 40 succeeded
  report  the classes of ``identity_revision.p2_03p_breakdown`` per arm, summed over the episodes in a fixed order;
          for MS-P ``sole_above_floor`` also whether the F-P memory of the episode holds a record of the object
          -> --export (results/p2_03p_breakdown_<commit7>.json)

Workers: min(vCPU - 2, floor((cgroup memory - 8 GiB) / 2.5 GiB), jobs), as the P2-02 rule; one thread per process;
largest episode first.  Readers refuse any path containing ``/test/`` or ``s3-05-run``.

Example (server; resolve the paths there)::

  python -X utf8 ops/p2/p2_03p_breakdown.py run --pilot /root/autodl-tmp/p2_runs/p2-03a-pilot \
      --out /root/autodl-tmp/p2_runs/p2-03p-breakdown
  python -X utf8 ops/p2/p2_03p_breakdown.py report --pilot /root/autodl-tmp/p2_runs/p2-03a-pilot \
      --out /root/autodl-tmp/p2_runs/p2-03p-breakdown
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ on sys.path)

from identity_revision import p2_03p_breakdown as breakdown  # noqa: E402

ARMS = ("MS-P", "F-P")
SCOPE = "frozen"  # the memory is the same on both scopes (the pilot's scope-consistency check); one replay per arm
SEED = 7
EPISODES = 20
JOB_SCRIPT = HERE.parent / "p2_03p_breakdown_job.py"
JOB_THREAD_ENV = {name: "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                         "NUMEXPR_NUM_THREADS")}
PER_WORKER_GIB = 2.5
RESERVE_GIB = 8.0
INPUT_FILE = "breakdown_input.json.gz"


def say(text: str) -> None:
    print(f"[p2-03p breakdown] {text}", flush=True)


def pilot_jobs(pilot: Path) -> list[dict[str, Any]]:
    """The pilot's frozen-scope audit jobs of both arms: 2 x 20, each with a succeeded receipt."""

    jobs = []
    for arm in ARMS:
        root = pilot / "audits" / arm / SCOPE
        episodes = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
        if len(episodes) != EPISODES:
            raise common.EntryRefusal(f"{root} holds {len(episodes)} episodes, not {EPISODES}")
        for episode in episodes:
            job_dir = root / episode / f"s{SEED}"
            receipt = job_dir / "receipt.json"
            if not receipt.is_file() or common.load_json(receipt).get("status") != "succeeded":
                raise common.EntryRefusal(f"the pilot audit {job_dir} has no succeeded receipt")
            frames = int(common.load_json(job_dir / "job_spec.json")["frames"])
            jobs.append({"arm": arm, "episode": episode, "pilot_job": job_dir, "frames": frames})
    return jobs


def job_out(out: Path, job: dict[str, Any]) -> Path:
    return out / "jobs" / job["arm"] / job["episode"]


def workers(jobs: int, requested: int | None) -> dict[str, Any]:
    info = common.resources()
    cpu = common.cpu_workers(info)
    memory = common.memory_workers(info, reserve_gib=RESERVE_GIB, per_worker_gib=PER_WORKER_GIB)
    chosen = max(1, min(cpu, memory or cpu, jobs, requested or jobs))
    return {"requested": requested, "cpu_rule": cpu, "memory_rule": memory, "jobs": jobs, "workers": chosen,
            "basis": {"vcpu": info["vcpu"], "memory_bytes": info.get("memory_bytes")}}


def cmd_run(args: argparse.Namespace) -> int:
    pilot, out = Path(args.pilot), Path(args.out)
    common.refuse_paths([pilot, out], reader="p2_03p_breakdown")
    jobs = pilot_jobs(pilot)
    todo = []
    for job in jobs:
        receipt = job_out(out, job) / "receipt.json"
        if common.receipt_succeeded(receipt, [INPUT_FILE]):
            continue
        if receipt.is_file() and common.load_json(receipt).get("status") == "failed":
            if not args.retry_failed:
                continue
            common.keep_failed_receipt(receipt)
        todo.append(job)
    todo.sort(key=lambda j: (-j["frames"], j["arm"], j["episode"]))
    pool = workers(len(todo), args.workers)
    say(f"run: {len(jobs)} jobs, {len(todo)} to do, workers {pool['workers']} (cpu {pool['cpu_rule']}, "
        f"memory {pool['memory_rule']})")
    log_dir = out / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    def one(job: dict[str, Any]) -> tuple[str, int]:
        name = f"{job['arm']}/{job['episode']}"
        argv = [sys.executable, "-X", "utf8", str(JOB_SCRIPT), "--pilot-job", str(job["pilot_job"]),
                "--out", str(job_out(out, job))]
        with open(log_dir / f"{job['arm']}_{job['episode']}.log", "w", encoding="utf-8") as log:
            code = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, cwd=str(common.ROOT),
                                  env={**os.environ, **JOB_THREAD_ENV}).returncode
        return name, code

    started = time.time()
    results = {}
    with ThreadPoolExecutor(max_workers=pool["workers"]) as executor:
        futures = [executor.submit(one, job) for job in todo]
        for n, future in enumerate(as_completed(futures), 1):
            name, code = future.result()
            results[name] = code
            say(f"{name}: exit {code} [{n}/{len(todo)}]")
    done = sum(1 for job in jobs if common.receipt_succeeded(job_out(out, job) / "receipt.json", [INPUT_FILE]))
    receipt = {"step": "P2-03a-P breakdown run", "code": common.code_state(), "workers": pool, "jobs": len(jobs),
               "ran": dict(sorted(results.items())), "succeeded": done, "complete": done == len(jobs),
               "wall_seconds": round(time.time() - started, 1), "finished_utc": common.utc_now()}
    common.write_json(out / "steps" / "run.json", receipt)
    say(f"run: {done}/{len(jobs)} succeeded")
    return 0 if receipt["complete"] else 1


def cmd_report(args: argparse.Namespace) -> int:
    pilot, out = Path(args.pilot), Path(args.out)
    common.refuse_paths([pilot, out], reader="p2_03p_breakdown")
    jobs = pilot_jobs(pilot)
    missing = [f"{j['arm']}/{j['episode']}" for j in jobs
               if not common.receipt_succeeded(job_out(out, j) / "receipt.json", [INPUT_FILE])]
    if missing:
        raise common.EntryRefusal(f"{len(missing)} breakdown jobs are not done (first: {missing[:3]})")
    dumps = {(j["arm"], j["episode"]): common.load_json_gz(job_out(out, j) / INPUT_FILE) for j in jobs}
    arms: dict[str, Any] = {}
    for arm in ARMS:
        episodes = {}
        for (a, episode), dump in sorted(dumps.items()):
            if a != arm:
                continue
            reference = breakdown.majorities(dumps[("F-P", episode)]) if arm == "MS-P" else None
            episodes[episode] = breakdown.episode_breakdown(dump, reference_majorities=reference)
        arms[arm] = {"total": breakdown.merge(episodes), "per_episode": episodes}
    commit = common.code_state()
    export = Path(args.export or common.ROOT / "results" / f"p2_03p_breakdown_{str(commit['commit'])[:7]}.json")
    common.write_json(export, {
        "schema_version": breakdown.SCHEMA_VERSION, "step": "P2-03a-P small-only entity breakdown",
        "decision_record": "DECISIONS, P2-03a-P small-only entity breakdown (2026-12-07)", "code": commit,
        "pilot_result": "results/p2_03a_pilot_e6a1bea.json", "scope_replayed": SCOPE, "seed": SEED,
        "classes": list(breakdown.CLASSES), "jobs": {f"{j['arm']}/{j['episode']}": common.load_json(
            job_out(out, j) / "receipt.json")["final_memory_digest"] for j in jobs},
        "arms": arms, "created_utc": common.utc_now(),
        "status": "descriptive; outside the P2 stage chain; changes no P2-03b item"})
    total = arms["MS-P"]["total"]
    say(f"report: MS-P small-only {total['small_only']} -> {total.get('class', {})} -> {export}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("run", cmd_run), ("report", cmd_report)):
        p = sub.add_parser(name)
        p.add_argument("--pilot", default="/root/autodl-tmp/p2_runs/p2-03a-pilot")
        p.add_argument("--out", default="/root/autodl-tmp/p2_runs/p2-03p-breakdown")
        if name == "run":
            p.add_argument("--workers", type=int)
            p.add_argument("--retry-failed", action="store_true")
        else:
            p.add_argument("--export")
        p.set_defaults(func=func)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
