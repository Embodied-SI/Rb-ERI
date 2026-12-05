#!/usr/bin/env python3
"""P2-02 (D-225-P): error budget and oracle bound -- fetch list, trial, frozen replay with check E2, oracle runs, report.

Step IDs (docs/PLAN.md section 10) and their subcommands:

  P2-02a  fetch-list     print the worktree, hf_fetch and fetch_extras commands (fetches nothing); T2 goes to its own
                         --t2-dest because its restore paths overlap the T0 weights
  P2-02b  trial          frozen and O on procthor10k-0.1.2-train-00269, seed 7 (two jobs side by side); writes
                         <out>/trial.json with timings, peak memory, the predicted CPU-hours and the derived worker
                         count; exit 3 if the trial's frozen replay already fails check E2
  P2-02c  run --stage frozen   the frozen jobs of the primary reading (validation, instance, 5 seeds x 43 episodes;
                         OL is scored inside each); then check E2 over all of them into <out>/e2.json; exit 3 on any
                         mismatch, which stops P2-02
  P2-02d  run --stage oracle   every other registered job (O, OS, OM, OG; SAM 2.1 seed 7 frozen/O/OG; P2-dev seed 7
                         frozen); refused unless e2.json passed at this commit
  P2-02e  report         merge the job outputs in the registered order, then the stop rule G1-G3 and check K on the
                         primary reading (descriptive bounds for the others), into --export
                         (results/p2_02_*_<commit>.json); prints the decision

One job = (reading, episode, seed, variant), run by ``p2_02_job.py`` in its own process on the frozen code of the
``dea8c20`` worktree; its directory is <out>/jobs/<set>/<front end>/<episode>/s<seed>/<variant>/.  Workers =
min(vCPU - 2, floor((cgroup memory.max - 8 GiB) / per worker)), per worker = max(2.5 GiB, the trial's peak); jobs
start largest episode first.  Resume: a job whose receipt says succeeded with matching output digests is kept; a
failed job is skipped unless --retry-failed, which first renames its directory to ``<variant>.failed-N``; a job
directory without a receipt (an interrupted run) is renamed ``<variant>.interrupted-N`` and run again.  Nothing is
deleted.  New jobs stop starting when the output disk falls below --min-free-gib.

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
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)

from identity_revision import boundary  # noqa: E402
from identity_revision import p2_02_merge as merge  # noqa: E402
from identity_revision import p2_02_oracle as oracle  # noqa: E402
from identity_revision import p2_02_stop_rule as stop  # noqa: E402

PROTOCOL_PATH = common.ROOT / "configs" / "p2" / "p2_02_protocol.json"
JOB_SCRIPT = HERE.parent / "p2_02_job.py"
#: The S3-03 audits ran one thread per process (``ops/vsmt/remote_hosts.py`` at dea8c20); a multi-threaded BLAS
#: reduction changes the last bits of the cost heads and flips a few decisions, so check E2 needs the same setting.
JOB_THREAD_ENV = {name: "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                         "NUMEXPR_NUM_THREADS")}
READER = "p2_02_replay"
RECEIPT = "receipt.json"
JOB_FILE = "p2_job.json"
#: Registered in D-225-P; the config must carry exactly these.
REGISTERED = {
    "frozen_commit": "dea8c20f58144882752f2bc3936b87fd6568ef45", "seeds": [7, 19, 31, 43, 59],
    "variants": list(oracle.VARIANTS), "replayed_variants": ["frozen", "O", "OS", "OM", "OG"],
    "dedup": {"period_ticks": 10, "descriptor_cosine_min": 0.6, "centroid_distance_max_m": 0.5, "aabb_iou_min": 0.05},
    "instance_config": {"tau_r": 0.8}, "instance_config_index": 8,
    "trial": {"set": "validation", "front_end": "instance", "episode": "procthor10k-0.1.2-train-00269", "seed": 7,
              "variants": ["frozen", "O"]},
    "workers": {"reserve_vcpu": 2, "reserve_gib": 8.0, "per_worker_gib": 2.5},
    "merge_order": ["episode_id", "seed", "variant"],
    "bootstrap": {"iterations": 10000, "seed": 20261205, "confidence_one_sided": 0.95},
    "stop_rule": stop.registered_block(),
}
VALIDATION_EPISODES = 43
#: D-225-P compute plan: measured replay rates (CPU-s per frame) of the two front ends, used only to scale the
#: instance trial's rate to the SAM 2.1 jobs in the prediction.
REPLAY_RATE_SAM2_OVER_INSTANCE = 0.98 / 0.57


def say(text: str) -> None:
    print(f"[p2-02] {text}", flush=True)


# --------------------------------------------------------------------------
# protocol, episodes and jobs
# --------------------------------------------------------------------------

def check_protocol(protocol: dict[str, Any]) -> None:
    frozen = protocol["frozen"]
    found = {
        "frozen_commit": frozen["commit"], "seeds": protocol["seeds"], "variants": protocol["variants"],
        "replayed_variants": protocol["replayed_variants"], "dedup": frozen["dedup"],
        "instance_config": frozen["front_ends"]["instance"]["config"],
        "instance_config_index": frozen["front_ends"]["instance"]["config_index"],
        "trial": protocol["trial"],
        "workers": {name: protocol["workers"][name] for name in ("reserve_vcpu", "reserve_gib", "per_worker_gib")},
        "merge_order": protocol["merge_order"],
        "bootstrap": {name: protocol["bootstrap"][name] for name in ("iterations", "seed", "confidence_one_sided")},
        "stop_rule": {name: protocol["stop_rule"][name] for name in REGISTERED["stop_rule"]},
    }
    differing = sorted(name for name in REGISTERED if found[name] != REGISTERED[name])
    if differing:
        raise common.EntryRefusal(f"{PROTOCOL_PATH.name} differs from the registered constants: {differing}")
    primaries = [r for r in protocol["readings"] if r["primary"]]
    if len(primaries) != 1 or (primaries[0]["set"], primaries[0]["front_end"]) != ("validation", "instance") \
            or primaries[0]["seeds"] != REGISTERED["seeds"] or not primaries[0]["open_loop"] or not primaries[0]["check_e2"]:
        raise common.EntryRefusal("the primary reading must be validation/instance, five seeds, OL and check E2")


def load_protocol() -> dict[str, Any]:
    protocol = common.load_json(PROTOCOL_PATH)
    check_protocol(protocol)
    return protocol


def reading_name(reading: dict[str, Any]) -> str:
    return f"{reading['set']}/{reading['front_end']}"


def reading_episodes(protocol: dict[str, Any], reading: dict[str, Any]) -> dict[str, int]:
    """Episode -> frames.  Validation: the S3-03 input record of the front end (43); P2-dev: the 60 P2-01 episodes."""

    if reading["set"] == "validation":
        record = common.load_json(common.ROOT / protocol["inputs"]["episodes"]["validation"])
        rows = record["episodes"][reading["front_end"]]["validation"]
        out = {str(row["episode_id"]): int(row["frames"]) for row in rows}
    else:
        spec = protocol["inputs"]["episodes"]["p2_dev"]
        manifest = common.load_json(common.ROOT / spec["train_manifest"])["train"]
        raw = common.load_json(common.ROOT / spec["raw_report"])["houses"]
        episodes = boundary.p2_dev_episodes(manifest, raw, extended=False)
        out = dict(boundary.expected_frames(raw, episodes))
    expected = VALIDATION_EPISODES if reading["set"] == "validation" else int(protocol["inputs"]["episodes"]["p2_dev"]["episodes"])
    if len(out) != expected:
        raise common.EntryRefusal(f"{reading_name(reading)} has {len(out)} episodes, not {expected}")
    return out


def job_dir(out: Path, reading: dict[str, Any], episode: str, seed: int, variant: str) -> Path:
    return out / "jobs" / reading["set"] / reading["front_end"] / episode / f"s{seed}" / variant


def build_jobs(protocol: dict[str, Any], args: argparse.Namespace, commit: str | None) -> list[dict[str, Any]]:
    """Every registered job with its full spec (paths resolved under --data-root, --t2-dest and --frozen-root)."""

    data = Path(args.data_root)
    restore = protocol["inputs"]["restore"]
    frozen = protocol["frozen"]
    jobs = []
    for reading in protocol["readings"]:
        front = reading["front_end"]
        front_spec = frozen["front_ends"][front]
        roots = restore[reading["set"]]
        cache_root, raw_root, geometry_root = data / roots["cache"][front], data / roots["raw"], data / roots["geometry"]
        reid = data / restore["reid"][front]
        for episode, frames in reading_episodes(protocol, reading).items():
            for seed in reading["seeds"]:
                heads = data / restore["heads"][front] / f"s{seed}" / frozen["heads_file"]
                for variant in reading["variants"]:
                    out = job_dir(Path(args.out), reading, episode, seed, variant)
                    entries = [{"config": dict(front_spec["config"]), "output_root": str(out / "audit")}]
                    argv = ["--cache-root", str(cache_root), "--episode-root", str(raw_root / episode),
                            "--geometry-root", str(geometry_root), "--episode-id", episode, "--arm", frozen["arm"],
                            "--descriptor", frozen["descriptor"], "--weights", str(reid),
                            "--mask-source", front_spec["mask_source"], "--device", "cpu", "--metrics-only",
                            "--manifest-split", "validation" if reading["set"] == "validation" else "train",
                            "--configs", json.dumps(entries), "--heads", str(heads)]
                    reference = None
                    if reading["check_e2"] and variant == "frozen" and getattr(args, "t2_dest", None):
                        reference = str(Path(args.t2_dest) / restore["s3_03_run"] / front / "audit"
                                        / f"{frozen['arm']}-c{int(front_spec['config_index']):02d}-s{seed}"
                                        / episode / frozen["arm"] / "node_audit.json")
                    jobs.append({
                        "job_id": f"{reading['set']}/{front}/{episode}/s{seed}/{variant}", "reading": reading_name(reading),
                        "primary": bool(reading["primary"]), "set": reading["set"], "front_end": front,
                        "episode_id": episode, "seed": int(seed), "variant": variant, "frames": int(frames),
                        "stage": "frozen" if reading["primary"] and variant == "frozen" else "oracle",
                        "config": dict(front_spec["config"]), "config_index": int(front_spec["config_index"]),
                        "open_loop": bool(reading["open_loop"]) and variant == "frozen",
                        "frozen_root": str(Path(args.frozen_root)) if getattr(args, "frozen_root", None) else None,
                        "frozen_commit": frozen["commit"], "node_audit": frozen["node_audit"], "arm": frozen["arm"],
                        "descriptor": frozen["descriptor"], "heads": str(heads),
                        "dedup_period": int(frozen["dedup"]["period_ticks"]), "audit_argv": argv,
                        "e2_required": bool(reading["check_e2"]) and variant == "frozen", "e2_reference": reference,
                        "read_paths": [str(cache_root), str(raw_root / episode), str(geometry_root), str(reid), str(heads)],
                        "out": str(out), "our_commit": commit,
                    })
    return jobs


def ordered(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Start order: largest episode first, then episode ID, seed and variant (the merge order breaks the ties)."""

    return sorted(jobs, key=lambda j: (-int(j["frames"]), j["episode_id"], j["seed"], oracle.VARIANTS.index(j["variant"]), j["reading"]))


def select(jobs: list[dict[str, Any]], readings: list[str] | None) -> list[dict[str, Any]]:
    if not readings:
        return jobs
    known = {j["reading"] for j in jobs}
    unknown = sorted(set(readings) - known)
    if unknown:
        raise common.EntryRefusal(f"unknown readings {unknown}; registered: {sorted(known)}")
    return [j for j in jobs if j["reading"] in set(readings)]


# --------------------------------------------------------------------------
# job state, resume and the pool
# --------------------------------------------------------------------------

def job_state(path: Path) -> str:
    """``done`` (succeeded, digests match), ``failed``, ``corrupt`` (succeeded, digests differ), ``interrupted``
    (files without a receipt) or ``new``."""

    receipt = path / RECEIPT
    if receipt.is_file():
        body = common.load_json(receipt)
        if body.get("status") != "succeeded":
            return "failed"
        return "done" if common.receipt_succeeded(receipt, list((body.get("outputs") or {}).keys())) else "corrupt"
    if path.is_dir() and any(path.iterdir()):
        return "interrupted"
    return "new"


def set_aside(path: Path, kind: str) -> Path:
    n = 1
    while (target := path.with_name(f"{path.name}.{kind}-{n}")).exists():
        n += 1
    os.replace(path, target)
    return target


def worker_count(info: dict[str, Any], *, per_worker_gib: float, protocol: dict[str, Any], jobs: int) -> dict[str, Any]:
    spec = protocol["workers"]
    cpu = common.cpu_workers(info, reserve=int(spec["reserve_vcpu"]))
    memory = common.memory_workers(info, reserve_gib=float(spec["reserve_gib"]), per_worker_gib=float(per_worker_gib))
    workers = max(1, min(cpu, memory or cpu, max(1, jobs)))
    return {"requested_cpu_workers": cpu, "memory_cap": memory, "per_worker_gib": per_worker_gib, "workers": workers,
            "resources": info, "rule": spec["rule"]}


def write_spec(job: dict[str, Any]) -> Path:
    path = Path(job["out"]) / "job_spec.json"
    common.write_json(path, job)
    return path


def launch(job: dict[str, Any], *, stop: threading.Event, min_free_gib: float, disk_root: Path) -> dict[str, Any]:
    """Run one job process; a process that dies without a receipt (killed, out of memory) gets a failure receipt."""

    if stop.is_set():
        return {"job_id": job["job_id"], "status": "not_started"}
    free_gib = shutil.disk_usage(disk_root).free / common.GIB
    if free_gib < min_free_gib:
        stop.set()
        return {"job_id": job["job_id"], "status": "not_started_low_disk", "free_gib": round(free_gib, 1)}
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    spec = write_spec(job)
    started = time.time()
    with (out / "job.log").open("w", encoding="utf-8") as log:
        process = subprocess.run([sys.executable, "-X", "utf8", str(JOB_SCRIPT), "--spec", str(spec)],
                                 stdout=log, stderr=subprocess.STDOUT, cwd=str(common.ROOT),
                                 env={**os.environ, **JOB_THREAD_ENV})
    receipt = out / RECEIPT
    if not receipt.is_file():
        common.write_json(receipt, {"job_id": job["job_id"], "status": "failed", "code_commit": job["our_commit"],
                                    "error": f"the job process exited with {process.returncode} without a receipt",
                                    "returncode": process.returncode, "wall_seconds": round(time.time() - started, 1)})
    body = common.load_json(receipt)
    return {"job_id": job["job_id"], "status": body["status"], "returncode": process.returncode,
            "wall_seconds": body.get("wall_seconds"), "peak_rss_mib": body.get("peak_rss_mib"), "error": body.get("error")}


def run_pool(jobs: list[dict[str, Any]], *, workers: int, retry_failed: bool, min_free_gib: float, out: Path) -> dict[str, Any]:
    plan, kept, blocked, moved = [], [], [], []
    for job in ordered(jobs):
        path = Path(job["out"])
        state = job_state(path)
        if state == "done":
            kept.append(job["job_id"])
            continue
        if state in ("failed", "corrupt"):
            if not retry_failed:
                blocked.append({"job_id": job["job_id"], "state": state})
                continue
            moved.append(str(set_aside(path, "failed")))
        elif state == "interrupted":
            moved.append(str(set_aside(path, "interrupted")))
        plan.append(job)
    say(f"{len(plan)} jobs to run on {workers} workers ({len(kept)} kept, {len(blocked)} failed and blocked, "
        f"{len(moved)} directories set aside)")
    out.mkdir(parents=True, exist_ok=True)  # the free-disk check reads this directory before any job creates it
    stop = threading.Event()
    results = []
    if plan:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(launch, job, stop=stop, min_free_gib=min_free_gib, disk_root=out) for job in plan]
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                say(f"{result['job_id']}: {result['status']} ({result.get('wall_seconds')} s) [{len(results)}/{len(plan)}]"
                    + (f" -- {result['error']}" if result.get("error") else ""))
    return {"workers": workers, "order": "largest episode first, then episode ID, seed, variant", "planned": len(plan),
            "kept": kept, "blocked": blocked, "set_aside": moved, "results": sorted(results, key=lambda r: r["job_id"]),
            "stopped_for_disk": stop.is_set()}


def preflight(protocol: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """The frozen worktree is clean at the registered commit; every root passes the read boundary."""

    root = Path(args.frozen_root)
    if not (root / protocol["frozen"]["node_audit"]).is_file():
        raise common.EntryRefusal(f"no frozen node audit under {root}; create the worktree first (see fetch-list)")
    head = common.code_state(root)
    if head["commit"] != protocol["frozen"]["commit"] or head["dirty"]:
        raise common.EntryRefusal(f"{root} is at {head['commit']} (dirty {head['dirty']}), not clean at {protocol['frozen']['commit']}")
    common.refuse_paths([args.data_root, args.out, root, getattr(args, "t2_dest", None)], reader=READER)
    return head


def refuse_dirty(state: dict[str, Any], args: argparse.Namespace) -> None:
    if state["dirty"] and not args.allow_dirty:
        raise common.EntryRefusal("tracked files differ from HEAD; commit first (or --allow-dirty for a dry check)")


# --------------------------------------------------------------------------
# subcommands
# --------------------------------------------------------------------------

def cmd_fetch_list(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    fetch = protocol["inputs"]["fetch"]
    if Path(args.t2_dest).resolve() == Path(args.data_root).resolve():
        raise common.EntryRefusal("T2 must go to its own --t2-dest (its restore paths overlap the T0 weights)")
    common.refuse_paths([args.data_root, args.t2_dest], reader=READER)
    fronts = ["instance", "sam2"] if args.sam2 else ["instance"]

    def selects(tier: str) -> str:
        return " ".join(item for front in fronts for item in fetch[tier]["selects"][front])

    print(f"git worktree add --detach {args.frozen_root or '<frozen worktree>'} {protocol['frozen']['commit']}")
    for tier, dest in (("T1", args.data_root), ("T0", args.data_root), ("T2", args.t2_dest)):
        spec = fetch[tier]
        print(f"python ops/vsmt/hf_fetch.py --repo {spec['repo']} --repo-type {spec['repo_type']} --revision {spec['revision']} "
              f"--dest {dest} --select {selects(tier)}")
    print(fetch["T0_addendum"].replace("<data root>", str(args.data_root)))
    if args.p2_dev:
        print(f"python ops/p2/p2_01_separability.py fetch-list --data-root {args.data_root}  # P2-dev inputs (the P2-01a list)")
    return 0


def _trial_jobs(protocol: dict[str, Any], jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    trial = protocol["trial"]
    return [j for j in jobs if (j["set"], j["front_end"], j["episode_id"], j["seed"]) ==
            (trial["set"], trial["front_end"], trial["episode"], trial["seed"]) and j["variant"] in trial["variants"]]


def predict(jobs: list[dict[str, Any]], rates: dict[str, float]) -> dict[str, Any]:
    """CPU-hours of every registered job from the trial's rates (frozen with OL, O for every feedback variant)."""

    per_reading: dict[str, float] = {}
    for job in jobs:
        rate = rates["frozen"] if job["variant"] == "frozen" else rates["O"]
        if job["front_end"] == "sam2":
            rate *= REPLAY_RATE_SAM2_OVER_INSTANCE
        per_reading[job["reading"]] = per_reading.get(job["reading"], 0.0) + rate * job["frames"]
    total = sum(per_reading.values())
    return {"cpu_hours": round(total / 3600, 1), "cpu_hours_per_reading": {k: round(v / 3600, 1) for k, v in sorted(per_reading.items())},
            "note": "upper estimate: the frozen rate includes OL scoring, which only the primary reading's frozen jobs do; "
                    "SAM 2.1 scaled by the D-225-P replay rates 0.98/0.57"}


def cmd_trial(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    state = common.code_state()
    refuse_dirty(state, args)
    frozen_head = preflight(protocol, args)
    jobs = build_jobs(protocol, args, state["commit"])
    trial = _trial_jobs(protocol, jobs)
    info = common.resources()
    sizing = worker_count(info, per_worker_gib=float(protocol["workers"]["per_worker_gib"]), protocol=protocol, jobs=len(trial))
    say(f"trial: {[j['job_id'] for j in trial]} on {sizing['workers']} workers")
    pool = run_pool(trial, workers=sizing["workers"], retry_failed=args.retry_failed, min_free_gib=args.min_free_gib, out=Path(args.out))
    receipts = {j["variant"]: common.load_json(Path(j["out"]) / RECEIPT) for j in trial if (Path(j["out"]) / RECEIPT).is_file()}
    succeeded = all(receipts.get(v, {}).get("status") == "succeeded" for v in protocol["trial"]["variants"])
    report: dict[str, Any] = {"step": "P2-02b", "code": state, "frozen_code": frozen_head, "written_utc": common.utc_now(),
                              "jobs": [j["job_id"] for j in trial], "pool": pool, "status": "succeeded" if succeeded else "failed"}
    if succeeded:
        rates = {v: float(r["run_seconds"]) / int(r["frames"]) for v, r in receipts.items()}
        peaks = [float(r["peak_rss_mib"]) / 1024.0 for r in receipts.values() if r.get("peak_rss_mib") is not None]
        per_worker = max([float(protocol["workers"]["per_worker_gib"]), *peaks])
        derived = worker_count(common.resources(), per_worker_gib=per_worker, protocol=protocol, jobs=len(jobs))
        frozen_job = next(j for j in trial if j["variant"] == "frozen")
        e2 = common.load_json(Path(frozen_job["out"]) / JOB_FILE)["e2"]
        prediction = predict(jobs, rates)
        report.update({
            "timing": {v: {"frames": r["frames"], "run_seconds": r["run_seconds"], "analysis_seconds": r["analysis_seconds"],
                           "wall_seconds": r["wall_seconds"], "cpu_s_per_frame": round(rates[v], 3),
                           "peak_rss_mib": r.get("peak_rss_mib")} for v, r in sorted(receipts.items())},
            "workers": derived, "prediction": {**prediction, "wall_hours_at_derived_workers":
                                               round(prediction["cpu_hours"] / derived["workers"], 1)},
            "e2": e2})
        say(f"frozen {rates['frozen']:.2f} and O {rates['O']:.2f} CPU-s per frame; peak {max(peaks, default=0):.2f} GiB; "
            f"{derived['workers']} workers; about {prediction['cpu_hours']} CPU-hours; E2 "
            f"{'identical' if e2 and e2['identical'] else 'NOT identical: ' + str(e2 and e2['differing_fields'])}")
    common.write_json(Path(args.out) / "trial.json", report)
    if not succeeded:
        say("a trial job failed; see its receipt and job.log")
        return 1
    return 0 if report["e2"] and report["e2"]["identical"] else 3


def e2_summary(jobs: list[dict[str, Any]], commit: str) -> dict[str, Any]:
    rows, missing, mismatched = [], [], []
    for job in jobs:
        path = Path(job["out"])
        if job_state(path) != "done":
            missing.append(job["job_id"])
            continue
        e2 = common.load_json(path / JOB_FILE)["e2"]
        rows.append({"job_id": job["job_id"], "identical": bool(e2 and e2["identical"]),
                     "differing_fields": None if e2 is None else e2["differing_fields"]})
        if not (e2 and e2["identical"]):
            mismatched.append(rows[-1])
    return {"step": "P2-02c check E2", "code_commit": commit, "written_utc": common.utc_now(), "jobs": len(jobs),
            "compared": len(rows), "identical": sum(1 for r in rows if r["identical"]), "missing": missing,
            "mismatched": mismatched, "passed": not missing and not mismatched and len(rows) == len(jobs)}


def cmd_run(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    state = common.code_state()
    refuse_dirty(state, args)
    trial_path = Path(args.out) / "trial.json"
    if not trial_path.is_file():
        raise common.EntryRefusal("no trial.json: run the P2-02b trial first")
    trial = common.load_json(trial_path)
    if trial.get("status") != "succeeded" or trial["code"]["commit"] != state["commit"]:
        raise common.EntryRefusal(f"trial.json must record a succeeded trial at {str(state['commit'])[:12]}")
    if args.stage == "oracle":
        e2_path = Path(args.out) / "e2.json"
        e2 = common.load_json(e2_path) if e2_path.is_file() else {}
        if not e2.get("passed") or e2.get("code_commit") != state["commit"]:
            raise common.EntryRefusal("check E2 has not passed at this commit (run --stage frozen first); P2-02 stops on a mismatch")
    frozen_head = preflight(protocol, args)
    jobs = select([j for j in build_jobs(protocol, args, state["commit"]) if j["stage"] == args.stage], args.reading)
    if args.stage == "frozen":
        absent = [j["e2_reference"] for j in jobs if not j["e2_reference"] or not Path(j["e2_reference"]).is_file()]
        if absent:
            raise common.EntryRefusal(f"{len(absent)} S3-03 reference audits missing (first: {absent[0]}); restore T2 into --t2-dest")
    sizing = worker_count(common.resources(), per_worker_gib=float(trial["workers"]["per_worker_gib"]), protocol=protocol,
                          jobs=len(jobs))
    run_log: dict[str, Any] = {"step": "P2-02c" if args.stage == "frozen" else "P2-02d", "stage": args.stage, "code": state,
                               "frozen_code": frozen_head, "started_utc": common.utc_now(), "readings": sorted({j["reading"] for j in jobs}),
                               "jobs": len(jobs), "sizing": sizing, "merge_order": protocol["merge_order"]}
    pool = run_pool(jobs, workers=sizing["workers"], retry_failed=args.retry_failed, min_free_gib=args.min_free_gib, out=Path(args.out))
    status = {j["job_id"]: job_state(Path(j["out"])) for j in jobs}
    run_log.update({"pool": pool, "finished_utc": common.utc_now(), "complete": all(v == "done" for v in status.values()),
                    "states": {name: sum(1 for v in status.values() if v == name) for name in sorted(set(status.values()))}})
    code = 0 if run_log["complete"] else 1
    if args.stage == "frozen":
        e2 = e2_summary(jobs, state["commit"])
        common.write_json(Path(args.out) / "e2.json", e2)
        run_log["e2_passed"] = e2["passed"]
        say(f"check E2: {e2['identical']}/{e2['jobs']} identical, {len(e2['missing'])} missing, {len(e2['mismatched'])} mismatched")
        if e2["mismatched"]:
            say("check E2 FAILED: P2-02 stops here (D-225-P item 3); report the mismatch")
            code = 3
    common.write_json(Path(args.out) / f"run_{args.stage}.json", run_log)
    say(f"complete: {run_log['complete']} {run_log['states']}")
    return code


def cmd_report(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    state = common.code_state()
    e2_path = Path(args.out) / "e2.json"
    e2 = common.load_json(e2_path) if e2_path.is_file() else {}
    if not e2.get("passed"):
        raise common.EntryRefusal("check E2 has not passed; nothing is read before it does")
    args.frozen_root = None
    jobs = build_jobs(protocol, args, None)
    by_reading: dict[str, list[dict[str, Any]]] = {}
    for job in jobs:
        by_reading.setdefault(job["reading"], []).append(job)
    complete, incomplete = [], {}
    for name, members in sorted(by_reading.items()):
        missing = [j["job_id"] for j in members if job_state(Path(j["out"])) != "done"]
        if missing:
            incomplete[name] = {"missing": len(missing), "first": missing[0]}
        else:
            complete.append(name)
    primary = next(j["reading"] for j in jobs if j["primary"])
    if primary not in complete:
        raise common.EntryRefusal(f"the primary reading {primary} is incomplete: {incomplete[primary]}")
    payloads, commits = [], set()
    for name in complete:  # readings are merged whole or not at all
        for job in by_reading[name]:
            payloads.append(common.load_json(Path(job["out"]) / JOB_FILE))
            commits.add(common.load_json(Path(job["out"]) / RECEIPT)["code_commit"])
    if len(commits) != 1:
        raise common.EntryRefusal(f"jobs were produced at {len(commits)} commits: {sorted(map(str, commits))}")
    rows = merge.merge_rows(payloads)
    merged = []
    for reading in protocol["readings"]:
        if reading_name(reading) in complete:
            variants = list(reading["variants"]) + (["OL"] if reading["open_loop"] else [])
            merged.append({"set": reading["set"], "front_end": reading["front_end"], "seeds": reading["seeds"],
                           "variants": variants, "primary": reading["primary"]})
    judged = stop.evaluate(rows, merged, bootstrap=protocol["bootstrap"])
    report = {
        "schema_version": merge.SCHEMA_VERSION, "step": "P2-02e", "decision_record": "D-225-P section P2-02",
        "code": state, "run_commit": sorted(map(str, commits))[0], "frozen_commit": protocol["frozen"]["commit"],
        "written_utc": common.utc_now(), "protocol_sha256": common.file_sha256(PROTOCOL_PATH),
        "merge_order": protocol["merge_order"], "readings_merged": complete, "readings_not_merged": incomplete,
        "e2": {name: e2[name] for name in ("jobs", "compared", "identical", "passed", "code_commit")},
        "stop_rule_schema": stop.SCHEMA_VERSION, "stop_rule": judged["stop_rule"], "bounds": judged["readings"], "summary": merge.summarise(rows), "rows": rows,
        "status": {"implemented": True, "verified_by": "unit tests on synthetic fixtures; the run itself is the reading"},
    }
    common.write_json(args.export, report)
    say(f"merged {len(rows)} rows from {complete}; wrote {args.export}")
    rule = judged["stop_rule"]
    for criterion in rule["criteria"]:
        say(f"{criterion['name']} {criterion['metric']}: bound {criterion['bound']} (min {criterion['min_bound']}), "
            f"one-sided 95 % lower bound {criterion['lower_bound_one_sided']}, passed {criterion['passed']}")
    say(f"stop rule: {rule['decision']}; check K: {rule['check_k']['status']} (a user decision on P2-03 follows)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def roots(p: argparse.ArgumentParser, *, frozen: bool = True) -> None:
        p.add_argument("--data-root", default="/root/autodl-tmp", help="the hf_fetch --dest of T0 and T1")
        p.add_argument("--t2-dest", default=None, help="the separate hf_fetch --dest of T2 (S3-03 audits for check E2)")
        p.add_argument("--out", required=True, help="P2-02 output root (outside Git)")
        if frozen:
            p.add_argument("--frozen-root", required=True, help="the detached worktree of the S3-04 freeze commit")

    p = sub.add_parser("fetch-list", help="P2-02a")
    p.add_argument("--data-root", default="/root/autodl-tmp")
    p.add_argument("--t2-dest", required=True)
    p.add_argument("--frozen-root", default=None)
    p.add_argument("--sam2", action="store_true", help="also the Q5 inputs (SAM 2.1 cache, weights, ReID head, S3-03 audits)")
    p.add_argument("--p2-dev", action="store_true", help="also point to the P2-dev inputs (the P2-01a list)")
    p.set_defaults(func=cmd_fetch_list)
    for name, help_text, func in (("trial", "P2-02b", cmd_trial), ("run", "P2-02c (--stage frozen) and P2-02d (--stage oracle)", cmd_run)):
        p = sub.add_parser(name, help=help_text)
        roots(p)
        p.add_argument("--retry-failed", action="store_true", help="set failed job directories aside and run them again")
        p.add_argument("--min-free-gib", type=float, default=10.0, help="stop starting jobs below this free disk")
        p.add_argument("--allow-dirty", action="store_true")
        if name == "run":
            p.add_argument("--stage", required=True, choices=("frozen", "oracle"))
            p.add_argument("--reading", action="append", default=None,
                           help="limit to readings such as validation/sam2 (repeatable; default: every reading of the stage)")
        p.set_defaults(func=func)
    p = sub.add_parser("report", help="P2-02e")
    roots(p, frozen=False)
    p.add_argument("--export", required=True)
    p.set_defaults(func=cmd_report)
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
