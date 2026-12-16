#!/usr/bin/env python3
"""D-224-REV part C: the cost of one memory step for all nine methods of the first paper (validation only).

The 2026-12-16 review of the SCI draft asked for a model-performance figure across methods.  Part B (LOG-337) timed
Rb-ERI only, through the plug-in.  Part C times every method of the main table at its S3-04 configuration on the same
43 validation episodes and both front ends, through the frozen runner of ``dea8c20`` (``vsmt.lean_runner.run_frame``,
the call the plug-in wraps).  Learned methods run at seed 7 with their S3-03 heads (NoVersion uses the Rb-ERI heads, as
in S3-04).  Rb-ERI is timed again here so that all nine share one host, one session and one code path.

Timed: process CPU time and wall time of ``run_frame`` per frame.  Not timed: reading the cache frame, its seal check
and the public depth view (the shared front end), the teacher and every evaluator.  Peak RSS is the job process's
``ru_maxrss``; the RSS after setup (imports, heads, ReID projector, before the first frame) is recorded beside it, so
the growth during the episode can be read apart from the libraries every method loads.

Check C3: the replay's trajectory digest must equal the S3-03 reference audit of the same method, configuration,
seed and episode (``trajectory_sha256``).  A job that differs is listed and left out of the reading.

Steps (outputs under --out, default /root/autodl-tmp/rev-runtime-arms):

  RTA-1  plan     build the 774 jobs (9 methods x 2 front ends x 43 episodes) and check every input: the frozen worktree,
                  the head files against the S3-04 freeze receipt, the references, the read boundary; exit 3 on problems
  RTA-2  trial    the jobs of the median and the 75th-percentile SAM 2.1 episode for all nine methods; writes trial.json
                  with CPU-s per frame and the predicted CPU-hours (per method a + b F + c F^2 fitted on 2 points is not
                  identifiable, so the prediction scales each method's per-frame cost by F^2 / F from the longer episode,
                  an upper bound for the shorter ones)
  RTA-3  run      every job (resume rules of review_diagnostics: kept, failed, interrupted), --workers (default 8),
                  with the one-minute load sampled; refused when the load at the start exceeds 2.0 unless --shared-host
  RTA-4  report   the reading into --export (results/vsmt_lean_review_runtime_arms_<commit>.json)

Every child runs with one BLAS/OpenMP thread.  Nothing is deleted.  No test path is read.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
SERVER_ROOT = "/root/autodl-tmp"
ARMS = ("TAF", "ELU-P", "RAC", "LOW", "HandCost", "HeuristicLabel", "NoVersion", "AssocOnly", "VSMT-lean")
SEED = 7
HEADS_FILE = {"VSMT-lean": "weights_grouped.json", "HeuristicLabel": "weights_grouped.json", "AssocOnly": "weights.json"}
WORKERS = 8
MAX_LOAD_AT_START = 2.0
LOAD_SAMPLE_SECONDS = 60
FRAMES_FILE = "frames.json.gz"
RECEIPT_FILE = "receipt.json"
SCHEMA = "lean-review-runtime-arms-v1"


# --------------------------------------------------------------------------
# one job (runs in its own process, inside the frozen worktree's code)
# --------------------------------------------------------------------------

def job_main(spec_path: Path) -> int:
    """Replay one episode of one method through the frozen runner and time each ``run_frame`` call."""

    job = json.loads(spec_path.read_text(encoding="utf-8"))
    frozen = Path(job["frozen_root"])
    for item in (frozen / "ops" / "vsmt", frozen / "src"):  # the frozen code first, before any vsmt import
        sys.path.insert(0, str(item))
    import resource

    import lean_s1_04_diagnostics as diag
    import lean_s2_01_runner as s2_01
    import lean_s2_04_evaluate_episode as s2_04
    from lean_s2_05_node_audit import trajectory_sha256
    from vsmt import lean_runner as lr

    def rss_mib() -> float:
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)

    out = Path(job["out"])
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    policy, missing = s2_04.gather_teacher_policy()
    if missing:
        raise SystemExit(f"policy values still null: {missing}")
    config = lr.validate_arm_config(job["arm"], job["config"])
    cache_dir = Path(job["cache_dir"])
    projector, _ = s2_01.reid_projector(job["descriptor"], job["reid"], mask_source=job["mask_source"], device="cpu")
    scorer = None
    if job["heads"]:
        from vsmt import lean_model

        scorer = lean_model.LeanScorer(lean_model.load_heads(s2_04.load_json(Path(job["heads"])), device="cpu"), device="cpu")
    _, frame_paths = s2_04.verify_cache_episode(cache_dir, diag.registered_descriptor_asset_sha256s(), mask_source=job["mask_source"])
    depth_view = s2_04.episode_depth_reader(Path(job["raw_dir"]), cache_dir)
    rss_setup = rss_mib()

    state = lr.initial_state(episode_id=job["episode_id"], arm=job["arm"])
    receipts, rows = [], []
    for index, path in enumerate(frame_paths):
        frame = diag.cache_runner.load_cache_frame(path)
        frame[lr.PUBLIC_DEPTH_VIEW_KEY] = depth_view(index, frame)
        cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
        step = lr.run_frame(state, frame, arm=job["arm"], config=config, policy=policy["runner"], descriptor=job["descriptor"],
                            projector=projector, scorer=scorer)
        cpu, wall = time.process_time_ns() - cpu0, time.perf_counter_ns() - wall0
        state = step["state"]
        receipts.append(step["receipt"])
        entities = state["memory"]["entities"]
        rows.append([index, round(cpu / 1e6, 3), round(wall / 1e6, 3), len(frame["fragments"]),
                     sum(1 for e in entities if e["state"] == "active"), sum(1 for e in entities if e["state"] == "dormant"),
                     sum(1 for e in entities if e["state"] == "retracted")])
    digest = trajectory_sha256(receipts)
    reference = s2_04.load_json(Path(job["reference"]))
    with gzip.open(out / FRAMES_FILE, "wb", compresslevel=6) as handle:
        handle.write(json.dumps({"columns": ["frame", "cpu_ms", "wall_ms", "fragments", "active", "dormant", "retracted"],
                                 "rows": rows}).encode("utf-8"))
    import review_diagnostics as rd

    rd.write_json(out / RECEIPT_FILE, {
        "schema_version": SCHEMA, "job_id": job["job_id"], "status": "succeeded", "started_utc": started,
        "finished_utc": rd.utc_now(), "frames": len(rows), "trajectory_sha256": digest,
        "reference_trajectory_sha256": reference.get("trajectory_sha256"), "c3_identical": digest == reference.get("trajectory_sha256"),
        "rss_after_setup_mib": rss_setup, "peak_rss_mib": rss_mib(), "outputs": {FRAMES_FILE: rd.file_sha256(out / FRAMES_FILE)}})
    return 0


# --------------------------------------------------------------------------
# job list, plan, trial, run, report (driver process)
# --------------------------------------------------------------------------

def _rd():
    sys.path.insert(0, str(HERE.parent))
    import review_diagnostics as rd

    return rd


def selected_runs(rd: Any, config: Mapping[str, Any], front: str) -> dict[str, dict[str, Any]]:
    """The S3-04 test run of each method at seed 7 (learned) or its only run (rule-based)."""

    runs = rd.load_json(ROOT / config["fronts"][front]["selection_record"])["test_runs"]
    chosen = {}
    for arm in ARMS:
        found = [r for r in runs if r["arm"] == arm and r["seed"] in (None, SEED)]
        if len(found) != 1:
            raise rd.EntryRefusal(f"selection:{front}:{arm}: {len(found)} runs at seed {SEED}")
        chosen[arm] = found[0]
    return chosen


def jobs_of(rd: Any, config: Mapping[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    restore = config["inputs"]["restore"]
    data_root, t2_dest, out = Path(args.data_root), Path(args.t2_dest), Path(args.out)
    jobs = []
    for front in rd.FRONTS:
        mask_source = config["fronts"][front]["mask_source"]
        for arm, run in selected_runs(rd, config, front).items():
            seed = run["seed"]
            heads_rel = None
            if run["heads_arm"]:
                heads_rel = restore["training"].format(front=front, arm=run["heads_arm"], seed=seed) + "/" + HEADS_FILE[run["heads_arm"]]
            for episode, frames in rd.episodes(config, front).items():
                job_out = out / "jobs" / front / arm / episode
                jobs.append({
                    "job_id": f"{front}/{arm}/{episode}", "part": "C", "front_end": front, "arm": arm, "seed": seed,
                    "config_index": int(run["config_index"]), "config": dict(run["config"]), "episode_id": episode,
                    "frames": frames, "out": str(job_out), "python": sys.executable, "frozen_root": str(args.frozen_root),
                    "mask_source": mask_source, "descriptor": config["frozen"]["descriptor"],
                    "reid": str(data_root / restore["reid"][front]),
                    "heads": None if heads_rel is None else str(data_root / heads_rel), "heads_relative": heads_rel,
                    "cache_dir": str(data_root / restore["cache"][front] / episode),
                    "raw_dir": str(data_root / restore["raw"] / episode),
                    "reference": str(t2_dest / rd.reference_relative(config, front, arm, int(run["config_index"]), seed, episode)),
                    "read_paths": [str(data_root / restore["cache"][front] / episode), str(data_root / restore["raw"] / episode),
                                   str(data_root / restore["reid"][front]), *([] if heads_rel is None else [str(data_root / heads_rel)])],
                })
    return jobs


def run_job(rd: Any, job: dict[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    rd.write_json(out / "job_spec.json", job)
    child = rd.run_child([job["python"], "-X", "utf8", str(HERE), "job", "--spec", str(out / "job_spec.json")],
                         cwd=Path(job["frozen_root"]), env={**os.environ, **config["thread_env"]}, log=out / "job.log")
    receipt = rd.load_json(out / RECEIPT_FILE) if (out / RECEIPT_FILE).is_file() else {"status": "failed", "outputs": {}}
    receipt["process"] = child
    if child["returncode"] != 0:
        receipt["status"] = "failed"
    rd.write_json(out / RECEIPT_FILE, receipt)
    return receipt


def pool(rd: Any, jobs: list[dict[str, Any]], config: Mapping[str, Any], *, workers: int, args: argparse.Namespace) -> dict[str, Any]:
    """review_diagnostics.run_pool with this part's job runner (same resume rules and disk floor)."""

    original = rd.run_runtime_job
    rd.run_runtime_job = lambda job, cfg: run_job(rd, job, cfg)  # part "C" jobs take the non-"A" branch of run_pool
    try:
        return rd.run_pool(jobs, config, workers=workers, retry_failed=args.retry_failed, min_free_gib=args.min_free_gib,
                           out=Path(args.out))
    finally:
        rd.run_runtime_job = original


def cmd_plan(rd: Any, config: Mapping[str, Any], args: argparse.Namespace) -> int:
    jobs = jobs_of(rd, config, args)
    problems = []
    state = rd.code_state(Path(args.frozen_root))
    if state.get("commit") != config["frozen"]["commit"] or state.get("dirty"):
        problems.append(f"frozen_worktree:{args.frozen_root}:{state}")
    frozen_heads = rd.load_json(rd.FREEZE_RECEIPT)["frozen_bytes"]["heads"]
    for rel in sorted({j["heads_relative"] for j in jobs if j["heads_relative"]}):
        path, expected = Path(args.data_root) / rel, frozen_heads.get(f"{SERVER_ROOT}/{rel}")
        if expected is None:
            problems.append(f"heads_not_in_freeze_receipt:{rel}")
        elif not path.is_file():
            problems.append(f"heads_missing:{path}")
        elif rd.file_sha256(path) != expected:
            problems.append(f"heads_digest:{path}")
    for job in jobs:
        problems += [f"input_missing:{p}" for p in job["read_paths"] if not Path(p).exists()]
        if not Path(job["reference"]).is_file():
            problems.append(f"reference_missing:{job['reference']}")
    try:
        rd.refuse_paths([p for j in jobs for p in [*j["read_paths"], j["reference"]]], config, reader="review-runtime-arms")
    except rd.EntryRefusal as exc:
        problems.append(f"read_boundary:{exc}")
    problems = sorted(set(problems))
    frames = {arm: sum(j["frames"] for j in jobs if j["arm"] == arm) for arm in ARMS}
    rd.write_json(Path(args.out) / "plan.json", {"schema_version": SCHEMA, "step": "RTA-1", "written_utc": rd.utc_now(),
                                                 "code": rd.code_state(), "jobs": len(jobs), "frames": frames,
                                                 "resources": rd.resources(), "problems": problems})
    rd.say(f"plan: {len(jobs)} jobs, {sum(frames.values())} frames, {len(problems)} problems")
    for problem in problems[:20]:
        rd.say(f"  {problem}")
    return 0 if not problems else 3


def require_plan(rd: Any, args: argparse.Namespace) -> None:
    path = Path(args.out) / "plan.json"
    if not path.is_file() or rd.load_json(path)["problems"]:
        raise rd.EntryRefusal("run plan first, with no problems left")


def trial_episodes(rd: Any, config: Mapping[str, Any]) -> list[str]:
    counts = sorted(rd.episodes(config, "sam2").items(), key=lambda item: (item[1], item[0]))
    return [counts[(len(counts) - 1) // 2][0], counts[(3 * (len(counts) - 1)) // 4][0]]


def cmd_trial(rd: Any, config: Mapping[str, Any], args: argparse.Namespace) -> int:
    require_plan(rd, args)
    jobs = jobs_of(rd, config, args)
    picked = trial_episodes(rd, config)
    chosen = [j for j in jobs if j["front_end"] == "sam2" and j["episode_id"] in picked]
    result = pool(rd, chosen, config, workers=min(len(chosen), args.workers), args=args)
    per_arm: dict[str, Any] = {}
    for arm in ARMS:
        mine = sorted((j for j in chosen if j["arm"] == arm), key=lambda j: j["frames"])
        receipts = [rd.load_json(Path(j["out"]) / RECEIPT_FILE) for j in mine]
        cpu_s = [None if not r.get("process", {}).get("cpu_seconds") else r["process"]["cpu_seconds"] for r in receipts]
        long_job, long_cpu = mine[-1], cpu_s[-1]
        scale = None if long_cpu is None else long_cpu / long_job["frames"] ** 2  # CPU-s per F^2, from the longer episode
        predicted = None if scale is None else sum(scale * max(j["frames"], long_job["frames"]) * j["frames"]
                                                   for j in jobs if j["arm"] == arm) / 3600
        per_arm[arm] = {"episodes": [j["episode_id"] for j in mine], "frames": [j["frames"] for j in mine],
                        "process_cpu_seconds": cpu_s, "c3": [r.get("c3_identical") for r in receipts],
                        "peak_rss_mib": [r.get("peak_rss_mib") for r in receipts], "predicted_cpu_hours_upper": predicted}
    known = [v["predicted_cpu_hours_upper"] for v in per_arm.values()]
    total = None if None in known else sum(known)
    passed = all(all(v["c3"]) for v in per_arm.values())
    rd.write_json(Path(args.out) / "trial.json", {"schema_version": SCHEMA, "step": "RTA-2", "written_utc": rd.utc_now(),
                                                  "code": rd.code_state(), "per_arm": per_arm,
                                                  "predicted_cpu_hours_upper": total, "pool": result, "passed": passed})
    rd.say(f"trial: {'passed' if passed else 'FAILED (C3)'}; predicted at most {total and round(total, 1)} CPU-h")
    for arm, value in per_arm.items():
        rd.say(f"  {arm}: {value['frames']} frames, {value['process_cpu_seconds']} CPU-s, C3 {value['c3']}")
    return 0 if passed else 3


def cmd_run(rd: Any, config: Mapping[str, Any], args: argparse.Namespace) -> int:
    require_plan(rd, args)
    trial = Path(args.out) / "trial.json"
    if not trial.is_file() or not rd.load_json(trial).get("passed"):
        raise rd.EntryRefusal("trial.json missing or not passed")
    info = rd.resources()
    load = (info.get("load_average") or [0.0])[0]
    if load > MAX_LOAD_AT_START and not args.shared_host:
        raise rd.EntryRefusal(f"one-minute load {load:.1f} exceeds {MAX_LOAD_AT_START}; pass --shared-host to mark the reading")
    samples: list[dict[str, Any]] = []
    done = threading.Event()

    def sample() -> None:
        while not done.wait(LOAD_SAMPLE_SECONDS):
            samples.append({"utc": rd.utc_now(), "load_average": list(os.getloadavg()) if hasattr(os, "getloadavg") else None})

    threading.Thread(target=sample, daemon=True).start()
    try:
        result = pool(rd, jobs_of(rd, config, args), config, workers=args.workers, args=args)
    finally:
        done.set()
    rd.write_json(Path(args.out) / "run.json", {"schema_version": SCHEMA, "step": "RTA-3", "written_utc": rd.utc_now(),
                                                "code": rd.code_state(), "workers": args.workers, "resources_at_start": info,
                                                "shared_host": bool(args.shared_host), "load_samples": samples, "pool": result})
    failed = [r for r in result["results"] if r["status"] != "succeeded"] + [{"job_id": j} for j in result["blocked"]]
    rd.say(f"run: {len(result['results'])} run, {len(failed)} not succeeded")
    return 0 if not failed else 3


def reading(rd: Any, jobs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per front end and method: CPU and wall ms per frame (quantiles over all frames), peak and setup RSS."""

    out: dict[str, Any] = {}
    for front in rd.FRONTS:
        out[front] = {}
        for arm in ARMS:
            mine = [j for j in jobs if j["front_end"] == front and j["arm"] == arm]
            receipts = {j["job_id"]: rd.load_json(Path(j["out"]) / RECEIPT_FILE) for j in mine}
            differing = sorted(k for k, r in receipts.items() if not r.get("c3_identical"))
            cpu, wall, stored, mapped = [], [], [], []
            for job in mine:
                if job["job_id"] in differing:
                    continue
                with gzip.open(Path(job["out"]) / FRAMES_FILE, "rb") as handle:
                    table = json.loads(handle.read().decode("utf-8"))
                at = {name: i for i, name in enumerate(table["columns"])}
                cpu += [float(r[at["cpu_ms"]]) for r in table["rows"]]
                wall += [float(r[at["wall_ms"]]) for r in table["rows"]]
                mapped += [r[at["active"]] + r[at["dormant"]] for r in table["rows"]]
                stored += [r[at["active"]] + r[at["dormant"]] + r[at["retracted"]] for r in table["rows"]]
            used = [r for k, r in receipts.items() if k not in differing]
            fit = rd.least_squares(stored, cpu)   # per frame, before sorting: CPU ms against the stored entity records
            cpu.sort()
            wall.sort()
            out[front][arm] = {
                "episodes": len(mine), "c3_differing": differing, "frames": len(cpu),
                "cpu_ms_per_frame": {"mean": None if not cpu else sum(cpu) / len(cpu), "median": rd.percentile(cpu, 0.5),
                                     "p90": rd.percentile(cpu, 0.9), "p99": rd.percentile(cpu, 0.99), "max": cpu[-1] if cpu else None},
                "wall_ms_per_frame": {"mean": None if not wall else sum(wall) / len(wall), "median": rd.percentile(wall, 0.5)},
                "stored_records_per_frame": {"mean": None if not stored else sum(stored) / len(stored),
                                             "median": None if not stored else statistics.median(stored)},
                "map_entities_per_frame": {"mean": None if not mapped else sum(mapped) / len(mapped),
                                           "median": None if not mapped else statistics.median(mapped)},
                "cpu_ms_on_stored_records": fit,
                "peak_rss_mib": {"max": max((float(r["peak_rss_mib"]) for r in used), default=None),
                                 "median": None if not used else statistics.median(float(r["peak_rss_mib"]) for r in used)},
                "rss_after_setup_mib_median": None if not used else statistics.median(float(r["rss_after_setup_mib"]) for r in used),
            }
    return out


def cmd_report(rd: Any, config: Mapping[str, Any], args: argparse.Namespace) -> int:
    jobs = jobs_of(rd, config, args)
    missing = sorted(j["job_id"] for j in jobs if rd.job_state(Path(j["out"])) != "succeeded")
    if missing:
        raise rd.EntryRefusal(f"{len(missing)} jobs not succeeded (first: {missing[0]})")
    run = rd.load_json(Path(args.out) / "run.json")
    rd.write_json(args.export, {
        "schema_version": SCHEMA, "step": "RTA-4", "decision": config["decision"] + " (part C, 2026-12-16 review)",
        "written_utc": rd.utc_now(), "code": rd.code_state(), "frozen_commit": config["frozen"]["commit"], "seed": SEED,
        "timed_call": "vsmt.lean_runner.run_frame of the frozen runner (dea8c20); cache reading, seal checks and the public "
                      "depth view are outside the timed call",
        "host": {"resources_at_start": run["resources_at_start"], "shared_host": run["shared_host"], "workers": run["workers"],
                 "load_samples": run["load_samples"]},
        "reading": reading(rd, jobs), "front_end_cost_on_record": config["front_end_cost_on_record"],
        "note": "validation only; descriptive; one seed per learned method"})
    rd.say(f"report: export {args.export}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "trial", "run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--data-root", default=SERVER_ROOT, help="restore root of T1 and T0")
        p.add_argument("--t2-dest", default=f"{SERVER_ROOT}/rev-t2", help="restore root of T2")
        p.add_argument("--frozen-root", default="/root/p2-frozen-dea8c20", help="clean detached worktree of dea8c20")
        p.add_argument("--out", default=f"{SERVER_ROOT}/rev-runtime-arms")
        p.add_argument("--min-free-gib", type=float, default=20.0)
        p.add_argument("--retry-failed", action="store_true")
        p.add_argument("--workers", type=int, default=WORKERS)
        if name == "run":
            p.add_argument("--shared-host", action="store_true")
        if name == "report":
            p.add_argument("--export", required=True)
    job = sub.add_parser("job")
    job.add_argument("--spec", required=True)
    args = parser.parse_args(argv)
    if args.command == "job":
        return job_main(Path(args.spec))
    rd = _rd()
    config = rd.load_config()
    handlers = {"plan": cmd_plan, "trial": cmd_trial, "run": cmd_run, "report": cmd_report}
    try:
        return handlers[args.command](rd, config, args)
    except rd.EntryRefusal as exc:
        rd.say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
