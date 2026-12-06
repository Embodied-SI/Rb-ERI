#!/usr/bin/env python3
"""P2-02g (ruling of 2026-12-06 on check K): history-continuity and retract diagnostic over the P2-02 outputs.

Descriptive, validation and instance front end only (the primary P2-02 reading); no threshold is set from it.  The
method is in ``src/identity_revision/p2_02g_probe.py``.

Subcommands, in order:

  plan      read the released O and OG ``p2_job.json`` of every (house, seed); select the 102-0 events that O keeps and
            OG misses (at 10 frames or at the end); write <out>/plan.json with the (house, seed) pairs to probe and
            their predicted CPU-hours (the released OG run seconds).  Reads only.
  run       the probed OG replay of every planned pair (``p2_02g_job.py``), largest episode first, through the P2-02
            pool (``p2_02_replay.run_pool`` with this job script); resume, set-aside and disk rules are P2-02's.
            Exit 0 complete, 1 incomplete (rerun resumes), 3 when a replay differs from its released OG job.
  retracts  RETRACT atoms by target origin in the history logs of the released frozen, O, OS, OM and OG jobs of every
            (house, seed), with each run's first-paper FRR counts, into <out>/retracts.json.  Reads only.
  report    attribute every selected event on its probe (Part B of the method), summarise, add the retract summary,
            write --export (results/p2_02g_<commit7>.json).  Exit 0 only when every mechanism check passed: every
            probed replay identical to its released job, no inconsistent symptom record, every event snapshotted.

Readers refuse any path containing ``/test/`` or ``s3-05-run`` and any path a test-root marker covers (P2-02's rule).

Example (server; paths resolved there, not guessed):

  python -X utf8 ops/p2/p2_02g.py plan --p2-02-out /root/autodl-tmp/p2-02-out --out /root/autodl-tmp/p2-02g-out
  python -X utf8 ops/p2/p2_02g.py run --p2-02-out /root/autodl-tmp/p2-02-out --out /root/autodl-tmp/p2-02g-out \
      --frozen-root /root/p2-frozen-dea8c20
  python -X utf8 ops/p2/p2_02g.py retracts --p2-02-out /root/autodl-tmp/p2-02-out --out /root/autodl-tmp/p2-02g-out
  python -X utf8 ops/p2/p2_02g.py report --out /root/autodl-tmp/p2-02g-out --export results/p2_02g_<commit7>.json
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)
import p2_02_replay as replay  # noqa: E402

from identity_revision import p2_02g_probe as probe  # noqa: E402

READER = "p2_02g"
JOB_SCRIPT = HERE.parent / "p2_02g_job.py"
RETRACT_VARIANTS = ("frozen", "O", "OS", "OM", "OG")
#: Memory of one retract reader (one history log in memory); a sizing guard, not a measured peak.
RETRACT_WORKER_GIB = 3.0


def say(text: str) -> None:
    print(f"[p2-02g] {text}", flush=True)


def primary_reading(protocol: dict[str, Any]) -> dict[str, Any]:
    return next(r for r in protocol["readings"] if r["primary"])


def pairs(protocol: dict[str, Any]) -> list[tuple[str, int, int]]:
    """(episode, seed, frames) of the primary reading, in the P2-02 merge order."""

    reading = primary_reading(protocol)
    episodes = replay.reading_episodes(protocol, reading)
    return [(episode, int(seed), int(frames)) for episode, frames in sorted(episodes.items()) for seed in reading["seeds"]]


def released_dir(protocol: dict[str, Any], root: Path, episode: str, seed: int, variant: str) -> Path:
    return replay.job_dir(root, primary_reading(protocol), episode, seed, variant)


def require_done(path: Path) -> dict[str, Any]:
    state = replay.job_state(path)
    if state != "done":
        raise common.EntryRefusal(f"released P2-02 job {path} is {state}, not done")
    return common.load_json(path / replay.RECEIPT)


# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------

def cmd_plan(args: argparse.Namespace) -> int:
    protocol = replay.load_protocol()
    root, out = Path(args.p2_02_out), Path(args.out)
    common.refuse_paths([root, out], reader=READER)
    rows, commits, table = [], set(), {}
    for episode, seed, frames in pairs(protocol):
        receipts = {v: require_done(released_dir(protocol, root, episode, seed, v)) for v in ("O", "OG")}
        commits |= {str(r["code_commit"]) for r in receipts.values()}
        jobs = {v: common.load_json(released_dir(protocol, root, episode, seed, v) / replay.JOB_FILE) for v in ("O", "OG")}
        selection = probe.select_events(jobs["O"]["analysis"]["per_event"], jobs["OG"]["analysis"]["per_event"])
        for name, count in selection["table"].items():
            table[name] = table.get(name, 0) + count
        if selection["selected"]:
            rows.append({"episode_id": episode, "seed": seed, "frames": frames, "selection": selection,
                         "og_run_seconds": float(receipts["OG"]["run_seconds"]),
                         "og_peak_rss_mib": receipts["OG"].get("peak_rss_mib")})
    if len(commits) != 1:
        raise common.EntryRefusal(f"the released O and OG jobs come from {len(commits)} commits: {sorted(commits)}")
    selected = [e for r in rows for e in r["selection"]["selected"]]
    plan = {"step": "P2-02g plan", "code": common.code_state(), "written_utc": common.utc_now(),
            "p2_02_out": str(root), "p2_02_run_commit": sorted(commits)[0], "reading": "validation/instance",
            "event_table": dict(sorted(table.items())),
            "selected_events": {"10": sum(1 for e in selected if "10" in e["horizons"]),
                                "end": sum(1 for e in selected if "end" in e["horizons"]), "any": len(selected)},
            "pairs": rows, "predicted_cpu_hours": round(sum(r["og_run_seconds"] for r in rows) / 3600, 1)}
    common.write_json(out / "plan.json", plan)
    say(f"{plan['selected_events']} events in {len(rows)} (house, seed) pairs; about {plan['predicted_cpu_hours']} "
        f"CPU-hours of probed OG replays (released OG run time)")
    return 0


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------

def load_plan(out: Path) -> dict[str, Any]:
    path = out / "plan.json"
    if not path.is_file():
        raise common.EntryRefusal("no plan.json: run `plan` first")
    return common.load_json(path)


def probe_jobs(protocol: dict[str, Any], plan: dict[str, Any], args: argparse.Namespace, commit: str | None) -> list[dict[str, Any]]:
    reading = primary_reading(protocol)
    jobs = []
    for row in plan["pairs"]:
        episode, seed = row["episode_id"], int(row["seed"])
        jobs.append({"job_id": f"validation/instance/{episode}/s{seed}/OG", "reading": replay.reading_name(reading),
                     "set": reading["set"], "front_end": reading["front_end"], "episode_id": episode, "seed": seed,
                     "variant": "OG", "frames": int(row["frames"]),
                     "probe_of": str(released_dir(protocol, Path(plan["p2_02_out"]), episode, seed, "OG")),
                     "out": str(replay.job_dir(Path(args.out), reading, episode, seed, "OG")),
                     "frozen_root": str(Path(args.frozen_root)), "our_commit": commit})
    return jobs


def identity_failures(jobs: list[dict[str, Any]]) -> list[str]:
    failed = []
    for job in jobs:
        receipt = Path(job["out"]) / replay.RECEIPT
        if receipt.is_file():
            body = common.load_json(receipt)
            if body.get("identity") is not None and not body["identity"]["identical"]:
                failed.append(job["job_id"])
    return failed


def cmd_run(args: argparse.Namespace) -> int:
    protocol = replay.load_protocol()
    state = common.code_state()
    replay.refuse_dirty(state, args)
    out = Path(args.out)
    plan = load_plan(out)
    if Path(plan["p2_02_out"]).resolve() != Path(args.p2_02_out).resolve():
        raise common.EntryRefusal(f"plan.json was made from {plan['p2_02_out']}, not {args.p2_02_out}")
    preflight = argparse.Namespace(data_root=args.p2_02_out, out=args.out, frozen_root=args.frozen_root, t2_dest=None)
    frozen_head = replay.preflight(protocol, preflight)
    jobs = probe_jobs(protocol, plan, args, state["commit"])
    peaks = [float(r["og_peak_rss_mib"]) / 1024.0 for r in plan["pairs"] if r.get("og_peak_rss_mib") is not None]
    per_worker = max([float(protocol["workers"]["per_worker_gib"]), *(1.1 * p for p in peaks)])
    sizing = replay.worker_count(common.resources(), per_worker_gib=per_worker, protocol=protocol, jobs=len(jobs))
    run_log: dict[str, Any] = {"step": "P2-02g run", "code": state, "frozen_code": frozen_head,
                               "started_utc": common.utc_now(), "jobs": len(jobs), "sizing": sizing,
                               "per_worker_basis": "max(P2-02 per-worker GiB, 1.1 x the released OG peak RSS)"}
    replay.JOB_SCRIPT = JOB_SCRIPT  # the P2-02 pool, with the probed job in place of p2_02_job.py
    pool = replay.run_pool(jobs, workers=sizing["workers"], retry_failed=args.retry_failed,
                           min_free_gib=args.min_free_gib, out=out)
    states = {j["job_id"]: replay.job_state(Path(j["out"])) for j in jobs}
    differing = identity_failures(jobs)
    run_log.update({"pool": pool, "finished_utc": common.utc_now(), "complete": all(v == "done" for v in states.values()),
                    "states": {name: sum(1 for v in states.values() if v == name) for name in sorted(set(states.values()))},
                    "identity_failures": differing})
    common.write_json(out / "run.json", run_log)
    say(f"complete: {run_log['complete']} {run_log['states']}; identity failures {len(differing)}")
    if differing:
        say("a probed replay differs from its released OG job: stop and report (the probe must not change the run)")
        return 3
    return 0 if run_log["complete"] else 1


# --------------------------------------------------------------------------
# retracts
# --------------------------------------------------------------------------

def retract_row(task: tuple[str, str, int, str]) -> dict[str, Any]:
    """One released run's RETRACT origins and FRR counts (a process-pool task; reads two files)."""

    directory, episode, seed, variant = task
    path = Path(directory)
    history = common.load_json_gz(path / "history.json.gz")
    job = common.load_json(path / replay.JOB_FILE)
    origins = probe.retract_origins(history["transaction_log"], history["journal"])
    frr = job["first_paper"]["report"]["false_retract_rate"]
    return {"episode_id": episode, "seed": seed, "variant": variant, **origins,
            "frr": {name: frr[name] for name in ("false_retracts", "judged_retracts", "ambiguous_retracts")}}


def cmd_retracts(args: argparse.Namespace) -> int:
    protocol = replay.load_protocol()
    root, out = Path(args.p2_02_out), Path(args.out)
    common.refuse_paths([root, out], reader=READER)
    tasks = []
    for episode, seed, _ in pairs(protocol):
        for variant in RETRACT_VARIANTS:
            path = released_dir(protocol, root, episode, seed, variant)
            require_done(path)
            tasks.append((str(path), episode, seed, variant))
    info = common.resources()
    cpu = common.cpu_workers(info, reserve=int(protocol["workers"]["reserve_vcpu"]))
    memory = common.memory_workers(info, reserve_gib=float(protocol["workers"]["reserve_gib"]), per_worker_gib=RETRACT_WORKER_GIB)
    workers = max(1, min(cpu, memory or cpu, len(tasks)))
    say(f"{len(tasks)} history logs on {workers} workers")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(retract_row, tasks, chunksize=4))  # map keeps the task order (merge order)
    common.write_json(out / "retracts.json", {
        "step": "P2-02g retracts", "code": common.code_state(), "written_utc": common.utc_now(), "p2_02_out": str(root),
        "workers": {"workers": workers, "cpu": cpu, "memory_cap": memory, "per_worker_gib": RETRACT_WORKER_GIB,
                    "resources": info},
        "rows": rows})
    summary = probe.summarise_retracts(rows)
    for variant, block in summary.items():
        say(f"{variant}: {block['retracts']} RETRACT atoms {block['by_origin']}; FRR counts "
            f"{block['false_retracts']}/{block['judged_retracts']}")
    return 0


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def cmd_report(args: argparse.Namespace) -> int:
    protocol = replay.load_protocol()
    out = Path(args.out)
    plan = load_plan(out)
    retracts_path = out / "retracts.json"
    if not retracts_path.is_file():
        raise common.EntryRefusal("no retracts.json: run `retracts` first")
    jobs = probe_jobs(protocol, plan, argparse.Namespace(out=args.out, frozen_root=""), None)
    missing = [j["job_id"] for j in jobs if replay.job_state(Path(j["out"])) != "done"]
    if missing:
        raise common.EntryRefusal(f"{len(missing)} probed replays are not done (first: {missing[0]}); run `run` first")
    rows, checks, commits, identical = [], {}, set(), 0
    for job, pair in zip(jobs, plan["pairs"]):
        receipt = common.load_json(Path(job["out"]) / replay.RECEIPT)
        commits.add(str(receipt["code_commit"]))
        payload = common.load_json_gz(Path(job["out"]) / "probe.json.gz")
        identical += int(payload["identity"]["identical"])
        for name, count in payload["checks"].items():
            checks[name] = checks.get(name, 0) + int(count)
        for row in probe.attribute_episode(pair["selection"], payload["ticks"], frames=int(payload["frames"])):
            rows.append({"episode_id": pair["episode_id"], "seed": pair["seed"], **row})
    if len(commits) != 1:
        raise common.EntryRefusal(f"probed replays come from {len(commits)} commits: {sorted(commits)}")
    retract_rows = common.load_json(retracts_path)["rows"]
    unsnapshotted = sum(1 for r in rows if r.get("reason") == "event_not_snapshotted")
    mechanism = {"probed_replays": len(jobs), "identical": identical,
                 "split_inconsistent": checks.get("split_inconsistent", 0),
                 "merge_inconsistent": checks.get("merge_inconsistent", 0),
                 "events_not_snapshotted": unsnapshotted}
    mechanism["passed"] = (identical == len(jobs) and not mechanism["split_inconsistent"]
                           and not mechanism["merge_inconsistent"] and not unsnapshotted)
    state = common.code_state()
    report = {
        "schema_version": probe.SCHEMA_VERSION, "step": "P2-02g",
        "decision_record": "DECISIONS, ruling of 2026-12-06 on check K after P2-02",
        "code": state, "probe_commit": sorted(commits)[0], "p2_02_run_commit": plan["p2_02_run_commit"],
        "frozen_commit": protocol["frozen"]["commit"], "written_utc": common.utc_now(), "reading": plan["reading"],
        "event_table": plan["event_table"], "selected_events": plan["selected_events"], "mechanism": mechanism,
        "probe_checks": dict(sorted(checks.items())), "attribution": probe.summarise_attributions(rows), "rows": rows,
        "retracts": probe.summarise_retracts(retract_rows),
        "retract_rows": [{k: v for k, v in r.items() if k != "successor_ages"} for r in retract_rows],
        "status": {"implemented": True, "descriptive": True,
                   "verified_by": "unit tests on synthetic fixtures; identity of every probed replay with its released job"},
    }
    common.write_json(args.export, report)
    say(f"wrote {args.export}; mechanism passed {mechanism['passed']} {mechanism}")
    for horizon, block in report["attribution"].items():
        say(f"horizon {horizon}: {block['events']} events {block['categories']}")
    return 0 if mechanism["passed"] else 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan", help="select events and (house, seed) pairs (reads only)")
    p.add_argument("--p2-02-out", required=True, help="the P2-02 output root (its jobs/ directory)")
    p.add_argument("--out", required=True, help="P2-02g output root (outside Git)")
    p.set_defaults(func=cmd_plan)
    p = sub.add_parser("run", help="probed OG replays of the planned pairs")
    p.add_argument("--p2-02-out", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frozen-root", required=True, help="the clean dea8c20 worktree P2-02 used")
    p.add_argument("--retry-failed", action="store_true", help="set failed job directories aside and run them again")
    p.add_argument("--min-free-gib", type=float, default=20.0, help="stop starting jobs below this free disk")
    p.add_argument("--allow-dirty", action="store_true")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("retracts", help="RETRACT atoms by origin in the released history logs (reads only)")
    p.add_argument("--p2-02-out", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_retracts)
    p = sub.add_parser("report", help="attribute, summarise and export")
    p.add_argument("--out", required=True)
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
