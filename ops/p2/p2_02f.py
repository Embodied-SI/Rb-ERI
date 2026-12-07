#!/usr/bin/env python3
"""P2-02f (approved 2026-12-06, PLAN Section 10 row P2-02f): SAM 2.1 pieces of one instance over the P2-02 outputs.

Descriptive: validation, SAM 2.1 front end, seed 7, variants frozen, O and OG (the P2-02 descriptive reading of
D-225-P Q5).  Input to PLAN Section 10.1 only; no threshold is set from it.  The method is
``src/identity_revision/p2_02f_pieces.py``; one job per episode is ``p2_02f_job.py``.

Subcommands, in order:

  run     one job per episode of the reading (43), largest episode first, through the P2-02 pool
          (``p2_02_replay.run_pool`` with this job script); resume, set-aside and disk rules are P2-02's.  Every released
          job it reads must be done.  Exit 0 complete, 1 incomplete (rerun resumes), 3 when a job failed a mechanism
          check (its outputs are kept).  ``--episode`` (repeatable) limits the run to those episodes; a later run
          without it resumes and skips the jobs already done.
  report  sum the jobs' frame and run summaries, write --export (results/p2_02f_<commit7>.json).  Exit 0 only when every
          job is done and every mechanism check passed.

Readers refuse any path containing ``/test/`` or ``s3-05-run`` and any path a test-root marker covers (P2-02's rule).

There is no trial subcommand (review of 2026-12-07, item 12).  The first run is the largest episode alone, to read the
peak memory from its receipt (``peak_rss_mib``) before the pool is sized by P2-02's 2.5 GiB per worker:

  python -X utf8 ops/p2/p2_02f.py run --p2-02-out /root/autodl-tmp/p2-02-out --out /root/autodl-tmp/p2-02f-out \
      --frozen-root /root/p2-frozen-dea8c20 --episode procthor10k-0.1.2-train-00269

Example (server; paths resolved there, not guessed):

  python -X utf8 ops/p2/p2_02f.py run --p2-02-out /root/autodl-tmp/p2-02-out --out /root/autodl-tmp/p2-02f-out \
      --frozen-root /root/p2-frozen-dea8c20
  python -X utf8 ops/p2/p2_02f.py report --p2-02-out /root/autodl-tmp/p2-02-out --out /root/autodl-tmp/p2-02f-out \
      --export results/p2_02f_<commit7>.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)
import p2_02_replay as replay  # noqa: E402
import p2_02f_job  # noqa: E402

from identity_revision import p2_02f_pieces as pieces  # noqa: E402

READER = "p2_02f"
JOB_SCRIPT = HERE.parent / "p2_02f_job.py"
FRONT_END = "sam2"
VARIANTS = ("frozen", "O", "OG")
#: Readings the report states (review of 2026-12-07, items 3, 8 and 13; DECISIONS).
READING_NOTES = {
    "x1_keeper": "ranked by the X1 order over the whole same-label group (pixels on the instance, pixel count, "
                 "fragment ID); the teacher ranks only pieces aimed at one recalled entity, which the history log does "
                 "not record, so this is an approximation of the teacher's keeper",
    "scope_structural": "every label outside the P2-02 object scope and the floor (room|N): walls, doors, windows, "
                        "ceilings, and also object keys spawned after the reload",
    "types": "the ProcTHOR type prefix of the label (before the first |; a part Dresser|4|1___2 counts as Dresser); "
             "a fold row with pieces of two types counts once under each",
}


def say(text: str) -> None:
    print(f"[p2-02f] {text}", flush=True)


def reading_of(protocol: dict[str, Any]) -> dict[str, Any]:
    """The validation SAM 2.1 reading; refused unless it is seed 7 with variants frozen, O and OG."""

    reading = next(r for r in protocol["readings"] if r["set"] == "validation" and r["front_end"] == FRONT_END)
    if list(reading["seeds"]) != [7] or not set(VARIANTS) <= set(reading["variants"]):
        raise common.EntryRefusal(f"the {replay.reading_name(reading)} reading is seeds {reading['seeds']}, variants "
                                  f"{reading['variants']}; P2-02f reads seed 7, {list(VARIANTS)}")
    return reading


def build_jobs(protocol: dict[str, Any], args: argparse.Namespace, commit: str | None) -> list[dict[str, Any]]:
    reading = reading_of(protocol)
    out = Path(args.out)
    jobs = []
    episodes = replay.reading_episodes(protocol, reading)
    wanted = list(getattr(args, "episode", None) or [])
    unknown = sorted(set(wanted) - set(episodes))
    if unknown:
        raise common.EntryRefusal(f"episodes not in the {replay.reading_name(reading)} reading: {unknown}")
    for episode, frames in sorted(episodes.items()):
        if wanted and episode not in wanted:
            continue
        for seed in reading["seeds"]:
            jobs.append({
                "job_id": f"{reading['set']}/{FRONT_END}/{episode}/s{seed}/pieces", "reading": replay.reading_name(reading),
                "set": reading["set"], "front_end": FRONT_END, "episode_id": episode, "seed": int(seed),
                # ``variant`` is the first variant read; the P2-02 pool orders jobs by it
                "variant": VARIANTS[0], "variants": list(VARIANTS), "frames": int(frames),
                "released": {v: str(replay.job_dir(Path(args.p2_02_out), reading, episode, int(seed), v)) for v in VARIANTS},
                "out": str(out / "jobs" / reading["set"] / FRONT_END / episode / f"s{seed}" / "pieces"),
                "frozen_root": str(Path(args.frozen_root)) if getattr(args, "frozen_root", None) else None,
                "frozen_commit": protocol["frozen"]["commit"],
                "mask_source": protocol["frozen"]["front_ends"][FRONT_END]["mask_source"], "our_commit": commit})
    return jobs


def released_states(jobs: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Released job directories that are not done, by state."""

    out: dict[str, list[str]] = {}
    for job in jobs:
        for path in job["released"].values():
            state = replay.job_state(Path(path))
            if state != "done":
                out.setdefault(state, []).append(path)
    return out


def check_failures(jobs: list[dict[str, Any]]) -> list[str]:
    """Jobs whose receipt says a mechanism check failed (as opposed to a crash)."""

    failed = []
    for job in jobs:
        receipt = Path(job["out"]) / replay.RECEIPT
        if receipt.is_file() and common.load_json(receipt).get("checks_passed") is False:
            failed.append(job["job_id"])
    return failed


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------

def cmd_run(args: argparse.Namespace) -> int:
    protocol = replay.load_protocol()
    state = common.code_state()
    replay.refuse_dirty(state, args)
    out = Path(args.out)
    preflight = argparse.Namespace(data_root=args.p2_02_out, out=args.out, frozen_root=args.frozen_root, t2_dest=None)
    frozen_head = replay.preflight(protocol, preflight)
    jobs = build_jobs(protocol, args, state["commit"])
    pending = released_states(jobs)
    if pending:
        counts = {state_name: len(paths) for state_name, paths in pending.items()}
        first = next(iter(pending.values()))[0]
        raise common.EntryRefusal(f"released P2-02 jobs are not done: {counts} (first: {first})")
    per_worker = float(protocol["workers"]["per_worker_gib"])
    sizing = replay.worker_count(common.resources(), per_worker_gib=per_worker, protocol=protocol, jobs=len(jobs))
    run_log: dict[str, Any] = {"step": "P2-02f run", "code": state, "frozen_code": frozen_head,
                               "started_utc": common.utc_now(), "episodes_requested": list(getattr(args, "episode", None) or []),
                               "jobs": len(jobs), "frames": sum(j["frames"] for j in jobs),
                               "sizing": sizing,
                               "per_worker_basis": "P2-02 per-worker GiB; a job holds three history logs and one frame "
                                                   "at a time (each receipt records its peak RSS)"}
    replay.JOB_SCRIPT = JOB_SCRIPT  # the P2-02 pool, with the pieces job in place of p2_02_job.py
    pool = replay.run_pool(jobs, workers=sizing["workers"], retry_failed=args.retry_failed,
                           min_free_gib=args.min_free_gib, out=out)
    states = {j["job_id"]: replay.job_state(Path(j["out"])) for j in jobs}
    failed_checks = check_failures(jobs)
    run_log.update({"pool": pool, "finished_utc": common.utc_now(), "complete": all(v == "done" for v in states.values()),
                    "states": {name: sum(1 for v in states.values() if v == name) for name in sorted(set(states.values()))},
                    "check_failures": failed_checks})
    common.write_json(out / "run.json", run_log)
    say(f"complete: {run_log['complete']} {run_log['states']}; mechanism-check failures {len(failed_checks)}")
    if failed_checks:
        say("a job failed a mechanism check (labels, reproduction or fold pairs): stop and report")
        return 3
    return 0 if run_log["complete"] else 1


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def shares(counts: dict[str, int], *, prefix_fields: int) -> dict[str, dict[str, Any]]:
    """``scope:relation:value`` counts -> per ``scope:relation`` the counts by value and the share of ``True``."""

    out: dict[str, dict[str, Any]] = {}
    for name, count in counts.items():
        parts = name.split(":")
        head, value = ":".join(parts[:prefix_fields]), ":".join(parts[prefix_fields:])
        out.setdefault(head, {"counts": {}})["counts"][value] = count
    for block in out.values():
        total = sum(block["counts"].values())
        block["total"] = total
        block["share_true"] = round(block["counts"].get("True", 0) / total, 4) if total else None
    return dict(sorted(out.items()))


def cmd_report(args: argparse.Namespace) -> int:
    protocol = replay.load_protocol()
    out = Path(args.out)
    common.refuse_paths([out], reader=READER)
    jobs = build_jobs(protocol, argparse.Namespace(out=args.out, p2_02_out=args.p2_02_out, frozen_root=None), None)
    missing = [j["job_id"] for j in jobs if replay.job_state(Path(j["out"])) != "done"]
    if missing:
        raise common.EntryRefusal(f"{len(missing)} P2-02f jobs are not done (first: {missing[0]}); run `run` first")
    frames_total: dict[str, Any] = {}
    runs_total: dict[str, dict[str, Any]] = {v: {} for v in VARIANTS}
    frame_checks: dict[str, Any] = {}
    commits, released_commits, rows, failed = set(), set(), [], []
    for job in jobs:
        receipt = common.load_json(Path(job["out"]) / replay.RECEIPT)
        summary = common.load_json(Path(job["out"]) / p2_02f_job.SUMMARY_FILE)
        commits.add(str(receipt["code_commit"]))
        released_commits |= {str(r["code_commit"]) for r in summary["released"].values()}
        if not summary["checks_passed"]:
            failed.append(job["job_id"])
        frames_total = pieces.add_counts(frames_total, summary["frame_summary"])
        frame_checks = pieces.add_counts(frame_checks, summary["frame_checks"])
        for variant in VARIANTS:
            runs_total[variant] = pieces.add_counts(runs_total[variant], summary["runs"][variant])
        frame = summary["frame_summary"]
        rows.append({"episode_id": job["episode_id"], "seed": job["seed"], "frames": summary["frames"],
                     "fragments": frame["fragments"]["fragments"], "groups": frame["groups"],
                     "groups_by_scope_relation": frame["groups_by_scope_relation"],
                     "floor_frames": frame["floor"]["frames_with_floor"], "floor_fragments": frame["floor"]["fragments"],
                     "folds": {v: summary["runs"][v]["folds"] for v in VARIANTS},
                     "peak_rss_mib": receipt.get("peak_rss_mib"), "wall_seconds": receipt.get("wall_seconds")})
    if len(commits) != 1:
        raise common.EntryRefusal(f"P2-02f jobs come from {len(commits)} commits: {sorted(commits)}")
    if len(released_commits) != 1:
        raise common.EntryRefusal(f"the released P2-02 jobs come from {len(released_commits)} commits: {sorted(released_commits)}")
    runs = {}
    for variant, total in runs_total.items():
        runs[variant] = {**total, "winner_is_keeper_share": shares(total.get("winner_is_keeper", {}), prefix_fields=2),
                         "winner_is_largest_share": shares(total.get("winner_is_largest", {}), prefix_fields=2)}
    mechanism = {"jobs": len(jobs), "jobs_failing_checks": len(failed), "frame_checks": frame_checks,
                 "passed": not failed and not any(frame_checks.get(name, 0) for name in p2_02f_job.FRAME_CHECKS)}
    report = {
        "schema_version": pieces.SCHEMA_VERSION, "step": "P2-02f",
        "decision_record": "PLAN Section 10 row P2-02f (approved 2026-12-06); D-225-P Q5 reading",
        "code": common.code_state(), "job_commit": sorted(commits)[0], "p2_02_run_commit": sorted(released_commits)[0],
        "frozen_commit": protocol["frozen"]["commit"], "written_utc": common.utc_now(),
        "reading": f"validation/{FRONT_END}", "seed": 7, "variants": list(VARIANTS),
        "nested_min_containment": pieces.NESTED_MIN_CONTAINMENT, "episodes": len(jobs),
        "frames": sum(r["frames"] for r in rows), "front_end": frames_total, "runs": runs, "mechanism": mechanism,
        "episode_rows": rows,
        "notes": READING_NOTES,
        "status": {"implemented": True, "descriptive": True,
                   "verified_by": "unit tests on synthetic fixtures; per job: labels recomputed from the private frames "
                                  "equal the history labels, the replayed P2-02 analysis equals the released one, "
                                  "object-scope piece folds equal P2-02's part_whole_double_folds"},
    }
    common.write_json(args.export, report)
    say(f"wrote {args.export}; mechanism passed {mechanism['passed']}; {report['episodes']} episodes, "
        f"{report['frames']} frames, {frames_total.get('groups', 0)} piece groups {frames_total.get('groups_by_scope_relation')}")
    for variant in VARIANTS:
        say(f"{variant}: folds {runs[variant].get('folds')}")
    return 0 if mechanism["passed"] else 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="one pieces job per episode of the SAM 2.1 seed-7 reading")
    p.add_argument("--p2-02-out", required=True, help="the P2-02 output root (its jobs/ directory)")
    p.add_argument("--out", required=True, help="P2-02f output root (outside Git)")
    p.add_argument("--frozen-root", required=True, help="the clean dea8c20 worktree P2-02 used")
    p.add_argument("--episode", action="append",
                   help="run only this episode (repeatable); the first run is procthor10k-0.1.2-train-00269 alone")
    p.add_argument("--retry-failed", action="store_true", help="set failed job directories aside and run them again")
    p.add_argument("--min-free-gib", type=float, default=20.0, help="stop starting jobs below this free disk")
    p.add_argument("--allow-dirty", action="store_true")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("report", help="sum and export")
    p.add_argument("--p2-02-out", required=True)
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
