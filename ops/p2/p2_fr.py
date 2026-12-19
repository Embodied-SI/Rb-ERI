#!/usr/bin/env python3
"""F-R (far-retracted acceptance): the closed-loop runs and the report of the diagnostic arm, on the 72 SAM 2.1
houses of P2-dev and P2-dev2 whose released observe run carries a ruling 102-0 event (memory seed 7).

Registered in ``docs/reviews/2026-12-19_p2_sam2_fr_registration.md`` (user ruling of 2026-12-19).  Nothing here
trains, tunes or reads the validation or test sets.  The memory, its heads and its evaluator are the frozen
``dea8c20`` code; the control is the released P2-03b observe job of each house (``p2_02i`` for P2-dev, ``p2_03c_2``
for P2-dev2).  The arm ``F-R`` adds 2.0 to the frozen association logit of rows whose record is retracted and farther
than 3.0 m (``identity_revision.p2_fr_bonus``); it is a hand-set diagnostic value, not a learned cost.

Steps, in order:

  run --trial    the two trial houses: ``control`` (the released memory replayed through this entry point), ``F-R0``
                 (the hook with a bonus of 0.0) and ``F-R``.  A control or F-R0 job fails when its final memory differs
                 from the released one.
  report --trial the mechanism checks on the trial houses, the counts, time and memory.  Stops for a report.
  run            ``F-R`` on the other 70 houses (the trial's two are kept).  Refuses until the four control and F-R0
                 jobs of the trial are done; ``control`` and ``F-R0`` are accepted only with ``--trial``.
  report         the mechanism checks; when they pass, the event table, the per-house comparisons, the bind classes
                 and the registered reading (``p2_fr_report``).  Writes one export.

Output layout under ``--out`` (outside Git)::

  jobs/<arm>/<episode>/s7/run/     p2_job.json, history.json.gz, audit/, fr_bonus.json (F-R, F-R0), receipt.json
  log_run_<arms>[_trial].json      one per run step: code, workers and their basis, job states

Examples (westc; ``--workers`` is the slot granted on the shared host)::

  python -X utf8 ops/p2/p2_fr.py run --trial --arm control --arm F-R0 --arm F-R \\
      --p2-03b-out /root/autodl-tmp/p2_runs/p2-03b --out /root/autodl-tmp/p2-sam2-fr \\
      --frozen-root /root/p2-frozen-dea8c20 --workers 6
  python -X utf8 ops/p2/p2_fr.py report --trial --p2-03b-out ... --out ... \\
      --export /root/autodl-tmp/p2-exports/p2_fr_sam2_trial_<commit>.json
  python -X utf8 ops/p2/p2_fr.py run --arm F-R <same roots> --workers 8
  python -X utf8 ops/p2/p2_fr.py report --p2-03b-out ... --out ... \\
      --export /root/autodl-tmp/p2-exports/p2_fr_sam2_<commit>.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402
import p2_02_replay as replay  # noqa: E402
import p2_gr  # noqa: E402

from identity_revision import p2_fr_bonus as bonus  # noqa: E402
from identity_revision import p2_fr_report as report  # noqa: E402

SCHEMA_VERSION = "p2-fr-v1"
SETS = tuple(report.HOUSES_BY_SET)  # p2_dev, p2_dev2
CONTROL = "control"  # the replay of the released memory through this entry point
ARMS = (CONTROL, report.NEUTRAL, report.ARM)
PINNED = (CONTROL, report.NEUTRAL)  # arms that must end in the released final memory; trial houses only
PHASE = "p2_fr"
JOB = HERE.parent / "p2_fr_job.py"
BONUS_FILE = "fr_bonus.json"
REGISTRATION = "docs/reviews/2026-12-19_p2_sam2_fr_registration.md"


def say(text: str) -> None:
    print(f"[p2-fr {time.strftime('%H:%M:%S')}] {text}", flush=True)


# --------------------------------------------------------------------------
# job lists
# --------------------------------------------------------------------------

def event_houses(args: argparse.Namespace, commit: str | None) -> list[dict[str, Any]]:
    """One base job per house of P2-dev and P2-dev2 whose released observe run carries a 102-0 event.

    Each is ``p2_gr.base_jobs``' job of the house with ``events``, the count in the released ``p2_job.json``.  The
    list must be the registered one: 37 and 35 houses, 158 events.
    """

    out = []
    for name in SETS:
        listing = argparse.Namespace(**{**vars(args), "set": name, "episode": None})
        for base in p2_gr.base_jobs(listing, commit):
            released = Path(base["released"]["frozen"])
            state = replay.job_state(released)
            if state != "done":
                raise common.EntryRefusal(f"the released observe job {released} is {state}, not done")
            events = int(common.load_json(released / replay.JOB_FILE)["analysis"]["continuity"]["events"])
            if events:
                out.append({**base, "set": name, "events": events})
    per_set = {name: sum(1 for job in out if job["set"] == name) for name in SETS}
    events = sum(int(job["events"]) for job in out)
    if per_set != report.HOUSES_BY_SET or events != report.EVENTS:
        raise common.EntryRefusal(f"the released runs carry events in {per_set} houses ({events} events), not the "
                                  f"registered {report.HOUSES_BY_SET} ({report.EVENTS} events)")
    return out


def selected(houses: list[dict[str, Any]], *, trial: bool) -> list[dict[str, Any]]:
    """The trial houses when ``trial``, every house otherwise."""

    if not trial:
        return houses
    mine = [job for job in houses if job["episode_id"] in report.TRIAL_HOUSES]
    if sorted(job["episode_id"] for job in mine) != sorted(report.TRIAL_HOUSES):
        raise common.EntryRefusal(f"the trial houses {list(report.TRIAL_HOUSES)} are not all among the event houses")
    return mine


def run_spec(base: dict[str, Any], observe: dict[str, Any], *, arm: str, out: Path, commit: str | None) -> dict[str, Any]:
    """The run spec of one house and arm: the released observe spec replayed on its own cache (``p2_gr.replay_spec``).

    ``control`` and ``F-R0`` name the released job as their reference; ``F-R0`` and ``F-R`` carry the bonus block.
    """

    episode, seed = base["episode_id"], int(base["seed"])
    target = p2_gr.job_dir(out, arm, episode, seed, "run")
    released = Path(base["released"]["frozen"])
    spec = p2_gr.replay_spec(observe, arm=arm, cache_root=None, out=target, commit=commit,
                             reference=released / replay.JOB_FILE if arm in PINNED else None)
    spec.pop("gr_arm")
    spec.update({"job_id": f"{PHASE}/{observe['front_end']}/{base['set']}/{episode}/s{seed}/{arm}", "phase": PHASE,
                 "fr_arm": arm, "set": base["set"], "frames": int(base["frames"]), "events": int(base["events"])})
    if arm != CONTROL:
        spec["fr_bonus"] = {"arm": arm, **bonus.ARMS[arm]}
    return spec


def jobs_of(houses: list[dict[str, Any]], *, out: Path, commit: str | None, arm: str) -> list[dict[str, Any]]:
    """The run jobs of ``arm`` on ``houses`` (base jobs of ``event_houses``)."""

    return [run_spec(base, common.load_json(Path(base["released"]["frozen"]) / "job_spec.json"), arm=arm, out=out,
                     commit=commit) for base in houses]


def arms_of(args: argparse.Namespace) -> list[str]:
    arms = list(dict.fromkeys(args.arm))
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown:
        raise common.EntryRefusal(f"unknown arms {unknown}; registered: {list(ARMS)}")
    if not args.trial:
        pinned = [arm for arm in arms if arm in PINNED]
        if pinned:
            raise common.EntryRefusal(f"{pinned} run only on the trial houses (--trial)")
    return arms


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------

def cmd_run(args: argparse.Namespace) -> int:
    protocol = replay.load_protocol()  # P2-02's worker rule and frozen worktree
    state = common.code_state()
    replay.refuse_dirty(state, args)
    arms = arms_of(args)
    out = Path(args.out)
    # the frozen worktree and the read boundary are checked before any released file is opened
    frozen_head = replay.preflight(protocol, argparse.Namespace(data_root=args.p2_03b_out, out=args.out,
                                                                frozen_root=args.frozen_root, t2_dest=None))
    every = event_houses(args, state["commit"])
    if not args.trial:  # the full run needs the trial's pinned jobs
        trial = selected(every, trial=True)
        waiting = {arm: p2_gr.not_done(jobs_of(trial, out=out, commit=state["commit"], arm=arm)) for arm in PINNED}
        if any(waiting.values()):
            raise common.EntryRefusal(f"the trial is not done: {waiting}")
    houses = selected(every, trial=bool(args.trial))
    jobs = [job for arm in arms for job in jobs_of(houses, out=out, commit=state["commit"], arm=arm)]
    sizing = replay.worker_count(common.resources(), per_worker_gib=float(args.per_worker_gib), protocol=protocol,
                                 jobs=len(jobs))
    workers = max(1, min(int(sizing["workers"]), int(args.workers)))
    log: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "step": "F-R run", "trial": bool(args.trial), "arms": arms, "code": state,
        "frozen_code": frozen_head, "registration": REGISTRATION, "settings": {arm: bonus.ARMS.get(arm) for arm in arms},
        "started_utc": common.utc_now(), "jobs": len(jobs), "frames": sum(int(j["frames"]) for j in jobs),
        "sizing": sizing, "workers_cap": int(args.workers), "workers": workers,
        "per_worker_basis": "--per-worker-gib; a job holds one frame, the heads and its rows (each receipt records its "
                            "peak RSS); --workers is the slot granted on the shared host",
        "order": "largest episode first, then episode ID; one process per job, one thread per process"}
    replay.JOB_SCRIPT = JOB  # the P2-02 pool with this entry point's job script
    pool = replay.run_pool(jobs, workers=workers, retry_failed=args.retry_failed, min_free_gib=args.min_free_gib, out=out)
    states = {j["job_id"]: replay.job_state(Path(j["out"])) for j in jobs}
    log.update({"pool": pool, "finished_utc": common.utc_now(), "complete": all(v == "done" for v in states.values()),
                "states": {name: sum(1 for v in states.values() if v == name) for name in sorted(set(states.values()))}})
    common.write_json(out / (f"log_run_{'_'.join(arms)}" + ("_trial" if args.trial else "") + ".json"), log)
    say(f"run complete: {log['complete']} {log['states']}")
    if not log["complete"]:
        say("a job did not succeed: stop and report (nothing is re-run without --retry-failed)")
    return 0 if log["complete"] else 1


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def _resources(slot: dict[str, Any], receipt: dict[str, Any], frames: int) -> None:
    slot["jobs"] = slot.get("jobs", 0) + 1
    slot["frames"] = slot.get("frames", 0) + int(frames)
    slot["job_hours"] = slot.get("job_hours", 0.0) + float(receipt.get("wall_seconds") or 0.0) / 3600.0
    slot["peak_rss_mib"] = max(slot.get("peak_rss_mib", 0.0), float(receipt.get("peak_rss_mib") or 0.0))


def cmd_report(args: argparse.Namespace) -> int:
    state = common.code_state()
    out = Path(args.out)
    common.refuse_paths([args.p2_03b_out, args.out, args.export], reader="p2_fr")  # before any released file is opened
    every = event_houses(args, state["commit"])
    houses = selected(every, trial=bool(args.trial))
    rows: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    binds: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    per_house: dict[str, dict[str, Any]] = {}
    resources: dict[str, dict[str, Any]] = {}
    for base in houses:  # the control: the released observe jobs
        job = common.load_json(Path(base["released"]["frozen"]) / replay.JOB_FILE)
        row = report.job_row(job, arm=report.CONTROL)
        rows.append(row)
        events.extend(report.event_rows(job, arm=report.CONTROL))
        per_house[base["episode_id"]] = {"set": base["set"], "frames": int(base["frames"]), "events": int(base["events"]),
                                         report.CONTROL: {"metrics": row["metrics"], "counts": row["counts"]}}
    for spec in jobs_of(houses, out=out, commit=state["commit"], arm=report.ARM):
        path = Path(spec["out"])
        if replay.job_state(path) != "done":
            continue
        _resources(resources.setdefault(report.ARM, {}), common.load_json(path / replay.RECEIPT), spec["frames"])
        job = common.load_json(path / replay.JOB_FILE)
        row = report.job_row(job, arm=report.ARM)
        rows.append(row)
        events.extend(report.event_rows(job, arm=report.ARM))
        summary = common.load_json(path / BONUS_FILE)
        classified = report.bind_classes(common.load_json_gz(path / "history.json.gz"), summary["binds"])
        binds.extend({"episode_id": spec["episode_id"], **bind} for bind in classified)
        summaries.append({name: value for name, value in summary.items() if name != "binds"})
        per_house[spec["episode_id"]][report.ARM] = {
            "metrics": row["metrics"], "counts": row["counts"],
            "bonus": {name: summary[name] for name in ("rows_raised", "frames_with_raised_rows", "binds_on_raised_rows",
                                                       "binds_below_birth")}}
    pinned: dict[str, list[dict[str, Any]]] = {arm: [] for arm in PINNED}
    for arm in PINNED:
        for spec in jobs_of(selected(every, trial=True), out=out, commit=state["commit"], arm=arm):
            path = Path(spec["out"])
            if replay.job_state(path) != "done":
                continue
            receipt = common.load_json(path / replay.RECEIPT)
            _resources(resources.setdefault(arm, {}), receipt, spec["frames"])
            run = {"episode_id": spec["episode_id"], "final_memory_identical": receipt.get("integrity_identical")}
            if arm == report.NEUTRAL:
                summary = common.load_json(path / BONUS_FILE)
                run.update({"frames": int(summary["frames"]), "frames_seen": int(summary["frames_seen"]),
                            "rows_raised": int(summary["rows_raised"])})
            pinned[arm].append(run)
    done = {row["episode_id"] for row in rows if row["arm"] == report.ARM}
    checks = report.mechanism_checks(
        houses_registered=[base["episode_id"] for base in houses], events_frozen=sum(int(b["events"]) for b in houses),
        trial=bool(args.trial), control_runs=pinned[CONTROL], neutral_runs=pinned[report.NEUTRAL], summaries=summaries,
        events=[event for event in events if event["episode_id"] in done])
    export: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "report_schema": report.SCHEMA_VERSION, "code": state, "registration": REGISTRATION,
        "generated_utc": common.utc_now(), "trial": bool(args.trial),
        "reading": "P2-dev and P2-dev2 houses with a 102-0 event, SAM 2.1, memory seed 7; development houses, the "
                   "setting was read on them; a diagnostic arm with a hand-set bonus",
        "settings": {arm: bonus.ARMS[arm] for arm in (report.ARM, report.NEUTRAL)}, "houses": len(houses),
        "frames": sum(int(base["frames"]) for base in houses), "events_frozen": sum(int(base["events"]) for base in houses),
        "runs_done": len(done), "pinned_runs": pinned, "mechanism_checks": checks, "resources": resources,
        "bonus": {name: sum(int(s[name]) for s in summaries)
                  for name in ("rows_raised", "frames_with_raised_rows", "binds_on_raised_rows", "binds_below_birth")},
        "binds": binds, "per_house": dict(sorted(per_house.items()))}
    if args.trial and resources.get(report.ARM, {}).get("frames"):
        mine = resources[report.ARM]
        left = sum(int(base["frames"]) for base in every if base["episode_id"] not in done)
        export["predicted_run"] = {"frames_left": left, "job_hours": left * mine["job_hours"] / mine["frames"],
                                   "basis": "the trial's F-R job-hours per frame"}
    if checks["passed"]:
        export["effects"] = report.evaluate(rows, events, binds, trial=bool(args.trial))
    else:
        export["effects"] = None
        export["effects_withheld"] = "a mechanism check failed; the registered reads are not evaluated (ruling 88)"
    path = common.write_json(Path(args.export), export)
    failed = [name for name, item in checks["checks"].items() if not item["passed"]]
    say(f"mechanism checks passed: {checks['passed']}" + (f" (failed: {failed})" if failed else ""))
    say(f"rows raised {export['bonus']['rows_raised']}, binds on raised rows {export['bonus']['binds_on_raised_rows']} "
        f"({export['bonus']['binds_below_birth']} below the birth logit)")
    if export["effects"] is not None:
        table, tally = export["effects"]["events"], export["effects"]["binds"]
        say(f"events {table['events']}: kept {table['kept']}, gained {len(table['gained'])}, lost {len(table['lost'])}; "
            f"open-loop events kept {table['open_loop']['gained_events_kept']} of {len(table['open_loop']['gained_events'])}")
        say(f"binds by class {tally['by_class']}")
        found = export["effects"]["reading"]
        if found is not None:
            say(f"node F1 {found['node_f1']['mean']:+.4f}, IDF1 {found['idf1']['mean']:+.4f}; reading: {found['reading']}")
    say(f"export {path} sha256 {common.file_sha256(path)}")
    return 0 if checks["passed"] else 3


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="the closed-loop runs")
    p.add_argument("--arm", action="append", required=True,
                   help="F-R (repeatable); control and F-R0 only with --trial")
    p.add_argument("--trial", action="store_true", help="only the two trial houses")
    p.add_argument("--p2-03b-out", required=True,
                   help="the P2-03b output root (its jobs/p2_02i/sam2/p2_dev/ and jobs/p2_03c_2/sam2/p2_dev2/)")
    p.add_argument("--out", required=True, help="F-R output root (outside Git)")
    p.add_argument("--frozen-root", required=True, help="the clean dea8c20 worktree P2-03b used")
    p.add_argument("--workers", type=int, required=True, help="the cap on the pool (the granted slot)")
    p.add_argument("--per-worker-gib", type=float, default=2.5, help="memory per job for the memory cap")
    p.add_argument("--retry-failed", action="store_true", help="set failed job directories aside and run them again")
    p.add_argument("--min-free-gib", type=float, default=30.0, help="stop starting jobs below this free disk")
    p.add_argument("--allow-dirty", action="store_true")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("report", help="mechanism checks, reads, the reading, export")
    p.add_argument("--trial", action="store_true", help="the trial report: checks and counts on the two trial houses")
    p.add_argument("--p2-03b-out", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frozen-root", default=None)
    p.add_argument("--min-free-gib", type=float, default=30.0)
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
