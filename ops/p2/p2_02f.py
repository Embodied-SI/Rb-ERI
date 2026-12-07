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

P2-dev reading (task of 2026-12-07, option (c): check the validation finding on P2-dev before choosing between
keeping P2-03b's merge candidate and adding a merge symptom).  SAM 2.1, seed 7, frozen memory only: the input is the
P2-03b ``p2-02i --front-end sam2`` observe jobs of the 58 usable P2-dev episodes
(``<p2-03b out>/jobs/p2_02i/sam2/p2_dev/<episode>/s7/observe``).  Nothing of validation, ``test/*`` or ``s3-05-run``
is read; the job refuses any path naming the validation set.

  dev-run     one job per P2-dev episode (58), as ``run`` (pool, resume, --episode, exit codes); every observe job it
              reads must be done.  Writes ``run_p2_dev.json``.
  dev-report  the same front-end and frozen-run tables as ``report``, plus the co-visible duplicate record pairs
              (``p2_02f_covisible``) summed and per house (episode), and the approved house rule (``HOUSE_RULE``),
              write --export (results/p2_02f_p2_dev_<commit7>.json).  Exit 0 only when every job is done and every
              check passed.

Readers refuse any path containing ``/test/`` or ``s3-05-run`` and any path a test-root marker covers (P2-02's rule).

There is no trial subcommand (review of 2026-12-07, item 12).  The first run is the largest episode alone, to read the
peak memory from its receipt (``peak_rss_mib``) before the pool is sized by P2-02's 2.5 GiB per worker:

  python -X utf8 ops/p2/p2_02f.py run --p2-02-out /root/autodl-tmp/p2-02-out --out /root/autodl-tmp/p2-02f-out \
      --frozen-root /root/p2-frozen-dea8c20 --episode procthor10k-0.1.2-train-00269

The P2-dev reading's first run is its largest episode alone (train-09801, 3299 frames), for the same reason:

  python -X utf8 ops/p2/p2_02f.py dev-run --p2-03b-out /root/autodl-tmp/p2_runs/p2-03b --out /root/autodl-tmp/p2-02f-out \
      --frozen-root /root/p2-frozen-dea8c20 --episode procthor10k-0.1.2-train-09801

Example (server; paths resolved there, not guessed):

  python -X utf8 ops/p2/p2_02f.py run --p2-02-out /root/autodl-tmp/p2-02-out --out /root/autodl-tmp/p2-02f-out \
      --frozen-root /root/p2-frozen-dea8c20
  python -X utf8 ops/p2/p2_02f.py report --p2-02-out /root/autodl-tmp/p2-02-out --out /root/autodl-tmp/p2-02f-out \
      --export results/p2_02f_<commit7>.json
  python -X utf8 ops/p2/p2_02f.py dev-run --p2-03b-out /root/autodl-tmp/p2_runs/p2-03b --out /root/autodl-tmp/p2-02f-out \
      --frozen-root /root/p2-frozen-dea8c20
  python -X utf8 ops/p2/p2_02f.py dev-report --p2-03b-out /root/autodl-tmp/p2_runs/p2-03b --out /root/autodl-tmp/p2-02f-out \
      --export results/p2_02f_p2_dev_<commit7>.json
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


DEV_SET = "p2_dev"
DEV_EPISODES = 58
DEV_VARIANTS = ("frozen",)
#: Where P2-03b writes the observe job of a P2-dev episode (``p2_03b.arm_job``: jobs/<phase>/<front>/<split>/...).
DEV_PHASE, DEV_ARM = "p2_02i", "observe"
#: Readings the P2-dev report states (task of 2026-12-07; see p2_02f_covisible for the terms).
DEV_NOTES = {
    "input": "the P2-03b p2-02i observe jobs (SAM 2.1, seed 7, frozen memory, no repair); P2-dev has no O or OG run, so "
             "the run tables have the frozen variant only",
    "populations": "carrier: both records carried the pieces' label before the tick (the several_to_carriers groups); "
                   "any: both records received a piece of the label by any fragment atom (BIRTH included)",
    "cosine": "descriptor-mean cosine (projected F, as the memory holds it) at the first repair tick (tick divisible "
              "by the deduplication period, after its folds) at or after the pair's first tick; gate pass means >= 0.6, "
              "the frozen merge gate; none means the pair ended before a repair tick",
    "reborn": "reborn_could_fire: at some repair tick both records existed, one was retracted or dormant, the other "
              "was born after it was last seen, and the cosine was >= 0.6; this can only happen before the first tick",
    "never_together": "not read: it needs the records' centroids, which this reading does not replay; from the first "
                      "tick on it cannot fire",
    "houses": "one P2-dev episode is one house",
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


def selected(episodes: dict[str, int], args: argparse.Namespace, name: str) -> dict[str, int]:
    """The episodes named by --episode (all when none is); an episode outside the reading is refused."""

    wanted = list(getattr(args, "episode", None) or [])
    unknown = sorted(set(wanted) - set(episodes))
    if unknown:
        raise common.EntryRefusal(f"episodes not in the {name} reading: {unknown}")
    return {e: f for e, f in episodes.items() if not wanted or e in wanted}


def build_jobs(protocol: dict[str, Any], args: argparse.Namespace, commit: str | None) -> list[dict[str, Any]]:
    reading = reading_of(protocol)
    out = Path(args.out)
    jobs = []
    episodes = selected(replay.reading_episodes(protocol, reading), args, replay.reading_name(reading))
    for episode, frames in sorted(episodes.items()):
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


def dev_jobs(args: argparse.Namespace, commit: str | None) -> list[dict[str, Any]]:
    """One job per usable SAM 2.1 P2-dev episode, reading its P2-03b observe job (frozen variant only)."""

    import p2_03b as stage_b

    protocol = stage_b.load_protocol()
    frozen = protocol["frozen"]
    episodes = stage_b.episodes({"protocol": protocol}, FRONT_END, DEV_SET)
    if len(episodes) != DEV_EPISODES:
        raise common.EntryRefusal(f"P2-dev has {len(episodes)} usable SAM 2.1 episodes, not {DEV_EPISODES}")
    seed = stage_b.DEV_SEED
    out = Path(args.out)
    jobs = []
    for episode, frames in sorted(selected(episodes, args, f"{DEV_SET}/{FRONT_END}").items()):
        observe = Path(args.p2_03b_out) / "jobs" / DEV_PHASE / FRONT_END / DEV_SET / episode / f"s{seed}" / DEV_ARM
        jobs.append({
            "job_id": f"{DEV_SET}/{FRONT_END}/{episode}/s{seed}/pieces", "reading": DEV_SET, "set": DEV_SET,
            "front_end": FRONT_END, "episode_id": episode, "seed": int(seed), "variant": DEV_VARIANTS[0],
            "variants": list(DEV_VARIANTS), "frames": int(frames), "released": {DEV_VARIANTS[0]: str(observe)},
            "out": str(out / "jobs" / DEV_SET / FRONT_END / episode / f"s{seed}" / "pieces"),
            "frozen_root": str(Path(args.frozen_root)) if getattr(args, "frozen_root", None) else None,
            "frozen_commit": frozen["commit"], "mask_source": frozen["front_ends"][FRONT_END]["mask_source"],
            "dedup_period": int(frozen["dedup_period_ticks"]), "our_commit": commit})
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
    preflight = argparse.Namespace(data_root=args.p2_02_out, out=args.out, frozen_root=args.frozen_root, t2_dest=None)
    frozen_head = replay.preflight(protocol, preflight)
    jobs = build_jobs(protocol, args, state["commit"])
    return run_jobs(jobs, args, protocol, step="P2-02f run", log_name="run.json", released="released P2-02 jobs",
                    record={"code": state, "frozen_code": frozen_head},
                    basis="P2-02 per-worker GiB; a job holds three history logs and one frame at a time (each receipt "
                          "records its peak RSS)")


def run_jobs(jobs: list[dict[str, Any]], args: argparse.Namespace, protocol: dict[str, Any], *, step: str, log_name: str,
             released: str, record: dict[str, Any], basis: str) -> int:
    """The jobs through the P2-02 pool once every released job they read is done; the run log goes to ``log_name``."""

    out = Path(args.out)
    pending = released_states(jobs)
    if pending:
        counts = {state_name: len(paths) for state_name, paths in pending.items()}
        first = next(iter(pending.values()))[0]
        raise common.EntryRefusal(f"{released} are not done: {counts} (first: {first})")
    per_worker = float(protocol["workers"]["per_worker_gib"])
    sizing = replay.worker_count(common.resources(), per_worker_gib=per_worker, protocol=protocol, jobs=len(jobs))
    run_log: dict[str, Any] = {"step": step, **record, "started_utc": common.utc_now(),
                               "episodes_requested": list(getattr(args, "episode", None) or []),
                               "jobs": len(jobs), "frames": sum(j["frames"] for j in jobs),
                               "sizing": sizing, "per_worker_basis": basis}
    replay.JOB_SCRIPT = JOB_SCRIPT  # the P2-02 pool, with the pieces job in place of p2_02_job.py
    pool = replay.run_pool(jobs, workers=sizing["workers"], retry_failed=args.retry_failed,
                           min_free_gib=args.min_free_gib, out=out)
    states = {j["job_id"]: replay.job_state(Path(j["out"])) for j in jobs}
    failed_checks = check_failures(jobs)
    run_log.update({"pool": pool, "finished_utc": common.utc_now(), "complete": all(v == "done" for v in states.values()),
                    "states": {name: sum(1 for v in states.values() if v == name) for name in sorted(set(states.values()))},
                    "check_failures": failed_checks})
    common.write_json(out / log_name, run_log)
    say(f"complete: {run_log['complete']} {run_log['states']}; mechanism-check failures {len(failed_checks)}")
    if failed_checks:
        say("a job failed a mechanism check (labels, reproduction, fold pairs or the co-visible replay): stop and report")
        return 3
    return 0 if run_log["complete"] else 1


def cmd_dev_run(args: argparse.Namespace) -> int:
    protocol = replay.load_protocol()  # P2-02's worker rule and frozen worktree
    state = common.code_state()
    replay.refuse_dirty(state, args)
    jobs = dev_jobs(args, state["commit"])
    if jobs and jobs[0]["frozen_commit"] != protocol["frozen"]["commit"]:
        raise common.EntryRefusal(f"P2-03b's frozen commit {jobs[0]['frozen_commit']} is not P2-02's {protocol['frozen']['commit']}")
    preflight = argparse.Namespace(data_root=args.p2_03b_out, out=args.out, frozen_root=args.frozen_root, t2_dest=None)
    frozen_head = replay.preflight(protocol, preflight)
    return run_jobs(jobs, args, protocol, step="P2-02f dev-run", log_name="run_p2_dev.json",
                    released="P2-03b observe jobs", record={"code": state, "frozen_code": frozen_head},
                    basis="P2-02 per-worker GiB; a job holds one history log, one frame, the projected descriptors of "
                          "the episode and the ReID head (each receipt records its peak RSS)")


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


def sum_jobs(jobs: list[dict[str, Any]], variants: tuple[str, ...], *, first_step: str) -> dict[str, Any]:
    """The done jobs' frame and run summaries summed, the episode rows and the mechanism block; refused unless every
    job is done and the jobs, and the runs they read, each come from one commit."""

    missing = [j["job_id"] for j in jobs if replay.job_state(Path(j["out"])) != "done"]
    if missing:
        raise common.EntryRefusal(f"{len(missing)} P2-02f jobs are not done (first: {missing[0]}); run `{first_step}` first")
    frames_total: dict[str, Any] = {}
    runs_total: dict[str, dict[str, Any]] = {v: {} for v in variants}
    frame_checks: dict[str, Any] = {}
    commits, released_commits, rows, failed, summaries = set(), set(), [], [], []
    for job in jobs:
        receipt = common.load_json(Path(job["out"]) / replay.RECEIPT)
        summary = common.load_json(Path(job["out"]) / p2_02f_job.SUMMARY_FILE)
        summaries.append(summary)
        commits.add(str(receipt["code_commit"]))
        released_commits |= {str(r["code_commit"]) for r in summary["released"].values()}
        if not summary["checks_passed"]:
            failed.append(job["job_id"])
        frames_total = pieces.add_counts(frames_total, summary["frame_summary"])
        frame_checks = pieces.add_counts(frame_checks, summary["frame_checks"])
        for variant in variants:
            runs_total[variant] = pieces.add_counts(runs_total[variant], summary["runs"][variant])
        frame = summary["frame_summary"]
        rows.append({"episode_id": job["episode_id"], "seed": job["seed"], "frames": summary["frames"],
                     "fragments": frame["fragments"]["fragments"], "groups": frame["groups"],
                     "groups_by_scope_relation": frame["groups_by_scope_relation"],
                     "floor_frames": frame["floor"]["frames_with_floor"], "floor_fragments": frame["floor"]["fragments"],
                     "folds": {v: summary["runs"][v]["folds"] for v in variants},
                     "peak_rss_mib": receipt.get("peak_rss_mib"), "wall_seconds": receipt.get("wall_seconds")})
    if len(commits) != 1:
        raise common.EntryRefusal(f"P2-02f jobs come from {len(commits)} commits: {sorted(commits)}")
    if len(released_commits) != 1:
        raise common.EntryRefusal(f"the runs read come from {len(released_commits)} commits: {sorted(released_commits)}")
    runs = {}
    for variant, total in runs_total.items():
        runs[variant] = {**total, "winner_is_keeper_share": shares(total.get("winner_is_keeper", {}), prefix_fields=2),
                         "winner_is_largest_share": shares(total.get("winner_is_largest", {}), prefix_fields=2)}
    mechanism = {"jobs": len(jobs), "jobs_failing_checks": len(failed), "frame_checks": frame_checks,
                 "passed": not failed and not any(frame_checks.get(name, 0) for name in p2_02f_job.FRAME_CHECKS)}
    return {"job_commit": sorted(commits)[0], "released_commit": sorted(released_commits)[0], "front_end": frames_total,
            "runs": runs, "mechanism": mechanism, "rows": rows, "summaries": summaries}


def cmd_report(args: argparse.Namespace) -> int:
    protocol = replay.load_protocol()
    out = Path(args.out)
    common.refuse_paths([out], reader=READER)
    jobs = build_jobs(protocol, argparse.Namespace(out=args.out, p2_02_out=args.p2_02_out, frozen_root=None), None)
    total = sum_jobs(jobs, VARIANTS, first_step="run")
    frames_total, runs, mechanism, rows = total["front_end"], total["runs"], total["mechanism"], total["rows"]
    report = {
        "schema_version": pieces.SCHEMA_VERSION, "step": "P2-02f",
        "decision_record": "PLAN Section 10 row P2-02f (approved 2026-12-06); D-225-P Q5 reading",
        "code": common.code_state(), "job_commit": total["job_commit"], "p2_02_run_commit": total["released_commit"],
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


def covisible_share(counts: dict[str, int]) -> dict[str, dict[str, Any]]:
    """``population:scope:fate:gate`` counts -> per ``population:scope`` the pairs, those alive at the end and, of
    those, the ones whose cosine passes the 0.6 gate (the co-visible duplicates no merge candidate offers today)."""

    out: dict[str, dict[str, Any]] = {}
    for name, count in counts.items():
        population, scope, fate, gate = name.split(":")
        block = out.setdefault(f"{population}:{scope}", {"pairs": 0, "alive_at_end": 0, "alive_and_gate_pass": 0})
        block["pairs"] += count
        block["alive_at_end"] += count if fate == "alive_at_end" else 0
        block["alive_and_gate_pass"] += count if fate == "alive_at_end" and gate == "pass" else 0
    for block in out.values():
        block["alive_and_gate_pass_share"] = round(block["alive_and_gate_pass"] / block["pairs"], 4) if block["pairs"] else None
    return dict(sorted(out.items()))


#: The reading rule the user approved on 2026-12-07 with the P2-dev readings (item 6), fixed before the run: it says
#: whether option (b), a merge symptom for co-visible duplicates, is worth designing; the choice stays the user's.
HOUSE_RULE = ("option (b) is worth designing if carrier object pairs that are alive at the end of the run with a "
              "descriptor-mean cosine >= 0.6 at their first repair tick occur in a majority of the P2-dev houses "
              "(more than half of the episodes read)")
HOUSE_RULE_POPULATION = "carrier:object"


def house_rule(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """``HOUSE_RULE`` over the episode rows of ``dev-report``: houses with at least one such pair, and whether that is
    more than half of the houses."""

    with_pairs = sorted(r["episode_id"] for r in rows
                        if (r["covisible"]["fate_gate"].get(HOUSE_RULE_POPULATION) or {}).get("alive_and_gate_pass", 0) > 0)
    return {"rule": HOUSE_RULE, "population": HOUSE_RULE_POPULATION, "houses": len(rows),
            "houses_with_pairs": len(with_pairs), "rule_met": len(with_pairs) * 2 > len(rows),
            "episodes_with_pairs": with_pairs}


def cmd_dev_report(args: argparse.Namespace) -> int:
    from identity_revision import p2_02f_covisible as cov

    out = Path(args.out)
    common.refuse_paths([out], reader=READER)
    jobs = dev_jobs(argparse.Namespace(out=args.out, p2_03b_out=args.p2_03b_out, frozen_root=None), None)
    total = sum_jobs(jobs, DEV_VARIANTS, first_step="dev-run")
    covisible: dict[str, Any] = {}
    failed_replays = []
    for job, summary, row in zip(jobs, total["summaries"], total["rows"]):
        covisible = pieces.add_counts(covisible, summary["covisible"])
        failed_replays += [] if summary["covisible_passed"] else [job["job_id"]]
        block = summary["covisible"]
        row["covisible"] = {"pairs": block["pairs"], "reborn_could_fire": block["reborn_could_fire"],
                            "fate_gate": covisible_share(block["pairs_by_fate_gate"])}
    covisible["fate_gate_share"] = covisible_share(covisible.get("pairs_by_fate_gate", {}))
    mechanism = {**total["mechanism"], "covisible_replay_failures": len(failed_replays),
                 "covisible_checks": covisible.get("checks", {})}
    mechanism["passed"] = bool(total["mechanism"]["passed"]) and not failed_replays
    frozen = replay.load_protocol()["frozen"]
    report = {
        "schema_version": pieces.SCHEMA_VERSION, "covisible_schema": cov.SCHEMA_VERSION, "step": "P2-02f (P2-dev)",
        "decision_record": "task of 2026-12-07, option (c): the P2-02f reading on P2-dev before choosing (a) or (b) "
                           "for the P2-03b merge candidate (validation reading: LOG-326, results/p2_02f_0f5cec6.json)",
        "code": common.code_state(), "job_commit": total["job_commit"], "p2_03b_observe_commit": total["released_commit"],
        "frozen_commit": frozen["commit"], "written_utc": common.utc_now(),
        "reading": f"{DEV_SET}/{FRONT_END}", "seed": jobs[0]["seed"] if jobs else None, "variants": list(DEV_VARIANTS),
        "nested_min_containment": pieces.NESTED_MIN_CONTAINMENT, "merge_cosine_min": cov.MERGE_COSINE_MIN,
        "episodes": len(jobs), "frames": sum(r["frames"] for r in total["rows"]), "front_end": total["front_end"],
        "runs": total["runs"], "covisible": covisible, "mechanism": mechanism, "episode_rows": total["rows"],
        "house_rule": house_rule(total["rows"]),
        "checks_dropped": p2_02f_job.DEV_CHECKS_DROPPED, "notes": {**READING_NOTES, **DEV_NOTES},
        "status": {"implemented": True, "descriptive": True,
                   "verified_by": "unit tests on synthetic fixtures; per job: labels recomputed from the private frames "
                                  "equal the history labels, the replayed analysis equals the observe job's, "
                                  "object-scope piece folds equal P2-02's part_whole_double_folds, every logged dedup "
                                  "cosine is reproduced from the replayed descriptor means"},
    }
    common.write_json(args.export, report)
    say(f"wrote {args.export}; mechanism passed {mechanism['passed']}; {report['episodes']} episodes, "
        f"{report['frames']} frames; co-visible pairs {covisible.get('pairs')}")
    say(f"alive pairs past the 0.6 gate: {covisible['fate_gate_share']}")
    rule = report["house_rule"]
    say(f"house rule: {rule['houses_with_pairs']} of {rule['houses']} houses; met {rule['rule_met']}")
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
    p = sub.add_parser("dev-run", help="one pieces job per usable SAM 2.1 P2-dev episode (frozen memory)")
    p.add_argument("--p2-03b-out", required=True, help="the P2-03b output root (its jobs/p2_02i/sam2/p2_dev/)")
    p.add_argument("--out", required=True, help="P2-02f output root (outside Git)")
    p.add_argument("--frozen-root", required=True, help="the clean dea8c20 worktree P2-03b used")
    p.add_argument("--episode", action="append",
                   help="run only this episode (repeatable); the first run is procthor10k-0.1.2-train-09801 alone")
    p.add_argument("--retry-failed", action="store_true", help="set failed job directories aside and run them again")
    p.add_argument("--min-free-gib", type=float, default=20.0, help="stop starting jobs below this free disk")
    p.add_argument("--allow-dirty", action="store_true")
    p.set_defaults(func=cmd_dev_run)
    p = sub.add_parser("dev-report", help="sum and export the P2-dev reading")
    p.add_argument("--p2-03b-out", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--export", required=True)
    p.set_defaults(func=cmd_dev_report)
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
