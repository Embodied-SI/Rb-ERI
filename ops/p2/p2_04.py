#!/usr/bin/env python3
"""P2-04-0 (P2-04-P Section 8, approved 2026-12-07): inventory, truth build and decision upper bounds on P2-dev.

Readings (``configs/p2/p2_04_protocol.json``): base memory frozen, seed 7, the P2-dev episodes usable for the front end
(instance 60, SAM 2.1 58).  Instance: variant frozen.  SAM 2.1: frozen, fold and compose.  One job per (front end,
episode, variant) is ``p2_04_job.py``; the methods are ``src/identity_revision/p2_04_*.py``.

Subcommands, in order:

  run     the jobs through the P2-02 pool (``p2_02_replay.run_pool`` with this stage's job script); resume, set-aside
          and disk rules are P2-02's.  Refused unless
          - the P2-S2 freeze record ``configs/p2/p2_03b_freeze.json`` exists with status ``approved`` (P2-04-P Section
            9 item 5), and
          - the ``derived`` block of the protocol is marked approved (ruling R1 of 2026-12-07).
          Exit 0 complete, 1 incomplete (rerun resumes), 3 when a job failed a mechanism check (its outputs are kept).
          ``--episode`` (repeatable) and ``--front-end`` limit the run; a later run without them resumes.
          ``--p2-02-out`` adds the integrity check of the instance frozen jobs against the released P2-02 P2-dev jobs
          (identical final memory digest).
  report  evaluate checks 1 to 3 (``p2_04_report.checks``), sum the inventory and write --export
          (results/p2_04_inventory_<commit7>.json).  Exit 0 when every job is done and every mechanism check passed;
          the outcome of checks 1 to 3 is in the file and printed, and a failed check stops for a ruling.

Readers refuse any path containing ``/test/`` or ``s3-05-run`` and any path a test-root marker covers (P2-02's rule).

The first run is the largest episode alone on each front end, to read the peak memory and the rate from its receipts
before the pool is sized (compose holds the object-view frames beside the teacher's):

  python -X utf8 ops/p2/p2_04.py run --data-root /root/autodl-tmp --out /root/autodl-tmp/p2_runs/p2-04 \
      --frozen-root /root/p2-frozen-dea8c20 --episode <largest P2-dev episode>

Example (server; paths resolved there, not guessed):

  python -X utf8 ops/p2/p2_04.py run --data-root /root/autodl-tmp --out /root/autodl-tmp/p2_runs/p2-04 \
      --frozen-root /root/p2-frozen-dea8c20 --p2-02-out /root/autodl-tmp/p2-02-out
  python -X utf8 ops/p2/p2_04.py report --data-root /root/autodl-tmp --out /root/autodl-tmp/p2_runs/p2-04 \
      --export results/p2_04_inventory_<commit7>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)
import p2_02_replay as replay  # noqa: E402
import p2_03b_side as side_entry  # noqa: E402
import p2_04_job  # noqa: E402

from identity_revision import p2_02f_pieces as pieces  # noqa: E402  (add_counts: nested sums of counts)
from identity_revision import p2_04_compose as compose  # noqa: E402
from identity_revision import p2_04_edges as edges  # noqa: E402
from identity_revision import p2_04_inventory as inventory  # noqa: E402
from identity_revision import p2_04_report as checks_core  # noqa: E402

READER = "p2_04"
PROTOCOL_PATH = common.ROOT / "configs" / "p2" / "p2_04_protocol.json"
JOB_SCRIPT = HERE.parent / "p2_04_job.py"
SCHEMA_VERSION = "p2-04-inventory-v1"
SPLIT = "p2_dev"
#: The variant the P2-02 pool orders jobs by (it knows P2-02's variants only); the job's own is ``p4_variant``.
POOL_VARIANT = "frozen"
#: Readings the report states beside the numbers (rulings R1 and R3 to R5 of 2026-12-07 on the implementer's readings
#: of P2-04-P; recorded in the protocol's ``status.rulings``).
READING_NOTES = {
    "house": "one P2-dev episode is one house; budgets and the bootstrap count episodes",
    "budget_edges": "distinct scored truth edges that became observable (both ends in scope and at least "
                    "min_pixels in one frame, the parent before or with the child); truth and visibility do not "
                    "depend on the front end, so the budgets are read on the instance reading",
    "edge_metric": "a predicted edge is true when its ends' strict-majority instances form an observable truth edge; a "
                   "second prediction of one truth edge counts against precision; edges ending on structural or "
                   "spawned records are unscored; a correct edge whose truth is not observable yet is left out of both "
                   "denominators",
    "derived": "the control of check 3 is the derived variant with the highest mean per-house F1",
    "piece_pair": "two records with the same strict-majority in-scope instance and one common frame in which each "
                  "holds a fragment of it; compose exempts such pairs and pairs inside one composite from the frozen "
                  "deduplication, and scores the object view with the fold's field rules",
    "displaced_parent": "children of a removed, moved or added receptacle have no on truth after the window",
    "destination": "judged placements: the object was recorded again after the window, the destination has a reload "
                   "box and was not itself displaced; the recorded position is the object's pose position",
    "not_in_p2_04_0": "the pure-records column of P2-04-P Section 2 item 5 (c) is left to P2-04-1",
}


def say(text: str) -> None:
    print(f"[p2-04] {text}", flush=True)


# --------------------------------------------------------------------------
# protocol and run conditions
# --------------------------------------------------------------------------

def load_protocol() -> dict[str, Any]:
    protocol = common.load_json(PROTOCOL_PATH)
    try:
        edges.check_derived_rule(protocol["derived"])
    except ValueError as exc:
        raise common.EntryRefusal(f"{PROTOCOL_PATH.name}: {exc}") from exc
    for reading in protocol["readings"]:
        unknown = sorted(set(reading["variants"]) - set(compose.VARIANTS))
        if unknown or compose.VARIANTS[0] not in reading["variants"]:
            raise common.EntryRefusal(f"{PROTOCOL_PATH.name}: reading {reading['front_end']} has variants {reading['variants']}")
    if protocol["base"]["set"] != SPLIT or protocol["base"]["memory"] != "frozen":
        raise common.EntryRefusal(f"{PROTOCOL_PATH.name}: P2-04-0 reads the frozen memory on {SPLIT}")
    return protocol


def run_conditions(protocol: dict[str, Any]) -> dict[str, Any]:
    """P2-04-P Section 9 item 5 and the open ruling on ``derived``; raises when either is not met."""

    condition = protocol["run_condition"]
    path = common.ROOT / condition["freeze_record"]
    if not path.is_file():
        raise common.EntryRefusal(f"{condition['freeze_record']} is missing: no P2-04 run before the P2-S2 freeze record")
    freeze = common.load_json(path)
    if freeze.get("status") != condition["required_status"]:
        raise common.EntryRefusal(f"{condition['freeze_record']} has status {freeze.get('status')}, not {condition['required_status']}")
    if protocol["derived"].get("approved") is not True:
        raise common.EntryRefusal("the derived rule of the protocol is not approved: its constants need a ruling before "
                                  "any run")
    return {"freeze_record": condition["freeze_record"], "freeze_sha256": common.file_sha256(path), "derived_approved": True}


# --------------------------------------------------------------------------
# jobs
# --------------------------------------------------------------------------

def build_jobs(protocol: dict[str, Any], args: argparse.Namespace, commit: str | None) -> list[dict[str, Any]]:
    """Every registered job with its full spec (paths resolved under --data-root and --frozen-root)."""

    p02 = replay.load_protocol()
    p03b = side_entry.load_protocol()
    data = Path(args.data_root)
    frozen = p02["frozen"]
    restore = p02["inputs"]["restore"]
    roots = restore[SPLIT]
    raw_root, geometry_root = data / roots["raw"], data / roots["geometry"]
    seed = int(protocol["base"]["seed"])
    wanted = list(getattr(args, "episode", None) or [])
    fronts = list(getattr(args, "front_end", None) or [])
    known: set[str] = set()
    jobs = []
    for reading in protocol["readings"]:
        front = reading["front_end"]
        front_spec = frozen["front_ends"][front]
        episodes = side_entry.episodes_of(p03b, front, SPLIT)
        known |= set(episodes)
        if fronts and front not in fronts:
            continue
        cache_root = data / p03b["side"]["restore"]["cache"][front]["train"]
        reid = data / restore["reid"][front]
        heads = data / restore["heads"][front] / f"s{seed}" / frozen["heads_file"]
        for episode, frames in sorted(episodes.items()):
            if wanted and episode not in wanted:
                continue
            for variant in reading["variants"]:
                out = Path(args.out) / "jobs" / SPLIT / front / episode / f"s{seed}" / variant
                entries = [{"config": dict(front_spec["config"]), "output_root": str(out / "audit")}]
                argv = ["--cache-root", str(cache_root), "--episode-root", str(raw_root / episode),
                        "--geometry-root", str(geometry_root), "--episode-id", episode, "--arm", frozen["arm"],
                        "--descriptor", frozen["descriptor"], "--weights", str(reid),
                        "--mask-source", front_spec["mask_source"], "--device", "cpu", "--metrics-only",
                        "--manifest-split", "train", "--configs", json.dumps(entries), "--heads", str(heads)]
                base_job = None
                if getattr(args, "p2_02_out", None) and front == "instance" and variant == "frozen":
                    base_job = str(replay.job_dir(Path(args.p2_02_out), {"set": SPLIT, "front_end": front}, episode, seed,
                                                  "frozen") / replay.JOB_FILE)
                jobs.append({
                    "job_id": f"{SPLIT}/{front}/{episode}/s{seed}/{variant}", "reading": f"{SPLIT}/{front}/{variant}",
                    "set": SPLIT, "front_end": front, "episode_id": episode, "seed": seed, "frames": int(frames),
                    "variant": POOL_VARIANT, "p4_variant": variant,
                    "config": dict(front_spec["config"]), "config_index": int(front_spec["config_index"]),
                    "frozen_root": str(Path(args.frozen_root)) if getattr(args, "frozen_root", None) else None,
                    "frozen_commit": frozen["commit"], "node_audit": frozen["node_audit"], "arm": frozen["arm"],
                    "descriptor": frozen["descriptor"], "heads": str(heads),
                    "dedup_period": int(frozen["dedup"]["period_ticks"]), "audit_argv": argv,
                    "object_table": protocol["truth"]["object_table"], "min_pixels": int(protocol["truth"]["min_pixels"]),
                    "whole_min_share": float(protocol["inventory"]["whole_min_share"]),
                    "rug_like_names": list(protocol["inventory"]["rug_like_names"]), "derived": protocol["derived"],
                    "destination_pad_m": float(protocol["checks"]["truth_build"]["destination_pad_m"]),
                    "base_job": base_job,
                    "read_paths": [str(cache_root), str(raw_root / episode), str(geometry_root), str(reid), str(heads)],
                    "out": str(out), "our_commit": commit,
                })
    unknown = sorted(set(wanted) - known)
    if unknown:
        raise common.EntryRefusal(f"episodes not in the {SPLIT} readings: {unknown}")
    return jobs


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
    protocol = load_protocol()
    conditions = run_conditions(protocol)
    state = common.code_state()
    replay.refuse_dirty(state, args)
    p02 = replay.load_protocol()
    out = Path(args.out)
    frozen_head = replay.preflight(p02, argparse.Namespace(data_root=args.data_root, out=args.out,
                                                           frozen_root=args.frozen_root, t2_dest=None))
    common.refuse_paths([args.p2_02_out], reader=READER)
    jobs = build_jobs(protocol, args, state["commit"])
    for job in jobs:
        common.refuse_paths(job["read_paths"], reader=READER)
    absent = [job["base_job"] for job in jobs if job["base_job"] and not Path(job["base_job"]).is_file()]
    if absent:
        raise common.EntryRefusal(f"{len(absent)} released P2-02 jobs are missing under --p2-02-out (first: {absent[0]})")
    per_worker = float(args.per_worker_gib or p02["workers"]["per_worker_gib"])
    sizing = replay.worker_count(common.resources(), per_worker_gib=per_worker, protocol=p02, jobs=len(jobs))
    run_log: dict[str, Any] = {
        "step": "P2-04-0 run", "code": state, "frozen_code": frozen_head, "started_utc": common.utc_now(),
        "conditions": conditions, "protocol_sha256": common.file_sha256(PROTOCOL_PATH),
        "episodes_requested": list(args.episode or []), "front_ends_requested": list(args.front_end or []),
        "jobs": len(jobs), "frames": sum(j["frames"] for j in jobs),
        "jobs_by_reading": {name: sum(1 for j in jobs if j["reading"] == name) for name in sorted({j["reading"] for j in jobs})},
        "sizing": sizing,
        "per_worker_basis": "--per-worker-gib when given (the peak RSS of the largest episode's receipts), else the "
                            "P2-02 per-worker GiB"}
    replay.JOB_SCRIPT = JOB_SCRIPT  # the P2-02 pool, with the P2-04 job in place of p2_02_job.py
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
        say("a job failed a mechanism check (ledger, ahead labels, object-view scorer or base digest): stop and report")
        return 3
    return 0 if run_log["complete"] else 1


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def _mean(values: list[float | None]) -> float | None:
    kept = [float(v) for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def inventory_block(rows: list[dict[str, Any]], protocol: dict[str, Any]) -> dict[str, Any]:
    """The sums of P2-04-P Section 8 row P2-04-0 over the frozen rows of each front end."""

    out: dict[str, Any] = {}
    for reading in protocol["readings"]:
        front = reading["front_end"]
        frozen = [row for row in rows if row["front_end"] == front and row["variant"] == compose.VARIANTS[0]]
        truth: dict[str, Any] = {}
        clock: dict[str, Any] = {}
        counts: dict[str, Any] = {}
        types: dict[str, int] = {}
        rug: dict[str, int] = {}
        structural: dict[str, dict[str, Any]] = {}
        houses_with_rug = 0
        for row in frozen:
            truth = pieces.add_counts(truth, {"on": row["truth"]["on"], "part_of": row["truth"]["part_of"]})
            clock = pieces.add_counts(clock, row["truth"]["clock"])
            counts = pieces.add_counts(counts, {name: row["inventory"][name] for name in ("pieces", "whole_coverage")})
            types = pieces.add_counts(types, row["truth"]["types"])
            rug = pieces.add_counts(rug, row["truth"]["rug_like_types"])
            houses_with_rug += int(bool(row["truth"]["rug_like_types"]))
            structural = inventory.add_structural(structural, row["inventory"]["structural_records"])
        whole = counts.get("whole_coverage", {})
        out[front] = {
            "episodes": len(frozen), "frames": sum(int(row["frames"]) for row in frozen),
            "truth_tables": truth, "observable": clock, "pieces": counts.get("pieces", {}),
            "whole_coverage": {**whole, "min_share": float(protocol["inventory"]["whole_min_share"]),
                               "instance_share_with_whole": (whole["instances_with_whole"] / whole["instances"]
                                                             if whole.get("instances") else None)},
            "structural_records": dict(sorted(structural.items())),
            "object_types": dict(sorted(types.items())),
            "rug_like_types": {"names": list(protocol["inventory"]["rug_like_names"]), "objects_by_type": dict(sorted(rug.items())),
                               "houses_with_any": houses_with_rug},
        }
    return out


def oracle_block(rows: list[dict[str, Any]], protocol: dict[str, Any]) -> dict[str, Any]:
    """Per front end and variant: the mean per-house object-view metrics and the summed oracle counters."""

    out: dict[str, Any] = {}
    for reading in protocol["readings"]:
        front = reading["front_end"]
        for variant in reading["variants"]:
            mine = [row for row in rows if row["front_end"] == front and row["variant"] == variant]
            counters: dict[str, Any] = {}
            if variant != compose.VARIANTS[0]:  # the row's ``fold`` or ``compose`` block
                for row in mine:
                    counters = pieces.add_counts(counters, row[variant])
            node_view = [row["object_view"]["node_view"] for row in mine if row["object_view"]["node_view"]]
            out[f"{front}:{variant}"] = {
                "houses": len(mine), "mean_house_idf1": _mean([row["object_view"]["idf1"] for row in mine]),
                "mean_house_node_f1": _mean([row["object_view"]["node_f1"] for row in mine]),
                "node_view": None if not node_view else {"mean_house_idf1": _mean([v["idf1"] for v in node_view]),
                                                         "mean_house_node_f1": _mean([v["node_f1"] for v in node_view])},
                "counters": counters or None}
    return out


def mechanism_block(jobs: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    failing = sorted(row["job_id"] for row in rows if not row["mechanism"]["passed"])
    ahead = [row["mechanism"]["ahead_labels"] for row in rows if row["mechanism"]["ahead_labels"]]
    scorer = [row["mechanism"]["object_scorer"] for row in rows if row["mechanism"]["object_scorer"]]
    base = [row["mechanism"]["base_digest"] for row in rows if row["mechanism"]["base_digest"]]
    return {"jobs": len(jobs), "jobs_failing_checks": failing,
            "ledger_matches_memory": sum(1 for row in rows if row["mechanism"]["ledger_matches_memory"]),
            "ahead_labels": {"jobs": len(ahead), "given": sum(int(a["given"]) for a in ahead),
                             "differing": sum(int(a["differing"]) for a in ahead)},
            "object_scorer": {"jobs": len(scorer), "frames": sum(int(s["frames"]) for s in scorer),
                              "differing": sum(int(s["differing"]) for s in scorer)},
            "base_digest": {"jobs": len(base), "identical": sum(1 for b in base if b["identical"])},
            "passed": not failing}


def cmd_report(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    out = Path(args.out)
    common.refuse_paths([out], reader=READER)
    jobs = build_jobs(protocol, argparse.Namespace(data_root=args.data_root, out=args.out, frozen_root=None), None)
    missing = [j["job_id"] for j in jobs if replay.job_state(Path(j["out"])) != "done"]
    if missing:
        raise common.EntryRefusal(f"{len(missing)} P2-04-0 jobs are not done (first: {missing[0]}); run `run` first")
    rows, episode_rows, commits = [], [], set()
    for job in jobs:
        receipt = common.load_json(Path(job["out"]) / replay.RECEIPT)
        row = common.load_json(Path(job["out"]) / p2_04_job.ROW_FILE)
        commits.add(str(receipt["code_commit"]))
        rows.append(row)
        episode_rows.append({
            "episode_id": row["episode_id"], "front_end": row["front_end"], "variant": row["variant"],
            "frames": row["frames"], "truth_digest": row["truth"]["digest"],
            "on_observable_edges": row["truth"]["clock"]["on"]["observable_edges"],
            "part_of_observable_edges": row["truth"]["clock"]["part_of"]["observable_edges"],
            "instances_with_piece_records": row["inventory"]["pieces"]["instances_with_piece_records"],
            "idf1": row["object_view"]["idf1"], "node_f1": row["object_view"]["node_f1"],
            "final_memory_digest": row["first_paper"]["final_memory_digest"],
            "peak_rss_mib": receipt.get("peak_rss_mib"), "wall_seconds": receipt.get("wall_seconds")})
    if len(commits) != 1:
        raise common.EntryRefusal(f"P2-04-0 jobs come from {len(commits)} commits: {sorted(commits)}")
    verdicts = checks_core.checks(rows, protocol)
    mechanism = mechanism_block(jobs, rows)
    p02 = replay.load_protocol()
    report = {
        "schema_version": SCHEMA_VERSION, "step": "P2-04-0", "decision_record": protocol["decision"],
        "code": common.code_state(), "job_commit": sorted(commits)[0], "frozen_commit": p02["frozen"]["commit"],
        "protocol": PROTOCOL_PATH.relative_to(common.ROOT).as_posix(), "protocol_sha256": common.file_sha256(PROTOCOL_PATH),
        "written_utc": common.utc_now(), "set": SPLIT, "seed": int(protocol["base"]["seed"]), "memory": "frozen",
        "readings": protocol["readings"], "jobs": len(jobs),
        "checks": verdicts, "inventory": inventory_block(rows, protocol), "oracles": oracle_block(rows, protocol),
        "mechanism": mechanism, "episode_rows": episode_rows, "notes": READING_NOTES,
        "status": {"implemented": True, "run": True,
                   "verified_by": "unit tests on stand-ins; per job: truth tables rebuilt twice, the ledger equal to the "
                                  "final memory, ahead labels equal to the teacher's, the object-view scorer equal to "
                                  "the frozen teacher on frames without a composite",
                   "bounded_by": "oracle bounds on P2-dev with private labels, seed 7; no trained arm, no validation "
                                 "episode; a development reading that decides whether a track proceeds, not a result"},
    }
    common.write_json(args.export, report)
    one, two, three = verdicts["check_1_truth_build"], verdicts["check_2_budget"], verdicts["check_3_upper_bound"]
    say(f"wrote {args.export}; mechanism passed {mechanism['passed']}; {len(jobs)} jobs")
    say(f"check 1: on has truth {one['on_has_truth']} (destination share {one['destination']['share']}), "
        f"part_of has truth {one['part_of_has_truth']} (base share {one['part_bases']['share']})")
    say("check 2: " + ", ".join(f"{name} {two[name]['count']} in {two[name]['houses_with_any']} houses "
                                f"({'met' if two[name]['passed'] else 'below'})"
                                for name in ("on_edges", "on_changes", "part_of_edges", "pieces")))
    for name, bound in three["edges"].items():
        mean = None if bound["bound"] is None else bound["bound"]["mean_advantage"]
        say(f"check 3 edges {name}: O-E minus {bound['strongest_derived']} {mean} -> {'passed' if bound['passed'] else 'not passed'}")
    composition = three["composition"]
    say(f"check 3 composition: H-C proceeds {composition['h_c_proceeds']}, Stage B proposed {composition['stage_b_proposed']}")
    return 0 if mechanism["passed"] else 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="the replay jobs of the registered readings")
    p.add_argument("--data-root", required=True, help="the root the P2-02 restore paths are relative to")
    p.add_argument("--out", required=True, help="P2-04 output root (outside Git)")
    p.add_argument("--frozen-root", required=True, help="the clean dea8c20 worktree P2-02 used")
    p.add_argument("--p2-02-out", help="the P2-02 output root: check the instance frozen jobs against its P2-dev jobs")
    p.add_argument("--episode", action="append", help="run only this episode (repeatable)")
    p.add_argument("--front-end", action="append", choices=("instance", "sam2"), help="run only this front end (repeatable)")
    p.add_argument("--per-worker-gib", type=float, help="memory per worker, from the largest episode's receipts")
    p.add_argument("--retry-failed", action="store_true", help="set failed job directories aside and run them again")
    p.add_argument("--min-free-gib", type=float, default=20.0, help="stop starting jobs below this free disk")
    p.add_argument("--allow-dirty", action="store_true")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("report", help="checks 1 to 3, the inventory and the export")
    p.add_argument("--data-root", required=True)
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
