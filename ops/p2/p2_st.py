#!/usr/bin/env python3
"""ST: stage trace of SAM 2.1 object-frames on P2-dev -- run and report (exploratory; user release of 2026-12-16).

Proposal ``docs/reviews/2026-12-16_p2_sam2_rescue_proposal.md`` Section 4, option ST.  Read-only: it reads the stored
P2-03b ``p2-02i`` observe jobs (SAM 2.1, seed 7, frozen memory), the P2-dev caches and the private frames, and writes
only under --out.  Not reviewed before it ran: its counts support no claim of the paper.  The method is in
``src/identity_revision/p2_st_trace.py``, the per-episode job in ``ops/p2/p2_st_job.py``.

Subcommands:

  run     one trace job per usable SAM 2.1 P2-dev episode through the P2-02 pool.  --workers caps the pool (the host
          is shared; the cap is the slot the coordinating session grants).  --episode runs single episodes (the
          first run is one episode alone, to read its peak memory from the receipt).  Exit 0 complete, 1 incomplete
          (a rerun resumes), 3 when a job failed a mechanism check.
  report  sums the jobs in episode-ID order and writes --export.  The rule ledger counts the houses named by
          --halves: ``even`` (list positions 0, 2, ...: the houses rules are written from) first; ``both`` only after
          every rule is fixed in ``RULES``.  Exit 0, or 1 when a job is missing.

Rule ledger.  A rule joins a same-frame pair of masks, which here means dropping the smaller mask of the pair.  Per
rule and half: the joined pairs by class; ``fixed`` = joined ``same_object`` pairs; ``broken`` = joined
``object_object`` and ``object_structure`` pairs; ``lost_only_mask`` = broken pairs whose smaller mask is the only
mask of its label in the frame; precision = fixed / (fixed + broken); reach = fixed / all same-object pairs of the
half (apart ones included).  Rules ``nested_cosine``, ``overlapping_cosine`` and ``touching_cosine`` join the pairs of
one relation whose descriptor cosine reaches a floor; each floor is chosen on the even houses by ``FLOOR_RULE`` and
applied to the odd ones.  ``all_relations_cosine`` is the three together (their pairs are disjoint, so it is their
sum).

Example (server; resolve the paths there, do not guess them):

  python -X utf8 ops/p2/p2_st.py run --p2-03b-out /root/autodl-tmp/p2_runs/p2-03b --out /root/autodl-tmp/p2-sam2-st \
      --frozen-root /root/p2-frozen-dea8c20 --workers 1 --episode procthor10k-0.1.2-train-09801
  python -X utf8 ops/p2/p2_st.py report --p2-03b-out /root/autodl-tmp/p2_runs/p2-03b --out /root/autodl-tmp/p2-sam2-st \
      --halves even --export /root/autodl-tmp/p2-exports/p2_st_trace_sam2_even_<commit7>.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)
import p2_02_replay as replay  # noqa: E402
import p2_02f  # noqa: E402
import p2_st_job  # noqa: E402

from identity_revision import p2_st_trace as st  # noqa: E402

JOB_SCRIPT = HERE.parent / "p2_st_job.py"
SIZE_BINS = ((400, "196-399"), (1600, "400-1599"), (6400, "1600-6399"), (None, "6400+"))
COSINE_FLOORS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
FLOOR_PRECISION = 0.9
FLOOR_RULE = (f"the lowest floor of {list(COSINE_FLOORS)} at which the even houses' precision reaches {FLOOR_PRECISION}; "
              "if none does, the floor with the highest even-house precision (ties: the lowest)")
FIXED_CLASS = "same_object"
BROKEN_CLASSES = ("object_object", "object_structure")
TOP = 20
#: A private key with this mark is a part instance of its base (``Dresser|4|1___2``: a drawer of ``Dresser|4|1``).
PART_MARK = "___"
#: Share of a ``none`` instance's visible pixels that lie in any admitted mask (exclusive upper bounds).
COVER_BINS = ((0.05, "<0.05"), (0.5, "0.05-0.5"), (None, ">=0.5"))
NOTES = {
    "status": "exploratory, read-only, not reviewed before it ran (user release of 2026-12-16); supports no claim",
    "input": "the P2-03b p2-02i observe jobs (SAM 2.1, seed 7, frozen memory, no repair) of the 58 P2-dev houses",
    "object_frame": f"a private instance with at least {st.MIN_VISIBLE_PX} px in the private instance image of a frame",
    "below_floor": "the cache keeps no mask under 196 px, so masks of an instance below the floor count as no mask",
    "carrier": "a record whose strict-majority label is the instance; the record classes count carriers that are "
               "not retracted",
    "part": "part: the private key carries ___k (a drawer or door of its base object, a separate private instance); "
            "base: every other in-scope key",
    "level": "private: the evaluator's instances; base: part instances merged into their base and labels recomputed "
             "(the record classes are then the base level's own)",
    "step": "mask_class_step: the mask class of an object in a frame and in the next frame, for objects that are "
            "object-frames in both; pieces_step_by_count: of the pieces>pieces steps, whether the number of masks stayed",
    "join": "a rule joins a same-frame pair of masks by dropping the smaller one",
    "halves": "even: houses at list positions 0, 2, ... of the sorted episode IDs (rules are written from them); "
              "odd: the rest (rules are counted on them)",
}


def say(text: str) -> None:
    print(f"[p2-st] {text}", flush=True)


def cover_bin(share: float) -> str:
    return next(name for upper, name in COVER_BINS if upper is None or share < upper)


def size_bin(pixels: int) -> str:
    return next(name for upper, name in SIZE_BINS if upper is None or pixels < upper)


# --------------------------------------------------------------------------
# rules of the ledger (pair row -> joined?)
# --------------------------------------------------------------------------

def nested(pair: Mapping[str, Any]) -> bool:
    return pair["relation"] == "nested"


RULES: dict[str, Callable[[Mapping[str, Any]], bool]] = {
    "nested": nested,
    "nested_ratio_ge_0.5": lambda p: nested(p) and p["ratio"] >= st.NEAR_DUPLICATE_MIN_RATIO,
    "nested_ratio_lt_0.5": lambda p: nested(p) and p["ratio"] < st.NEAR_DUPLICATE_MIN_RATIO,
}


def floor_rule(floor: float, relation: str = "nested") -> Callable[[Mapping[str, Any]], bool]:
    return lambda p: p["relation"] == relation and p["cosine"] is not None and p["cosine"] >= floor


#: Relations with a cosine rule: their pairs are counted at every floor, and the floor is chosen on the even houses.
CURVE_RELATIONS = ("nested", "overlapping", "touching")


def type_of(label: str | None) -> str:
    return "none" if label is None else str(label).split("|", 1)[0]


def all_rules() -> dict[str, Callable[[Mapping[str, Any]], bool]]:
    """``RULES`` and the cosine rule of every relation at every floor (``<relation>_cosine@<floor>``)."""

    return {**RULES, **{f"{relation}_cosine@{floor}": floor_rule(floor, relation)
                        for relation in CURVE_RELATIONS for floor in COSINE_FLOORS}}


def new_tally() -> dict[str, Any]:
    return {"joined": {name: 0 for name in st.PAIR_CLASSES}, "lost_only_mask": 0, "broken_types": {}, "by_relation": {}}


def add_pair(tally: dict[str, Any], pair: Mapping[str, Any]) -> None:
    """One joined pair into a rule's tally."""

    tally["joined"][pair["class"]] += 1
    tally["by_relation"][pair["relation"]] = tally["by_relation"].get(pair["relation"], 0) + 1
    if pair["class"] in BROKEN_CLASSES:
        tally["lost_only_mask"] += int(bool(pair["only_small"]))
        name = f"{type_of(pair['label_small'])}>{type_of(pair['label_large'])}"
        tally["broken_types"][name] = tally["broken_types"].get(name, 0) + 1


def finish(tally: Mapping[str, Any], same_object_pairs: int) -> dict[str, Any]:
    fixed = int(tally["joined"][FIXED_CLASS])
    broken = sum(int(tally["joined"][name]) for name in BROKEN_CLASSES)
    types = sorted(tally["broken_types"].items(), key=lambda item: (-item[1], item[0]))[:TOP]
    return {"joined": dict(tally["joined"]), "fixed": fixed, "broken": broken, "lost_only_mask": tally["lost_only_mask"],
            "precision": fixed / (fixed + broken) if fixed + broken else None,
            "reach": fixed / same_object_pairs if same_object_pairs else None,
            "by_relation": dict(sorted(tally["by_relation"].items())), "broken_type_pairs": dict(types)}


def choose_floor(curve: Mapping[str, Mapping[str, Any]]) -> float:
    """``FLOOR_RULE`` on the even houses' curve (floor text -> finished tally)."""

    reaching = [floor for floor in COSINE_FLOORS if (curve[str(floor)]["precision"] or 0.0) >= FLOOR_PRECISION]
    if reaching:
        return reaching[0]
    return sorted(COSINE_FLOORS, key=lambda floor: (-(curve[str(floor)]["precision"] or 0.0), floor))[0]


def total(parts: Sequence[Mapping[str, Any]], same_object_pairs: int) -> dict[str, Any]:
    """The finished tally of rules that join disjoint pairs, taken together."""

    fixed, broken = sum(p["fixed"] for p in parts), sum(p["broken"] for p in parts)
    types: dict[str, int] = {}
    for part in parts:
        for name, n in part["broken_type_pairs"].items():      # each part keeps its TOP types only
            types[name] = types.get(name, 0) + n
    return {"joined": {name: sum(p["joined"][name] for p in parts) for name in st.PAIR_CLASSES},
            "fixed": fixed, "broken": broken, "lost_only_mask": sum(p["lost_only_mask"] for p in parts),
            "precision": fixed / (fixed + broken) if fixed + broken else None,
            "reach": fixed / same_object_pairs if same_object_pairs else None,
            "by_relation": {k: v for p in parts for k, v in p["by_relation"].items()},
            "broken_type_pairs": dict(sorted(types.items(), key=lambda item: (-item[1], item[0]))[:TOP])}


def ledger(tallies: Mapping[str, Mapping[str, Mapping[str, Any]]], classes: Mapping[str, Mapping[str, int]],
           same_object_pairs: Mapping[str, int]) -> dict[str, Any]:
    """The rule ledger of the halves present (half -> rule -> tally); the cosine floor needs the even half."""

    out: dict[str, Any] = {"floor_rule": FLOOR_RULE, "halves": {}}
    finished = {half: {name: finish(tally, int(same_object_pairs[half])) for name, tally in rules.items()}
                for half, rules in tallies.items()}
    floors: dict[str, float] = {}
    if "even" in finished:
        floors = {relation: choose_floor({str(f): finished["even"][f"{relation}_cosine@{f}"] for f in COSINE_FLOORS})
                  for relation in CURVE_RELATIONS}
        out["cosine_floors"] = floors
        out["cosine_floor"] = floors["nested"]
    for half, rules in finished.items():
        chosen = {name: rules[name] for name in RULES}
        for relation, floor in floors.items():
            chosen[f"{relation}_cosine"] = rules[f"{relation}_cosine@{floor}"]
        if floors:
            chosen["all_relations_cosine"] = total([chosen[f"{relation}_cosine"] for relation in CURVE_RELATIONS],
                                                   int(same_object_pairs[half]))
        keep = ("fixed", "broken", "lost_only_mask", "precision", "reach")
        out["halves"][half] = {
            "pairs_not_apart": sum(classes[half].values()), "same_object_pairs_with_apart": int(same_object_pairs[half]),
            "pairs_by_class_relation": dict(sorted(classes[half].items())), "rules": chosen,
            "cosine_curves": {relation: {str(f): {k: rules[f"{relation}_cosine@{f}"][k] for k in keep}
                                         for f in COSINE_FLOORS} for relation in CURVE_RELATIONS}}
    return out


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------

def trace_jobs(args: argparse.Namespace, commit: str | None) -> list[dict[str, Any]]:
    """The P2-02f P2-dev job list (one per usable SAM 2.1 episode), pointed at the trace job's directory."""

    level = str(getattr(args, "level", None) or "private")
    name = "trace" if level == "private" else f"trace_{level}"
    jobs = p2_02f.dev_jobs(args, commit)
    for job in jobs:
        job["job_id"] = job["job_id"].rsplit("/", 1)[0] + "/" + name
        job["out"] = str(Path(job["out"]).with_name(name))
        job["level"] = level
    return jobs


def cmd_run(args: argparse.Namespace) -> int:
    protocol = replay.load_protocol()  # P2-02's worker rule and frozen worktree
    state = common.code_state()
    replay.refuse_dirty(state, args)
    jobs = trace_jobs(args, state["commit"])
    preflight = argparse.Namespace(data_root=args.p2_03b_out, out=args.out, frozen_root=args.frozen_root, t2_dest=None)
    frozen_head = replay.preflight(protocol, preflight)
    pending = p2_02f.released_states(jobs)
    if pending:
        raise common.EntryRefusal(f"P2-03b observe jobs are not done: { {k: len(v) for k, v in pending.items()} }")
    sizing = replay.worker_count(common.resources(), per_worker_gib=float(args.per_worker_gib), protocol=protocol,
                                 jobs=len(jobs))
    workers = max(1, min(int(sizing["workers"]), int(args.workers)))
    out = Path(args.out)
    run_log: dict[str, Any] = {
        "step": "ST run", "code": state, "frozen_code": frozen_head, "started_utc": common.utc_now(),
        "episodes_requested": list(args.episode or []), "jobs": len(jobs), "frames": sum(j["frames"] for j in jobs),
        "sizing": sizing, "workers_cap": int(args.workers), "workers": workers, "level": args.level,
        "per_worker_basis": "--per-worker-gib; a job holds one history log, one frame, the ReID head and its rows "
                            "(each receipt records its peak RSS); --workers is the slot granted on the shared host"}
    replay.JOB_SCRIPT = JOB_SCRIPT  # the P2-02 pool, with the trace job in place of p2_02_job.py
    pool = replay.run_pool(jobs, workers=workers, retry_failed=args.retry_failed, min_free_gib=args.min_free_gib, out=out)
    states = {j["job_id"]: replay.job_state(Path(j["out"])) for j in jobs}
    failed_checks = p2_02f.check_failures(jobs)
    run_log.update({"pool": pool, "finished_utc": common.utc_now(), "complete": all(v == "done" for v in states.values()),
                    "states": {name: sum(1 for v in states.values() if v == name) for name in sorted(set(states.values()))},
                    "check_failures": failed_checks})
    common.write_json(out / (f"run_{args.level}.json" if not args.episode else f"run_{args.level}_partial.json"), run_log)
    say(f"complete: {run_log['complete']} {run_log['states']}; mechanism-check failures {len(failed_checks)}")
    if failed_checks:
        say("a job failed a mechanism check (labels, mask digests or the analysis reproduction): stop and report")
        return 3
    return 0 if run_log["complete"] else 1


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def bump(table: dict[str, int], name: str, by: int = 1) -> None:
    table[name] = table.get(name, 0) + by


def top(table: Mapping[str, int], n: int = TOP) -> dict[str, int]:
    items = sorted(table.items(), key=lambda item: (-item[1], item[0]))
    out = dict(items[:n])
    if len(items) > n:
        out["(other)"] = sum(v for _, v in items[n:])
    return out


def records(body: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    columns = body["columns"]
    for row in body["rows"]:
        yield dict(zip(columns, row))


def cmd_report(args: argparse.Namespace) -> int:
    jobs = sorted(trace_jobs(argparse.Namespace(out=args.out, p2_03b_out=args.p2_03b_out, frozen_root=None, episode=None,
                                                level=args.level), None), key=lambda j: j["episode_id"])
    missing = [j["job_id"] for j in jobs if replay.job_state(Path(j["out"])) != "done"]
    if missing:
        say(f"{len(missing)} of {len(jobs)} jobs are not done (first: {missing[0]})")
        return 1
    halves = ("even", "odd") if args.halves == "both" else (args.halves,)
    counts: dict[str, dict[str, int]] = {name: {} for name in (
        "object_frames_by_scope", "mask_class_by_scope", "piece_kind_by_scope", "pieces_whole_by_scope_kind",
        "absorber_by_scope", "mask_class_by_size", "record_after_by_scope", "mask_to_record", "piece_kind_to_record",
        "record_transition", "mask_class_to_transition", "fragment_outcomes_by_scope", "chain", "mask_class_by_part",
        "record_after_by_part", "none_by_cover", "mask_class_step", "pieces_step_by_count")}
    by_type: dict[str, dict[str, int]] = {}
    outcomes_by_class: dict[str, dict[str, int]] = {name: {} for name in st.MASK_CLASSES}
    absorbed_pairs: dict[str, int] = {}
    houses, checks = [], {"frames": 0, "label_mismatch": 0, "fragments_without_label": 0, "mask_digest_mismatch": 0,
                          "base_label_differs": 0, "base_label_gained": 0}
    rules = all_rules()
    tallies = {half: {name: new_tally() for name in rules} for half in halves}
    classes: dict[str, dict[str, int]] = {half: {} for half in halves}
    same_object = {half: 0 for half in ("even", "odd")}
    cpu_seconds, peak = 0.0, 0.0
    for position, job in enumerate(jobs):
        path = Path(job["out"])
        half = "even" if position % 2 == 0 else "odd"
        summary = common.load_json(path / p2_st_job.SUMMARY_FILE)
        receipt = common.load_json(path / p2_st_job.RECEIPT_FILE)
        cpu_seconds += float(receipt["wall_seconds"])
        peak = max(peak, float(receipt.get("peak_rss_mib") or 0.0))
        for name in checks:
            checks[name] += int(summary["checks"].get(name, 0))
        same_object[half] += int(summary["same_label_pairs"]["object"])
        house = {"episode_id": job["episode_id"], "half": half, "frames": summary["frames"], "object_frames": 0,
                 "mask": {name: 0 for name in st.MASK_CLASSES}, "record_after": {name: 0 for name in st.RECORD_CLASSES}}
        last: dict[str, tuple[int, str, int]] = {}     # object key -> (tick, mask class, masks) of its latest frame
        for row in records(common.load_json_gz(path / p2_st_job.OBJECTS_FILE)):
            scope, mask_class, after = row["scope"], row["mask_class"], row["record_after"]
            bump(counts["object_frames_by_scope"], scope)
            bump(counts["mask_class_by_scope"], f"{scope}:{mask_class}")
            bump(counts["record_after_by_scope"], f"{scope}:{after}")
            if mask_class == "pieces":
                bump(counts["piece_kind_by_scope"], f"{scope}:{row['kind']}")
                bump(counts["pieces_whole_by_scope_kind"], f"{scope}:{row['kind']}:{bool(row['has_whole'])}")
            if mask_class == "absorbed":
                bump(counts["absorber_by_scope"], f"{scope}:{row['absorber']}")
            for outcome in ([] if row["outcomes"] == "no_mask" else row["outcomes"].split("+")):
                bump(counts["fragment_outcomes_by_scope"], f"{scope}:{outcome}")
            if scope != "object":
                continue
            house["object_frames"] += 1
            house["mask"][mask_class] += 1
            house["record_after"][after] += 1
            bump(counts["mask_class_by_size"], f"{size_bin(int(row['visible_px']))}:{mask_class}")
            part = "part" if PART_MARK in str(row["key"]) else "base"
            bump(counts["mask_class_by_part"], f"{part}:{mask_class}")
            bump(counts["record_after_by_part"], f"{part}:{after}")
            if mask_class == "none":
                bump(counts["none_by_cover"], f"{part}:{cover_bin(float(row['covered_by_any']))}")
            before = last.get(row["key"])
            if before is not None and before[0] == int(row["tick"]) - 1:
                bump(counts["mask_class_step"], f"{before[1]}>{mask_class}")
                if before[1] == mask_class == "pieces":
                    bump(counts["pieces_step_by_count"], "same" if before[2] == int(row["n_masks"]) else "changed")
            last[row["key"]] = (int(row["tick"]), mask_class, int(row["n_masks"]))
            bump(counts["mask_to_record"], f"{mask_class}:{after}")
            bump(counts["record_transition"], f"{row['record_before']}>{after}")
            bump(counts["mask_class_to_transition"], f"{mask_class}:{row['record_before']}>{after}")
            bump(counts["chain"], f"{mask_class}|{row['outcomes']}|{after}")
            bump(outcomes_by_class[mask_class], row["outcomes"])
            bump(by_type.setdefault(row["type"], {}), mask_class)
            if mask_class == "pieces":
                bump(counts["piece_kind_to_record"], f"{row['kind']}:{after}")
            if mask_class == "absorbed":
                bump(absorbed_pairs, f"{row['type']}>{type_of(row['absorber_label'])}")
        houses.append(house)
        if half in tallies:
            for pair in records(common.load_json_gz(path / p2_st_job.PAIRS_FILE)):
                bump(classes[half], f"{pair['class']}:{pair['relation']}")
                for name, rule in rules.items():
                    if rule(pair):
                        add_pair(tallies[half][name], pair)
    export = {
        "schema_version": st.SCHEMA_VERSION, "level": args.level, "notes": NOTES, "code": common.code_state(), "episodes": len(jobs),
        "halves_counted": list(halves), "checks": checks, "job_seconds": round(cpu_seconds, 1), "peak_rss_mib": peak,
        "constants": {"min_visible_px": st.MIN_VISIBLE_PX, "own_min_coverage": st.OWN_MIN_COVERAGE,
                      "absorbed_min_share": st.ABSORBED_MIN_SHARE, "whole_min_coverage": st.WHOLE_MIN_COVERAGE,
                      "near_duplicate_min_ratio": st.NEAR_DUPLICATE_MIN_RATIO,
                      "nested_min_containment": st.NESTED_MIN_CONTAINMENT},
        "counts": {name: dict(sorted(table.items())) for name, table in counts.items() if name != "chain"},
        "chain_top": top(counts["chain"], 40),
        "outcomes_by_mask_class": {name: top(table) for name, table in outcomes_by_class.items()},
        "mask_class_by_type": dict(sorted(by_type.items())),
        "absorbed_type_pairs": top(absorbed_pairs, 30),
        "houses": houses,
        "rule_ledger": ledger(tallies, classes, same_object),
    }
    common.write_json(Path(args.export), export)
    say(f"wrote {args.export}: {sum(counts['object_frames_by_scope'].values())} object-frames, halves {list(halves)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="one trace job per usable SAM 2.1 P2-dev episode")
    p.add_argument("--p2-03b-out", required=True, help="the P2-03b output root (its jobs/p2_02i/sam2/p2_dev/)")
    p.add_argument("--out", required=True, help="ST output root (outside Git)")
    p.add_argument("--frozen-root", required=True, help="the clean dea8c20 worktree P2-03b used")
    p.add_argument("--workers", type=int, required=True, help="the cap on the pool (the granted slot)")
    p.add_argument("--per-worker-gib", type=float, default=2.5, help="memory per job for the memory cap")
    p.add_argument("--episode", action="append", help="run only this episode (repeatable)")
    p.add_argument("--level", choices=st.LEVELS, default="private", help="private instances, or parts merged into bases")
    p.add_argument("--retry-failed", action="store_true", help="set failed job directories aside and run them again")
    p.add_argument("--min-free-gib", type=float, default=20.0, help="stop starting jobs below this free disk")
    p.add_argument("--allow-dirty", action="store_true")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("report", help="sum and export")
    p.add_argument("--p2-03b-out", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--halves", choices=("even", "odd", "both"), required=True)
    p.add_argument("--level", choices=st.LEVELS, default="private")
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
