#!/usr/bin/env python3
"""L-G (learned grouping): the pair tables, the pair head, its pre-run checks and the report, for SAM 2.1.

Registered in ``docs/reviews/2026-12-16_p2_sam2_lg_registration.md`` (user ruling of 2026-12-16).  The head learns
O-G's grouping of a frame's masks from public pair fields on training houses, is selected on selection houses, and is
read on the 58 P2-dev houses with GR's entry points (``p2_gr.py cache|run|trace --arm L-G``).  Nothing here reads the
validation or test sets, and no P2-dev or P2-dev2 house enters a table.

Steps, in order; each refuses to start until the one before it is done:

  pairs    one job per training and selection house (``p2_lg_pairs_job.py``): the pair table of every fifth frame.
  train    the head of every seed of ``p2_lg_head.SEEDS`` (one process each, one thread) after the coverage check.
  check    coverage and, on the selection houses, open-loop imitation of the head of seed 7 (precision at least 0.90);
           the other seeds are reported.  Exit 3 when a check fails: the caches are not built.
  (then)   ``p2_gr.py cache --arm L-G --head <out>/heads/s7.json``, ``run --arm L-G``, ``trace --arm L-G`` (both levels)
  report   the L-G mechanism checks and, when they pass, the registered reads (``p2_lg_report``); one export.

L-G-c (Section 13 of the registration; user ruling of 2026-12-17): the same head grouped at the calibrated threshold.

  check-c  on the selection houses, the open loop of the head of seed 7 at 0.5 and at the calibrated threshold
           (``p2_lg_head.calibration``).  Exit 3 when the check fails: the caches are not built.
  (then)   ``p2_gr.py cache --arm L-G-c --head <out>/heads/s7.json``, ``run --arm L-G-c``, ``trace --arm L-G-c``
  report-c the L-G-c mechanism checks and, when they pass, the registered reads (``p2_lgc_report``); one export.

Confirmation on P2-dev2 (docs/reviews/2026-12-17_p2_sam2_lg_confirmation.md; user ruling of 2026-12-17): L-G
unchanged, read on the 59 P2-dev2 houses with ``p2_gr.py --set p2_dev2`` under an output root of its own.

  (first)        ``p2_gr.py run --set p2_dev2 --arm control --episode <trial house>``, ``cache``, ``run`` and ``trace``
                 (both levels) for R-G, O-G and L-G, and ``trace --arm frozen``
  report-confirm the mechanism checks and, when they pass, the gate and readings (``p2_lg_confirm``); one export.
                 ``--seeds`` adds the variation read of the arms ``L-G-s19`` to ``L-G-s59``.

Validation (docs/reviews/2026-12-21_p2_sam2_lg_validation.md; registered by the user on 2026-12-21): L-G unchanged,
read once on the 43 SAM 2.1 validation houses with ``p2_gr.py --set validation`` under an output root of its own.

  (first)         ``p2_gr.py observe --set validation`` (step 0), then ``cache``, ``run`` and ``trace`` (both levels)
                  for R-G, O-G and L-G, and ``trace --arm frozen``
  report-validate the mechanism checks and, when they pass, the gate and readings (``p2_lg_validate``); one export,
                  never overwritten.  ``--seeds`` adds the head-seed read (step 7), ``--memory-seeds`` the memory-seed
                  read (step 8).  It refuses, writing nothing, while a job it reads has not ended; each read
                  (step 6, step 7, step 8) has its own export name.

Houses (``house_lists``): the ruling 104-1 1a training houses (S3 train manifest, first 240) and selection houses (last
60) that have a SAM 2.1 cache, without P2-dev (the first 60 succeeded train episodes, ``boundary.p2_dev_episodes``)
and P2-dev2 (the next 60).  On the frozen inputs: 85 training houses (88,041 frames), 47 selection houses (49,433).

Output layout under ``--out`` (outside Git)::

  pairs/<train|select>/<episode>/     pairs.npz, pairs.json, receipt.json
  heads/s<seed>.json                  head payloads (weights, encoding, per-epoch losses)
  coverage.json, check.json           the pre-run checks
  log_<step>.json                     code, workers and their basis, job states

Examples (westc)::

  python -X utf8 ops/p2/p2_lg.py pairs --data-root /root/autodl-tmp --out /root/autodl-tmp/p2-sam2-lg \\
      --frozen-root /root/p2-frozen-dea8c20 --workers 8
  python -X utf8 ops/p2/p2_lg.py train --out /root/autodl-tmp/p2-sam2-lg --workers 5
  python -X utf8 ops/p2/p2_lg.py check --out /root/autodl-tmp/p2-sam2-lg
  python -X utf8 ops/p2/p2_lg.py report --p2-03b-out /root/autodl-tmp/p2_runs/p2-03b --gr-out /root/autodl-tmp/p2-sam2-gr \\
      --out /root/autodl-tmp/p2-sam2-lg --export /root/autodl-tmp/p2-exports/p2_lg_sam2_<commit>.json
  python -X utf8 ops/p2/p2_lg.py check-c --out /root/autodl-tmp/p2-sam2-lg
  python -X utf8 ops/p2/p2_lg.py report-c --p2-03b-out /root/autodl-tmp/p2_runs/p2-03b --gr-out /root/autodl-tmp/p2-sam2-gr \\
      --out /root/autodl-tmp/p2-sam2-lg --export /root/autodl-tmp/p2-exports/p2_lgc_sam2_<commit>.json
  python -X utf8 ops/p2/p2_lg.py report-confirm --p2-03b-out /root/autodl-tmp/p2_runs/p2-03b \\
      --gr-out /root/autodl-tmp/p2-sam2-lgconf --export /root/autodl-tmp/p2-exports/p2_lg_confirm_sam2_<commit>.json
  python -X utf8 ops/p2/p2_lg.py report-validate --p2-03b-out /root/autodl-tmp/p2_runs/p2-03b \\
      --gr-out /root/autodl-tmp/p2-sam2-lgval --export /root/autodl-tmp/p2-exports/p2_lg_validation_sam2_<commit>.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Mapping

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "src"))

import p2_common as common  # noqa: E402
import p2_02_replay as replay  # noqa: E402

SCHEMA_VERSION = "p2-lg-v1"
PAIRS_JOB = HERE.parent / "p2_lg_pairs_job.py"
ROLES = ("train", "select")
STRIDE = 5
FRONT_END = "sam2"
P2_DEV_SIZE = 60


def say(text: str) -> None:
    print(f"[p2-lg {time.strftime('%H:%M:%S')}] {text}", flush=True)


# --------------------------------------------------------------------------
# houses and paths
# --------------------------------------------------------------------------

def house_lists() -> dict[str, Any]:
    """Training and selection houses with a SAM 2.1 cache, the excluded P2-dev and P2-dev2 houses, and the houses of
    each of the two sets that have a SAM 2.1 cache (``p2_dev``: 58, ``p2_dev2``: 59)."""

    import p2_03b as stage_b
    from identity_revision import boundary
    from vsmt import lean_s3_03

    spec = common.load_json(common.ROOT / "configs" / "p2" / "p2_02_protocol.json")["inputs"]["episodes"]["p2_dev"]
    manifest = common.load_json(common.ROOT / spec["train_manifest"])["train"]
    raw = common.load_json(common.ROOT / spec["raw_report"])["houses"]
    extended = boundary.p2_dev_episodes(manifest, raw, extended=True)
    dev, dev2 = extended[:P2_DEV_SIZE], extended[P2_DEV_SIZE:]
    split = lean_s3_03.checkpoint_split(lean_s3_03.manifest_houses(lean_s3_03.load_manifest(), "train"))
    frames = stage_b.episodes({"protocol": stage_b.load_protocol()}, FRONT_END, "train")
    excluded = sorted(set(dev) | set(dev2))
    out = {"train": [h for h in split["training_houses"] if h in frames and h not in excluded],
           "select": [h for h in split["selection_houses"] if h in frames and h not in excluded],
           "excluded": excluded, "frames": {h: int(n) for h, n in frames.items()}, "rule": split["rule"],
           "p2_dev": [h for h in dev if h in frames], "p2_dev2": [h for h in dev2 if h in frames]}
    if set(out["train"]) & set(out["select"]) or (set(out["train"]) | set(out["select"])) & set(excluded):
        raise common.EntryRefusal("the L-G house lists overlap")
    return out


def paths(data_root: Path) -> dict[str, Any]:
    import p2_03b as stage_b

    protocol = stage_b.load_protocol()
    restore = protocol["side"]["restore"]
    return {"cache": data_root / restore["cache"][FRONT_END]["train"], "raw": data_root / restore["raw"]["train"],
            "weights": data_root / restore["reid"][FRONT_END], "descriptor": protocol["frozen"]["descriptor"],
            "frozen_commit": protocol["frozen"]["commit"],
            "mask_source": protocol["frozen"]["front_ends"][FRONT_END]["mask_source"]}


def pair_jobs(args: argparse.Namespace, commit: str | None, roles: list[str]) -> list[dict[str, Any]]:
    lists = house_lists()
    where = paths(Path(args.data_root)) if getattr(args, "data_root", None) else None
    wanted = set(args.episode or [])
    jobs = []
    for role in roles:
        for episode in lists[role]:
            if wanted and episode not in wanted:
                continue
            job = {"job_id": f"lg_pairs/{role}/{episode}", "role": role, "episode_id": episode,
                   "frames": lists["frames"][episode], "seed": 7, "variant": "frozen", "reading": "lg_pairs",
                   "stride": STRIDE, "excluded": lists["excluded"], "out": str(Path(args.out) / "pairs" / role / episode),
                   "our_commit": commit}
            if where is not None:
                job.update({"cache_dir": str(where["cache"] / episode), "episode_root": str(where["raw"] / episode),
                            "descriptor": where["descriptor"], "weights": str(where["weights"]),
                            "mask_source": where["mask_source"], "frozen_commit": where["frozen_commit"],
                            "frozen_root": str(Path(args.frozen_root))})
            jobs.append(job)
    return jobs


def load_tables(args: argparse.Namespace, role: str) -> list[dict[str, Any]]:
    """The pair tables of one role; refuses while a job of the role is not done."""

    import numpy as np

    jobs = pair_jobs(argparse.Namespace(out=args.out, episode=None), None, [role])
    waiting = [j["episode_id"] for j in jobs if replay.job_state(Path(j["out"])) != "done"]
    if waiting:
        raise common.EntryRefusal(f"{len(waiting)} {role} pair jobs are not done ({waiting[:3]})")
    tables = []
    for job in jobs:
        with np.load(Path(job["out"]) / "pairs.npz") as data:
            tables.append({"house": job["episode_id"], **{k: data[k] for k in data.files}})
    return tables


# --------------------------------------------------------------------------
# pairs
# --------------------------------------------------------------------------

def cmd_pairs(args: argparse.Namespace) -> int:
    protocol = replay.load_protocol()  # P2-02's worker rule and frozen worktree
    state = common.code_state()
    replay.refuse_dirty(state, args)
    frozen_head = replay.preflight(protocol, argparse.Namespace(data_root=args.data_root, out=args.out,
                                                                frozen_root=args.frozen_root, t2_dest=None))
    roles = list(dict.fromkeys(args.role or ROLES))
    jobs = pair_jobs(args, state["commit"], roles)
    sizing = replay.worker_count(common.resources(), per_worker_gib=float(args.per_worker_gib), protocol=protocol,
                                 jobs=len(jobs))
    workers = max(1, min(int(sizing["workers"]), int(args.workers)))
    log: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "step": "L-G pairs", "roles": roles, "code": state, "frozen_code": frozen_head,
        "started_utc": common.utc_now(), "jobs": len(jobs), "frames": sum(int(j["frames"]) for j in jobs),
        "stride": STRIDE, "sizing": sizing, "workers_cap": int(args.workers), "workers": workers,
        "order": "largest episode first, then episode ID; one process per job, one thread per process"}
    replay.JOB_SCRIPT = PAIRS_JOB
    pool = replay.run_pool(jobs, workers=workers, retry_failed=args.retry_failed, min_free_gib=args.min_free_gib,
                           out=Path(args.out))
    states = {j["job_id"]: replay.job_state(Path(j["out"])) for j in jobs}
    log.update({"pool": pool, "finished_utc": common.utc_now(), "complete": all(v == "done" for v in states.values()),
                "states": {name: sum(1 for v in states.values() if v == name) for name in sorted(set(states.values()))}})
    name = f"log_pairs_{'_'.join(roles)}" + ("_partial" if args.episode else "") + ".json"
    common.write_json(Path(args.out) / name, log)
    say(f"pairs complete: {log['complete']} {log['states']}")
    return 0 if log["complete"] else 1


# --------------------------------------------------------------------------
# train and check
# --------------------------------------------------------------------------

_TABLES: dict[str, list[dict[str, Any]]] = {}


def _train_one(seed: int) -> dict[str, Any]:
    from identity_revision import p2_lg_head as head

    return head.train(_TABLES["train"], _TABLES["select"], seed=seed)


def head_path(out: Path, seed: int) -> Path:
    return out / "heads" / f"s{seed}.json"


def cmd_train(args: argparse.Namespace) -> int:
    from identity_revision import p2_lg_head as head

    state = common.code_state()
    replay.refuse_dirty(state, args)
    out = Path(args.out)
    _TABLES["train"], _TABLES["select"] = load_tables(args, "train"), load_tables(args, "select")
    coverage = head.coverage(_TABLES["train"])
    common.write_json(out / "coverage.json", {"code": state, "written_utc": common.utc_now(), **coverage})
    if not coverage["passed"]:
        say(f"coverage check failed: {coverage}; no head is trained")
        return 3
    seeds = [int(s) for s in (args.seed or head.SEEDS)]
    workers = max(1, min(len(seeds), int(args.workers)))
    started = time.time()
    if workers == 1:
        payloads = [_train_one(seed) for seed in seeds]
    else:  # forked workers share the tables; one torch thread each (p2_lg_head.train)
        import multiprocessing

        with multiprocessing.get_context("fork").Pool(processes=workers) as pool:
            payloads = pool.map(_train_one, seeds)
    for seed, payload in zip(seeds, payloads):
        payload["code"] = state
        common.write_json(head_path(out, seed), payload)
        say(f"head s{seed}: best epoch {payload['best_epoch']}, select loss "
            f"{payload['epochs'][payload['best_epoch']]['select_loss']:.4f}, rows {payload['rows']}")
    common.write_json(out / "log_train.json", {
        "schema_version": SCHEMA_VERSION, "step": "L-G train", "code": state, "seeds": seeds, "workers": workers,
        "seconds": round(time.time() - started, 1), "coverage": coverage,
        "heads": {str(seed): {"sha256": common.file_sha256(head_path(out, seed)), "best_epoch": p["best_epoch"],
                              "rows": p["rows"], "epochs": p["epochs"]} for seed, p in zip(seeds, payloads)}})
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    from identity_revision import p2_lg_head as head

    state = common.code_state()
    out = Path(args.out)
    train_tables, select_tables = load_tables(args, "train"), load_tables(args, "select")
    coverage = head.coverage(train_tables)
    readings: dict[str, Any] = {}
    for seed in head.SEEDS:
        path = head_path(out, seed)
        if not path.is_file():
            raise common.EntryRefusal(f"no head {path}; run the train step first")
        readings[str(seed)] = head.open_loop(select_tables, head.Scorer(common.load_json(path)))
        rates = readings[str(seed)]["rates"]["all"]
        say(f"open loop s{seed}: precision {rates['precision']}, recall {rates['recall']}")
    imitation = head.imitation(readings[str(head.SEED)])
    decided = head_path(out, head.SEED)
    body = {"schema_version": SCHEMA_VERSION, "code": state, "written_utc": common.utc_now(),
            "passed": bool(coverage["passed"] and imitation["passed"]), "coverage": coverage, "imitation": imitation,
            "head": {"seed": head.SEED, "path": str(decided.resolve()), "sha256": common.file_sha256(decided)},
            "open_loop": readings, "selection_houses": len(select_tables)}
    common.write_json(out / "check.json", body)
    say(f"pre-run checks passed: {body['passed']} (coverage {coverage['passed']}, imitation {imitation})")
    return 0 if body["passed"] else 3


def cmd_check_c(args: argparse.Namespace) -> int:
    """L-G-c's pre-run check: the open loop of the head of seed 7 at 0.5 and at its calibrated threshold."""

    from identity_revision import p2_lg_head as head
    from identity_revision import p2_lg_pairs as lp

    state = common.code_state()
    out = Path(args.out)
    select_tables = load_tables(args, "select")
    decided = head_path(out, head.SEED)
    if not decided.is_file():
        raise common.EntryRefusal(f"no head {decided}; run the train step first")
    payload = common.load_json(decided)
    scorer = head.Scorer(payload)
    threshold = lp.calibrated_threshold(payload["pos_weight"])
    at_half = head.open_loop(select_tables, scorer)
    at_threshold = head.open_loop(select_tables, scorer, threshold=threshold)
    calibration = head.calibration(at_threshold, threshold=threshold, reference=at_half)
    body = {"schema_version": SCHEMA_VERSION, "code": state, "written_utc": common.utc_now(),
            "passed": calibration["passed"], "calibration": calibration,
            "head": {"seed": head.SEED, "path": str(decided.resolve()), "sha256": common.file_sha256(decided),
                     "pos_weight": payload["pos_weight"]},
            "open_loop": {"0.5": at_half, "calibrated": at_threshold}, "selection_houses": len(select_tables)}
    common.write_json(out / "check_c.json", body)
    say(f"L-G-c pre-run check passed: {body['passed']} ({calibration})")
    return 0 if body["passed"] else 3


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def collect(args: argparse.Namespace, state: Mapping[str, Any], *, arms: tuple[str, ...], learned: tuple[str, ...],
            set_name: str = "p2_dev", summarised: tuple[str, ...] = ()) -> dict[str, Any]:
    """The finished rows of ``arms`` on the set (frozen first), the cache summaries of the last learned arm (and, by
    arm, of ``summarised``), and the trace tallies of every arm of ``learned`` at both levels."""

    import p2_gr as gr_driver
    from identity_revision import p2_gr_report as gr_report

    gr_args = argparse.Namespace(p2_03b_out=args.p2_03b_out, out=args.gr_out, frozen_root=None, episode=None,
                                 min_free_gib=30.0, level="private", head=None, set=set_name)
    rows: list[dict[str, Any]] = []
    runs_done: dict[str, int] = {}
    for job in gr_driver.base_jobs(gr_args, state["commit"]):
        released = Path(job["released"]["frozen"])
        if replay.job_state(released) == "done":
            runs_done[gr_report.CONTROL] = runs_done.get(gr_report.CONTROL, 0) + 1
            rows.append(gr_report.job_row(common.load_json(released / replay.JOB_FILE), arm=gr_report.CONTROL))
    for arm in arms:
        if arm == gr_report.CONTROL:
            continue
        for job in gr_driver.jobs_of(gr_args, state["commit"], "run", arm):
            path = Path(job["out"])
            if replay.job_state(path) == "done":
                runs_done[arm] = runs_done.get(arm, 0) + 1
                rows.append(gr_report.job_row(common.load_json(path / replay.JOB_FILE), arm=arm))
    by_arm = {arm: [common.load_json(Path(j["out"]) / "grouping.json")
                    for j in gr_driver.jobs_of(gr_args, state["commit"], "cache", arm)
                    if replay.job_state(Path(j["out"])) == "done"] for arm in dict.fromkeys((*summarised, learned[-1]))}
    summaries = by_arm[learned[-1]]
    traces: dict[str, Any] = {}
    for arm in learned:
        for level in gr_driver.LEVELS:
            at_level = argparse.Namespace(**{**vars(gr_args), "level": level})
            paths_ = [Path(j["out"]) for j in gr_driver.jobs_of(at_level, state["commit"], "trace", arm)]
            done = [p for p in paths_ if replay.job_state(p) == "done"]
            if len(done) != len(paths_):
                traces.setdefault(arm, {})[level] = {"jobs": len(done), "of": len(paths_), "tally": None}
                continue
            tally: dict[str, dict[str, int]] = {}
            for path in done:
                gr_driver.add_tally(tally, gr_driver.class_tally(path / "objects.json.gz"))
            traces.setdefault(arm, {})[level] = {
                "jobs": len(done), "of": len(paths_), "object_frames": sum(tally["mask_class"].values()),
                "tally": {block: dict(sorted(c.items())) for block, c in tally.items()}}
    cache_counts: dict[str, int] = {}
    for summary in summaries:
        for key, n in summary["counts"].items():
            cache_counts[key] = cache_counts.get(key, 0) + int(n)
    per_house: dict[str, dict[str, Any]] = {}
    for row in rows:
        per_house.setdefault(row["episode_id"], {})[row["arm"]] = {"metrics": row["metrics"], "counts": row["counts"]}
    return {"rows": rows, "runs_done": runs_done, "summaries": summaries, "summaries_by_arm": by_arm, "traces": traces,
            "cache_counts": cache_counts, "per_house": dict(sorted(per_house.items()))}


def cmd_report(args: argparse.Namespace) -> int:
    from identity_revision import p2_lg_report as report

    state = common.code_state()
    out = Path(args.out)
    got = collect(args, state, arms=report.ARMS, learned=("L-G",))
    rows, runs_done, summaries = got["rows"], got["runs_done"], got["summaries"]
    traces, cache_counts, per_house = got["traces"]["L-G"], got["cache_counts"], got["per_house"]
    check_path = out / "check.json"
    pre_run = common.load_json(check_path) if check_path.is_file() else None
    checks = report.mechanism_checks(pre_run=pre_run, head_sha256=(pre_run or {}).get("head", {}).get("sha256"),
                                     cache_summaries=summaries, runs_done=runs_done)
    export: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "report_schema": report.SCHEMA_VERSION, "code": state,
        "registration": "docs/reviews/2026-12-16_p2_sam2_lg_registration.md", "generated_utc": common.utc_now(),
        "reading": "P2-dev, SAM 2.1, memory seed 7, head seed 7; development houses (R-G's thresholds were chosen on them)",
        "pre_run": pre_run, "runs_done": runs_done, "mechanism_checks": checks, "cache_counts": cache_counts,
        "traces": traces, "per_house": per_house}
    if checks["passed"]:
        export["effects"] = report.evaluate(rows)
    else:
        export["effects"] = None
        export["effects_withheld"] = "a mechanism check failed; the registered reads are not evaluated (ruling 88)"
        if args.diagnostic:
            export["diagnostic_effects"] = report.diagnostic(checks, rows)
    path = common.write_json(Path(args.export), export)
    failed = [name for name, item in checks["checks"].items() if not item["passed"]]
    say(f"mechanism checks passed: {checks['passed']}" + (f" (failed: {failed})" if failed else ""))
    if export["effects"] is not None:
        f, r = export["effects"]["falsifier"], export["effects"]["reading"]
        say(f"L-G - R-G: IDF1 {f['idf1_gain_over_rule']:+.4f}; L-G - frozen node F1 {f['node_f1_gain_over_frozen']:+.4f}; "
            f"closes: {f['closes']} {f['reasons']}")
        say(f"L-G - frozen: IDF1 {r['idf1_gain']:+.4f}, share of the ceiling {r['share_of_ceiling']}; reading: {r['reading']}")
    if export.get("diagnostic_effects"):
        f, r = export["diagnostic_effects"]["falsifier"], export["diagnostic_effects"]["reading"]
        say(f"DIAGNOSTIC (pre-run check failed; not a registered read): L-G - R-G IDF1 {f['idf1_gain_over_rule']:+.4f}; "
            f"L-G - frozen node F1 {f['node_f1_gain_over_frozen']:+.4f}; L-G - frozen IDF1 {r['idf1_gain']:+.4f}, "
            f"share of the ceiling {r['share_of_ceiling']}")
    say(f"export {path} sha256 {common.file_sha256(path)}")
    return 0 if checks["passed"] else 3


def cmd_report_c(args: argparse.Namespace) -> int:
    from identity_revision import p2_lgc_report as report

    state = common.code_state()
    out = Path(args.out)
    got = collect(args, state, arms=report.ARMS, learned=(report.BEFORE, report.ARM))
    check_path = out / "check_c.json"
    pre_run = common.load_json(check_path) if check_path.is_file() else None
    head = (pre_run or {}).get("head", {})
    checks = report.mechanism_checks(pre_run=pre_run, head_sha256=head.get("sha256"), head_pos_weight=head.get("pos_weight"),
                                     cache_summaries=got["summaries"], runs_done=got["runs_done"])
    export: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "report_schema": report.SCHEMA_VERSION, "code": state,
        "registration": "docs/reviews/2026-12-16_p2_sam2_lg_registration.md (Section 13)", "generated_utc": common.utc_now(),
        "reading": "P2-dev, SAM 2.1, memory seed 7, head seed 7; development houses, L-G's results on them were known "
                   "when L-G-c was registered; chooses the arm carried to the P2-dev2 confirmation",
        "pre_run": pre_run, "runs_done": got["runs_done"], "mechanism_checks": checks, "cache_counts": got["cache_counts"],
        "traces": got["traces"], "per_house": got["per_house"]}
    if checks["passed"]:
        export["effects"] = report.evaluate(got["rows"])
    else:
        export["effects"] = None
        export["effects_withheld"] = "a mechanism check failed; the registered reads are not evaluated (ruling 88)"
    path = common.write_json(Path(args.export), export)
    failed = [name for name, item in checks["checks"].items() if not item["passed"]]
    say(f"mechanism checks passed: {checks['passed']}" + (f" (failed: {failed})" if failed else ""))
    if export["effects"] is not None:
        d = export["effects"]["decision"]
        say(f"L-G-c - L-G: node F1 {d['node_f1_gain']:+.4f}, IDF1 {d['idf1_gain']:+.4f}; "
            f"carried to the confirmation: {d['carried_to_confirmation']}; falsifier closes: {d['falsifier']['closes']}")
    say(f"export {path} sha256 {common.file_sha256(path)}")
    return 0 if checks["passed"] else 3


def cmd_report_confirm(args: argparse.Namespace) -> int:
    """The confirmation on P2-dev2: mechanism checks, then the gate and readings of ``p2_lg_confirm``."""

    import p2_gr as gr_driver
    from identity_revision import p2_lg_confirm as confirm

    import p2_02f

    state = common.code_state()
    arms = (*confirm.ARMS, *(confirm.SEED_ARMS if args.seeds else ()))
    released = argparse.Namespace(p2_03b_out=args.p2_03b_out, out=args.gr_out, frozen_root=None, episode=None,
                                  set=confirm.SET)
    pending = p2_02f.released_states(gr_driver.base_jobs(released, state["commit"]))
    if pending:
        raise common.EntryRefusal(f"released observe jobs of {confirm.SET} are not done: "
                                  f"{ {k: len(v) for k, v in pending.items()} }")
    got = collect(args, state, arms=arms, learned=confirm.ARMS, set_name=confirm.SET,
                  summarised=tuple(a for a in arms if a != confirm.CONTROL))
    lists = house_lists()
    control_runs = []
    for path in sorted((Path(args.gr_out) / "jobs" / gr_driver.CONTROL).glob("*/s*/run")):
        if replay.job_state(path) == "done":
            receipt = common.load_json(path / replay.RECEIPT)
            control_runs.append({"episode_id": path.parts[-3], "final_memory_identical": receipt.get("integrity_identical")})
    identical = None if not control_runs else all(r["final_memory_identical"] is True for r in control_runs)
    checks = confirm.mechanism_checks(
        houses_read=sorted(got["per_house"]), houses_registered=lists[confirm.SET],
        houses_kept_out=[*lists["p2_dev"], *lists["train"], *lists["select"]], control_identical=identical,
        frozen_traces_done=int(got["traces"][confirm.CONTROL]["private"]["jobs"]),
        cache_summaries=got["summaries_by_arm"], runs_done=got["runs_done"])
    seeds_done = {arm: int(got["runs_done"].get(arm, 0)) for arm in confirm.SEED_ARMS} if args.seeds else None
    cache_counts: dict[str, dict[str, int]] = {}
    for arm, summaries in got["summaries_by_arm"].items():
        for summary in summaries:
            for key, n in summary["counts"].items():
                cache_counts.setdefault(arm, {})[key] = cache_counts.get(arm, {}).get(key, 0) + int(n)
    export: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "report_schema": confirm.SCHEMA_VERSION, "code": state,
        "registration": "docs/reviews/2026-12-17_p2_sam2_lg_confirmation.md", "generated_utc": common.utc_now(),
        "reading": "P2-dev2, SAM 2.1, memory seed 7, head seed 7; no grouping decision read these houses before; their "
                   "frozen and P2-03c-2 teacher runs were read by the P2-03c-2 gate",
        "set": confirm.SET, "houses": lists[confirm.SET], "runs_done": got["runs_done"], "control_runs": control_runs,
        "mechanism_checks": checks, "cache_counts": cache_counts, "traces": got["traces"], "per_house": got["per_house"]}
    if checks["passed"]:
        main_rows = [row for row in got["rows"] if row["arm"] in confirm.ARMS]
        export["effects"] = confirm.evaluate(main_rows)
        if args.seeds:
            complete = all(n == confirm.HOUSES for n in seeds_done.values())
            export["seed_reading"] = confirm.seed_reading(got["rows"]) if complete else None
            export["seed_runs"] = seeds_done
    else:
        export["effects"] = None
        export["effects_withheld"] = "a mechanism check failed; the gate is not evaluated (ruling 88)"
    path = common.write_json(Path(args.export), export)
    failed = [name for name, item in checks["checks"].items() if not item["passed"]]
    say(f"mechanism checks passed: {checks['passed']}" + (f" (failed: {failed})" if failed else ""))
    if export["effects"] is not None:
        g, n = export["effects"]["gate"], export["effects"]["node_reading"]
        for name, item in g["conditions"].items():
            say(f"{name}: mean {item['mean']:+.4f}, lower bound {item['lower_bound']:+.4f}, holds: {item['holds']}")
        say(f"confirmed: {g['confirmed']} {g['failed']}; node F1 against R-G: {n['mean']:+.4f} "
            f"(bound {n['lower_bound']:+.4f}), reading: {n['reading']}")
        if args.seeds:
            s = export["seed_reading"]
            say("seed arms incomplete; no variation read" if s is None
                else f"head seeds: {s['reading']}; gate holds for {s['confirmed']}")
    say(f"export {path} sha256 {common.file_sha256(path)}")
    return 0 if checks["passed"] else 3


def validation_rows_at(args: argparse.Namespace, commit: str, seed: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The rows of frozen (the observe jobs of step 0 at memory seed ``seed``) and of R-G, O-G and L-G run with that
    seed's memory; succeeded runs by arm."""

    import p2_gr as gr_driver
    from identity_revision import p2_gr_report as gr_report
    from identity_revision import p2_lg_validate as validate

    at = argparse.Namespace(p2_03b_out=args.p2_03b_out, out=args.gr_out, frozen_root=None, episode=None,
                            min_free_gib=30.0, level="private", head=None, set=validate.SET, memory_seed=seed)
    rows: list[dict[str, Any]] = []
    done: dict[str, int] = {}
    for job in gr_driver.base_jobs(at, commit):
        path = Path(job["released"]["frozen"])
        if replay.job_state(path) == "done":
            done[validate.CONTROL] = done.get(validate.CONTROL, 0) + 1
            rows.append(gr_report.job_row(common.load_json(path / replay.JOB_FILE), arm=validate.CONTROL))
    for arm in validate.ARMS:
        if arm == validate.CONTROL:
            continue
        for job in gr_driver.jobs_of(at, commit, "run", arm):
            path = Path(job["out"])
            if replay.job_state(path) == "done":
                done[arm] = done.get(arm, 0) + 1
                rows.append(gr_report.job_row(common.load_json(path / replay.JOB_FILE), arm=arm))
    return rows, done


ENDED = ("done", "failed", "corrupt")


def validation_pending(args: argparse.Namespace, commit: str, arms: tuple[str, ...]) -> dict[str, int]:
    """Jobs the read needs that have not ended (neither done nor failed), by step and arm: step 0 at seed 7 (and at
    the other memory seeds with ``--memory-seeds``), the caches and runs of ``arms``, the traces of frozen, R-G, O-G
    and L-G at both levels."""

    import p2_gr as gr_driver
    from identity_revision import p2_lg_validate as validate

    def at(**more: Any) -> argparse.Namespace:
        return argparse.Namespace(**{**dict(p2_03b_out=args.p2_03b_out, out=args.gr_out, frozen_root=None, episode=None,
                                            min_free_gib=30.0, level="private", head=None, set=validate.SET,
                                            memory_seed=validate.MEMORY_SEED), **more})

    out = Path(args.gr_out)
    houses = [j["episode_id"] for j in gr_driver.base_jobs(at(), commit)]
    paths: dict[str, list[Path]] = {}
    seeds = validate.MEMORY_SEEDS if args.memory_seeds else (validate.MEMORY_SEED,)
    for seed in seeds:
        paths[f"observe/s{seed}"] = [Path(j["released"]["frozen"]) for j in gr_driver.base_jobs(at(memory_seed=seed), commit)]
    for arm in arms:  # the directories of jobs_of, named without reading the observe specs a run job is built from
        if arm == validate.CONTROL:
            continue
        for step in ("cache", "run"):
            paths[f"{step}/{arm}"] = [gr_driver.job_dir(out, arm, h, validate.MEMORY_SEED, step) for h in houses]
    for seed in seeds[1:]:
        for arm in validate.ARMS:
            if arm != validate.CONTROL:
                paths[f"run/{arm}/s{seed}"] = [gr_driver.job_dir(out, arm, h, seed, "run") for h in houses]
    for arm in validate.ARMS:
        for level in gr_driver.LEVELS:
            paths[f"trace_{level}/{arm}"] = [Path(j["out"]) for j in gr_driver.jobs_of(at(level=level), commit, "trace", arm)]
    pending = {name: sum(1 for path in group if replay.job_state(path) not in ENDED) for name, group in paths.items()}
    return {name: n for name, n in pending.items() if n}


def cmd_report_validate(args: argparse.Namespace) -> int:
    """The validation read: mechanism checks, then the gate and readings of ``p2_lg_validate``; one export."""

    import p2_gr as gr_driver
    from identity_revision import p2_lg_confirm as confirm
    from identity_revision import p2_lg_validate as validate

    export_path = Path(args.export)
    if export_path.exists():  # the one-read rule (Section 9): the validation export is written once
        raise common.EntryRefusal(f"{export_path} exists; the validation read is written once")
    state = common.code_state()
    arms = (*validate.ARMS, *(validate.SEED_ARMS if args.seeds else ()))
    pending = validation_pending(args, state["commit"], arms)
    if pending:  # nothing is written before every job the read needs has ended
        raise common.EntryRefusal(f"jobs of the validation read have not ended: {pending}")
    released = argparse.Namespace(p2_03b_out=args.p2_03b_out, out=args.gr_out, frozen_root=None, episode=None,
                                  set=validate.SET)
    observe = gr_driver.base_jobs(released, state["commit"])
    identical: dict[str, bool | None] = {}
    for job in observe:
        path = Path(job["released"]["frozen"]) / replay.JOB_FILE
        identical[job["episode_id"]] = ((common.load_json(path).get("integrity") or {}).get("final_memory_identical")
                                        if path.is_file() else None)
    got = collect(args, state, arms=arms, learned=validate.ARMS, set_name=validate.SET,
                  summarised=tuple(a for a in arms if a != validate.CONTROL))
    lists = house_lists()
    checks = validate.mechanism_checks(
        houses_read=sorted(got["per_house"]), houses_registered=[job["episode_id"] for job in observe],
        houses_kept_out=[*lists["p2_dev"], *lists["p2_dev2"], *lists["train"], *lists["select"]], identical=identical,
        rows=got["rows"], frozen_traces_done=int(got["traces"][validate.CONTROL]["private"]["jobs"]),
        cache_summaries=got["summaries_by_arm"], runs_done=got["runs_done"])
    cache_counts: dict[str, dict[str, int]] = {}
    for arm, summaries in got["summaries_by_arm"].items():
        for summary in summaries:
            for key, n in summary["counts"].items():
                cache_counts.setdefault(arm, {})[key] = cache_counts.get(arm, {}).get(key, 0) + int(n)
    export: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "report_schema": validate.SCHEMA_VERSION, "code": state,
        "registration": "docs/reviews/2026-12-21_p2_sam2_lg_validation.md", "generated_utc": common.utc_now(),
        "reading": "validation, SAM 2.1, memory seed 7, head seed 7; read once (Section 9 of the registration)",
        "set": validate.SET, "houses": [job["episode_id"] for job in observe], "runs_done": got["runs_done"],
        "observe_identical": identical, "mechanism_checks": checks, "cache_counts": cache_counts,
        "traces": got["traces"], "per_house": got["per_house"]}
    if checks["passed"]:
        export["effects"] = validate.evaluate([row for row in got["rows"] if row["arm"] in validate.ARMS])
        if args.seeds:
            seeds_done = {arm: int(got["runs_done"].get(arm, 0)) for arm in validate.SEED_ARMS}
            complete = all(n == validate.HOUSES for n in seeds_done.values())
            export["seed_reading"] = confirm.seed_reading(got["rows"]) if complete else None
            export["seed_runs"] = seeds_done
        if args.memory_seeds:
            by_seed = {validate.MEMORY_SEED: [row for row in got["rows"] if row["arm"] in validate.ARMS]}
            seed_runs = {}
            for seed in validate.MEMORY_SEEDS[1:]:
                by_seed[seed], seed_runs[seed] = validation_rows_at(args, state["commit"], seed)
            complete = all(int(seed_runs[s].get(arm, 0)) == validate.HOUSES
                           for s in seed_runs for arm in validate.ARMS)
            export["memory_seed_reading"] = validate.memory_seed_reading(by_seed) if complete else None
            export["memory_seed_runs"] = seed_runs
    else:
        export["effects"] = None
        export["effects_withheld"] = "a mechanism check failed; the gate is not evaluated (ruling 88)"
    path = common.write_json(export_path, export)
    failed = [name for name, item in checks["checks"].items() if not item["passed"]]
    say(f"mechanism checks passed: {checks['passed']}" + (f" (failed: {failed})" if failed else ""))
    if export["effects"] is not None:
        g, n = export["effects"]["gate"], export["effects"]["node_reading"]
        for name, item in g["conditions"].items():
            say(f"{name}: mean {item['mean']:+.4f}, lower bound {item['lower_bound']:+.4f}, holds: {item['holds']}")
        say(f"validated: {g['validated']} {g['failed']}; node F1 against R-G: {n['mean']:+.4f} "
            f"(bound {n['lower_bound']:+.4f}), reading: {n['reading']}")
        if args.seeds:
            s = export["seed_reading"]
            say("head-seed arms incomplete; no variation read" if s is None
                else f"head seeds: {s['reading']}; gate holds for {s['confirmed']}")
        if args.memory_seeds:
            m = export["memory_seed_reading"]
            say("memory-seed runs incomplete; no memory-seed read" if m is None
                else f"memory seeds: {m['reading']}; gate holds for {m['gate_holds']}")
    say(f"export {path} sha256 {common.file_sha256(path)}")
    return 0 if checks["passed"] else 3


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pairs", help="the pair tables of the training and selection houses")
    p.add_argument("--data-root", required=True, help="root of vsmt_caches/, vsmt_outputs/ and vsmt_private/")
    p.add_argument("--out", required=True, help="L-G output root (outside Git)")
    p.add_argument("--frozen-root", required=True)
    p.add_argument("--role", action="append", choices=ROLES)
    p.add_argument("--episode", action="append", help="only these episodes (a trial)")
    p.add_argument("--workers", type=int, required=True, help="the slot granted on the shared host")
    p.add_argument("--per-worker-gib", type=float, default=2.0)
    p.add_argument("--min-free-gib", type=float, default=30.0)
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--allow-dirty", action="store_true")
    p.set_defaults(func=cmd_pairs)
    p = sub.add_parser("train", help="the pair heads, after the coverage check")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", action="append", type=int, help="only these seeds (default: all of p2_lg_head.SEEDS)")
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--allow-dirty", action="store_true")
    p.set_defaults(func=cmd_train)
    p = sub.add_parser("check", help="coverage and open-loop imitation on the selection houses")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("report", help="mechanism checks, registered reads, export")
    p.add_argument("--p2-03b-out", required=True)
    p.add_argument("--gr-out", required=True, help="GR output root, holding the R-G, O-G and L-G jobs")
    p.add_argument("--out", required=True, help="L-G output root (check.json)")
    p.add_argument("--export", required=True)
    p.add_argument("--diagnostic", action="store_true",
                   help="also export the comparisons, labelled diagnostic, when pre_run is the only failed check "
                        "(user ruling 2026-12-16)")
    p.set_defaults(func=cmd_report)
    p = sub.add_parser("check-c", help="L-G-c: the open loop at the calibrated threshold on the selection houses")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_check_c)
    p = sub.add_parser("report-c", help="L-G-c: mechanism checks, registered reads, export")
    p.add_argument("--p2-03b-out", required=True)
    p.add_argument("--gr-out", required=True, help="GR output root, holding the R-G, O-G, L-G and L-G-c jobs")
    p.add_argument("--out", required=True, help="L-G output root (check_c.json)")
    p.add_argument("--export", required=True)
    p.set_defaults(func=cmd_report_c)
    p = sub.add_parser("report-confirm", help="the P2-dev2 confirmation: mechanism checks, gate and readings, export")
    p.add_argument("--p2-03b-out", required=True, help="the P2-03b output root (its jobs/p2_03c_2/sam2/p2_dev2/)")
    p.add_argument("--gr-out", required=True, help="the confirmation output root of p2_gr.py --set p2_dev2")
    p.add_argument("--seeds", action="store_true", help="also read the arms L-G-s19 to L-G-s59 (the variation read)")
    p.add_argument("--export", required=True)
    p.set_defaults(func=cmd_report_confirm)
    p = sub.add_parser("report-validate", help="the validation read: mechanism checks, gate and readings, one export")
    p.add_argument("--p2-03b-out", required=True, help="the P2-03b output root (the preflight boundary only)")
    p.add_argument("--gr-out", required=True, help="the validation output root of p2_gr.py --set validation")
    p.add_argument("--seeds", action="store_true", help="also read the arms L-G-s19 to L-G-s59 (step 7)")
    p.add_argument("--memory-seeds", action="store_true", help="also read memory seeds 19, 31, 43, 59 (step 8)")
    p.add_argument("--export", required=True, help="written once; an existing file is refused")
    p.set_defaults(func=cmd_report_validate)
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
