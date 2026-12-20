#!/usr/bin/env python3
"""Missing-residual replay on P2-dev2: which moved objects the metric counts under frozen and L-G (diagnostic).

Asked for by the user on 2026-12-21 ("Code the replay", option A after LOG-354).  LOG-354 found about ten more moved
objects of 280 left at their old place under grouping and an attribution account in the transaction logs, without
the metric's own residual set.  This entry replays the released P2-dev2 runs of frozen and L-G with
``p2_mrr_replay_job.py`` to keep that set and what sits at each old place.  It reads no validation house (Section 9
of the validation registration) and changes no number of any registered read: every replay must reproduce its
released run's final memory and missing-residual counts, else it fails.

Houses: the P2-dev2 houses whose released frozen or L-G run counts at least one missing residual (17 on the
released runs).  Steps of ``run``, in order, each job in its own process, skipped when its receipt says succeeded:

1. ``cache``: the L-G cache of each house rebuilt by ``p2_gr_cache_job.py`` from its released cache spec, with only
   ``out``, ``cache``, ``job_id`` and ``our_commit`` changed (the released caches were removed on 2026-12-21);
2. ``frozen``: each released frozen run (P2-03c-2 ``observe``) replayed;
3. ``L-G``: each released L-G run replayed on the rebuilt cache (``--cache-from``/``--cache-to``).

``report`` reads every ``mrr_detail.json`` and writes one export, once.  Classes of a judged object
(``p2_mrr_replay_job.object_class``): ``residual``, ``near_unattributed`` (a present entity within delta_moved of
the old centroid holds evidence of the object but does not resolve to it) and ``near_clean``.  Reading, fixed
before the run, on the objects counted under L-G and not under frozen: ``attribution`` when more than half are
``near_unattributed`` under frozen, ``real`` when more than half are ``near_clean`` under frozen, else ``mixed``.
The objects counted under frozen and not under L-G are reported with their L-G classes, without a reading.  No
reading is written unless every job succeeded.

Output layout under ``--out`` (outside Git)::

  selection.json                   the houses and the counts that chose them
  cache/L-G/<episode>/             the rebuilt caches (removed on the user's word only)
  jobs/L-G/<episode>/cache/        cache job: job_spec.json, grouping.json(.gz), receipt.json
  jobs/<frozen|L-G>/<episode>/replay/   replay job: the run's outputs, mrr_detail.json, receipt.json
  log_<step>.json                  workers, jobs, exit status, in order

Examples (westc)::

  nice -n 19 python -X utf8 ops/p2/p2_mrr_replay.py run --out /root/autodl-tmp/p2-sam2-lgval/diag/mrr --workers 8
  python -X utf8 ops/p2/p2_mrr_replay.py report --out /root/autodl-tmp/p2-sam2-lgval/diag/mrr \\
      --export /root/autodl-tmp/p2-exports/p2_mrr_replay_sam2_<commit>.json
"""

from __future__ import annotations

import argparse
import collections
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402
import p2_mrr_replay_job as replay_job  # noqa: E402

SCHEMA_VERSION = "p2-mrr-replay-v1"
FROZEN_JOBS = Path("/root/autodl-tmp/p2_runs/p2-03b/jobs/p2_03c_2/sam2/p2_dev2")  # released P2-03c-2 runs, read only
LGCONF = Path("/root/autodl-tmp/p2-sam2-lgconf")  # the P2-dev2 confirmation's output root, read only
CACHE_JOB = HERE.parent / "p2_gr_cache_job.py"
REPLAY_JOB = HERE.parent / "p2_mrr_replay_job.py"
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
ARMS = ("frozen", "L-G")


def say(text: str) -> None:
    print(f"[p2-mrr {time.strftime('%H:%M:%S')}] {text}", flush=True)


def released_run(arm: str, episode: str, *, frozen_jobs: Path = FROZEN_JOBS, lgconf: Path = LGCONF) -> Path:
    return frozen_jobs / episode / "s7" / "observe" if arm == "frozen" else lgconf / "jobs" / arm / episode / "s7" / "run"


def select_houses(counts: Mapping[str, Mapping[str, int]]) -> list[str]:
    """The houses whose released frozen or L-G run counts at least one missing residual."""

    return sorted(ep for ep, row in counts.items() if any(int(row[arm]) > 0 for arm in ARMS))


def cache_spec(released: Mapping[str, Any], *, out: Path, cache: Path, commit: str) -> dict[str, Any]:
    """The released cache spec with only ``out``, ``cache``, ``job_id`` and ``our_commit`` changed."""

    if released.get("gr_arm") != "L-G":
        raise common.EntryRefusal(f"{released.get('job_id')} is not an L-G cache job")
    return {**released, "out": str(out), "cache": str(cache), "our_commit": commit, "job_id": f"mrr/{released['job_id']}"}


def reading(classes: Mapping[str, Mapping[str, str]]) -> dict[str, Any]:
    """``classes``: arm -> "<episode>/<key>" -> class.  The registered reading on the objects counted under L-G only."""

    keys = sorted(set(classes["frozen"]) | set(classes["L-G"]))
    lg_only = [k for k in keys if classes["L-G"].get(k) == "residual" and classes["frozen"].get(k) != "residual"]
    frozen_only = [k for k in keys if classes["frozen"].get(k) == "residual" and classes["L-G"].get(k) != "residual"]
    under_frozen = collections.Counter(classes["frozen"].get(k, "absent") for k in lg_only)
    under_lg = collections.Counter(classes["L-G"].get(k, "absent") for k in frozen_only)
    n = len(lg_only)
    if n and under_frozen["near_unattributed"] * 2 > n:
        verdict = "attribution"
    elif n and under_frozen["near_clean"] * 2 > n:
        verdict = "real"
    else:
        verdict = "mixed" if n else None
    both = [k for k in keys if classes["frozen"].get(k) == "residual" and classes["L-G"].get(k) == "residual"]
    return {"rule": "objects counted under L-G and not under frozen: attribution when more than half are "
                    "near_unattributed under frozen, real when more than half are near_clean, else mixed",
            "lg_only": lg_only, "lg_only_under_frozen": dict(under_frozen), "frozen_only": frozen_only,
            "frozen_only_under_lg": dict(under_lg), "both": both, "reading": verdict}


def _launch(command: list[str], log: Path) -> int:
    env = {**os.environ, **{name: "1" for name in THREADS}}
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as handle:
        return subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT, check=False).returncode


def _pool(name: str, jobs: list[dict[str, Any]], *, workers: int, out: Path, min_free_gib: float) -> dict[str, Any]:
    """Run ``jobs`` (``command``, ``dir``) on ``workers``; a job whose receipt says succeeded is kept; no job starts
    below ``min_free_gib`` free.  Writes ``log_<name>.json``."""

    status: dict[str, str] = {}
    todo = []
    for job in jobs:
        receipt = Path(job["dir"]) / "receipt.json"
        if receipt.is_file() and common.load_json(receipt).get("status") == "succeeded":
            status[job["dir"]] = "kept"
        elif receipt.is_file():
            status[job["dir"]] = "failed before"  # kept as it is; not run again here
        else:
            todo.append(job)
    say(f"{name}: {len(todo)} jobs on {min(workers, max(1, len(todo)))} workers ({len(jobs) - len(todo)} not run)")

    def one(job: dict[str, Any]) -> tuple[str, str]:
        if shutil.disk_usage(out).free / common.GIB < min_free_gib:
            return job["dir"], "not started (disk)"
        code = _launch(job["command"], Path(job["dir"]) / "driver.log")
        receipt = Path(job["dir"]) / "receipt.json"
        ok = code == 0 and receipt.is_file() and common.load_json(receipt).get("status") == "succeeded"
        say(f"{name}: {job['dir']}: {'succeeded' if ok else f'failed (exit {code})'}")
        return job["dir"], "succeeded" if ok else "failed"

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for directory, state in pool.map(one, todo):
            status[directory] = state
    log = {"schema_version": SCHEMA_VERSION, "step": name, "workers_requested": workers,
           "workers_used": min(workers, max(1, len(todo))), "finished_utc": common.utc_now(),
           "status": {d: status[d] for d in sorted(status)}}
    common.write_json(out / f"log_{name}.json", log)
    bad = sorted(d for d, s in status.items() if s not in ("kept", "succeeded"))
    say(f"{name}: complete {not bad}; " + str(dict(collections.Counter(status.values()))))
    return {"complete": not bad, "bad": bad}


def cmd_run(args: argparse.Namespace) -> int:
    out = Path(args.out)
    state = common.code_state()
    if state["dirty"] and not args.allow_dirty:
        raise common.EntryRefusal("the checkout is dirty")
    counts: dict[str, dict[str, int]] = {}
    for episode in sorted(os.listdir(LGCONF / "jobs" / "L-G")):
        counts[episode] = {arm: int(common.load_json(released_run(arm, episode) / "p2_job.json")["first_paper"]["report"]
                                    ["missing_residual_rate"]["residual"]) for arm in ARMS}
    houses = select_houses(counts)
    if args.episode:
        houses = [h for h in houses if h in set(args.episode)]
    out.mkdir(parents=True, exist_ok=True)
    common.write_json(out / "selection.json", {"schema_version": SCHEMA_VERSION, "rule": select_houses.__doc__.strip(),
                                               "houses": houses, "counts": {h: counts[h] for h in houses},
                                               "partial": bool(args.episode), "code": state})
    say(f"{len(houses)} houses: frozen residuals {sum(counts[h]['frozen'] for h in houses)}, "
        f"L-G {sum(counts[h]['L-G'] for h in houses)}")
    py = sys.executable
    cache_jobs = []
    for episode in houses:
        directory = out / "jobs" / "L-G" / episode / "cache"
        if not (directory / "receipt.json").is_file():
            released = common.load_json(LGCONF / "jobs" / "L-G" / episode / "s7" / "cache" / "job_spec.json")
            directory.mkdir(parents=True, exist_ok=True)
            common.write_json(directory / "job_spec.json", cache_spec(
                released, out=directory, cache=out / "cache" / "L-G" / episode, commit=state["commit"]))
        cache_jobs.append({"dir": str(directory), "command": [py, "-X", "utf8", str(CACHE_JOB), "--spec",
                                                               str(directory / "job_spec.json")]})
    frozen_jobs = [{"dir": str(out / "jobs" / "frozen" / ep / "replay"),
                    "command": [py, "-X", "utf8", str(REPLAY_JOB), "--released", str(released_run("frozen", ep)),
                                "--out", str(out / "jobs" / "frozen" / ep / "replay")]} for ep in houses]
    first = _pool("cache_and_frozen", cache_jobs + frozen_jobs, workers=args.workers, out=out,
                  min_free_gib=args.min_free_gib)
    ready = [ep for ep in houses if str(out / "jobs" / "L-G" / ep / "cache") not in first["bad"]]
    lg_jobs = [{"dir": str(out / "jobs" / "L-G" / ep / "replay"),
                "command": [py, "-X", "utf8", str(REPLAY_JOB), "--released", str(released_run("L-G", ep)),
                            "--out", str(out / "jobs" / "L-G" / ep / "replay"),
                            "--cache-from", str(LGCONF / "cache" / "L-G"), "--cache-to", str(out / "cache" / "L-G")]}
               for ep in ready]
    second = _pool("lg_replay", lg_jobs, workers=args.workers, out=out, min_free_gib=args.min_free_gib)
    return 0 if first["complete"] and second["complete"] and len(ready) == len(houses) else 1


def cmd_report(args: argparse.Namespace) -> int:
    out, export = Path(args.out), Path(args.export)
    if export.exists():
        raise common.EntryRefusal(f"{export} exists; the replay read is written once")
    selection = common.load_json(out / "selection.json")
    if selection["partial"]:
        raise common.EntryRefusal("the selection was a partial run (--episode)")
    houses = selection["houses"]
    details: dict[str, dict[str, Any]] = {arm: {} for arm in ARMS}
    missing = []
    for arm in ARMS:
        for episode in houses:
            directory = out / "jobs" / arm / episode / "replay"
            receipt = directory / "receipt.json"
            if not receipt.is_file() or common.load_json(receipt).get("status") != "succeeded":
                missing.append(str(directory))
                continue
            details[arm][episode] = common.load_json(directory / replay_job.DETAIL_FILE)
    caches = {}
    for episode in houses:
        grouping = out / "jobs" / "L-G" / episode / "cache" / "grouping.json"
        caches[episode] = bool(grouping.is_file() and common.load_json(grouping).get("checks_passed"))
    checks = {"replays_succeeded": {"passed": not missing, "missing": missing},
              "caches_checked": {"passed": all(caches.values()), "failed": sorted(e for e, ok in caches.items() if not ok)}}
    passed = all(item["passed"] for item in checks.values())
    classes = {arm: {f"{ep}/{key}": cls for ep, d in details[arm].items() for key, cls in d["classes"].items()}
               for arm in ARMS}
    totals = {arm: dict(collections.Counter(classes[arm].values())) for arm in ARMS}
    result = {"schema_version": SCHEMA_VERSION, "code": common.code_state(), "generated_utc": common.utc_now(),
              "houses": houses, "checks": checks, "passed": passed, "totals": totals,
              "reading": reading(classes) if passed else None, "details": details}
    path = common.write_json(export, result)
    say(f"checks passed: {passed}; totals {totals}")
    if passed:
        r = result["reading"]
        say(f"L-G only {len(r['lg_only'])}: under frozen {r['lg_only_under_frozen']}; reading: {r['reading']}")
        say(f"frozen only {len(r['frozen_only'])}: under L-G {r['frozen_only_under_lg']}; both {len(r['both'])}")
    say(f"export {path} sha256 {common.file_sha256(path)}")
    return 0 if passed else 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="rebuild the L-G caches and replay frozen and L-G")
    p.add_argument("--out", required=True, help="output root (outside Git)")
    p.add_argument("--workers", type=int, required=True, help="the cap on the pool (the granted slot)")
    p.add_argument("--episode", action="append", help="only these houses (a trial; the report refuses it)")
    p.add_argument("--min-free-gib", type=float, default=30.0, help="no job starts below this free disk")
    p.add_argument("--allow-dirty", action="store_true")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("report", help="the classes and the reading; one export")
    p.add_argument("--out", required=True)
    p.add_argument("--export", required=True, help="written once; an existing file is refused")
    p.set_defaults(func=cmd_report)
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
