#!/usr/bin/env python3
"""P2-03b diagnosis D-B1 (planned; descriptive): the OG run on P2-dev and the reading of the T-B1 ceiling jobs.

Registered in docs/DECISIONS.md, "Ruling on 2026-12-07: C-B1 fails on instance", item "Diagnosis D-B1"; the
configuration is ``configs/p2/p2_03b_d_b1.json`` and the pure core ``identity_revision.p2_03b_d_b1``.

Subcommands (all under the P2-03b output root ``--out``):

- ``og-run``: the 60 P2-dev instance OG jobs (seed 7) with the P2-02 job code, under ``<out>/d_b1/og``.  Refused
  unless every guarded P2-02 file is byte-identical to the commit P2-02 ran at (5d5da89), the checkout is clean, and
  the frozen worktree passes ``p2_02_replay.preflight``.  ``--plan`` prints the jobs and the sizing and runs nothing.
  Resume as in P2-02: done jobs are kept, interrupted ones set aside, failed ones blocked unless ``--retry-failed``.
  Receipt ``<out>/steps/d_b1_og_run.json``.
- ``read --front-end F``: the D-B1 reading of the ``T_B1-<init>`` ceiling jobs of front end F (one process per
  episode).  On the instance front end also the headline (OG, T-B1 and frozen IDF1 and node F1; needs the OG jobs and
  ``--p2-02-out``) and the OG edit journal.  Writes ``<out>/steps/d_b1_<F>.json`` and per-episode details under
  ``<out>/d_b1/<F>/``; ``--export`` copies the step file unchanged to ``results/p2_03b_d_b1_<F>_<commit7>.json``.
  Exit 0, or 3 when a consistency check fails (the step file is written either way), 1 when an episode fails.

Workers (read): min(episodes, vCPU - 2, floor((memory - 8 GiB) / per worker)), per worker from the configuration;
each worker records its peak RSS.  Reads only P2-dev (train roots); no validation, ``test/*`` or ``s3-05-run/*`` path.
Nothing is deleted.
"""

from __future__ import annotations

import argparse
import copy
import shutil
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)
import p2_02_replay as replay  # noqa: E402  (protocol, build_jobs, run_pool, worker_count, preflight, job_state)
import p2_03b as stage  # noqa: E402  (protocol, episodes, steps, frozen P2-dev rows)

CONFIG_PATH = common.ROOT / "configs" / "p2" / "p2_03b_d_b1.json"
READER = "p2_03b_d_b1"
JOB_FILES = ("history.json.gz", "candidates.json.gz", "labels.json.gz", "decisions.json.gz")


def say(text: str) -> None:
    print(f"[d-b1] {text}", flush=True)


def load_config() -> dict[str, Any]:
    config = common.load_json(CONFIG_PATH)
    if config.get("schema_version") != "p2-03b-d-b1-v1":
        raise common.EntryRefusal(f"{CONFIG_PATH.name}: schema {config.get('schema_version')} is not p2-03b-d-b1-v1")
    return config


# --------------------------------------------------------------------------
# og-run
# --------------------------------------------------------------------------

def guard(config: dict[str, Any], *, cwd: Path = common.ROOT) -> dict[str, Any]:
    """Every guarded file's blob at HEAD equals its blob at the guard commit (Git object IDs, so line endings of the
    working tree do not matter); the checkout must also be clean (checked by the caller)."""

    def blob(revision: str, path: str) -> str | None:
        try:
            return common.git("rev-parse", f"{revision}:{path}", cwd=cwd)
        except subprocess.CalledProcessError:  # the file does not exist at that revision
            return None

    commit = config["og"]["guard_commit"]
    differing, rows = [], []
    for path in config["og"]["guard_files"]:
        ours, theirs = blob("HEAD", path), blob(commit, path)
        rows.append({"path": path, "blob": ours, "same": ours == theirs})
        if ours is None or ours != theirs:
            differing.append(path)
    if differing:
        raise common.EntryRefusal(f"P2-02 files differ from {commit[:7]}: {differing}")
    return {"guard_commit": commit, "files": rows}


def og_jobs(config: dict[str, Any], protocol: dict[str, Any], args: argparse.Namespace, commit: str | None) -> list[dict[str, Any]]:
    """The P2-02 job specs of the OG reading, under ``<out>/<og out_subdir>``."""

    reading = dict(config["og"]["reading"])
    if (reading["set"], reading["front_end"], reading["variants"], reading["primary"]) != ("p2_dev", "instance", ["OG"], False):
        raise common.EntryRefusal("the D-B1 OG reading must be p2_dev/instance, variant OG, not primary")
    local = copy.deepcopy(protocol)
    local["readings"] = [reading]
    job_args = argparse.Namespace(data_root=args.data_root, out=str(Path(args.out) / config["og"]["out_subdir"]),
                                  frozen_root=args.frozen_root, t2_dest=None)
    jobs = replay.build_jobs(local, job_args, commit)
    if len(jobs) != int(protocol["inputs"]["episodes"]["p2_dev"]["episodes"]):
        raise common.EntryRefusal(f"{len(jobs)} OG jobs, not one per P2-dev episode")
    for job in jobs:
        common.refuse_paths(job["read_paths"], reader=READER)
    return jobs


def cmd_og_run(args: argparse.Namespace) -> int:
    config = load_config()
    protocol = replay.load_protocol()
    state = common.code_state()
    if state["dirty"] and not args.plan:
        raise common.EntryRefusal("tracked files differ from HEAD; commit first (--plan may run dirty)")
    guarded = guard(config)
    jobs = og_jobs(config, protocol, args, state["commit"])
    out = Path(args.out) / config["og"]["out_subdir"]
    sizing = replay.worker_count(common.resources(), per_worker_gib=float(config["og"]["estimate"]["per_worker_gib"]),
                                 protocol=protocol, jobs=len(jobs))
    workers = min(sizing["workers"], args.workers) if args.workers else sizing["workers"]
    states: dict[str, int] = {}
    for job in jobs:
        name = replay.job_state(Path(job["out"]))
        states[name] = states.get(name, 0) + 1
    estimate = config["og"]["estimate"]
    longest = max(int(j["frames"]) for j in jobs) * float(estimate["cpu_seconds_per_frame"]) / 3600.0
    wall = max(float(estimate["cpu_hours"]) / max(1, workers), longest)  # the largest episode bounds the wall time
    say(f"{len(jobs)} OG jobs under {out}; states {states}; {workers} workers (cpu {sizing['requested_cpu_workers']}, "
        f"memory cap {sizing['memory_cap']}); estimate {estimate['cpu_hours']} CPU-h, at least {wall:.1f} h wall "
        f"(longest episode {longest:.1f} h)")
    if args.plan:
        return 0
    frozen_head = replay.preflight(protocol, argparse.Namespace(frozen_root=args.frozen_root, data_root=args.data_root,
                                                                out=str(out), t2_dest=None))
    log: dict[str, Any] = {"step": "D-B1 OG run", "code": state, "frozen_code": frozen_head, "guard": guarded,
                           "config_sha256": common.file_sha256(CONFIG_PATH), "started_utc": common.utc_now(),
                           "jobs": len(jobs), "sizing": {**sizing, "workers_used": workers, "workers_cap": args.workers},
                           "merge_order": protocol["merge_order"]}
    pool = replay.run_pool(jobs, workers=workers, retry_failed=args.retry_failed, min_free_gib=args.min_free_gib, out=out)
    status = {j["job_id"]: replay.job_state(Path(j["out"])) for j in jobs}
    log.update({"pool": pool, "finished_utc": common.utc_now(), "complete": all(v == "done" for v in status.values()),
                "states": {name: sum(1 for v in status.values() if v == name) for name in sorted(set(status.values()))}})
    common.write_json(stage.step_path(Path(args.out), "d_b1_og_run"), log)
    say(f"complete: {log['complete']} {log['states']}")
    return 0 if log["complete"] else 1


# --------------------------------------------------------------------------
# read
# --------------------------------------------------------------------------

def _peak_rss_mib() -> float | None:
    try:
        import resource
    except ImportError:  # not on Linux
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def read_episode(task: dict[str, Any]) -> dict[str, Any]:
    """One worker: the episode's T-B1 files, its reading (written to ``detail``) and its summary."""

    from identity_revision import p2_03b_d_b1 as d_b1

    try:
        job = Path(task["job"])
        files = {name: common.load_json_gz(job / name) for name in JOB_FILES}
        reading = d_b1.classify_job(files["history.json.gz"], files["candidates.json.gz"], files["labels.json.gz"],
                                    files["decisions.json.gz"], s1_mode=task["s1_mode"])
        common.write_json_gz(Path(task["detail"]), reading)
        return {"episode": task["episode"], "status": "ok", "summary": d_b1.summarise({task["episode"]: reading}),
                "reading": reading, "peak_rss_mib": _peak_rss_mib()}
    except Exception as exc:  # recorded per episode; the step reports it
        return {"episode": task["episode"], "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=8), "peak_rss_mib": _peak_rss_mib()}


def t_b1_jobs(out: Path, front: str, episodes: list[str], init: str) -> dict[str, Path]:
    jobs = {episode: out / "jobs" / "ceilings" / front / "p2_dev" / episode / f"s{stage.DEV_SEED}" / f"T_B1-{init}"
            for episode in episodes}
    missing = [str(path) for path in jobs.values() if replay.job_state(path) != "done"]
    if missing:
        raise common.EntryRefusal(f"{len(missing)} T_B1-{init} jobs of {front} are not done, e.g. {missing[:2]}")
    common.refuse_paths([str(p) for p in jobs.values()], reader=READER)
    return jobs


def job_settings(jobs: dict[str, Path]) -> dict[str, Any]:
    """The s1 mode and initialisation the jobs ran with (from their own job_spec.json; all must agree)."""

    seen = {(common.load_json(p / "job_spec.json")["s1_mode"], common.load_json(p / "job_spec.json")["initialisation"],
             common.load_json(p / "job_spec.json")["arm"]) for p in jobs.values()}
    if len(seen) != 1:
        raise common.EntryRefusal(f"the T_B1 jobs disagree on (s1_mode, initialisation, arm): {sorted(seen)}")
    s1_mode, init, arm = seen.pop()
    if arm != "T_B1":
        raise common.EntryRefusal(f"the jobs are arm {arm}, not T_B1")
    return {"s1_mode": s1_mode, "initialisation": init}


def headline_rows(ctx: dict[str, Any], config: dict[str, Any], t_b1: dict[str, Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Frozen, OG and T-B1 rows of the instance P2-dev episodes, and the OG edit journal."""

    from identity_revision import p2_03b_d_b1 as d_b1
    from identity_revision import p2_03b_report as report

    args = ctx["args"]
    og = og_jobs(config, ctx["p02"], args, None)
    missing = [job["job_id"] for job in og if replay.job_state(Path(job["out"])) != "done"]
    if missing:
        raise common.EntryRefusal(f"{len(missing)} OG jobs are not done (run og-run first), e.g. {missing[:2]}")
    rows = stage.frozen_dev_rows(ctx)
    journals = []
    for job in sorted(og, key=lambda j: j["episode_id"]):
        rows.append(report.job_row(common.load_json(Path(job["out"]) / replay.JOB_FILE), arm="OG"))
        history = common.load_json_gz(Path(job["out"]) / "history.json.gz")
        journals.append(d_b1.edit_journal(history.get("oracle_edits_by_tick") or {}))
    for path in t_b1.values():
        rows.append(report.job_row(common.load_json(path / "p2_job.json"), arm="T_B1"))
    return rows, d_b1.sum_journals(journals)


def cmd_read(args: argparse.Namespace) -> int:
    from identity_revision import p2_03b_d_b1 as d_b1

    config = load_config()
    ctx = stage.context(args)
    front = args.front_end
    out = Path(args.out)
    init = stage.require_step(out, "checks_b1")["initialisation"]["chosen"]
    episodes = sorted(stage.episodes(ctx, front, "p2_dev"))
    jobs = t_b1_jobs(out, front, episodes, init)
    settings = job_settings(jobs)
    detail_root = out / "d_b1" / front
    info = common.resources()
    per_worker = float(config["read"]["per_worker_gib"])
    cpu = common.cpu_workers(info)
    memory = common.memory_workers(info, reserve_gib=8.0, per_worker_gib=per_worker)
    workers = max(1, min(len(episodes), cpu, memory or cpu))
    if args.workers:
        workers = min(workers, args.workers)
    say(f"{front}: {len(episodes)} T_B1-{init} jobs, s1_mode {settings['s1_mode']}, {workers} workers")
    tasks = [{"episode": e, "job": str(jobs[e]), "detail": str(detail_root / f"{e}.json.gz"), "s1_mode": settings["s1_mode"]}
             for e in episodes]
    results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(read_episode, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            results[result["episode"]] = result
            say(f"{result['episode']}: {result['status']} [{len(results)}/{len(tasks)}]"
                + (f" -- {result['error']}" if result.get("error") else ""))
    failed = sorted(e for e, r in results.items() if r["status"] != "ok")
    readings = {e: results[e].pop("reading") for e in episodes if results[e]["status"] == "ok"}
    body: dict[str, Any] = {
        "step": f"D-B1 read {front}", "code": ctx["state"], "config_sha256": common.file_sha256(CONFIG_PATH),
        "written_utc": common.utc_now(), "front_end": front, "set": "p2_dev", "seed": stage.DEV_SEED,
        "jobs": {"pattern": config["t_b1"]["jobs"], "initialisation": init, **settings, "episodes": len(episodes)},
        "workers": {"requested_cpu_workers": cpu, "memory_cap": memory, "per_worker_gib": per_worker, "workers": workers,
                    "workers_cap": args.workers, "resources": info, "order": "episode ID (merge order)",
                    "peak_rss_mib": {e: results[e].get("peak_rss_mib") for e in episodes}},
        "episodes": {e: {"status": results[e]["status"], **({"error": results[e]["error"]} if results[e].get("error") else {}),
                         **({"summary": results[e]["summary"]} if results[e]["status"] == "ok" else {})} for e in episodes},
        "failed": failed,
        "summary": d_b1.summarise(readings) if readings else None,
        "trajectory_note": config["trajectory_note"],
    }
    if front == config["headline_front_end"]:
        rows, journal = headline_rows(ctx, config, jobs)
        body["headline"] = d_b1.headline(rows)
        body["og_journal"] = journal
    else:
        body["headline"] = None
        body["headline_note"] = f"the headline is read on {config['headline_front_end']} only; on {front} OG was not run"
    path = stage.step_path(out, f"d_b1_{front}")
    common.write_json(path, body)
    passed = bool(body["summary"] and body["summary"]["consistency"]["passed"])
    say(f"{front}: {len(readings)} episodes read, {len(failed)} failed, consistency passed {passed}; wrote {path}")
    if args.export:
        target = common.ROOT / "results" / f"p2_03b_d_b1_{front}_{str(ctx['state']['commit'])[:7]}.json"
        shutil.copyfile(path, target)
        say(f"exported {target} (sha256 {common.file_sha256(target)})")
    if failed:
        return 1
    return 0 if passed else 3


# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("og-run", cmd_og_run), ("read", cmd_read)):
        p = sub.add_parser(name)
        p.add_argument("--data-root", default="/root/autodl-tmp")
        p.add_argument("--out", default="/root/autodl-tmp/p2_runs/p2-03b")
        p.add_argument("--frozen-root", help="clean detached worktree of the frozen commit (og-run)")
        p.add_argument("--p2-02-out", help="the P2-02 output root (frozen P2-dev rows; read on instance)")
        p.add_argument("--workers", type=int, help="cap the derived worker count")
        p.add_argument("--allow-dirty", action="store_true", help="read only: a dry check on a dirty checkout")
        if name == "og-run":
            p.add_argument("--plan", action="store_true", help="print the jobs and the sizing, run nothing")
            p.add_argument("--retry-failed", action="store_true")
            p.add_argument("--min-free-gib", type=float, default=20.0)
        else:
            p.add_argument("--front-end", choices=stage.FRONT_ENDS, required=True)
            p.add_argument("--export", action="store_true", help="copy the step file to results/")
        p.set_defaults(func=func)
    args = parser.parse_args(argv)
    if args.command == "og-run" and not args.plan and not args.frozen_root:
        parser.error("og-run needs --frozen-root")
    try:
        return int(args.func(args))
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
