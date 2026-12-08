#!/usr/bin/env python3
"""P2-03c: constrained repair after B1 (planned; reviewed before it runs, D-059).

Registered in docs/DECISIONS.md, "Ruling on 2026-12-08: P2-03c, constrained repair after B1"; the constants are in
``configs/p2/p2_03c_protocol.json``, ``identity_revision.p2_03c_candidates`` and ``identity_revision.p2_03c_reading``.
This file holds P2-03c-1, the mechanism check M1 on P2-dev.  The subcommands of P2-03c-2 (``ceilings``, ``og``,
``gate`` on P2-dev2) are delivery 2 and do not exist yet.

Subcommands, in order; each refuses until what it depends on exists:

  m1 --front-end F
        replays every ``T_B1`` job of F under the archived rule of the revision round (seed 7) with the M1 reading
        attached (``ops/p2/p2_03c_job.py``, one process each); refuses unless every stored job of that set is done
        -> <out>/jobs/p2_03c_m1/F/p2_dev/<episode>/s7/T_B1-<init>-archived
  m1-report --front-end F [--export]
        the pooled M1 reading of F and its rules: G is included when it adds at least 0.05 to ``a``; F proceeds to
        P2-03c-2 when ``a`` is at least its line (instance 0.10, SAM 2.1 0.39); on SAM 2.1, CF is built when its
        recall and precision are at least 0.88 and 0.5.  Refuses until every M1 job of F is done, so the check is
        read once.  -> <out>/steps/p2_03c_m1_F.json; exit 0 the front end proceeds, 3 it stops

The jobs, the worker count and the job states are those of ``p2_03b.run_jobs``; its pool starts the script named by
``p2_03b.JOB_SCRIPT``, which ``m1`` points at ``p2_03c_job.py`` for this process.  Readers refuse any path containing
``/test/`` or ``s3-05-run``.  Exit 2: refused.

    python ops/p2/p2_03c.py m1 --front-end instance --frozen-root <dea8c20 worktree>
    python ops/p2/p2_03c.py m1-report --front-end instance --export
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)
import p2_02_replay as replay  # noqa: E402  (job_state)
import p2_03b as stage  # noqa: E402  (context, arm_job, run_jobs, steps)
import p2_03b_revision as revision_entry  # noqa: E402  (the stored job set and its settings)
import p2_03c_job as m1_job  # noqa: E402  (JOB_FILE)

CONFIG_PATH = common.ROOT / "configs" / "p2" / "p2_03c_protocol.json"
JOB_SCRIPT = HERE.parent / "p2_03c_job.py"
READER = "p2_03c"
SCHEMA_VERSION = "p2-03c-protocol-v1"


def say(text: str) -> None:
    print(f"[p2-03c] {text}", flush=True)


def load_config() -> dict[str, Any]:
    from identity_revision import p2_03c_reading as m1

    config = common.load_json(CONFIG_PATH)
    if config.get("schema_version") != SCHEMA_VERSION:
        raise common.EntryRefusal(f"{CONFIG_PATH.name}: schema {config.get('schema_version')}")
    try:
        m1.validate_protocol(config)
    except ValueError as exc:
        raise common.EntryRefusal(f"{CONFIG_PATH.name} differs from the registered constants: {exc}") from exc
    return config


def m1_jobs(ctx: dict[str, Any], config: dict[str, Any], front: str) -> list[dict[str, Any]]:
    """The M1 job specs of one front end: each stored ``T_B1`` archived job of the revision round, replayed."""

    from identity_revision import p2_03c_reading as m1

    revision_config = revision_entry.load_config()
    found = revision_entry.settings(ctx, revision_config, front)
    if len(found["episodes"]) != int(config["m1"]["episodes"][front]):
        raise common.EntryRefusal(f"{len(found['episodes'])} P2-dev episodes of {front}, not {config['m1']['episodes'][front]}")
    stored = {job["episode_id"]: job for job in
              revision_entry.revision_jobs(ctx, revision_config, front, arm=m1.JOB["arm"], variant=m1.JOB["variant"])}
    args = ctx["args"]
    jobs = []
    for episode, frames in found["episodes"].items():
        job = stage.arm_job(
            ctx, phase=config["m1"]["phase"], front=front, split="p2_dev", episode=episode, frames=frames,
            seed=stage.DEV_SEED, arm=m1.JOB["arm"], types=None, s1_mode=found["s1_mode"], hc_cell=None, hc_tau=None,
            initialisation=found["initialisation"], label_rows=True, reading=False,
            side_file=stage.side_file(args, front, "p2_dev", episode), tag=f"{found['initialisation']}-{m1.JOB['variant']}")
        job["revision"] = {"variant": m1.JOB["variant"]}
        job["reference_job"] = stored[episode]["out"]
        jobs.append(job)
    return jobs


def cmd_m1(args: argparse.Namespace) -> int:
    config = load_config()
    ctx = stage.context(args)
    front = args.front_end
    jobs = m1_jobs(ctx, config, front)
    missing = [job["reference_job"] for job in jobs if replay.job_state(Path(job["reference_job"])) != "done"]
    if missing:
        raise common.EntryRefusal(f"{len(missing)} stored T_B1 jobs of {front} are not done, e.g. {missing[:2]}")
    stage.JOB_SCRIPT = JOB_SCRIPT  # the pool of p2_03b.run_jobs starts this script (module docstring)
    receipt = stage.run_jobs(ctx, jobs, step=f"p2_03c_m1_{front}")
    return 0 if receipt["complete"] else 1


def cmd_m1_report(args: argparse.Namespace) -> int:
    from identity_revision import p2_03c_reading as m1

    config = load_config()
    ctx = stage.context(args)
    if args.export and ctx["state"]["dirty"]:
        raise common.EntryRefusal("no export from a dirty checkout")
    front, out = args.front_end, Path(args.out)
    jobs = m1_jobs(ctx, config, front)
    common.refuse_paths([job["out"] for job in jobs], reader=READER)
    missing = [job["job_id"] for job in jobs if replay.job_state(Path(job["out"])) != "done"]
    if missing:  # the check is read once: nothing is read before every job is done
        raise common.EntryRefusal(f"{len(missing)} M1 jobs of {front} are not done, e.g. {missing[:2]}")
    readings, inputs, commits = {}, {}, set()
    for job in sorted(jobs, key=lambda j: j["episode_id"]):
        folder = Path(job["out"])
        body = common.load_json(folder / m1_job.JOB_FILE)
        found = (body.get("arm"), body.get("front_end"), body.get("episode_id"), int(body.get("seed", -1)),
                 (body.get("revision") or {}).get("variant"), body["reproduction"]["reference_job"])
        wanted = (m1.JOB["arm"], front, job["episode_id"], stage.DEV_SEED, m1.JOB["variant"], job["reference_job"])
        if found != wanted:
            raise common.EntryRefusal(f"{job['job_id']}: the job file is {found}, not {wanted}")
        if not (body["reproduction"]["final_memory_identical"] and body["reproduction"]["decisions_identical"]):
            raise common.EntryRefusal(f"{job['job_id']}: the replay is not the stored job")
        receipt = common.load_json(folder / "receipt.json")
        commits.add(receipt["code_commit"])
        readings[job["episode_id"]] = body["reading"]
        inputs[job["episode_id"]] = {"job": job["out"], "receipt_sha256": common.file_sha256(folder / "receipt.json"),
                                     "reference_job": job["reference_job"]}
    if len(commits) != 1:
        raise common.EntryRefusal(f"the M1 jobs of {front} ran at several commits: {sorted(commits)}")
    summary = m1.summarise(readings)
    try:
        ruled = m1.decision(summary, cf_line_quantity=config["m1"]["cf_line_quantity"])
    except ValueError as exc:
        raise common.EntryRefusal(f"the M1 rules cannot be read: {type(exc).__name__}: {exc}") from exc
    body = {"check": "P2-03c-1, mechanism check M1 (open loop, design set)", "decision": config["decision"],
            "code": ctx["state"], "jobs_commit": sorted(commits)[0], "config_sha256": common.file_sha256(CONFIG_PATH),
            "written_utc": common.utc_now(), "front_end": front, "set": config["m1"]["set"], "seed": stage.DEV_SEED,
            "episodes": len(readings), "rules": ruled, "proceeds": ruled["proceeds"], "summary": summary,
            "inputs": inputs,
            "note": "read on the T_B1 trajectory under the archived rule; P2-dev is a design set and no reading on it "
                    "is confirmatory"}
    path = stage.step_path(out, f"p2_03c_m1_{front}")
    common.write_json(path, body)
    say(f"{front}: a(F) {ruled['a_f']:.4f}, a(F+G) {ruled['a_f_with_g']:.4f}, G included {ruled['g_included']}; "
        f"a {ruled['a']:.4f} against {ruled['a_min']:.2f}: proceeds {ruled['proceeds']}"
        + (f"; CF {ruled['cf']['quantity']} {ruled['cf']['recall']:.4f}, precision {ruled['cf']['precision']:.4f}: "
           f"built {ruled['cf']['built']}" if ruled["cf"] else "") + f"; wrote {path}")
    if args.export:
        target = common.ROOT / "results" / f"p2_03c_m1_{front}_{str(ctx['state']['commit'])[:7]}.json"
        shutil.copyfile(path, target)
        say(f"exported {target} (sha256 {common.file_sha256(target)})")
    return 0 if ruled["proceeds"] else 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("m1", cmd_m1), ("m1-report", cmd_m1_report)):
        p = sub.add_parser(name)
        p.add_argument("--data-root", default="/root/autodl-tmp")
        p.add_argument("--out", default="/root/autodl-tmp/p2_runs/p2-03b")
        p.add_argument("--frozen-root", help="clean detached worktree of the frozen commit (jobs)")
        p.add_argument("--front-end", choices=stage.FRONT_ENDS, required=True)
        p.add_argument("--workers", type=int, help="cap the derived worker count")
        p.add_argument("--allow-dirty", action="store_true", help="a dry check on a dirty checkout (no export)")
        if name == "m1":
            p.add_argument("--retry-failed", action="store_true")
            p.add_argument("--min-free-gib", type=float, default=20.0)
        else:
            p.add_argument("--export", action="store_true", help="copy the step file to results/")
        p.set_defaults(func=func)
    args = parser.parse_args(argv)
    if args.command == "m1" and not args.frozen_root:
        parser.error("m1 needs --frozen-root")
    try:
        return int(args.func(args))
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
