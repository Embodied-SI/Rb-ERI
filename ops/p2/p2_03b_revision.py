#!/usr/bin/env python3
"""P2-03b amendment R1: the B1 execution revision on P2-dev (planned; reviewed before it runs, D-059).

Registered in docs/DECISIONS.md, "Ruling on 2026-12-07: one B1 execution revision round; P2-03b-P amendment R1";
the constants are in ``configs/p2/p2_03b_revision.json`` and ``identity_revision.p2_03b_revision``.  The jobs are
``ops/p2/p2_03b_job.py`` jobs whose spec names a revision; ``ops/p2/p2_03b.py`` is not changed and no registered job
directory is reused: every job of this entry lies under ``<out>/jobs/revision/``.

Subcommands, in order; each refuses until what it depends on exists:

  ceilings --front-end F --variant archived|revivable
        T_B1 on every P2-dev episode of F under the variant (seed 7, the chosen successor initialisation, the s1 mode
        of the registered ceilings) -> <out>/jobs/revision/F/p2_dev/<episode>/s7/T_B1-<init>-<variant>
  og --front-end F
        OG under the archived rule (``p2_03b_revision.ArchivingOracleObserver``), same initialisation
        -> <out>/jobs/revision/F/p2_dev/<episode>/s7/OG-<init>-archived
  gate --front-end F [--export]
        C-B1 on the gate variant (archived): T_B1 minus frozen IDF1 at the registered line of F (instance +0.05,
        SAM 2.1 +0.088; lower bound > 0).  Reported beside it, not gating: the revivable variant, OG under the
        archived rule, and the registered ceiling of F.  -> <out>/steps/revision_gate_F.json; exit 0 passed, 3 failed
  d-b1 --front-end F --variant V [--export]
        the D-B1 classes of the revised T_B1 jobs with lineages, splits per lineage, the second pass and the MERGE
        misses by condition -> <out>/steps/revision_d_b1_F_V.json; exit 3 when the consistency check fails

Reading order (ruling item D5).  ``gate`` and ``d-b1`` read nothing until the configuration names the ruling on the
primary front end (``primary_front_end_ruling``), and ``gate`` also refuses until the two ceiling sets and the OG set
of the front end are all done, so the round is read once and no variant is read before the others exist.

Frozen rows: instance from the released P2-02 frozen P2-dev jobs (``--p2-02-out``), SAM 2.1 from the P2-02i observe
jobs that record no executed edit (the rule of ``p2_03b_gate_sam2``).  Readers refuse any path containing ``/test/``
or ``s3-05-run``.  Workers and job states are those of ``p2_03b.run_jobs``.  Exit 2: refused.

    python ops/p2/p2_03b_revision.py ceilings --front-end instance --variant archived --frozen-root <dea8c20 worktree>
"""

from __future__ import annotations

import argparse
import shutil
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)
import p2_02_replay as replay  # noqa: E402  (job_state)
import p2_03b as stage  # noqa: E402  (context, arm_job, run_jobs, steps)
import p2_03b_d_b1 as d_b1_entry  # noqa: E402  (JOB_FILES, peak RSS)
import p2_03b_gate_sam2 as gate_sam2  # noqa: E402  (frozen_edits, edits_free, gate_reading)

CONFIG_PATH = common.ROOT / "configs" / "p2" / "p2_03b_revision.json"
READER = "p2_03b_revision"
PHASE = "revision"
REPORTED_METRICS = ("idf1", "node_f1")


def say(text: str) -> None:
    print(f"[p2-03b revision] {text}", flush=True)


def load_config() -> dict[str, Any]:
    from identity_revision import p2_03b_report as report
    from identity_revision import p2_03b_revision as revision

    config = common.load_json(CONFIG_PATH)
    try:
        revision.validate_protocol(config)
    except ValueError as exc:
        raise common.EntryRefusal(f"{CONFIG_PATH.name} differs from the registered constants: {exc}") from exc
    if config.get("schema_version") != revision.SCHEMA_VERSION or config["jobs"]["phase"] != PHASE:
        raise common.EntryRefusal(f"{CONFIG_PATH.name}: schema {config.get('schema_version')}, phase {config['jobs']['phase']}")
    if set(config["gates"]) != set(stage.FRONT_ENDS):
        raise common.EntryRefusal("the configuration must name one gate per front end")
    for front, gate in config["gates"].items():
        if (gate["metric"], gate["arm"], gate["control"]) != ("idf1", "T_B1", "frozen"):
            raise common.EntryRefusal(f"the gate of {front} is T_B1 minus frozen IDF1")
        if gate["bootstrap"] != report.BOOTSTRAP:
            raise common.EntryRefusal(f"the bootstrap of {front} is not house_comparison's {report.BOOTSTRAP}")
    if abs(float(config["gates"]["instance"]["minimum_gain"]) - float(report.C_B1["minimum_gain"])) > 1e-12:
        raise common.EntryRefusal("the instance line is not the registered C-B1 line")
    registered = common.load_json(gate_sam2.CONFIG_PATH)["gate"]["minimum_gain"]
    if abs(float(config["gates"]["sam2"]["minimum_gain"]) - float(registered)) > 1e-12:
        raise common.EntryRefusal("the SAM 2.1 line is not the registered SAM 2.1 C-B1 line")
    return config


def require_reading_allowed(config: dict[str, Any]) -> None:
    if not config.get("primary_front_end_ruling"):
        raise common.EntryRefusal("the primary-front-end rule is ruled before a revised ceiling is read (item D5): name "
                                  f"that ruling under primary_front_end_ruling in {CONFIG_PATH.name}")


# --------------------------------------------------------------------------
# jobs
# --------------------------------------------------------------------------

def settings(ctx: dict[str, Any], config: dict[str, Any], front: str) -> dict[str, Any]:
    out = Path(ctx["args"].out)
    init = stage.require_step(out, "checks_b1")["initialisation"]["chosen"]
    if init != config["jobs"]["initialisation"]:
        raise common.EntryRefusal(f"checks_b1 chose {init}, the revision is registered on {config['jobs']['initialisation']}")
    step = None if front == "instance" else stage.require_step(out, f"p2_02i_{front}")
    episodes = stage.episodes(ctx, front, "p2_dev")
    if len(episodes) != int(config["episodes"][front]):
        raise common.EntryRefusal(f"{len(episodes)} P2-dev episodes of {front}, not {config['episodes'][front]}")
    return {"initialisation": init, "s1_mode": stage.s1_mode_of(ctx, front, from_step=step), "episodes": episodes}


def revision_jobs(ctx: dict[str, Any], config: dict[str, Any], front: str, *, arm: str, variant: str) -> list[dict[str, Any]]:
    """The job specs of one set: ``T_B1`` under a variant, or ``OG`` under the archived rule."""

    from identity_revision import p2_03b_revision as revision

    if variant not in revision.VARIANTS or arm not in ("T_B1", revision.ORACLE_ARM):
        raise common.EntryRefusal(f"no revision job for arm {arm}, variant {variant}")
    if arm == revision.ORACLE_ARM and variant != "archived":
        raise common.EntryRefusal("OG runs under the archived rule only")
    found = settings(ctx, config, front)
    args = ctx["args"]
    jobs = []
    for episode, frames in found["episodes"].items():
        job = stage.arm_job(
            ctx, phase=PHASE, front=front, split="p2_dev", episode=episode, frames=frames, seed=stage.DEV_SEED, arm=arm,
            types=None, s1_mode=found["s1_mode"], hc_cell=None, hc_tau=None, initialisation=found["initialisation"],
            label_rows=arm == "T_B1", reading=False,
            side_file=stage.side_file(args, front, "p2_dev", episode) if arm == "T_B1" else None,
            tag=f"{found['initialisation']}-{variant}")
        job["revision"] = {"variant": variant}
        jobs.append(job)
    return jobs


def job_sets(ctx: dict[str, Any], config: dict[str, Any], front: str) -> dict[str, list[dict[str, Any]]]:
    return {"archived": revision_jobs(ctx, config, front, arm="T_B1", variant="archived"),
            "revivable": revision_jobs(ctx, config, front, arm="T_B1", variant="revivable"),
            "og": revision_jobs(ctx, config, front, arm="OG", variant="archived")}


def cmd_ceilings(args: argparse.Namespace) -> int:
    config = load_config()
    ctx = stage.context(args)
    jobs = revision_jobs(ctx, config, args.front_end, arm="T_B1", variant=args.variant)
    receipt = stage.run_jobs(ctx, jobs, step=f"revision_ceilings_{args.front_end}_{args.variant}")
    return 0 if receipt["complete"] else 1


def cmd_og(args: argparse.Namespace) -> int:
    config = load_config()
    ctx = stage.context(args)
    jobs = revision_jobs(ctx, config, args.front_end, arm="OG", variant="archived")
    receipt = stage.run_jobs(ctx, jobs, step=f"revision_og_{args.front_end}")
    return 0 if receipt["complete"] else 1


# --------------------------------------------------------------------------
# rows
# --------------------------------------------------------------------------

def checked_rows(jobs: list[dict[str, Any]], *, arm: str, variant: str) -> list[dict[str, Any]]:
    """Rows of a done job set, after checking that each ``p2_job.json`` is the job the spec names."""

    from identity_revision import p2_03b_report as report

    rows = []
    for job in sorted(jobs, key=lambda j: j["episode_id"]):
        body = common.load_json(Path(job["out"]) / "p2_job.json")
        found = (body.get("arm"), body.get("front_end"), body.get("episode_id"), int(body.get("seed", -1)),
                 body.get("initialisation"), (body.get("revision") or {}).get("variant"))
        wanted = (arm, job["front_end"], job["episode_id"], stage.DEV_SEED, job["initialisation"], variant)
        if found != wanted:
            raise common.EntryRefusal(f"{job['job_id']}: the job file is {found}, not {wanted}")
        rows.append(report.job_row(body, arm=arm))
    return rows


def frozen_rows(ctx: dict[str, Any], front: str, episodes: list[str]) -> list[dict[str, Any]]:
    from identity_revision import p2_03b_report as report

    if front == "instance":
        return stage.frozen_dev_rows(ctx)
    out = Path(ctx["args"].out)
    rows = []
    for episode in episodes:
        path = out / "jobs" / "p2_02i" / front / "p2_dev" / episode / f"s{stage.DEV_SEED}" / "observe"
        common.refuse_paths([str(path)], reader=READER)
        if replay.job_state(path) != "done":
            raise common.EntryRefusal(f"the observe job {path} is not done")
        body = common.load_json(path / replay.JOB_FILE)
        found = gate_sam2.frozen_edits(body)
        if not gate_sam2.edits_free(found) or (body.get("front_end"), body.get("phase"), body.get("episode_id")) \
                != (front, "p2_02i", episode) or int(body.get("seed", -1)) != stage.DEV_SEED:
            raise common.EntryRefusal(f"{path} is not an edit-free observe job of this episode: {found}")
        rows.append(report.job_row(body, arm="frozen"))
    return rows


def registered_ceiling(out: Path, front: str) -> dict[str, Any]:
    """The reading of the registered ceiling of the front end (before the revision), from its own step file."""

    if front == "instance":
        step = stage.require_step(out, "checks_b1")
        reading, name = step["c_b1"]["reading"], "checks_b1"
    else:
        step = stage.require_step(out, gate_sam2.STEP)
        reading, name = step["reading"], gate_sam2.STEP
    return {"step": name, "code": step.get("code"), "mean_advantage": reading["mean_advantage"],
            "lower_bound_one_sided": reading["lower_bound_one_sided"], "passed": bool(step["passed"])}


def cmd_gate(args: argparse.Namespace) -> int:
    from identity_revision import p2_03b_report as report
    from identity_revision import p2_03b_revision as revision

    config = load_config()
    require_reading_allowed(config)
    ctx = stage.context(args)
    if args.export and ctx["state"]["dirty"]:
        raise common.EntryRefusal("no export from a dirty checkout")
    front, out = args.front_end, Path(args.out)
    sets = job_sets(ctx, config, front)
    for name, jobs in sets.items():  # the round is read once: nothing is read before every set is done
        missing = [job["job_id"] for job in jobs if replay.job_state(Path(job["out"])) != "done"]
        if missing:
            raise common.EntryRefusal(f"{len(missing)} jobs of the set {name} are not done, e.g. {missing[:2]}")
    episodes = sorted(job["episode_id"] for job in sets["archived"])
    frozen = frozen_rows(ctx, front, episodes)
    gate = config["gates"][front]
    gate_rows = checked_rows(sets[revision.GATE_VARIANT], arm="T_B1", variant=revision.GATE_VARIANT)
    other_rows = checked_rows(sets["revivable"], arm="T_B1", variant="revivable")
    og_rows = checked_rows(sets["og"], arm="OG", variant="archived")
    try:
        reading = gate_sam2.gate_reading(frozen + gate_rows, gate)
        other = gate_sam2.gate_reading(frozen + other_rows, gate)
    except ValueError as exc:
        raise common.EntryRefusal(f"the gate cannot be computed: {type(exc).__name__}: {exc}") from exc
    oracle: dict[str, Any] = {}
    for arm, control in (("OG", "frozen"), ("T_B1", "OG")):
        for metric in REPORTED_METRICS:
            try:
                oracle[f"{arm}-{control}:{metric}"] = report.house_comparison(frozen + og_rows + gate_rows, metric=metric,
                                                                              arm=arm, control=control)
            except ValueError as exc:
                oracle[f"{arm}-{control}:{metric}"] = {"not_computed": f"{type(exc).__name__}: {exc}"}
    body = {
        "check": gate["name"], "decision": config["decision"], "code": ctx["state"],
        "config_sha256": common.file_sha256(CONFIG_PATH), "primary_front_end_ruling": config["primary_front_end_ruling"],
        "written_utc": common.utc_now(), "front_end": front, "set": "p2_dev", "seed": stage.DEV_SEED,
        "episodes": len(episodes), "initialisation": config["jobs"]["initialisation"],
        "gate_variant": revision.GATE_VARIANT, **reading,
        "reported_not_gating": {
            "revivable": {"reading": other["reading"], "beside_ungated": other["beside_ungated"],
                          "at_or_above_the_line": bool(other["passed"])},
            "og_archived": oracle,
            "registered_ceiling": registered_ceiling(out, front)},
        "inputs": {name: {job["episode_id"]: {"job": job["out"],
                                              "receipt_sha256": common.file_sha256(Path(job["out"]) / "receipt.json")}
                          for job in jobs} for name, jobs in sets.items()},
        "on_failure": config["round"]["cap"]}
    path = stage.step_path(out, f"revision_gate_{front}")
    common.write_json(path, body)
    found = body["reading"]
    say(f"{front}, {revision.GATE_VARIANT}: T_B1 - frozen IDF1 {found['mean_advantage']:+.4f}, lower bound "
        f"{found['lower_bound_one_sided']:+.4f}; line {gate['minimum_gain']:+.3f}: passed {body['passed']}; wrote {path}")
    if args.export:
        target = common.ROOT / "results" / f"p2_03b_revision_gate_{front}_{str(ctx['state']['commit'])[:7]}.json"
        shutil.copyfile(path, target)
        say(f"exported {target} (sha256 {common.file_sha256(target)})")
    return 0 if body["passed"] else 3


# --------------------------------------------------------------------------
# the D-B1 reading of the revised jobs
# --------------------------------------------------------------------------

def read_episode(task: dict[str, Any]) -> dict[str, Any]:
    """One worker: the episode's revised T-B1 files, its reading (written to ``detail``) and its summary."""

    from identity_revision import p2_03b_d_b1 as d_b1

    try:
        job = Path(task["job"])
        files = {name: common.load_json_gz(job / name) for name in d_b1_entry.JOB_FILES}
        reading = d_b1.classify_job(files["history.json.gz"], files["candidates.json.gz"], files["labels.json.gz"],
                                    files["decisions.json.gz"], s1_mode=task["s1_mode"], closure=task["closure"])
        common.write_json_gz(Path(task["detail"]), reading)
        return {"episode": task["episode"], "status": "ok", "summary": d_b1.summarise({task["episode"]: reading}),
                "reading": reading, "peak_rss_mib": d_b1_entry._peak_rss_mib()}
    except Exception as exc:  # recorded per episode; the step reports it
        return {"episode": task["episode"], "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=8), "peak_rss_mib": d_b1_entry._peak_rss_mib()}


def cmd_d_b1(args: argparse.Namespace) -> int:
    from identity_revision import p2_03b_d_b1 as d_b1
    from identity_revision import p2_03b_revision as revision

    config = load_config()
    require_reading_allowed(config)
    ctx = stage.context(args)
    if args.export and ctx["state"]["dirty"]:
        raise common.EntryRefusal("no export from a dirty checkout")
    front, variant, out = args.front_end, args.variant, Path(args.out)
    jobs = stage.done_jobs(revision_jobs(ctx, config, front, arm="T_B1", variant=variant))
    common.refuse_paths([job["out"] for job in jobs], reader=READER)
    closure = revision.VARIANTS[variant]["closure"]
    info = common.resources()
    per_worker = float(common.load_json(d_b1_entry.CONFIG_PATH)["read"]["per_worker_gib"])
    cpu = common.cpu_workers(info)
    memory = common.memory_workers(info, reserve_gib=8.0, per_worker_gib=per_worker)
    workers = max(1, min(len(jobs), cpu, memory or cpu))
    if args.workers:
        workers = min(workers, args.workers)
    detail_root = out / "revision_d_b1" / front / variant
    tasks = [{"episode": job["episode_id"], "job": job["out"], "detail": str(detail_root / f"{job['episode_id']}.json.gz"),
              "s1_mode": job["s1_mode"], "closure": closure} for job in sorted(jobs, key=lambda j: j["episode_id"])]
    say(f"{front}, {variant}: {len(tasks)} T_B1 jobs, s1_mode {tasks[0]['s1_mode']}, {workers} workers")
    results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(read_episode, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            results[result["episode"]] = result
            say(f"{result['episode']}: {result['status']} [{len(results)}/{len(tasks)}]"
                + (f" -- {result['error']}" if result.get("error") else ""))
    episodes = [task["episode"] for task in tasks]
    failed = sorted(e for e in episodes if results[e]["status"] != "ok")
    readings = {e: results[e].pop("reading") for e in episodes if results[e]["status"] == "ok"}
    body = {
        "step": f"D-B1 read of the revised jobs, {front}, {variant}", "decision": config["decision"], "code": ctx["state"],
        "config_sha256": common.file_sha256(CONFIG_PATH), "primary_front_end_ruling": config["primary_front_end_ruling"],
        "written_utc": common.utc_now(), "front_end": front, "set": "p2_dev", "seed": stage.DEV_SEED, "variant": variant,
        "closure": closure, "jobs": {"pattern": config["jobs"]["ceiling"], "episodes": len(episodes),
                                     "s1_mode": tasks[0]["s1_mode"], "initialisation": config["jobs"]["initialisation"]},
        "workers": {"requested_cpu_workers": cpu, "memory_cap": memory, "per_worker_gib": per_worker, "workers": workers,
                    "workers_cap": args.workers, "resources": info, "order": "episode ID (merge order)",
                    "peak_rss_mib": {e: results[e].get("peak_rss_mib") for e in episodes}},
        "episodes": {e: {"status": results[e]["status"], **({"error": results[e]["error"]} if results[e].get("error") else {}),
                         **({"summary": results[e]["summary"]} if results[e]["status"] == "ok" else {})} for e in episodes},
        "failed": failed, "summary": d_b1.summarise(readings) if readings else None,
        "trajectory_note": "the classes are read on the revised T_B1's own trajectory; they are not comparable record "
                           "by record with the registered T_B1 or with OG"}
    path = stage.step_path(out, f"revision_d_b1_{front}_{variant}")
    common.write_json(path, body)
    passed = bool(body["summary"] and body["summary"]["consistency"]["passed"])
    say(f"{front}, {variant}: {len(readings)} episodes read, {len(failed)} failed, consistency passed {passed}; wrote {path}")
    if args.export:
        target = common.ROOT / "results" / f"p2_03b_revision_d_b1_{front}_{variant}_{str(ctx['state']['commit'])[:7]}.json"
        shutil.copyfile(path, target)
        say(f"exported {target} (sha256 {common.file_sha256(target)})")
    if failed:
        return 1
    return 0 if passed else 3


# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    from identity_revision import p2_03b_revision as revision

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("ceilings", cmd_ceilings), ("og", cmd_og), ("gate", cmd_gate), ("d-b1", cmd_d_b1)):
        p = sub.add_parser(name)
        p.add_argument("--data-root", default="/root/autodl-tmp")
        p.add_argument("--out", default="/root/autodl-tmp/p2_runs/p2-03b")
        p.add_argument("--frozen-root", help="clean detached worktree of the frozen commit (jobs)")
        p.add_argument("--p2-02-out", help="the P2-02 output root (the instance frozen rows)")
        p.add_argument("--front-end", choices=stage.FRONT_ENDS, required=True)
        p.add_argument("--workers", type=int, help="cap the derived worker count")
        p.add_argument("--allow-dirty", action="store_true", help="a dry check on a dirty checkout (no export)")
        if name in ("ceilings", "d-b1"):
            p.add_argument("--variant", choices=sorted(revision.VARIANTS), required=True)
        if name in ("ceilings", "og"):
            p.add_argument("--retry-failed", action="store_true")
            p.add_argument("--min-free-gib", type=float, default=20.0)
        else:
            p.add_argument("--export", action="store_true", help="copy the step file to results/")
        p.set_defaults(func=func)
    args = parser.parse_args(argv)
    if args.command in ("ceilings", "og") and not args.frozen_root:
        parser.error(f"{args.command} needs --frozen-root")
    try:
        return int(args.func(args))
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
