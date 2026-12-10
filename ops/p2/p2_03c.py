#!/usr/bin/env python3
"""P2-03c: constrained repair after B1 (planned; reviewed before it runs, D-059).

Registered in docs/DECISIONS.md, "Ruling on 2026-12-08: P2-03c, constrained repair after B1"; the constants are in
``configs/p2/p2_03c_protocol.json``, ``identity_revision.p2_03c_candidates``, ``identity_revision.p2_03c_reading`` and
``identity_revision.p2_03c_arms``.

Subcommands, in order; each refuses until what it depends on exists.

P2-03c-1, the mechanism check M1 on P2-dev:

  m1 --front-end F
        replays every ``T_B1`` job of F under the archived rule of the revision round (seed 7) with the M1 reading
        attached (``ops/p2/p2_03c_job.py``, one process each); refuses unless every stored job of that set is done
        -> <out>/jobs/p2_03c_m1/F/p2_dev/<episode>/s7/T_B1-<init>-archived
  m1-report --front-end F [--export]
        the pooled M1 reading of F and its rules: G is included when it adds at least 0.05 to ``a``; F proceeds to
        P2-03c-2 when ``a`` is at least its line (instance 0.10, SAM 2.1 0.39); on SAM 2.1, CF is built when its
        recall and precision are at least 0.88 and 0.5.  Refuses until every M1 job of F is done, so the check is
        read once.  -> <out>/steps/p2_03c_m1_F.json; exit 0 the front end proceeds, 3 it stops

P2-03c-2, the ceiling gate C-CR on P2-dev2 (seed 7).  P2-dev2 is the second half of
``boundary.p2_dev_episodes(extended=True)``: the 60 succeeded episodes after the P2-dev subset in manifest order,
of which a front end keeps those in its S3-03 train record (instance 60, SAM 2.1 59).  Every subcommand refuses
unless the M1 step of F says that F proceeds and that CF is not built (T-CR+CF is not implemented).  The jobs read
the train roots; T-B1, T-P and T-CR read the episode's ``train`` side file of P2-03b.

  inventory --front-end F
        file presence only, no content: for every job of the five sets, the paths it would read (raw episode,
        geometry root and cache root with the episode's directory in each, ReID head, heads file, side file)
        -> <out>/steps/p2_03c_2_inventory_F.json; exit 0 all present, 3 something is missing
  frozen --front-end F
        the frozen memory: the ``observe`` arm of P2-03b with no candidate type (``ops/p2/p2_03b_job.py``)
        -> <out>/jobs/p2_03c_2/F/p2_dev2/<episode>/s7/observe
  ceilings --front-end F --arm T_B1|T_P|T_CR
        ``T_B1``: the revised ceiling under ``archived`` (``p2_03b_job.py``) -> .../T_B1-<init>-archived
        ``T_P``, ``T_CR``: the constrained ceilings (``ops/p2/p2_03c_arm_job.py``); T-CR's families are F, and G
        when the M1 step included it -> .../T_P-<init>, .../T_CR-<init>
  og --front-end F
        OG under the archived rule (``p2_03b_job.py``) -> .../OG-<init>-archived
  gate --front-end F [--export]
        C-CR: T-CR minus frozen IDF1 at least the line of F (instance +0.05, SAM 2.1 +0.088) with a one-sided 95 %
        house-bootstrap lower bound above 0.  Refuses until all five sets of F are done, so P2-dev2 is read once;
        refuses when a T-P job without a vetoed pair does not end in T-B1's final memory.  Beside the gate, not
        gating: T-P minus T-B1, T-CR minus T-P, T-CR minus OG and each arm minus frozen on the reported metrics;
        rows, positives and executions per candidate family; links and vetoes; edits per house; splits per lineage.
        -> <out>/steps/p2_03c_2_gate_F.json; exit 0 passed, 3 not passed

  causes --front-end F [--export]
        reported, not gating: the cause table and the strata same object, same type, other type of the misplaced
        fragments at the episode end, per arm (``identity_revision.p2_03c_causes``).  A reader of the stored
        ``history.json.gz`` of the five sets, one process per job; it runs no job.  Refuses until the gate step of F
        exists and unless every job is done (its files are those its receipt names) and is the job the gate read
        (receipt digest).  Each replay must give the job's stored IDF1 counts.
        -> <out>/steps/p2_03c_2_causes_F.json; exit 0, 3 when a replay differs from its job, 1 when a job fails

The jobs, the worker count and the job states are those of ``p2_03b.run_jobs``; its pool starts the script named by
``p2_03b.JOB_SCRIPT``, which ``m1`` and ``ceilings --arm T_P|T_CR`` point at their job script for this process.
Readers refuse any path containing ``/test/`` or ``s3-05-run``.  Exit 2: refused.

    python ops/p2/p2_03c.py m1 --front-end instance --frozen-root <dea8c20 worktree>
    python ops/p2/p2_03c.py m1-report --front-end instance --export
    python ops/p2/p2_03c.py inventory --front-end instance
    python ops/p2/p2_03c.py ceilings --front-end instance --arm T_CR --frozen-root <dea8c20 worktree>
    python ops/p2/p2_03c.py gate --front-end instance --export
    python ops/p2/p2_03c.py causes --front-end instance --export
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
import p2_03b_gate_sam2 as gate_sam2  # noqa: E402  (gate_reading, frozen_edits, edits_free)
import p2_03b_revision as revision_entry  # noqa: E402  (the stored job set and its settings)
import p2_03c_job as m1_job  # noqa: E402  (JOB_FILE)

CONFIG_PATH = common.ROOT / "configs" / "p2" / "p2_03c_protocol.json"
JOB_SCRIPT = HERE.parent / "p2_03c_job.py"
ARM_JOB_SCRIPT = HERE.parent / "p2_03c_arm_job.py"
READER = "p2_03c"
SCHEMA_VERSION = "p2-03c-protocol-v1"
#: P2-03c-2: the job sets of one front end, in the order they run.
SETS = ("frozen", "T_B1", "T_P", "T_CR", "OG")
CEILINGS = ("T_B1", "T_P", "T_CR")
#: The one job file the subcommand ``causes`` reads.
CAUSES_FILE = "history.json.gz"


def say(text: str) -> None:
    print(f"[p2-03c] {text}", flush=True)


def load_config() -> dict[str, Any]:
    from identity_revision import p2_03b_report as report
    from identity_revision import p2_03c_arms as cr
    from identity_revision import p2_03c_causes as causes
    from identity_revision import p2_03c_reading as m1

    config = common.load_json(CONFIG_PATH)
    if config.get("schema_version") != SCHEMA_VERSION:
        raise common.EntryRefusal(f"{CONFIG_PATH.name}: schema {config.get('schema_version')}")
    try:
        m1.validate_protocol(config)
        cr.validate_protocol(config)
        causes.validate_protocol(config)
    except ValueError as exc:
        raise common.EntryRefusal(f"{CONFIG_PATH.name} differs from the registered constants: {exc}") from exc
    gate = config["p2_03c_2"]["gate"]
    if (gate["metric"], gate["arm"], gate["control"]) != ("idf1", "T_CR", "frozen") or gate["bootstrap"] != report.BOOTSTRAP:
        raise common.EntryRefusal(f"C-CR is T_CR minus frozen IDF1 on house_comparison's bootstrap {report.BOOTSTRAP}")
    revision_gates = revision_entry.load_config()["gates"]
    for front in stage.FRONT_ENDS:  # the lines of C-CR are the lines of C-B1
        if abs(float(gate["minimum_gain"][front]) - float(revision_gates[front]["minimum_gain"])) > 1e-12:
            raise common.EntryRefusal(f"the C-CR line of {front} is not the registered C-B1 line")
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


# --------------------------------------------------------------------------
# P2-03c-2: the ceiling gate C-CR on P2-dev2
# --------------------------------------------------------------------------

def dev2_episodes(ctx: dict[str, Any], config: dict[str, Any], front: str) -> dict[str, int]:
    """Episode -> frames of P2-dev2 for the front end, in manifest order (module docstring)."""

    import hashlib

    from identity_revision import boundary

    block, spec = config["p2_03c_2"], ctx["p02"]["inputs"]["episodes"]["p2_dev"]
    manifest = common.load_json(common.ROOT / spec["train_manifest"])["train"]
    raw = common.load_json(common.ROOT / spec["raw_report"])["houses"]
    listed = boundary.p2_dev_episodes(manifest, raw, extended=True)
    first = boundary.p2_dev_episodes(manifest, raw, extended=False)
    if listed[:len(first)] != first or len(listed) != len(first) + int(block["list"]["episodes"]):
        raise common.EntryRefusal("the extended P2-dev list is not the P2-dev subset followed by the registered P2-dev2 count")
    second = listed[len(first):]
    digest = hashlib.sha256("\n".join(second).encode("utf-8")).hexdigest()
    if digest != block["list"]["sha256"]:
        raise common.EntryRefusal(f"the P2-dev2 list has sha256 {digest}, the registered list {block['list']['sha256']}")
    record = common.load_json(common.ROOT / ctx["protocol"]["side"]["episodes"])
    usable = {str(row["episode_id"]) for row in record["episodes"][front]["train"]}
    frames = dict(boundary.expected_frames(raw, second))
    out = {episode: int(frames[episode]) for episode in second if episode in usable}
    if len(out) != int(block["episodes"][front]):
        raise common.EntryRefusal(f"{len(out)} P2-dev2 episodes of {front}, not {block['episodes'][front]}")
    return out


def m1_rules(out: Path, front: str) -> dict[str, Any]:
    """The rules the M1 step of the front end read; P2-03c-2 runs only where it proceeds and CF is not built."""

    step = stage.require_step(out, f"p2_03c_m1_{front}")
    rules = step["rules"]
    if not step["proceeds"]:
        raise common.EntryRefusal(f"the M1 step says {front} does not proceed to P2-03c-2")
    if rules["cf"] and rules["cf"]["built"]:
        raise common.EntryRefusal(f"the M1 step builds CF on {front}; T-CR+CF and component execution are not implemented")
    return {"g_included": bool(rules["g_included"]), "a": rules["a"], "jobs_commit": step["jobs_commit"],
            "families": ["F", "G"] if rules["g_included"] else ["F"]}


def settings_2(ctx: dict[str, Any], config: dict[str, Any], front: str) -> dict[str, Any]:
    """The settings of the revision round (initialisation, ``s1_mode``), the M1 rules and the P2-dev2 episodes."""

    out = Path(ctx["args"].out)
    init = stage.require_step(out, "checks_b1")["initialisation"]["chosen"]
    if init != config["p2_03c_2"]["initialisation"]:
        raise common.EntryRefusal(f"checks_b1 chose {init}, P2-03c is registered on {config['p2_03c_2']['initialisation']}")
    step = None if front == "instance" else stage.require_step(out, f"p2_02i_{front}")
    return {"initialisation": init, "s1_mode": stage.s1_mode_of(ctx, front, from_step=step), "m1": m1_rules(out, front),
            "episodes": dev2_episodes(ctx, config, front)}


def dev2_jobs(ctx: dict[str, Any], config: dict[str, Any], front: str, name: str) -> list[dict[str, Any]]:
    """The job specs of one set of ``SETS`` on P2-dev2."""

    from identity_revision import p2_03c_arms as cr

    if name not in SETS:
        raise common.EntryRefusal(f"no P2-03c-2 set {name}")
    block, found, args = config["p2_03c_2"], settings_2(ctx, config, front), ctx["args"]
    init = found["initialisation"]
    jobs = []
    for episode, frames in found["episodes"].items():
        shared = dict(phase=block["phase"], front=front, split=block["split_name"], episode=episode, frames=frames,
                      seed=stage.DEV_SEED, s1_mode=found["s1_mode"], hc_cell=None, hc_tau=None, reading=False)
        side = stage.side_file(args, front, block["side_split"], episode)
        if name == "frozen":
            job = stage.arm_job(ctx, arm="observe", types=[], initialisation="a", label_rows=False, side_file=None, **shared)
        elif name == "OG":
            job = stage.arm_job(ctx, arm="OG", types=None, initialisation=init, label_rows=False, side_file=None,
                                tag=f"{init}-{cr.CLOSURE}", **shared)
            job["revision"] = {"variant": cr.CLOSURE}
        elif name == cr.BASE_ARM:
            job = stage.arm_job(ctx, arm=name, types=None, initialisation=init, label_rows=True, side_file=side,
                                tag=f"{init}-{cr.CLOSURE}", **shared)
            job["revision"] = {"variant": cr.CLOSURE}
        else:
            job = stage.arm_job(ctx, arm=name, types=None, initialisation=init, label_rows=True, side_file=side, tag=init,
                                **shared)
            job["revision"] = {"variant": cr.CLOSURE,
                               "constrained": {"arm": name, "families": found["m1"]["families"] if name == "T_CR" else []}}
        jobs.append(job)
    return jobs


def cmd_inventory(args: argparse.Namespace) -> int:
    config = load_config()
    ctx = stage.context(args)
    front, out = args.front_end, Path(args.out)
    wanted: dict[str, set[str]] = {}
    for name in SETS:
        for job in dev2_jobs(ctx, config, front, name):
            argv = job["audit_argv"]
            per_episode = [Path(argv[argv.index(option) + 1]) / job["episode_id"] for option in ("--cache-root", "--geometry-root")]
            for path in (*job["read_paths"], *per_episode, *([job["side_file"]] if job["side_file"] else [])):
                wanted.setdefault(str(path), set()).add(name)
    common.refuse_paths(list(wanted), reader=READER)
    missing = {path: sorted(sets) for path, sets in sorted(wanted.items()) if not Path(path).exists()}  # presence only
    body = {"step": "P2-03c-2 inventory: file presence of the P2-dev2 inputs, no content read", "decision": config["decision"],
            "code": ctx["state"], "written_utc": common.utc_now(), "front_end": front,
            "episodes": len(dev2_episodes(ctx, config, front)), "paths": len(wanted), "missing": missing,
            "complete": not missing}
    path = stage.step_path(out, f"p2_03c_2_inventory_{front}")
    common.write_json(path, body)
    say(f"{front}: {len(wanted)} paths, {len(missing)} missing" + (f", e.g. {sorted(missing)[:2]}" if missing else "")
        + f"; wrote {path}")
    return 0 if not missing else 3


def run_set(args: argparse.Namespace, name: str) -> int:
    config = load_config()
    ctx = stage.context(args)
    front = args.front_end
    inventory = stage.require_step(Path(args.out), f"p2_03c_2_inventory_{front}")
    if not inventory["complete"]:
        raise common.EntryRefusal(f"the inventory of {front} lists {len(inventory['missing'])} missing paths")
    jobs = dev2_jobs(ctx, config, front, name)
    if name in ("T_P", "T_CR"):
        stage.JOB_SCRIPT = ARM_JOB_SCRIPT  # the pool of p2_03b.run_jobs starts this script (module docstring)
    receipt = stage.run_jobs(ctx, jobs, step=f"p2_03c_2_{name}_{front}")
    return 0 if receipt["complete"] else 1


def cmd_frozen(args: argparse.Namespace) -> int:
    return run_set(args, "frozen")


def cmd_ceilings(args: argparse.Namespace) -> int:
    return run_set(args, args.arm)


def cmd_og(args: argparse.Namespace) -> int:
    return run_set(args, "OG")


def set_rows(jobs: list[dict[str, Any]], name: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """(rows, job files by episode) of a done set, after checking that each ``p2_job.json`` is the job of its spec."""

    from identity_revision import p2_03b_report as report

    rows, bodies = [], {}
    for job in sorted(jobs, key=lambda j: j["episode_id"]):
        body = common.load_json(Path(job["out"]) / "p2_job.json")
        found = (body.get("arm"), body.get("front_end"), body.get("phase"), body.get("split"), body.get("episode_id"),
                 int(body.get("seed", -1)), body.get("initialisation"), body.get("revision"))
        wanted = (job["arm"], job["front_end"], job["phase"], job["split"], job["episode_id"], stage.DEV_SEED,
                  job["initialisation"], job.get("revision"))
        if found != wanted:
            raise common.EntryRefusal(f"{job['job_id']}: the job file is {found}, not {wanted}")
        if name == "frozen":
            edits = gate_sam2.frozen_edits(body)
            if not gate_sam2.edits_free(edits):
                raise common.EntryRefusal(f"{job['job_id']} is not an edit-free observe job: {edits}")
            row = report.job_row(body, arm="frozen")
        elif name in ("T_P", "T_CR"):  # report.ARMS does not list them; the row is read as the base arm's and renamed
            row = {**report.job_row(body, arm="T_B1"), "arm": name}
        else:
            row = report.job_row(body, arm=name)
        rows.append(row)
        bodies[job["episode_id"]] = body
    return rows, bodies


def pooled(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Nested count blocks added leaf by leaf."""

    out: dict[str, Any] = {}
    for block in blocks:
        for key, value in block.items():
            if isinstance(value, dict):
                out[key] = pooled([out.get(key, {}), value])
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                out[key] = out.get(key, 0) + value
    return out


def lineage_block(blocks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """``p2_03b_d_b1.splits_per_lineage`` of the houses of one arm, pooled."""

    histogram: dict[str, int] = {}
    for block in blocks.values():
        for count, lineages in block["histogram"].items():
            histogram[count] = histogram.get(count, 0) + int(lineages)
    return {"lineages": sum(b["lineages"] for b in blocks.values()), "splits": sum(b["splits"] for b in blocks.values()),
            "max": max((b["max"] for b in blocks.values()), default=0),
            "histogram": {count: histogram[count] for count in sorted(histogram, key=int)},
            "max_by_house": {episode: block["max"] for episode, block in sorted(blocks.items())}}


def cmd_gate(args: argparse.Namespace) -> int:
    from identity_revision import p2_03b_d_b1 as d_b1
    from identity_revision import p2_03b_report as report

    config = load_config()
    ctx = stage.context(args)
    if args.export and ctx["state"]["dirty"]:
        raise common.EntryRefusal("no export from a dirty checkout")
    front, out, block = args.front_end, Path(args.out), config["p2_03c_2"]
    sets = {name: dev2_jobs(ctx, config, front, name) for name in SETS}
    common.refuse_paths([job["out"] for jobs in sets.values() for job in jobs], reader=READER)
    for name, jobs in sets.items():  # P2-dev2 is read once: nothing is read before every set is done
        missing = [job["job_id"] for job in jobs if replay.job_state(Path(job["out"])) != "done"]
        if missing:
            raise common.EntryRefusal(f"{len(missing)} jobs of the set {name} are not done, e.g. {missing[:2]}")
    rows, bodies = {}, {}
    for name, jobs in sets.items():
        rows[name], bodies[name] = set_rows(jobs, name)
    episodes = sorted(bodies["T_CR"])
    # integrity before any metric: a T-P job in which no pair was vetoed is the T-B1 job
    summaries = {name: {e: bodies[name][e]["observer"]["summary"] for e in episodes} for name in ("T_P", "T_CR")}
    unvetoed = [e for e in episodes if summaries["T_P"][e]["veto"]["vetoed_candidates"] == 0]
    differing = [e for e in unvetoed if bodies["T_P"][e]["first_paper"]["final_memory_digest"]
                 != bodies["T_B1"][e]["first_paper"]["final_memory_digest"]]
    if differing:
        raise common.EntryRefusal(f"{len(differing)} T_P jobs without a vetoed pair do not end in T_B1's final memory, "
                                  f"e.g. {differing[:2]}")
    gate = {"name": block["gate"]["name"], "metric": block["gate"]["metric"], "arm": block["gate"]["arm"],
            "control": block["gate"]["control"], "minimum_gain": float(block["gate"]["minimum_gain"][front]),
            "lower_bound_above": float(block["gate"]["lower_bound_above"]), "bootstrap": dict(block["gate"]["bootstrap"])}
    every = [row for name in SETS for row in rows[name]]
    try:
        reading = gate_sam2.gate_reading(rows["frozen"] + rows["T_CR"], gate)
    except ValueError as exc:
        raise common.EntryRefusal(f"the gate cannot be computed: {type(exc).__name__}: {exc}") from exc
    reported: dict[str, Any] = {}
    for arm, control in block["reported"]["comparisons"]:
        for metric in block["reported"]["metrics"]:
            try:
                reported[f"{arm}-{control}:{metric}"] = report.house_comparison(every, metric=metric, arm=arm, control=control)
            except ValueError as exc:
                reported[f"{arm}-{control}:{metric}"] = {"not_computed": f"{type(exc).__name__}: {exc}"}
    journals = {name: [bodies[name][e]["observer"].get("journal") or {} for e in episodes if e in bodies[name]]
                for name in SETS if name != "frozen"}
    lineages = {name: lineage_block({e: summaries[name][e]["splits_per_lineage"] for e in episodes})
                for name in ("T_P", "T_CR")}
    lineages["T_B1"] = lineage_block({
        job["episode_id"]: d_b1.splits_per_lineage(
            common.load_json_gz(Path(job["out"]) / "history.json.gz").get("oracle_edits_by_tick") or {})
        for job in sets["T_B1"]})
    body = {
        "check": "P2-03c-2, ceiling gate C-CR (closed loop, P2-dev2)", "decision": config["decision"], "code": ctx["state"],
        "config_sha256": common.file_sha256(CONFIG_PATH), "written_utc": common.utc_now(), "front_end": front,
        "set": block["split_name"], "seed": stage.DEV_SEED, "episodes": len(episodes),
        "initialisation": block["initialisation"], "persistence": block["persistence"],
        "families": summaries["T_CR"][episodes[0]]["families"], "m1": m1_rules(out, front), **reading,
        "reported_not_gating": {
            "comparisons": reported,
            "candidates": {name: pooled([summaries[name][e]["first_pass"] for e in episodes]) for name in ("T_P", "T_CR")},
            "second_pass": {name: pooled([summaries[name][e]["second_pass"] for e in episodes]) for name in ("T_P", "T_CR")},
            "links": {name: pooled([summaries[name][e]["links"] for e in episodes]) for name in ("T_P", "T_CR")},
            "veto": {name: pooled([summaries[name][e]["veto"] for e in episodes]) for name in ("T_P", "T_CR")},
            "edits_per_house": {name: {kind: sum(int(j.get(kind) or 0) for j in found) / len(found)
                                       for kind in ("splits", "merges")} for name, found in journals.items()},
            "splits_per_lineage": lineages,
            "integrity": {"t_p_jobs_without_a_vetoed_pair": len(unvetoed), "ending_in_t_b1_final_memory": len(unvetoed)},
            "not_in_this_file": "the cause table and the strata same object, same type, other type (subcommand causes)"},
        "inputs": {name: {job["episode_id"]: {"job": job["out"],
                                              "receipt_sha256": common.file_sha256(Path(job["out"]) / "receipt.json")}
                          for job in jobs} for name, jobs in sets.items()},
        "on_failure": block["cap"]}
    path = stage.step_path(out, f"p2_03c_2_gate_{front}")
    common.write_json(path, body)
    found = body["reading"]
    say(f"{front}: T_CR - frozen IDF1 {found['mean_advantage']:+.4f}, lower bound {found['lower_bound_one_sided']:+.4f}; "
        f"line {gate['minimum_gain']:+.3f}: passed {body['passed']}; wrote {path}")
    if args.export:
        target = common.ROOT / "results" / f"p2_03c_2_gate_{front}_{str(ctx['state']['commit'])[:7]}.json"
        shutil.copyfile(path, target)
        say(f"exported {target} (sha256 {common.file_sha256(target)})")
    return 0 if body["passed"] else 3


def _peak_rss_mib() -> float | None:
    try:
        import resource
    except ImportError:  # not on Linux
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def causes_task(task: dict[str, Any]) -> dict[str, Any]:
    """One worker: the reading of one stored job's ``history.json.gz``."""

    from identity_revision import p2_03c_causes as causes

    found = {"set": task["set"], "episode": task["episode"]}
    try:
        reading = causes.read_job(common.load_json_gz(Path(task["job"]) / CAUSES_FILE))
        return {**found, "status": "ok", "reading": reading, "peak_rss_mib": _peak_rss_mib()}
    except Exception as exc:  # recorded per job; the step reports it
        return {**found, "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=8), "peak_rss_mib": _peak_rss_mib()}


def cmd_causes(args: argparse.Namespace) -> int:
    from identity_revision import p2_03c_causes as causes

    config = load_config()
    ctx = stage.context(args)
    if args.export and ctx["state"]["dirty"]:
        raise common.EntryRefusal("no export from a dirty checkout")
    front, out, block = args.front_end, Path(args.out), config["p2_03c_2"]
    gate = stage.require_step(out, f"p2_03c_2_gate_{front}")  # the gate is read first; this reader comes after it
    sets = {name: dev2_jobs(ctx, config, front, name) for name in SETS}
    common.refuse_paths([job["out"] for jobs in sets.values() for job in jobs], reader=READER)
    tasks, stored = [], {}
    for name, jobs in sets.items():
        for job in sorted(jobs, key=lambda j: j["episode_id"]):
            folder, episode = Path(job["out"]), job["episode_id"]
            if replay.job_state(folder) != "done":  # done: every file the receipt names has the digest it names
                raise common.EntryRefusal(f"{job['job_id']} is not done")
            read_by_gate = ((gate["inputs"].get(name) or {}).get(episode) or {}).get("receipt_sha256")
            if common.file_sha256(folder / "receipt.json") != read_by_gate:
                raise common.EntryRefusal(f"{job['job_id']} is not the job the gate read (receipt digest)")
            if CAUSES_FILE not in (common.load_json(folder / "receipt.json").get("outputs") or {}):
                raise common.EntryRefusal(f"{job['job_id']}: its receipt names no {CAUSES_FILE}")
            stored[(name, episode)] = common.load_json(folder / "p2_job.json")["analysis"]["idf1"]
            tasks.append({"set": name, "episode": episode, "job": str(folder)})
    info = common.resources()
    per_worker = float(block["causes"]["per_worker_gib"])
    cpu = common.cpu_workers(info)
    memory = common.memory_workers(info, reserve_gib=8.0, per_worker_gib=per_worker)
    workers = max(1, min(len(tasks), cpu, memory or cpu))
    if args.workers:
        workers = min(workers, args.workers)
    say(f"{front}: {len(tasks)} jobs of {len(SETS)} sets, {workers} workers")
    results: dict[tuple[str, str], dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(causes_task, task) for task in tasks]):
            result = future.result()
            results[(result["set"], result["episode"])] = result
            if result["status"] != "ok":
                say(f"{result['set']} {result['episode']}: {result['error']}")
    failed = sorted(f"{name}/{episode}" for (name, episode), r in results.items() if r["status"] != "ok")
    differing = []
    for key, result in sorted(results.items()):
        if result["status"] == "ok":
            found = result["reading"]["idf1_counts"]
            if any(int(found[field]) != int(stored[key][field]) for field in found):
                differing.append({"set": key[0], "episode": key[1], "replayed": found,
                                  "stored": {field: stored[key][field] for field in found}})
    readings = {name: {episode: results[(name, episode)]["reading"] for (found, episode) in sorted(results)
                       if found == name and results[(name, episode)]["status"] == "ok"} for name in SETS}
    body = {
        "check": "P2-03c-2, reported beside C-CR, not gating: causes and strata of the misplaced fragments at the "
                 "episode end (P2-dev2)",
        "decision": config["decision"], "code": ctx["state"], "config_sha256": common.file_sha256(CONFIG_PATH),
        "written_utc": common.utc_now(), "front_end": front, "set": block["split_name"], "seed": stage.DEV_SEED,
        "schema_version": causes.SCHEMA_VERSION, "gate_step": {"passed": gate["passed"], "code": gate["code"]},
        "definitions": block["causes"]["definitions"],
        "arms": {name: causes.pool(readings[name]) if readings[name] else None for name in SETS},
        "consistency": {"jobs": len(tasks), "failed": failed, "replays_differing_from_their_job": differing,
                        "passed": not failed and not differing},
        "workers": {"requested_cpu_workers": cpu, "memory_cap": memory, "per_worker_gib": per_worker, "workers": workers,
                    "workers_cap": args.workers, "resources": info, "order": "set, then episode ID",
                    "peak_rss_mib_max": max((r.get("peak_rss_mib") or 0.0 for r in results.values()), default=None)},
        "episodes": {name: {episode: {k: v for k, v in reading.items() if k != "schema_version"}
                            for episode, reading in readings[name].items()} for name in SETS},
        "errors": {f"{name}/{episode}": r["error"] for (name, episode), r in sorted(results.items()) if r["status"] != "ok"},
    }
    path = stage.step_path(out, f"p2_03c_2_causes_{front}")
    common.write_json(path, body)
    for name in SETS:
        arm = body["arms"][name]
        if arm:
            say(f"{front} {name}: misplaced {arm['misplaced']} of {arm['in_scope']} in-scope fragments, "
                f"fragmented {arm['fragmented']}")
    say(f"{front}: {len(tasks) - len(failed)} jobs read, {len(failed)} failed, {len(differing)} replays differ; wrote {path}")
    if args.export:
        target = common.ROOT / "results" / f"p2_03c_2_causes_{front}_{str(ctx['state']['commit'])[:7]}.json"
        shutil.copyfile(path, target)
        say(f"exported {target} (sha256 {common.file_sha256(target)})")
    if failed:
        return 1
    return 0 if not differing else 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    commands = (("m1", cmd_m1), ("m1-report", cmd_m1_report), ("inventory", cmd_inventory), ("frozen", cmd_frozen),
                ("ceilings", cmd_ceilings), ("og", cmd_og), ("gate", cmd_gate), ("causes", cmd_causes))
    runs = ("m1", "frozen", "ceilings", "og")
    for name, func in commands:
        p = sub.add_parser(name)
        p.add_argument("--data-root", default="/root/autodl-tmp")
        p.add_argument("--out", default="/root/autodl-tmp/p2_runs/p2-03b")
        p.add_argument("--frozen-root", help="clean detached worktree of the frozen commit (jobs)")
        p.add_argument("--front-end", choices=stage.FRONT_ENDS, required=True)
        p.add_argument("--workers", type=int, help="cap the derived worker count")
        p.add_argument("--allow-dirty", action="store_true", help="a dry check on a dirty checkout (no export)")
        if name == "ceilings":
            p.add_argument("--arm", choices=CEILINGS, required=True)
        if name in runs:
            p.add_argument("--retry-failed", action="store_true")
            p.add_argument("--min-free-gib", type=float, default=20.0)
        elif name != "inventory":
            p.add_argument("--export", action="store_true", help="copy the step file to results/")
        p.set_defaults(func=func)
    args = parser.parse_args(argv)
    if args.command in runs and not args.frozen_root:
        parser.error(f"{args.command} needs --frozen-root")
    try:
        return int(args.func(args))
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
