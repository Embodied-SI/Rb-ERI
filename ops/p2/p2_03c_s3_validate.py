#!/usr/bin/env python3
"""P2-S3 for constrained repair (CR): the validation entry.  Delivery 4: the validation arms of item S6 and the
report with R-A and R-B1 (item S7).

Registered in docs/DECISIONS.md, "Ruling on 2026-12-10: P2-S3 supplement of P2-03b-P for the learned CR heads"
(items S6 to S8) and "Ruling on 2026-12-13: rounds r1 and t1 run under U on both front ends" (item 4: a front end
whose check S-sel-t1 is not met runs no validation arm).  Planned: reviewed by the user before any run (D-059);
no validation file has been read by this code.  Config: ``configs/p2/p2_03c_heads.json``, block ``validation``.

Every subcommand needs ``--front-end instance|sam2`` and is refused unless, for that front end, the S-sel-t1 step
passed, its configuration is the one the configuration rule gives, and the five t1 heads files carry the digests
the t1 training step recorded (the heads are frozen before any ceiling of the validation set runs).

  inventory            file presence of every input of the five job sets; reads no content
  frozen               the frozen memory: the ``observe`` arm with no candidate type (``p2_03b_job.py``).  With
                       ``--p2-02-out`` each job names the released P2-02 frozen job of its house and seed and
                       fails unless it ends in that job's final memory
  cr                   CR (the t1 heads of head seed s decide, memory seed s) and CR with every F and G row
                       refused (``p2_03c_learned_job.py``, round ``val``)
  t-cr                 the public ceiling T-CR: the teacher decides (``p2_03c_harvest_job.py``, round ``val``)
  og                   the oracle bound OG under ``archived`` with initialisation (b) (``p2_03b_job.py``)
  report [--export]    refused until every job of the five sets is done, so the validation set is read once:
                       R-A, then R-B1 when R-A passes, the claim of item S7 and the reported quantities.
                       Exit 0 when R-A passes, 3 when it does not (a negative result of the learned arm)
  causes [--export]    reported, not gating: the cause table, the strata and the fragmented share per arm
                       (``identity_revision.p2_03c_causes``), from ``history.json.gz`` of the jobs the report read

- Houses and seeds: the 43 validation episodes of the front end, memory seeds 7, 19, 31, 43, 59; 215 jobs per set.
- Read boundary: the validation roots of the front end, the validation side files, the t1 heads and, for the
  frozen set, the P2-02 frozen jobs; no ``test/*`` or ``s3-05-run/*`` path (``p2_common.refuse_paths``).
- Writes: ``<out>/jobs/p2_03c_s3_val/<front>/validation/<episode>/s<seed>/{observe, CR-b-U, CR-b-U-refuse_FG,
  T_CR-b, OG-b-archived}/`` and the steps below.  No training reads these directories.
- Resume: a job that is done is kept; a failed job blocks until ``--retry-failed`` sets it aside; nothing is
  overwritten.
- Workers.  ``frozen`` and ``og``: the pool of ``p2_03b.run_jobs`` (vCPU - 2, the P2-02 memory rule).  ``cr`` and
  ``t-cr``: the same pool capped as the learned jobs are, per worker = max(``per_worker_gib_floor``, ``headroom``
  x the largest peak of the done r0, S-sel-t1 and validation jobs of the front end).  A validation house larger
  than every measured one can still be killed for memory; its job is then failed, kept, and rerun with
  ``--retry-failed`` and a smaller ``--workers``.  ``causes``: one process per job, 3 GiB each.
- Steps: ``steps/p2_03c_s3_val_inventory_<front>.json``, ``steps/run_p2_03c_s3_val_<frozen|cr|t_cr|og>_<front>.json``,
  ``steps/p2_03c_s3_val_report_<front>.json`` (export ``results/p2_03c_s3_validation_<front>_<commit7>.json``),
  ``steps/p2_03c_s3_val_causes_<front>.json`` (export ``results/p2_03c_s3_validation_causes_<front>_<commit7>.json``).
- Exit: 0 done; 1 a job failed; 2 refused; 3 inputs missing, R-A not passed, or a causes replay differs.

Example ``steps/p2_03c_s3_val_report_instance.json`` (abridged)::

  {"front_end": "instance", "houses": 43, "seeds": [7, 19, 31, 43, 59], "configuration": "U",
   "bounds": {"T_CR": {"mean_advantage": 0.084, ...}, "OG": {"mean_advantage": 0.21, ...}},
   "r_a": {"criteria": [{"name": "R-A IDF1", "needed_point": 0.042, "gate": {...}, "passed": true}, ...], "passed": true},
   "r_b1": {"criteria": [...], "evaluated": true, "passed": false},
   "claim": {"r_a": "pass", "r_b1": "fail", "allowed": "The heads keep at least half of what the public ..."},
   "s_sel_t1": {"s_sel": {"learned_minus_frozen": 0.0534, "needed": 0.042, ...}, "t1_minus_t0": 0.0033, ...},
   "mean_metrics": {"frozen": {"idf1": {"mean": 0.89, "runs": 215}, ...}, "CR": {...}, ...},
   "agreement": {"CR": {"registered:split": {"rows": 901234, "positives": 812, "accepted": 954, ...}, ...}, "CR_noFG": {...}},
   "integrity": {"frozen_edit_free": 215, "frozen_ending_in_the_p2_02_job": 215}}
"""

from __future__ import annotations

import argparse
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)
import p2_02_replay as replay  # noqa: E402  (job_state)
import p2_03b as stage  # noqa: E402  (context, arm_job, run_jobs, steps)
import p2_03b_gate_sam2 as gate_sam2  # noqa: E402  (frozen_edits, edits_free)
import p2_03c as ceilings  # noqa: E402  (the P2-03c-2 settings; pooled, lineage_block, causes_task)
import p2_03c_s3 as r0_entry  # noqa: E402  (CONFIG_PATH, JOB_SCRIPT of the harvest job, r0_jobs)
import p2_03c_s3_learn as learn  # noqa: E402  (heads_file, chosen_configuration, run_learned, pooled_agreement)

READER = "p2_03c_s3_validate"
SETS = ("frozen", "CR", "CR_noFG", "T_CR", "OG")
#: subcommand -> (the sets it runs, the step suffix).
RUNS = {"frozen": (("frozen",), "frozen"), "cr": (("CR", "CR_noFG"), "cr"), "t-cr": (("T_CR",), "t_cr"), "og": (("OG",), "og")}
REFUSE_OF = {"CR": "none", "CR_noFG": "FG"}
#: The sets whose observer summary carries the blocks of the constrained arm (rows per family, links, vetoes).
CONSTRAINED = ("CR", "CR_noFG", "T_CR")


def say(text: str) -> None:
    print(f"[p2-03c-s3-val] {text}", flush=True)


def load_config() -> dict[str, Any]:
    from identity_revision import p2_03c_validation as rules

    config = learn.load_config()
    try:
        rules.validate_protocol(config)
    except ValueError as exc:
        raise common.EntryRefusal(f"{r0_entry.CONFIG_PATH.name} differs from the registered constants: {exc}") from exc
    return config


def setting(ctx: dict[str, Any], config: dict[str, Any], front: str) -> dict[str, Any]:
    """What every subcommand needs, after the refusals of the module docstring: the configuration, the five t1
    heads with their digests, the P2-03c-2 settings and the validation episodes."""

    out, block = Path(ctx["args"].out), config["validation"]
    check = stage.require_step(out, f"p2_03c_s3_s_sel_t1_{front}")
    if not check["passed"]:
        raise common.EntryRefusal(f"S-sel-t1 is not met on {front}: its learned arm is a negative result on the selection "
                                  "houses and no validation arm of the front end runs (ruling of 2026-12-13)")
    chosen = learn.chosen_configuration(out, front)
    if check["configuration"] != chosen:
        raise common.EntryRefusal(f"the S-sel-t1 step of {front} read {check['configuration']}, the configuration is {chosen}")
    if not stage.require_step(out, f"p2_03c_2_gate_{front}")["passed"]:
        raise common.EntryRefusal(f"the gate step says C-CR did not pass on {front}")
    train = stage.require_step(out, f"p2_03c_s3_train_t1_{front}")
    recorded = {int(item["seed"]): item["sha256"] for item in train["payloads"] if item["configuration"] == chosen}
    heads = {}
    for seed in block["seeds"]:
        path = learn.heads_file(out, front, block["head_round"], chosen, int(seed))
        if not path.is_file() or recorded.get(int(seed)) != common.file_sha256(path):
            raise common.EntryRefusal(f"{path} is not the heads file the t1 training step of {front} recorded")
        heads[int(seed)] = {"path": str(path), "sha256": recorded[int(seed)]}
    read_on = heads[int(config["learned"]["s_sel_t1_seed"])]["sha256"]
    if check["payloads"]["t1"] != read_on:
        raise common.EntryRefusal(f"S-sel-t1 of {front} was read on the heads {check['payloads']['t1'][:12]}, the file on "
                                  f"disk is {read_on[:12]}")
    found = ceilings.settings_2(ctx, ceilings.load_config(), front)
    episodes = stage.episodes(ctx, front, block["split"])
    if len(episodes) != int(block["houses"]):
        raise common.EntryRefusal(f"{len(episodes)} validation episodes of {front}, not {block['houses']}")
    return {"configuration": chosen, "heads": heads, "initialisation": found["initialisation"], "s1_mode": found["s1_mode"],
            "families": found["m1"]["families"], "episodes": episodes,
            "s_sel_t1": {"passed": True, "code": check["code"], "s_sel": check["s_sel"], "mean_idf1": check["mean_idf1"],
                         "t1_minus_t0": check["t1_minus_t0"]}}  # CR(t1) - CR(t0) is reported with the validation


def run_name(job: dict[str, Any]) -> str:
    return f"{job['episode_id']}/s{int(job['seed'])}"


# --------------------------------------------------------------------------
# job specs
# --------------------------------------------------------------------------

def jobs_of(ctx: dict[str, Any], config: dict[str, Any], front: str, found: dict[str, Any], name: str) -> list[dict[str, Any]]:
    """The job specs of one set of ``SETS``: every validation episode at every memory seed."""

    from identity_revision import p2_03c_arms as cr
    from identity_revision import p2_03c_learned as learned

    if name not in SETS:
        raise common.EntryRefusal(f"no validation set {name}")
    args, block = ctx["args"], config["validation"]
    init, chosen, split = found["initialisation"], found["configuration"], block["split"]
    jobs = []
    for episode, frames in found["episodes"].items():
        side = stage.side_file(args, front, split, episode)
        for seed in (int(value) for value in block["seeds"]):
            shared = dict(phase=block["phase"], front=front, split=split, episode=episode, frames=frames, seed=seed,
                          s1_mode=found["s1_mode"], hc_cell=None, hc_tau=None, reading=False)
            if name == "frozen":
                job = stage.arm_job(ctx, arm="observe", types=[], initialisation="a", label_rows=False, side_file=None,
                                    reference=stage.p2_02_reference(args, ctx["p02"], front, split, episode, seed), **shared)
            elif name == "OG":
                job = stage.arm_job(ctx, arm="OG", types=None, initialisation=init, label_rows=False, side_file=None,
                                    tag=f"{init}-{cr.CLOSURE}", **shared)
                job["revision"] = {"variant": cr.CLOSURE}
            elif name == "T_CR":
                job = stage.arm_job(ctx, arm="T_CR", types=None, initialisation=init, label_rows=True, side_file=side,
                                    tag=init, **shared)
                job["revision"] = {"variant": cr.CLOSURE, "constrained": {"arm": "T_CR", "families": found["families"]}}
                job["harvest"] = {"round": block["job_round"], "reference_job": None}
            else:
                refuse, head = REFUSE_OF[name], found["heads"][seed]
                tag = f"{init}-{chosen}" if refuse == "none" else f"{init}-{chosen}-refuse_{refuse}"
                job = stage.arm_job(ctx, arm=learned.ARM, types=None, initialisation=init, label_rows=True, side_file=side,
                                    tag=tag, **shared)
                job["revision"] = {"variant": cr.CLOSURE, "constrained": {"arm": learned.ARM, "families": found["families"]}}
                job["learned"] = {"round": block["job_round"], "configuration": chosen, "head_seed": seed,
                                  "payload": head["path"], "payload_sha256": head["sha256"], "refuse": refuse,
                                  "frozen_job": None}
            jobs.append(job)
    return jobs


def job_inputs(job: dict[str, Any]) -> list[str]:
    """The paths one job reads: its roots, its episode directories and, when it names them, its side file, its
    heads payload and the P2-02 frozen job."""

    argv = job["audit_argv"]
    paths = [*job["read_paths"],
             *(Path(argv[argv.index(option) + 1]) / job["episode_id"] for option in ("--cache-root", "--geometry-root")),
             *(job[key] for key in ("side_file", "reference_job") if job.get(key))]
    if job.get("learned"):
        paths.append(job["learned"]["payload"])
    return [str(path) for path in paths]


def cmd_inventory(args: argparse.Namespace) -> int:
    config = load_config()
    ctx = stage.context(args)
    front, out = args.front_end, Path(args.out)
    found = setting(ctx, config, front)
    wanted: dict[str, set[str]] = {}
    for name in SETS:
        for job in jobs_of(ctx, config, front, found, name):
            for path in job_inputs(job):
                wanted.setdefault(path, set()).add(name)
    common.refuse_paths(list(wanted), reader=READER)
    missing = {path: sorted(sets) for path, sets in sorted(wanted.items()) if not Path(path).exists()}  # presence only
    body = {"step": "P2-S3 CR, validation inventory: file presence of the inputs of the five job sets, no content read",
            "decision": config["decision"], "code": ctx["state"], "written_utc": common.utc_now(), "front_end": front,
            "episodes": len(found["episodes"]), "seeds": list(config["validation"]["seeds"]),
            "p2_02_out": getattr(args, "p2_02_out", None), "paths": len(wanted), "missing": missing, "complete": not missing}
    path = stage.step_path(out, f"p2_03c_s3_val_inventory_{front}")
    common.write_json(path, body)
    say(f"{front}: {len(wanted)} paths, {len(missing)} missing" + (f", e.g. {sorted(missing)[:2]}" if missing else "")
        + f"; wrote {path}")
    return 0 if not missing else 3


def cmd_run(args: argparse.Namespace) -> int:
    names, suffix = RUNS[args.command]
    config = load_config()
    ctx = stage.context(args)
    front, out = args.front_end, Path(args.out)
    found = setting(ctx, config, front)
    inventory = stage.require_step(out, f"p2_03c_s3_val_inventory_{front}")
    if not inventory["complete"]:
        raise common.EntryRefusal(f"the validation inventory of {front} lists {len(inventory['missing'])} missing paths")
    jobs = [job for name in names for job in jobs_of(ctx, config, front, found, name)]
    absent = [job["reference_job"] for job in jobs if job.get("reference_job") and not Path(job["reference_job"]).is_file()]
    if absent:
        raise common.EntryRefusal(f"{len(absent)} P2-02 frozen jobs are not under --p2-02-out, e.g. {absent[:2]}")
    step = f"p2_03c_s3_val_{suffix}_{front}"
    if names in (("frozen",), ("OG",)):
        stage.JOB_SCRIPT = learn.REGISTERED_JOB_SCRIPT
        receipt = stage.run_jobs(ctx, jobs, step=step)
    else:
        trained = learn.setting(ctx, config, front)
        measured = [*trained["r0"].values(),
                    *learn.selection_t1_jobs(ctx, config, front, trained, found["configuration"]),
                    *(job for name in CONSTRAINED for job in jobs_of(ctx, config, front, found, name))]
        script = r0_entry.JOB_SCRIPT if names == ("T_CR",) else learn.LEARNED_JOB_SCRIPT
        receipt = learn.run_learned(ctx, config, jobs, step=step, measured=measured, script=script)
    return 0 if receipt["complete"] else 1


# --------------------------------------------------------------------------
# the report
# --------------------------------------------------------------------------

def done_sets(ctx: dict[str, Any], config: dict[str, Any], front: str, found: dict[str, Any]) -> dict[str, list]:
    """The five job sets, refused unless every job is done: nothing of the validation set is read before."""

    sets = {name: jobs_of(ctx, config, front, found, name) for name in SETS}
    common.refuse_paths([job["out"] for jobs in sets.values() for job in jobs], reader=READER)
    for name, jobs in sets.items():
        missing = [job["job_id"] for job in jobs if replay.job_state(Path(job["out"])) != "done"]
        if missing:
            raise common.EntryRefusal(f"{len(missing)} jobs of the set {name} are not done, e.g. {missing[:2]}")
    return sets


def job_body(job: dict[str, Any], name: str) -> dict[str, Any]:
    """``p2_job.json`` of a done job, after checking that it is the job of its spec: arm, house, seed, revision,
    for a frozen job no executed edit, for a learned job the heads and the refusal of the spec."""

    body = common.load_json(Path(job["out"]) / "p2_job.json")
    ran = (body.get("arm"), body.get("front_end"), body.get("phase"), body.get("split"), body.get("episode_id"),
           int(body.get("seed", -1)), body.get("initialisation"), body.get("revision"))
    wanted = (job["arm"], job["front_end"], job["phase"], job["split"], job["episode_id"], int(job["seed"]),
              job["initialisation"], job.get("revision"))
    if ran != wanted:
        raise common.EntryRefusal(f"{job['job_id']}: the job file is {ran}, not {wanted}")
    if name == "frozen":
        edits = gate_sam2.frozen_edits(body)
        if not gate_sam2.edits_free(edits):
            raise common.EntryRefusal(f"{job['job_id']} is not an edit-free observe job: {edits}")
    if name in REFUSE_OF:
        fields = ("round", "configuration", "head_seed", "refuse", "payload_sha256")
        ran_heads = {field: (body.get("learned") or {}).get(field) for field in fields}
        if ran_heads != {field: job["learned"][field] for field in fields}:
            raise common.EntryRefusal(f"{job['job_id']} ran {ran_heads}, not the heads and refusal of its spec")
    return body


def row_of(body: dict[str, Any], name: str) -> dict[str, Any]:
    from identity_revision import p2_03b_report as report

    if name in ("frozen", "OG"):
        return report.job_row(body, arm=name)
    return {**report.job_row(body, arm="T_B1"), "arm": name}  # report.ARMS lists no CR arm; the fields are the same


def mean_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per metric the mean over the runs where it is defined, and that count."""

    out = {}
    for metric in sorted(rows[0]["metrics"]):
        values = [float(row["metrics"][metric]) for row in rows if row["metrics"][metric] is not None]
        out[metric] = {"mean": sum(values) / len(values) if values else None, "runs": len(values)}
    return out


def cmd_report(args: argparse.Namespace) -> int:
    from identity_revision import p2_03b_report as report
    from identity_revision import p2_03c_validation as rules

    config = load_config()
    ctx = stage.context(args)
    if args.export and ctx["state"]["dirty"]:
        raise common.EntryRefusal("an export needs a clean checkout")
    front, out, block = args.front_end, Path(args.out), config["validation"]
    found = setting(ctx, config, front)
    sets = done_sets(ctx, config, front, found)
    bodies = {name: {run_name(job): job_body(job, name) for job in jobs} for name, jobs in sets.items()}
    rows = {name: [row_of(body, name) for body in bodies[name].values()] for name in SETS}
    try:
        reading = rules.evaluate([row for name in SETS for row in rows[name]], expected_houses=int(block["houses"]))
    except ValueError as exc:
        raise common.EntryRefusal(f"the rules cannot be read: {type(exc).__name__}: {exc}") from exc
    summaries = {name: {run: body["observer"]["summary"] for run, body in bodies[name].items()} for name in CONSTRAINED}
    journals = {name: [body["observer"].get("journal") or {} for body in bodies[name].values()] for name in SETS}
    checked = [(body.get("integrity") or {}).get("final_memory_identical") for body in bodies["frozen"].values()]
    body = {
        "check": "P2-S3 CR, items S6 and S7: the validation arms, R-A, R-B1 and the claim", "decision": config["decision"],
        "code": ctx["state"], "config_sha256": common.file_sha256(r0_entry.CONFIG_PATH), "written_utc": common.utc_now(),
        "front_end": front, "split": block["split"], "configuration": found["configuration"],
        "heads": {str(seed): item["sha256"] for seed, item in found["heads"].items()}, "s_sel_t1": found["s_sel_t1"],
        "families": found["families"], "initialisation": found["initialisation"], **reading,
        "mean_metrics": {name: mean_metrics(rows[name]) for name in SETS},
        "mean_metrics_by_seed": {name: {str(seed): mean_metrics([row for row in rows[name] if row["seed"] == int(seed)])
                                        for seed in block["seeds"]} for name in SETS},
        "agreement": {name: learn.pooled_agreement(bodies[name]) for name in REFUSE_OF},
        "candidates": {name: ceilings.pooled([item["first_pass"] for item in summaries[name].values()]) for name in CONSTRAINED},
        "second_pass": {name: ceilings.pooled([item["second_pass"] for item in summaries[name].values()]) for name in CONSTRAINED},
        "links": {name: ceilings.pooled([item["links"] for item in summaries[name].values()]) for name in CONSTRAINED},
        "veto": {name: ceilings.pooled([item["veto"] for item in summaries[name].values()]) for name in CONSTRAINED},
        "recall_miss": {name: report.sum_counts(item.get("recall_miss") or {} for item in summaries[name].values())
                        for name in CONSTRAINED},
        "edits_per_job": {name: {kind: sum(int(journal.get(kind) or 0) for journal in items) / len(items)
                                 for kind in ("splits", "merges")} for name, items in journals.items()},
        "splits_per_lineage": {name: ceilings.lineage_block({run: item["splits_per_lineage"]
                                                             for run, item in summaries[name].items()}) for name in CONSTRAINED},
        "integrity": {"frozen_edit_free": len(bodies["frozen"]),
                      "frozen_ending_in_the_p2_02_job": sum(1 for value in checked if value is True),
                      "frozen_without_a_p2_02_job": sum(1 for value in checked if value is None)},
        "not_in_this_file": "the cause table, the strata and the fragmented share per arm (subcommand causes)",
        "rows": [row for name in SETS for row in rows[name]],
        "inputs": {name: {run_name(job): {"job": job["out"],
                                          "receipt_sha256": common.file_sha256(Path(job["out"]) / stage.RECEIPT)}
                          for job in jobs} for name, jobs in sets.items()},
        "on_failure": "R-A not passed: a negative result of the learned arm on this front end; no further learned SPLIT "
                      "or MERGE design runs on the frozen memory in paper two without a new decision (item S8)",
        "passed": bool(reading["r_a"]["passed"])}
    path = stage.step_path(out, f"p2_03c_s3_val_report_{front}")
    common.write_json(path, body)
    learned_gate = reading["reported"]["idf1"]["CR-frozen"]
    say(f"{front}: CR - frozen IDF1 {learned_gate['mean_advantage']:+.4f}, lower bound "
        f"{learned_gate['lower_bound_two_level']:+.4f}, 82-1 {learned_gate['stable_82_1']}; R-A {reading['claim']['r_a']}, "
        f"R-B1 {reading['claim']['r_b1']}; wrote {path}")
    if args.export:
        target = common.ROOT / "results" / f"p2_03c_s3_validation_{front}_{ctx['state']['commit'][:7]}.json"
        shutil.copyfile(path, target)
        say(f"exported {target} (sha256 {common.file_sha256(target)})")
    return 0 if body["passed"] else 3


def cmd_causes(args: argparse.Namespace) -> int:
    from identity_revision import p2_03c_causes as causes

    config = load_config()
    ctx = stage.context(args)
    if args.export and ctx["state"]["dirty"]:
        raise common.EntryRefusal("an export needs a clean checkout")
    front, out, block = args.front_end, Path(args.out), config["validation"]
    read = stage.require_step(out, f"p2_03c_s3_val_report_{front}")  # the rules are read first; this reader comes after
    sets = done_sets(ctx, config, front, setting(ctx, config, front))
    tasks, stored = [], {}
    for name, jobs in sets.items():
        for job in jobs:
            folder, run = Path(job["out"]), run_name(job)
            if common.file_sha256(folder / stage.RECEIPT) != ((read["inputs"].get(name) or {}).get(run) or {}).get("receipt_sha256"):
                raise common.EntryRefusal(f"{job['job_id']} is not the job the report read (receipt digest)")
            if ceilings.CAUSES_FILE not in (common.load_json(folder / stage.RECEIPT).get("outputs") or {}):
                raise common.EntryRefusal(f"{job['job_id']}: its receipt names no {ceilings.CAUSES_FILE}")
            stored[(name, run)] = common.load_json(folder / "p2_job.json")["analysis"]["idf1"]
            tasks.append({"set": name, "episode": run, "job": str(folder)})
    info = common.resources()
    per_worker = float(block["causes_per_worker_gib"])
    cpu = common.cpu_workers(info)
    memory = common.memory_workers(info, reserve_gib=8.0, per_worker_gib=per_worker)  # as p2_03c.cmd_causes
    workers = max(1, min(len(tasks), cpu, memory or cpu, args.workers or len(tasks)))
    say(f"{front}: {len(tasks)} jobs of {len(SETS)} sets, {workers} workers")
    results: dict[tuple[str, str], dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(ceilings.causes_task, task) for task in tasks]):
            result = future.result()
            results[(result["set"], result["episode"])] = result
            if result["status"] != "ok":
                say(f"{result['set']} {result['episode']}: {result['error']}")
    failed = sorted(f"{name}/{run}" for (name, run), result in results.items() if result["status"] != "ok")
    differing = [{"set": name, "run": run, "replayed": result["reading"]["idf1_counts"],
                  "stored": {field: stored[(name, run)][field] for field in result["reading"]["idf1_counts"]}}
                 for (name, run), result in sorted(results.items()) if result["status"] == "ok"
                 and any(int(value) != int(stored[(name, run)][field]) for field, value in result["reading"]["idf1_counts"].items())]
    readings = {name: {run: result["reading"] for (found, run), result in sorted(results.items())
                       if found == name and result["status"] == "ok"} for name in SETS}
    body = {"check": "P2-S3 CR, reported beside R-A and R-B1, not gating: causes and strata of the misplaced fragments at "
                     "the episode end (validation)",
            "decision": config["decision"], "code": ctx["state"], "config_sha256": common.file_sha256(r0_entry.CONFIG_PATH),
            "written_utc": common.utc_now(), "front_end": front, "split": block["split"],
            "schema_version": causes.SCHEMA_VERSION, "report_step": {"passed": read["passed"], "code": read["code"]},
            "definitions": ceilings.load_config()["p2_03c_2"]["causes"]["definitions"],
            "arms": {name: causes.pool(readings[name]) if readings[name] else None for name in SETS},
            "consistency": {"jobs": len(tasks), "failed": failed, "replays_differing_from_their_job": differing,
                            "passed": not failed and not differing},
            "workers": {"cpu_workers": cpu, "memory_cap": memory, "per_worker_gib": per_worker, "workers": workers,
                        "workers_cap": args.workers, "resources": info, "order": "set, then episode ID, then seed",
                        "peak_rss_mib_max": max((r.get("peak_rss_mib") or 0.0 for r in results.values()), default=None)},
            "errors": {f"{name}/{run}": result["error"] for (name, run), result in sorted(results.items())
                       if result["status"] != "ok"}}
    path = stage.step_path(out, f"p2_03c_s3_val_causes_{front}")
    common.write_json(path, body)
    say(f"{front}: {len(tasks) - len(failed)} jobs read, {len(failed)} failed, {len(differing)} replays differ; wrote {path}")
    if args.export:
        target = common.ROOT / "results" / f"p2_03c_s3_validation_causes_{front}_{ctx['state']['commit'][:7]}.json"
        shutil.copyfile(path, target)
        say(f"exported {target} (sha256 {common.file_sha256(target)})")
    if failed:
        return 1
    return 0 if not differing else 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    commands = (("inventory", cmd_inventory), *((name, cmd_run) for name in RUNS), ("report", cmd_report),
                ("causes", cmd_causes))
    for name, func in commands:
        p = sub.add_parser(name)
        p.add_argument("--data-root", default="/root/autodl-tmp")
        p.add_argument("--out", default="/root/autodl-tmp/p2_runs/p2-03b")
        p.add_argument("--frozen-root", help="clean detached worktree of the frozen commit (jobs)")
        p.add_argument("--p2-02-out", help="the P2-02 output root: the frozen jobs the frozen set is checked against")
        p.add_argument("--front-end", choices=stage.FRONT_ENDS, required=True)
        p.add_argument("--workers", type=int, help="cap the derived worker count")
        p.add_argument("--allow-dirty", action="store_true", help="a dry check on a dirty checkout (no export)")
        if name in RUNS:
            p.add_argument("--retry-failed", action="store_true")
            p.add_argument("--min-free-gib", type=float, default=20.0)
        if name in ("report", "causes"):
            p.add_argument("--export", action="store_true", help="copy the step file to results/")
        p.set_defaults(func=func)
    args = parser.parse_args(argv)
    if args.command in RUNS and not args.frozen_root:
        parser.error(f"{args.command} needs --frozen-root")
    try:
        return int(args.func(args))
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
