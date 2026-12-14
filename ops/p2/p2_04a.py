#!/usr/bin/env python3
"""P2-04 Stage A, the ``on`` and ``part_of`` edges (DECISIONS P2-04-P Sections 5 to 8; steps P2-04-2 to P2-04-5): the
stage entry.

Planned: reviewed by the user before any run (D-059).  One job is ``ops/p2/p2_04a_job.py`` (one replay of an episode
with one edge layer per arm); the methods are ``src/identity_revision/p2_04a_*.py``.  Constants:
``configs/p2/p2_04a_protocol.json``; truth, the ``derived`` rule and the bootstrap: ``configs/p2/p2_04_protocol.json``.

Nothing runs without the run record ``configs/p2/p2_04a_run.json`` (status ``approved``), which the user's go for a
step creates.  It names, per step, the front ends that may run, and per front end the base memory (ruling item 2 (a)
of 2026-12-15).  Only the frozen base is wired.  Example::

    {"schema_version": "p2-04a-run-record-v1", "status": "approved", "decision": "DECISIONS, 'Ruling on ...'",
     "user": "<the user's words>", "steps": {"ceilings": ["instance", "sam2"], "checks": ["instance", "sam2"]},
     "base": {"instance": "frozen", "sam2": "frozen"}}

Subcommands, in order; each refuses until the receipts it depends on exist under ``<out>/steps``:

P2-04-2 (P2-dev, seed 7):
  ceilings  --front-end F   ``rule`` and ``T-E`` on every P2-dev episode -> <out>/jobs/ceilings/F/...  Needs
                            --p2-04-out: each job's final node memory is checked against the P2-04-0 frozen job's.
  checks    --front-end F   checks 4 to 6 (``p2_04a_report.checks``) -> <out>/steps/checks_F.json; exit 3 when a
                            check fails (then a ruling).  ``train_heads`` in the receipt is check 5's room.
P2-04-3 (training and selection houses of ruling 104-1, seed 7):
  harvest   --front-end F --round r0|r1   r0 rolls out ``rule`` (labels and persistence counts on); r1 rolls out
                            ``learned`` with the t0 heads.  r1 is refused when check 5 left no room.
  train     --front-end F --round t0|t1   t0: the persistence fit on the training houses, then, when check 5 left
                            room, the coverage and imitation checks (7 and 8) and the seed 7 heads on r0.  t1: the
                            heads of every seed of F on r0 + r1, and check 9 (the t0 heads' held-out loss on r0 and
                            r1 of the selection houses).  Exit 3 when a check needs a ruling.
P2-04-4 (validation; instance 5 seeds, SAM 2.1 seed 7):
  validate  --front-end F   ``rule``, ``persist``, ``T-E`` and, with heads, ``LinkOnly``, ``learned``, ``NoVersion``,
                            all in one replay per (episode, seed).  Needs --p2-02-out (base digests).
P2-04-5:
  report    [--front-end F ...]   rule R-E on instance, the one-seed column on SAM 2.1, sums of recall_miss,
                            amortization, violations and store sizes; with part_of, R-P and check 11 (``by_type``)
                            -> --export (results/p2_04a_<edge types>_<commit7>.json).
Integrity (Section 7 item 10):
  recheck   --step S --front-end F --episode-id E [--seed N]   replay one finished job into <out>/recheck and
                            compare the content of its arm files and its row (without the frozen audit's timings);
                            exit 3 on a difference.

Edge types (``RUN_EDGE_TYPES``).  The jobs generate the rows of these edge types; ``on`` always.  ``part_of`` (R3-b)
runs only when the protocol's ``constants_r3b`` are approved and the run record lists it under ``edge_types``.  Then
checks 4 to 6 are computed per edge type (``by_type`` in the checks receipt; ``room_types`` names the edge types
whose check 5 leaves room), the heads of those types are trained and the other types follow the rule in a learned
arm, and the report adds rule R-P with the asset strata and check 11 on instance (seen assets: those of the r0
harvest jobs of the training and selection houses) and the strata on SAM 2.1.

Readers refuse any path containing ``/test/`` or ``s3-05-run`` and any path a test-root marker covers.  Workers, the
resume and set-aside rules and the disk guard are P2-02's pool (``p2_02_replay.run_pool``): min(vCPU - 2,
floor((cgroup memory.max - 8 GiB) / per worker)), one thread per process, largest episode first.  The first run of a
step is its largest episode alone (``--episode``), to read the peak memory of a multi-arm job from its receipt
before the pool is sized (``--per-worker-gib``).

Example (server; paths resolved there, not guessed):

  python -X utf8 ops/p2/p2_04a.py ceilings --front-end instance --data-root /root/autodl-tmp \
      --out /root/autodl-tmp/p2_runs/p2-04a --frozen-root /root/p2-frozen-dea8c20 \
      --p2-04-out /root/autodl-tmp/p2_runs/p2-04 --episode <largest P2-dev episode>
  python -X utf8 ops/p2/p2_04a.py checks --front-end instance --out /root/autodl-tmp/p2_runs/p2-04a
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)
import p2_02_replay as replay  # noqa: E402
import p2_03b as p03b_entry  # noqa: E402  (split_roots, train_houses)
import p2_03b_side as side_entry  # noqa: E402  (episodes per split)
import p2_04 as p04_entry  # noqa: E402  (the P2-04-0 protocol: truth, derived rule, bootstrap)
import p2_04a_job  # noqa: E402

READER = "p2_04a"
PROTOCOL_PATH = common.ROOT / "configs" / "p2" / "p2_04a_protocol.json"
JOB_SCRIPT = HERE.parent / "p2_04a_job.py"
SCHEMA_VERSION = "p2-04a-stage-v1"
RUN_RECORD_SCHEMA = "p2-04a-run-record-v1"
FRONT_ENDS = ("instance", "sam2")
#: The edge types the jobs generate.  ``part_of`` (R3-b) joins when its proposed constants are approved and its code
#: is reviewed; until then a job carries the ``on`` rows only.
RUN_EDGE_TYPES = ("on",)
DEV_SEED = 7
SEEDS = {"instance": (7, 19, 31, 43, 59), "sam2": (7,)}
#: The variant the P2-02 pool orders jobs by (it knows P2-02's variants only).
POOL_VARIANT = "frozen"
#: step -> split, arms of one replay, the arm whose persistence counts are taken, whether candidate rows are kept
STEPS = {
    "ceilings": {"split": "p2_dev", "arms": ("rule", "T-E"), "count_persistence": (), "keep_rows": True},
    "harvest_r0": {"split": "train", "arms": ("rule",), "count_persistence": ("rule",), "keep_rows": True},
    "harvest_r1": {"split": "train", "arms": ("learned",), "count_persistence": (), "keep_rows": True},
    "validate": {"split": "validation", "arms": ("rule", "persist", "T-E"), "count_persistence": (), "keep_rows": False},
}
LEARNED_VALIDATION_ARMS = ("LinkOnly", "learned", "NoVersion")
RUN_STEPS = ("ceilings", "checks", "harvest_r0", "train_t0", "harvest_r1", "train_t1", "validate", "report")


def say(text: str) -> None:
    print(f"[p2-04a {time.strftime('%H:%M:%S')}] {text}", flush=True)


def stage_constants() -> dict[str, Any]:
    """The ``stage`` block of the protocol file, from this module's constants."""

    from identity_revision import p2_04a_report as report

    return {"schema_version": SCHEMA_VERSION, "edge_type": report.EDGE_TYPE, "run_record": "configs/p2/p2_04a_run.json",
            "dev_seed": DEV_SEED, "seeds": {front: list(seeds) for front, seeds in SEEDS.items()},
            "run_steps": list(RUN_STEPS), "edge_types": list(RUN_EDGE_TYPES),
            "steps": {name: {"split": spec["split"], "arms": list(spec["arms"]),
                             "count_persistence": list(spec["count_persistence"]), "keep_rows": spec["keep_rows"]}
                      for name, spec in STEPS.items()},
            "learned_validation_arms": list(LEARNED_VALIDATION_ARMS), "wired_bases": list(p2_04a_job.WIRED_BASES),
            "report": {"ceiling_f1_min": report.CEILING_F1_MIN, "room_min": report.ROOM_MIN,
                       "r_e_f1_min": report.R_E_F1_MIN, "r_e_counterfactual": report.COUNTERFACTUAL_ARM,
                       "bootstrap": "configs/p2/p2_04_protocol.json, block bootstrap"}}


def load_protocol() -> dict[str, Any]:
    from identity_revision import p2_04a_candidates as cand
    from identity_revision import p2_04a_heads as heads

    protocol = common.load_json(PROTOCOL_PATH)
    try:
        cand.validate_protocol(protocol)
        heads.validate_protocol(protocol)
    except ValueError as exc:
        raise common.EntryRefusal(f"{PROTOCOL_PATH.name} differs from the registered constants: {exc}") from exc
    if protocol.get("stage") != stage_constants():
        raise common.EntryRefusal(f"{PROTOCOL_PATH.name}: the stage block differs from the entry's constants")
    return protocol


def run_conditions(protocol: dict[str, Any], step: str, front: str) -> dict[str, Any]:
    """The run record allows ``step`` on ``front`` and names a wired base memory; raises otherwise."""

    if protocol["status"].get("constants_approved") is not True:
        raise common.EntryRefusal("the constants of the protocol are not approved")
    path = common.ROOT / protocol["stage"]["run_record"]
    if not path.is_file():
        raise common.EntryRefusal(f"{protocol['stage']['run_record']} is missing: nothing of P2-04 Stage A runs before its "
                                  f"code is reviewed and the step has the user's go")
    record = common.load_json(path)
    if record.get("schema_version") != RUN_RECORD_SCHEMA or record.get("status") != "approved":
        raise common.EntryRefusal(f"{path.name} is not an approved {RUN_RECORD_SCHEMA} record")
    if front not in (record.get("steps") or {}).get(step, ()):
        raise common.EntryRefusal(f"{path.name} does not allow step {step} on {front}")
    if "part_of" in RUN_EDGE_TYPES:
        if (protocol.get("constants_r3b") or {}).get("approved") is not True:
            raise common.EntryRefusal("the part_of constants (constants_r3b) are not approved")
        if "part_of" not in (record.get("edge_types") or ()):
            raise common.EntryRefusal(f"{path.name} does not allow the part_of edge (edge_types)")
    base = (record.get("base") or {}).get(front)
    if base not in p2_04a_job.WIRED_BASES:
        raise common.EntryRefusal(f"{path.name} names base memory {base} for {front}; wired: {list(p2_04a_job.WIRED_BASES)}")
    return {"run_record": protocol["stage"]["run_record"], "run_record_sha256": common.file_sha256(path),
            "decision": record.get("decision"), "base": base}


def step_path(out: Path | str, name: str) -> Path:
    return Path(out) / "steps" / f"{name}.json"


def require_step(out: Path | str, name: str) -> dict[str, Any]:
    path = step_path(out, name)
    if not path.is_file():
        raise common.EntryRefusal(f"step {name} has no receipt at {path}; run it first")
    return common.load_json(path)


def context(args: argparse.Namespace) -> dict[str, Any]:
    protocol = load_protocol()
    state = common.code_state()
    if state["dirty"] and not getattr(args, "allow_dirty", False):
        raise common.EntryRefusal("tracked files differ from HEAD; commit first (or --allow-dirty for a dry check)")
    return {"protocol": protocol, "p04": p04_entry.load_protocol(), "p02": replay.load_protocol(),
            "p03b": side_entry.load_protocol(), "args": args, "state": state, "commit": state["commit"]}


# --------------------------------------------------------------------------
# jobs
# --------------------------------------------------------------------------

def base_reference(args: argparse.Namespace, front: str, split: str, episode: str, seed: int) -> Path | None:
    """The job whose final node memory this replay must reproduce (Section 7 item 10), by split:
    P2-dev: the P2-04-0 frozen job; validation: the released P2-02 frozen job; training houses: the P2-03b r0
    ``observe`` job, which ends in the frozen memory.  None when the root was not given."""

    if split == "p2_dev" and getattr(args, "p2_04_out", None):
        return Path(args.p2_04_out) / "jobs" / "p2_dev" / front / episode / f"s{seed}" / "frozen" / "p2_04.json"
    if split == "validation" and getattr(args, "p2_02_out", None):
        return replay.job_dir(Path(args.p2_02_out), {"set": "validation", "front_end": front}, episode, seed,
                              "frozen") / replay.JOB_FILE
    if split == "train" and getattr(args, "p2_03b_out", None):
        return Path(args.p2_03b_out) / "jobs" / "harvest_r0" / front / "train" / episode / f"s{seed}" / "observe" / "p2_job.json"
    return None


def job_out(root: Path | str, step: str, front: str, split: str, episode: str, seed: int) -> Path:
    return Path(root) / "jobs" / step / front / split / episode / f"s{seed}"


def job_spec(ctx: dict[str, Any], *, step: str, front: str, episode: str, frames: int, seed: int, base: str,
             arm_names: tuple[str, ...] | None = None, heads_payload: Path | None = None,
             persistence_file: Path | None = None, out_root: Path | None = None) -> dict[str, Any]:
    from identity_revision import p2_04a_candidates as cand

    p02, p04, args = ctx["p02"], ctx["p04"], ctx["args"]
    plan = STEPS[step]
    split = plan["split"]
    frozen = p02["frozen"]
    front_spec = frozen["front_ends"][front]
    roots = p03b_entry.split_roots(p02, ctx["p03b"], Path(args.data_root), front, split)
    node_heads = roots["heads_root"] / f"s{seed}" / frozen["heads_file"]
    out = job_out(out_root or args.out, step, front, split, episode, seed)
    entries = [{"config": dict(front_spec["config"]), "output_root": str(out / "audit")}]
    argv = ["--cache-root", str(roots["cache"]), "--episode-root", str(roots["raw"] / episode),
            "--geometry-root", str(roots["geometry"]), "--episode-id", episode, "--arm", frozen["arm"],
            "--descriptor", frozen["descriptor"], "--weights", str(roots["reid"]), "--mask-source", front_spec["mask_source"],
            "--device", "cpu", "--metrics-only", "--manifest-split", "validation" if split == "validation" else "train",
            "--configs", json.dumps(entries), "--heads", str(node_heads)]
    reference = base_reference(args, front, split, episode, seed)

    def digest(path: Path | None) -> str | None:
        return common.file_sha256(path) if path is not None and path.is_file() else None

    spec = {
        "job_id": f"{step}/{front}/{split}/{episode}/s{seed}", "reading": f"{step}/{front}", "step": step,
        "front_end": front, "split": split, "episode_id": episode, "seed": int(seed), "frames": int(frames),
        "variant": POOL_VARIANT, "base": base, "arms": list(arm_names or plan["arms"]),
        "label_rows": True, "count_persistence": list(plan["count_persistence"]), "keep_rows": bool(plan["keep_rows"]),
        "types": [kind for edge_type in RUN_EDGE_TYPES for kind in cand.TYPES_OF[edge_type]],
        "heads_payload": None if heads_payload is None else str(heads_payload), "heads_payload_sha256": digest(heads_payload),
        "persistence_file": None if persistence_file is None else str(persistence_file),
        "persistence_sha256": digest(persistence_file),
        "config": dict(front_spec["config"]), "config_index": int(front_spec["config_index"]),
        "frozen_root": str(Path(args.frozen_root)) if getattr(args, "frozen_root", None) else None,
        "frozen_commit": frozen["commit"], "node_audit": frozen["node_audit"], "arm": frozen["arm"],
        "descriptor": frozen["descriptor"], "heads": str(node_heads), "dedup_period": int(frozen["dedup"]["period_ticks"]),
        "audit_argv": argv, "object_table": p04["truth"]["object_table"], "min_pixels": int(p04["truth"]["min_pixels"]),
        "whole_min_share": float(p04["inventory"]["whole_min_share"]), "derived": p04["derived"],
        "base_job": None if reference is None else str(reference),
        "read_paths": [str(roots["cache"]), str(roots["raw"] / episode), str(roots["geometry"]), str(roots["reid"]),
                       str(node_heads)],
        "out": str(out), "our_commit": ctx["commit"]}
    common.refuse_paths([*spec["read_paths"], spec["base_job"], spec["heads_payload"], spec["persistence_file"]], reader=READER)
    return spec


def harvest_houses(ctx: dict[str, Any], front: str) -> dict[str, Any]:
    """The training and selection houses of ruling 104-1 usable for the front end (P2-03b's function)."""

    return p03b_entry.train_houses({"protocol": ctx["p03b"]}, front)


def heads_path(out: Path | str, front: str, round_name: str, seed: int) -> Path:
    return Path(out) / "heads" / front / round_name / f"s{seed}.json"


def persistence_path(out: Path | str, front: str) -> Path:
    return Path(out) / "persistence" / f"{front}.json"


def step_jobs(ctx: dict[str, Any], step: str, front: str, *, base: str, train_heads: bool = False,
              out_root: Path | None = None) -> list[dict[str, Any]]:
    """Every job of ``step`` on ``front``.  ``train_heads`` (validate): whether the learned arms run."""

    args = ctx["args"]
    split = STEPS[step]["split"]
    episodes = side_entry.episodes_of(ctx["p03b"], front, split)
    if split == "train":
        houses = harvest_houses(ctx, front)
        wanted = set(houses["training"]) | set(houses["selection"])
        episodes = {episode: frames for episode, frames in episodes.items() if episode in wanted}
    only = list(getattr(args, "episode", None) or [])
    unknown = sorted(set(only) - set(episodes))
    if unknown:
        raise common.EntryRefusal(f"episodes not in {step} on {front}: {unknown}")
    seeds = SEEDS[front] if step == "validate" else (DEV_SEED,)
    jobs = []
    for episode, frames in sorted(episodes.items()):
        if only and episode not in only:
            continue
        for seed in seeds:
            options: dict[str, Any] = {}
            if step == "harvest_r1":
                options["heads_payload"] = heads_path(args.out, front, "t0", DEV_SEED)
            if step == "validate":
                options["persistence_file"] = persistence_path(args.out, front)
                if train_heads:
                    options["arm_names"] = (*STEPS[step]["arms"], *LEARNED_VALIDATION_ARMS)
                    options["heads_payload"] = heads_path(args.out, front, "t1", seed)
            jobs.append(job_spec(ctx, step=step, front=front, episode=episode, frames=frames, seed=seed, base=base,
                                 out_root=out_root, **options))
    return jobs


def check_failures(jobs: list[dict[str, Any]]) -> list[str]:
    failed = []
    for job in jobs:
        receipt = Path(job["out"]) / replay.RECEIPT
        if receipt.is_file() and common.load_json(receipt).get("checks_passed") is False:
            failed.append(job["job_id"])
    return failed


def done_jobs(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    missing = [job["job_id"] for job in jobs if replay.job_state(Path(job["out"])) != "done"]
    if missing:
        raise common.EntryRefusal(f"{len(missing)} jobs are not done, e.g. {missing[:3]}")
    return jobs


def run_jobs(ctx: dict[str, Any], jobs: list[dict[str, Any]], *, name: str, conditions: dict[str, Any],
             require_base: bool) -> int:
    """The P2-02 pool with the Stage A job; writes ``steps/run_<name>.json``.  Exit code of the subcommand."""

    args = ctx["args"]
    frozen_head = replay.preflight(ctx["p02"], argparse.Namespace(data_root=args.data_root, out=args.out,
                                                                  frozen_root=args.frozen_root, t2_dest=None))
    without = [job["job_id"] for job in jobs if job["base_job"] is None or not Path(job["base_job"]).is_file()]
    if without and require_base:
        raise common.EntryRefusal(f"{len(without)} jobs have no base job to check the final node memory against "
                                  f"(Section 7 item 10), e.g. {without[0]}; give the base job root")
    for job in jobs:
        if job["base_job"] is not None and not Path(job["base_job"]).is_file():
            job["base_job"] = None
        for key in ("heads_payload", "persistence_file"):
            if job[key] is not None and not Path(job[key]).is_file():
                raise common.EntryRefusal(f"{job['job_id']}: {key} {job[key]} is missing")
    per_worker = float(args.per_worker_gib or ctx["p02"]["workers"]["per_worker_gib"])
    sizing = replay.worker_count(common.resources(), per_worker_gib=per_worker, protocol=ctx["p02"], jobs=len(jobs))
    workers = min(sizing["workers"], args.workers) if args.workers else sizing["workers"]
    log: dict[str, Any] = {
        "step": name, "code": ctx["state"], "frozen_code": frozen_head, "started_utc": common.utc_now(),
        "conditions": conditions, "protocol_sha256": common.file_sha256(PROTOCOL_PATH),
        "episodes_requested": list(args.episode or []), "jobs": len(jobs), "frames": sum(j["frames"] for j in jobs),
        "arms": sorted({arm for job in jobs for arm in job["arms"]}), "jobs_without_base_job": without,
        "sizing": sizing, "workers": workers,
        "per_worker_basis": "--per-worker-gib when given (the peak RSS of the largest episode's receipt), else the "
                            "P2-02 per-worker GiB"}
    replay.JOB_SCRIPT = JOB_SCRIPT  # the P2-02 pool, with the Stage A job in place of p2_02_job.py
    pool = replay.run_pool(jobs, workers=workers, retry_failed=args.retry_failed, min_free_gib=args.min_free_gib,
                           out=Path(args.out))
    states = {j["job_id"]: replay.job_state(Path(j["out"])) for j in jobs}
    failed = check_failures(jobs)
    log.update({"pool": pool, "finished_utc": common.utc_now(), "complete": all(v == "done" for v in states.values()),
                "states": {state: sum(1 for v in states.values() if v == state) for state in sorted(set(states.values()))},
                "check_failures": failed})
    if not args.episode:  # a run limited to some episodes is a trial and leaves no step receipt
        common.write_json(step_path(args.out, f"run_{name}"), log)
    say(f"{name}: complete {log['complete']} {log['states']}; mechanism-check failures {len(failed)}")
    if failed:
        say("a job failed a mechanism check (base digest, truth rows, violations or an executing observe arm): stop and report")
        return 3
    return 0 if log["complete"] else 1


def _mean(values: Any) -> float | None:
    kept = [float(v) for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def job_rows(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [common.load_json(Path(job["out"]) / p2_04a_job.ROW_FILE) for job in jobs]


def arm_rows(job_row_list: list[dict[str, Any]], edge_type: str = "on") -> list[dict[str, Any]]:
    from identity_revision import p2_04a_report as report

    return [row for job_row in job_row_list for row in report.arm_rows(job_row, edge_type)]


def type_checks(checks: dict[str, Any], edge_type: str) -> dict[str, Any]:
    """The checks 4 to 6 of one edge type in a checks receipt (``on`` at its top level)."""

    return checks if edge_type == "on" else checks["by_type"][edge_type]


def room_types(checks: dict[str, Any]) -> list[str]:
    """The edge types of the run whose check 5 leaves room for heads."""

    return [kind for kind in RUN_EDGE_TYPES if type_checks(checks, kind)["check_5_ceiling"]["train_heads"]]


# --------------------------------------------------------------------------
# P2-04-2: ceilings and checks 4 to 6
# --------------------------------------------------------------------------

def cmd_ceilings(args: argparse.Namespace) -> int:
    ctx = context(args)
    conditions = run_conditions(ctx["protocol"], "ceilings", args.front_end)
    jobs = step_jobs(ctx, "ceilings", args.front_end, base=conditions["base"])
    return run_jobs(ctx, jobs, name=f"ceilings_{args.front_end}", conditions=conditions, require_base=True)


def mechanism_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    failing = sorted(row["job_id"] for row in rows if not row["mechanism"]["passed"])
    base = [row["mechanism"]["base_digest"] for row in rows if row["mechanism"]["base_digest"]]
    return {"jobs": len(rows), "jobs_failing_checks": failing,
            "base_digest": {"jobs": len(base), "identical": sum(1 for b in base if b["identical"]),
                            "jobs_without_base_job": len(rows) - len(base)},
            "violations": sum(sum(row["mechanism"]["violations"].values()) for row in rows), "passed": not failing}


def cmd_checks(args: argparse.Namespace) -> int:
    from identity_revision import p2_04a_report as report

    ctx = context(args)
    front = args.front_end
    conditions = run_conditions(ctx["protocol"], "checks", front)
    jobs = done_jobs(step_jobs(ctx, "ceilings", front, base=conditions["base"]))
    rows = job_rows(jobs)
    body = report.checks(arm_rows(rows), seed=DEV_SEED, bootstrap=ctx["p04"]["bootstrap"])
    others = {kind: report.checks(arm_rows(rows, kind), seed=DEV_SEED, bootstrap=ctx["p04"]["bootstrap"], edge_type=kind)
              for kind in RUN_EDGE_TYPES if kind != "on"}
    if others:
        body["by_type"] = others
        body["passed"] = bool(body["passed"] and all(block["passed"] for block in others.values()))
        body["room_types"] = room_types(body)
        body["train_heads"] = bool(body["room_types"])
    body.update({"step": f"P2-04-2 checks {front}", "code": ctx["state"], "written_utc": common.utc_now(),
                 "conditions": conditions, "mechanism": mechanism_block(rows), "base": conditions["base"],
                 "job_commits": sorted({str(common.load_json(Path(job["out"]) / replay.RECEIPT)["code_commit"])
                                        for job in jobs})})
    common.write_json(step_path(args.out, f"checks_{front}"), body)
    four, five, six = body["check_4_candidate_recall"], body["check_5_ceiling"], body["check_6_label_consistency"]
    say(f"checks {front}: 4 recall {four['arms'][report.CEILING_ARM]['recall']} ({'passed' if four['passed'] else 'failed'}); "
        f"5 T-E mean F1 {five['mean_house_f1']} ({'passed' if five['passed'] else 'failed'}), room "
        f"{five['room']['mean_advantage']} -> train heads {five['train_heads']}; 6 {'passed' if six['passed'] else 'failed'}")
    for kind, block in body.get("by_type", {}).items():
        four, five, six = block["check_4_candidate_recall"], block["check_5_ceiling"], block["check_6_label_consistency"]
        say(f"  {kind}: 4 recall {four['arms'][report.CEILING_ARM]['recall']} ({'passed' if four['passed'] else 'failed'}); "
            f"5 T-E mean F1 {five['mean_house_f1']} ({'passed' if five['passed'] else 'failed'}), room "
            f"{five['room']['mean_advantage']} -> train heads {five['train_heads']}; 6 {'passed' if six['passed'] else 'failed'}")
    return 0 if body["passed"] and body["mechanism"]["passed"] else 3


def passed_checks(args: argparse.Namespace, front: str) -> dict[str, Any]:
    """The checks receipt; refused when a check failed, unless --accept-checks (after a ruling)."""

    body = require_step(args.out, f"checks_{front}")
    if not (body["passed"] and body["mechanism"]["passed"]) and not getattr(args, "accept_checks", False):
        raise common.EntryRefusal(f"checks_{front} did not pass: a ruling is needed (then --accept-checks)")
    return body


# --------------------------------------------------------------------------
# P2-04-3: harvest and train
# --------------------------------------------------------------------------

def cmd_harvest(args: argparse.Namespace) -> int:
    ctx = context(args)
    front, step = args.front_end, f"harvest_{args.round}"
    conditions = run_conditions(ctx["protocol"], step, front)
    checks = passed_checks(args, front)
    if args.round == "r1":
        if not checks["train_heads"]:
            raise common.EntryRefusal(f"check 5 left no room on {front}: the rule is the arm and no head is trained")
        require_step(args.out, f"train_t0_{front}")
    jobs = step_jobs(ctx, step, front, base=conditions["base"])
    return run_jobs(ctx, jobs, name=f"{step}_{front}", conditions=conditions, require_base=False)


def harvest_groups(ctx: dict[str, Any], front: str, round_name: str, *, base: str) -> list[dict[str, Any]]:
    """One training group per sealed tick of every harvest job of the round (``p2_03b_heads.groups_from_outputs``)."""

    from identity_revision import p2_04a_heads as heads

    arm = STEPS[f"harvest_{round_name}"]["arms"][0]
    groups = []
    for job in done_jobs(step_jobs(ctx, f"harvest_{round_name}", front, base=base)):
        folder = p2_04a_job.arm_dir(Path(job["out"]), arm)
        outputs = {"candidates": common.load_json_gz(folder / "candidates.json.gz"),
                   "labels": common.load_json_gz(folder / "labels.json.gz")}
        groups.extend({**group, "round": round_name, "arm": arm}
                      for group in heads.groups_from_outputs(outputs, episode=job["episode_id"], house=job["episode_id"]))
    return groups


def persistence_fit(ctx: dict[str, Any], front: str, houses: dict[str, Any], *, base: str) -> dict[str, Any]:
    """The four parameters from the r0 counts of the training houses (selection houses are left out)."""

    from identity_revision import p2_04a_arms as arms

    training = set(houses["training"])
    total: dict[str, int] = {}
    used = 0
    for job in done_jobs(step_jobs(ctx, "harvest_r0", front, base=base)):
        if job["episode_id"] not in training:
            continue
        row = common.load_json(Path(job["out"]) / p2_04a_job.ROW_FILE)
        arms.add_persistence_counts(total, row["arms"]["rule"]["persistence_counts"])
        used += 1
    if not used:
        raise common.EntryRefusal(f"no r0 job of a training house on {front}")
    try:
        fit = arms.fit_persistence(total, split="train")
    except ValueError as exc:  # a degenerate count (e.g. every opened edge true): no parameter is invented
        raise common.EntryRefusal(f"the persistence filter cannot be fitted on {front} ({exc}; counts {total}): "
                                  f"a ruling is needed") from exc
    return {**fit, "front_end": front, "houses": used}


def _train_task(task: dict[str, Any]) -> dict[str, Any]:
    from identity_revision import p2_04a_heads as heads

    import torch

    torch.set_num_threads(1)
    started = time.time()
    payload = heads.train_heads(task["train"], task["select"], seed=task["seed"], heads=task["heads"])
    path = Path(task["path"])
    common.write_json(path, payload)
    return {"seed": task["seed"], "path": str(path), "sha256": common.file_sha256(path),
            "best_epochs": {head: payload["heads"][head]["best_epoch"] for head in task["heads"]},
            "wall_seconds": round(time.time() - started, 1)}


def cmd_train(args: argparse.Namespace) -> int:
    from multiprocessing import get_context

    from identity_revision import p2_04a_heads as heads

    ctx = context(args)
    front, name = args.front_end, f"train_{args.round}"
    conditions = run_conditions(ctx["protocol"], name, front)
    checks = require_step(args.out, f"checks_{front}")
    houses = harvest_houses(ctx, front)
    out = Path(args.out)
    trained = heads.heads_of(room_types(checks))
    receipt: dict[str, Any] = {"step": f"P2-04-3 {name} {front}", "code": ctx["state"], "conditions": conditions,
                               "houses": houses, "train_heads": bool(checks["train_heads"]), "heads": list(trained)}
    r0 = harvest_groups(ctx, front, "r0", base=conditions["base"])
    if args.round == "t0":
        fit = persistence_fit(ctx, front, houses, base=conditions["base"])
        path = common.write_json(persistence_path(out, front), fit)
        receipt["persistence"] = {"path": str(path), "sha256": common.file_sha256(path), "parameters": fit["parameters"],
                                  "houses": fit["houses"]}
        if not checks["train_heads"]:
            receipt.update({"trainings": [], "written_utc": common.utc_now(),
                            "note": "check 5 left no room: the rule is the arm, no head is trained"})
            common.write_json(step_path(out, f"{name}_{front}"), receipt)
            say(f"{name} {front}: persistence fitted; no head is trained (check 5)")
            return 0
        train, select = heads.split_groups(r0, train_houses=houses["training"], select_houses=houses["selection"])
        receipt["coverage"] = heads.coverage(train, trained)
        receipt["imitation"] = heads.imitation(train, select, seed=DEV_SEED, heads=trained)
        failed = [check for check in ("coverage", "imitation") if receipt[check]["status"] == "ruling"]
        if failed and not args.accept_checks:
            common.write_json(step_path(out, f"checks_train_{front}"), receipt)
            say(f"{', '.join(failed)} failed: a ruling is needed (rerun with --accept-checks once ruled)")
            return 3
        tasks = [{"seed": DEV_SEED, "train": train, "select": select, "heads": trained,
                  "path": str(heads_path(out, front, "t0", DEV_SEED))}]
    else:
        if not checks["train_heads"]:
            raise common.EntryRefusal(f"check 5 left no room on {front}: no t1 training")
        require_step(out, f"run_harvest_r1_{front}")
        r1 = harvest_groups(ctx, front, "r1", base=conditions["base"])
        train, select = heads.split_groups(r0 + r1, train_houses=houses["training"], select_houses=houses["selection"])
        tasks = [{"seed": seed, "train": train, "select": select, "heads": trained,
                  "path": str(heads_path(out, front, "t1", seed))} for seed in SEEDS[front]]
        payload = common.load_json(heads_path(out, front, "t0", DEV_SEED))
        _, select0 = heads.split_groups(r0, train_houses=houses["training"], select_houses=houses["selection"])
        _, select1 = heads.split_groups(r1, train_houses=houses["training"], select_houses=houses["selection"])
        receipt["open_closed_loop_gap"] = {head: {"r0": heads.held_out_loss(payload["heads"][head], select0),
                                                  "r1": heads.held_out_loss(payload["heads"][head], select1)}
                                           for head in trained}
    # as P2-03b (review of 2026-12-07, item 16): a head without selection rows stops for a ruling, with no bypass
    receipt["selection_rows"] = {head: int(heads.table(select, head)["y"].shape[0]) for head in trained}
    empty = sorted(head for head, rows in receipt["selection_rows"].items() if rows == 0)
    if empty:
        common.write_json(step_path(out, f"checks_{name}_{front}"), receipt)
        say(f"no selection rows for {', '.join(empty)}: a ruling is needed (no checkpoint is selected on the training loss)")
        return 3
    workers = max(1, min(len(tasks), common.cpu_workers(common.resources())))
    with get_context("fork" if hasattr(os, "fork") else "spawn").Pool(workers) as pool:
        receipt["trainings"] = sorted(pool.map(_train_task, tasks), key=lambda r: r["seed"])
    receipt.update({"workers": workers, "written_utc": common.utc_now()})
    common.write_json(step_path(out, f"{name}_{front}"), receipt)
    say(f"{name} {front}: {len(tasks)} trainings")
    return 0


# --------------------------------------------------------------------------
# P2-04-4 and P2-04-5: validation and report
# --------------------------------------------------------------------------

def validation_jobs(ctx: dict[str, Any], front: str, *, base: str) -> tuple[list[dict[str, Any]], bool]:
    args = ctx["args"]
    train_heads = bool(require_step(args.out, f"checks_{front}")["train_heads"])
    require_step(args.out, f"train_t0_{front}")
    if train_heads:
        require_step(args.out, f"train_t1_{front}")
    return step_jobs(ctx, "validate", front, base=base, train_heads=train_heads), train_heads


def cmd_validate(args: argparse.Namespace) -> int:
    ctx = context(args)
    conditions = run_conditions(ctx["protocol"], "validate", args.front_end)
    jobs, _ = validation_jobs(ctx, args.front_end, base=conditions["base"])
    return run_jobs(ctx, jobs, name=f"validate_{args.front_end}", conditions=conditions, require_base=True)


def cmd_report(args: argparse.Namespace) -> int:
    from identity_revision import p2_04a_report as report

    ctx = context(args)
    out: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "step": f"P2-04-5 report, edge types {', '.join(RUN_EDGE_TYPES)}",
                           "decision_record": ctx["protocol"]["decision"], "code": ctx["state"],
                           "written_utc": common.utc_now(), "protocol_sha256": common.file_sha256(PROTOCOL_PATH),
                           "fronts": {}}
    for front in args.front_end or FRONT_ENDS:
        conditions = run_conditions(ctx["protocol"], "report", front)
        jobs, train_heads = validation_jobs(ctx, front, base=conditions["base"])
        rows = job_rows(done_jobs(jobs))
        flat = arm_rows(rows)
        bootstrap = ctx["p04"]["bootstrap"]
        houses = len({row["episode_id"] for row in rows})
        if len(SEEDS[front]) > 1:
            block: dict[str, Any] = {"rule": report.evaluate_r_e(flat, method="learned" if train_heads else report.RULE_ARM,
                                                                 seeds=SEEDS[front], bootstrap=bootstrap, expected_houses=houses)}
        else:
            block = {"column": report.column(flat, seed=SEEDS[front][0], bootstrap=bootstrap)}
        stored = [row for row in flat if row["stored"]]
        names = sorted({row["arm"] for row in stored})
        block.update({
            "base": conditions["base"], "houses": houses, "seeds": list(SEEDS[front]), "train_heads": train_heads,
            "mechanism": mechanism_block(rows),
            "amortization": {arm: report.sum_blocks(row["amortization"] for row in stored if row["arm"] == arm) for arm in names},
            "recall_miss": {arm: report.sum_blocks(row["recall_miss"] for row in stored if row["arm"] == arm) for arm in names},
            "store_size": {arm: report.sum_blocks(row["store_size"] for row in stored if row["arm"] == arm) for arm in names},
            "node": {"mean_house_idf1": _mean(row["node"]["idf1"] for row in rows),
                     "mean_house_node_f1": _mean(row["node"]["node_f1"] for row in rows),
                     "note": "the base memory's node columns (the arm none); the edge layer does not change them"},
            "checks": require_step(args.out, f"checks_{front}"),
            "train_t0": require_step(args.out, f"train_t0_{front}"),
            "train_t1": require_step(args.out, f"train_t1_{front}") if train_heads else None,
            "rows": flat})
        others = [kind for kind in RUN_EDGE_TYPES if kind != "on"]
        if others:
            block["by_type"] = by_type_report(ctx, front, rows, others, base=conditions["base"])
        out["fronts"][front] = block
    out["status"] = {"implemented": f"Stage A, edge types {', '.join(RUN_EDGE_TYPES)}",
                     "planned": [*(["R3-b and R-P"] if "part_of" not in RUN_EDGE_TYPES else []), "R3-a and R-C",
                                 "R1 and overlay", "container retrieval (Section 6 item 4)"],
                     "bounded_by": "simulator truth on ProcTHOR validation houses; edges are scored by strict-majority "
                                   "instances of the base memory's records; decisions fall on repair ticks"}
    export = Path(args.export or common.ROOT / "results" / f"p2_04a_{'_'.join(RUN_EDGE_TYPES)}_{str(ctx['commit'])[:7]}.json")
    common.write_json(export, out)
    for front, block in out["fronts"].items():
        if "rule" in block:
            rule = block["rule"]
            say(f"{front}: R-E passed {rule['passed']} (needs ruling {rule['needs_ruling']}), method {rule['method']}, "
                + ", ".join(f"{c['name']} {'passed' if c['passed'] else 'not passed'}" for c in rule["criteria"]))
        else:
            say(f"{front}: one-seed column, {block['houses']} houses")
        for kind, part in block.get("by_type", {}).items():
            if "rule" in part:
                say(f"  {kind}: R-P passed {part['rule']['passed']} (evaluable {part['rule']['evaluable']}, unseen "
                    f"stratum {part['rule']['unseen_size']['edges']} edges, gated {part['rule']['unseen_size']['gated']}); "
                    f"check 11 limits to seen assets {part['rule']['check_11_leakage']['limited_to_seen_assets']}")
    say(f"wrote {export}")
    return 0


def by_type_report(ctx: dict[str, Any], front: str, rows: list[dict[str, Any]], kinds: list[str], *,
                   base: str) -> dict[str, Any]:
    """The report of each edge type other than ``on``: rule R-P with the asset strata and check 11 (several seeds),
    or the strata alone (one seed)."""

    from identity_revision import p2_04a_report as report

    checks = require_step(ctx["args"].out, f"checks_{front}")
    houses = harvest_houses(ctx, front)
    harvested = job_rows(done_jobs(step_jobs(ctx, "harvest_r0", front, base=base)))
    seen = report.seen_assets(harvested, [*houses["training"], *houses["selection"]])
    assets = {str(row["episode_id"]): row["assets"]["instances"] for row in rows}
    out: dict[str, Any] = {}
    for kind in kinds:
        flat = arm_rows(rows, kind)
        method = "learned" if kind in room_types(checks) else report.RULE_ARM
        stored = [row for row in flat if row["stored"]]
        block: dict[str, Any] = {"seen_assets": len(seen), "method": method,
                                 "checks": type_checks(checks, kind),
                                 "amortization": {arm: report.sum_blocks(row["amortization"] for row in stored if row["arm"] == arm)
                                                  for arm in sorted({row["arm"] for row in stored})},
                                 "rows": flat}
        if len(SEEDS[front]) > 1:
            block["rule"] = report.evaluate_r_p(flat, assets_by_house=assets, seen=seen, method=method, seeds=SEEDS[front],
                                                bootstrap=ctx["p04"]["bootstrap"],
                                                expected_houses=len({row["episode_id"] for row in rows}))
        else:
            block["strata"] = {"unseen_size": report.unseen_size(flat, assets, seen),
                               "check_11_leakage": report.check_leakage(flat, assets, seen, method=method)}
        out[kind] = block
    return out


# --------------------------------------------------------------------------
# integrity: a replayed job reproduces its record
# --------------------------------------------------------------------------

def cmd_recheck(args: argparse.Namespace) -> int:
    ctx = context(args)
    front, step = args.front_end, args.step
    conditions = run_conditions(ctx["protocol"], step, front)
    train_heads = step == "validate" and bool(require_step(args.out, f"checks_{front}")["train_heads"])
    args.episode = [args.episode_id]
    seed = int(args.seed or DEV_SEED)
    original = [j for j in step_jobs(ctx, step, front, base=conditions["base"], train_heads=train_heads) if j["seed"] == seed]
    again = [j for j in step_jobs(ctx, step, front, base=conditions["base"], train_heads=train_heads,
                                  out_root=Path(args.out) / "recheck") if j["seed"] == seed]
    if len(original) != 1:
        raise common.EntryRefusal(f"no job {step}/{front}/{args.episode_id}/s{seed}")
    first, second = done_jobs(original)[0], again[0]
    replay.preflight(ctx["p02"], argparse.Namespace(data_root=args.data_root, out=args.out, frozen_root=args.frozen_root,
                                                    t2_dest=None))
    target = Path(second["out"])
    if replay.job_state(target) != "new":
        replay.set_aside(target, "recheck")
    spec = replay.write_spec(second)
    with (target / "job.log").open("w", encoding="utf-8") as log:
        subprocess.run([sys.executable, "-X", "utf8", str(JOB_SCRIPT), "--spec", str(spec)], stdout=log,
                       stderr=subprocess.STDOUT, cwd=str(common.ROOT), env={**os.environ, **replay.JOB_THREAD_ENV})
    if replay.job_state(target) != "done":
        raise common.EntryRefusal(f"the replayed job did not finish: see {target / 'job.log'}")
    one, two = (common.load_json(Path(job["out"]) / replay.RECEIPT)["outputs"] for job in (first, second))
    arm_files = sorted(name for name in one if name.startswith("arms/"))

    def content(job: dict[str, Any], name: str) -> Any:
        path = Path(job["out"]) / name
        return common.load_json_gz(path) if path.is_file() else None

    differing = [name for name in arm_files if name not in two or content(first, name) != content(second, name)]

    def comparable(job: dict[str, Any]) -> dict[str, Any]:
        row = common.load_json(Path(job["out"]) / p2_04a_job.ROW_FILE)
        return {key: value for key, value in row.items() if key != "first_paper"} | {
            "final_memory_digest": row["first_paper"]["final_memory_digest"]}

    row_equal = comparable(first) == comparable(second)
    body = {"step": "recheck", "job_id": first["job_id"], "code": ctx["state"], "written_utc": common.utc_now(),
            "arm_files": len(arm_files), "arm_files_differing": differing, "row_identical": row_equal,
            "note": "arm files are compared by content (a gzip header carries its write time, so the receipts' file "
                    "digests differ between two runs); the row is compared without first_paper, which carries the "
                    "frozen audit's timings, and with its final memory digest",
            "passed": not differing and row_equal}
    common.write_json(target / "recheck.json", body)
    say(f"recheck {first['job_id']}: {'identical' if body['passed'] else 'DIFFERENT'} ({len(arm_files)} arm files)")
    return 0 if body["passed"] else 3


# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def base_args(p: argparse.ArgumentParser, *, jobs: bool, front: bool = True) -> None:
        p.add_argument("--data-root", default="/root/autodl-tmp", help="the root the P2-02 restore paths are relative to")
        p.add_argument("--out", default="/root/autodl-tmp/p2_runs/p2-04a", help="Stage A output root (outside Git)")
        p.add_argument("--frozen-root", help="the clean dea8c20 worktree P2-02 used (jobs)")
        p.add_argument("--p2-04-out", help="the P2-04-0 output root (base digests of the P2-dev jobs)")
        p.add_argument("--p2-02-out", help="the P2-02 output root (base digests of the validation jobs)")
        p.add_argument("--p2-03b-out", help="the P2-03b output root (base digests of the training houses, where they exist)")
        p.add_argument("--allow-dirty", action="store_true")
        if front:
            p.add_argument("--front-end", choices=FRONT_ENDS, required=True)
        if jobs:
            p.add_argument("--episode", action="append", help="run only this episode (repeatable); leaves no step receipt")
            p.add_argument("--per-worker-gib", type=float, help="memory per worker, from the largest episode's receipt")
            p.add_argument("--workers", type=int, help="cap the derived worker count")
            p.add_argument("--retry-failed", action="store_true", help="set failed job directories aside and run them again")
            p.add_argument("--min-free-gib", type=float, default=20.0, help="stop starting jobs below this free disk")

    p = sub.add_parser("ceilings", help="rule and T-E on P2-dev")
    base_args(p, jobs=True)
    p.set_defaults(func=cmd_ceilings)
    p = sub.add_parser("checks", help="checks 4 to 6")
    base_args(p, jobs=False)
    p.set_defaults(func=cmd_checks)
    p = sub.add_parser("harvest", help="r0 or r1 on the training and selection houses")
    base_args(p, jobs=True)
    p.add_argument("--round", choices=("r0", "r1"), required=True)
    p.add_argument("--accept-checks", action="store_true", help="harvest after a ruling on a failed check 4 to 6")
    p.set_defaults(func=cmd_harvest)
    p = sub.add_parser("train", help="t0 or t1")
    base_args(p, jobs=False)
    p.add_argument("--round", choices=("t0", "t1"), required=True)
    p.add_argument("--accept-checks", action="store_true", help="train after a ruling on a failed coverage or imitation check")
    p.set_defaults(func=cmd_train)
    p = sub.add_parser("validate", help="the validation arms")
    base_args(p, jobs=True)
    p.set_defaults(func=cmd_validate)
    p = sub.add_parser("report", help="rule R-E, the SAM 2.1 column and the export")
    base_args(p, jobs=False, front=False)
    p.add_argument("--front-end", action="append", choices=FRONT_ENDS, help="default: both")
    p.add_argument("--export", help="default results/p2_04a_on_<commit7>.json")
    p.set_defaults(func=cmd_report)
    p = sub.add_parser("recheck", help="replay one finished job and compare")
    base_args(p, jobs=False)
    p.add_argument("--step", choices=tuple(STEPS), required=True)
    p.add_argument("--episode-id", required=True)
    p.add_argument("--seed", type=int)
    p.set_defaults(func=cmd_recheck)
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
