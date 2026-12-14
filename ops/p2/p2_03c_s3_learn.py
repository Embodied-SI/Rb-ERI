#!/usr/bin/env python3
"""P2-S3 for constrained repair (CR): the stage entry after round r0.  Delivery 3: training t0, the selection runs,
the configuration and S-sel, round r1 and training t1; then the selection runs of the t1 heads and S-sel-t1.

Registered in docs/DECISIONS.md, "Ruling on 2026-12-10: P2-S3 supplement of P2-03b-P for the learned CR heads"
(items S3 to S5), "Ruling on 2026-12-13: revision of item S3" (U is kept unless W is higher by the margin; W was
kept before) and "Ruling on 2026-12-13: rounds r1 and t1 run under U on both front ends" (S-sel on the t0 heads is a
reading and stops nothing).  Planned: reviewed by the user before any run (D-059).  Config:
``configs/p2/p2_03c_heads.json``.  Round r0 and its coverage are ``p2_03c_s3.py``.

Subcommands, in the order they run (each needs ``--front-end instance|sam2``; job sets need ``--frozen-root``):

  train --round t0     head set CR under W and under U, head seed 7, on the r0 rows of the training houses; the
                       epoch of the lowest loss on the r0 rows of the selection houses is kept.  Refused unless
                       the coverage step of the front end passed
  frozen               the frozen memory (arm ``observe``, no candidate type) on the selection houses, seed 7
  select               CR under W and under U (the t0 heads act) on the selection houses, memory seed 7, and, on
                       ``learned.integrity_houses`` selection houses, a W job that refuses every row and must end
                       in the frozen job's final memory (item S5)
  s-sel [--export]     per selection house the IDF1 of frozen, T-CR (its r0 job), CR W and CR U: the
                       configuration of item S3 and the check S-sel of item S5.  Exit 3 when S-sel is not met
                       or the integrity check fails; S-sel on the t0 heads refuses no later step (ruling of
                       2026-12-13)
  harvest-r1           the chosen t0 heads act on the training houses, seed 7 (round r1).  Refused unless the
                       S-sel step holds the integrity check and the choice of the configuration rule in force
  train --round t1     the chosen configuration, head seeds 7, 19, 31, 43, 59, on the r0 and r1 rows of the
                       training houses; selection loss on the r0 and r1 rows of the selection houses (their r1
                       rows are those of the ``select`` run of the chosen configuration, item S4)
  select-t1            the t1 heads of the chosen configuration, head seed 7, act on the selection houses, memory
                       seed 7 (ruling of 2026-12-13).  Refused unless the t1 training step exists
  s-sel-t1 [--export]  per selection house the IDF1 of frozen, T-CR, CR under the t0 heads and CR under the t1
                       heads: the check S-sel-t1.  Exit 3 when it is not met: the learned arm of the front end is
                       a negative result on the selection houses and no validation arm of the front end runs

- Read boundary: as ``p2_03c_s3.py`` (train roots of the front end, side files); no validation, ``test/*`` or
  ``s3-05-run/*`` path (``p2_common.refuse_paths``).  P2-dev2 is not read.
- Writes: ``<out>/heads/<front>/<t0|t1>/CR-<W|U>/s<seed>.json``;
  ``<out>/jobs/p2_03c_s3_sel/<front>/train/<episode>/s7/{observe,CR-b-W,CR-b-U,CR-b-W-refuse_all}/``;
  ``<out>/jobs/p2_03c_s3_r1/<front>/train/<episode>/s7/CR-b-<W|U>/``;
  ``<out>/jobs/p2_03c_s3_sel_t1/<front>/train/<episode>/s7/CR-b-<W|U>/``; the steps below.
- Resume: a job that is done is kept; a failed job blocks until ``--retry-failed`` sets it aside; a heads payload
  that exists is kept when it names the same source streams and is refused otherwise; nothing is overwritten.
- Workers.  Jobs: the pool of ``p2_03b.run_jobs``; learned jobs are capped as the r0 jobs are, per worker =
  max(``per_worker_gib_floor``, ``headroom`` x the largest peak of the done r0 and learned jobs of the front end).
  Tables: one process per stream, vCPU - 2.  Trainings: one process per (configuration, seed, head) forked from
  the process that holds the tables, so the float64 tables exist once; workers = min(tasks, vCPU - 2,
  floor((memory - reserve - tables) / per training)), per training = half of the largest head's tables (its
  float32 copy) + ``learned.training_overhead_gib``.  One thread per training (the registered recipe).
- Steps: ``steps/p2_03c_s3_train_<t0|t1>_<front>.json``, ``steps/run_p2_03c_s3_sel_frozen_<front>.json``,
  ``steps/run_p2_03c_s3_sel_cr_<front>.json``, ``steps/p2_03c_s3_s_sel_<front>.json`` (export
  ``results/p2_03c_s3_s_sel_<front>_<commit7>.json``), ``steps/run_p2_03c_s3_r1_<front>.json``,
  ``steps/run_p2_03c_s3_sel_t1_<front>.json``, ``steps/p2_03c_s3_s_sel_t1_<front>.json`` (export
  ``results/p2_03c_s3_s_sel_t1_<front>_<commit7>.json``).
- Exit: 0 done; 1 a job failed; 2 refused; 3 a mechanism check is not met (S-sel, S-sel-t1).

Example ``steps/p2_03c_s3_s_sel_instance.json`` (abridged)::

  {"front_end": "instance", "houses": 47,
   "mean_idf1": {"frozen": 0.41, "T_CR": 0.53, "W": 0.49, "U": 0.47},
   "configuration": {"chosen": "W", "u_minus_w": -0.02, "margin": 0.005, "mean_idf1": {"W": 0.49, "U": 0.47}},
   "s_sel": {"learned_minus_frozen": 0.08, "ceiling_minus_frozen": 0.12, "needed": 0.06, "passed": true},
   "integrity": {"all_refused": {"jobs": 2, "identical": 2}, "frozen_edit_free": 47},
   "agreement": {"W": {"registered:split": {"rows": 901234, "positives": 812, "accepted": 954, ...}, ...}, "U": {...}},
   "passed": true}

Example ``steps/p2_03c_s3_s_sel_t1_sam2.json`` (abridged)::

  {"front_end": "sam2", "houses": 47, "configuration": "U", "seed": 7, "head_seed": 7,
   "mean_idf1": {"frozen": 0.75, "T_CR": 0.82, "t0": 0.76, "t1": 0.79}, "t1_minus_t0": 0.03,
   "s_sel": {"learned_minus_frozen": 0.04, "ceiling_minus_frozen": 0.07, "needed": 0.035, "passed": true},
   "agreement": {"t0": {...}, "t1": {...}}, "payloads": {"t0": "<sha256>", "t1": "<sha256>"}, "passed": true}
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)
import p2_02_replay as replay  # noqa: E402  (job_state)
import p2_03b as stage  # noqa: E402  (context, arm_job, run_jobs, steps)
import p2_03b_gate_sam2 as gate_sam2  # noqa: E402  (frozen_edits, edits_free)
import p2_03c as ceilings  # noqa: E402  (the P2-03c-2 settings)
import p2_03c_s3 as r0_entry  # noqa: E402  (load_config, r0_jobs, CONFIG_PATH)

LEARNED_JOB_SCRIPT = HERE.parent / "p2_03c_learned_job.py"
REGISTERED_JOB_SCRIPT = stage.JOB_SCRIPT
READER = "p2_03c_s3_learn"
TRAIN_ROUNDS = ("t0", "t1")
REPORTED_METRICS = ("idf1", "node_f1", "b3_precision", "b3_recall")
#: Set by ``cmd_train`` before the training processes fork: head -> {"training": table, "selection": table}.
_TABLES: dict[str, dict[str, Any]] = {}


def say(text: str) -> None:
    print(f"[p2-03c-s3] {text}", flush=True)


def load_config() -> dict[str, Any]:
    from identity_revision import p2_03c_learned as learned

    config = r0_entry.load_config()
    try:
        learned.validate_protocol(config)
    except ValueError as exc:
        raise common.EntryRefusal(f"{r0_entry.CONFIG_PATH.name} differs from the registered constants: {exc}") from exc
    return config


def setting(ctx: dict[str, Any], config: dict[str, Any], front: str) -> dict[str, Any]:
    """The r0 jobs by episode, the houses by role and the P2-03c-2 settings of the front end."""

    jobs, role = r0_entry.r0_jobs(ctx, config, front)  # refuses a front end whose gate step did not pass
    return {"r0": {job["episode_id"]: job for job in jobs}, "role": role,
            "found": ceilings.settings_2(ctx, ceilings.load_config(), front),
            "houses": {name: sorted(episode for episode, value in role.items() if value == name) for name in r0_entry.ROLES}}


def heads_file(out: Path, front: str, round_name: str, configuration: str, seed: int) -> Path:
    return out / "heads" / front / round_name / f"CR-{configuration}" / f"s{int(seed)}.json"


# --------------------------------------------------------------------------
# job specs
# --------------------------------------------------------------------------

def frozen_job(ctx: dict[str, Any], config: dict[str, Any], front: str, found: dict[str, Any], episode: str) -> dict[str, Any]:
    """The frozen memory on one selection house: the ``observe`` job of P2-03c-2 on that house."""

    return stage.arm_job(ctx, phase=config["learned"]["phase"]["sel"], front=front, split="train", episode=episode,
                         frames=found["r0"][episode]["frames"], seed=stage.DEV_SEED, arm="observe", types=[],
                         s1_mode=found["found"]["s1_mode"], hc_cell=None, hc_tau=None, initialisation="a", label_rows=False,
                         reading=False, side_file=None)


def learned_job(ctx: dict[str, Any], config: dict[str, Any], front: str, found: dict[str, Any], episode: str, *,
                round_name: str, configuration: str, refuse: str = "none", frozen: Path | None = None,
                heads_round: str = "t0") -> dict[str, Any]:
    """One job of ``p2_03c_learned_job.py``: the heads of ``configuration`` trained in ``heads_round`` (head seed
    ``t0_seed`` for t0, ``s_sel_t1_seed`` for t1; both 7) act on the house, memory seed 7."""

    from identity_revision import p2_03c_arms as cr
    from identity_revision import p2_03c_learned as learned

    settings, block = found["found"], config["learned"]
    head_seed = int(block["t0_seed"] if heads_round == "t0" else block["s_sel_t1_seed"])
    payload = heads_file(Path(ctx["args"].out), front, heads_round, configuration, head_seed)
    if not payload.is_file():
        raise common.EntryRefusal(f"no {heads_round} heads at {payload}; run train --round {heads_round} first")
    name = configuration if refuse == "none" else f"{configuration}-refuse_{refuse}"
    job = stage.arm_job(ctx, phase=block["phase"][round_name], front=front, split="train", episode=episode,
                        frames=found["r0"][episode]["frames"], seed=stage.DEV_SEED, arm=learned.ARM, types=None,
                        s1_mode=settings["s1_mode"], hc_cell=None, hc_tau=None, initialisation=settings["initialisation"],
                        label_rows=True, reading=False, side_file=stage.side_file(ctx["args"], front, "train", episode),
                        tag=f"{settings['initialisation']}-{name}")
    job["revision"] = {"variant": cr.CLOSURE, "constrained": {"arm": learned.ARM, "families": settings["m1"]["families"]}}
    job["learned"] = {"round": round_name, "configuration": configuration, "head_seed": head_seed,
                      "payload": str(payload), "payload_sha256": common.file_sha256(payload), "refuse": refuse,
                      "frozen_job": None if frozen is None else str(frozen)}
    return job


def selection_jobs(ctx: dict[str, Any], config: dict[str, Any], front: str, found: dict[str, Any]) -> dict[str, list]:
    """The job sets on the selection houses: ``frozen``, one per configuration, and ``all_refused``."""

    from identity_revision import p2_03c_heads as heads

    houses = found["houses"]["selection"]
    sets: dict[str, list] = {"frozen": [frozen_job(ctx, config, front, found, episode) for episode in houses]}
    for configuration in heads.CONFIGURATIONS:
        sets[configuration] = [learned_job(ctx, config, front, found, episode, round_name="sel",
                                           configuration=configuration) for episode in houses]
    frozen_out = {job["episode_id"]: Path(job["out"]) for job in sets["frozen"]}
    sets["all_refused"] = [learned_job(ctx, config, front, found, episode, round_name="sel",
                                       configuration=heads.INTEGRITY_CONFIGURATION, refuse="all", frozen=frozen_out[episode])
                           for episode in houses[:int(config["learned"]["integrity_houses"])]]
    return sets


def r1_jobs(ctx: dict[str, Any], config: dict[str, Any], front: str, found: dict[str, Any], chosen: str) -> list:
    return [learned_job(ctx, config, front, found, episode, round_name="r1", configuration=chosen)
            for episode in found["houses"]["training"]]


def selection_t1_jobs(ctx: dict[str, Any], config: dict[str, Any], front: str, found: dict[str, Any], chosen: str) -> list:
    """The t1 heads of the chosen configuration on the selection houses (check S-sel-t1, ruling of 2026-12-13)."""

    return [learned_job(ctx, config, front, found, episode, round_name="sel_t1", configuration=chosen, heads_round="t1")
            for episode in found["houses"]["selection"]]


def peak_gib(jobs: list[dict[str, Any]]) -> float | None:
    peaks = [float(common.load_json(Path(job["out"]) / stage.RECEIPT)["peak_rss_mib"]) for job in jobs
             if replay.job_state(Path(job["out"])) == "done"]
    return max(peaks) / 1024.0 if peaks else None


def run_learned(ctx: dict[str, Any], config: dict[str, Any], jobs: list, *, step: str, measured: list,
                script: Path = LEARNED_JOB_SCRIPT) -> dict[str, Any]:
    """The pool on learned jobs, capped by the footprint measured on the done r0 and learned jobs.  ``script``: the
    job script the pool starts (the validation entry passes the harvest job for T-CR)."""

    args, sizing = ctx["args"], config["harvest"]["workers"]
    peak = peak_gib([*measured, *jobs])
    if peak is None:
        raise common.EntryRefusal("no done r0 job of the front end to size the workers from")
    per_worker = max(float(sizing["per_worker_gib_floor"]), float(sizing["headroom"]) * peak)
    cap = common.memory_workers(common.resources(), reserve_gib=float(ctx["p02"]["workers"]["reserve_gib"]),
                                per_worker_gib=per_worker)
    if cap is not None:
        args.workers = min(args.workers, cap) if args.workers else cap
    say(f"{step}: {len(jobs)} jobs of {script.name}; at most {args.workers} workers (per worker {per_worker:.2f} GiB from the largest "
        f"measured peak {peak:.2f} GiB)")
    stage.JOB_SCRIPT = script  # the pool of p2_03b.run_jobs starts this script
    return stage.run_jobs(ctx, jobs, step=step)


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------

def table_task(task: dict[str, Any]) -> dict[str, Any]:
    """Both heads' tables of one job's stream (the chain is checked on the way) and the stream's digest."""

    from identity_revision import p2_03c_harvest as harvest
    from identity_revision import p2_03c_learned as learned

    folder = Path(task["job"])
    recorded = common.load_json(folder / stage.RECEIPT)["outputs"][harvest.ROWS_FILE]
    return {**task, "stream_sha256": recorded,
            "tables": learned.stream_tables(folder / harvest.ROWS_FILE, episode=task["episode"], house=task["episode"])}


def train_task(task: dict[str, Any]) -> dict[str, Any]:
    from identity_revision import p2_03c_heads as heads

    started = time.time()
    tables = _TABLES[task["head"]]
    entry = heads.train_tables(tables["training"], tables["selection"], head=task["head"], seed=task["seed"],
                               configuration=task["configuration"])
    return {**task, "entry": entry, "wall_seconds": round(time.time() - started, 1)}


def run_trainings(tasks: list[dict[str, Any]], workers: int) -> list[dict[str, Any]]:
    """The trainings, in forked processes that read ``_TABLES`` (nothing is copied); in this process when one worker."""

    if workers <= 1 or len(tasks) <= 1:
        return [train_task(task) for task in tasks]
    import multiprocessing

    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        return list(pool.map(train_task, tasks))


def sources_of(found: dict[str, Any], round_jobs: dict[str, dict[str, list]]) -> list[dict[str, Any]]:
    """The streams a training reads, in the order of the tables: per role, round r0 then r1, episodes ascending."""

    return [{"role": role, "round": round_name, "episode": job["episode_id"], "job": job["out"]}
            for role in r0_entry.ROLES for round_name in sorted(round_jobs)
            for job in sorted(round_jobs[round_name][role], key=lambda item: item["episode_id"])]


def chosen_configuration(out: Path, front: str) -> str:
    """The configuration of the front end's S-sel step, for round r1 and training t1.

    Ruling of 2026-12-13: S-sel on the t0 heads is a reading and refuses nothing.  Refused: a step whose
    all-refused jobs did not all end in the frozen memory, and a step whose choice is not the one the configuration
    rule of this code gives on the step's means (a step written before the revision of item S3; run ``s-sel`` again).
    Example: {"configuration": {"chosen": "U", "mean_idf1": {"W": 0.689, "U": 0.759}},
              "integrity": {"all_refused": {"jobs": 2, "identical": 2}}, "passed": false} -> "U"."""

    from identity_revision import p2_03c_heads as heads

    s_sel = stage.require_step(out, f"p2_03c_s3_s_sel_{front}")
    held = s_sel["integrity"]["all_refused"]
    if not held["jobs"] == held["identical"] > 0:
        raise common.EntryRefusal(f"the integrity check of the S-sel step of {front} did not pass: {held}")
    chosen = s_sel["configuration"]["chosen"]
    ruled = heads.choose_configuration(s_sel["configuration"]["mean_idf1"])["chosen"]
    if chosen != ruled:
        raise common.EntryRefusal(f"the S-sel step of {front} records {chosen}; the configuration rule gives {ruled} on "
                                  "its means; run s-sel again")
    return chosen


def cmd_train(args: argparse.Namespace) -> int:
    from identity_revision import p2_03c_harvest as harvest
    from identity_revision import p2_03c_heads as heads
    from identity_revision import p2_03c_learned as learned

    config = load_config()
    ctx = stage.context(args)
    front, out, block = args.front_end, Path(args.out), config["learned"]
    found = setting(ctx, config, front)
    coverage = stage.require_step(out, f"p2_03c_s3_coverage_{front}")
    if not coverage["passed"]:
        raise common.EntryRefusal(f"the coverage step of {front} did not pass (failing {coverage['coverage']['failing']}); "
                                  "a head or family leaves the head set only by a ruling")
    by_role = {role: [found["r0"][episode] for episode in found["houses"][role]] for role in r0_entry.ROLES}
    round_jobs = {"r0": by_role}
    if args.round == "t0":
        wanted = [(configuration, int(block["t0_seed"])) for configuration in heads.CONFIGURATIONS]
    else:
        chosen = chosen_configuration(out, front)
        round_jobs["r1"] = {"training": r1_jobs(ctx, config, front, found, chosen),
                            "selection": selection_jobs(ctx, config, front, found)[chosen]}
        wanted = [(chosen, int(seed)) for seed in block["t1_seeds"]]
    sources = sources_of(found, round_jobs)
    stage.done_jobs([job for sets in round_jobs.values() for jobs in sets.values() for job in jobs])
    common.refuse_paths([source["job"] for source in sources], reader=READER)
    info = common.resources()
    readers = max(1, min(len(sources), common.cpu_workers(info), args.workers or len(sources)))
    started = time.time()
    try:
        with ProcessPoolExecutor(max_workers=readers) as pool:
            read = list(pool.map(table_task, sources, chunksize=1))
    except harvest.P2HarvestError as exc:  # a stream whose chain or labels do not hold
        raise common.EntryRefusal(f"a stream is not as sealed: {exc}") from exc
    digest = hashlib.sha256("\n".join(f"{item['round']}:{item['role']}:{item['episode']}:{item['stream_sha256']}"
                                      for item in read).encode("utf-8")).hexdigest()
    named = {"streams": len(read), "streams_sha256": digest,
             "rounds": {name: {role: len(jobs) for role, jobs in sets.items()} for name, sets in round_jobs.items()}}
    _TABLES.clear()
    for head in heads.HEADS:
        _TABLES[head] = {role: learned.concat([item["tables"][head] for item in read if item["role"] == role])
                         for role in r0_entry.ROLES}
    del read
    table_seconds = round(time.time() - started, 1)
    rows = {head: {role: {"rows": int(_TABLES[head][role]["y"].shape[0]), "positives": int(_TABLES[head][role]["y"].sum()),
                          "groups": int(len(heads.group_batches(_TABLES[head][role]["group"]))),
                          "houses": len(_TABLES[head][role]["houses"])} for role in r0_entry.ROLES} for head in heads.HEADS}
    # payloads that exist are kept when they name the same streams
    paths = {key: heads_file(out, front, args.round, *key) for key in wanted}
    kept = []
    for key, path in paths.items():
        if path.is_file():
            if common.load_json(path).get("sources") != named:
                raise common.EntryRefusal(f"{path} exists and names other source streams; nothing is overwritten")
            kept.append(key)
    tasks = [{"configuration": key[0], "seed": key[1], "head": head} for key in wanted if key not in kept
             for head in heads.HEADS]
    table_gib = {head: sum(_TABLES[head][role]["x"].nbytes for role in r0_entry.ROLES) / common.GIB for head in heads.HEADS}
    per_training = 0.5 * max(table_gib.values()) + float(block["training_overhead_gib"])
    workers = max(1, min(len(tasks) or 1, common.cpu_workers(info), args.workers or len(tasks) or 1))
    if info.get("memory_bytes") is not None:
        free = int(info["memory_bytes"]) / common.GIB - float(ctx["p02"]["workers"]["reserve_gib"]) - sum(table_gib.values())
        workers = max(1, min(workers, int(free // per_training)))
    basis = {"tasks": len(tasks), "workers": workers, "requested": args.workers, "vcpu": info.get("vcpu"),
             "tables_gib": {head: round(value, 2) for head, value in table_gib.items()},
             "per_training_gib": round(per_training, 2), "table_readers": readers, "rule": block["training_workers_rule"]}
    say(f"{front} {args.round}: {len(sources)} streams read in {table_seconds} s; rows {rows}; {len(tasks)} trainings on "
        f"{workers} workers ({basis}); {len(kept)} payloads kept")
    started = time.time()
    done = run_trainings(tasks, workers)
    for key in wanted:
        if key in kept:
            continue
        entries = {item["head"]: item["entry"] for item in done if (item["configuration"], item["seed"]) == key}
        payload = {"schema_version": heads.SCHEMA_VERSION, "head_set": heads.HEAD_SET, "seed": key[1], "configuration": key[0],
                   "round": args.round, "front_end": front, "sources": named, "code": ctx["state"],
                   "config_sha256": common.file_sha256(r0_entry.CONFIG_PATH),
                   "heads": {head: entries[head] for head in heads.HEADS}}
        heads.Scorer(payload)  # the payload loads as the job will load it
        common.write_json(paths[key], payload)
    summary = []
    for key in wanted:
        payload = common.load_json(paths[key])
        per_head = {}
        for head in heads.HEADS:
            entry = payload["heads"][head]
            best = entry["epochs"][entry["best_epoch"]]
            per_head[head] = {"rows": entry["rows"], "pos_weight": entry["pos_weight"], "best_epoch": entry["best_epoch"],
                              "select_loss": best["select_loss"], "train_loss_after": best["train_loss_after"]}
        summary.append({"configuration": key[0], "seed": key[1], "path": str(paths[key]),
                        "sha256": common.file_sha256(paths[key]), "kept": key in kept, "heads": per_head})
    body = {"step": f"P2-S3 CR, training {args.round} of head set CR (item {'S3' if args.round == 't0' else 'S4'})",
            "decision": config["decision"], "code": ctx["state"], "config_sha256": common.file_sha256(r0_entry.CONFIG_PATH),
            "written_utc": common.utc_now(), "front_end": front, "round": args.round, "sources": named, "rows": rows,
            "payloads": summary, "workers_basis": basis, "table_seconds": table_seconds,
            "training_seconds": round(time.time() - started, 1),
            "training_wall_seconds": {f"{t['configuration']}:s{t['seed']}:{t['head']}": t["wall_seconds"] for t in done}}
    path = stage.step_path(out, f"p2_03c_s3_train_{args.round}_{front}")
    common.write_json(path, body)
    say(f"{front} {args.round}: {len(done)} trainings in {body['training_seconds']} s; wrote {path}")
    return 0


# --------------------------------------------------------------------------
# the selection houses: frozen, CR under W and U, the reading
# --------------------------------------------------------------------------

def cmd_frozen(args: argparse.Namespace) -> int:
    config = load_config()
    ctx = stage.context(args)
    front = args.front_end
    found = setting(ctx, config, front)
    stage.done_jobs([found["r0"][episode] for episode in found["houses"]["selection"]])  # their inputs are on the host
    jobs = [frozen_job(ctx, config, front, found, episode) for episode in found["houses"]["selection"]]
    stage.JOB_SCRIPT = REGISTERED_JOB_SCRIPT
    receipt = stage.run_jobs(ctx, jobs, step=f"p2_03c_s3_sel_frozen_{front}")
    return 0 if receipt["complete"] else 1


def cmd_select(args: argparse.Namespace) -> int:
    config = load_config()
    ctx = stage.context(args)
    front = args.front_end
    found = setting(ctx, config, front)
    stage.require_step(Path(args.out), f"p2_03c_s3_train_t0_{front}")
    sets = selection_jobs(ctx, config, front, found)
    stage.done_jobs(sets["frozen"])  # the all-refused jobs read them
    jobs = [job for name, group in sets.items() if name != "frozen" for job in group]
    receipt = run_learned(ctx, config, jobs, step=f"p2_03c_s3_sel_cr_{front}", measured=list(found["r0"].values()))
    return 0 if receipt["complete"] else 1


def job_body(job: dict[str, Any]) -> dict[str, Any]:
    """``p2_job.json`` of a done job, after checking that it is the job of its spec."""

    body = common.load_json(Path(job["out"]) / "p2_job.json")
    found = (body.get("arm"), body.get("front_end"), body.get("phase"), body.get("episode_id"), int(body.get("seed", -1)),
             body.get("initialisation"), body.get("revision"))
    wanted = (job["arm"], job["front_end"], job["phase"], job["episode_id"], stage.DEV_SEED, job["initialisation"],
              job.get("revision"))
    if found != wanted:
        raise common.EntryRefusal(f"{job['job_id']}: the job file is {found}, not {wanted}")
    return body


def metrics_of(body: dict[str, Any]) -> dict[str, Any]:
    from identity_revision import p2_03b_report as report

    row = report.job_row(body, arm="frozen")  # the arm name only labels the row; the fields are the same for every arm
    return {name: row["metrics"][name] for name in REPORTED_METRICS}


def require_edit_free(bodies: dict[str, dict[str, Any]]) -> None:
    for episode, body in bodies.items():
        edits = gate_sam2.frozen_edits(body)
        if not gate_sam2.edits_free(edits):
            raise common.EntryRefusal(f"the frozen job of {episode} is not an edit-free observe job: {edits}")


def one_payload(bodies: dict[str, dict[str, Any]], configuration: str) -> str:
    """The sha256 of the heads payload a job set ran: one payload, of ``configuration``, no row refused."""

    named = {(body["learned"]["configuration"], body["learned"]["refuse"], body["learned"]["payload_sha256"])
             for body in bodies.values()}
    if len(named) != 1 or next(iter(named))[:2] != (configuration, "none"):
        raise common.EntryRefusal(f"the {configuration} jobs do not name one payload of that configuration: {named}")
    return next(iter(named))[2]


def pooled_agreement(bodies: dict[str, dict[str, Any]]) -> dict[str, dict[str, int]]:
    """The agreement counts of a job set, summed over its houses, per family and candidate type."""

    pooled: dict[str, dict[str, int]] = {}
    for body in bodies.values():
        for name, entry in body["observer"]["summary"]["learned"]["agreement"].items():
            slot = pooled.setdefault(name, {})
            for field, value in entry.items():
                slot[field] = slot.get(field, 0) + int(value)
    return dict(sorted(pooled.items()))


def cmd_s_sel(args: argparse.Namespace) -> int:
    from identity_revision import p2_03c_heads as heads
    from identity_revision import p2_03c_learned as learned

    config = load_config()
    ctx = stage.context(args)
    front, out = args.front_end, Path(args.out)
    if args.export and ctx["state"]["dirty"]:
        raise common.EntryRefusal("an export needs a clean checkout")
    found = setting(ctx, config, front)
    houses = found["houses"]["selection"]
    sets = selection_jobs(ctx, config, front, found)
    sets["T_CR"] = [found["r0"][episode] for episode in houses]
    for jobs in sets.values():  # nothing is read before every set is done
        stage.done_jobs(jobs)
    bodies = {name: {job["episode_id"]: job_body(job) for job in jobs} for name, jobs in sets.items()}
    require_edit_free(bodies["frozen"])
    payloads = {configuration: one_payload(bodies[configuration], configuration) for configuration in heads.CONFIGURATIONS}
    metrics = {name: {episode: metrics_of(bodies[name][episode]) for episode in houses}
               for name in learned.SELECTION_ARMS}
    reading = learned.selection_reading({episode: {name: metrics[name][episode]["idf1"] for name in learned.SELECTION_ARMS}
                                         for episode in houses})
    refused = [common.load_json(Path(job["out"]) / stage.RECEIPT)["learned"]["all_refused"] for job in sets["all_refused"]]
    agreement = {configuration: pooled_agreement(bodies[configuration]) for configuration in heads.CONFIGURATIONS}
    means = {name: {metric: sum(float(metrics[name][episode][metric]) for episode in houses) / len(houses)
                    for metric in REPORTED_METRICS} for name in learned.SELECTION_ARMS}
    integrity = {"all_refused": {"jobs": len(refused), "identical": sum(1 for item in refused if item["final_memory_identical"]),
                                 "houses": [job["episode_id"] for job in sets["all_refused"]]},
                 "frozen_edit_free": len(bodies["frozen"])}
    passed = bool(reading["s_sel"]["passed"]) and integrity["all_refused"]["jobs"] == integrity["all_refused"]["identical"] > 0
    body = {"check": "P2-S3 CR, items S3 and S5: the configuration and S-sel on the selection houses",
            "decision": config["decision"], "code": ctx["state"], "config_sha256": common.file_sha256(r0_entry.CONFIG_PATH),
            "written_utc": common.utc_now(), "front_end": front, "seed": stage.DEV_SEED, "houses": reading["houses"],
            "mean_idf1": reading["mean_idf1"], "configuration": reading["configuration"], "s_sel": reading["s_sel"],
            "integrity": integrity, "agreement": agreement, "mean_metrics": means, "payloads": payloads,
            "per_house": {episode: {name: metrics[name][episode] for name in learned.SELECTION_ARMS} for episode in houses},
            "on_failure": "S-sel on the t0 heads is a reading and refuses no later step (ruling of 2026-12-13); a failed "
                          "integrity check refuses round r1 and training t1",
            "passed": passed}
    path = stage.step_path(out, f"p2_03c_s3_s_sel_{front}")
    common.write_json(path, body)
    say(f"{front}: mean IDF1 {reading['mean_idf1']}; chosen {reading['configuration']['chosen']}; S-sel {reading['s_sel']}; "
        f"integrity {integrity['all_refused']}; wrote {path}")
    if args.export:
        target = common.ROOT / "results" / f"p2_03c_s3_s_sel_{front}_{ctx['state']['commit'][:7]}.json"
        shutil.copyfile(path, target)
        say(f"exported {target} (sha256 {common.file_sha256(target)})")
    return 0 if passed else 3


def cmd_harvest_r1(args: argparse.Namespace) -> int:
    config = load_config()
    ctx = stage.context(args)
    front = args.front_end
    found = setting(ctx, config, front)
    chosen = chosen_configuration(Path(args.out), front)
    jobs = r1_jobs(ctx, config, front, found, chosen)
    measured = [*found["r0"].values(), *selection_jobs(ctx, config, front, found)[chosen]]
    receipt = run_learned(ctx, config, jobs, step=f"p2_03c_s3_r1_{front}", measured=measured)
    return 0 if receipt["complete"] else 1


def cmd_select_t1(args: argparse.Namespace) -> int:
    config = load_config()
    ctx = stage.context(args)
    front, out = args.front_end, Path(args.out)
    found = setting(ctx, config, front)
    stage.require_step(out, f"p2_03c_s3_train_t1_{front}")
    chosen = chosen_configuration(out, front)
    measured = [*found["r0"].values(), *selection_jobs(ctx, config, front, found)[chosen],
                *r1_jobs(ctx, config, front, found, chosen)]
    jobs = selection_t1_jobs(ctx, config, front, found, chosen)
    receipt = run_learned(ctx, config, jobs, step=f"p2_03c_s3_sel_t1_{front}", measured=measured)
    return 0 if receipt["complete"] else 1


def cmd_s_sel_t1(args: argparse.Namespace) -> int:
    """The check S-sel-t1 (ruling of 2026-12-13): CR under the t1 heads against the frozen and T-CR jobs of the t0
    reading, on the selection houses."""

    from identity_revision import p2_03c_learned as learned

    config = load_config()
    ctx = stage.context(args)
    front, out = args.front_end, Path(args.out)
    if args.export and ctx["state"]["dirty"]:
        raise common.EntryRefusal("an export needs a clean checkout")
    found = setting(ctx, config, front)
    houses = found["houses"]["selection"]
    chosen = chosen_configuration(out, front)
    first = selection_jobs(ctx, config, front, found)
    sets = {"frozen": first["frozen"], "T_CR": [found["r0"][episode] for episode in houses], "t0": first[chosen],
            "t1": selection_t1_jobs(ctx, config, front, found, chosen)}
    for jobs in sets.values():  # nothing is read before every set is done
        stage.done_jobs(jobs)
    bodies = {name: {job["episode_id"]: job_body(job) for job in jobs} for name, jobs in sets.items()}
    require_edit_free(bodies["frozen"])
    payloads = {name: one_payload(bodies[name], chosen) for name in ("t0", "t1")}
    for name, ran in payloads.items():  # the jobs ran the heads that are on disk now
        on_disk = sets[name][0]["learned"]["payload_sha256"]
        if ran != on_disk:
            raise common.EntryRefusal(f"the {name} jobs ran the payload {ran[:12]}, the {name} heads file is {on_disk[:12]}")
    metrics = {name: {episode: metrics_of(bodies[name][episode]) for episode in houses} for name in learned.T1_ARMS}
    reading = learned.selection_reading_t1({episode: {name: metrics[name][episode]["idf1"] for name in learned.T1_ARMS}
                                            for episode in houses})
    means = {name: {metric: sum(float(metrics[name][episode][metric]) for episode in houses) / len(houses)
                    for metric in REPORTED_METRICS} for name in learned.T1_ARMS}
    passed = bool(reading["s_sel"]["passed"])
    body = {"check": "P2-S3 CR, check S-sel-t1 on the selection houses (ruling of 2026-12-13)",
            "decision": config["decision"], "code": ctx["state"], "config_sha256": common.file_sha256(r0_entry.CONFIG_PATH),
            "written_utc": common.utc_now(), "front_end": front, "seed": stage.DEV_SEED,
            "head_seed": int(config["learned"]["s_sel_t1_seed"]), "houses": reading["houses"], "configuration": chosen,
            "mean_idf1": reading["mean_idf1"], "s_sel": reading["s_sel"], "t1_minus_t0": reading["t1_minus_t0"],
            "agreement": {name: pooled_agreement(bodies[name]) for name in ("t0", "t1")}, "mean_metrics": means,
            "payloads": payloads,
            "per_house": {episode: {name: metrics[name][episode] for name in learned.T1_ARMS} for episode in houses},
            "on_failure": "S-sel-t1 not met: the learned arm of the front end is a negative result on the selection houses; "
                          "no validation arm of the front end runs and the user rules on what is reported",
            "passed": passed}
    path = stage.step_path(out, f"p2_03c_s3_s_sel_t1_{front}")
    common.write_json(path, body)
    say(f"{front}: mean IDF1 {reading['mean_idf1']}; {chosen} t1 - t0 {reading['t1_minus_t0']:+.4f}; S-sel-t1 "
        f"{reading['s_sel']}; wrote {path}")
    if args.export:
        target = common.ROOT / "results" / f"p2_03c_s3_s_sel_t1_{front}_{ctx['state']['commit'][:7]}.json"
        shutil.copyfile(path, target)
        say(f"exported {target} (sha256 {common.file_sha256(target)})")
    return 0 if passed else 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    runs = ("frozen", "select", "harvest-r1", "select-t1")
    for name, func in (("train", cmd_train), ("frozen", cmd_frozen), ("select", cmd_select), ("s-sel", cmd_s_sel),
                       ("harvest-r1", cmd_harvest_r1), ("select-t1", cmd_select_t1), ("s-sel-t1", cmd_s_sel_t1)):
        p = sub.add_parser(name)
        p.add_argument("--data-root", default="/root/autodl-tmp")
        p.add_argument("--out", default="/root/autodl-tmp/p2_runs/p2-03b")
        p.add_argument("--frozen-root", help="clean detached worktree of the frozen commit (jobs)")
        p.add_argument("--front-end", choices=stage.FRONT_ENDS, required=True)
        p.add_argument("--workers", type=int, help="cap the derived worker count")
        p.add_argument("--allow-dirty", action="store_true", help="a dry check on a dirty checkout (no export)")
        if name == "train":
            p.add_argument("--round", choices=TRAIN_ROUNDS, required=True)
        if name in runs:
            p.add_argument("--retry-failed", action="store_true")
            p.add_argument("--min-free-gib", type=float, default=20.0)
        if name in ("s-sel", "s-sel-t1"):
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
