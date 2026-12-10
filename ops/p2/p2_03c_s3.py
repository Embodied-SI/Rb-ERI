#!/usr/bin/env python3
"""P2-S3 for constrained repair (CR): the stage entry.  Delivery 2: the harvest of round r0 and its coverage.

Registered in docs/DECISIONS.md, "Ruling on 2026-12-10: P2-S3 supplement of P2-03b-P for the learned CR heads".
Planned: reviewed by the user before any run (D-059).  Config: ``configs/p2/p2_03c_heads.json``.

Subcommands, in the order they run (each needs ``--front-end instance|sam2``; ``harvest`` needs ``--frozen-root``):

  inventory                          file presence of every input of round r0; reads no content.  A harvest
                                     set runs when no input of its own houses is listed as missing
  harvest --round r0 --houses trial  the two P2-dev2 houses whose stored T-CR jobs have the largest peak memory,
                                     on two workers: the replay check (item S2) and the measurement of item S9
  harvest --round r0 --houses reference   every P2-dev2 house, each checked against its stored T-CR job;
                                     refused until the trial is complete
  harvest --round r0 --houses all    every training and selection house; refused until the reference set is
                                     complete; done jobs are kept
  coverage [--export]                rows and positives per head and SPLIT family on the training houses against
                                     the lines of item S5; rows of the selection houses; the replay checks; time
                                     and peak memory of the jobs

Round r0 is the T-CR job (``p2_03c_harvest_job.py``; the teacher acts) on the houses of ruling 104-1 1a, seed 7,
with the settings of P2-03c-2 (initialisation, ``s1_mode``, families of the M1 rule).  It runs only on a front end
whose gate step C-CR passed.

- Read boundary: the train roots of the front end and the side files, as P2-03c-2; no validation, ``test/*`` or
  ``s3-05-run/*`` path (``p2_common.refuse_paths``).
- Writes: ``<out>/jobs/p2_03c_s3_r0/<front>/train/<episode>/s7/T_CR-b/`` and the steps below.  The stored P2-03c-2
  jobs are read for the replay check and are not written.
- Resume: a job that is done is kept; a failed job blocks until ``--retry-failed`` sets it aside; nothing is
  overwritten.
- Workers: the pool of ``p2_03b.run_jobs`` (vCPU - 2, the P2-02 memory rule), capped by this job's own footprint:
  the trial runs on ``harvest.workers.trial_workers``; after it, per worker = max(``per_worker_gib_floor``,
  ``headroom`` x the largest peak of the r0 jobs of the front end that are done).  A house larger than every
  measured one can still be killed for memory; its job is then failed, kept, and rerun with ``--retry-failed``
  and a smaller ``--workers``.
- Steps: ``steps/p2_03c_s3_inventory_<front>.json``, ``steps/run_p2_03c_s3_r0_<houses>_<front>.json`` (the pool),
  ``steps/p2_03c_s3_r0_<houses>_reading_<front>.json`` (time, peak memory and replay check per job, beside the
  stored job's), ``steps/p2_03c_s3_coverage_<front>.json``; export
  ``results/p2_03c_s3_coverage_<front>_<commit7>.json``.
- Exit: 0 done; 1 a job failed; 2 refused; 3 a mechanism check is not met (missing inputs, coverage).

Example ``steps/p2_03c_s3_coverage_sam2.json`` (abridged)::

  {"front_end": "sam2", "round": "r0", "houses": {"training": 202, "selection": 47},
   "coverage": {"heads": {"split": {"rows": 9120331, "positives": 31044, "houses": 198, "passed": true}, ...},
                "split_families": {"registered": {...}, "F": {...}, "G": {...}}, "failing": [], "passed": true},
   "selection_rows": {"head:split": 2100441, "head:merge": 4003112},
   "replay": {"jobs": 59, "passed": 59},
   "jobs": {"wall_hours": 131.2, "peak_rss_mib_max": 2890.1, "rows": 41200310}}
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
import p2_03b as stage  # noqa: E402  (context, arm_job, run_jobs, steps, train_houses)
import p2_03c as ceilings  # noqa: E402  (the P2-03c-2 settings and job sets)

CONFIG_PATH = common.ROOT / "configs" / "p2" / "p2_03c_heads.json"
JOB_SCRIPT = HERE.parent / "p2_03c_harvest_job.py"
READER = "p2_03c_s3"
ROUNDS = ("r0",)
HOUSE_SETS = ("trial", "reference", "all")  # each set holds the one before it
ROLES = ("training", "selection")


def say(text: str) -> None:
    print(f"[p2-03c-s3] {text}", flush=True)


def load_config() -> dict[str, Any]:
    from identity_revision import p2_03c_harvest as harvest
    from identity_revision import p2_03c_heads as heads

    config = common.load_json(CONFIG_PATH)
    try:
        heads.validate_protocol(config)
        harvest.validate_protocol(config)
    except ValueError as exc:
        raise common.EntryRefusal(f"{CONFIG_PATH.name} differs from the registered constants: {exc}") from exc
    return config


def r0_jobs(ctx: dict[str, Any], config: dict[str, Any], front: str) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """(the r0 job spec of every training and selection house, episode -> role).  A P2-dev2 house names its stored
    T-CR job as the reference of the replay check."""

    from identity_revision import p2_03c_arms as cr

    out = Path(ctx["args"].out)
    protocol = ceilings.load_config()
    gate = stage.require_step(out, f"p2_03c_2_gate_{front}")
    if not gate["passed"]:
        raise common.EntryRefusal(f"the gate step says C-CR did not pass on {front}; no head is trained there")
    found = ceilings.settings_2(ctx, protocol, front)
    stored = {job["episode_id"]: job["out"] for job in ceilings.dev2_jobs(ctx, protocol, front, "T_CR")}
    houses = stage.train_houses(ctx, front)
    role = {episode: name for name in ROLES for episode in houses[name]}
    block = config["harvest"]
    strays = sorted(set(stored) - set(role))
    if strays:
        raise common.EntryRefusal(f"{len(strays)} P2-dev2 houses of {front} are not training or selection houses: {strays[:3]}")
    jobs = []
    for episode, frames in stage.episodes(ctx, front, "train").items():
        if episode not in role:
            continue
        job = stage.arm_job(ctx, phase=block["phase"]["r0"], front=front, split="train", episode=episode, frames=frames,
                            seed=stage.DEV_SEED, arm="T_CR", types=None, s1_mode=found["s1_mode"], hc_cell=None, hc_tau=None,
                            initialisation=found["initialisation"], label_rows=True, reading=False,
                            side_file=stage.side_file(ctx["args"], front, "train", episode), tag=found["initialisation"])
        job["revision"] = {"variant": cr.CLOSURE, "constrained": {"arm": "T_CR", "families": found["m1"]["families"]}}
        job["harvest"] = {"round": "r0", "reference_job": stored.get(episode)}
        jobs.append(job)
    if len(jobs) != len(role):
        raise common.EntryRefusal(f"{len(jobs)} r0 jobs for {len(role)} training and selection houses of {front}")
    return jobs, role


def job_inputs(job: dict[str, Any]) -> list[str]:
    """The paths one r0 job reads: its roots, its episode directories, its side file and, for a reference house,
    the receipt of the stored T-CR job."""

    argv = job["audit_argv"]
    per_episode = [Path(argv[argv.index(option) + 1]) / job["episode_id"] for option in ("--cache-root", "--geometry-root")]
    paths = [*job["read_paths"], *per_episode, job["side_file"]]
    if job["harvest"]["reference_job"]:
        paths.append(Path(job["harvest"]["reference_job"]) / stage.RECEIPT)
    return [str(path) for path in paths]


def cmd_inventory(args: argparse.Namespace) -> int:
    config = load_config()
    ctx = stage.context(args)
    front, out = args.front_end, Path(args.out)
    jobs, role = r0_jobs(ctx, config, front)
    wanted = {path for job in jobs for path in job_inputs(job)}
    common.refuse_paths(sorted(wanted), reader=READER)
    missing = sorted(path for path in wanted if not Path(path).exists())  # presence only
    lacking = [job for job in jobs if set(missing) & set(job_inputs(job))]
    body = {"step": "P2-S3 CR inventory: file presence of the inputs of round r0, no content read",
            "decision": config["decision"], "code": ctx["state"], "written_utc": common.utc_now(), "front_end": front,
            "houses": {name: sum(1 for value in role.values() if value == name) for name in ROLES},
            "reference_houses": sum(1 for job in jobs if job["harvest"]["reference_job"]),
            "houses_lacking_inputs": {**{name: sum(1 for job in lacking if role[job["episode_id"]] == name) for name in ROLES},
                                      "reference": sum(1 for job in lacking if job["harvest"]["reference_job"])},
            "paths": len(wanted), "missing": missing, "complete": not missing}
    path = stage.step_path(out, f"p2_03c_s3_inventory_{front}")
    common.write_json(path, body)
    say(f"{front}: {len(jobs)} houses, {len(wanted)} paths, {len(missing)} missing, houses lacking inputs "
        f"{body['houses_lacking_inputs']}"
        + (f", e.g. {missing[:2]}" if missing else "") + f"; wrote {path}")
    return 0 if not missing else 3


def measured(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Time, peak memory, rows and replay check of the r0 jobs that are done, beside the stored T-CR job's."""

    rows = []
    for job in sorted(jobs, key=lambda item: item["episode_id"]):
        folder = Path(job["out"])
        if replay.job_state(folder) != "done":
            continue
        receipt = common.load_json(folder / stage.RECEIPT)
        row = {"episode": job["episode_id"], "rows": int(receipt["harvest"]["rows"]),
               "peak_rss_mib": float(receipt["peak_rss_mib"]), "wall_seconds": float(receipt["wall_seconds"]),
               "replay_passed": None if receipt["harvest"]["replay"] is None else bool(receipt["harvest"]["replay"]["passed"])}
        if job["harvest"]["reference_job"]:
            stored = common.load_json(Path(job["harvest"]["reference_job"]) / stage.RECEIPT)
            row.update({"stored_peak_rss_mib": float(stored["peak_rss_mib"]),
                        "stored_wall_seconds": float(stored["wall_seconds"])})
        rows.append(row)
    return rows


def trial_jobs(reference: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """The reference houses whose stored T-CR jobs have the largest peak memory (ties by episode ID)."""

    peaks = {}
    for job in reference:
        receipt = Path(job["harvest"]["reference_job"]) / stage.RECEIPT
        if not receipt.is_file():
            raise common.EntryRefusal(f"no stored T-CR receipt at {receipt}")
        peaks[job["episode_id"]] = float(common.load_json(receipt)["peak_rss_mib"])
    return sorted(reference, key=lambda job: (-peaks[job["episode_id"]], job["episode_id"]))[:count]


def cmd_harvest(args: argparse.Namespace) -> int:
    config = load_config()
    ctx = stage.context(args)
    front, out = args.front_end, Path(args.out)
    missing = set(stage.require_step(out, f"p2_03c_s3_inventory_{front}")["missing"])
    jobs, _ = r0_jobs(ctx, config, front)
    reference = [job for job in jobs if job["harvest"]["reference_job"]]
    lacking = [job["episode_id"] for job in reference if missing & set(job_inputs(job))]
    if lacking:
        raise common.EntryRefusal(f"the inventory of {front} lists missing inputs of {len(lacking)} reference houses")
    sizing = config["harvest"]["workers"]
    trial = trial_jobs(reference, int(sizing["trial_houses"]))
    selected = {"trial": trial, "reference": reference, "all": jobs}[args.houses]
    lacking = [job["episode_id"] for job in selected if missing & set(job_inputs(job))]
    if lacking:  # a set runs when the inventory lists every input of its own houses as present
        raise common.EntryRefusal(f"the inventory of {front} lists missing inputs of {len(lacking)} houses of the set "
                                  f"{args.houses}, e.g. {lacking[:3]}")
    if args.houses == "trial":
        basis = {"rule": sizing["rule"], "workers": int(sizing["trial_workers"]), "per_worker_gib": None, "measured_jobs": 0}
    else:
        earlier = HOUSE_SETS[HOUSE_SETS.index(args.houses) - 1]
        first = stage.require_step(out, f"run_p2_03c_s3_{args.round}_{earlier}_{front}")
        if not first["complete"] or first["jobs"] != len(trial if earlier == "trial" else reference):
            raise common.EntryRefusal(f"the {earlier} set of {front} is not complete; its replay checks and its peak come first")
        done = measured(jobs)
        peak_gib = max(row["peak_rss_mib"] for row in done) / 1024.0
        per_worker = max(float(sizing["per_worker_gib_floor"]), float(sizing["headroom"]) * peak_gib)
        basis = {"rule": sizing["rule"], "per_worker_gib": round(per_worker, 2), "measured_jobs": len(done),
                 "largest_measured_peak_gib": round(peak_gib, 2),
                 "workers": common.memory_workers(common.resources(), reserve_gib=float(ctx["p02"]["workers"]["reserve_gib"]),
                                                  per_worker_gib=per_worker)}
    if basis["workers"] is not None:  # p2_03b.run_jobs sizes by the P2-02 footprint; this job's own footprint caps it
        args.workers = min(args.workers, basis["workers"]) if args.workers else basis["workers"]
    say(f"{front}: {len(selected)} r0 jobs ({args.houses}); at most {args.workers} workers ({basis})")
    stage.JOB_SCRIPT = JOB_SCRIPT  # the pool of p2_03b.run_jobs starts this script
    receipt = stage.run_jobs(ctx, selected, step=f"p2_03c_s3_{args.round}_{args.houses}_{front}")
    done = measured(selected)
    checked = [row for row in done if row["replay_passed"] is not None]
    body = {"step": f"P2-S3 CR, round {args.round}, set {args.houses}: time, peak memory and replay check per job",
            "decision": config["decision"], "code": ctx["state"], "written_utc": common.utc_now(), "front_end": front,
            "houses": args.houses, "jobs": len(selected), "done": len(done), "complete": bool(receipt["complete"]),
            "workers_basis": basis, "workers_cap": args.workers,
            "replay": {"jobs": len(checked), "passed": sum(1 for row in checked if row["replay_passed"])},
            "peak_rss_mib_max": max((row["peak_rss_mib"] for row in done), default=None),
            "stored_peak_rss_mib_max": max((row["stored_peak_rss_mib"] for row in done if "stored_peak_rss_mib" in row),
                                           default=None),
            "wall_hours": round(sum(row["wall_seconds"] for row in done) / 3600.0, 2),
            "stored_wall_hours": round(sum(row.get("stored_wall_seconds", 0.0) for row in done) / 3600.0, 2),
            "per_job": done}
    path = stage.step_path(out, f"p2_03c_s3_{args.round}_{args.houses}_reading_{front}")
    common.write_json(path, body)
    say(f"{front}: {len(done)}/{len(selected)} done; replay {body['replay']}; peak {body['peak_rss_mib_max']} MiB "
        f"(stored {body['stored_peak_rss_mib_max']} MiB); wrote {path}")
    return 0 if receipt["complete"] else 1


def coverage_task(task: dict[str, Any]) -> dict[str, Any]:
    """One job's stream, read group by group (the chain is checked on the way), and its receipt."""

    from identity_revision import p2_03c_harvest as harvest

    job = Path(task["job"])
    receipt = common.load_json(job / stage.RECEIPT)
    counts = harvest.house_counts(harvest.iter_groups(job / harvest.ROWS_FILE, episode=task["episode"], house=task["episode"]))
    return {"episode": task["episode"], "role": task["role"], "counts": counts, "wall_seconds": receipt["wall_seconds"],
            "peak_rss_mib": receipt["peak_rss_mib"], "rows": receipt["harvest"]["rows"], "replay": receipt["harvest"]["replay"]}


def cmd_coverage(args: argparse.Namespace) -> int:
    from identity_revision import p2_03c_harvest as harvest

    config = load_config()
    ctx = stage.context(args)
    front, out = args.front_end, Path(args.out)
    if args.export and ctx["state"]["dirty"]:
        raise common.EntryRefusal("an export needs a clean checkout")
    jobs, role = r0_jobs(ctx, config, front)
    tasks = [{"job": job["out"], "episode": job["episode_id"], "role": role[job["episode_id"]]}
             for job in stage.done_jobs(jobs)]
    workers = max(1, min(len(tasks), common.cpu_workers(common.resources()), args.workers or len(tasks)))
    found: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(coverage_task, task) for task in tasks]):
            try:
                result = future.result()
            except harvest.P2HarvestError as exc:  # a stream whose chain or labels do not hold
                raise common.EntryRefusal(f"a stream of round r0 is not as sealed: {exc}") from exc
            found[result["episode"]] = result
    training = {episode: found[episode]["counts"] for episode in sorted(found) if found[episode]["role"] == "training"}
    selection = [found[episode]["counts"] for episode in sorted(found) if found[episode]["role"] == "selection"]
    coverage = harvest.pool_coverage(training)
    selection_rows = {name: sum(int(counts["rows"].get(name, 0)) for counts in selection)
                      for name in ("head:split", "head:merge")}
    replays = [result["replay"] for result in found.values() if result["replay"] is not None]
    body = {"check": "P2-S3 CR, item S5: coverage of round r0 on the training houses",
            "decision": config["decision"], "code": ctx["state"], "config_sha256": common.file_sha256(CONFIG_PATH),
            "written_utc": common.utc_now(), "front_end": front, "round": "r0", "seed": stage.DEV_SEED,
            "houses": {name: sum(1 for value in role.values() if value == name) for name in ROLES},
            "coverage": coverage, "selection_rows": selection_rows,
            "selection_rows_missing": sorted(name for name, rows in selection_rows.items() if rows == 0),
            "replay": {"jobs": len(replays), "passed": sum(1 for replay_check in replays if replay_check["passed"])},
            "jobs": {"workers": workers, "wall_hours": round(sum(r["wall_seconds"] for r in found.values()) / 3600.0, 1),
                     "peak_rss_mib_max": max(r["peak_rss_mib"] for r in found.values()),
                     "rows": sum(int(r["rows"]) for r in found.values())},
            "per_house": {episode: {"role": found[episode]["role"], **found[episode]["counts"],
                                    "peak_rss_mib": found[episode]["peak_rss_mib"]} for episode in sorted(found)},
            "on_failure": "a head or SPLIT family below the lines, or a head without selection rows, stops the stage for "
                          "a ruling (item S5); nothing is dropped by this entry"}
    passed = coverage["passed"] and not body["selection_rows_missing"]
    body["passed"] = passed
    path = stage.step_path(out, f"p2_03c_s3_coverage_{front}")
    common.write_json(path, body)
    say(f"{front}: coverage passed {coverage['passed']} (failing {coverage['failing']}); selection rows {selection_rows}; "
        f"replay {body['replay']}; peak {body['jobs']['peak_rss_mib_max']} MiB; wrote {path}")
    if args.export:
        target = common.ROOT / "results" / f"p2_03c_s3_coverage_{front}_{ctx['state']['commit'][:7]}.json"
        shutil.copyfile(path, target)
        say(f"exported {target} (sha256 {common.file_sha256(target)})")
    return 0 if passed else 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("inventory", cmd_inventory), ("harvest", cmd_harvest), ("coverage", cmd_coverage)):
        p = sub.add_parser(name)
        p.add_argument("--data-root", default="/root/autodl-tmp")
        p.add_argument("--out", default="/root/autodl-tmp/p2_runs/p2-03b")
        p.add_argument("--frozen-root", help="clean detached worktree of the frozen commit (jobs)")
        p.add_argument("--front-end", choices=stage.FRONT_ENDS, required=True)
        p.add_argument("--workers", type=int, help="cap the derived worker count")
        p.add_argument("--allow-dirty", action="store_true", help="a dry check on a dirty checkout (no export)")
        if name == "harvest":
            p.add_argument("--round", choices=ROUNDS, required=True)
            p.add_argument("--houses", choices=HOUSE_SETS, required=True)
            p.add_argument("--retry-failed", action="store_true")
            p.add_argument("--min-free-gib", type=float, default=20.0)
        if name == "coverage":
            p.add_argument("--export", action="store_true", help="copy the step file to results/")
        p.set_defaults(func=func)
    args = parser.parse_args(argv)
    if args.command == "harvest" and not args.frozen_root:
        parser.error("harvest needs --frozen-root")
    try:
        return int(args.func(args))
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
