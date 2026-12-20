#!/usr/bin/env python3
"""F-RL (learned far-retracted acceptance): the rows, the gate, the closed-loop runs and the report, on SAM 2.1.

Registered in ``docs/reviews/2026-12-20_p2_sam2_frl_registration.md`` (user ruling of 2026-12-20, "Approve as
recommended").  The memory, its heads and its evaluator are the frozen ``dea8c20`` code (arm ``VSMT-lean``, memory
seed 7, the released SAM 2.1 masks).  The gate (``identity_revision.p2_frl_gate``) decides, on F-R's scope (record
retracted and farther than 3.0 m), where F-R's +2.0 is added.  Nothing here reads the validation or test sets.

Steps, in order; each refuses to start until the one before it is done (and each waits for the user's release):

  rows           step 1: a frozen replay of every gate-training house (``p2_lg.house_lists()["train"]``: the ruling
                 104-1 training houses with a SAM 2.1 cache, without P2-dev and P2-dev2; 85 houses, 88,041 frames)
                 with the recording hook; per house the scope rows, sealed in the receipt.
  gate           step 2: the labels of the sealed rows, the fit, the cross-fit and tau, checks G1 to G3.  Writes
                 ``gate/gate.json``; exit 3 when a check fails (no F-RL run starts).
  run --trial    step 3: on the two F-R trial houses, ``control`` (the released memory replayed through this entry
                 point), ``F-RL0`` (the gate hook with a bonus of 0.0) and ``F-RL``.
  report --trial the mechanism checks on the trial houses.  Stops for a report.
  run            step 4: ``F-RL`` on the other 70 houses (the trial's two are kept).
  report         the mechanism checks; when they pass, the reads against frozen and F-R and the registered reading
                 (``p2_frl_report``).  Writes one export.

Step 5 (the confirmation on the 47 selection houses) is released apart after step 4 and has no entry point yet.

Output layout under ``--out`` (outside Git)::

  jobs/p2_frl_rows/sam2/train/<episode>/s7/observe/   step 1: P2-03b observe outputs, frl_rows.json.gz, frl_hook.json
  gate/gate.json, gate/labels.json.gz                 step 2
  jobs/<arm>/<episode>/s7/run/                        steps 3 and 4: P2-03b observe outputs, frl_rows.json.gz,
                                                      frl_hook.json (F-RL0 and F-RL)
  log_<step>.json                                     code, workers and their basis, job states

Examples (westc; ``--workers`` is the slot granted on the shared host)::

  python -X utf8 ops/p2/p2_frl.py rows --data-root /root/autodl-tmp --out /root/autodl-tmp/p2-sam2-frl \\
      --frozen-root /root/p2-frozen-dea8c20 --workers 24
  python -X utf8 ops/p2/p2_frl.py gate --out /root/autodl-tmp/p2-sam2-frl
  python -X utf8 ops/p2/p2_frl.py run --trial --arm control --arm F-RL0 --arm F-RL \\
      --p2-03b-out /root/autodl-tmp/p2_runs/p2-03b --out /root/autodl-tmp/p2-sam2-frl \\
      --frozen-root /root/p2-frozen-dea8c20 --workers 6
  python -X utf8 ops/p2/p2_frl.py report --trial --p2-03b-out ... --fr-out /root/autodl-tmp/p2-sam2-fr --out ... \\
      --export /root/autodl-tmp/p2-exports/p2_frl_trial_<commit>.json
  python -X utf8 ops/p2/p2_frl.py run --arm F-RL <same roots> --workers 24
  python -X utf8 ops/p2/p2_frl.py report <same roots> --export /root/autodl-tmp/p2-exports/p2_frl_<commit>.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402
import p2_02_replay as replay  # noqa: E402
import p2_fr  # noqa: E402
import p2_gr  # noqa: E402

from identity_revision import p2_fr_report as fr_report  # noqa: E402
from identity_revision import p2_frl_gate as gate_module  # noqa: E402
from identity_revision import p2_frl_report as report  # noqa: E402

SCHEMA_VERSION = "p2-frl-v1"
JOB = HERE.parent / "p2_frl_job.py"
REGISTRATION = "docs/reviews/2026-12-20_p2_sam2_frl_registration.md"
CONTROL = "control"
ARMS = (CONTROL, report.NEUTRAL, report.ARM)
PINNED = (CONTROL, report.NEUTRAL)  # must end in the released final memory; trial houses only
PHASE = "p2_frl"
ROWS_PHASE = "p2_frl_rows"
FRONT_END = "sam2"
SEED = 7
TRAINING = {"houses": 85, "frames": 88041}
ROWS_FILE, HOOK_FILE = "frl_rows.json.gz", "frl_hook.json"
GATE_DIR = "gate"


def say(text: str) -> None:
    print(f"[p2-frl {time.strftime('%H:%M:%S')}] {text}", flush=True)


# --------------------------------------------------------------------------
# step 1: rows on the gate-training houses
# --------------------------------------------------------------------------

def training_houses() -> dict[str, Any]:
    """The gate-training houses and their frames; must be the registered 85 houses and 88,041 frames."""

    import p2_lg

    lists = p2_lg.house_lists()
    houses = list(lists["train"])
    frames = {house: int(lists["frames"][house]) for house in houses}
    if set(houses) & set(lists["excluded"]):
        raise common.EntryRefusal("a gate-training house is a P2-dev or P2-dev2 house")
    if len(houses) != TRAINING["houses"] or sum(frames.values()) != TRAINING["frames"]:
        raise common.EntryRefusal(f"the gate-training list has {len(houses)} houses and {sum(frames.values())} frames, "
                                  f"not the registered {TRAINING}")
    return {"houses": houses, "frames": frames, "excluded": list(lists["excluded"])}


def rows_dir(out: Path, episode: str) -> Path:
    """The step-1 job directory of a house (``p2_03b.arm_job``'s layout for phase ``p2_frl_rows``)."""

    return Path(out) / "jobs" / ROWS_PHASE / FRONT_END / "train" / episode / f"s{SEED}" / "observe"


def rows_jobs(args: argparse.Namespace, commit: str | None) -> list[dict[str, Any]]:
    """One frozen observe job per gate-training house (``p2_03b.arm_job``, split ``train``) with the recording hook."""

    import p2_03b as stage_b

    ctx = {"protocol": stage_b.load_protocol(), "p02": replay.load_protocol(), "commit": commit,
           "args": argparse.Namespace(data_root=args.data_root, out=args.out, frozen_root=args.frozen_root)}
    listing = training_houses()
    jobs = []
    for episode in listing["houses"]:
        spec = stage_b.arm_job(ctx, phase=ROWS_PHASE, front=FRONT_END, split="train", episode=episode,
                               frames=listing["frames"][episode], seed=SEED, arm="observe", types=[],
                               s1_mode=stage_b.s1_mode_of(ctx, FRONT_END), hc_cell=None, hc_tau=None, initialisation="a",
                               label_rows=False, reading=False, side_file=None)
        if Path(spec["out"]) != rows_dir(Path(args.out), episode):
            raise common.EntryRefusal(f"unexpected job directory {spec['out']}")
        spec["variant"] = "frozen"  # the P2-02 pool orders jobs by variant; ``p2_03b.arm_job`` names none
        spec["frl"] = {"arm": gate_module.RECORD, "bonus": 0.0, "min_distance_m": gate_module.SCOPE["min_distance_m"],
                       "gate": None, "gate_sha256": None}
        jobs.append(spec)
    return jobs


def run_pool(jobs: list[dict[str, Any]], args: argparse.Namespace, protocol: dict[str, Any], log: dict[str, Any],
             name: str) -> int:
    sizing = replay.worker_count(common.resources(), per_worker_gib=float(args.per_worker_gib), protocol=protocol,
                                 jobs=len(jobs))
    workers = max(1, min(int(sizing["workers"]), int(args.workers)))
    log.update({"started_utc": common.utc_now(), "jobs": len(jobs), "frames": sum(int(j["frames"]) for j in jobs),
                "sizing": sizing, "workers_cap": int(args.workers), "workers": workers,
                "per_worker_basis": "--per-worker-gib; a job holds one frame, the heads and its rows (each receipt "
                                    "records its peak RSS); --workers is the slot granted on the shared host",
                "order": "largest episode first, then episode ID; one process per job, one thread per process"})
    replay.JOB_SCRIPT = JOB
    out = Path(args.out)
    pool = replay.run_pool(jobs, workers=workers, retry_failed=args.retry_failed, min_free_gib=args.min_free_gib, out=out)
    states = {j["job_id"]: replay.job_state(Path(j["out"])) for j in jobs}
    log.update({"pool": pool, "finished_utc": common.utc_now(), "complete": all(v == "done" for v in states.values()),
                "states": {s: sum(1 for v in states.values() if v == s) for s in sorted(set(states.values()))}})
    common.write_json(out / name, log)
    say(f"complete: {log['complete']} {log['states']}")
    if not log["complete"]:
        say("a job did not succeed: stop and report (nothing is re-run without --retry-failed)")
    return 0 if log["complete"] else 1


def cmd_rows(args: argparse.Namespace) -> int:
    protocol = replay.load_protocol()
    state = common.code_state()
    replay.refuse_dirty(state, args)
    frozen_head = replay.preflight(protocol, argparse.Namespace(data_root=args.data_root, out=args.out,
                                                                frozen_root=args.frozen_root, t2_dest=None))
    jobs = rows_jobs(args, state["commit"])
    log = {"schema_version": SCHEMA_VERSION, "step": "F-RL rows", "code": state, "frozen_code": frozen_head,
           "registration": REGISTRATION, "houses": len(jobs)}
    return run_pool(jobs, args, protocol, log, "log_rows.json")


# --------------------------------------------------------------------------
# step 2: labels, fit, checks
# --------------------------------------------------------------------------

def gate_path(out: Path) -> Path:
    return Path(out) / GATE_DIR / "gate.json"


def sealed_rows(path: Path) -> list[dict[str, Any]]:
    """The scope rows of a finished step-1 job, after their bytes are checked against the receipt."""

    receipt = common.load_json(path / replay.RECEIPT)
    if replay.job_state(path) != "done" or common.file_sha256(path / ROWS_FILE) != receipt["outputs"][ROWS_FILE]:
        raise common.EntryRefusal(f"{path} is not a finished job with sealed rows")
    body = common.load_json_gz(path / ROWS_FILE)
    if tuple(body["inputs"]) != gate_module.INPUTS or body["frl_arm"] != gate_module.RECORD:
        raise common.EntryRefusal(f"{path / ROWS_FILE} is not a step-1 rows file")
    return list(body["rows"])


def cmd_gate(args: argparse.Namespace) -> int:
    state = common.code_state()
    replay.refuse_dirty(state, args)
    out = Path(args.out)
    common.refuse_paths([out], reader="p2_frl")
    if gate_path(out).exists():
        raise common.EntryRefusal(f"{gate_path(out)} exists; a gate is fitted once")
    listing = training_houses()
    waiting = [h for h in listing["houses"] if replay.job_state(rows_dir(out, h)) != "done"]
    if waiting:
        raise common.EntryRefusal(f"{len(waiting)} step-1 jobs are not done ({waiting[:3]})")
    seals = {}
    rows_by_house = {}
    for house in listing["houses"]:  # every rows file is checked before any label is read
        rows_by_house[house] = sealed_rows(rows_dir(out, house))
        seals[house] = common.file_sha256(rows_dir(out, house) / ROWS_FILE)
    table, labelled = [], []
    for house in listing["houses"]:
        rows = rows_by_house[house]
        history = common.load_json_gz(rows_dir(out, house) / "history.json.gz")
        for row, label in zip(rows, gate_module.labels(history, rows)):
            table.append({"house": house, "x": row["x"], "positive": label["positive"], "mask_object": label["mask_object"]})
            labelled.append({"house": house, **label})
    payload = gate_module.fit_gate(table)
    payload.update({"code": state, "registration": REGISTRATION, "generated_utc": common.utc_now(),
                    "houses": listing["houses"], "rows_sha256": seals,
                    "classes": {name: sum(1 for item in labelled if item["class"] == name)
                                for name in fr_report.BIND_CLASSES}})
    common.write_json_gz(out / GATE_DIR / "labels.json.gz", {"schema_version": SCHEMA_VERSION, "rows": labelled})
    path = common.write_json(gate_path(out), payload)
    for name, item in payload["checks"].items():
        say(f"{name}: passed {item['passed']} " + str({k: v for k, v in item.items() if k != 'passed'}))
    if payload["passed"]:
        say(f"tau {payload['tau']:.4f}; gate {path} sha256 {common.file_sha256(path)}")
    else:
        say("a gate check failed: no F-RL run starts (stop and report)")
    return 0 if payload["passed"] else 3


def passed_gate(out: Path) -> tuple[Path, str, dict[str, Any]]:
    path = gate_path(out)
    if not path.is_file():
        raise common.EntryRefusal(f"no gate at {path}; run the gate step first")
    payload = common.load_json(path)
    if not payload.get("passed"):
        raise common.EntryRefusal(f"the gate at {path} did not pass its checks")
    return path, common.file_sha256(path), payload


# --------------------------------------------------------------------------
# steps 3 and 4: the closed-loop runs on the 72 event houses
# --------------------------------------------------------------------------

def run_spec(base: dict[str, Any], observe: dict[str, Any], *, arm: str, out: Path, commit: str | None,
             gate: tuple[Path, str] | None) -> dict[str, Any]:
    """The run spec of one house and arm: the released observe spec replayed on its own cache (``p2_gr.replay_spec``).

    ``control`` and ``F-RL0`` name the released job as their reference; ``F-RL0`` and ``F-RL`` carry the gate block.
    """

    episode, seed = base["episode_id"], int(base["seed"])
    released = Path(base["released"]["frozen"])
    spec = p2_gr.replay_spec(observe, arm=arm, cache_root=None, out=p2_gr.job_dir(out, arm, episode, seed, "run"),
                             commit=commit, reference=released / replay.JOB_FILE if arm in PINNED else None)
    spec.pop("gr_arm")
    spec.update({"job_id": f"{PHASE}/{observe['front_end']}/{base['set']}/{episode}/s{seed}/{arm}", "phase": PHASE,
                 "frl_arm": arm, "set": base["set"], "frames": int(base["frames"]), "events": int(base["events"])})
    if arm != CONTROL:
        if gate is None:
            raise common.EntryRefusal(f"{arm} needs the gate")
        spec["frl"] = {"arm": arm, **gate_module.ARMS[arm], "gate": str(gate[0]), "gate_sha256": gate[1]}
    return spec


def jobs_of(houses: list[dict[str, Any]], *, out: Path, commit: str | None, arm: str,
            gate: tuple[Path, str] | None) -> list[dict[str, Any]]:
    return [run_spec(base, common.load_json(Path(base["released"]["frozen"]) / "job_spec.json"), arm=arm, out=out,
                     commit=commit, gate=gate) for base in houses]


def arms_of(args: argparse.Namespace) -> list[str]:
    arms = list(dict.fromkeys(args.arm))
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown:
        raise common.EntryRefusal(f"unknown arms {unknown}; registered: {list(ARMS)}")
    if not args.trial and any(arm in PINNED for arm in arms):
        raise common.EntryRefusal(f"{[a for a in arms if a in PINNED]} run only on the trial houses (--trial)")
    return arms


def cmd_run(args: argparse.Namespace) -> int:
    protocol = replay.load_protocol()
    state = common.code_state()
    replay.refuse_dirty(state, args)
    arms = arms_of(args)
    out = Path(args.out)
    frozen_head = replay.preflight(protocol, argparse.Namespace(data_root=args.p2_03b_out, out=args.out,
                                                                frozen_root=args.frozen_root, t2_dest=None))
    path, sha, _ = passed_gate(out)
    every = p2_fr.event_houses(args, state["commit"])
    if not args.trial:
        trial = p2_fr.selected(every, trial=True)
        waiting = {arm: p2_gr.not_done(jobs_of(trial, out=out, commit=state["commit"], arm=arm, gate=(path, sha)))
                   for arm in ARMS}
        if any(waiting.values()):
            raise common.EntryRefusal(f"the trial is not done: {waiting}")
    houses = p2_fr.selected(every, trial=bool(args.trial))
    jobs = [job for arm in arms for job in jobs_of(houses, out=out, commit=state["commit"], arm=arm, gate=(path, sha))]
    log = {"schema_version": SCHEMA_VERSION, "step": "F-RL run", "trial": bool(args.trial), "arms": arms, "code": state,
           "frozen_code": frozen_head, "registration": REGISTRATION, "gate": str(path), "gate_sha256": sha,
           "settings": {arm: gate_module.ARMS.get(arm) for arm in arms}}
    return run_pool(jobs, args, protocol, log, f"log_run_{'_'.join(arms)}" + ("_trial" if args.trial else "") + ".json")


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def _resources(slot: dict[str, Any], receipt: dict[str, Any], frames: int) -> None:
    slot["jobs"] = slot.get("jobs", 0) + 1
    slot["frames"] = slot.get("frames", 0) + int(frames)
    slot["job_hours"] = slot.get("job_hours", 0.0) + float(receipt.get("wall_seconds") or 0.0) / 3600.0
    slot["peak_rss_mib"] = max(slot.get("peak_rss_mib", 0.0), float(receipt.get("peak_rss_mib") or 0.0))


def cmd_report(args: argparse.Namespace) -> int:
    state = common.code_state()
    out, fr_out = Path(args.out), Path(args.fr_out)
    common.refuse_paths([args.p2_03b_out, args.out, args.fr_out, args.export], reader="p2_frl")
    path, sha, payload = passed_gate(out)
    every = p2_fr.event_houses(args, state["commit"])
    houses = p2_fr.selected(every, trial=bool(args.trial))
    rows: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    per_house: dict[str, dict[str, Any]] = {}
    for base in houses:  # frozen: the released observe jobs
        job = common.load_json(Path(base["released"]["frozen"]) / replay.JOB_FILE)
        row = report.job_row(job, arm=report.CONTROL)
        rows.append(row)
        events.extend(report.event_rows(job, arm=report.CONTROL))
        per_house[base["episode_id"]] = {"set": base["set"], "frames": int(base["frames"]), "events": int(base["events"]),
                                         report.CONTROL: {"metrics": row["metrics"], "counts": row["counts"]}}
    fr_binds: list[dict[str, Any]] = []
    fr_done = []
    for spec in p2_fr.jobs_of(houses, out=fr_out, commit=state["commit"], arm=report.FR):  # F-R: LOG-350's runs, read only
        where = Path(spec["out"])
        if replay.job_state(where) != "done":
            continue
        job = common.load_json(where / replay.JOB_FILE)
        row = report.job_row(job, arm=report.FR)
        rows.append(row)
        events.extend(report.event_rows(job, arm=report.FR))
        fr_done.append(spec["episode_id"])
        binds = fr_report.bind_classes(common.load_json_gz(where / "history.json.gz"),
                                       common.load_json(where / p2_fr.BONUS_FILE)["binds"])
        fr_binds.extend({"episode_id": spec["episode_id"], **bind} for bind in binds)
        per_house[spec["episode_id"]][report.FR] = {"metrics": row["metrics"], "counts": row["counts"]}
    binds_all: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    frl_rows: dict[str, list[dict[str, Any]]] = {}
    resources: dict[str, dict[str, Any]] = {}
    gate = (path, sha)
    for spec in jobs_of(houses, out=out, commit=state["commit"], arm=report.ARM, gate=gate):
        where = Path(spec["out"])
        if replay.job_state(where) != "done":
            continue
        _resources(resources.setdefault(report.ARM, {}), common.load_json(where / replay.RECEIPT), spec["frames"])
        job = common.load_json(where / replay.JOB_FILE)
        row = report.job_row(job, arm=report.ARM)
        rows.append(row)
        events.extend(report.event_rows(job, arm=report.ARM))
        summary = common.load_json(where / HOOK_FILE)
        classified = fr_report.bind_classes(common.load_json_gz(where / "history.json.gz"), summary["binds"])
        binds_all.extend({"episode_id": spec["episode_id"], **bind} for bind in classified)
        summaries.append({name: value for name, value in summary.items() if name != "binds"})
        frl_rows[spec["episode_id"]] = common.load_json_gz(where / ROWS_FILE)["rows"]
        per_house[spec["episode_id"]][report.ARM] = {
            "metrics": row["metrics"], "counts": row["counts"],
            "hook": {name: summary[name] for name in ("scope_rows", "rows_raised", "binds_on_raised_rows",
                                                      "binds_below_birth")}}
    pinned: dict[str, list[dict[str, Any]]] = {arm: [] for arm in PINNED}
    for arm in PINNED:
        for spec in jobs_of(p2_fr.selected(every, trial=True), out=out, commit=state["commit"], arm=arm, gate=gate):
            where = Path(spec["out"])
            if replay.job_state(where) != "done":
                continue
            receipt = common.load_json(where / replay.RECEIPT)
            _resources(resources.setdefault(arm, {}), receipt, spec["frames"])
            run = {"episode_id": spec["episode_id"], "final_memory_identical": receipt.get("integrity_identical")}
            if arm == report.NEUTRAL:
                summary = common.load_json(where / HOOK_FILE)
                run.update({"frames": int(summary["frames"]), "frames_seen": int(summary["frames_seen"]),
                            "rows_raised": int(summary["rows_raised"])})
            pinned[arm].append(run)
    done = {row["episode_id"] for row in rows if row["arm"] == report.ARM}
    fr_complete = sorted(fr_done) == sorted(base["episode_id"] for base in houses)
    checks = report.mechanism_checks(
        houses_registered=[base["episode_id"] for base in houses], events_frozen=sum(int(b["events"]) for b in houses),
        trial=bool(args.trial), control_runs=pinned[CONTROL], neutral_runs=pinned[report.NEUTRAL], summaries=summaries,
        binds=binds_all, events=[e for e in events if e["episode_id"] in done and e["arm"] != report.FR],
        gate_sha256=sha)
    export: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "report_schema": report.SCHEMA_VERSION, "code": state,
        "registration": REGISTRATION, "generated_utc": common.utc_now(), "trial": bool(args.trial),
        "reading": "P2-dev and P2-dev2 houses with a 102-0 event, SAM 2.1, memory seed 7; development houses, F-R's "
                   "scope and bonus were read on them; the gate was fitted on the 85 gate-training houses",
        "gate": {"path": str(path), "sha256": sha, "tau": payload["tau"], "checks": payload["checks"],
                 "cross_fit": {k: v for k, v in payload["cross_fit"].items() if k != "folds"}},
        "houses": len(houses), "events_frozen": sum(int(base["events"]) for base in houses), "runs_done": len(done),
        "fr_runs_found": len(fr_done), "pinned_runs": pinned, "mechanism_checks": checks, "resources": resources,
        "hook": {name: sum(int(s[name]) for s in summaries)
                 for name in ("scope_rows", "rows_raised", "binds_on_raised_rows", "binds_below_birth")},
        "binds": binds_all, "per_house": dict(sorted(per_house.items()))}
    if args.trial and resources.get(report.ARM, {}).get("frames"):
        mine = resources[report.ARM]
        left = sum(int(base["frames"]) for base in every if base["episode_id"] not in done)
        export["predicted_run"] = {"frames_left": left, "job_hours": left * mine["job_hours"] / mine["frames"],
                                   "basis": "the trial's F-RL job-hours per frame"}
    if checks["passed"]:
        used = [r for r in rows if r["episode_id"] in done]
        export["effects"] = report.evaluate(used, [e for e in events if e["episode_id"] in done], binds_all,
                                            trial=bool(args.trial), fr=fr_complete)
        export["effects"]["gate_on_fr_binds"] = report.gate_on_fr_binds(
            [b for b in fr_binds if b["episode_id"] in done], frl_rows)
        if not fr_complete:
            export["effects"]["against_fr_withheld"] = f"F-R runs found for {len(fr_done)} of {len(houses)} houses"
    else:
        export["effects"] = None
        export["effects_withheld"] = "a mechanism check failed; the registered reads are not evaluated (ruling 88)"
    written = common.write_json(Path(args.export), export)
    failed = [name for name, item in checks["checks"].items() if not item["passed"]]
    say(f"mechanism checks passed: {checks['passed']}" + (f" (failed: {failed})" if failed else ""))
    say(f"scope rows {export['hook']['scope_rows']}, raised {export['hook']['rows_raised']}, binds on raised rows "
        f"{export['hook']['binds_on_raised_rows']} ({export['hook']['binds_below_birth']} below the birth logit)")
    if export["effects"] is not None:
        table = export["effects"]["events"]
        say(f"events {table['events']}: kept {table['kept']}, gained {len(table['gained'])}, lost {len(table['lost'])}; "
            f"wrong binds made by the bonus {export['effects']['wrong_binds_made_by_bonus']}")
        found = export["effects"]["reading"]
        if found is not None:
            say(f"node F1 {found['node_f1']['mean']:+.4f}, IDF1 {found['idf1']['mean']:+.4f}; reading: {found['reading']}")
    say(f"export {written} sha256 {common.file_sha256(written)}")
    return 0 if checks["passed"] else 3


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------

def _pool_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--workers", type=int, required=True, help="the cap on the pool (the granted slot)")
    p.add_argument("--per-worker-gib", type=float, default=2.5, help="memory per job for the memory cap")
    p.add_argument("--retry-failed", action="store_true", help="set failed job directories aside and run them again")
    p.add_argument("--min-free-gib", type=float, default=30.0, help="stop starting jobs below this free disk")
    p.add_argument("--allow-dirty", action="store_true")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("rows", help="step 1: scope rows of frozen replays on the gate-training houses")
    p.add_argument("--data-root", required=True, help="the root of the restored S3 inputs (raw, geometry, caches)")
    p.add_argument("--out", required=True, help="F-RL output root (outside Git)")
    p.add_argument("--frozen-root", required=True, help="the clean dea8c20 worktree P2-03b used")
    _pool_options(p)
    p.set_defaults(func=cmd_rows)
    p = sub.add_parser("gate", help="step 2: labels, fit, cross-fit, tau, checks G1 to G3")
    p.add_argument("--out", required=True)
    p.add_argument("--allow-dirty", action="store_true")
    p.set_defaults(func=cmd_gate)
    p = sub.add_parser("run", help="steps 3 and 4: the closed-loop runs")
    p.add_argument("--arm", action="append", required=True, help="F-RL (repeatable); control and F-RL0 only with --trial")
    p.add_argument("--trial", action="store_true", help="only the two trial houses")
    p.add_argument("--p2-03b-out", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frozen-root", required=True)
    _pool_options(p)
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("report", help="mechanism checks, reads, the reading, export")
    p.add_argument("--trial", action="store_true")
    p.add_argument("--p2-03b-out", required=True)
    p.add_argument("--fr-out", required=True, help="the F-R output root of LOG-350 (read only)")
    p.add_argument("--out", required=True)
    p.add_argument("--frozen-root", default=None)
    p.add_argument("--export", required=True)
    p.set_defaults(func=cmd_report)
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
