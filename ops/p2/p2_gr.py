#!/usr/bin/env python3
"""GR (grouping before association): the grouped caches, the frozen memory on them, the stage trace and the report,
on the 58 SAM 2.1 P2-dev houses (memory seed 7), and the first three steps on the 59 P2-dev2 houses (``--set p2_dev2``)
and on the 43 validation houses (``--set validation``).

Registered in ``docs/reviews/2026-12-16_p2_sam2_gr_registration.md`` (user release of 2026-12-16).  Nothing here
trains or tunes; only ``--set validation`` reads the validation set, and nothing reads the test set.  The memory, its heads and its evaluator are the frozen
``dea8c20`` code; the control is the released P2-03b ``p2-02i`` observe job of each house.

Steps, in order; each refuses to start until the one before it is done for the houses it reads:

  cache    one job per house and arm (``p2_gr_cache_job.py``): the grouped cache under ``<out>/cache/<arm>/<episode>``.
  run      one job per house and arm (``p2_03b_job.py``, arm ``observe``, which executes nothing): the frozen memory on
           the grouped cache.  The spec is the released observe job's, with the cache root, the output directory and
           the phase (``p2_gr``) changed and the P2-02i reading hook off.  ``--arm control`` replays the source cache
           of the named houses and must end in the released final memory (mechanism check ``control_reproduced``).
  trace    one job per house and arm (``p2_st_job.py``): ST's mask and record classes of every object-frame, read on
           the grouped run.
  report   the mechanism checks; when they pass, the registered reads, the falsifier and the reading of the rule
           (``p2_gr_report``); the class tallies of the traces.  Writes one export.

P2-dev2 (``--set p2_dev2``; docs/reviews/2026-12-17_p2_sam2_lg_confirmation.md): the same steps on the 59 SAM 2.1
houses of ``p2_lg.house_lists()["p2_dev2"]``, under an output root of their own.  The control is the observe job
P2-03c-2 released for each house (``<p2-03b out>/jobs/p2_03c_2/sam2/p2_dev2/<episode>/s7/observe``).  ``trace --arm
frozen`` traces those released runs, so the confirmation has the frozen classes without an ST run.  The report of
that reading is ``p2_lg.py report-confirm``; ``report`` here stays GR's, on P2-dev.

Validation (``--set validation``; docs/reviews/2026-12-21_p2_sam2_lg_validation.md, registered by the user on
2026-12-21): the 43 SAM 2.1 validation episodes of the S3-03 inputs record, under an output root of their own.

  observe  step 0: one P2-03b observe job per house (``p2_03b.arm_job``: phase ``p2_lgval_observe``, split
           ``validation``, no reading hook, no edit; the s1 candidate mode of every earlier SAM 2.1 observe job, which only
           proposes and so does not act on the memory) under ``<out>/jobs/p2_lgval_observe/sam2/
           validation/<episode>/s<seed>/observe``.  At memory seed 7 each job names the P2-02 frozen job of its house
           (``--p2-02-out``) as reference and must end in its final memory; these observe jobs are the control of
           every later step.  ``--memory-seed`` 19, 31, 43 or 59 (step 8) runs the frozen memory under the S3-03 heads
           of that seed, with no reference (P2-02 released seed 7 only).
  cache, run, trace as above, reading the observe jobs of step 0.  The caches are built from the seed-7 observe jobs
           only; ``run --memory-seed S`` replays the observe job of seed S on those caches (step 8).
  The report is ``p2_lg.py report-validate``.

Output layout under ``--out`` (outside Git)::

  cache/<arm>/<episode>/                       0000.cache.json.gz, 0000.masks.npz, ..., episode_seal.json, receipt.json
  jobs/<arm>/<episode>/s7/cache/               grouping.json.gz, grouping.json, receipt.json
  jobs/<arm>/<episode>/s7/run/                 p2_job.json, history.json.gz, audit/, receipt.json
  jobs/<arm>/<episode>/s7/trace/               objects.json.gz, pairs.json.gz, fragments.json.gz, trace.json, receipt.json
  jobs/<arm>/<episode>/s7/trace_base/          the same at the base level (``--level base``)
  jobs/control/<episode>/s7/run/               the control replay
  jobs/p2_lgval_observe/sam2/validation/<episode>/s<seed>/observe/   step 0 of the validation read
  log_<step>.json                              one per step: code, workers and their basis, job states

Examples (westc; ``--workers`` is the slot granted on the shared host)::

  python -X utf8 ops/p2/p2_gr.py cache --arm O-G --arm R-G --p2-03b-out /root/autodl-tmp/p2_runs/p2-03b \\
      --out /root/autodl-tmp/p2-sam2-gr --frozen-root /root/p2-frozen-dea8c20 --workers 8
  python -X utf8 ops/p2/p2_gr.py run --arm control --episode procthor10k-0.1.2-train-00086 <same roots> --workers 1
  python -X utf8 ops/p2/p2_gr.py run --arm O-G --arm R-G <same roots> --workers 8
  python -X utf8 ops/p2/p2_gr.py trace --arm O-G --arm R-G <same roots> --workers 8
  python -X utf8 ops/p2/p2_gr.py report --p2-03b-out ... --out ... --st-out /root/autodl-tmp/p2-sam2-st \\
      --export /root/autodl-tmp/p2-exports/p2_gr_sam2_<commit>.json

Validation (the trial house is the largest, ``procthor10k-0.1.2-train-00269``)::

  python -X utf8 ops/p2/p2_gr.py observe --set validation --data-root /root/autodl-tmp \\
      --p2-02-out /root/autodl-tmp/p2-02-out --out /root/autodl-tmp/p2-sam2-lgval --frozen-root /root/p2-frozen-dea8c20 \\
      --workers 16 [--episode <house>] [--memory-seed 19]
  python -X utf8 ops/p2/p2_gr.py cache --set validation --arm R-G --arm O-G --arm L-G \\
      --head /root/autodl-tmp/p2-sam2-lg/heads/s7.json --p2-03b-out /root/autodl-tmp/p2_runs/p2-03b \\
      --out /root/autodl-tmp/p2-sam2-lgval --frozen-root /root/p2-frozen-dea8c20 --workers 16
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402
import p2_02_replay as replay  # noqa: E402
import p2_02f  # noqa: E402

SCHEMA_VERSION = "p2-gr-v1"
SEED_ARMS = {"L-G-s19": 19, "L-G-s31": 31, "L-G-s43": 43, "L-G-s59": 59}  # L-G with the head of another seed
ARMS = ("O-G", "R-G", "L-G", "L-G-c", *SEED_ARMS)  # L-G, L-G-c: docs/reviews/2026-12-16_p2_sam2_lg_registration.md
LEARNED_ARMS = ("L-G", "L-G-c", *SEED_ARMS)  # the arms whose cache step reads the pair head (--head)
HEAD_SEED = 7  # the head L-G and L-G-c read
REPORT_ARMS = ("O-G", "R-G")  # the GR report; L-G has its own (ops/p2/p2_lg.py report)
CONTROL = "control"
FROZEN = "frozen"  # trace step only: the released observe runs themselves
#: set -> the phase of its released observe jobs and its usable SAM 2.1 houses
VALIDATION_SET = "validation"  # docs/reviews/2026-12-21_p2_sam2_lg_validation.md
VALIDATION_PHASE = "p2_lgval_observe"  # step 0: the observe jobs that are the control of the validation read
SETS = {"p2_dev": {"phase": p2_02f.DEV_PHASE, "houses": p2_02f.DEV_EPISODES},
        "p2_dev2": {"phase": "p2_03c_2", "houses": 59},
        VALIDATION_SET: {"phase": VALIDATION_PHASE, "houses": 43}}
MEMORY_SEED = 7  # every development read and the validation gate
MEMORY_SEEDS = (7, 19, 31, 43, 59)  # the S3-03 memory seeds; 19 to 59 are step 8 of the validation read
PHASE = "p2_gr"
CACHE_JOB = HERE.parent / "p2_gr_cache_job.py"
RUN_JOB = HERE.parent / "p2_03b_job.py"
TRACE_JOB = HERE.parent / "p2_st_job.py"
STEPS = ("cache", "run", "trace")
LEVELS = ("private", "base")
PART_MARK = "___"


def say(text: str) -> None:
    print(f"[p2-gr {time.strftime('%H:%M:%S')}] {text}", flush=True)


# --------------------------------------------------------------------------
# job lists
# --------------------------------------------------------------------------

def job_dir(out: Path, arm: str, episode: str, seed: int, step: str) -> Path:
    return out / "jobs" / arm / episode / f"s{seed}" / step


def cache_dir(out: Path, arm: str, episode: str) -> Path:
    return out / "cache" / arm / episode


def replay_spec(observe: Mapping[str, Any], *, arm: str, cache_root: Path | None, out: Path, commit: str | None,
                reference: Path | None) -> dict[str, Any]:
    """The released observe job's spec for another cache root and output directory.

    Everything the frozen node audit reads stays as released (episode, geometry, ReID head, heads, configuration,
    descriptor, mask source); the P2-02i reading hook and its side file are off, as they do not act on the memory.
    """

    argv = [str(v) for v in observe["audit_argv"]]
    at = argv.index("--cache-root") + 1
    source_root = argv[at]
    if cache_root is not None:
        argv[at] = str(cache_root)
    at = argv.index("--configs") + 1
    entries = json.loads(argv[at])
    if len(entries) != 1:
        raise common.EntryRefusal(f"the observe job ran {len(entries)} configurations, not one")
    argv[at] = json.dumps([{**entries[0], "output_root": str(out / "audit")}])
    spec = dict(observe)
    spec.update({
        "job_id": f"{PHASE}/{observe['front_end']}/{observe['split']}/{observe['episode_id']}/s{observe['seed']}/{arm}",
        "phase": PHASE, "gr_arm": arm, "variant": "frozen", "reading": False, "side_file": None,
        "reference_job": None if reference is None else str(reference), "audit_argv": argv,
        "read_paths": [argv[argv.index("--cache-root") + 1] if p == source_root else p for p in observe["read_paths"]],
        "out": str(out), "our_commit": commit})
    return spec


def set_of(args: argparse.Namespace) -> str:
    name = str(getattr(args, "set", None) or "p2_dev")
    if name not in SETS:
        raise common.EntryRefusal(f"unknown set {name}; registered: {list(SETS)}")
    return name


def memory_seed_of(args: argparse.Namespace) -> int:
    """``--memory-seed`` (default 7): another seed only on the validation set (step 8 of its registration)."""

    seed = int(getattr(args, "memory_seed", None) or MEMORY_SEED)
    if seed not in MEMORY_SEEDS:
        raise common.EntryRefusal(f"memory seed {seed} is not an S3-03 seed {list(MEMORY_SEEDS)}")
    if seed != MEMORY_SEED and set_of(args) != VALIDATION_SET:
        raise common.EntryRefusal(f"memory seed {seed} is registered for the validation set only")
    return seed


def observe_dir(out: Path, episode: str, seed: int) -> Path:
    """Step 0's observe job of a validation house: the directory ``p2_03b.arm_job`` writes for phase
    ``p2_lgval_observe``, front end ``sam2``, split ``validation`` and arm ``observe``."""

    return out / "jobs" / VALIDATION_PHASE / p2_02f.FRONT_END / VALIDATION_SET / episode / f"s{seed}" / "observe"


def validation_episodes() -> dict[str, int]:
    """The 43 SAM 2.1 validation episodes of the S3-03 inputs record, episode -> frames."""

    import p2_03b as stage_b

    episodes = stage_b.episodes({"protocol": stage_b.load_protocol()}, p2_02f.FRONT_END, VALIDATION_SET)
    if len(episodes) != SETS[VALIDATION_SET]["houses"]:
        raise common.EntryRefusal(f"the validation set has {len(episodes)} SAM 2.1 episodes, "
                                  f"not {SETS[VALIDATION_SET]['houses']}")
    return episodes


def validation_base_jobs(args: argparse.Namespace, commit: str | None, seed: int) -> list[dict[str, Any]]:
    """One job per validation house, naming its observe job of step 0 under ``--out`` at memory seed ``seed``."""

    import p2_03b as stage_b

    frozen = stage_b.load_protocol()["frozen"]
    out = Path(args.out)
    jobs = []
    for episode, frames in sorted(p2_02f.selected(validation_episodes(), args, f"{VALIDATION_SET}/sam2").items()):
        jobs.append({
            "job_id": f"{VALIDATION_SET}/{p2_02f.FRONT_END}/{episode}/s{seed}/base", "reading": VALIDATION_SET,
            "set": VALIDATION_SET, "front_end": p2_02f.FRONT_END, "episode_id": episode, "seed": int(seed),
            "variant": p2_02f.DEV_VARIANTS[0], "variants": list(p2_02f.DEV_VARIANTS), "frames": int(frames),
            "released": {p2_02f.DEV_VARIANTS[0]: str(observe_dir(out, episode, seed))},
            "observe_phase": VALIDATION_PHASE, "observe_split": VALIDATION_SET, "observe_manifest_split": VALIDATION_SET,
            "out": str(out / "jobs" / VALIDATION_SET / p2_02f.FRONT_END / episode / f"s{seed}" / "base"),
            "frozen_root": str(Path(args.frozen_root)) if getattr(args, "frozen_root", None) else None,
            "frozen_commit": frozen["commit"], "mask_source": frozen["front_ends"][p2_02f.FRONT_END]["mask_source"],
            "dedup_period": int(frozen["dedup_period_ticks"]), "our_commit": commit})
    return jobs


def base_jobs(args: argparse.Namespace, commit: str | None, *, memory_seed: int | None = None) -> list[dict[str, Any]]:
    """One job per usable SAM 2.1 episode of the set (``--set``), naming its released observe job.

    P2-dev: ``p2_02f.dev_jobs``, unchanged.  P2-dev2: the houses of ``p2_lg.house_lists()["p2_dev2"]``; each job names
    the phase and split of its released job for ``p2_02f_job.observe_of``.  Validation: ``validation_base_jobs`` at
    ``memory_seed`` (default: ``--memory-seed``, else 7).
    """

    name = set_of(args)
    seed = memory_seed_of(args) if memory_seed is None else int(memory_seed)
    if name == VALIDATION_SET:
        return validation_base_jobs(args, commit, seed)
    if name == "p2_dev":
        return p2_02f.dev_jobs(args, commit)
    import p2_03b as stage_b
    import p2_lg

    lists = p2_lg.house_lists()
    episodes = {episode: lists["frames"][episode] for episode in lists[name]}
    if len(episodes) != SETS[name]["houses"]:
        raise common.EntryRefusal(f"{name} has {len(episodes)} usable SAM 2.1 episodes, not {SETS[name]['houses']}")
    frozen = stage_b.load_protocol()["frozen"]
    seed = stage_b.DEV_SEED
    out = Path(args.out)
    jobs = []
    for episode, frames in sorted(p2_02f.selected(episodes, args, f"{name}/{p2_02f.FRONT_END}").items()):
        observe = (Path(args.p2_03b_out) / "jobs" / SETS[name]["phase"] / p2_02f.FRONT_END / name / episode / f"s{seed}"
                   / p2_02f.DEV_ARM)
        jobs.append({
            "job_id": f"{name}/{p2_02f.FRONT_END}/{episode}/s{seed}/base", "reading": name, "set": name,
            "front_end": p2_02f.FRONT_END, "episode_id": episode, "seed": int(seed), "variant": p2_02f.DEV_VARIANTS[0],
            "variants": list(p2_02f.DEV_VARIANTS), "frames": int(frames), "released": {p2_02f.DEV_VARIANTS[0]: str(observe)},
            "observe_phase": SETS[name]["phase"], "observe_split": name,
            "out": str(out / "jobs" / name / p2_02f.FRONT_END / episode / f"s{seed}" / "base"),
            "frozen_root": str(Path(args.frozen_root)) if getattr(args, "frozen_root", None) else None,
            "frozen_commit": frozen["commit"], "mask_source": frozen["front_ends"][p2_02f.FRONT_END]["mask_source"],
            "dedup_period": int(frozen["dedup_period_ticks"]), "our_commit": commit})
    return jobs


def jobs_of(args: argparse.Namespace, commit: str | None, step: str, arm: str) -> list[dict[str, Any]]:
    """The jobs of one step and arm: one per usable SAM 2.1 episode of the set (those named by --episode when given)."""

    out = Path(args.out)
    name = set_of(args)
    jobs = []
    # the grouped caches are built from the seed-7 observe jobs; a run at another memory seed reads them as they are
    bases = base_jobs(args, commit, memory_seed=MEMORY_SEED) if step == "cache" else base_jobs(args, commit)
    for base in bases:
        episode, seed = base["episode_id"], int(base["seed"])
        target = job_dir(out, arm, episode, seed, step)
        released = Path(base["released"]["frozen"])
        if step == "cache":
            job = {**base, "job_id": f"{name}/sam2/{episode}/s{seed}/cache-{arm}", "gr_arm": arm, "out": str(target),
                   "cache": str(cache_dir(out, arm, episode)), "min_free_gib": float(args.min_free_gib)}
            if arm in LEARNED_ARMS and getattr(args, "head", None):  # the later steps list these jobs only for their state
                job.update(lg_head(args))
        elif step == "run":
            observe = common.load_json(released / "job_spec.json")
            control = arm == CONTROL
            job = replay_spec(observe, arm=arm, cache_root=None if control else out / "cache" / arm, out=target,
                              commit=commit, reference=released / replay.JOB_FILE if control else None)
            job["frames"] = int(base["frames"])
        else:
            level = str(getattr(args, "level", None) or "private")
            trace = "trace" if level == "private" else f"trace_{level}"
            target = job_dir(out, arm, episode, seed, trace)
            job = {**base, "job_id": f"{name}/sam2/{episode}/s{seed}/{trace}-{arm}", "out": str(target), "level": level,
                   "gr_arm": arm}
            if arm != FROZEN:  # a grouped run of this entry point; the frozen arm keeps the released observe job
                job.update({"released": {"frozen": str(job_dir(out, arm, episode, seed, "run"))}, "observe_phase": PHASE})
        jobs.append(job)
    return jobs


def lg_head(args: argparse.Namespace) -> dict[str, str]:
    """The L-G pair head the cache step reads (``--head``), pinned by its sha256."""

    head = getattr(args, "head", None)
    if not head:
        raise common.EntryRefusal("the L-G cache step needs --head (a payload written by p2_lg.py train)")
    path = Path(head).resolve()
    if not path.is_file():
        raise common.EntryRefusal(f"no L-G head at {path}")
    return {"head": str(path), "head_sha256": common.file_sha256(path)}


def head_seed_of(arm: str) -> int:
    return SEED_ARMS.get(arm, HEAD_SEED)


def refuse_other_seed(args: argparse.Namespace, arms: list[str]) -> None:
    """``--head`` is one file: every learned arm of the call must read the seed that file holds."""

    seed = common.load_json(Path(args.head).resolve()).get("seed")
    wrong = [arm for arm in arms if arm in LEARNED_ARMS and head_seed_of(arm) != seed]
    if wrong:
        raise common.EntryRefusal(f"--head holds seed {seed}; {wrong} read seeds {[head_seed_of(a) for a in wrong]}")


def not_done(jobs: list[dict[str, Any]]) -> dict[str, int]:
    states: dict[str, int] = {}
    for job in jobs:
        state = replay.job_state(Path(job["out"]))
        if state != "done":
            states[state] = states.get(state, 0) + 1
    return states


def arms_of(args: argparse.Namespace, *, control: bool = False, frozen: bool = False) -> list[str]:
    known = (*ARMS, *((CONTROL,) if control else ()), *((FROZEN,) if frozen else ()))
    arms = list(dict.fromkeys(args.arm))
    unknown = [arm for arm in arms if arm not in known]
    if unknown:
        raise common.EntryRefusal(f"unknown arms {unknown}; registered: {list(known)}")
    return arms


# --------------------------------------------------------------------------
# cache, run, trace
# --------------------------------------------------------------------------

def run_step(args: argparse.Namespace, step: str, script: Path) -> int:
    protocol = replay.load_protocol()  # P2-02's worker rule and frozen worktree
    state = common.code_state()
    replay.refuse_dirty(state, args)
    arms = arms_of(args, control=step == "run", frozen=step == "trace")
    if CONTROL in arms and not args.episode:
        raise common.EntryRefusal("the control replay needs --episode (the trial houses)")
    memory_seed = memory_seed_of(args)
    if memory_seed != MEMORY_SEED and step != "run":
        raise common.EntryRefusal(f"memory seed {memory_seed}: step 8 runs the memory only; caches and traces are seed 7")
    validation = set_of(args) == VALIDATION_SET
    if validation and CONTROL in arms:
        raise common.EntryRefusal("on the validation set the control is step 0 (observe), not a control replay")
    if step == "cache" and any(arm in LEARNED_ARMS for arm in arms):
        lg_head(args)  # refuses without a readable --head
        refuse_other_seed(args, arms)
    out = Path(args.out)
    frozen_head = replay.preflight(protocol, argparse.Namespace(data_root=args.p2_03b_out, out=args.out,
                                                                frozen_root=args.frozen_root, t2_dest=None))
    jobs: list[dict[str, Any]] = []
    for arm in arms:
        mine = jobs_of(args, state["commit"], step, arm)
        if step == "cache" or arm in (CONTROL, FROZEN) or validation:
            seed = MEMORY_SEED if step == "cache" else memory_seed
            pending = p2_02f.released_states(base_jobs(args, state["commit"], memory_seed=seed))
            if pending:
                raise common.EntryRefusal(f"released observe jobs are not done: { {k: len(v) for k, v in pending.items()} }")
        if step != "cache" and arm not in (CONTROL, FROZEN):
            before = jobs_of(args, state["commit"], STEPS[STEPS.index(step) - 1], arm)
            waiting = not_done(before)
            if waiting:
                raise common.EntryRefusal(f"{arm}: the {STEPS[STEPS.index(step) - 1]} step is not done: {waiting}")
            if step == "run":
                missing = [j["episode_id"] for j in before if not (Path(j["cache"]) / "receipt.json").is_file()]
                if missing:
                    raise common.EntryRefusal(f"{arm}: no grouped cache for {missing[:3]} ({len(missing)} houses)")
        jobs.extend(mine)
    if step == "cache":  # a cache directory left by a job that is not done is set aside, never overwritten
        for job in jobs:
            if replay.job_state(Path(job["out"])) == "done":
                continue
            if replay.job_state(Path(job["out"])) in ("failed", "corrupt") and not args.retry_failed:
                continue
            target = Path(job["cache"])
            for path in (target, target.with_name(target.name + ".partial")):
                if path.exists():
                    say(f"set aside {replay.set_aside(path, 'stale')}")
    sizing = replay.worker_count(common.resources(), per_worker_gib=float(args.per_worker_gib), protocol=protocol,
                                 jobs=len(jobs))
    workers = max(1, min(int(sizing["workers"]), int(args.workers)))
    log: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "step": f"GR {step}", "set": set_of(args), "arms": arms, "code": state,
        "frozen_code": frozen_head,
        "started_utc": common.utc_now(), "episodes_requested": list(args.episode or []), "jobs": len(jobs),
        "frames": sum(int(j["frames"]) for j in jobs), "sizing": sizing, "workers_cap": int(args.workers), "workers": workers,
        "per_worker_basis": "--per-worker-gib; a job holds one frame, the heads and its rows (each receipt records its "
                            "peak RSS); --workers is the slot granted on the shared host",
        "order": "largest episode first, then episode ID; one process per job, one thread per process"}
    replay.JOB_SCRIPT = script  # the P2-02 pool with this step's job script
    pool = replay.run_pool(jobs, workers=workers, retry_failed=args.retry_failed, min_free_gib=args.min_free_gib, out=out)
    states = {j["job_id"]: replay.job_state(Path(j["out"])) for j in jobs}
    failed_checks = p2_02f.check_failures(jobs)
    log.update({"pool": pool, "finished_utc": common.utc_now(), "complete": all(v == "done" for v in states.values()),
                "states": {name: sum(1 for v in states.values() if v == name) for name in sorted(set(states.values()))},
                "check_failures": failed_checks})
    level = f"_{args.level}" if step == "trace" else ""
    other_set = "" if set_of(args) == "p2_dev" else f"_{set_of(args)}"
    other_seed = "" if memory_seed == MEMORY_SEED else f"_s{memory_seed}"
    name = (f"log_{step}{level}_{'_'.join(arms)}{other_set}{other_seed}" + ("_partial" if args.episode else "")
            + ".json")
    common.write_json(out / name, log)
    say(f"{step} complete: {log['complete']} {log['states']}; mechanism-check failures {len(failed_checks)}")
    if failed_checks:
        say("a job failed a mechanism check: stop and report")
        return 3
    return 0 if log["complete"] else 1


def cmd_cache(args: argparse.Namespace) -> int:
    return run_step(args, "cache", CACHE_JOB)


def cmd_run(args: argparse.Namespace) -> int:
    return run_step(args, "run", RUN_JOB)


def cmd_trace(args: argparse.Namespace) -> int:
    return run_step(args, "trace", TRACE_JOB)


def observe_jobs(ctx: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    """Step 0 of the validation read: one P2-03b observe job per house at ``--memory-seed``; at seed 7 each names
    the P2-02 frozen job of its house as reference (``p2_03b.p2_02_reference``)."""

    import p2_03b as stage_b

    if set_of(args) != VALIDATION_SET:
        raise common.EntryRefusal("observe is step 0 of the validation read (--set validation)")
    seed = memory_seed_of(args)
    jobs = []
    for episode, frames in sorted(p2_02f.selected(validation_episodes(), args, f"{VALIDATION_SET}/sam2").items()):
        reference = None
        if seed == MEMORY_SEED:
            reference = stage_b.p2_02_reference(args, ctx["p02"], p2_02f.FRONT_END, VALIDATION_SET, episode, seed)
            if reference is None:
                raise common.EntryRefusal("memory seed 7 needs --p2-02-out (the P2-02 frozen jobs are the reference)")
        job = stage_b.arm_job(ctx, phase=VALIDATION_PHASE, front=p2_02f.FRONT_END, split=VALIDATION_SET,
                              episode=episode, frames=frames, seed=seed, arm="observe", types=[],
                              s1_mode=stage_b.s1_mode_of(ctx, p2_02f.FRONT_END),
                              hc_cell=None, hc_tau=None, initialisation="a", label_rows=False, reading=False,
                              side_file=None, reference=reference)
        if Path(job["out"]) != observe_dir(Path(args.out), episode, seed):
            raise common.EntryRefusal(f"{job['job_id']}: the observe job is not where the later steps read it")
        jobs.append(job)
    return jobs


def cmd_observe(args: argparse.Namespace) -> int:
    """Step 0 (amendment of 2026-12-21): the observe jobs of the validation houses, through the P2-03b pool."""

    import p2_03b as stage_b

    ctx = stage_b.context(args)
    jobs = observe_jobs(ctx, args)
    missing = [job["reference_job"] for job in jobs if job["reference_job"] and not Path(job["reference_job"]).is_file()]
    if missing:
        raise common.EntryRefusal(f"{len(missing)} P2-02 reference jobs are missing, e.g. {missing[:2]}")
    seed = memory_seed_of(args)
    receipt = stage_b.run_jobs(ctx, jobs, step=f"observe_{VALIDATION_SET}_s{seed}" + ("_partial" if args.episode else ""))
    return 0 if receipt["complete"] and not receipt["failed"] else 1


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def class_tally(path: Path) -> dict[str, dict[str, int]]:
    """ST's mask class, record class after the tick and their cross table over the object-frames of one trace job;
    part instances (``___`` in the key) are also counted on their own."""

    table = common.load_json_gz(path)
    at = {name: n for n, name in enumerate(table["columns"])}
    out: dict[str, dict[str, int]] = {"mask_class": {}, "record_after": {}, "mask_by_record": {}, "parts_mask_class": {},
                                      "parts_record_after": {}}
    for row in table["rows"]:
        if row[at["scope"]] != "object":
            continue
        mask, record = str(row[at["mask_class"]]), str(row[at["record_after"]])
        names = [("mask_class", mask), ("record_after", record), ("mask_by_record", f"{mask}/{record}")]
        if PART_MARK in str(row[at["key"]]):
            names += [("parts_mask_class", mask), ("parts_record_after", record)]
        for block, name in names:
            out[block][name] = out[block].get(name, 0) + 1
    return out


def add_tally(total: dict[str, dict[str, int]], part: Mapping[str, Mapping[str, int]]) -> None:
    for block, counts in part.items():
        for name, n in counts.items():
            total.setdefault(block, {})[name] = total.get(block, {}).get(name, 0) + int(n)


def cmd_report(args: argparse.Namespace) -> int:
    from identity_revision import p2_gr_report as report

    state = common.code_state()
    out = Path(args.out)
    base = p2_02f.dev_jobs(args, state["commit"])
    rows: list[dict[str, Any]] = []
    per_house: dict[str, dict[str, Any]] = {}
    pairs: dict[str, int] = {}
    runs_done: dict[str, int] = {}
    resources: dict[str, dict[str, Any]] = {}
    cache_summaries: dict[str, list[dict[str, Any]]] = {}
    cache_counts: dict[str, dict[str, int]] = {}
    for job in base:  # the control: the released observe jobs
        released = Path(job["released"]["frozen"])
        if replay.job_state(released) != "done":
            continue
        runs_done[report.CONTROL] = runs_done.get(report.CONTROL, 0) + 1
        rows.append(report.job_row(common.load_json(released / replay.JOB_FILE), arm=report.CONTROL))
        labels = common.load_json_gz(released / "history.json.gz")["labels"]
        pairs[report.CONTROL] = pairs.get(report.CONTROL, 0) + report.same_object_pairs(labels)
    for arm in REPORT_ARMS:
        for step in ("cache", "run"):
            for job in jobs_of(args, state["commit"], step, arm):
                path = Path(job["out"])
                if replay.job_state(path) != "done":
                    continue
                receipt = common.load_json(path / replay.RECEIPT)
                slot = resources.setdefault(f"{arm} {step}", {"jobs": 0, "job_hours": 0.0, "peak_rss_mib": 0.0})
                slot["jobs"] += 1
                slot["job_hours"] += float(receipt.get("wall_seconds") or 0.0) / 3600.0
                slot["peak_rss_mib"] = max(slot["peak_rss_mib"], float(receipt.get("peak_rss_mib") or 0.0))
                if step == "cache":
                    summary = common.load_json(path / "grouping.json")
                    cache_summaries.setdefault(arm, []).append(summary)
                    for name, n in summary["counts"].items():
                        cache_counts.setdefault(arm, {})[name] = cache_counts.get(arm, {}).get(name, 0) + int(n)
                    continue
                runs_done[arm] = runs_done.get(arm, 0) + 1
                row = report.job_row(common.load_json(path / replay.JOB_FILE), arm=arm)
                rows.append(row)
                labels = common.load_json_gz(path / "history.json.gz")["labels"]
                pairs[arm] = pairs.get(arm, 0) + report.same_object_pairs(labels)
    for row in rows:
        per_house.setdefault(row["episode_id"], {})[row["arm"]] = {"metrics": row["metrics"], "counts": row["counts"]}
    control_runs = []
    for path in sorted((out / "jobs" / CONTROL).glob("*/s*/run")):
        if replay.job_state(path) == "done":
            receipt = common.load_json(path / replay.RECEIPT)
            control_runs.append({"episode_id": path.parts[-3], "final_memory_identical": receipt.get("integrity_identical")})
    identical = None if not control_runs else all(r["final_memory_identical"] is True for r in control_runs)
    checks = report.mechanism_checks(cache_summaries=cache_summaries, control_identical=identical, pairs=pairs,
                                     runs_done=runs_done, houses=len(base) if args.episode else report.HOUSES)
    traces: dict[str, Any] = {}
    for level in LEVELS:  # the user's ruling of 2026-12-16: both truth levels are reported
        name = "trace" if level == "private" else f"trace_{level}"
        at_level = argparse.Namespace(**{**vars(args), "level": level})
        sources = {arm: [Path(j["out"]) for j in jobs_of(at_level, state["commit"], "trace", arm)] for arm in REPORT_ARMS}
        if args.st_out:
            sources[report.CONTROL] = [Path(args.st_out) / "jobs" / "p2_dev" / "sam2" / j["episode_id"] / f"s{j['seed']}" / name
                                       for j in base]
        traces[level] = {}
        for arm, paths in sources.items():
            done = [path for path in paths if replay.job_state(path) == "done"]
            if len(done) != len(paths):
                traces[level][arm] = {"jobs": len(done), "of": len(paths), "tally": None}
                continue
            tally: dict[str, dict[str, int]] = {}
            for path in done:
                add_tally(tally, class_tally(path / "objects.json.gz"))
            traces[level][arm] = {"jobs": len(done), "of": len(paths), "object_frames": sum(tally["mask_class"].values()),
                                  "tally": {block: dict(sorted(counts.items())) for block, counts in tally.items()}}
    export: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "report_schema": report.SCHEMA_VERSION, "code": state,
        "registration": "docs/reviews/2026-12-16_p2_sam2_gr_registration.md", "generated_utc": common.utc_now(),
        "reading": "P2-dev, SAM 2.1, memory seed 7; development houses, the rule's thresholds were chosen on them",
        "episodes_requested": list(args.episode or []), "houses": len(base), "runs_done": runs_done,
        "control_runs": control_runs, "mechanism_checks": checks, "cache_counts": cache_counts, "resources": resources,
        "traces": traces, "per_house": dict(sorted(per_house.items()))}
    if checks["passed"]:
        export["effects"] = report.evaluate(rows)
    else:
        export["effects"] = None
        export["effects_withheld"] = "a mechanism check failed; the registered reads are not evaluated (ruling 88)"
    path = common.write_json(Path(args.export), export)
    failed = [name for name, item in checks["checks"].items() if not item["passed"]]
    say(f"mechanism checks passed: {checks['passed']}" + (f" (failed: {failed})" if failed else ""))
    if export["effects"] is not None:
        f, r = export["effects"]["falsifier"], export["effects"]["rule_reading"]
        say(f"O-G - frozen: IDF1 {f['idf1_gain']:+.4f}, node F1 {f['node_f1_gain']:+.4f}; closes: {f['closes']} {f['reasons']}")
        say(f"R-G - frozen: IDF1 {r['idf1_gain']:+.4f}, node F1 {r['node_f1_gain']:+.4f}; share of the ceiling "
            f"{r['share_of_ceiling']}; reading: {r['reading']}")
    say(f"export {path} sha256 {common.file_sha256(path)}")
    return 0 if checks["passed"] else 3


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for step, func, text in (("cache", cmd_cache, "the grouped caches"), ("run", cmd_run, "the frozen memory on them"),
                             ("trace", cmd_trace, "the stage trace of the grouped runs")):
        p = sub.add_parser(step, help=text)
        p.add_argument("--arm", action="append", required=True,
                       help="O-G, R-G, L-G, L-G-c or L-G-s<seed> (repeatable)"
                            + ("; control replays the source cache" if step == "run" else "")
                            + ("; frozen traces the released observe runs" if step == "trace" else ""))
        if step == "cache":
            p.add_argument("--head", default=None,
                           help="learned arms: the pair head payload of p2_lg.py train (seed 7; the arm's seed for L-G-s<seed>)")
        p.add_argument("--set", choices=tuple(SETS), default="p2_dev", help="the houses read (default: P2-dev)")
        p.add_argument("--p2-03b-out", required=True,
                       help="the P2-03b output root (its jobs/p2_02i/sam2/p2_dev/ or jobs/p2_03c_2/sam2/p2_dev2/)")
        p.add_argument("--out", required=True, help="GR output root (outside Git)")
        p.add_argument("--frozen-root", required=True, help="the clean dea8c20 worktree P2-03b used")
        p.add_argument("--workers", type=int, required=True, help="the cap on the pool (the granted slot)")
        p.add_argument("--per-worker-gib", type=float, default=2.5, help="memory per job for the memory cap")
        p.add_argument("--episode", action="append", help="only this episode (repeatable)")
        p.add_argument("--retry-failed", action="store_true", help="set failed job directories aside and run them again")
        p.add_argument("--min-free-gib", type=float, default=30.0, help="stop starting jobs below this free disk")
        p.add_argument("--allow-dirty", action="store_true")
        if step == "trace":
            p.add_argument("--level", choices=LEVELS, default="private",
                           help="ST's truth level: private instances, or parts merged into their bases")
        p.add_argument("--memory-seed", type=int, default=MEMORY_SEED,
                       help="validation step 8 only: run the memory of another S3-03 seed (19, 31, 43, 59)")
        p.set_defaults(func=func)
    p = sub.add_parser("observe", help="validation step 0: the observe jobs that are the control")
    p.add_argument("--set", choices=(VALIDATION_SET,), required=True)
    p.add_argument("--data-root", required=True, help="root of vsmt_caches/, vsmt_outputs/ and vsmt_private/")
    p.add_argument("--p2-02-out", default=None, help="the P2-02 output root (its jobs/validation/sam2/); seed 7")
    p.add_argument("--out", required=True, help="the validation output root (outside Git)")
    p.add_argument("--frozen-root", required=True, help="the clean dea8c20 worktree")
    p.add_argument("--workers", type=int, required=True, help="the cap on the pool (the granted slot)")
    p.add_argument("--memory-seed", type=int, default=MEMORY_SEED, help="7 (the control) or 19, 31, 43, 59 (step 8)")
    p.add_argument("--episode", action="append", help="only this episode (repeatable; the trial)")
    p.add_argument("--retry-failed", action="store_true", help="set failed job directories aside and run them again")
    p.add_argument("--min-free-gib", type=float, default=30.0, help="stop starting jobs below this free disk")
    p.add_argument("--allow-dirty", action="store_true")
    p.set_defaults(func=cmd_observe)
    p = sub.add_parser("report", help="mechanism checks, registered reads, export")
    p.add_argument("--p2-03b-out", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frozen-root", default=None)
    p.add_argument("--st-out", default=None, help="the ST output root, for the class tallies of the frozen runs")
    p.add_argument("--episode", action="append", help="only these episodes (a partial report)")
    p.add_argument("--min-free-gib", type=float, default=30.0)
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
