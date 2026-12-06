#!/usr/bin/env python3
"""P2-03a-P (DECISIONS, section P2-03a-P): the pilot of multi-scale admission on P2-dev -- cache, train, audit, report.

Subcommands, in this order; each checks the receipts of the earlier ones and resumes from per-job receipts:

  cache   the MS cache of the 70 pilot episodes through the reviewed P2-03a-2 entry (``p2_03a.py cache --splits
          train --variants MS --episodes <70>``).  The work directories and cache roots are P2-03a's, so a later
          full run keeps them.  -> <out>/steps/cache.json; exit 3 if M1 or M3 fails on a pilot episode
  train   per arm (MS-P on the MS cache, F-P on the frozen cache): setup, round-0 passes, t0, round-1 passes, t1,
          seed 7, over the 40 training and 10 selection episodes, the frozen S3-03 commands (``p2_03p_job.py``)
          -> <out>/steps/train.json; needs the cache step and the registered P2-03a trial (M2, M4) passed
  audit   20 evaluation episodes x {MS-P, F-P, released} x {frozen, expanded} scope, seed 7, configuration 8; the
          node audit reads the train manifest split -> <out>/steps/audit.json
  report  rows, mechanism checks, ΔA1 and ΔA2 with house-bootstrap bounds and the pilot rule
          (``identity_revision.p2_03p_pilot``) -> --export (results/p2_03a_pilot_<commit7>.json); exit 3 if a
          mechanism check fails (the decision is then ``invalid``)

Set aside, never delete: the pool of ``p2_03a`` (``run_jobs``) renames failed or interrupted job outputs
(``.failed-N``, ``.interrupted-N``) and moves pass and training outputs to <out>/set-aside/ outside every read root.
Workers as P2-03a (vCPU - 2, the cgroup memory and the trial's measured peaks); one thread per job process.
Readers refuse any path containing ``/test/`` or ``s3-05-run`` and any path a test-root marker covers; validation
is not read.

Example::

  python -X utf8 ops/p2/p2_03p.py train --frozen-root /root/p2-frozen-dea8c20
  # [p2-03a-P] r0: 100 jobs, workers 14 (...)
"""

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)
import p2_02_replay as replay  # noqa: E402  (job_state)
import p2_03a as stage  # noqa: E402  (Paths, cache tasks and totals, job_base, run_jobs, workers_for, frozen_worktree)

from identity_revision import p2_03_rule as rule  # noqa: E402
from identity_revision import p2_03p_pilot as pilot  # noqa: E402

PROTOCOL_PATH = common.ROOT / "configs" / "p2" / "p2_03p_protocol.json"
MANIFEST_PATH = common.ROOT / "configs" / "vsmt" / "lean_s3_01_manifests.json"
JOB_SCRIPT = HERE.parent / "p2_03p_job.py"
RECEIPT = stage.RECEIPT
GROUPS = ("training", "selection", "evaluation")
#: arm -> the cache its passes and audits read
CACHE_KIND = {"MS-P": "MS", "F-P": "frozen", "released": "frozen"}
DEFAULT_P2_03A_OUT = "/root/autodl-tmp/p2_runs/p2-03a"
DEFAULT_OUT = "/root/autodl-tmp/p2_runs/p2-03a-pilot"


def say(text: str) -> None:
    print(f"[p2-03a-P] {text}", flush=True)


# --------------------------------------------------------------------------
# protocol, houses and paths
# --------------------------------------------------------------------------

def load_protocol() -> dict[str, Any]:
    """The pilot protocol; its house lists must equal item 2's rule over the manifest and the S3-03 rows."""

    protocol = common.load_json(PROTOCOL_PATH)
    if int(protocol["seed"]) != pilot.SEED or tuple(protocol["arms"]) != pilot.ARMS:
        raise common.EntryRefusal("the pilot protocol names other arms or another seed than p2_03p_pilot")
    if protocol["bootstrap"] != stage.REGISTERED["bootstrap"] or protocol["scopes"] != stage.REGISTERED["scopes"]:
        raise common.EntryRefusal("the pilot protocol's bootstrap or scopes differ from the registered ones")
    registered = {"go": {"delta_a2_at_least": pilot.GO_DELTA_A2, "delta_a1_above": pilot.DELTA_A1_ABOVE},
                  "undecided": {"delta_a2_from": pilot.STOP_DELTA_A2, "delta_a2_below": pilot.GO_DELTA_A2,
                                "delta_a1_above": pilot.DELTA_A1_ABOVE}}
    if any(protocol["rule"][key] != value for key, value in registered.items()):
        raise common.EntryRefusal("the pilot rule in the protocol differs from p2_03p_pilot")
    rows = stage.episodes(stage.load_protocol())["train"]
    frames = {r["episode_id"]: r["frames"] for r in rows}
    derived = pilot.house_lists(common.load_json(MANIFEST_PATH)["train"], [r["episode_id"] for r in rows])
    for group in GROUPS:
        listed = protocol["houses"][group]
        if [r["episode_id"] for r in listed] != derived[group]:
            raise common.EntryRefusal(f"the {group} houses of the protocol are not the registered rule's")
        if any(int(r["frames"]) != frames[r["episode_id"]] for r in listed):
            raise common.EntryRefusal(f"the {group} frame counts differ from the S3-03 rows")
    return protocol


def houses(protocol: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """``{"training": [{"episode_id", "frames"}] (40), "selection": (10), "evaluation": (20)}``."""

    return {group: [{"episode_id": str(r["episode_id"]), "frames": int(r["frames"])} for r in protocol["houses"][group]]
            for group in GROUPS}


def trained_rows(rows: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    return rows["training"] + rows["selection"]


class PilotPaths:
    """``cache``: P2-03a's paths (data, frozen worktree, cache work directories, the trial); ``run``: the pilot's."""

    def __init__(self, a_protocol: dict[str, Any], args: argparse.Namespace) -> None:
        def namespace(out: str) -> argparse.Namespace:
            return argparse.Namespace(data_root=args.data_root, out=out, t2_dest=None,
                                      frozen_root=getattr(args, "frozen_root", None))

        self.cache = stage.Paths(a_protocol, namespace(args.p2_03a_out))
        self.run = stage.Paths(a_protocol, namespace(args.out))
        self.out = Path(args.out)
        self.frozen_root = self.cache.frozen_root

    def run_root(self, arm: str) -> Path:
        return self.cache.released_run() if arm == "released" else self.out / "runs" / arm

    def cache_root(self, kind: str) -> Path:
        return self.cache.frozen_cache("train") if kind == "frozen" else self.cache.cache(kind, "train")

    def jobs(self) -> Path:
        return self.out / "jobs"

    def steps(self) -> Path:
        return self.out / "steps"

    def audit_out(self, arm: str, scope: str, episode: str) -> Path:
        return self.out / "audits" / arm / scope / episode / f"s{pilot.SEED}"


def pilot_inputs(paths: PilotPaths, kind: str, rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """The frozen ``RunContext`` inputs: train slot = training and selection episodes, validation slot = evaluation
    episodes; both slots name the train-split roots (the evaluation houses are train-split episodes)."""

    raw, geometry, cache = (str(paths.cache.raw("train")), str(paths.cache.geometry("train")), str(paths.cache_root(kind)))
    return {"roots": {"raw": {"train": raw, "validation": raw}, "geometry": {"train": geometry, "validation": geometry},
                      "cache": {"instance": {"train": cache, "validation": cache}}},
            "reid": {"instance": {"file": str(paths.cache.reid())}},
            "episodes": {"instance": {"train": trained_rows(rows), "validation": list(rows["evaluation"])}},
            "fronts": ["instance"]}


def read_paths(paths: PilotPaths, kind: str, episode: str | None) -> list[str]:
    items = [paths.cache.raw("train"), paths.cache.geometry("train"), paths.cache_root(kind), paths.cache.reid()]
    if episode is not None:
        items += [paths.cache.raw("train") / episode, paths.cache_root(kind) / episode]
    return [str(p) for p in items]


# --------------------------------------------------------------------------
# job specs (the shape of p2_03a's, run by p2_03p_job.py)
# --------------------------------------------------------------------------

def setup_job(base: dict[str, Any], paths: PilotPaths, rows: dict[str, list[dict[str, Any]]], arm: str) -> dict[str, Any]:
    kind = CACHE_KIND[arm]
    return {**base, "job_id": f"{arm}/setup", "kind": "setup", "variant": arm, "cache_kind": kind,
            "run_root": str(paths.run_root(arm)), "inputs": pilot_inputs(paths, kind, rows), "read_paths": [],
            "out": str(paths.jobs() / arm / "setup")}


def pass_job(base: dict[str, Any], paths: PilotPaths, rows: dict[str, list[dict[str, Any]]], arm: str, round_index: int,
             row: dict[str, Any]) -> dict[str, Any]:
    kind, episode = CACHE_KIND[arm], row["episode_id"]
    output = paths.run_root(arm) / "instance" / f"round{round_index}" / episode
    return {**base, "job_id": f"{arm}/r{round_index}/{episode}", "kind": "pass", "variant": arm, "cache_kind": kind,
            "round": round_index, "split": "train", "episode_id": episode, "frames": int(row["frames"]),
            "run_root": str(paths.run_root(arm)), "inputs": pilot_inputs(paths, kind, rows), "heads_override": None,
            "read_paths": read_paths(paths, kind, episode), "out": str(paths.jobs() / arm / f"r{round_index}" / episode),
            "set_aside_with": [{"path": str(output), "into": str(paths.out / "set-aside" / arm / f"round{round_index}")}],
            "pass_arm": "ELU-P" if round_index == 0 else "VSMT-lean"}


def train_job(base: dict[str, Any], paths: PilotPaths, rows: dict[str, list[dict[str, Any]]], arm: str,
              round_index: int) -> dict[str, Any]:
    kind, seed = CACHE_KIND[arm], pilot.SEED
    folder = paths.run_root(arm) / "instance" / "training" / f"round{round_index}" / "VSMT-lean" / f"s{seed}"
    return {**base, "job_id": f"{arm}/t{round_index}/s{seed}", "kind": "train", "variant": arm, "cache_kind": kind,
            "round": round_index, "seed": seed, "run_root": str(paths.run_root(arm)),
            "inputs": pilot_inputs(paths, kind, rows), "read_paths": [str(paths.run_root(arm))],
            "out": str(paths.jobs() / arm / f"t{round_index}" / f"s{seed}"),
            "set_aside_with": [{"path": str(folder), "into": str(paths.out / "set-aside" / arm / "training" / f"round{round_index}")}],
            "frames": 10 ** 9}


def audit_job(base: dict[str, Any], paths: PilotPaths, rows: dict[str, list[dict[str, Any]]], arm: str, scope: str,
              row: dict[str, Any]) -> dict[str, Any]:
    kind, episode, seed = CACHE_KIND[arm], row["episode_id"], pilot.SEED
    return {**base, "job_id": f"audit/{arm}/{scope}/{episode}/s{seed}", "kind": "audit", "arm": arm, "scope": scope,
            "episode_id": episode, "seed": seed, "frames": int(row["frames"]), "cache_kind": kind,
            "run_root": str(paths.run_root(arm)), "inputs": pilot_inputs(paths, kind, rows), "m2_reference": None,
            "manifest_split": "train", "read_paths": read_paths(paths, kind, episode) + [str(paths.run_root(arm))],
            "out": str(paths.audit_out(arm, scope, episode))}


def audit_jobs(base: dict[str, Any], paths: PilotPaths, rows: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    return [audit_job(base, paths, rows, arm, scope, row) for arm in pilot.ARMS for scope in rule.SCOPES
            for row in rows["evaluation"]]


@contextmanager
def pilot_job_script() -> Iterator[None]:
    """``p2_03a.run_jobs`` starts ``p2_03a.JOB_SCRIPT``; the pilot's jobs go through ``p2_03p_job.py`` instead."""

    saved = stage.JOB_SCRIPT
    stage.JOB_SCRIPT = JOB_SCRIPT
    try:
        yield
    finally:
        stage.JOB_SCRIPT = saved


def run_pool(jobs: list[dict[str, Any]], kind: str, a_protocol: dict[str, Any], paths: PilotPaths,
             args: argparse.Namespace) -> dict[str, Any]:
    sizing = stage.workers_for(a_protocol, paths.cache, kind, len(jobs), args.workers)  # the trial's peaks live there
    with pilot_job_script():
        pool = stage.run_jobs(jobs, workers=sizing["workers"], retry_failed=args.retry_failed,
                              min_free_gib=args.min_free_gib, paths=paths.run)
    return {"sizing": sizing, **pool}


# --------------------------------------------------------------------------
# checks shared by the steps and the report
# --------------------------------------------------------------------------

def cache_state(paths: PilotPaths, a_protocol: dict[str, Any], rows: dict[str, list[dict[str, Any]]],
                groups: tuple[str, ...] = GROUPS) -> dict[str, Any]:
    """M1 and M3 of the MS cache over the pilot episodes of ``groups``, from the P2-03a check reports on disk."""

    tasks = [stage.cache_task(paths.cache, "train", r["episode_id"], r["frames"], "", a_protocol, 0.0)
             for group in groups for r in rows[group]]
    return stage.cache_totals(tasks, ["MS"])["MS"]


def trial_passed(paths: PilotPaths) -> bool:
    trial = paths.cache.out / "trial.json"
    return trial.is_file() and common.load_json(trial).get("passed") is True


def job_status(out: Path) -> str | None:
    receipt = out / RECEIPT
    return common.load_json(receipt).get("status") if receipt.is_file() else None


def training_state(paths: PilotPaths, arm: str) -> dict[str, Any]:
    """t0 and t1 of ``arm`` succeeded (a diverged training's receipt says failed) and the round-1 heads exist."""

    seed = pilot.SEED
    status = {f"t{r}": job_status(paths.jobs() / arm / f"t{r}" / f"s{seed}") for r in (0, 1)}
    heads = paths.run_root(arm) / "instance" / "training" / "round1" / "VSMT-lean" / f"s{seed}" / "weights_grouped.json"
    return {"status": status, "heads": str(heads), "heads_exist": heads.is_file(),
            "passed": all(v == "succeeded" for v in status.values()) and heads.is_file()}


def pass_roots_state(paths: PilotPaths, arm: str, rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """The round-0 and round-1 pass roots hold exactly the training and selection episodes (no evaluation house)."""

    expected = {r["episode_id"] for r in trained_rows(rows)}
    evaluation = {r["episode_id"] for r in rows["evaluation"]}
    out: dict[str, Any] = {}
    for round_index in (0, 1):
        root = paths.run_root(arm) / "instance" / f"round{round_index}"
        present = {p.name for p in root.iterdir() if p.is_dir()} if root.is_dir() else set()
        out[f"round{round_index}"] = {"present": len(present), "missing": sorted(expected - present)[:5],
                                      "unexpected": sorted(present - expected)[:5],
                                      "evaluation_houses": sorted(present & evaluation)}
    out["passed"] = all(not v["missing"] and not v["unexpected"] for k, v in out.items() if k.startswith("round"))
    return out


# --------------------------------------------------------------------------
# steps
# --------------------------------------------------------------------------

def common_setup(args: argparse.Namespace, *, frozen: bool = True) -> tuple[dict[str, Any], dict[str, Any], PilotPaths, str,
                                                                            dict[str, list[dict[str, Any]]]]:
    a_protocol = stage.load_protocol()
    protocol = load_protocol()
    paths = PilotPaths(a_protocol, args)
    commit = stage.our_commit(args)
    if frozen:
        stage.frozen_worktree(a_protocol, paths.cache)
    return a_protocol, protocol, paths, commit, houses(protocol)


def cmd_cache(args: argparse.Namespace) -> int:
    a_protocol, _, paths, commit, rows = common_setup(args)
    episodes = [r["episode_id"] for group in GROUPS for r in rows[group]]
    argv = ["cache", "--data-root", args.data_root, "--out", args.p2_03a_out, "--frozen-root", args.frozen_root,
            "--variants", "MS", "--splits", "train", "--episodes", ",".join(episodes), "--device", args.device,
            "--batch-size", str(args.batch_size), "--min-free-gib", str(args.min_free_gib)]
    for flag, value in (("--dinov2-repository", args.dinov2_repository), ("--vits14-checkpoint", args.vits14_checkpoint),
                        ("--vitb14-checkpoint", args.vitb14_checkpoint), ("--workers", args.workers),
                        ("--loader-workers", args.loader_workers)):
        if value is not None:
            argv += [flag, str(value)]
    argv += ["--retry-failed"] if args.retry_failed else []
    argv += ["--allow-dirty"] if args.allow_dirty else []
    say(f"cache: {len(episodes)} pilot episodes through p2_03a.py cache (MS, train split)")
    code = stage.main(argv)
    if code == 2:
        raise common.EntryRefusal("p2_03a.py cache refused (its message is above); nothing was run")
    totals = cache_state(paths, a_protocol, rows)
    receipt = {"step": "P2-03a-P cache", "code_commit": commit, "finished_utc": common.utc_now(), "p2_03a_cache_exit": code,
               "episodes": len(episodes), "mechanism": totals, "passed": bool(totals["complete"])}
    common.write_json(paths.steps() / "cache.json", receipt)
    say(f"MS: {totals['passed']}/{totals['episodes']} pilot episodes pass M1 and M3")
    if totals["failed_episodes"]:
        say("a mechanism check failed: stop and report (ruling 88)")
        return 3
    return 0 if receipt["passed"] else 1


def require_receipt(paths: PilotPaths, name: str) -> dict[str, Any]:
    path = paths.steps() / f"{name}.json"
    if not path.is_file() or common.load_json(path).get("passed") is not True:
        raise common.EntryRefusal(f"pilot step {name} has not passed ({path})")
    return common.load_json(path)


def cmd_train(args: argparse.Namespace) -> int:
    a_protocol, _, paths, commit, rows = common_setup(args)
    require_receipt(paths, "cache")
    if not trial_passed(paths):
        raise common.EntryRefusal(f"the P2-03a trial (M2, M4) has not passed ({paths.cache.out / 'trial.json'})")
    arms = args.arms.split(",") if args.arms else list(pilot.TRAINED_ARMS)
    if set(arms) - set(pilot.TRAINED_ARMS):
        raise common.EntryRefusal(f"arms {arms} are not trained in the pilot")
    base = stage.job_base(a_protocol, paths.cache, commit)
    stages: list[tuple[str, Callable[[str], list[dict[str, Any]]], str]] = [
        ("setup", lambda a: [setup_job(base, paths, rows, a)], "pass"),
        ("r0", lambda a: [pass_job(base, paths, rows, a, 0, r) for r in trained_rows(rows)], "pass"),
        ("t0", lambda a: [train_job(base, paths, rows, a, 0)], "train"),
        ("r1", lambda a: [pass_job(base, paths, rows, a, 1, r) for r in trained_rows(rows)], "pass"),
        ("t1", lambda a: [train_job(base, paths, rows, a, 1)], "train"),
    ]
    pools: dict[str, Any] = {}
    complete = True
    for name, build, kind in stages:
        jobs = [job for arm in arms for job in build(arm)]
        say(f"{name}: {len(jobs)} jobs")
        pools[name] = run_pool(jobs, kind, a_protocol, paths, args)
        if not pools[name]["complete"]:
            complete = False
            say(f"{name} is not complete; later stages wait (see {paths.steps() / 'train.json'})")
            break
    states = {arm: training_state(paths, arm) for arm in arms}
    trained_all = bool(complete and all(s["passed"] for s in states.values()))
    both = set(arms) == set(pilot.TRAINED_ARMS)
    receipt = {"step": "P2-03a-P train", "code_commit": commit, "finished_utc": common.utc_now(), "arms": arms,
               "pools": {k: {**v, "results": v["results"][-50:]} for k, v in pools.items()}, "trainings": states,
               "complete": bool(complete), "passed": bool(trained_all and both)}
    common.write_json(paths.steps() / ("train.json" if both else f"train_{'_'.join(arms)}.json"), receipt)
    return 0 if trained_all else 1


def cmd_audit(args: argparse.Namespace) -> int:
    a_protocol, _, paths, commit, rows = common_setup(args)
    require_receipt(paths, "cache")
    untrained = [arm for arm in pilot.TRAINED_ARMS if not training_state(paths, arm)["passed"]]
    if untrained:
        raise common.EntryRefusal(f"the pilot trainings of {untrained} have not succeeded, or their heads are missing")
    released = paths.cache.released_heads(pilot.SEED)
    if not released.is_file():
        raise common.EntryRefusal(f"released heads missing: {released}")
    base = stage.job_base(a_protocol, paths.cache, commit)
    jobs = audit_jobs(base, paths, rows)
    say(f"audit: {len(jobs)} jobs ({len(pilot.ARMS)} arms x {len(rule.SCOPES)} scopes x {len(rows['evaluation'])} episodes)")
    pool = run_pool(jobs, "audit", a_protocol, paths, args)
    receipt = {"step": "P2-03a-P audit", "code_commit": commit, "finished_utc": common.utc_now(), "jobs": len(jobs),
               **{k: v for k, v in pool.items() if k != "results"},
               "failures": [r for r in pool["results"] if r["status"] != "succeeded"][:50], "passed": bool(pool["complete"])}
    common.write_json(paths.steps() / "audit.json", receipt)
    return 0 if pool["complete"] else 1


def cmd_report(args: argparse.Namespace) -> int:
    a_protocol, protocol, paths, commit, rows = common_setup(args, frozen=False)
    jobs = audit_jobs(stage.job_base(a_protocol, paths.cache, commit), paths, rows)
    missing = [job["job_id"] for job in jobs if replay.job_state(Path(job["out"])) != "done"]
    if missing:
        raise common.EntryRefusal(f"{len(missing)} pilot audits are not done (first: {missing[:3]})")
    payloads = [common.load_json(Path(job["out"]) / "p2_job.json") for job in jobs]
    out_rows = sorted((pilot.pilot_row(p) for p in payloads),
                      key=lambda r: (pilot.ARMS.index(r["arm"]), list(rule.SCOPES).index(r["scope"]), r["episode_id"]))
    consistency = rule.scope_consistency(out_rows)
    cache = cache_state(paths, a_protocol, rows)
    trainings = {arm: training_state(paths, arm) for arm in pilot.TRAINED_ARMS}
    pass_roots = {arm: pass_roots_state(paths, arm, rows) for arm in pilot.TRAINED_ARMS}
    mechanism = {"cache_M1_M3": cache, "trial_passed": trial_passed(paths), "trainings": trainings,
                 "pass_roots": pass_roots, "scope_consistency": consistency}
    valid = bool(cache["complete"] and mechanism["trial_passed"] and all(t["passed"] for t in trainings.values())
                 and all(p["passed"] for p in pass_roots.values()) and consistency["identical"])
    evaluation = pilot.evaluate(out_rows, houses=[r["episode_id"] for r in rows["evaluation"]])
    decision = evaluation["decision"] if valid else "invalid"
    export = {"schema_version": "p2-03p-report-v1", "step": "P2-03a-P report",
              "decision_record": protocol["decision"], "code_commit": commit,
              "frozen_commit": a_protocol["frozen"]["commit"], "created_utc": common.utc_now(),
              "protocol_sha256": common.file_sha256(PROTOCOL_PATH), "houses": {g: [r["episode_id"] for r in rows[g]] for g in GROUPS},
              "mechanism_checks": mechanism, "mechanism_checks_passed": valid, "evaluation": evaluation, "decision": decision,
              "rows": out_rows,
              "status": "implemented and run; a recommendation for the user's ruling, valid only if every mechanism check passed"}
    target = Path(args.export) if args.export else common.ROOT / "results" / f"p2_03a_pilot_{commit[:7]}.json"
    common.write_json(target, export)
    for name in ("delta_a1", "delta_a2"):
        d = evaluation[name]
        say(f"{name}: {d['mean']} (one-sided 95 % bounds {d['lower_bound_one_sided']}, {d['upper_bound_one_sided']}; "
            f"{d['houses']} houses)")
    say(f"decision: {decision} (mechanism checks {'passed' if valid else 'NOT all passed'}); wrote {target}")
    return 0 if valid else 3


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common_args(p: argparse.ArgumentParser, *, frozen: bool = True) -> None:
        p.add_argument("--data-root", default="/root/autodl-tmp")
        p.add_argument("--p2-03a-out", default=DEFAULT_P2_03A_OUT, help="P2-03a's output root (cache work, trial)")
        p.add_argument("--out", default=DEFAULT_OUT, help="the pilot's output root (runs, jobs, audits, steps)")
        if frozen:
            p.add_argument("--frozen-root", required=True, help="clean detached worktree of the frozen commit")
        p.add_argument("--allow-dirty", action="store_true")

    def pool_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--workers", type=int, help="cap the derived worker count")
        p.add_argument("--retry-failed", action="store_true", help="set failed outputs aside (.failed-N) and run them again")
        p.add_argument("--min-free-gib", type=float, default=20.0)

    p = sub.add_parser("cache", help="MS cache of the 70 pilot episodes (P2-03a-2 entry)")
    common_args(p)
    pool_args(p)
    p.add_argument("--dinov2-repository")
    p.add_argument("--vits14-checkpoint")
    p.add_argument("--vitb14-checkpoint")
    p.add_argument("--device", default="cuda")
    p.add_argument("--loader-workers", type=int)
    p.add_argument("--batch-size", type=int, default=64)
    p.set_defaults(func=cmd_cache)
    p = sub.add_parser("train", help="MS-P and F-P heads (setup, r0, t0, r1, t1; seed 7)")
    common_args(p)
    pool_args(p)
    p.add_argument("--arms", help="MS-P,F-P (default both)")
    p.set_defaults(func=cmd_train)
    p = sub.add_parser("audit", help="evaluation audits, three arms x two scopes")
    common_args(p)
    pool_args(p)
    p.set_defaults(func=cmd_audit)
    p = sub.add_parser("report", help="mechanism checks, ΔA1, ΔA2, the pilot rule and the export")
    common_args(p, frozen=False)
    p.add_argument("--export", help="default results/p2_03a_pilot_<commit7>.json")
    p.set_defaults(func=cmd_report)
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
