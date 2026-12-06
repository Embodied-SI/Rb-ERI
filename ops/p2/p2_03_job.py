#!/usr/bin/env python3
"""P2-03a: one job (a pass, a training or a validation audit) in its own process, on the frozen code of a ``dea8c20``
worktree.  Started by ``p2_03a.py`` as ``python -X utf8 ops/p2/p2_03_job.py --spec <job dir>/job_spec.json``.

Kind ``setup`` prepares one run root before its first pass: ``instance/fit/elu_p_values.json`` with the registered
S0-05 ELU-P values of the instance front end (``lean_arms.elu_p_fitted``) in the frozen file format
``RunContext.fit_values`` reads, and ``train_threads.json`` with 1.  At dea8c20 those values are the S3-03 refit
(ruling 104-1 1b, registered in place on 2026-10-05: initial_log_odds 4.7158, persistence_log_decay_per_tick
1.9468e-05, match_gain 3.5203), so round 0 runs ELU-P with the values S3-03 ran; P2-03a fits nothing (its compute
plan has no calibration pass).

Order of work (every kind):
1. sys.path: the frozen worktree's ``src`` and ``ops/vsmt`` first, this checkout's ``src`` after them
   (``p2_02_job.frozen_paths``); a frozen module loaded from elsewhere fails the receipt.
2. The four BLAS/OpenMP thread variables must be 1 (S3-03 ran its passes, trainings and audits so; commit 5d5da89);
   the worktree must be clean at the registered commit; every read path passes the D-225-P boundary.
3. The cache the job reads must be the one it names: an MS or MS-F episode cache must carry a valid MS seal of that
   variant (``p2_03_admission.verify_ms_seal``); a stripped cache must reproduce the frozen episode seal it names.
4. The S3-03 run context of the frozen manifest (``s3_03_manifest.RunContext``) is built over the job's inputs (the
   MS, MS-F or frozen cache roots), and the command is the frozen one:
   - pass, round 0: ``build_jobs(ctx)["instance/r0/<episode>"].build()`` (ELU-P at the rollout configuration with the
     registered instance fit values, ``--heuristic-labels``), run as a subprocess exactly as the S3-03 pool ran it;
   - pass, round 1: ``build_jobs(ctx)["instance/r1/VSMT-lean/<episode>"].build()`` (the t0 heads of this run); the
     M4 trial passes the released seed-7 heads instead (``ctx.s2_04`` with ``round1_config``, the call that builder
     makes);
   - train: ``build_jobs(ctx)["instance/t0/VSMT-lean"]`` or ``["instance/t1/VSMT-lean/s<seed>"]`` (ruling 99-1 recipe,
     ``--best-so-far --checkpoint --foreach``, one thread); the frozen training receipt keeps the per-epoch loss terms;
   - audit: ``ctx.audit`` with the one registered configuration (index 8, tau_r 0.8; the S3-03 audit chunks hold five
     configurations) and the run's round-1 heads of the seed, its output root moved into the job directory; the
     frozen node audit's ``main()`` runs in this process with ``lean_evaluation.EpisodeTeacher`` replaced by
     observed(recorded(scoped(frozen))) (``p2_03_scope``, ``p2_02_observer``).
5. Outputs: the frozen outputs where the frozen command writes them; under the job directory ``receipt.json``
   (status, argv, timings, peak memory, code states, output digests; a failure keeps its traceback) and, for an
   audit, ``audit/<episode>/VSMT-lean/node_audit.json`` and ``p2_job.json`` (first-paper metrics on the job's scope,
   the per-scope P2 diagnostics, small-only entities, and check M2 when a reference audit is given).

Example audit spec (abridged)::

  {"job_id": "audit/MS/expanded/procthor10k-0.1.2-train-00269/s7", "kind": "audit", "arm": "MS", "scope": "expanded",
   "episode_id": "procthor10k-0.1.2-train-00269", "seed": 7, "cache_kind": "MS", "run_root": "<out>/runs/MS",
   "inputs": {"roots": {...}, "reid": {...}, "episodes": {...}}, "frozen_root": "/root/p2-frozen-dea8c20", ...}
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_02_job as base  # noqa: E402  (frozen_paths, foreign_frozen_modules, load_node_audit, e2_compare, first_paper)

SCHEMA_VERSION = "p2-03a-job-v1"
FRONT = "instance"
ARM = "VSMT-lean"
KINDS = ("setup", "pass", "train", "audit")
RECEIPT_FILE = "receipt.json"
JOB_FILE = "p2_job.json"
AUDIT_FILE = "node_audit.json"


def load_manifest(frozen_root: Path) -> Any:
    import s3_03_manifest as manifest  # the worktree's (frozen_paths put its ops/vsmt first)

    if frozen_root.resolve() not in Path(manifest.__file__).resolve().parents:
        raise RuntimeError(f"s3_03_manifest loaded from {manifest.__file__}, not the frozen worktree")
    return manifest


def context(manifest: Any, spec: dict[str, Any]) -> Any:
    return manifest.RunContext(run_root=Path(spec["run_root"]), inputs=spec["inputs"], python=sys.executable, fronts=(FRONT,))


def frozen_job(manifest: Any, ctx: Any, job_id: str) -> Any:
    jobs = {job.job_id: job for job in manifest.build_jobs(ctx)}
    if job_id not in jobs:
        raise RuntimeError(f"the frozen S3-03 job graph has no job {job_id}")
    return jobs[job_id]


def verify_cache(spec: dict[str, Any], cache_dir: Path) -> dict[str, Any]:
    """Step 3: the episode cache is the one the job names (the frozen reader checks every seal again when it reads)."""

    import p2_common as common
    from identity_revision import p2_03_admission as adm
    from vsmt import lean_frontend_cache as fc

    kind = spec["cache_kind"]
    episode_seal = common.load_json(cache_dir / "episode_seal.json")
    if fc.sealed_mask_source(episode_seal) != fc.MASK_SOURCE_INSTANCE:
        raise common.EntryRefusal(f"{cache_dir} is not an instance cache")
    if kind in adm.VARIANTS:
        seal = common.load_json(cache_dir / adm.MS_SEAL_FILE)
        adm.verify_ms_seal(seal, variant=kind, episode_seal=episode_seal)
        return {"cache_kind": kind, "ms_seal_sha256": seal["payload_sha256"], "episode_seal_sha256": episode_seal["payload_sha256"]}
    if kind == "stripped":
        strip = common.load_json(cache_dir / "p2_strip.json")
        if not strip["episode_seal_sha256"] == strip["frozen_episode_seal_sha256"] == episode_seal["payload_sha256"]:
            raise common.EntryRefusal(f"{cache_dir}: the stripped cache does not carry the frozen episode seal")
        return {"cache_kind": kind, "episode_seal_sha256": episode_seal["payload_sha256"],
                "source_ms_seal_sha256": strip["source_ms_seal_sha256"]}
    if kind == "frozen":
        if (cache_dir / adm.MS_SEAL_FILE).exists():
            raise common.EntryRefusal(f"{cache_dir} carries an MS seal; the frozen arm reads the frozen cache")
        return {"cache_kind": kind, "episode_seal_sha256": episode_seal["payload_sha256"]}
    raise common.EntryRefusal(f"unknown cache kind {kind}")


def run_command(argv: list[str], *, frozen_root: Path, log: Path) -> int:
    """A frozen ops script as a subprocess, as the S3-03 pool ran it (the script itself puts the worktree on its path)."""

    script = Path(argv[1]).resolve()
    if frozen_root.resolve() not in script.parents:
        raise RuntimeError(f"{script} is not a script of the frozen worktree")
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"$ {' '.join(argv)}\n")
        handle.flush()
        process = subprocess.run(argv, stdout=handle, stderr=subprocess.STDOUT, cwd=str(frozen_root), env=dict(os.environ))
    return int(process.returncode)


def digests(paths: list[Path]) -> dict[str, str]:
    import p2_common as common

    return {str(path): common.file_sha256(path) for path in paths if path.is_file()}


# --------------------------------------------------------------------------
# the three kinds
# --------------------------------------------------------------------------

def run_setup(spec: dict[str, Any], manifest: Any, ctx: Any, frozen_root: Path, out: Path) -> dict[str, Any]:
    import p2_common as common

    source = manifest.FRONTS[FRONT]
    values = manifest.arms.elu_p_fitted(manifest.load_json(manifest.S0_05_CONTRACT), source)
    body = {"front": FRONT, "mask_source": source, "values": values, "values_sha256": manifest.canonical_sha256(values),
            "episodes": None, "code_commit": spec["our_commit"],
            "source": "registered S0-05 values (lean_arms.elu_p_fitted), the S3-03 refit of ruling 104-1 1b; P2-03a refits nothing"}
    path = ctx.fit_values_path(FRONT)
    if path.exists():
        if common.load_json(path).get("values") != values:
            raise RuntimeError(f"{path} holds other ELU-P values than the registered ones")
    else:
        common.write_json(path, body)
    threads_path = ctx.run_root / "train_threads.json"
    if threads_path.exists():
        if int(common.load_json(threads_path)["train_threads"]) != 1:
            raise RuntimeError(f"{threads_path} names another thread count than 1")
    else:
        common.write_json(threads_path, {"train_threads": 1, "rule": "S3-03 trained with one thread (train_threads 1); P2-03a keeps it"})
    if ctx.fit_values(FRONT) != values or ctx.train_threads() != 1:
        raise RuntimeError("the frozen run context does not read back the setup")
    return {"values": values, "outputs": digests([path, threads_path])}


def run_pass(spec: dict[str, Any], manifest: Any, ctx: Any, frozen_root: Path, out: Path) -> dict[str, Any]:
    episode, split = spec["episode_id"], spec["split"]
    identity = verify_cache(spec, ctx.cache_root(FRONT, split) / episode)
    if int(spec["round"]) == 0:
        argv, arm, root = frozen_job(manifest, ctx, f"{FRONT}/r0/{episode}").build(), "ELU-P", ctx.pass_root(FRONT, "round0")
    elif spec.get("heads_override"):  # M4: the round-1-shaped pass with the released heads
        root = ctx.pass_root(FRONT, "round1")
        argv = ctx.s2_04(FRONT, split, episode, ARM, manifest.round1_config(ARM), root, heads=Path(spec["heads_override"]))
        arm = ARM
    else:
        argv, arm, root = frozen_job(manifest, ctx, f"{FRONT}/r1/{ARM}/{episode}").build(), ARM, ctx.pass_root(FRONT, "round1")
    started = time.time()
    code = run_command(argv, frozen_root=frozen_root, log=out / "job.log")
    seconds = time.time() - started
    folder = root / episode / arm
    receipt_path = folder / "receipt.json"
    status = json.loads(receipt_path.read_text(encoding="utf-8")).get("status") if receipt_path.is_file() else None
    if code != 0 or status != "succeeded":
        raise RuntimeError(f"the frozen pass exited with {code}, its receipt says {status}")
    return {"argv": argv, "cache": identity, "pass_dir": str(folder), "run_seconds": round(seconds, 1),
            "outputs": digests(sorted(p for p in folder.iterdir() if p.is_file()))}


def run_train(spec: dict[str, Any], manifest: Any, ctx: Any, frozen_root: Path, out: Path) -> dict[str, Any]:
    round_index, seed = int(spec["round"]), int(spec["seed"])
    job_id = f"{FRONT}/t0/{ARM}" if round_index == 0 else f"{FRONT}/t1/{ARM}/s{seed}"
    argv = frozen_job(manifest, ctx, job_id).build()
    if ctx.train_threads() != 1:
        raise RuntimeError(f"train_threads.json says {ctx.train_threads()}; P2-03a trains with one thread, as S3-03")
    started = time.time()
    code = run_command(argv, frozen_root=frozen_root, log=out / "job.log")
    seconds = time.time() - started
    folder = ctx.training_dir(FRONT, round_index, ARM, seed)
    receipt_path = folder / "training_receipt.json"
    if not receipt_path.is_file():
        raise RuntimeError(f"the frozen training exited with {code} without a training receipt")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    heads = ctx.heads_file(FRONT, round_index, ARM, seed)
    result = {"argv": argv, "run_seconds": round(seconds, 1), "training_dir": str(folder), "diverged": receipt.get("diverged"),
              "best_epoch": receipt.get("best_epoch"), "heads": str(heads),
              "outputs": digests([receipt_path, folder / "weights.json", heads])}
    if code == 3 or receipt.get("diverged"):
        result.update({"status": "failed", "error": "diverged (exit 3): a registered stop of the S3-03 recipe; reported, not retried"})
    elif code != 0:
        raise RuntimeError(f"the frozen training exited with {code}")
    return result


def run_audit(spec: dict[str, Any], manifest: Any, ctx: Any, frozen_root: Path, out: Path) -> dict[str, Any]:
    from identity_revision import p2_02_observer as obs
    from identity_revision import p2_03_scope as scope
    from vsmt import lean_assignment as la
    from vsmt import lean_evaluation as ev
    from vsmt import lean_runner as lr

    episode = spec["episode_id"]
    identity = verify_cache(spec, ctx.cache_root(FRONT, "validation") / episode)
    if la.SELECTED_DESCRIPTOR != spec["descriptor"]:
        raise RuntimeError(f"descriptor {spec['descriptor']} is not the frozen {la.SELECTED_DESCRIPTOR}")
    configs = manifest.audit_configs(ARM)
    index = int(spec["config_index"])
    if configs[index] != spec["config"]:
        raise RuntimeError(f"configuration {index} of the frozen grid is {configs[index]}, not the registered {spec['config']}")
    heads = ctx.heads_file(FRONT, 1, ARM, int(spec["seed"]))
    argv = ctx.audit(FRONT, episode, ARM, int(spec["seed"]), [(index, configs[index])], heads=heads)
    position = argv.index("--configs")
    argv[position + 1] = json.dumps([{"config": dict(configs[index]), "output_root": str(out / "audit")}])
    audit_module = base.load_node_audit(frozen_root)
    slot = obs.install_instance_capture(ev)
    observers: list[Any] = []
    recorders: list[scope.RunRecorder] = []

    def attach_observer(teacher: Any) -> Any:
        observer = obs.Observer(variant="frozen", dedup_period=int(spec["dedup_period"]), open_loop=False).bind(teacher)
        observers.append(observer)
        return observer

    def attach_recorder(teacher: Any) -> scope.RunRecorder:
        recorder = scope.RunRecorder()
        recorders.append(recorder)
        return recorder

    frozen_teacher = ev.EpisodeTeacher
    scoped = scope.scoped_teacher_class(frozen_teacher, scope=spec["scope"], runner_module=lr)
    ev.EpisodeTeacher = obs.observed_teacher_class(scope.recorded_teacher_class(scoped, attach_recorder), attach_observer,
                                                   instances=slot)
    started = time.time()
    saved = sys.argv
    sys.argv = [argv[1], *argv[2:]]
    try:
        code = int(audit_module.main())
    finally:
        sys.argv = saved
        ev.EpisodeTeacher = frozen_teacher
    seconds = time.time() - started
    if code != 0:
        raise RuntimeError(f"the frozen node audit exited with {code}")
    if len(observers) != 1 or len(recorders) != 1:
        raise RuntimeError(f"expected one observed teacher, found {len(observers)}")
    if lr.OBSERVABLE_MIN_PIXELS != scope.SCOPES["frozen"]:
        raise RuntimeError("the frozen observable floor was not restored")
    observer, recorder = observers[0], recorders[0]
    audit_path = out / "audit" / episode / ARM / AUDIT_FILE
    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    if payload["final_memory_digest"] != str(observer.final_memory["memory_digest"]):
        raise RuntimeError("the audit's final memory is not the observer's")
    log = list(observer.final_memory["transaction_log"])
    mark = time.time()
    diagnostics = scope.scoped_diagnostics(observer, recorder, log, final_memory=observer.final_memory)
    m2 = base.e2_compare(audit_module, payload, Path(spec["m2_reference"])) if spec.get("m2_reference") else None
    import p2_common as common

    common.write_json(out / JOB_FILE, {
        "schema_version": SCHEMA_VERSION, "scope_schema": scope.SCHEMA_VERSION, "job_id": spec["job_id"], "arm": spec["arm"],
        "scope": spec["scope"], "floor_px": scope.SCOPES[spec["scope"]], "episode_id": episode, "seed": int(spec["seed"]),
        "config_index": index, "config": configs[index], "cache": identity, "heads": str(heads),
        "first_paper": base.first_paper(payload), "diagnostics": diagnostics, "m2": m2})
    return {"argv": argv, "cache": identity, "frames": payload["frames"], "run_seconds": round(seconds, 1),
            "analysis_seconds": round(time.time() - mark, 1), "m2_identical": None if m2 is None else m2["identical"],
            "outputs": {name: common.file_sha256(out / name) for name in (f"audit/{episode}/{ARM}/{AUDIT_FILE}", JOB_FILE)}}


def run_job(spec: dict[str, Any]) -> dict[str, Any]:
    frozen_root = Path(spec["frozen_root"]).resolve()
    base.frozen_paths(frozen_root)
    import p2_common as common  # noqa: E402

    if spec["kind"] not in KINDS:
        raise common.EntryRefusal(f"unknown job kind {spec['kind']}")
    threads = {name: os.environ.get(name) for name in base.THREAD_VARIABLES}
    if any(value != "1" for value in threads.values()):
        raise common.EntryRefusal(f"the job must run one thread per process, as S3-03 did: {threads}")
    head = common.code_state(frozen_root)
    if head["commit"] != spec["frozen_commit"] or head["dirty"]:
        raise common.EntryRefusal(f"the frozen worktree is at {head['commit']} (dirty {head['dirty']}), not clean at {spec['frozen_commit']}")
    common.refuse_paths([*spec["read_paths"], spec.get("m2_reference"), spec["run_root"], spec["out"]], reader="p2_03_job")
    manifest = load_manifest(frozen_root)
    ctx = context(manifest, spec)
    out = Path(spec["out"])
    runner = {"setup": run_setup, "pass": run_pass, "train": run_train, "audit": run_audit}[spec["kind"]]
    result = runner(spec, manifest, ctx, frozen_root, out)
    foreign = base.foreign_frozen_modules(frozen_root)
    if foreign:
        raise RuntimeError(f"frozen modules loaded from outside the worktree: {foreign[:5]}")
    result["frozen_code"] = head
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--spec", required=True)
    args = parser.parse_args(argv)
    spec_path = Path(args.spec)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    receipt: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "job_id": spec["job_id"], "kind": spec["kind"],
                               "spec_file": spec_path.name, "code_commit": spec["our_commit"],
                               "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    started = time.time()
    try:
        receipt.update(run_job(spec))
        receipt.setdefault("status", "succeeded")
    except BaseException as exc:  # noqa: BLE001  (every failure is kept in the receipt)
        receipt.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}", "detail": traceback.format_exc()})
    receipt.update({"wall_seconds": round(time.time() - started, 1), "peak_rss_mib": base.peak_rss_mib(),
                    "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    Path(spec["out"]).mkdir(parents=True, exist_ok=True)
    base.write_receipt(Path(spec["out"]) / RECEIPT_FILE, receipt)
    print(f"[p2-03a job] {spec['job_id']}: {receipt['status']} ({receipt['wall_seconds']} s)"
          + (f" -- {receipt.get('error')}" if receipt["status"] != "succeeded" else ""), flush=True)
    return 0 if receipt["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
