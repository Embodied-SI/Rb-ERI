#!/usr/bin/env python3
"""Missing-residual replay: one released P2-03b run replayed to keep the metric's own residual set (diagnostic).

Asked for by the user on 2026-12-21 ("Code the replay") after LOG-354: the saved reports keep only the counts of the
missing-residual rate, so which moved objects are counted, and what sits at the old place of those that are not,
is not on disk.  Started by ``ops/p2/p2_mrr_replay.py`` as ``python -X utf8 ops/p2/p2_mrr_replay_job.py --released
<released run dir> --out <job dir> [--cache-from <root> --cache-to <root>]``.

The released run's ``job_spec.json`` is run again through ``p2_03b_job.run_job`` (frozen worktree, one thread, read
boundary, frozen node audit) with ``out``, ``job_id`` and ``our_commit`` changed and, with ``--cache-to``, the cache
root of a rebuilt grouped cache in place of the removed one (in ``audit_argv`` and ``read_paths``).  Two additions,
in this process only:

- ``p2_02_observer.observed_teacher_class`` is wrapped so that the observed teacher and its observer are kept;
- the replay must reproduce the released run: its ``final_memory_digest`` and the counts of its missing-residual
  report must equal those of the released ``p2_job.json``, else the job fails.

Then, from the teacher's last frame with a missing-residual record (the frame the report reads), the metric's own
``residual_keys`` and ``identity_ambiguous_near_old_place``, and for every moved or removed object the present
entities within ``delta_moved_m`` of its old centroid, read on the final memory with the frozen
``lean_teacher.entity_identity``; the metric recomputed on the final memory must equal that frame's record.

Writes, under ``--out``: the run's outputs as ``p2_03b_job`` writes them; ``mrr_detail.json``; ``receipt.json``.
Nothing of the released directories is written.

Example::

  python -X utf8 ops/p2/p2_mrr_replay_job.py \\
      --released /root/autodl-tmp/p2-sam2-lgconf/jobs/L-G/procthor10k-0.1.2-train-00504/s7/run \\
      --out /root/autodl-tmp/p2-sam2-lgval/diag/mrr/jobs/L-G/procthor10k-0.1.2-train-00504 \\
      --cache-from /root/autodl-tmp/p2-sam2-lgconf/cache/L-G --cache-to /root/autodl-tmp/p2-sam2-lgval/diag/mrr/cache/L-G
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_03b_job as runner  # noqa: E402

SCHEMA_VERSION = "p2-mrr-replay-job-v1"
DETAIL_FILE = "mrr_detail.json"
RECEIPT_FILE = "receipt.json"
COUNT_FIELDS = ("residual", "judged", "not_yet_observable")


def replay_spec(spec: Mapping[str, Any], *, out: Path, commit: str, cache_from: str | None,
                cache_to: str | None) -> dict[str, Any]:
    """The released spec with ``out``, ``job_id`` and ``our_commit`` changed, the audit's ``output_root`` moved to
    ``<out>/audit`` (as ``p2_gr.run_spec`` does; the frozen audit refuses an existing one) and, when named, one cache
    root replaced wherever it is a whole argument or read path."""

    if (cache_from is None) != (cache_to is None):
        raise ValueError("--cache-from and --cache-to go together")
    argv = [str(a) for a in spec["audit_argv"]]
    at = argv.index("--configs") + 1
    entries = json.loads(argv[at])
    if len(entries) != 1:
        raise ValueError(f"the released run audited {len(entries)} configurations, not one")
    argv[at] = json.dumps([{**entries[0], "output_root": str(out / "audit")}])
    new = {**spec, "out": str(out), "our_commit": commit, "job_id": f"mrr/{spec['job_id']}", "audit_argv": argv}
    if cache_from is not None:
        if cache_from not in argv or cache_from not in spec["read_paths"]:
            raise ValueError(f"{cache_from} is not the cache root of the released run")
        new["audit_argv"] = [cache_to if a == cache_from else a for a in argv]
        new["read_paths"] = [cache_to if p == cache_from else p for p in spec["read_paths"]]
    return new


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b, strict=True)))


def object_detail(*, key: str, kind: str, old_centroid: Sequence[float], observable: bool,
                  entities: Sequence[Mapping[str, Any]], identity: Callable[[Mapping[str, Any]], Mapping[str, Any]],
                  label_of: Callable[[Mapping[str, Any]], str | None], delta: float,
                  present_states: Sequence[str], residual_keys: Sequence[str]) -> dict[str, Any]:
    """One moved or removed object: whether the metric counts it, and the present entities near its old centroid."""

    near = []
    for entity in entities:
        if entity["state"] not in present_states:
            continue
        distance = _distance(entity["centroid_m"], old_centroid)
        if distance > delta:
            continue
        who = identity(entity)
        labels = [label_of(item) for item in entity["evidence"]]
        near.append({"entity_id": str(entity["entity_id"]), "state": str(entity["state"]),
                     "distance_m": round(distance, 4), "identity_key": who["key"], "share": round(float(who["share"]), 4),
                     "resolvable": bool(who["resolvable"]), "evidence_of_key": sum(1 for k in labels if k == key),
                     "evidence_keyed": sum(1 for k in labels if k is not None), "evidence_total": len(labels)})
    near.sort(key=lambda row: (row["distance_m"], row["entity_id"]))
    return {"key": key, "kind": kind, "judged": bool(observable), "old_centroid_m": [float(v) for v in old_centroid],
            "residual": key in residual_keys, "near": near}


def object_class(detail: Mapping[str, Any]) -> str:
    """``residual`` (counted by the metric); ``near_unattributed`` (a present entity within delta holds evidence of
    the object but does not resolve to it); ``near_clean`` (none holds evidence of it); ``not_judged``."""

    if not detail["judged"]:
        return "not_judged"
    if detail["residual"]:
        return "residual"
    if any(row["evidence_of_key"] > 0 for row in detail["near"]):
        return "near_unattributed"
    return "near_clean"


def run(released: Path, out: Path, cache_from: str | None, cache_to: str | None) -> dict[str, Any]:
    spec = json.loads((released / "job_spec.json").read_text(encoding="utf-8"))
    released_job = json.loads((released / runner.JOB_FILE).read_text(encoding="utf-8"))
    runner.base.frozen_paths(Path(spec["frozen_root"]).resolve())
    import p2_common as common  # noqa: E402

    from identity_revision import p2_02_observer as obs  # after frozen_paths: its vsmt imports come from the worktree
    from vsmt import lean_evaluation as ev
    from vsmt import lean_teacher as lt

    new = replay_spec(spec, out=out, commit=str(common.code_state()["commit"]), cache_from=cache_from, cache_to=cache_to)
    out.mkdir(parents=True, exist_ok=True)
    common.write_json(out / "job_spec.json", new)
    captured: dict[str, Any] = {}
    original = obs.observed_teacher_class

    def capture(cls: Any, attach: Any, **options: Any) -> Any:
        def keep(teacher: Any) -> Any:
            observer = attach(teacher)
            captured.update(teacher=teacher, observer=observer)
            return observer

        return original(cls, keep, **options)

    obs.observed_teacher_class = capture
    try:
        result = runner.run_job(new)
    finally:
        obs.observed_teacher_class = original
    if "teacher" not in captured:
        raise RuntimeError("the run did not reach an observed teacher")
    teacher, memory = captured["teacher"], captured["observer"].final_memory
    digest, wanted = str(memory["memory_digest"]), str(released_job["first_paper"]["final_memory_digest"])
    if digest != wanted:
        raise RuntimeError(f"the replay's final memory {digest[:12]} is not the released run's {wanted[:12]}")
    saved = released_job["first_paper"]["report"]["missing_residual_rate"]
    last = next((f["missing_residual"] for f in reversed(teacher.frames) if f["missing_residual"] is not None), None)
    got = {name: (0 if last is None else int(last[name])) for name in COUNT_FIELDS}
    if got != {name: int(saved[name]) for name in COUNT_FIELDS}:
        raise RuntimeError(f"the replay's missing-residual counts {got} are not the released {saved}")
    delta = float(teacher.policy["delta_moved_m"])
    missing = {key: kind for key, kind in teacher.interventions.items() if kind in ev.MISSING_KINDS}
    residual_keys = [] if last is None else list(last["residual_keys"])
    if last is not None:
        again = lt.missing_residual_rate(memory, evidence_instance=teacher.evidence, delta_moved_m=delta, missing_objects={
            key: {"old_centroid_m": list(teacher.old_place[key]["centroid_m"]),
                  "old_place_observable_since_intervention": key in teacher.old_place_observable_since}
            for key in missing})
        if sorted(again["residual_keys"]) != sorted(residual_keys) or int(again["judged"]) != got["judged"]:
            raise RuntimeError("the metric on the final memory is not the report's last frame")
    evidence = teacher.evidence
    objects = [object_detail(key=key, kind=kind, old_centroid=teacher.old_place[key]["centroid_m"],
                             observable=key in teacher.old_place_observable_since, entities=memory["entities"],
                             identity=lambda e: lt.entity_identity(e, evidence),
                             label_of=lambda i: evidence.get(f"{i['frame_digest']}|{i['fragment_id']}"), delta=delta,
                             present_states=lt.MEMORY_PRESENT_STATES, residual_keys=residual_keys)
               for key, kind in sorted(missing.items()) if key in teacher.old_place]
    detail = {"schema_version": SCHEMA_VERSION, "released_job": str(released), "job_id": new["job_id"],
              "arm": spec.get("gr_arm") or spec["arm"], "episode_id": spec["episode_id"], "final_memory_digest": digest,
              "delta_moved_m": delta, "report": {name: saved[name] for name in ("missing_residual_rate", *COUNT_FIELDS)},
              "residual_keys": sorted(residual_keys),
              "identity_ambiguous_near_old_place": [] if last is None else list(last["identity_ambiguous_near_old_place"]),
              "objects": objects, "classes": {d["key"]: object_class(d) for d in objects}}
    common.write_json(out / DETAIL_FILE, detail)
    result["outputs"] = {**result.get("outputs", {}), DETAIL_FILE: common.file_sha256(out / DETAIL_FILE)}
    result.update(released_job=str(released), final_memory_digest=digest, reproduces_released=True)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--released", required=True, help="the released P2-03b run directory (read only)")
    parser.add_argument("--out", required=True, help="the replay's job directory")
    parser.add_argument("--cache-from", default=None, help="the released run's cache root (removed since)")
    parser.add_argument("--cache-to", default=None, help="the rebuilt cache root that replaces it")
    args = parser.parse_args(argv)
    out = Path(args.out)
    receipt: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "released_job": args.released,
                               "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    started = time.time()
    try:
        receipt.update(run(Path(args.released), out, args.cache_from, args.cache_to))
        receipt["status"] = "succeeded"
    except BaseException as exc:  # noqa: BLE001  (every failure is kept in the receipt)
        receipt.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}", "detail": traceback.format_exc()})
    receipt.update({"wall_seconds": round(time.time() - started, 1), "peak_rss_mib": runner.base.peak_rss_mib(),
                    "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    out.mkdir(parents=True, exist_ok=True)
    runner.base.write_receipt(out / RECEIPT_FILE, receipt)
    print(f"[p2-mrr replay job] {args.released}: {receipt['status']} ({receipt['wall_seconds']} s)"
          + (f" -- {receipt.get('error')}" if receipt["status"] != "succeeded" else ""), flush=True)
    return 0 if receipt["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
