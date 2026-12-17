#!/usr/bin/env python3
"""ST: the stage trace of one SAM 2.1 P2-dev episode (seed 7) in its own process, read with the frozen ``dea8c20`` code.

Exploratory and read-only (user release of 2026-12-16; proposal
``docs/reviews/2026-12-16_p2_sam2_rescue_proposal.md`` Section 4, option ST): not reviewed before it ran, so its
counts support no claim.  Started by ``p2_st.py run`` as
``python -X utf8 ops/p2/p2_st_job.py --spec <job dir>/job_spec.json``.  The method is
``src/identity_revision/p2_st_trace.py``.  Nothing is replayed through the runner.

Order of work:
1. sys.path and the frozen worktree as in ``p2_02f_job`` (clean at the registered commit).
2. The P2-03b ``p2-02i`` observe job of the episode, checked as the P2-dev mode of ``p2_02f_job`` checks it
   (``released_dev_inputs``: receipt and digests, phase, arm, split, episode, seed, one log record per frame, no oracle
   edit; every read path passes the D-225-P boundary and none names the validation set).
3. Every frame in order through the frozen node audit's readers (``p2_02f_job.episode_frames``: the cache episode
   verified, then the sealed frame, its masks, the private record and the instance image).  Every mask digest is
   recomputed against the sealed frame; every mask's label is recomputed from the instance image and must equal the
   history log's.  Then the mask stage, the mask pairs (with the runner's projected descriptors), the record classes
   before the tick, the fragment outcomes, the tick applied, and the record classes after it.
4. Check: the ledger's conflation and fragmentation reports equal the observe job's released analysis.
5. Outputs under the job directory: ``objects.json.gz`` (one row per object-frame), ``pairs.json.gz`` (one row per
   same-frame mask pair that is not apart), ``fragments.json.gz`` (one row per mask), ``trace.json`` (counts and
   checks) and ``receipt.json``.  A failed check fails the job; its outputs are kept.

GR (spec ``"observe_phase": "p2_gr"``, set by ``p2_gr.py trace``): the run read is a grouped run, whose spec carries
that phase and whose audit arguments name the grouped cache; every step and check is the same.  On P2-dev2 the spec
also carries ``"observe_split": "p2_dev2"``, and the frozen arm reads the released job of phase ``p2_03c_2``
(``p2_02f_job.observe_of``).

Base level (spec ``"level": "base"``; see ``p2_st_trace``): part instances are merged into their base, the labels are
recomputed on the merged instances, and the ledger runs on them.  The label and analysis checks of the private level
drop out; ``base_label_differs`` counts the masks whose base-level label is not the base of their private label, and
``base_label_gained`` those that have a label only at the base level.

Example spec::

  {"job_id": "p2_dev/sam2/procthor10k-0.1.2-train-09801/s7/trace", "reading": "p2_dev",
   "episode_id": "procthor10k-0.1.2-train-09801", "seed": 7, "frames": 3299, "variants": ["frozen"],
   "front_end": "sam2",
   "released": {"frozen": "/root/autodl-tmp/p2_runs/p2-03b/jobs/p2_02i/sam2/p2_dev/procthor10k-0.1.2-train-09801/s7/observe"},
   "out": "/root/autodl-tmp/p2-sam2-st/jobs/p2_dev/sam2/procthor10k-0.1.2-train-09801/s7/trace",
   "frozen_root": "/root/p2-frozen-dea8c20", "frozen_commit": "dea8c20f...", "mask_source": "sam2", "dedup_period": 10,
   "our_commit": "<commit>"}

Example row of ``objects.json.gz`` (columns in ``OBJECT_COLUMNS``)::

  [412, "Sofa|3|2", "object", "Sofa", 5120, "pieces", "part_in_whole", 3, 0.93, 0.97, true, 0.99, null, null, null,
   null, ["fragment:0002", "fragment:0005", "fragment:0009"], "bind_primary+bind_second+birth_with_carrier",
   "several", "several", 2]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_02_job  # noqa: E402  (imports nothing from vsmt at module level)
import p2_02f_job as f_job  # noqa: E402

SCHEMA_VERSION = "p2-st-job-v1"
OBJECTS_FILE, PAIRS_FILE, FRAGMENTS_FILE, SUMMARY_FILE = "objects.json.gz", "pairs.json.gz", "fragments.json.gz", "trace.json"
RECEIPT_FILE = p2_02_job.RECEIPT_FILE
OBJECT_COLUMNS = ("tick", "key", "scope", "type", "visible_px", "mask_class", "kind", "n_masks", "best_coverage",
                  "union_coverage", "has_whole", "covered_by_any", "largest_share", "absorber", "absorber_label",
                  "absorber_mask", "masks", "outcomes", "record_before", "record_after", "live_carriers")
PAIR_COLUMNS = ("tick", "small", "large", "relation", "containment", "iou", "ratio", "px_small", "px_large",
                "label_small", "label_large", "class", "only_small", "only_large", "cosine", "entity_small",
                "entity_large")
FRAGMENT_COLUMNS = ("tick", "fragment", "pixels", "label", "atom", "entity", "target_majority", "outcome")
FLOAT_DIGITS = 4


def _round(value: Any) -> Any:
    return round(float(value), FLOAT_DIGITS) if isinstance(value, float) else value


def _normal(value: Any) -> Any:
    return json.loads(json.dumps(value))


def trace_episode(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Steps 1 to 5; returns the receipt body (without status bookkeeping)."""

    common = f_job.prepare_frozen(spec)
    import numpy as np

    from identity_revision import p2_02_errors as errors
    from identity_revision import p2_st_trace as st
    from vsmt import lean_evaluation as ev

    started = time.time()
    inputs = f_job.released_dev_inputs(common, spec)  # the run named by the spec (``p2_02f_job.observe_of``)
    run = inputs["runs"]["frozen"]
    history = run["history"]
    level = str(spec.get("level", "private"))
    if level not in st.LEVELS:
        raise common.EntryRefusal(f"level {level} is not one of {st.LEVELS}")
    private_labels = history["labels"]
    labels = private_labels if level == "private" else {}
    log = sorted(history["transaction_log"], key=lambda r: int(r["tick"]))
    recall = {int(t): v for t, v in (history.get("recall_births") or {}).items()}
    project = f_job.frozen_projection(inputs["descriptor"], inputs["weights"], mask_source=str(spec["mask_source"]))
    ledger = st.StageLedger(labels)
    objects: list[list[Any]] = []
    pairs: list[list[Any]] = []
    fragments: list[list[Any]] = []
    checks = {"frames": 0, "label_mismatch": 0, "fragments_without_label": 0, "mask_digest_mismatch": 0,
              "base_label_differs": 0, "base_label_gained": 0}
    same_label = {"object": 0, "floor": 0, "structural": 0}
    frames = f_job.episode_frames(inputs["cache_dir"], inputs["episode_root"], mask_source=str(spec["mask_source"]),
                                  frames=len(inputs["frame_digests"]))
    for index, frame, masks, record, image in frames:
        digest = str(frame["frame_digest"])
        entry = log[index]
        if str(entry["frame_digest"]) != digest or str(record.get("frame_digest")) != digest:
            raise RuntimeError(f"frame {index} ({digest[:12]}) is not the history log's frame")
        tick = int(entry["tick"])
        checks["frames"] += 1
        ids = [str(row["fragment_id"]) for row in frame["fragments"]]
        stack = np.asarray(masks["masks"], dtype=bool)
        expected = [str(row["mask_sha256"]) for row in frame["fragments"]]
        if list(masks["mask_sha256"]) != expected or stack.shape[0] != len(ids):
            raise RuntimeError(f"frame {index}: the masks file does not match the sealed frame")
        checks["mask_digest_mismatch"] += sum(1 for n in range(len(ids)) if ev.fc.mask_sha256_of(stack[n]) != expected[n])
        kid, keys = st.key_image(image, ev.object_of_label(record))
        if level == "base":
            kid, keys = st.merge_parts(kid, keys)
        on = st.pixels_on_keys(stack, kid, len(keys))
        sizes = stack.reshape(stack.shape[0], -1).sum(axis=1) if len(ids) else np.zeros(0, dtype=np.int64)
        frame_labels: dict[str, str | None] = {}
        for n, fragment_id in enumerate(ids):
            key = errors.evidence_key(digest, fragment_id)
            if key not in private_labels:
                checks["fragments_without_label"] += 1
                frame_labels[fragment_id] = None
                if level == "base":
                    labels[key] = None
                continue
            found_label = errors.fragment_label(st.overlap_shares(on, sizes, keys, n))["key"]
            if level == "private":
                frame_labels[fragment_id] = labels[key]
                checks["label_mismatch"] += int(found_label != labels[key])
            else:
                private = private_labels[key]
                labels[key] = frame_labels[fragment_id] = found_label
                checks["base_label_differs"] += int(found_label != (None if private is None else st.base_of(private)))
                checks["base_label_gained"] += int(private is None and found_label is not None)
        rows = st.frame_objects(masks=stack, fragment_ids=ids, labels=frame_labels, kid=kid, keys=keys, on=on)
        found = st.frame_pairs(frame_digest=digest, fragment_ids=ids, masks=stack, labels=frame_labels,
                               descriptors=project(frame))
        for scope, count in found["same_label_pairs"].items():
            same_label[scope] += int(count)
        before = {row["key"]: ledger.record_class(row["key"]) for row in rows}
        outcomes = ledger.fragment_outcomes(digest, entry["operations"], ids)
        ledger.apply(entry, recall=recall.get(tick))
        for row in rows:
            row.update({"tick": tick, "n_masks": len(row["masks"]), "record_before": before[row["key"]],
                        "record_after": ledger.record_class(row["key"]),
                        "outcomes": st.outcome_code([outcomes[f]["outcome"] for f in row["masks"]]),
                        "live_carriers": len(ledger.live_carriers(row["key"]))})
            objects.append([_round(row.get(name)) for name in OBJECT_COLUMNS])
        for pair in found["pairs"]:
            pair.update({"tick": tick, "entity_small": outcomes[pair["small"]]["entity"],
                         "entity_large": outcomes[pair["large"]]["entity"]})
            pairs.append([_round(pair[name]) for name in PAIR_COLUMNS])
        for n, fragment_id in enumerate(ids):
            item = outcomes[fragment_id]
            fragments.append([tick, fragment_id, int(sizes[n]), frame_labels[fragment_id], item["atom"], item["entity"],
                              item["target_majority"], item["outcome"]])
    if checks["frames"] != len(log):
        raise RuntimeError(f"{checks['frames']} frames read for a history log of {len(log)}")
    differing: list[str] = []
    if level == "private":
        mine = {"conflation": _normal(ledger.ledger.conflation_report()),
                "fragmentation": _normal(ledger.ledger.fragmentation_report(history["totals"]))}
        differing = sorted(name for name in mine if mine[name] != _normal(run["job"]["analysis"][name]))
    checks.update({"analysis_differing": differing, "analysis_reproduced": not differing if level == "private" else None})
    passed = not differing and checks["label_mismatch"] == 0 and checks["mask_digest_mismatch"] == 0
    out = Path(spec["out"])
    common.write_json_gz(out / OBJECTS_FILE, {"columns": list(OBJECT_COLUMNS), "rows": objects})
    common.write_json_gz(out / PAIRS_FILE, {"columns": list(PAIR_COLUMNS), "rows": pairs})
    common.write_json_gz(out / FRAGMENTS_FILE, {"columns": list(FRAGMENT_COLUMNS), "rows": fragments})
    summary = {"schema_version": st.SCHEMA_VERSION, "level": level, "job_id": spec["job_id"], "episode_id": spec["episode_id"],
               "seed": int(spec["seed"]), "frames": checks["frames"], "object_frames": len(objects), "pairs": len(pairs),
               "fragments": len(fragments), "same_label_pairs": same_label, "checks": checks, "checks_passed": passed,
               "released": {"dir": run["dir"], "code_commit": str(run["receipt"]["code_commit"]),
                            "final_memory_digest": run["job"]["first_paper"]["final_memory_digest"]}}
    common.write_json(out / SUMMARY_FILE, summary)
    return {"frames": checks["frames"], "object_frames": len(objects), "pairs": len(pairs), "checks": checks,
            "checks_passed": passed, "scan_seconds": round(time.time() - started, 1),
            "outputs": {name: common.file_sha256(out / name)
                        for name in (OBJECTS_FILE, PAIRS_FILE, FRAGMENTS_FILE, SUMMARY_FILE)}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--spec", required=True)
    args = parser.parse_args(argv)
    spec_path = Path(args.spec)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    receipt = {"schema_version": SCHEMA_VERSION, "job_id": spec["job_id"], "spec_file": spec_path.name,
               "code_commit": spec["our_commit"], "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    started = time.time()
    try:
        receipt.update(trace_episode(spec))
        if receipt["checks_passed"]:
            receipt["status"] = "succeeded"
        else:  # the outputs stay for inspection, the job counts as failed
            receipt.update({"status": "failed", "error": f"a mechanism check failed: {receipt['checks']}"})
    except BaseException as exc:  # noqa: BLE001  (every failure is kept in the receipt)
        receipt.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}", "detail": traceback.format_exc()})
    receipt.update({"wall_seconds": round(time.time() - started, 1), "peak_rss_mib": p2_02_job.peak_rss_mib(),
                    "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    p2_02_job.write_receipt(Path(spec["out"]) / RECEIPT_FILE, receipt)
    print(f"[p2-st job] {spec['job_id']}: {receipt['status']} ({receipt['wall_seconds']} s)"
          + (f" -- {receipt['error']}" if receipt["status"] != "succeeded" else ""), flush=True)
    return 0 if receipt["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
