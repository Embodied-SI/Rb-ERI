#!/usr/bin/env python3
"""GR: the grouped cache of one SAM 2.1 P2-dev episode for one arm (O-G, R-G or L-G), in its own process.

Registered in ``docs/reviews/2026-12-16_p2_sam2_gr_registration.md``.  Started by ``p2_gr.py cache`` as
``python -X utf8 ops/p2/p2_gr_cache_job.py --spec <job dir>/job_spec.json``.  The method is
``src/identity_revision/p2_gr_grouping.py``; the frame, fragment and seal builders are the frozen ``dea8c20`` code.

Order of work:
1. sys.path and the frozen worktree as in ``p2_02f_job`` (clean at the registered commit).
2. The released observe job of the episode (P2-03b ``p2-02i`` on P2-dev; the job named by ``observe_phase`` and
   ``observe_split`` on P2-dev2), checked by ``p2_02f_job.released_dev_inputs``; it names the source cache, the
   public episode and the ReID head.  The source cache is verified by the frozen node audit's
   loader (every frame seal and the episode seal recomputed).
3. Every frame in order: the sealed frame and its masks; the plan of the arm; the grouped frame; the frame and masks
   files written in the frozen builder's encoding under ``<cache>.partial``.
   - R-G reads the frame, its masks and the frozen ReID projection of its descriptors.  It reads no label.
   - L-G (``docs/reviews/2026-12-16_p2_sam2_lg_registration.md``) reads the frame, its masks, the frozen ReID
     projection and the public depth of every frame with two or more masks; the pair head named by ``head``
     (its sha256 pinned as ``head_sha256``) scores every pair (``p2_lg_pairs.frame_pairs``), the masks are
     grouped (``p2_lg_pairs.average_linkage``) and each group goes through O-G's plan (``group_plan``).
     It reads no label.  L-G-c (Section 13) is the same with the grouping threshold
     ``p2_lg_pairs.calibrated_threshold`` of the head's ``pos_weight`` in place of 0.5.  ``L-G-s<seed>``
     (``p2_gr_grouping.SEED_ARMS``) is L-G with the head of that seed; the head's seed is checked against the arm.
   - O-G reads each mask's private label from the observe job's history log (the labels ST recomputed from the
     instance image in all 58 houses).  A frame with a join also reads the public depth, intrinsics and causal pose.
4. Checks (a failed check fails the job; the partial cache and the outputs are kept):
   - ``unchanged_differs``: a frame the plan leaves unchanged must come back equal to the source frame (the writer
     reproduces the frozen builder's frame);
   - ``geometry_differs``: for every join, the largest member rebuilt from its own mask and the join's geometry inputs
     must equal its stored record (the geometry inputs are the frozen builder's);
   - ``frame_digest_differs``: every frame is the history log's frame;
   - the written cache passes the frozen loader's verification as a SAM 2.1 cache.
5. The cache directory is renamed into place with ``episode_seal.json`` and a ``receipt.json`` the frozen loader
   accepts.  Outputs under the job directory: ``grouping.json.gz`` (one row per changed frame: the plan and what each
   new fragment came from), ``grouping.json`` (counts and checks) and ``receipt.json``.

Example spec::

  {"job_id": "p2_dev/sam2/procthor10k-0.1.2-train-00086/s7/cache-R-G", "gr_arm": "R-G", "reading": "p2_dev",
   "episode_id": "procthor10k-0.1.2-train-00086", "seed": 7, "frames": 896, "variant": "frozen", "variants": ["frozen"],
   "front_end": "sam2",
   "released": {"frozen": "/root/autodl-tmp/p2_runs/p2-03b/jobs/p2_02i/sam2/p2_dev/procthor10k-0.1.2-train-00086/s7/observe"},
   "cache": "/root/autodl-tmp/p2-sam2-gr/cache/R-G/procthor10k-0.1.2-train-00086",
   "out": "/root/autodl-tmp/p2-sam2-gr/jobs/R-G/procthor10k-0.1.2-train-00086/s7/cache",
   "frozen_root": "/root/p2-frozen-dea8c20", "frozen_commit": "dea8c20f...", "mask_source": "sam2", "dedup_period": 10,
   "min_free_gib": 30.0, "our_commit": "<commit>"}

Example row of ``grouping.json.gz`` (R-G, one mask removed)::

  {"tick": 386, "fragments_before": 9, "fragments_after": 8,
   "drops": [{"fragment": "fragment:0007", "into": "fragment:0005", "why": "cosine", "containment": 0.9712,
              "ratio": 0.2841, "cosine": 0.8611}],
   "joins": [], "joins_failed": [],
   "fragments": {"fragment:0000": "fragment:0000", "...": "...", "fragment:0007": "fragment:0008"}}
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_02_job  # noqa: E402  (imports nothing from vsmt at module level)
import p2_02f_job as f_job  # noqa: E402

SCHEMA_VERSION = "p2-gr-cache-job-v1"
GROUPING_FILE, SUMMARY_FILE = "grouping.json.gz", "grouping.json"
RECEIPT_FILE = p2_02_job.RECEIPT_FILE
PARTIAL_SUFFIX = ".partial"
FLOAT_DIGITS = 4


def _rounded(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: round(v, FLOAT_DIGITS) if isinstance(v, float) else v for k, v in row.items()}


def group_episode(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Steps 1 to 5; returns the receipt body (without status bookkeeping)."""

    common = f_job.prepare_frozen(spec)
    import numpy as np

    import p2_03_cache as cache03
    from identity_revision import p2_02_errors as errors
    from identity_revision import p2_gr_grouping as gr

    started = time.time()
    arm = str(spec["gr_arm"])
    if arm not in gr.ARMS:
        raise common.EntryRefusal(f"arm {arm} is not one of {gr.ARMS}")
    inputs = f_job.released_dev_inputs(common, spec)
    source, raw = Path(inputs["cache_dir"]), Path(inputs["episode_root"])
    target = Path(spec["cache"])
    f_job.dev_boundary(common, [target, spec["out"]])
    partial = target.with_name(target.name + PARTIAL_SUFFIX)
    if target.exists() or partial.exists():
        raise common.EntryRefusal(f"{target} or its partial directory exists; the driver sets it aside first")
    f = cache03.frozen()
    mask_source = str(spec["mask_source"])
    source_seal, paths = f.s2_04.verify_cache_episode(source, f.assets, mask_source=mask_source)
    digests = list(inputs["frame_digests"])
    if len(paths) != len(digests):
        raise RuntimeError(f"{source} has {len(paths)} frames, the observe run {len(digests)}")
    labels = inputs["runs"]["frozen"]["history"]["labels"] if arm == "O-G" else None
    project = None if arm == "O-G" else f_job.frozen_projection(inputs["descriptor"], inputs["weights"],
                                                                 mask_source=mask_source)
    scorer = None
    threshold = None
    if arm in gr.LEARNED_ARMS:  # the pair head trained by ``p2_lg.py train``, pinned by its digest in the spec
        from identity_revision import p2_lg_head as lg_head
        from identity_revision import p2_lg_pairs as lp

        head_path = Path(spec["head"])
        f_job.dev_boundary(common, [head_path])
        if common.file_sha256(head_path) != spec["head_sha256"]:
            raise common.EntryRefusal(f"{head_path} is not the head the spec pins ({spec['head_sha256'][:12]})")
        payload = common.load_json(head_path)
        head_seed = gr.SEED_ARMS.get(arm, lg_head.SEED)
        if int(payload["seed"]) != head_seed:
            raise common.EntryRefusal(f"{head_path} is the head of seed {payload['seed']}; {arm} reads seed {head_seed}")
        scorer = lg_head.Scorer(payload)
        threshold = (lp.calibrated_threshold(payload["pos_weight"]) if arm == gr.CALIBRATED_ARM
                     else lp.GROUP_MIN_PROBABILITY)
    floor = int(float(spec.get("min_free_gib", 0.0)) * 2 ** 30)
    partial.mkdir(parents=True)
    counts: dict[str, int] = {"frames": 0, "frames_changed": 0, "fragments_before": 0, "fragments_after": 0, "drops": 0,
                              "joins": 0, "joins_failed": 0, "masks_joined": 0, "fragments_without_label": 0}
    if arm in gr.LEARNED_ARMS:
        counts.update({"pairs_scored": 0, "groups": 0, "masks_grouped": 0})
    checks = {"unchanged_differs": 0, "geometry_differs": 0, "geometry_checked": 0, "frame_digest_differs": 0}
    histogram: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    seal_inputs = []
    bytes_written = 0
    for index in range(len(paths)):
        frame, masks = f.cache_frame(source, index)
        digest = str(frame["frame_digest"])
        checks["frame_digest_differs"] += int(digest != digests[index])
        ids = [str(row["fragment_id"]) for row in frame["fragments"]]
        stack = np.asarray(masks, dtype=bool)
        public = None
        if arm == "R-G":
            plan = gr.rule_plan(ids, stack, project(frame)) if len(ids) >= 2 else {"drops": [], "joins": []}
        elif arm in gr.LEARNED_ARMS:
            plan = {"drops": [], "joins": []}
            if len(ids) >= 2:
                public = f.public_frame(raw, index)
                rows_x = lp.frame_pairs(frame["fragments"], stack, public[1], project(frame))
                found = lp.average_linkage(ids, rows_x["pairs"], scorer(rows_x["x"]).tolist(), threshold=threshold)
                counts["pairs_scored"] += len(rows_x["pairs"])
                counts["groups"] += len(found)
                counts["masks_grouped"] += sum(len(g) for g in found)
                plan = gr.group_plan(ids, stack, {f"group:{k}": g for k, g in enumerate(found)}, why="nested_same_group")
        else:
            keys = {fragment_id: errors.evidence_key(digest, fragment_id) for fragment_id in ids}
            counts["fragments_without_label"] += sum(1 for key in keys.values() if key not in labels)
            plan = gr.truth_plan(ids, stack, {fragment_id: labels.get(key) for fragment_id, key in keys.items()})
        geometry: dict[str, Any] = {}
        if plan["joins"]:
            record, depth = public if public is not None else f.public_frame(raw, index)
            if str(record["frame_digest"]) != digest:
                raise RuntimeError(f"frame {index}: the public record is not the cache frame's")
            geometry = {"depth_m": depth, "calibration": record["intrinsics"], "pose": f.pose(raw, record),
                        "geometry_config": f.geometry}
        grouped, out_masks, sources = gr.grouped_frame(frame, stack, plan, descriptor_asset_sha256s=f.assets, **geometry)
        made = [s for s in sources["fragments"].values() if s["kind"] == "joined"]
        changed = bool(plan["drops"]) or bool(made)
        if not changed:
            checks["unchanged_differs"] += int(json.loads(json.dumps(grouped)) != frame)
        by_id = {str(row["fragment_id"]): n for n, row in enumerate(frame["fragments"])}
        for join in made:  # the join's geometry inputs must rebuild a stored fragment exactly
            n = by_id[join["members"][0]]
            stored = frame["fragments"][n]
            rebuilt = f.fc.build_fragment(
                ordinal=n, mask=f.adm.anonymous_mask(stack[n], n),
                descriptors={name: stored[f"descriptor_{name}"] for name in f.fc.DESCRIPTOR_SETS}, **geometry)
            checks["geometry_checked"] += 1
            checks["geometry_differs"] += int(json.loads(json.dumps(rebuilt)) != stored)
        compressed = gzip.compress(json.dumps(grouped).encode("utf-8"), compresslevel=6)  # the frozen builder's encoding
        if floor and shutil.disk_usage(partial).free - len(compressed) < floor:
            raise RuntimeError(f"disk floor: less than {spec['min_free_gib']} GiB free")
        (partial / f"{index:04d}{f.cache_runner.FRAME_FILE_SUFFIX}").write_bytes(compressed)
        bytes_written += len(compressed)
        bytes_written += f.cache_runner.write_masks_file(
            partial / f"{index:04d}{f.cache_runner.MASK_FILE_SUFFIX}", out_masks,
            [row["mask_sha256"] for row in grouped["fragments"]], shape=tuple(stack.shape[1:]))
        seal_inputs.append({"tick": grouped["tick"], "frame_seal": grouped["frame_seal"]})
        for name, value in gr.plan_counts(plan, sources).items():
            counts[name] = counts.get(name, 0) + int(value)
        counts["frames"] += 1
        counts["fragments_before"] += len(ids)
        counts["fragments_after"] += len(grouped["fragments"])
        histogram[str(len(grouped["fragments"]))] = histogram.get(str(len(grouped["fragments"])), 0) + 1
        if changed or sources["joins_failed"]:
            rows.append({"tick": int(frame["tick"]), "fragments_before": len(ids),
                         "fragments_after": len(grouped["fragments"]), "drops": [_rounded(d) for d in plan["drops"]],
                         "joins": [{**s, "fragment": new} for new, s in sources["fragments"].items() if s["kind"] == "joined"],
                         "joins_failed": sources["joins_failed"],
                         "fragments": {s["source"]: new for new, s in sources["fragments"].items() if s["kind"] == "kept"}})
    sealed = f.fc.seal_episode(seal_inputs, frontend_config_sha256=f.fc.D223_FRONTEND_CONFIG_SHA256,
                               mask_source=mask_source)
    (partial / "episode_seal.json").write_text(json.dumps(sealed, indent=1))
    common.write_json(partial / "receipt.json", {
        "stage": "GR grouped cache", "status": "succeeded", "gr_arm": arm, "episode_id": spec["episode_id"],
        "mask_source": mask_source, "code_commit": spec["our_commit"], "frames": counts["frames"],
        "fragments": counts["fragments_after"], "fragments_per_frame_histogram": dict(sorted(histogram.items(), key=lambda i: int(i[0]))),
        "source_cache": str(source), "source_episode_seal_sha256": source_seal["payload_sha256"],
        "episode_seal_sha256": sealed["payload_sha256"]})
    f.s2_04.verify_cache_episode(partial, f.assets, mask_source=mask_source)
    passed = (checks["unchanged_differs"] == 0 and checks["geometry_differs"] == 0
              and checks["frame_digest_differs"] == 0)
    foreign = p2_02_job.foreign_frozen_modules(Path(spec["frozen_root"]).resolve())
    if foreign:
        raise RuntimeError(f"frozen modules loaded from outside the worktree: {foreign[:5]}")
    out = Path(spec["out"])
    common.write_json_gz(out / GROUPING_FILE, {"schema_version": gr.SCHEMA_VERSION, "gr_arm": arm, "rows": rows})
    summary = {"schema_version": gr.SCHEMA_VERSION, "gr_arm": arm, "job_id": spec["job_id"], "episode_id": spec["episode_id"],
               "seed": int(spec["seed"]), "counts": counts, "checks": checks, "checks_passed": passed,
               "rule": {"nested_min_containment": gr.NESTED_MIN_CONTAINMENT, "min_ratio": gr.RULE_MIN_RATIO,
                        "min_cosine": gr.RULE_MIN_COSINE} if arm == "R-G" else None,
               "head": {"path": spec["head"], "sha256": spec["head_sha256"], "seed": int(payload["seed"]),
                        "group_min_probability": threshold, "pos_weight": payload["pos_weight"]}
               if arm in gr.LEARNED_ARMS else None,
               "source_cache": str(source), "source_episode_seal_sha256": source_seal["payload_sha256"],
               "episode_seal_sha256": sealed["payload_sha256"],
               "identical_to_source": sealed["payload_sha256"] == source_seal["payload_sha256"],
               "cache": str(target), "cache_bytes": bytes_written,
               "released": {"dir": inputs["runs"]["frozen"]["dir"],
                            "code_commit": str(inputs["runs"]["frozen"]["receipt"]["code_commit"])}}
    common.write_json(out / SUMMARY_FILE, summary)
    if passed:
        os.replace(partial, target)
    return {"gr_arm": arm, "frames": counts["frames"], "counts": counts, "checks": checks, "checks_passed": passed,
            "episode_seal_sha256": sealed["payload_sha256"], "cache": str(target if passed else partial),
            "cache_bytes": bytes_written, "build_seconds": round(time.time() - started, 1),
            "outputs": {name: common.file_sha256(out / name) for name in (GROUPING_FILE, SUMMARY_FILE)}}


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
        receipt.update(group_episode(spec))
        if receipt["checks_passed"]:
            receipt["status"] = "succeeded"
        else:  # the partial cache and the outputs stay for inspection, the job counts as failed
            receipt.update({"status": "failed", "error": f"a mechanism check failed: {receipt['checks']}"})
    except BaseException as exc:  # noqa: BLE001  (every failure is kept in the receipt)
        receipt.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}", "detail": traceback.format_exc()})
    receipt.update({"wall_seconds": round(time.time() - started, 1), "peak_rss_mib": p2_02_job.peak_rss_mib(),
                    "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    p2_02_job.write_receipt(Path(spec["out"]) / RECEIPT_FILE, receipt)
    print(f"[p2-gr cache] {spec['job_id']}: {receipt['status']} ({receipt['wall_seconds']} s)"
          + (f" -- {receipt['error']}" if receipt["status"] != "succeeded" else ""), flush=True)
    return 0 if receipt["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
