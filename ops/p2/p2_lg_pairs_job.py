#!/usr/bin/env python3
"""L-G: the pair table of one SAM 2.1 training or selection house, in its own process.

Registered in ``docs/reviews/2026-12-16_p2_sam2_lg_registration.md``.  Started by ``p2_lg.py pairs`` as
``python -X utf8 ops/p2/p2_lg_pairs_job.py --spec <job dir>/job_spec.json``.  The method is
``src/identity_revision/p2_lg_pairs.py``; the readers are the frozen ``dea8c20`` code.

Order of work:
1. sys.path and the frozen worktree as in ``p2_02f_job`` (clean at the registered commit).
2. Every read path passes the D-225-P boundary and names neither the validation set nor a P2-dev or P2-dev2 house
   (the spec carries both lists; the driver builds them with ``boundary.p2_dev_episodes``).  The source cache is
   verified by the frozen node audit's loader (every frame seal and the episode seal recomputed).
3. Every ``stride``-th frame (0, stride, 2 stride, ...): the sealed cache frame and its masks; the public record and
   depth (the frame digest recomputed from the bytes); the private record and instance image.  Each fragment's label
   is the frozen dominance rule at 0.5 share over the instance image (``p2_02_errors.fragment_label``, as ST and the
   evaluator compute it).  ``p2_lg_pairs.frame_pairs`` gives the public fields of every pair, ``pair_target`` its
   O-G target.  A frame with fewer than two fragments has no pair.
4. Outputs under the job directory: ``pairs.npz`` (x float32 [P, 20], y, frame, relation, small, large) and
   ``pairs.json`` (counts by relation, frames sampled, unlabelled fragments), then ``receipt.json``.

Example spec::

  {"job_id": "lg_pairs/train/procthor10k-0.1.2-train-06630", "role": "train", "episode_id": "procthor10k-0.1.2-train-06630",
   "frames": 808, "seed": 7, "variant": "frozen", "reading": "lg_pairs", "stride": 5,
   "cache_dir": "/root/autodl-tmp/vsmt_caches/s3-02-sam2-3f6ef1d/train/procthor10k-0.1.2-train-06630",
   "episode_root": "/root/autodl-tmp/vsmt_outputs/s3-02-3f6ef1d/train/procthor10k-0.1.2-train-06630",
   "descriptor": "reid_projection:vitb14", "weights": "/root/autodl-tmp/vsmt_private/exports/reid_head_vitb14_154776d.json",
   "excluded": ["procthor10k-0.1.2-train-00086", "..."], "mask_source": "sam2",
   "frozen_root": "/root/p2-frozen-dea8c20", "frozen_commit": "dea8c20f...", "out": "<lg out>/pairs/train/<episode>",
   "our_commit": "<commit>"}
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

SCHEMA_VERSION = "p2-lg-pairs-job-v1"
TABLE_FILE, SUMMARY_FILE = "pairs.npz", "pairs.json"
RECEIPT_FILE = p2_02_job.RECEIPT_FILE


def extract(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Steps 1 to 4; returns the receipt body (without status bookkeeping)."""

    common = f_job.prepare_frozen(spec)
    import numpy as np

    import p2_03_cache as cache03
    from identity_revision import p2_02_errors as errors
    from identity_revision import p2_lg_pairs as lp
    from identity_revision import p2_st_trace as st
    from vsmt import lean_evaluation as ev

    started = time.time()
    episode = str(spec["episode_id"])
    cache, raw, weights, out = Path(spec["cache_dir"]), Path(spec["episode_root"]), Path(spec["weights"]), Path(spec["out"])
    f_job.dev_boundary(common, [cache, raw, weights, out])
    excluded = set(spec["excluded"])
    if episode in excluded or any(name in excluded for p in (cache, raw) for name in p.parts):
        raise common.EntryRefusal(f"{episode} is a P2-dev or P2-dev2 house; L-G never trains or selects on them")
    stride = int(spec["stride"])
    f = cache03.frozen()
    mask_source = str(spec["mask_source"])
    seal, paths = f.s2_04.verify_cache_episode(cache, f.assets, mask_source=mask_source)
    if len(paths) != int(spec["frames"]):
        raise RuntimeError(f"{cache} has {len(paths)} frames, the input record {spec['frames']}")
    project = f_job.frozen_projection(str(spec["descriptor"]), weights, mask_source=mask_source)
    columns: dict[str, list[Any]] = {"x": [], "y": [], "frame": [], "relation": [], "small": [], "large": []}
    counts = {"frames_sampled": 0, "frames_with_pairs": 0, "fragments": 0, "fragments_without_label": 0,
              "by_relation": {name: {"pairs": 0, "positives": 0} for name in lp.RELATIONS}}
    for index in range(0, len(paths), stride):
        frame, masks = f.cache_frame(cache, index)
        digest = str(frame["frame_digest"])
        counts["frames_sampled"] += 1
        ids = [str(row["fragment_id"]) for row in frame["fragments"]]
        counts["fragments"] += len(ids)
        if len(ids) < 2:
            continue
        public, depth = f.public_frame(raw, index)
        if str(public["frame_digest"]) != digest:
            raise RuntimeError(f"frame {index}: the public record is not the cache frame's")
        record, image = f.private_frame(raw, index, digest)
        stack = np.asarray(masks, dtype=bool)
        kid, keys = st.key_image(image, ev.object_of_label(record))
        on = st.pixels_on_keys(stack, kid, len(keys))
        sizes = stack.reshape(stack.shape[0], -1).sum(axis=1)
        labels = {fid: errors.fragment_label(st.overlap_shares(on, sizes, keys, n))["key"] for n, fid in enumerate(ids)}
        counts["fragments_without_label"] += sum(1 for label in labels.values() if label is None)
        rows = lp.frame_pairs(frame["fragments"], stack, depth, project(frame))
        position = {fid: n for n, fid in enumerate(ids)}
        counts["frames_with_pairs"] += 1
        for (a, b), relation, x in zip(rows["pairs"], rows["relations"], rows["x"]):
            y = lp.pair_target(labels[a], labels[b])
            columns["x"].append(x)
            columns["y"].append(y)
            columns["frame"].append(index)
            columns["relation"].append(lp.RELATIONS.index(relation))
            columns["small"].append(position[a])
            columns["large"].append(position[b])
            counts["by_relation"][relation]["pairs"] += 1
            counts["by_relation"][relation]["positives"] += y
    width = len(lp.FIELDS)
    arrays = {"x": np.asarray(columns["x"], dtype=np.float32).reshape(-1, width),
              "y": np.asarray(columns["y"], dtype=np.int8), "frame": np.asarray(columns["frame"], dtype=np.int32),
              "relation": np.asarray(columns["relation"], dtype=np.int8),
              "small": np.asarray(columns["small"], dtype=np.int16), "large": np.asarray(columns["large"], dtype=np.int16)}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / TABLE_FILE, **arrays)
    foreign = p2_02_job.foreign_frozen_modules(Path(spec["frozen_root"]).resolve())
    if foreign:
        raise RuntimeError(f"frozen modules loaded from outside the worktree: {foreign[:5]}")
    summary = {"schema_version": SCHEMA_VERSION, "pairs_schema": lp.SCHEMA_VERSION, "job_id": spec["job_id"],
               "role": spec["role"], "episode_id": episode, "stride": stride, "fields": list(lp.FIELDS),
               "pairs": int(arrays["y"].shape[0]), "positives": int(arrays["y"].sum()), "counts": counts,
               "source_episode_seal_sha256": seal["payload_sha256"], "seconds": round(time.time() - started, 1)}
    common.write_json(out / SUMMARY_FILE, summary)
    return {"role": spec["role"], "episode_id": episode, "pairs": summary["pairs"], "positives": summary["positives"],
            "frames_sampled": counts["frames_sampled"],
            "outputs": {name: common.file_sha256(out / name) for name in (TABLE_FILE, SUMMARY_FILE)}}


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
        receipt.update(extract(spec))
        receipt["status"] = "succeeded"
    except BaseException as exc:  # noqa: BLE001  (every failure is kept in the receipt)
        receipt.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}", "detail": traceback.format_exc()})
    receipt.update({"wall_seconds": round(time.time() - started, 1), "peak_rss_mib": p2_02_job.peak_rss_mib(),
                    "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    p2_02_job.write_receipt(Path(spec["out"]) / RECEIPT_FILE, receipt)
    print(f"[p2-lg pairs] {spec['job_id']}: {receipt['status']} ({receipt['wall_seconds']} s)"
          + (f" -- {receipt['error']}" if receipt["status"] != "succeeded" else ""), flush=True)
    return 0 if receipt["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
