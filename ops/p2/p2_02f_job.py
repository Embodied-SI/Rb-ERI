#!/usr/bin/env python3
"""P2-02f: the SAM 2.1 pieces of one validation episode (seed 7) in its own process, read with the frozen ``dea8c20`` code.

Started by ``p2_02f.py run`` as ``python -X utf8 ops/p2/p2_02f_job.py --spec <job dir>/job_spec.json``.  Descriptive;
the method is ``src/identity_revision/p2_02f_pieces.py``.  Nothing is replayed through the runner: the job reads the
released P2-02 jobs and the episode's cache and private frames.

Order of work:
1. sys.path as in ``p2_02_job`` (the frozen worktree first, which must be clean at the registered commit).
2. The released P2-02 jobs named by ``released`` (variants frozen, O and OG of the SAM 2.1 seed-7 reading): every
   receipt says succeeded with matching output digests; the three specs name one cache root, episode root, episode and
   mask source; every history log has one record per released frame, with the same frame digests.  Every read path
   passes the D-225-P boundary.
3. Every frame, in order, through the frozen node audit's own readers: the cache episode verified
   (``lean_s2_04_evaluate_episode.verify_cache_episode``, every frame seal recomputed), then per frame the sealed cache
   frame, its recovered masks and the private record and instance image.  ``lean_evaluation.fragment_instances``
   re-digests every mask against the sealed frame; ``p2_02_errors.fragment_label`` recomputes each fragment's label,
   which must equal the label in the history logs (the labels of the three logs must agree); then
   ``p2_02f_pieces.frame_groups`` with the history label, the pixels on that label's instance and the pixel count.
4. ``p2_02f_pieces.replay_run`` on each history log, with the released analysis as the reproduction check.
5. Outputs, under the job directory: ``pieces.json`` (frame summary, run summaries, checks), ``groups.json.gz``
   (groups, outcomes, folds, floor holdings) and ``receipt.json``.  A failed mechanism check (step 3 or 4) fails the
   job; its outputs are kept for inspection.

Example spec::

  {"job_id": "validation/sam2/procthor10k-0.1.2-train-00269/s7/pieces", "episode_id": "procthor10k-0.1.2-train-00269",
   "seed": 7, "frames": 812, "variants": ["frozen", "O", "OG"],
   "released": {"frozen": "/root/autodl-tmp/p2-02-out/jobs/validation/sam2/procthor10k-0.1.2-train-00269/s7/frozen",
                "O": "...", "OG": "..."},
   "out": "/root/autodl-tmp/p2-02f-out/jobs/validation/sam2/procthor10k-0.1.2-train-00269/s7/pieces",
   "frozen_root": "/root/p2-frozen-dea8c20", "frozen_commit": "dea8c20f...", "mask_source": "sam2",
   "our_commit": "<commit>"}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_02_job  # noqa: E402  (imports nothing from vsmt at module level)

SCHEMA_VERSION = "p2-02f-job-v1"
SUMMARY_FILE = "pieces.json"
GROUPS_FILE = "groups.json.gz"
RECEIPT_FILE = p2_02_job.RECEIPT_FILE
#: Audit arguments the three released specs must share (step 2).
SHARED_AUDIT_FLAGS = ("--cache-root", "--episode-root", "--episode-id", "--mask-source")
#: Frame checks that must be 0 (step 3).
FRAME_CHECKS = ("label_mismatch", "labels_differ_across_variants", "labels_without_fragment")

Frame = tuple[int, Mapping[str, Any], Mapping[str, Any], Mapping[str, Any], Any]


def audit_flag(argv: Sequence[str], flag: str) -> str:
    return str(argv[list(argv).index(flag) + 1])


def prepare_frozen(spec: Mapping[str, Any]) -> Any:
    """Step 1; returns ``p2_common`` imported behind the frozen worktree."""

    frozen_root = Path(spec["frozen_root"]).resolve()
    p2_02_job.frozen_paths(frozen_root)
    import p2_common as common  # noqa: E402

    head = common.code_state(frozen_root)
    if head["commit"] != spec["frozen_commit"] or head["dirty"]:
        raise common.EntryRefusal(f"the frozen worktree is at {head['commit']} (dirty {head['dirty']}), "
                                  f"not clean at {spec['frozen_commit']}")
    return common


def released_inputs(common: Any, spec: Mapping[str, Any]) -> dict[str, Any]:
    """Step 2: per variant the spec, receipt, ``p2_job.json`` and history log, checked for one episode and one run."""

    variants = list(spec["variants"])
    runs: dict[str, dict[str, Any]] = {}
    for variant in variants:
        path = Path(spec["released"][variant])
        common.refuse_paths([path], reader="p2_02f_job")
        receipt_path = path / RECEIPT_FILE
        receipt = common.load_json(receipt_path)
        if not common.receipt_succeeded(receipt_path, list((receipt.get("outputs") or {}).keys())):
            raise common.EntryRefusal(f"the released job {path} has no succeeded receipt with matching digests")
        released_spec = common.load_json(path / "job_spec.json")
        if released_spec["variant"] != variant or released_spec["episode_id"] != spec["episode_id"] \
                or int(released_spec["seed"]) != int(spec["seed"]):
            raise common.EntryRefusal(f"{path} holds {released_spec['job_id']}, not {spec['episode_id']} s{spec['seed']} {variant}")
        runs[variant] = {"dir": str(path), "spec": released_spec, "receipt": receipt,
                         "job": common.load_json(path / p2_02_job.JOB_FILE),
                         "history": common.load_json_gz(path / p2_02_job.HISTORY_FILE)}
    shared = {flag: {audit_flag(run["spec"]["audit_argv"], flag) for run in runs.values()} for flag in SHARED_AUDIT_FLAGS}
    if any(len(values) != 1 for values in shared.values()):
        raise common.EntryRefusal(f"the released specs disagree on {sorted(f for f, v in shared.items() if len(v) != 1)}")
    shared = {flag: next(iter(values)) for flag, values in shared.items()}
    if shared["--episode-id"] != spec["episode_id"] or shared["--mask-source"] != spec["mask_source"]:
        raise common.EntryRefusal(f"the released audits read {shared['--episode-id']} ({shared['--mask-source']})")
    digests = None
    for variant, run in runs.items():
        log = sorted(run["history"]["transaction_log"], key=lambda r: int(r["tick"]))
        if [int(r["tick"]) for r in log] != list(range(1, len(log) + 1)) or len(log) != int(run["receipt"]["frames"]):
            raise common.EntryRefusal(f"the {variant} history log has {len(log)} records for {run['receipt']['frames']} frames")
        mine = [str(r["frame_digest"]) for r in log]
        if digests is not None and mine != digests:
            raise common.EntryRefusal(f"the {variant} history log names other frames than the {variants[0]} log")
        digests = mine
    cache_dir = Path(shared["--cache-root"]) / spec["episode_id"]
    episode_root = Path(shared["--episode-root"])
    common.refuse_paths([cache_dir, episode_root], reader="p2_02f_job")
    return {"runs": runs, "cache_dir": cache_dir, "episode_root": episode_root, "frame_digests": digests}


def episode_frames(cache_dir: Path, episode_root: Path, *, mask_source: str, frames: int) -> Iterator[Frame]:
    """Step 3's readers (the frozen node audit's own), one frame at a time."""

    import lean_s2_04_evaluate_episode as s2_04

    diag = s2_04.diag
    _, paths = s2_04.verify_cache_episode(cache_dir, diag.registered_descriptor_asset_sha256s(), mask_source=mask_source)
    if len(paths) != frames:
        raise RuntimeError(f"{cache_dir} has {len(paths)} frames, the released runs {frames}")
    for index, path in enumerate(paths):
        frame = diag.cache_runner.load_cache_frame(path)
        masks = diag.cache_runner.read_masks_file(cache_dir / f"{index:04d}{diag.cache_runner.MASK_FILE_SUFFIX}")
        record, image = s2_04.load_private_frame(episode_root, index)
        yield index, frame, masks, record, image


def scan_frames(frames: Iterable[Frame], *, labels: Mapping[str, Mapping[str, str | None]],
                frame_digests: Sequence[str]) -> dict[str, Any]:
    """Step 3 over ``(index, cache frame, masks, private record, instance image)`` in order.  ``labels`` maps each
    variant to its history log's labels; the first variant's are used, the others must agree."""

    import numpy as np

    from identity_revision import p2_02_errors as errors
    from identity_revision import p2_02f_pieces as pieces
    from vsmt import lean_evaluation as ev

    names = list(labels)
    reference = labels[names[0]]
    groups: list[dict[str, Any]] = []
    floor_per_frame: list[int] = []
    fragments = {"fragments": 0, "labelled": 0, **{scope: 0 for scope in pieces.SCOPES}}
    checks = {"frames": 0, "label_mismatch": 0, "labels_differ_across_variants": 0, "fragments_without_label": 0,
              "labels_without_fragment": 0}
    seen: set[str] = set()
    for index, frame, masks, record, image in frames:
        digest = str(frame["frame_digest"])
        if index != checks["frames"] or index >= len(frame_digests) or frame_digests[index] != digest \
                or str(record.get("frame_digest")) != digest:
            raise RuntimeError(f"frame {index} ({digest[:12]}) is not the history log's frame {checks['frames']}")
        checks["frames"] += 1
        instances = ev.fragment_instances(frame, masks, image, ev.object_of_label(record))
        ids = [str(row["fragment_id"]) for row in frame["fragments"]]
        frame_labels: dict[str, str | None] = {}
        object_pixels: dict[str, float] = {}
        pixel_counts: dict[str, int] = {}
        floor = 0
        for fragment_id in ids:
            key = errors.evidence_key(digest, fragment_id)
            seen.add(key)
            fragments["fragments"] += 1
            overlap = instances[fragment_id]["overlap"]
            pixel_counts[fragment_id] = int(instances[fragment_id]["pixel_count"])
            if key not in reference:
                checks["fragments_without_label"] += 1
                frame_labels[fragment_id] = None
                object_pixels[fragment_id] = 0.0
                continue
            label = reference[key]
            if any(labels[name].get(key) != label for name in names[1:]):
                checks["labels_differ_across_variants"] += 1
            if errors.fragment_label(overlap)["key"] != label:
                checks["label_mismatch"] += 1
            frame_labels[fragment_id] = label
            object_pixels[fragment_id] = float(overlap.get(label, 0.0)) * pixel_counts[fragment_id] if label else 0.0
            if label is not None:
                scope = pieces.scope_of(label)
                fragments["labelled"] += 1
                fragments[scope] += 1
                floor += int(scope == "floor")
        floor_per_frame.append(floor)
        groups.extend(pieces.frame_groups(tick=index + 1, frame_digest=digest, fragment_ids=ids,
                                          masks=np.asarray(masks["masks"], dtype=bool), labels=frame_labels,
                                          object_pixels=object_pixels, pixel_counts=pixel_counts))
    if checks["frames"] != len(frame_digests):
        raise RuntimeError(f"{checks['frames']} frames read for a history log of {len(frame_digests)}")
    scanned = set(frame_digests)
    checks["labels_without_fragment"] = sum(1 for key in reference if key.split("|", 1)[0] in scanned and key not in seen)
    return {"groups": groups, "floor_per_frame": floor_per_frame, "fragments": fragments, "checks": checks,
            "passed": not any(checks[name] for name in FRAME_CHECKS)}


def run_pieces(spec: Mapping[str, Any], *, frames: Callable[[Mapping[str, Any]], Iterable[Frame]] | None = None
               ) -> dict[str, Any]:
    """Steps 1 to 5; returns the receipt body (without status bookkeeping).  ``frames`` replaces the frozen readers
    of step 3 (tests)."""

    common = prepare_frozen(spec)
    from identity_revision import p2_02f_pieces as pieces

    started = time.time()
    inputs = released_inputs(common, spec)
    runs = inputs["runs"]
    source = frames(inputs) if frames is not None else episode_frames(
        inputs["cache_dir"], inputs["episode_root"], mask_source=str(spec["mask_source"]), frames=len(inputs["frame_digests"]))
    scan = scan_frames(source, labels={v: runs[v]["history"]["labels"] for v in spec["variants"]},
                       frame_digests=inputs["frame_digests"])
    scan_seconds = time.time() - started
    table = pieces.pair_table(scan["groups"])
    replays, summaries = {}, {}
    for variant in spec["variants"]:
        replays[variant] = pieces.replay_run(runs[variant]["history"], groups=scan["groups"], table=table,
                                             released_analysis=runs[variant]["job"]["analysis"])
        summaries[variant] = pieces.summarise_run(replays[variant])
    runs_passed = {variant: pieces.run_checks_passed(replays[variant]["checks"]) for variant in spec["variants"]}
    out = Path(spec["out"])
    summary = {
        "schema_version": pieces.SCHEMA_VERSION, "job_id": spec["job_id"], "episode_id": spec["episode_id"],
        "seed": int(spec["seed"]), "frames": len(inputs["frame_digests"]), "variants": list(spec["variants"]),
        "released": {v: {"dir": runs[v]["dir"], "code_commit": str(runs[v]["receipt"]["code_commit"]),
                         "final_memory_digest": runs[v]["job"]["first_paper"]["final_memory_digest"]}
                     for v in spec["variants"]},
        "frame_summary": pieces.summarise_frames(scan["groups"], scan["floor_per_frame"], scan["fragments"]),
        "frame_checks": scan["checks"], "runs": summaries, "runs_passed": runs_passed,
        "checks_passed": scan["passed"] and all(runs_passed.values())}
    common.write_json(out / SUMMARY_FILE, summary)
    common.write_json_gz(out / GROUPS_FILE, {"groups": scan["groups"], "runs": {
        v: {key: replays[v][key] for key in ("outcomes", "folds", "floor")} for v in spec["variants"]}})
    return {"frames": summary["frames"], "groups": len(scan["groups"]), "checks_passed": summary["checks_passed"],
            "frame_checks": scan["checks"], "runs_passed": runs_passed, "scan_seconds": round(scan_seconds, 1),
            "outputs": {name: common.file_sha256(out / name) for name in (SUMMARY_FILE, GROUPS_FILE)}}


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
        receipt.update(run_pieces(spec))
        if receipt["checks_passed"]:
            receipt["status"] = "succeeded"
        else:  # step 5: the outputs stay for inspection, the job counts as failed
            receipt.update({"status": "failed", "error": "a mechanism check failed: frame checks "
                                                         f"{receipt['frame_checks']}, runs {receipt['runs_passed']}"})
    except BaseException as exc:  # noqa: BLE001  (every failure is kept in the receipt)
        receipt.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}", "detail": traceback.format_exc()})
    receipt.update({"wall_seconds": round(time.time() - started, 1), "peak_rss_mib": p2_02_job.peak_rss_mib(),
                    "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    p2_02_job.write_receipt(Path(spec["out"]) / RECEIPT_FILE, receipt)
    print(f"[p2-02f job] {spec['job_id']}: {receipt['status']} ({receipt['wall_seconds']} s)"
          + (f" -- {receipt['error']}" if receipt["status"] != "succeeded" else ""), flush=True)
    return 0 if receipt["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
