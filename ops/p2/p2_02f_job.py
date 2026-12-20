#!/usr/bin/env python3
"""P2-02f: the SAM 2.1 pieces of one episode (seed 7) in its own process, read with the frozen ``dea8c20`` code.

Started by ``p2_02f.py run`` (validation) or ``p2_02f.py dev-run`` (P2-dev) as
``python -X utf8 ops/p2/p2_02f_job.py --spec <job dir>/job_spec.json``.  Descriptive; the method is
``src/identity_revision/p2_02f_pieces.py`` (and ``p2_02f_covisible.py`` on P2-dev).  Nothing is replayed through the
runner: the job reads the released runs' history logs and the episode's cache and private frames.  The order of work
below is the validation mode; the P2-dev mode follows it with the differences stated after it.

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

P2-dev mode (spec ``"reading": "p2_dev"``; task of 2026-12-07, option (c)).  The input is the P2-03b ``p2-02i``
observe job of the episode (SAM 2.1, seed 7, frozen memory; ``ops/p2/p2_03b_job.py``), the only variant P2-dev has.
Step 2 checks its receipt and digests, that it is the observe arm of phase p2_02i on P2-dev for this episode, seed and
deduplication period, that its history log has one record per frame and no oracle edit, and that its own integrity
check (when it names a reference) held; every read path must pass the D-225-P boundary and must not name the
validation set.  Step 3 also projects every fragment's descriptor as the runner does
(``lean_s2_01_runner.reid_projector`` and ``lean_runner.assignment_frame`` with the observe job's --descriptor and
--weights).  Step 4 replays the one history log with the observe job's analysis as the reproduction check, then
``p2_02f_covisible.read_run`` reads the co-visible duplicate pairs.  Outputs add ``covisible.json.gz`` (pair rows and
replay checks).  Checks that need a second variant drop out (``DEV_CHECKS_DROPPED``); the co-visible replay checks
are added.

Example P2-dev output (the two-frame fixture of ``tests/test_p2_02f_dev.py``: a mug in two apart pieces bound into the
two records e1 and e2 that both carry it).  A row of ``covisible.json.gz``::

  {"population": "carrier", "records": ["e1", "e2"], "label": "Mug|3|4", "scope": "object", "type": "Mug",
   "first_tick": 2, "covisible_ticks": 1, "relation": "apart", "size_ratio": 1.0, "shape": "apart",
   "cosine_first_repair": 0.750714, "cosine_tick": 2, "cosine_bin": "0.6-0.8", "gate": "pass",
   "reborn_could_fire": false, "reborn_state": false, "first_reborn_tick": null, "fate": "alive_at_end", "end_tick": null}

and the ``covisible`` block of ``pieces.json`` (abridged)::

  {"pairs": {"any:floor": 1, "any:object": 1, "carrier:object": 1},
   "pairs_by_fate_gate": {"any:floor:folded_together:pass": 1, "any:object:alive_at_end:pass": 1,
                          "carrier:object:alive_at_end:pass": 1},
   "reborn_could_fire": {"any:floor:False": 1, "any:object:False": 1, "carrier:object:False": 1}, ...}

Example spec::

  {"job_id": "validation/sam2/procthor10k-0.1.2-train-00269/s7/pieces", "episode_id": "procthor10k-0.1.2-train-00269",
   "seed": 7, "frames": 812, "variants": ["frozen", "O", "OG"],
   "released": {"frozen": "/root/autodl-tmp/p2-02-out/jobs/validation/sam2/procthor10k-0.1.2-train-00269/s7/frozen",
                "O": "...", "OG": "..."},
   "out": "/root/autodl-tmp/p2-02f-out/jobs/validation/sam2/procthor10k-0.1.2-train-00269/s7/pieces",
   "frozen_root": "/root/p2-frozen-dea8c20", "frozen_commit": "dea8c20f...", "mask_source": "sam2",
   "our_commit": "<commit>"}

Example P2-dev spec::

  {"job_id": "p2_dev/sam2/procthor10k-0.1.2-train-09801/s7/pieces", "reading": "p2_dev",
   "episode_id": "procthor10k-0.1.2-train-09801", "seed": 7, "frames": 3299, "variants": ["frozen"],
   "released": {"frozen": "/root/autodl-tmp/p2_runs/p2-03b/jobs/p2_02i/sam2/p2_dev/procthor10k-0.1.2-train-09801/s7/observe"},
   "out": "/root/autodl-tmp/p2-02f-out/jobs/p2_dev/sam2/procthor10k-0.1.2-train-09801/s7/pieces",
   "frozen_root": "/root/p2-frozen-dea8c20", "frozen_commit": "dea8c20f...", "mask_source": "sam2", "dedup_period": 10,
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
COVISIBLE_FILE = "covisible.json.gz"
RECEIPT_FILE = p2_02_job.RECEIPT_FILE
#: Audit arguments the three released specs must share (step 2).
SHARED_AUDIT_FLAGS = ("--cache-root", "--episode-root", "--episode-id", "--mask-source")
#: Frame checks that must be 0 (step 3).
FRAME_CHECKS = ("label_mismatch", "labels_differ_across_variants", "labels_without_fragment")
DEV_READING = "p2_dev"
#: The P2-03b job a P2-dev reading reads: phase, arm, split and the manifest split of its audit.
DEV_OBSERVE = {"phase": "p2_02i", "arm": "observe", "split": "p2_dev", "manifest_split": "train"}
#: Audit arguments the P2-dev reading takes from the observe job's spec.
DEV_AUDIT_FLAGS = (*SHARED_AUDIT_FLAGS, "--descriptor", "--weights", "--manifest-split")
#: Checks of the validation reading that drop out on P2-dev, and why.
DEV_CHECKS_DROPPED = {
    "labels_differ_across_variants": "one variant (frozen): P2-dev has no O or OG run; the count is always 0",
    "frame_digests_across_variants": "one history log, nothing to compare it with",
    "released_p2_02_jobs": "P2-dev SAM 2.1 has no P2-02 job; the P2-03b observe job's receipt, digests, analysis and "
                           "own integrity check stand in for them",
}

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


def log_digests(common: Any, variant: str, run: Mapping[str, Any]) -> list[str]:
    """The frame digests of a history log that has one record per frame of its receipt, ticks 1, 2, ..."""

    log = sorted(run["history"]["transaction_log"], key=lambda r: int(r["tick"]))
    if [int(r["tick"]) for r in log] != list(range(1, len(log) + 1)) or len(log) != int(run["receipt"]["frames"]):
        raise common.EntryRefusal(f"the {variant} history log has {len(log)} records for {run['receipt']['frames']} frames")
    return [str(r["frame_digest"]) for r in log]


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
        mine = log_digests(common, variant, run)
        if digests is not None and mine != digests:
            raise common.EntryRefusal(f"the {variant} history log names other frames than the {variants[0]} log")
        digests = mine
    cache_dir = Path(shared["--cache-root"]) / spec["episode_id"]
    episode_root = Path(shared["--episode-root"])
    common.refuse_paths([cache_dir, episode_root], reader="p2_02f_job")
    return {"runs": runs, "cache_dir": cache_dir, "episode_root": episode_root, "frame_digests": digests}


def dev_boundary(common: Any, paths: Iterable[Any], *, validation: bool = False) -> None:
    """The D-225-P boundary, and no path of the P2-dev reading may name the validation set.

    ``validation``: the job belongs to the registered L-G validation read (``spec["set"] == "validation"``,
    docs/reviews/2026-12-21_p2_sam2_lg_validation.md); its paths name the validation set by design, and only the
    D-225-P boundary applies.
    """

    items = [Path(p) for p in paths if p is not None]
    common.refuse_paths(items, reader="p2_02f_job")
    if validation:
        return
    named = [str(p) for p in items if "validation" in p.parts]
    if named:
        raise common.EntryRefusal(f"the P2-dev reading refuses paths of the validation set: {named}")


def reads_validation(spec: Mapping[str, Any]) -> bool:
    """The job reads the validation set: only the set ``validation`` of ``p2_gr.py`` does."""

    return spec.get("set") == "validation"


def observe_of(spec: Mapping[str, Any]) -> dict[str, str]:
    """The observe job a P2-dev-mode spec reads: the P2-02i job of P2-dev, unless the spec names another phase
    (``observe_phase``: ``p2_gr`` for a grouped run, ``p2_03c_2`` for the released jobs of P2-dev2,
    ``p2_lgval_observe`` for step 0 of the validation read), another split (``observe_split``: ``p2_dev2``,
    ``validation``) or another manifest split (``observe_manifest_split``: ``validation``)."""

    named = {name: str(spec[f"observe_{name}"]) for name in ("phase", "split", "manifest_split")
             if spec.get(f"observe_{name}")}
    return {**DEV_OBSERVE, **named}


def released_dev_inputs(common: Any, spec: Mapping[str, Any]) -> dict[str, Any]:
    """Step 2 of the P2-dev mode: the observe job of the episode (``observe_of``), checked."""

    path = Path(spec["released"]["frozen"])
    validation = reads_validation(spec)
    dev_boundary(common, [path], validation=validation)
    receipt_path = path / RECEIPT_FILE
    receipt = common.load_json(receipt_path)
    if not common.receipt_succeeded(receipt_path, list((receipt.get("outputs") or {}).keys())):
        raise common.EntryRefusal(f"the observe job {path} has no succeeded receipt with matching digests")
    observe = common.load_json(path / "job_spec.json")
    named = observe_of(spec)
    expected = {"phase": named["phase"], "arm": named["arm"], "front_end": spec["front_end"],
                "split": named["split"], "episode_id": spec["episode_id"], "seed": int(spec["seed"]),
                "dedup_period": int(spec["dedup_period"])}
    found = {name: observe.get(name) for name in expected}
    if found != expected:
        raise common.EntryRefusal(f"{path} holds {found}, not {expected}")
    flags = {flag: audit_flag(observe["audit_argv"], flag) for flag in DEV_AUDIT_FLAGS}
    if (flags["--episode-id"], flags["--mask-source"], flags["--manifest-split"]) \
            != (spec["episode_id"], spec["mask_source"], named["manifest_split"]):
        raise common.EntryRefusal(f"the observe audit read {flags['--episode-id']} ({flags['--mask-source']}, "
                                  f"manifest split {flags['--manifest-split']})")
    job = common.load_json(path / p2_02_job.JOB_FILE)
    integrity = job.get("integrity")
    if integrity is not None and not integrity.get("final_memory_identical"):
        raise common.EntryRefusal(f"the observe job {path} did not end in its reference job's final memory")
    run = {"dir": str(path), "spec": observe, "receipt": receipt, "job": job,
           "history": common.load_json_gz(path / p2_02_job.HISTORY_FILE)}
    if run["history"].get("oracle_edits_by_tick"):
        raise common.EntryRefusal(f"the observe job {path} logs oracle edits; the observe arm executes none")
    digests = log_digests(common, "frozen", run)
    cache_dir = Path(flags["--cache-root"]) / spec["episode_id"]
    episode_root, weights = Path(flags["--episode-root"]), Path(flags["--weights"])
    dev_boundary(common, [cache_dir, episode_root, weights], validation=validation)
    return {"runs": {"frozen": run}, "cache_dir": cache_dir, "episode_root": episode_root, "frame_digests": digests,
            "descriptor": flags["--descriptor"], "weights": weights}


def frozen_projection(descriptor: str, weights: Path, *, mask_source: str) -> Callable[[Mapping[str, Any]], dict[str, list[float]]]:
    """Cache frame -> fragment ID -> the descriptor the runner gives the memory (the frozen ReID projection; the
    weights digest is checked against the one pinned for the mask source)."""

    import lean_s2_01_runner as s2_01
    from vsmt import lean_runner as lr

    projector, _ = s2_01.reid_projector(descriptor, str(weights), mask_source=mask_source, device="cpu")

    def project(frame: Mapping[str, Any]) -> dict[str, list[float]]:
        view = lr.assignment_frame(frame, descriptor=descriptor, projector=projector, entity_geometry_by_id={})
        return {str(f["fragment_id"]): list(f["descriptor"]) for f in view["fragments"]}

    return project


def with_descriptors(frames: Iterable[Frame], project: Callable[[Mapping[str, Any]], Mapping[str, Sequence[float]]],
                     store: dict[str, Any]) -> Iterator[Frame]:
    """The frames unchanged, storing each fragment's projected descriptor under its evidence key on the way."""

    import numpy as np

    from identity_revision import p2_02_errors as errors

    for item in frames:
        frame = item[1]
        digest = str(frame["frame_digest"])
        vectors = project(frame)
        if sorted(vectors) != sorted(str(f["fragment_id"]) for f in frame["fragments"]):
            raise RuntimeError(f"the projection of frame {digest[:12]} does not name the frame's fragments")
        for fragment_id, vector in vectors.items():
            store[errors.evidence_key(digest, fragment_id)] = np.asarray(vector, dtype=np.float64)
        yield item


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


def run_dev(spec: Mapping[str, Any], *, frames: Callable[[Mapping[str, Any]], Iterable[Frame]] | None = None,
            project: Callable[[Mapping[str, Any]], Mapping[str, Sequence[float]]] | None = None) -> dict[str, Any]:
    """The P2-dev mode, steps 1 to 5; ``frames`` and ``project`` replace the frozen readers and projection (tests)."""

    common = prepare_frozen(spec)
    if spec.get("reading") != DEV_READING or list(spec["variants"]) != ["frozen"]:
        raise common.EntryRefusal(f"the P2-dev mode reads the frozen variant only, not {spec['variants']}")
    from identity_revision import p2_02f_covisible as cov
    from identity_revision import p2_02f_pieces as pieces

    started = time.time()
    inputs = released_dev_inputs(common, spec)
    run = inputs["runs"]["frozen"]
    if project is None:
        project = frozen_projection(inputs["descriptor"], inputs["weights"], mask_source=str(spec["mask_source"]))
    source = frames(inputs) if frames is not None else episode_frames(
        inputs["cache_dir"], inputs["episode_root"], mask_source=str(spec["mask_source"]), frames=len(inputs["frame_digests"]))
    descriptors: dict[str, Any] = {}
    scan = scan_frames(with_descriptors(source, project, descriptors), labels={"frozen": run["history"]["labels"]},
                       frame_digests=inputs["frame_digests"])
    scan_seconds = time.time() - started
    table = pieces.pair_table(scan["groups"])
    replay = pieces.replay_run(run["history"], groups=scan["groups"], table=table, released_analysis=run["job"]["analysis"])
    covisible = cov.read_run(run["history"], outcomes=replay["outcomes"], groups=scan["groups"], descriptors=descriptors,
                             period=int(spec["dedup_period"]))
    runs_passed = {"frozen": pieces.run_checks_passed(replay["checks"])}
    covisible_passed = cov.checks_passed(covisible["checks"])
    out = Path(spec["out"])
    summary = {
        "schema_version": pieces.SCHEMA_VERSION, "covisible_schema": cov.SCHEMA_VERSION, "reading": DEV_READING,
        "job_id": spec["job_id"], "episode_id": spec["episode_id"], "seed": int(spec["seed"]),
        "frames": len(inputs["frame_digests"]), "variants": ["frozen"],
        "released": {"frozen": {"dir": run["dir"], "code_commit": str(run["receipt"]["code_commit"]),
                                "final_memory_digest": run["job"]["first_paper"]["final_memory_digest"]}},
        "frame_summary": pieces.summarise_frames(scan["groups"], scan["floor_per_frame"], scan["fragments"]),
        "frame_checks": scan["checks"], "runs": {"frozen": pieces.summarise_run(replay)}, "runs_passed": runs_passed,
        "covisible": cov.summarise(covisible), "covisible_passed": covisible_passed,
        "checks_dropped": DEV_CHECKS_DROPPED,
        "checks_passed": scan["passed"] and runs_passed["frozen"] and covisible_passed}
    common.write_json(out / SUMMARY_FILE, summary)
    common.write_json_gz(out / GROUPS_FILE, {"groups": scan["groups"], "runs": {
        "frozen": {key: replay[key] for key in ("outcomes", "folds", "floor")}}})
    common.write_json_gz(out / COVISIBLE_FILE, covisible)
    return {"reading": DEV_READING, "frames": summary["frames"], "groups": len(scan["groups"]),
            "pairs": len(covisible["pairs"]), "checks_passed": summary["checks_passed"], "frame_checks": scan["checks"],
            "runs_passed": runs_passed, "covisible_passed": covisible_passed, "scan_seconds": round(scan_seconds, 1),
            "outputs": {name: common.file_sha256(out / name) for name in (SUMMARY_FILE, GROUPS_FILE, COVISIBLE_FILE)}}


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
        receipt.update(run_dev(spec) if spec.get("reading") == DEV_READING else run_pieces(spec))
        if receipt["checks_passed"]:
            receipt["status"] = "succeeded"
        else:  # step 5: the outputs stay for inspection, the job counts as failed
            receipt.update({"status": "failed", "error": "a mechanism check failed: frame checks "
                                                         f"{receipt['frame_checks']}, runs {receipt['runs_passed']}"
                                                         + (f", co-visible replay {receipt['covisible_passed']}"
                                                            if "covisible_passed" in receipt else "")})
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
