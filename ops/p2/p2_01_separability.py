#!/usr/bin/env python3
"""P2-01 (D-225-P): ReID separability by fragment size -- fetch list, trial, run and report.

Step IDs (docs/PLAN.md section 10) and their subcommands:

  P2-01a  fetch-list  print the hf_fetch / fetch_extras commands for the 60 P2-dev episodes (fetches nothing)
  P2-01b  trial       one episode (the first P2-dev episode): check E1 on every admitted fragment, timings, the
                      crop-pass rate and the predicted run time; writes <out>/trial.json, exit 3 if E1 fails
  P2-01c  run         every episode, in three resumable phases: regions (CPU pool over episodes), encode (one GPU
                      process, data-loader workers = vCPU - 2), score (CPU pool over episodes); refuses to start
                      unless trial.json records E1 passed at the same commit
  P2-01d  report      merge the episodes in sorted order, the item-6 tables, the item-7 pass rule, descriptive
                      outputs; writes --export (e.g. results/p2_01_separability_<commit>.json); an episode listed
                      in the protocol's ``excluded_episodes`` (approved by the user after the E1 running check
                      stopped it) is left out and listed, with no replacement

Input/output example (one episode, phase outputs under <out>/episodes/<episode>/):
  regions.json.gz   {"episode_id", "frames": 1161, "regions": [{"ref": "0012:7", "frame": 12, "object": "Mug|2|1|0",
                    "pixels": 97, "bin": "S1", "border": false, "depth_ok": true, "admitted": false, ...}, ...],
                    "windows": {"0012:7": {"top": 40, "left": 91, "side": 36, "longer_side": 12}}, "poses": {...},
                    "counts": {"masks_per_bin": {"S0": 2210, ...}}, "moved_after": {"Mug|2|1|0": 600}}
  pairs.json.gz     the sampled pairs of the three strata (``p2_01_core.sample_pairs``)
  descriptors.npz   F and C of every needed region (float32, refs in ``refs``)
  scores.npz        the scored pairs as columns (``p2_01_columns``)
  episode.json      sampling counts, crop failures, running E1, ring leakage per anchor, descriptive counts
  *_receipt.json    status, timings, workers, output digests (resume reuses a phase only if every digest matches)

Readers refuse any path containing ``/test/`` or ``s3-05-run`` and any path a test-root marker covers.  Paths:
--data-root is the hf_fetch --dest (default /root/autodl-tmp); the restore layout is in configs/p2/p2_01_protocol.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)

import numpy as np  # noqa: E402

from identity_revision import boundary  # noqa: E402
from identity_revision import p2_01_columns as cols  # noqa: E402
from identity_revision import p2_01_core as core  # noqa: E402
from identity_revision import p2_01_episode as ep  # noqa: E402

PROTOCOL_PATH = common.ROOT / "configs" / "p2" / "p2_01_protocol.json"
READER = "p2_01_separability"
PHASES = ("regions", "encode", "score")
OUTPUTS = {"regions": ("regions.json.gz",), "encode": ("pairs.json.gz", "descriptors.npz", "encode.json"),
           "score": ("scores.npz", "episode.json")}
#: Assumed peaks per worker (not yet measured; every receipt records peak_rss_mib, so the trial shows the real value).
#: Used only to cap the CPU pools by memory.
SCORE_WORKER_GIB = 3.0
REGION_WORKER_GIB = 1.0
RESERVE_GIB = 8.0


def say(text: str) -> None:
    print(f"[p2-01] {text}", flush=True)


# --------------------------------------------------------------------------
# protocol, sample and paths
# --------------------------------------------------------------------------

def load_protocol() -> dict[str, Any]:
    protocol = common.load_json(PROTOCOL_PATH)
    try:
        core.validate_protocol(protocol)
    except core.P2SeparabilityError as exc:
        raise common.EntryRefusal(f"{PROTOCOL_PATH.name} differs from the registered constants: {exc}") from exc
    return protocol


def sample(protocol: dict[str, Any], *, extended: bool) -> tuple[list[str], dict[str, int]]:
    spec = protocol["inputs"]["sample"]
    manifest = common.load_json(common.ROOT / spec["train_manifest"])["train"]
    raw = common.load_json(common.ROOT / spec["raw_report"])["houses"]
    episodes = boundary.p2_dev_episodes(manifest, raw, extended=extended)
    frames = boundary.expected_frames(raw, episodes)
    if not extended and sum(frames.values()) != int(spec["expected_frames"]):
        raise common.EntryRefusal(f"P2-dev has {sum(frames.values())} frames, the protocol registers {spec['expected_frames']}")
    return episodes, frames


def episode_paths(protocol: dict[str, Any], data_root: Path, episode: str) -> dict[str, str]:
    restore = protocol["inputs"]["restore"]
    paths = {"raw": data_root / restore["raw"] / episode, "cache": data_root / restore["instance_cache"] / episode,
             "geometry": data_root / restore["geometry"] / episode}
    common.refuse_paths(paths.values(), reader=READER)
    return {name: str(path) for name, path in paths.items()}


def peak_rss_mib() -> float | None:
    import lean_s1_03_cache as cache_runner

    return cache_runner.peak_rss_mib()


def descriptor_asset_sha256s() -> dict[str, str]:
    import lean_s1_04_diagnostics as diag

    return diag.registered_descriptor_asset_sha256s()


# --------------------------------------------------------------------------
# phase 1: region table (CPU)
# --------------------------------------------------------------------------

def _frame_chunk(job: dict[str, Any]) -> dict[str, Any]:
    """Regions of frames [start, stop) of one episode (a pool task); the truth per frame comes from the caller."""

    import lean_s1_03_cache as cache_runner
    import lean_s2_04_evaluate_episode as s2_04
    from vsmt import lean_evaluation as ev
    from vsmt import lean_frontend_cache as fc

    raw = Path(job["raw"])
    cache = Path(job["cache"])
    public = raw / "public"
    geometry_cfg = cache_runner.geometry_config(cache_runner.frozen_frontend())
    rows: list[dict[str, Any]] = []
    counts: list[dict[str, Any]] = []
    windows: dict[str, dict[str, int]] = {}
    poses: dict[str, Any] = {}
    for index in range(job["start"], job["stop"]):
        record = common.load_json(public / f"{index:04d}.frame.json")
        depth_path = public / record["depth_path"]
        if depth_path.parent.resolve() != public.resolve():
            raise ValueError(f"frame {index}: depth path escapes the public plane")
        depth_raw = np.load(depth_path)
        if s2_04.recomputed_frame_digest(public, record, depth_raw) != record["frame_digest"]:
            raise ValueError(f"frame {index}: the rgb/depth bytes do not reproduce the frame digest")
        pose = cache_runner.causal_pose(record, code_commit=job["episode_commit"], policy=job["pose_policy"])
        private_record, labels = s2_04.load_private_frame(raw, index)
        if private_record.get("observation_index") != index or private_record.get("frame_digest") != record["frame_digest"]:
            raise ValueError(f"private record {index} does not name the public frame")
        cache_frame = cache_runner.load_cache_frame(Path(job["frame_paths"][index - job["start"]]))
        if cache_frame.get("frame_digest") != record["frame_digest"]:
            raise ValueError(f"cache frame {index} does not name the public frame")
        masks = cache_runner.read_masks_file(cache / f"{index:04d}{cache_runner.MASK_FILE_SUFFIX}")
        admitted = ep.admitted_labels(labels, masks["masks"], [row["mask_sha256"] for row in cache_frame["fragments"]],
                                      fc.mask_sha256_of)
        depth = depth_raw.astype(np.float32)
        frame_rows, frame_counts, frame_windows = ep.frame_region_rows(
            index, labels, ev.object_of_label(private_record), admitted,
            depth_ok=lambda mask: core.passes_depth_rule(mask, depth, record["intrinsics"], pose, geometry_cfg),
            truth=job["truths"][index - job["start"]], asset_of=job["asset_of"])
        rows.extend(frame_rows)
        counts.append(frame_counts)
        windows.update(frame_windows)
        poses[str(index)] = {"position_m": list(pose["position_m"]), "quaternion_xyzw": list(pose["quaternion_xyzw"])}
    return {"rows": rows, "counts": counts, "windows": windows, "poses": poses}


def region_phase(task: dict[str, Any]) -> dict[str, Any]:
    """Phase 1 of one episode: verify the sealed cache, run the truth tracker, build the region table."""

    import lean_s1_03_cache as cache_runner
    import lean_s1_04_diagnostics as diag
    import lean_s2_04_evaluate_episode as s2_04
    from vsmt import lean_frontend_cache as fc
    from vsmt import lean_object_geometry as og

    started = time.time()
    out_dir = Path(task["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {"phase": "regions", "episode_id": task["episode_id"], "code_commit": task["commit"],
                               "started_utc": common.utc_now(), "frame_workers": task.get("frame_workers", 1)}
    try:
        paths = task["paths"]
        raw, cache, geometry = Path(paths["raw"]), Path(paths["cache"]), Path(paths["geometry"])
        seal, frame_paths = s2_04.verify_cache_episode(cache, task["descriptor_asset_sha256s"],
                                                       mask_source=fc.MASK_SOURCE_INSTANCE)
        count = len(frame_paths)
        public_count = len(list((raw / "public").glob("*.frame.json")))
        if public_count != count or count != int(task["expected_frames"]):
            raise ValueError(f"frames: cache {count}, public {public_count}, raw report {task['expected_frames']}")
        table = og.validate_geometry_table(common.load_json(geometry / og.TABLE_FILE_NAME))
        executed, window = diag.cache_runner_read_interventions(raw / "provenance")
        tracker = og.EpisodeTruthTracker(table, executed_interventions=executed, window=window)
        truths = []
        for index in range(count):
            truths.append(tracker.update(index, common.load_json(raw / "private" / f"{index:04d}.frame.json")))
        base = {"raw": str(raw), "cache": str(cache), "episode_commit": str(common.load_json(raw / "receipt.json")["code_commit"]),
                "pose_policy": common.load_json(cache_runner.CONTRACT_PATH)["public_pose_correction"],
                "asset_of": {row["object_id"]: row["asset_id"] for row in table["objects"]}}
        workers = max(1, int(task.get("frame_workers", 1)))
        bounds = np.linspace(0, count, min(count, workers * 4) + 1).astype(int).tolist()
        jobs = [{**base, "start": a, "stop": b, "frame_paths": [str(p) for p in frame_paths[a:b]], "truths": truths[a:b]}
                for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
        if workers > 1:
            from multiprocessing import get_context
            with get_context("fork" if hasattr(os, "fork") else "spawn").Pool(workers) as pool:
                parts = pool.map(_frame_chunk, jobs)
        else:
            parts = [_frame_chunk(job) for job in jobs]
        regions = [row for part in parts for row in part["rows"]]
        core.validate_regions(regions)
        payload = {
            "episode_id": task["episode_id"], "frames": count, "episode_seal_sha256": seal["payload_sha256"],
            "regions": regions, "windows": {k: v for part in parts for k, v in part["windows"].items()},
            "poses": {k: v for part in parts for k, v in part["poses"].items()},
            "counts": ep.merge_counts([c for part in parts for c in part["counts"]]),
            "moved_after": ep.moved_after(executed, window), "window": window,
        }
        common.write_json_gz(out_dir / "regions.json.gz", payload)
        receipt.update({"status": "succeeded", "frames": count, "regions": len(regions),
                        "admitted": sum(1 for row in regions if row["admitted"]),
                        "outputs": {"regions.json.gz": common.file_sha256(out_dir / "regions.json.gz")}})
    except Exception as exc:  # noqa: BLE001  (the receipt keeps the failure; nothing is retried silently)
        receipt.update({"status": "failed", "reason": type(exc).__name__,
                        "detail": (str(exc) + " | " + traceback.format_exc()[-800:])[:1600]})
    receipt.update({"wall_seconds": round(time.time() - started, 1), "worker_pid": os.getpid(), "peak_rss_mib": peak_rss_mib()})
    common.write_json(out_dir / "regions_receipt.json", receipt)
    return receipt


# --------------------------------------------------------------------------
# phase 2: encode (one GPU process, data-loader workers)
# --------------------------------------------------------------------------

def _identity(item: Any) -> Any:
    return item


class FrameInputs:
    """Loader items of one episode: the preprocessed frame, region masks, crop inputs and cached descriptors."""

    def __init__(self, raw: str, cache: str, plan: dict[int, dict[str, list[str]]], windows: dict[str, dict[str, int]],
                 config: Any, *, read_cached: bool) -> None:
        self.raw, self.cache, self.plan, self.windows = Path(raw), Path(cache), plan, windows
        self.frames = sorted(plan)
        self.config = config
        self.read_cached = read_cached

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, position: int) -> dict[str, Any]:
        import lean_s1_03_cache as cache_runner
        import lean_s2_04_evaluate_episode as s2_04
        from PIL import Image

        from vsmt import lean_frontend_cache as fc
        from vsmt.l1_entities import preprocess_dinov2_rgb

        frame = self.frames[position]
        entry = self.plan[frame]
        public = self.raw / "public"
        record = common.load_json(public / f"{frame:04d}.frame.json")
        rgb_path = public / record["rgb_path"]
        if rgb_path.parent.resolve() != public.resolve():
            raise ValueError(f"frame {frame}: rgb path escapes the public plane")
        with Image.open(rgb_path) as image:
            rgb = np.asarray(image, dtype=np.uint8)
        private_record, labels = s2_04.load_private_frame(self.raw, frame)
        if private_record.get("frame_digest") != record["frame_digest"]:
            raise ValueError(f"private record {frame} does not name the public frame")
        masks = {ref: np.ascontiguousarray(labels == ep.parse_ref(ref)[1]) for ref in entry["full"]}
        rings = set(entry["ring"])
        crops = {}
        for ref in entry["crop"]:
            item = ep.crop_inputs(rgb, masks[ref], self.windows[ref], with_ring=ref in rings)
            crops[ref] = {"input": preprocess_dinov2_rgb(item["rgb"], self.config), "mask": item["mask"], "ring": item["ring"]}
        cached = {}
        if self.read_cached:
            cache_frame = cache_runner.load_cache_frame(self.cache / f"{frame:04d}{cache_runner.FRAME_FILE_SUFFIX}")
            stack = cache_runner.read_masks_file(self.cache / f"{frame:04d}{cache_runner.MASK_FILE_SUFFIX}")
            fragments = cache_frame["fragments"]
            admitted = ep.admitted_labels(labels, stack["masks"], [row["mask_sha256"] for row in fragments], fc.mask_sha256_of)
            by_label = {label: fragments[n]["descriptor_vitb14"] for n, label in enumerate(admitted)}
            for ref in entry["full"]:
                label = ep.parse_ref(ref)[1]
                if label in by_label:
                    cached[ref] = np.asarray(by_label[label], dtype=np.float64)
        return {"frame": frame, "full": preprocess_dinov2_rgb(rgb, self.config), "masks": masks, "crops": crops,
                "cached": cached}


class Encoder:
    """The frozen DINOv2 ViT-B/14 (reviewed D-218 loading path: hub constructor, weights only, strict, eval, no grad)."""

    def __init__(self, repository: str, checkpoint: str, *, device: str, protocol: dict[str, Any]) -> None:
        import torch

        spec = protocol["inputs"]["dinov2"]
        head = common.git("rev-parse", "HEAD", cwd=Path(repository))
        if head != spec["repository_commit"] or common.git("status", "--porcelain", "--untracked-files=no", cwd=Path(repository)):
            raise common.EntryRefusal(f"dinov2 repository at {head[:12]} or modified; registered {spec['repository_commit'][:12]}")
        size, digest = Path(checkpoint).stat().st_size, common.file_sha256(checkpoint)
        if size != int(spec["checkpoint_bytes"]) or digest != spec["checkpoint_sha256"]:
            raise common.EntryRefusal(f"dinov2 ViT-B/14 checkpoint does not match the registry ({size} bytes, {digest[:16]})")
        if device == "cuda" and not torch.cuda.is_available():
            raise common.EntryRefusal("cuda requested but unavailable")
        if repository not in sys.path:
            sys.path.insert(0, repository)
        from dinov2.hub import backbones

        model = backbones.dinov2_vitb14(pretrained=False)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        self.model = model.requires_grad_(False).eval().to(device)
        self.torch, self.device = torch, device
        self.checkpoint = {"sha256": digest, "bytes": size, "repository_commit": head}
        self.calls = 0
        self.images = 0
        self.seconds = 0.0

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        torch = self.torch
        started = time.time()
        with torch.inference_mode():
            features = self.model.forward_features(torch.from_numpy(np.ascontiguousarray(batch)).to(self.device))
        tokens = features["x_norm_patchtokens"].detach().to("cpu", torch.float32).numpy()
        if tokens.shape != (batch.shape[0], 256, 768) or not np.isfinite(tokens).all():
            raise ValueError(f"DINOv2 patch tokens must be finite with shape {(batch.shape[0], 256, 768)}")
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.calls += 1
        self.images += int(batch.shape[0])
        self.seconds += time.time() - started
        return tokens.reshape(batch.shape[0], 16, 16, 768)

    def peak_reserved_mib(self) -> float | None:
        return round(self.torch.cuda.max_memory_reserved() / 2 ** 20, 1) if self.device == "cuda" else None


def _loader(dataset: FrameInputs, workers: int):
    if workers <= 0:
        return (dataset[i] for i in range(len(dataset)))
    from torch.utils.data import DataLoader

    return DataLoader(dataset, batch_size=None, shuffle=False, num_workers=workers, collate_fn=_identity,
                      prefetch_factor=4, persistent_workers=False)


def encode_phase(task: dict[str, Any], encoder: Encoder, *, loader_workers: int, batch_size: int,
                 all_admitted: bool) -> dict[str, Any]:
    """Phase 2 of one episode: sample the pairs, encode the needed regions, pool F, C and the rings."""

    import lean_s1_03_cache as cache_runner

    started = time.time()
    out_dir = Path(task["out"])
    receipt: dict[str, Any] = {"phase": "encode", "episode_id": task["episode_id"], "code_commit": task["commit"],
                               "started_utc": common.utc_now(), "loader_workers": loader_workers, "batch_size": batch_size}
    try:
        table = common.load_json_gz(out_dir / "regions.json.gz")
        regions = table["regions"]
        by_ref = {row["ref"]: row for row in regions}
        sampled = ep.sample_episode(regions, episode_id=task["episode_id"], moved=table["moved_after"])
        pairs = [pair for stratum in ep.STRATA_SAMPLED for pair in sampled[stratum]["pairs"]]
        needed = core.needed_fragments(pairs)
        extra = sorted(row["ref"] for row in regions if row["admitted"]) if all_admitted else []
        plan = ep.encode_plan(needed, by_ref, windows=table["windows"], extra_full_frame=extra)
        config = cache_runner.descriptor_configs(cache_runner.frozen_frontend())["vitb14"]
        dataset = FrameInputs(task["paths"]["raw"], task["paths"]["cache"], plan, table["windows"], config, read_cached=True)
        descriptors: dict[str, dict[str, Any]] = {"F": {}, "C": {}, "ring_F": {}, "ring_C": {}}
        cached: dict[str, np.ndarray] = {}
        images_before, seconds_before = encoder.images, encoder.seconds
        pool_seconds = 0.0
        for item, full, crops in ep.encode_frame_groups(_loader(dataset, loader_workers), encoder, batch_size=batch_size):
            mark = time.time()
            pooled = ep.pooled_descriptors(full, crops, masks=item["masks"], crops=item["crops"], windows=table["windows"],
                                           plan=plan[item["frame"]], c_refs=needed["descriptor"], config=config)
            for name in descriptors:
                descriptors[name].update(pooled[name])
            cached.update(item["cached"])
            pool_seconds += time.time() - mark
        e1 = core.check_e1({ref: descriptors["F"][ref] for ref in cached}, cached) if cached else None
        # The trial (all_admitted) applies the full amended E1; later episodes stop only below the minimum cosine.
        if e1 is not None and not (e1["passed"] if all_admitted else e1["passed_minimum"]):
            raise ValueError(f"E1 running check failed: minimum cosine {e1['minimum_cosine']:.6f} at {e1['worst_fragment']}, "
                             f"share >= {e1['thresholds']['tight_cosine']} {e1['tight_share']:.4f}")
        leakage = {ref: core.context_leakage(ref, {"F": descriptors["F"], "C": {k: v for k, v in descriptors["C"].items() if v is not None}},
                                             {"F": descriptors["ring_F"], "C": descriptors["ring_C"]})
                   for ref in sorted(needed["ring"])}
        refs = sorted(needed["descriptor"] | set(extra))
        c_missing = sorted(ref for ref in needed["descriptor"] if descriptors["C"].get(ref) is None)
        np.savez(out_dir / "descriptors.npz", refs=np.asarray(refs),
                 F=np.stack([descriptors["F"][ref] for ref in refs]).astype(np.float32),
                 C=np.stack([descriptors["C"][ref] if descriptors["C"].get(ref) is not None else np.full(768, np.nan, np.float32)
                             for ref in refs]).astype(np.float32))
        common.write_json_gz(out_dir / "pairs.json.gz", {stratum: sampled[stratum] for stratum in ep.STRATA_SAMPLED})
        crop_failures: dict[str, int] = {}
        for ref in c_missing:
            crop_failures[by_ref[ref]["bin"]] = crop_failures.get(by_ref[ref]["bin"], 0) + 1
        summary = {
            "episode_id": task["episode_id"], "pairs": {s: len(sampled[s]["pairs"]) for s in ep.STRATA_SAMPLED},
            "sampling_counts": {s: sampled[s]["counts"] for s in ep.STRATA_SAMPLED},
            "needed_regions": len(needed["descriptor"]), "anchors_with_ring": len(needed["ring"]),
            "full_frame_passes": len(plan), "crop_passes": sum(len(entry["crop"]) for entry in plan.values()),
            "crop_support_insufficient": {"regions": len(c_missing), "per_bin": dict(sorted(crop_failures.items()))},
            "e1": e1, "e1_scope": "every admitted fragment" if all_admitted else "admitted fragments among the needed regions",
            "leakage": leakage,
        }
        common.write_json(out_dir / "encode.json", summary)
        images = encoder.images - images_before
        gpu = encoder.seconds - seconds_before
        receipt.update({"status": "succeeded", "frames_encoded": len(plan), "images": images,
                        "gpu_seconds": round(gpu, 1), "pool_seconds": round(pool_seconds, 1),
                        "peak_vram_reserved_mib": encoder.peak_reserved_mib(),
                        "outputs": {name: common.file_sha256(out_dir / name) for name in OUTPUTS["encode"]}})
    except Exception as exc:  # noqa: BLE001
        receipt.update({"status": "failed", "reason": type(exc).__name__,
                        "detail": (str(exc) + " | " + traceback.format_exc()[-800:])[:1600]})
    receipt.update({"wall_seconds": round(time.time() - started, 1), "peak_rss_mib": peak_rss_mib()})
    common.write_json(out_dir / "encode_receipt.json", receipt)
    return receipt


# --------------------------------------------------------------------------
# phase 3: score (CPU)
# --------------------------------------------------------------------------

def projector_for(reid_head: str, device: str = "cpu"):
    from vsmt import lean_assignment as la
    from vsmt import lean_frontend_cache as fc
    from vsmt import lean_runner as lr

    payload = common.load_json(reid_head)
    return lr.descriptor_projector(payload, expected_sha256=la.reid_weights_sha256_for(fc.MASK_SOURCE_INSTANCE),
                                   device=device), payload["sha256"]


def score_phase(task: dict[str, Any]) -> dict[str, Any]:
    """Phase 3 of one episode: project, score every pair under the five schemes, store the columns."""

    started = time.time()
    out_dir = Path(task["out"])
    receipt: dict[str, Any] = {"phase": "score", "episode_id": task["episode_id"], "code_commit": task["commit"],
                               "started_utc": common.utc_now()}
    try:
        table = common.load_json_gz(out_dir / "regions.json.gz")
        sampled = common.load_json_gz(out_dir / "pairs.json.gz")
        encoded = common.load_json(out_dir / "encode.json")
        with np.load(out_dir / "descriptors.npz") as stored:
            refs = [str(ref) for ref in stored["refs"]]
            f_rows, c_rows = stored["F"], stored["C"]
        descriptors = {"F": {ref: f_rows[n] for n, ref in enumerate(refs)},
                       "C": {ref: (None if np.isnan(c_rows[n]).any() else c_rows[n]) for n, ref in enumerate(refs)}}
        projector, reid_sha = projector_for(task["reid_head"])
        vectors = core.scheme_vectors(descriptors, projector)
        poses = {int(k): v for k, v in table["poses"].items()}
        rows: list[dict[str, Any]] = []
        dropped = {}
        for stratum in ep.STRATA_SAMPLED:
            scored = core.score_pairs(sampled[stratum]["pairs"], vectors, house=task["episode_id"])
            ep.attach_pose_differences(scored["rows"], poses)
            rows.extend(scored["rows"])
            dropped[stratum] = scored["dropped_missing_descriptor"]
        columns, anchors = cols.rows_to_columns(rows)
        np.savez_compressed(out_dir / "scores.npz", anchors=np.asarray(anchors), **columns)
        largest = ep.largest_view(table["regions"], table["counts"]["below_32_largest"])
        summary = {
            "episode_id": task["episode_id"], "house": task["episode_id"], "rows": len(rows),
            "dropped_missing_descriptor": dropped, "reid_weights_sha256": reid_sha,
            "descriptive": core.descriptive_counts(largest, {k: v for k, v in table["counts"]["masks_per_bin"].items()}),
            "components_per_bin": table["counts"]["components_per_bin"],
            "crop_support_insufficient": encoded["crop_support_insufficient"], "e1": encoded["e1"],
            "leakage": {f"{task['episode_id']}|{ref}": value for ref, value in encoded["leakage"].items()},
            "sampling_counts": encoded["sampling_counts"],
        }
        common.write_json(out_dir / "episode.json", summary)
        receipt.update({"status": "succeeded", "rows": len(rows),
                        "outputs": {name: common.file_sha256(out_dir / name) for name in OUTPUTS["score"]}})
    except Exception as exc:  # noqa: BLE001
        receipt.update({"status": "failed", "reason": type(exc).__name__,
                        "detail": (str(exc) + " | " + traceback.format_exc()[-800:])[:1600]})
    receipt.update({"wall_seconds": round(time.time() - started, 1), "worker_pid": os.getpid(), "peak_rss_mib": peak_rss_mib()})
    common.write_json(out_dir / "score_receipt.json", receipt)
    return receipt


# --------------------------------------------------------------------------
# subcommands
# --------------------------------------------------------------------------

def cmd_fetch_list(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    episodes, frames = sample(protocol, extended=args.extended)
    t3 = protocol["inputs"]["T3"]
    selects = boundary.fetch_selects(episodes, split=t3["split"], kinds=t3["kinds"])
    say(f"P2-dev{' + extension' if args.extended else ''}: {len(episodes)} episodes, {sum(frames.values())} frames "
        f"({episodes[0]} .. {episodes[-1]})")
    print(f"python ops/vsmt/hf_fetch.py --repo {t3['repo']} --repo-type {t3['repo_type']} --revision {t3['revision']} "
          f"--dest {args.data_root} --select {' '.join(selects)}")
    print(protocol["inputs"]["T0_addendum"]["fetch_command"].replace("<data root>", str(args.data_root)))
    spec = protocol["inputs"]["dinov2"]
    print(f"# DINOv2 ViT-B/14: {spec['checkpoint_url']} (sha256 {spec['checkpoint_sha256']}, {spec['checkpoint_bytes']} bytes); "
          f"repository commit {spec['repository_commit']}")
    if args.write:
        common.write_json(args.write, {"episodes": episodes, "frames": frames, "selects": selects})
    return 0


def _tasks(protocol: dict[str, Any], args: argparse.Namespace, episodes: list[str], frames: dict[str, int],
           commit: str) -> list[dict[str, Any]]:
    sha = descriptor_asset_sha256s()
    reid = str(Path(args.reid_head) if args.reid_head else Path(args.data_root) / protocol["inputs"]["restore"]["reid_head"])
    common.refuse_paths([reid], reader=READER)
    return [{"episode_id": e, "paths": episode_paths(protocol, Path(args.data_root), e), "expected_frames": frames[e],
             "out": str(Path(args.out) / "episodes" / e), "commit": commit, "descriptor_asset_sha256s": sha,
             "reid_head": reid} for e in episodes]


def cmd_trial(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    state = common.code_state()
    episodes, frames = sample(protocol, extended=False)
    episode = args.episode_id or episodes[0]
    if episode not in episodes:
        raise common.EntryRefusal(f"{episode} is not a P2-dev episode")
    task = _tasks(protocol, args, [episode], frames, state["commit"])[0]
    task["out"] = str(Path(args.out) / "trial" / episode)
    info = common.resources()
    workers = common.cpu_workers(info)
    say(f"trial on {episode} ({frames[episode]} frames), region workers {workers}, loader workers {workers}")
    task["frame_workers"] = workers
    regions = region_phase(task)
    if regions["status"] != "succeeded":
        say(f"regions failed: {regions.get('detail', '')[:400]}")
        return 1
    encoder = Encoder(args.dinov2_repository, args.dinov2_checkpoint, device=args.device, protocol=protocol)
    encoded = encode_phase(task, encoder, loader_workers=workers, batch_size=args.batch_size, all_admitted=True)
    if encoded["status"] != "succeeded":
        say(f"encode failed: {encoded.get('detail', '')[:400]}")
        return 1
    scored = score_phase(task)
    detail = common.load_json(Path(task["out"]) / "encode.json")
    total_frames = sum(frames.values())
    scale = total_frames / frames[episode]
    report = {
        "step": "P2-01b", "episode_id": episode, "code": state, "written_utc": common.utc_now(),
        "e1": detail["e1"], "e1_scope": detail["e1_scope"],
        "timing": {"region_wall_s": regions["wall_seconds"], "encode_wall_s": encoded["wall_seconds"],
                   "gpu_s": encoded["gpu_seconds"], "score_wall_s": scored["wall_seconds"],
                   "images": encoded["images"], "full_frame_passes": detail["full_frame_passes"],
                   "crop_passes": detail["crop_passes"],
                   "crop_passes_per_frame": detail["crop_passes"] / max(1, detail["full_frame_passes"]),
                   "peak_vram_reserved_mib": encoded["peak_vram_reserved_mib"]},
        "prediction_for_p2_dev": {
            "frames": total_frames, "scale": round(scale, 2),
            "encode_wall_h": round(encoded["wall_seconds"] * scale / 3600, 2),
            "region_cpu_h_single_worker": round(regions["wall_seconds"] * workers * scale / 3600, 2),
            "score_cpu_h_single_worker": round(scored["wall_seconds"] * scale / 3600, 2),
            "note": "E1 extends the trial's full-frame pooling to every admitted fragment, so the run encodes no more per frame"},
        "workers": {"resources": info, "region_frame_workers": workers, "loader_workers": workers, "batch_size": args.batch_size},
        "pairs": detail["pairs"], "crop_support_insufficient": detail["crop_support_insufficient"],
        "score_status": scored["status"],
    }
    common.write_json(Path(args.out) / "trial.json", report)
    passed = bool(detail["e1"] and detail["e1"]["passed"])
    e1_text = (f"minimum cosine {detail['e1']['minimum_cosine']:.6f}, share >= 0.9999 {detail['e1']['tight_share']:.4f} "
               f"over {detail['e1']['fragments']} admitted fragments"
               if detail["e1"] else "no admitted fragment")
    say(f"E1 {'passed' if passed else 'FAILED'}: {e1_text}; crop passes per frame "
        f"{report['timing']['crop_passes_per_frame']:.1f}; predicted encode {report['prediction_for_p2_dev']['encode_wall_h']} h")
    return 0 if passed and scored["status"] == "succeeded" else 3


def _phase_done(out: Path, phase: str) -> bool:
    return common.receipt_succeeded(out / f"{phase}_receipt.json", OUTPUTS[phase])


def _prepare(out: Path, phase: str, *, retry_failed: bool) -> bool:
    """True when the phase should run; a failed receipt blocks unless --retry-failed (then it is moved aside)."""

    if _phase_done(out, phase):
        return False
    receipt = out / f"{phase}_receipt.json"
    if receipt.is_file():
        if not retry_failed:
            return False
        common.keep_failed_receipt(receipt)
    return True


def cmd_run(args: argparse.Namespace) -> int:
    from multiprocessing import get_context

    protocol = load_protocol()
    state = common.code_state()
    if state["dirty"] and not args.allow_dirty:
        raise common.EntryRefusal("tracked files differ from HEAD; commit first (or --allow-dirty for a dry check)")
    trial_path = Path(args.out) / "trial.json"
    if not trial_path.is_file():
        raise common.EntryRefusal("no trial.json: run the P2-01b trial first")
    trial = common.load_json(trial_path)
    if not (trial.get("e1") or {}).get("passed") or trial["code"]["commit"] != state["commit"]:
        raise common.EntryRefusal(f"trial.json must record E1 passed at {state['commit'][:12]} "
                                  f"(found {str(trial['code']['commit'])[:12]}, E1 {(trial.get('e1') or {}).get('passed')})")
    episodes, frames = sample(protocol, extended=args.extended)
    tasks = _tasks(protocol, args, episodes, frames, state["commit"])
    info = common.resources()
    cpu = common.cpu_workers(info)
    run_log: dict[str, Any] = {"step": "P2-01c", "code": state, "started_utc": common.utc_now(), "extended": args.extended,
                               "episodes": episodes, "resources": info, "phases": {}}
    context = get_context("fork" if hasattr(os, "fork") else "spawn")

    def cpu_phase(phase: str, function: Any, per_worker_gib: float) -> list[dict[str, Any]]:
        todo = [task for task in tasks if _prepare(Path(task["out"]), phase, retry_failed=args.retry_failed)
                and all(_phase_done(Path(task["out"]), p) for p in PHASES[:PHASES.index(phase)])]
        memory = common.memory_workers(info, reserve_gib=RESERVE_GIB, per_worker_gib=per_worker_gib)
        workers = max(1, min(cpu, memory or cpu, len(todo) or 1))
        order = sorted(todo, key=lambda task: -frames[task["episode_id"]])  # largest episode first
        run_log["phases"][phase] = {"requested_workers": cpu, "memory_cap": memory, "workers": workers, "tasks": len(todo),
                                    "order": "largest episode first", "per_worker_gib_assumed": per_worker_gib}
        say(f"{phase}: {len(todo)} episodes on {workers} workers")
        if not todo:
            return []
        with context.Pool(workers) as pool:
            results = []
            for receipt in pool.imap_unordered(function, order):
                results.append(receipt)
                say(f"{phase} {receipt['episode_id']}: {receipt['status']} ({receipt['wall_seconds']} s) "
                    f"[{len(results)}/{len(todo)}]")
        return results

    cpu_phase("regions", region_phase, REGION_WORKER_GIB)
    todo = [task for task in tasks if _phase_done(Path(task["out"]), "regions")
            and _prepare(Path(task["out"]), "encode", retry_failed=args.retry_failed)]
    run_log["phases"]["encode"] = {"loader_workers": cpu, "gpu_processes": 1, "batch_size": args.batch_size, "tasks": len(todo),
                                   "order": "largest episode first"}
    if todo:
        encoder = Encoder(args.dinov2_repository, args.dinov2_checkpoint, device=args.device, protocol=protocol)
        for n, task in enumerate(sorted(todo, key=lambda task: -frames[task["episode_id"]]), start=1):
            receipt = encode_phase(task, encoder, loader_workers=cpu, batch_size=args.batch_size, all_admitted=False)
            say(f"encode {task['episode_id']}: {receipt['status']} ({receipt['wall_seconds']} s) [{n}/{len(todo)}]")
    cpu_phase("score", score_phase, SCORE_WORKER_GIB)
    status = {task["episode_id"]: {phase: _phase_done(Path(task["out"]), phase) for phase in PHASES} for task in tasks}
    run_log.update({"finished_utc": common.utc_now(), "status": status,
                    "complete": all(all(v.values()) for v in status.values())})
    common.write_json(Path(args.out) / ("run_receipt_extended.json" if args.extended else "run_receipt.json"), run_log)
    say(f"complete: {run_log['complete']} ({sum(all(v.values()) for v in status.values())}/{len(tasks)} episodes)")
    return 0 if run_log["complete"] else 1


E1_RUNNING_FAILURE = "E1 running check failed"


def registered_exclusions(protocol: dict[str, Any], episodes: list[str], out: Path) -> list[dict[str, Any]]:
    """The protocol's ``excluded_episodes`` that apply here, each checked against its own receipts.

    An exclusion is accepted only for a sampled episode whose regions phase succeeded and whose encode receipt failed
    with the E1 running check; every other incomplete episode still refuses the report, and an exclusion of a complete
    episode is refused too.  No episode is drawn in its place.
    """

    rows = []
    for entry in protocol.get("excluded_episodes", []):
        episode = entry["episode_id"]
        if episode not in episodes:
            continue
        receipt_path = out / episode / "encode_receipt.json"
        receipt = common.load_json(receipt_path) if receipt_path.is_file() else {}
        if not _phase_done(out / episode, "regions") or receipt.get("status") != "failed" \
                or not str(receipt.get("detail", "")).startswith(E1_RUNNING_FAILURE):
            raise common.EntryRefusal(f"{episode} is excluded for check E1, but its receipts do not show an E1 running failure")
        rows.append({**entry, "encode_receipt": {"code_commit": receipt["code_commit"],
                                                  "detail": str(receipt["detail"]).split(" | ")[0]}})
    return rows


def cmd_report(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    state = common.code_state()
    sampled_episodes, frames = sample(protocol, extended=args.extended)
    out = Path(args.out) / "episodes"
    excluded = registered_exclusions(protocol, sampled_episodes, out)
    excluded_ids = {row["episode_id"] for row in excluded}
    episodes = [e for e in sampled_episodes if e not in excluded_ids]
    missing = [e for e in episodes if not all(_phase_done(out / e, phase) for phase in PHASES)]
    if missing:
        raise common.EntryRefusal(f"{len(missing)} episodes incomplete (first: {missing[0]}); the report merges complete runs only")
    columns_by_house: dict[str, dict[str, np.ndarray]] = {}
    anchors_by_house: dict[str, list[str]] = {}
    leakage: dict[str, Any] = {}
    descriptive: dict[str, Any] = {"masks_per_bin": {}, "in_scope_objects": 0, "in_scope_objects_never_admitted": 0}
    crop_failures: dict[str, int] = {}
    e1 = []
    commits = set()
    for episode in sorted(episodes):  # merge order: episode ID
        with np.load(out / episode / "scores.npz") as stored:
            columns_by_house[episode] = {name: stored[name] for name in cols.column_names()}
            anchors_by_house[episode] = [str(ref) for ref in stored["anchors"]]
        summary = common.load_json(out / episode / "episode.json")
        leakage.update(summary["leakage"])
        for name, value in summary["descriptive"]["masks_per_bin"].items():
            descriptive["masks_per_bin"][name] = descriptive["masks_per_bin"].get(name, 0) + int(value)
        descriptive["in_scope_objects"] += summary["descriptive"]["in_scope_objects"]
        descriptive["in_scope_objects_never_admitted"] += summary["descriptive"]["in_scope_objects_never_admitted"]
        for name, value in summary["crop_support_insufficient"]["per_bin"].items():
            crop_failures[name] = crop_failures.get(name, 0) + int(value)
        if summary["e1"] is not None:
            e1.append({"episode_id": episode, "minimum_cosine": summary["e1"]["minimum_cosine"], "fragments": summary["e1"]["fragments"],
                       "below_tight": summary["e1"]["below_tight"]})
        for phase in PHASES:
            commits.add(common.load_json(out / episode / f"{phase}_receipt.json")["code_commit"])
    if len(commits) != 1:
        raise common.EntryRefusal(f"episodes were produced at {len(commits)} commits: {sorted(commits)}")
    descriptive["masks_per_bin"] = dict(sorted(descriptive["masks_per_bin"].items()))
    descriptive["share_never_admitted"] = (descriptive["in_scope_objects_never_admitted"] / descriptive["in_scope_objects"]
                                           if descriptive["in_scope_objects"] else None)
    summary_tables = cols.summarise_columns(columns_by_house)
    decision = core.pass_rule(summary_tables, extended=args.extended)
    report = {
        "schema_version": core.SCHEMA_VERSION, "step": "P2-01d", "decision_record": "D-225-P section P2-01",
        "code": state, "run_commit": sorted(commits)[0], "written_utc": common.utc_now(),
        "protocol_sha256": common.file_sha256(PROTOCOL_PATH), "extended": args.extended,
        "episodes": sorted(episodes), "frames": sum(frames[e] for e in episodes), "merge_order": "episode ID",
        "sampled_episodes": len(sampled_episodes), "excluded_episodes": excluded,
        "pass_rule": decision, "tables": summary_tables,
        "context_leakage": ep.leakage_summary(cols.anchor_groups(columns_by_house, anchors_by_house), leakage),
        "pose_difference": cols.pose_summary(columns_by_house),
        "descriptive": descriptive, "crop_support_insufficient_per_bin": dict(sorted(crop_failures.items())),
        "e1_running": {"episodes": len(e1), "minimum_cosine": min((row["minimum_cosine"] for row in e1), default=None),
                       "fragments": sum(row["fragments"] for row in e1), "below_tight": sum(row["below_tight"] for row in e1)},
        "status": {"implemented": True, "verified_by": "unit tests on synthetic fixtures; the run itself is the reading"},
    }
    common.write_json(args.export, report)
    say(f"decision: {decision['decision']['outcome']} (passing bins {decision['passing_bins']}); {len(episodes)} of "
        f"{len(sampled_episodes)} episodes ({len(excluded)} excluded); wrote {args.export}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common_args(p: argparse.ArgumentParser, *, gpu: bool) -> None:
        p.add_argument("--data-root", default="/root/autodl-tmp", help="the hf_fetch --dest")
        p.add_argument("--out", required=True, help="P2-01 output root (outside Git)")
        p.add_argument("--reid-head", default=None, help="default: <data root>/<restore.reid_head>")
        if gpu:
            p.add_argument("--dinov2-repository", required=True)
            p.add_argument("--dinov2-checkpoint", required=True)
            p.add_argument("--device", default="cuda")
            p.add_argument("--batch-size", type=int, default=64)

    p = sub.add_parser("fetch-list", help="P2-01a")
    p.add_argument("--data-root", default="/root/autodl-tmp")
    p.add_argument("--extended", action="store_true")
    p.add_argument("--write", default=None, help="also write the list as JSON")
    p.set_defaults(func=cmd_fetch_list)
    p = sub.add_parser("trial", help="P2-01b")
    common_args(p, gpu=True)
    p.add_argument("--episode-id", default=None, help="default: the first P2-dev episode")
    p.set_defaults(func=cmd_trial)
    p = sub.add_parser("run", help="P2-01c")
    common_args(p, gpu=True)
    p.add_argument("--extended", action="store_true", help="P2-dev plus the registered extension (only after the report says so)")
    p.add_argument("--retry-failed", action="store_true", help="move failed receipts aside and run those phases again")
    p.add_argument("--allow-dirty", action="store_true")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("report", help="P2-01d")
    p.add_argument("--out", required=True)
    p.add_argument("--extended", action="store_true")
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
