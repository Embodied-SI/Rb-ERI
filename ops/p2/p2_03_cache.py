#!/usr/bin/env python3
"""P2-03a (D-225-P3 items 2 and 4): build the MS and MS-F instance caches, check M1 and M3, strip a cache for M2.

Each phase runs in its own process, started by ``ops/p2/p2_03a.py`` as
``python -X utf8 ops/p2/p2_03_cache.py <phase> --tasks <file> --frozen-root <dea8c20 worktree> ...``.  The frozen
modules (``vsmt.*``, ``lean_s1_03_cache``, ``lean_s2_04_evaluate_episode``) come from the worktree; this checkout
supplies ``identity_revision`` only (``p2_02_job.frozen_paths``); a receipt fails if a frozen module was loaded from
elsewhere.

Phases, one task per (split, episode); per-episode receipts make every phase resumable:

  plan    (CPU pool)  the frozen reader verifies the frozen episode (every frame seal, the episode seal); per frame the
                      public frame digest is recomputed, the causal pose read, the instance-label regions split by the
                      two floors (``p2_03_admission.frame_regions`` checks that the >= 196 px regions are exactly the
                      frozen fragments) and the frozen depth rule applied to each region in [64, 196)
                      -> <work>/plan.json.gz
  encode  (one GPU process, spawn data-loader workers)  both frozen DINOv2 backbones (registry digests checked) encode
                      each frame with a small region once in full and once per crop; F and C pooled per descriptor set
                      exactly as P2-01 (``p2_01_episode.pooled_descriptors``); a crop failure drops the region for both
                      variants; the encoder guard (E1 on the frozen fragments of the same frames) stops the episode
                      below the registered minimum cosine -> <work>/descriptors.npz, <work>/encode.json
  write   (CPU pool, one task per variant)  one MS or MS-F frame per frozen frame (``ms_frame``), written as the frozen
                      builder writes (gzip level 6 JSON, packed masks), the frozen-format episode seal and receipt, and
                      ``p2_ms_seal.json``; written into ``<episode>.partial`` and renamed when complete
  check   (CPU pool, one task per variant)  M1 and M3 on every frame, re-read from disk; the frozen reader must accept
                      the cache and the MS seal must verify -> <work>/check_<variant>.json; exit 3 if any check fails
  strip   (one episode)  the MS cache with every small fragment removed (M2 input); its episode seal must equal the
                      frozen episode seal

Example task (abridged)::

  {"split": "validation", "episode_id": "procthor10k-0.1.2-train-00269", "frames": 3872,
   "raw": "/root/autodl-tmp/vsmt_outputs/s3-02-3f6ef1d/validation/procthor10k-0.1.2-train-00269",
   "frozen_cache": "/root/autodl-tmp/vsmt_caches/s3-02-instance-3f6ef1d/validation/procthor10k-0.1.2-train-00269",
   "caches": {"MS": "/root/autodl-tmp/p2_caches/p2-03a/MS/validation/procthor10k-0.1.2-train-00269", "MS-F": "..."},
   "work": "/root/autodl-tmp/p2_runs/p2-03a/cache/validation/procthor10k-0.1.2-train-00269", "commit": "..."}

Example outputs of one episode: plan.json.gz ``{"small": {"12": [{"label": 7, "digest": "...", "pixels": 97,
"depth_ok": true, "window": {...}, "full_frame": false}]}, "counts": {"small_regions": 2210, "depth_dropped": 4, ...}}``;
check_MS.json ``{"m1": {"frames": 3872, "identical": 3872, "failed": []}, "m3": {"pure": 3872, "failed": []},
"passed": true}``.

Readers refuse any path containing ``/test/`` or ``s3-05-run`` and any path a test-root marker covers.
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
from typing import Any, Callable

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_02_job as job  # noqa: E402  (frozen_paths, foreign_frozen_modules, peak_rss_mib; imports nothing frozen)

import numpy as np  # noqa: E402

SCHEMA_VERSION = "p2-03a-cache-v1"
READER = "p2_03_cache"
PHASES = ("plan", "encode", "write", "check", "strip")
PLAN_FILE = "plan.json.gz"
DESCRIPTOR_FILE = "descriptors.npz"
ENCODE_FILE = "encode.json"
PARTIAL_SUFFIX = ".partial"
STRIP_FILE = "p2_strip.json"
#: npz array names of the small-fragment descriptors per variant and set
ARRAY = {("MS", "vits14"): "MS_vits14", ("MS", "vitb14"): "MS_vitb14",
         ("MS-F", "vits14"): "MSF_vits14", ("MS-F", "vitb14"): "MSF_vitb14"}


def say(text: str) -> None:
    print(f"[p2-03a cache] {text}", flush=True)


def receipt_name(phase: str, variant: str | None = None) -> str:
    return f"{phase}_receipt.json" if variant is None else f"{phase}_{variant}_receipt.json"


def check_name(variant: str) -> str:
    return f"check_{variant}.json"


# --------------------------------------------------------------------------
# frozen modules (imported after frozen_paths)
# --------------------------------------------------------------------------

class Frozen:
    """The frozen modules and configuration one worker needs, loaded once per process."""

    def __init__(self) -> None:
        import lean_s1_03_cache as cache_runner
        import lean_s1_04_diagnostics as diag
        import lean_s2_04_evaluate_episode as s2_04
        from vsmt import lean_frontend_cache as fc

        import p2_common as common
        from identity_revision import p2_01_core as core
        from identity_revision import p2_01_episode as ep
        from identity_revision import p2_03_admission as adm

        self.cache_runner, self.diag, self.s2_04, self.fc = cache_runner, diag, s2_04, fc
        self.common, self.core, self.ep, self.adm = common, core, ep, adm
        frontend = cache_runner.frozen_frontend()
        self.geometry = cache_runner.geometry_config(frontend)
        self.descriptor_configs = cache_runner.descriptor_configs(frontend)
        self.pose_policy = common.load_json(cache_runner.CONTRACT_PATH)["public_pose_correction"]
        self.assets = diag.registered_descriptor_asset_sha256s()
        self.episode_commits: dict[str, str] = {}

    def public_frame(self, raw: Path, index: int) -> tuple[dict[str, Any], np.ndarray]:
        """The public record and its depth (float32), the frame digest recomputed from the bytes read (ruling 76)."""

        public = raw / "public"
        record = self.common.load_json(public / f"{index:04d}.frame.json")
        depth_path = public / record["depth_path"]
        if depth_path.parent.resolve() != public.resolve():
            raise ValueError(f"frame {index}: depth path escapes the public plane")
        depth_raw = np.load(depth_path)
        if self.s2_04.recomputed_frame_digest(public, record, depth_raw) != record["frame_digest"]:
            raise ValueError(f"frame {index}: the rgb/depth bytes do not reproduce the frame digest")
        return record, depth_raw.astype(np.float32)

    def private_frame(self, raw: Path, index: int, frame_digest: str) -> tuple[dict[str, Any], np.ndarray]:
        record, labels = self.s2_04.load_private_frame(raw, index)
        if record.get("observation_index") != index or record.get("frame_digest") != frame_digest:
            raise ValueError(f"private record {index} does not name the public frame")
        return record, labels

    def cache_frame(self, cache: Path, index: int) -> tuple[dict[str, Any], np.ndarray]:
        cr = self.cache_runner
        frame = cr.load_cache_frame(cache / f"{index:04d}{cr.FRAME_FILE_SUFFIX}")
        stack = cr.read_masks_file(cache / f"{index:04d}{cr.MASK_FILE_SUFFIX}")
        if stack["mask_sha256"] != [row["mask_sha256"] for row in frame["fragments"]]:
            raise ValueError(f"{cache.name} frame {index}: masks file and frame list different digests")
        return frame, stack["masks"]

    def pose(self, raw: Path, record: dict[str, Any]) -> dict[str, Any]:
        """The causal pose under the ruling-49 policy, keyed by the episode's generator commit (read once per episode)."""

        key = str(raw)
        if key not in self.episode_commits:
            self.episode_commits[key] = str(self.common.load_json(raw / "receipt.json")["code_commit"])
        return self.cache_runner.causal_pose(record, code_commit=self.episode_commits[key], policy=self.pose_policy)


_FROZEN: Frozen | None = None


def frozen() -> Frozen:
    global _FROZEN
    if _FROZEN is None:
        _FROZEN = Frozen()
    return _FROZEN


def _run_task(phase: str, function: Callable[[dict[str, Any]], dict[str, Any]], task: dict[str, Any],
              receipt_path: Path) -> dict[str, Any]:
    """Run one task, keep every failure in its receipt, check that the frozen modules came from the worktree."""

    started = time.time()
    receipt: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "phase": phase, "episode_id": task["episode_id"],
                               "split": task["split"], "variant": task.get("variant"), "code_commit": task["commit"],
                               "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "worker_pid": os.getpid()}
    try:
        receipt.update(function(task))
        foreign = job.foreign_frozen_modules(Path(task["frozen_root"]))
        if foreign:
            raise RuntimeError(f"frozen modules loaded from outside the worktree: {foreign[:5]}")
        receipt.setdefault("status", "succeeded")
    except Exception as exc:  # noqa: BLE001  (the receipt keeps the failure; nothing is retried silently)
        receipt.update({"status": "failed", "reason": type(exc).__name__,
                        "detail": (str(exc) + " | " + traceback.format_exc()[-1200:])[:2400]})
    receipt.update({"wall_seconds": round(time.time() - started, 1), "peak_rss_mib": job.peak_rss_mib()})
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    job.write_receipt(receipt_path, receipt)  # atomic, and independent of the frozen imports that may have failed
    return receipt


# --------------------------------------------------------------------------
# plan (CPU)
# --------------------------------------------------------------------------

def plan_episode(task: dict[str, Any]) -> dict[str, Any]:
    f = frozen()
    raw, cache, work = Path(task["raw"]), Path(task["frozen_cache"]), Path(task["work"])
    work.mkdir(parents=True, exist_ok=True)
    seal, frame_paths = f.s2_04.verify_cache_episode(cache, f.assets, mask_source=f.fc.MASK_SOURCE_INSTANCE)
    count = len(frame_paths)
    public_count = len(list((raw / "public").glob("*.frame.json")))
    if not count == public_count == int(task["frames"]):
        raise ValueError(f"frames: cache {count}, public {public_count}, registered {task['frames']}")
    small: dict[str, list[dict[str, Any]]] = {}
    counts = {"frames": count, "fragments_frozen": 0, "small_regions": 0, "depth_dropped": 0, "below_floor": 0,
              "full_frame_windows": 0, "frames_with_small": 0, "max_small_per_frame": 0}
    for index in range(count):
        record, depth = f.public_frame(raw, index)
        pose = f.pose(raw, record)
        private, labels = f.private_frame(raw, index, record["frame_digest"])
        frame = f.cache_runner.load_cache_frame(frame_paths[index])
        if frame["frame_digest"] != record["frame_digest"] or int(frame["tick"]) != index + 1:
            raise ValueError(f"cache frame {index} does not name the public frame")
        regions = f.adm.frame_regions(labels, list(private["object_id_to_entity_id"].values()),
                                      [row["mask_sha256"] for row in frame["fragments"]])
        rows = []
        for region in regions["small"]:
            ok = f.core.passes_depth_rule(region["mask"], depth, record["intrinsics"], pose, f.geometry)
            rows.append(f.adm.small_plan_row(region, depth_ok=ok))
        counts["fragments_frozen"] += len(regions["frozen"])
        counts["small_regions"] += len(rows)
        counts["depth_dropped"] += sum(1 for row in rows if not row["depth_ok"])
        counts["below_floor"] += int(regions["below_floor"])
        counts["full_frame_windows"] += sum(1 for row in rows if row["depth_ok"] and row["full_frame"])
        if rows:
            small[str(index)] = rows
            counts["frames_with_small"] += 1
            counts["max_small_per_frame"] = max(counts["max_small_per_frame"], len(rows))
    f.common.write_json_gz(work / PLAN_FILE, {"schema_version": SCHEMA_VERSION, "episode_id": task["episode_id"],
                                              "split": task["split"], "frames": count,
                                              "frozen_episode_seal_sha256": seal["payload_sha256"],
                                              "admission_sha256": f.adm.ADMISSION_SHA256, "small": small, "counts": counts})
    return {"frames": count, "counts": counts, "outputs": {PLAN_FILE: f.common.file_sha256(work / PLAN_FILE)}}


# --------------------------------------------------------------------------
# encode (one GPU process)
# --------------------------------------------------------------------------

class DualEncoder:
    """Both frozen DINOv2 backbones (reviewed D-218 loading path: hub constructor, weights only, strict, eval, no grad).

    ``encoder(batch)`` returns the two patch-token grids side by side, ``[B, 16, 16, 384 + 768]`` (vits14 first), so
    that ``p2_01_episode.encode_frame_groups`` batches one stack for both sets.
    """

    def __init__(self, repository: str, checkpoints: dict[str, str], *, device: str, spec: dict[str, Any]) -> None:
        import torch

        f = frozen()
        common = f.common
        head = common.git("rev-parse", "HEAD", cwd=Path(repository))
        if head != spec["repository_commit"] or common.git("status", "--porcelain", "--untracked-files=no", cwd=Path(repository)):
            raise common.EntryRefusal(f"dinov2 repository at {head[:12]} or modified; registered {spec['repository_commit'][:12]}")
        registry = {row["asset_id"]: row for row in common.load_json(common.ROOT / spec["registry"])["asset_registry"]}
        self.checkpoint: dict[str, Any] = {"repository_commit": head}
        for name in f.fc.DESCRIPTOR_SETS:
            registered = spec["checkpoints"][name]
            row = registry[registered["asset_id"]]
            if (row["sha256"], row["bytes"]) != (registered["sha256"], registered["bytes"]) or row["sha256"] != f.assets[name]:
                raise common.EntryRefusal(f"protocol and asset registry disagree on the {name} checkpoint")
            path = Path(checkpoints[name])
            size, digest = path.stat().st_size, common.file_sha256(path)
            if (digest, size) != (row["sha256"], row["bytes"]):
                raise common.EntryRefusal(f"dinov2 {name} checkpoint does not match the registry ({size} bytes, {digest[:16]})")
            self.checkpoint[name] = {"asset_id": row["asset_id"], "sha256": digest, "bytes": size}
        if device == "cuda" and not torch.cuda.is_available():
            raise common.EntryRefusal("cuda requested but unavailable")
        if repository not in sys.path:
            sys.path.insert(0, repository)
        from dinov2.hub import backbones

        self.models = {}
        for name in f.fc.DESCRIPTOR_SETS:
            model = getattr(backbones, f"dinov2_{name}")(pretrained=False)
            model.load_state_dict(torch.load(checkpoints[name], map_location="cpu", weights_only=True), strict=True)
            self.models[name] = model.requires_grad_(False).eval().to(device)
        self.dimensions = {name: int(f.fc.DESCRIPTOR_DIMENSIONS[name]) for name in f.fc.DESCRIPTOR_SETS}
        start, self.slices = 0, {}
        for name in f.fc.DESCRIPTOR_SETS:
            self.slices[name] = slice(start, start + self.dimensions[name])
            start += self.dimensions[name]
        self.width = start
        self.torch, self.device = torch, device
        self.images, self.seconds = 0, 0.0

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        torch = self.torch
        started = time.time()
        parts = []
        with torch.inference_mode():
            tensor = torch.from_numpy(np.ascontiguousarray(batch)).to(self.device)
            for name, model in self.models.items():
                tokens = model.forward_features(tensor)["x_norm_patchtokens"].detach().to("cpu", torch.float32).numpy()
                if tokens.shape != (batch.shape[0], 256, self.dimensions[name]) or not np.isfinite(tokens).all():
                    raise ValueError(f"DINOv2 {name} patch tokens must be finite with shape {(batch.shape[0], 256, self.dimensions[name])}")
                parts.append(tokens)
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.images += int(batch.shape[0])
        self.seconds += time.time() - started
        return np.concatenate(parts, axis=-1).reshape(batch.shape[0], 16, 16, self.width)

    def peak_reserved_mib(self) -> float | None:
        return round(self.torch.cuda.max_memory_reserved() / 2 ** 20, 1) if self.device == "cuda" else None


def _identity(item: Any) -> Any:
    return item


class FrameItems:
    """Loader items of one episode: the preprocessed frame, the small regions' masks and crops, the frozen fragments."""

    def __init__(self, raw: str, cache: str, plan: dict[int, list[dict[str, Any]]]) -> None:
        self.raw, self.cache, self.plan = raw, cache, plan
        self.frames = sorted(plan)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, position: int) -> dict[str, Any]:
        from PIL import Image

        from vsmt.l1_entities import preprocess_dinov2_rgb

        f = frozen()
        config = f.descriptor_configs["vitb14"]  # the preprocessing reads only the image size; both sets share it
        index = self.frames[position]
        raw = Path(self.raw)
        public = raw / "public"
        record = f.common.load_json(public / f"{index:04d}.frame.json")
        rgb_path = public / record["rgb_path"]
        if rgb_path.parent.resolve() != public.resolve():
            raise ValueError(f"frame {index}: rgb path escapes the public plane")
        with Image.open(rgb_path) as image:
            rgb = np.asarray(image, dtype=np.uint8)
        _, labels = f.private_frame(raw, index, record["frame_digest"])
        masks, crops, windows = {}, {}, {}
        for row in self.plan[index]:
            ref = f.ep.region_ref(index, row["label"])
            mask = np.ascontiguousarray(labels == row["label"])
            if f.fc.mask_sha256_of(mask) != row["digest"]:
                raise ValueError(f"frame {index}: region {row['label']} no longer has its planned digest")
            masks[ref], windows[ref] = mask, row["window"]
            if not row["full_frame"]:
                item = f.ep.crop_inputs(rgb, mask, row["window"], with_ring=False)
                crops[ref] = {"input": preprocess_dinov2_rgb(item["rgb"], config), "mask": item["mask"], "ring": None}
        frame, frozen_masks = f.cache_frame(Path(self.cache), index)
        cached = [{"fragment_id": row["fragment_id"], "mask": frozen_masks[n],
                   **{name: np.asarray(row[f"descriptor_{name}"], dtype=np.float64) for name in f.fc.DESCRIPTOR_SETS}}
                  for n, row in enumerate(frame["fragments"])]
        return {"frame": index, "full": preprocess_dinov2_rgb(rgb, config), "masks": masks, "crops": crops,
                "windows": windows, "cached": cached}


def _loader(dataset: FrameItems, workers: int) -> Any:
    if workers <= 0:
        return (dataset[i] for i in range(len(dataset)))
    from torch.utils.data import DataLoader

    # spawn, never fork: a worker forked after the CUDA/DINOv2 load can deadlock (P2-01c, d7840c3)
    return DataLoader(dataset, batch_size=None, shuffle=False, num_workers=workers, collate_fn=_identity,
                      prefetch_factor=4, persistent_workers=False, multiprocessing_context="spawn")


def encode_episode(task: dict[str, Any], encoder: DualEncoder, *, loader_workers: int, batch_size: int,
                   guard: float) -> dict[str, Any]:
    f = frozen()
    work = Path(task["work"])
    table = f.common.load_json_gz(work / PLAN_FILE)
    plan = {int(k): [row for row in rows if row["depth_ok"]] for k, rows in table["small"].items()}
    plan = {k: rows for k, rows in plan.items() if rows}
    refs: list[str] = []
    out: dict[str, dict[str, list]] = {key: {} for key in ARRAY}
    reasons: dict[str, str] = {}
    recomputed: dict[str, dict[str, np.ndarray]] = {name: {} for name in f.fc.DESCRIPTOR_SETS}
    cached: dict[str, dict[str, np.ndarray]] = {name: {} for name in f.fc.DESCRIPTOR_SETS}
    images_before, gpu_before = encoder.images, encoder.seconds
    pool_seconds = 0.0
    dataset = FrameItems(task["raw"], task["frozen_cache"], plan)
    for item, full, crop_tokens in f.ep.encode_frame_groups(_loader(dataset, loader_workers), encoder, batch_size=batch_size):
        mark = time.time()
        frame_refs = sorted(item["masks"])
        pooled_by_set = {}
        for name, cut in encoder.slices.items():
            config = f.descriptor_configs[name]
            grid = np.ascontiguousarray(full[..., cut])
            crops = {ref: np.ascontiguousarray(tokens[..., cut]) for ref, tokens in crop_tokens.items()}
            pooled_by_set[name] = f.ep.pooled_descriptors(
                grid, crops, masks=item["masks"], crops=item["crops"], windows=item["windows"],
                plan={"full": frame_refs, "crop": sorted(item["crops"]), "ring": []}, c_refs=set(frame_refs), config=config)
            for row in item["cached"]:  # the encoder guard: E1 on the frozen fragments of this frame
                key = f"{item['frame']:04d}|{row['fragment_id']}"
                recomputed[name][key] = f.core.pool_floor_free(grid, row["mask"], config)
                cached[name][key] = row[name]
        for ref in frame_refs:
            chosen = f.adm.small_descriptors({name: {"F": pooled_by_set[name]["F"][ref], "C": pooled_by_set[name]["C"][ref]}
                                              for name in f.fc.DESCRIPTOR_SETS})
            refs.append(ref)
            if not chosen["admitted"]:
                reasons[ref] = chosen["reason"]
                continue
            for (variant, name) in ARRAY:
                out[(variant, name)][ref] = chosen[variant][name]
        pool_seconds += time.time() - mark
    e1 = {name: (f.core.check_e1(recomputed[name], cached[name]) if cached[name] else None) for name in f.fc.DESCRIPTOR_SETS}
    worst = min((reading["minimum_cosine"] for reading in e1.values() if reading is not None), default=None)
    if worst is not None and worst < guard:
        raise ValueError(f"encoder guard failed: minimum cosine {worst:.6f} < {guard} "
                         f"({ {k: (v['worst_fragment'] if v else None) for k, v in e1.items()} })")
    admitted = np.asarray([ref not in reasons for ref in refs], dtype=bool)
    arrays = {}
    for (variant, name), array_name in ARRAY.items():
        dim = int(f.fc.DESCRIPTOR_DIMENSIONS[name])
        matrix = np.full((len(refs), dim), np.nan, dtype=np.float32)
        for row, ref in enumerate(refs):
            if ref in out[(variant, name)]:
                vector = np.asarray(out[(variant, name)][ref], dtype=np.float64)
                if not np.array_equal(vector.astype(np.float32).astype(np.float64), vector):
                    raise ValueError(f"{ref}: a pooled descriptor is not float32-exact; the npz would round it")
                matrix[row] = vector.astype(np.float32)
        arrays[array_name] = matrix
    np.savez(work / DESCRIPTOR_FILE, refs=np.asarray(refs, dtype="U32"), admitted=admitted,
             reasons=np.asarray([reasons.get(ref, "") for ref in refs], dtype="U32"), **arrays)
    summary = {"episode_id": task["episode_id"], "regions": len(refs), "admitted": int(admitted.sum()),
               "dropped": {f.adm.DROP_CROP: len(reasons)}, "frames_encoded": len(plan),
               "crop_passes": sum(1 for rows in plan.values() for row in rows if not row["full_frame"]),
               "encoder_guard": {"minimum_cosine_guard": guard, "e1": e1}}
    f.common.write_json(work / ENCODE_FILE, summary)
    return {"regions": len(refs), "admitted": int(admitted.sum()), "images": encoder.images - images_before,
            "gpu_seconds": round(encoder.seconds - gpu_before, 1), "pool_seconds": round(pool_seconds, 1),
            "encoder_guard_minimum_cosine": worst, "peak_vram_reserved_mib": encoder.peak_reserved_mib(),
            "checkpoints": encoder.checkpoint,
            "outputs": {name: f.common.file_sha256(work / name) for name in (DESCRIPTOR_FILE, ENCODE_FILE)}}


# --------------------------------------------------------------------------
# write (CPU, one task per variant)
# --------------------------------------------------------------------------

def _small_items(f: Frozen, rows: list[dict[str, Any]], labels: np.ndarray, index: int, variant: str,
                 table: dict[str, int], arrays: Any) -> list[dict[str, Any]]:
    items = []
    for row in rows:
        if not row["depth_ok"]:
            continue
        position = table[f.ep.region_ref(index, row["label"])]
        if not bool(arrays["admitted"][position]):
            continue
        mask = np.ascontiguousarray(labels == row["label"])
        if f.fc.mask_sha256_of(mask) != row["digest"]:
            raise ValueError(f"frame {index}: region {row['label']} no longer has its planned digest")
        items.append({"mask": mask, "descriptors": {name: arrays[ARRAY[(variant, name)]][position].astype(np.float64).tolist()
                                                    for name in f.fc.DESCRIPTOR_SETS}})
    return items


def write_episode(task: dict[str, Any]) -> dict[str, Any]:
    f = frozen()
    variant = task["variant"]
    raw, cache, work = Path(task["raw"]), Path(task["frozen_cache"]), Path(task["work"])
    target = Path(task["caches"][variant])
    partial = target.with_name(target.name + PARTIAL_SUFFIX)
    if target.exists() or partial.exists():
        raise ValueError(f"{target} or its partial directory exists; the driver sets it aside first")
    table_json = f.common.load_json_gz(work / PLAN_FILE)
    with np.load(work / DESCRIPTOR_FILE) as archive:
        arrays = {name: archive[name] for name in archive.files}
    table = {str(ref): n for n, ref in enumerate(arrays["refs"].tolist())}
    frozen_seal = f.common.load_json(cache / "episode_seal.json")
    if frozen_seal["payload_sha256"] != table_json["frozen_episode_seal_sha256"]:
        raise ValueError("the frozen cache changed since the plan")
    partial.mkdir(parents=True)
    floor = int(float(task.get("min_free_gib", 0.0)) * 2 ** 30)
    seal_inputs, counts = [], {"frames": 0, "fragments": 0, "fragments_frozen": 0, "small_admitted": 0,
                               "dropped": {f.adm.DROP_DEPTH: 0, f.adm.DROP_CROP: 0}, "below_floor": None,
                               "max_fragments_per_frame": 0}
    histogram: dict[str, int] = {}
    bytes_written = 0
    for index in range(int(table_json["frames"])):
        record, depth = f.public_frame(raw, index)
        pose = f.pose(raw, record)
        _, labels = f.private_frame(raw, index, record["frame_digest"])
        frame, frozen_masks = f.cache_frame(cache, index)
        rows = table_json["small"].get(str(index), [])
        small = _small_items(f, rows, labels, index, variant, table, arrays)
        ms, masks = f.adm.ms_frame(frame, frozen_masks, small, depth_m=depth, calibration=record["intrinsics"], pose=pose,
                                   geometry_config=f.geometry, descriptor_asset_sha256s=f.assets)
        compressed = gzip.compress(json.dumps(ms).encode("utf-8"), compresslevel=6)  # the frozen builder's encoding
        if floor and shutil.disk_usage(partial).free - len(compressed) < floor:
            raise RuntimeError(f"disk floor: less than {task['min_free_gib']} GiB free")
        (partial / f"{index:04d}{f.cache_runner.FRAME_FILE_SUFFIX}").write_bytes(compressed)
        bytes_written += len(compressed)
        bytes_written += f.cache_runner.write_masks_file(partial / f"{index:04d}{f.cache_runner.MASK_FILE_SUFFIX}", masks,
                                                         [row["mask_sha256"] for row in ms["fragments"]], shape=tuple(labels.shape))
        seal_inputs.append({"tick": ms["tick"], "frame_seal": ms["frame_seal"]})
        n = len(ms["fragments"])
        histogram[str(n)] = histogram.get(str(n), 0) + 1
        counts["frames"] += 1
        counts["fragments"] += n
        counts["fragments_frozen"] += len(frame["fragments"])
        counts["small_admitted"] += len(small)
        counts["dropped"][f.adm.DROP_DEPTH] += sum(1 for row in rows if not row["depth_ok"])
        counts["max_fragments_per_frame"] = max(counts["max_fragments_per_frame"], n)
    counts["dropped"][f.adm.DROP_CROP] = int((~arrays["admitted"]).sum())
    counts["below_floor"] = int(table_json["counts"]["below_floor"])
    sealed = f.fc.seal_episode(seal_inputs, frontend_config_sha256=f.fc.D223_FRONTEND_CONFIG_SHA256,
                               mask_source=f.fc.MASK_SOURCE_INSTANCE)
    (partial / "episode_seal.json").write_text(json.dumps(sealed, indent=1))
    encode = f.common.load_json(work / receipt_name("encode"))
    seal = f.adm.ms_seal(variant=variant, frozen_episode_seal=frozen_seal, episode_seal=sealed, counts=counts,
                         encoder=encode.get("checkpoints") or {}, code_commit=task["commit"])
    f.common.write_json(partial / f.adm.MS_SEAL_FILE, seal)
    receipt = {"stage": "P2-03a MS cache (D-225-P3)", "status": "succeeded", "episode_id": task["episode_id"],
               "variant": variant, "mask_source": f.fc.MASK_SOURCE_INSTANCE, "code_commit": task["commit"],
               "frozen_commit": task["frozen_commit"], "frames": counts["frames"], "fragments": counts["fragments"],
               "fragments_per_frame_histogram": dict(sorted(histogram.items(), key=lambda kv: int(kv[0]))),
               "episode_seal_sha256": sealed["payload_sha256"], "frozen_episode_seal_sha256": frozen_seal["payload_sha256"],
               "ms_seal_sha256": seal["payload_sha256"]}
    f.common.write_json(partial / "receipt.json", receipt)
    os.replace(partial, target)
    return {"counts": counts, "bytes_written": bytes_written, "episode_seal_sha256": sealed["payload_sha256"],
            "ms_seal_sha256": seal["payload_sha256"], "cache": str(target)}


# --------------------------------------------------------------------------
# check (CPU, one task per variant): M1 and M3 re-read from disk
# --------------------------------------------------------------------------

def check_episode(task: dict[str, Any]) -> dict[str, Any]:
    f = frozen()
    variant = task["variant"]
    raw, cache, work = Path(task["raw"]), Path(task["frozen_cache"]), Path(task["work"])
    target = Path(task["caches"][variant])
    seal, paths = f.s2_04.verify_cache_episode(target, f.assets, mask_source=f.fc.MASK_SOURCE_INSTANCE)
    ms_seal = f.common.load_json(target / f.adm.MS_SEAL_FILE)
    f.adm.verify_ms_seal(ms_seal, variant=variant, episode_seal=seal)
    frozen_seal = f.common.load_json(cache / "episode_seal.json")
    if ms_seal["frozen_episode_seal_sha256"] != frozen_seal["payload_sha256"]:
        raise ValueError("the MS seal names another frozen episode seal")
    m1 = {"frames": 0, "identical": 0, "small_fragments": 0, "failed": []}
    m3 = {"frames": 0, "pure": 0, "failed": []}
    for index in range(len(paths)):
        ms, ms_masks = f.cache_frame(target, index)
        frame, frozen_masks = f.cache_frame(cache, index)
        private, labels = f.private_frame(raw, index, frame["frame_digest"])
        one = f.adm.m1_frame(ms, ms_masks, frame, frozen_masks, descriptor_asset_sha256s=f.assets)
        m1["frames"] += 1
        m1["identical"] += int(one["identical"])
        m1["small_fragments"] += one["small_fragments"]
        if not one["identical"] and len(m1["failed"]) < 20:
            m1["failed"].append(one)
        three = f.adm.m3_frame(labels, list(private["object_id_to_entity_id"].values()), ms_masks, ms)
        m3["frames"] += 1
        m3["pure"] += int(three["pure"])
        if not three["pure"] and len(m3["failed"]) < 20:
            m3["failed"].append(three)
    passed = m1["identical"] == m1["frames"] == m3["pure"] == m3["frames"] == int(task["frames"])
    result = {"schema_version": SCHEMA_VERSION, "episode_id": task["episode_id"], "split": task["split"], "variant": variant,
              "cache": str(target), "episode_seal_sha256": seal["payload_sha256"], "ms_seal_sha256": ms_seal["payload_sha256"],
              "frozen_reader_accepts": True, "m1": m1, "m3": m3, "passed": bool(passed)}
    f.common.write_json(work / check_name(variant), result)
    out = {"passed": bool(passed), "outputs": {check_name(variant): f.common.file_sha256(work / check_name(variant))}}
    if not passed:
        out.update({"status": "failed", "reason": "mechanism_check_failed",
                    "detail": f"M1 {m1['identical']}/{m1['frames']}, M3 {m3['pure']}/{m3['frames']}"})
    return out


# --------------------------------------------------------------------------
# strip (M2 input)
# --------------------------------------------------------------------------

def strip_episode(task: dict[str, Any]) -> dict[str, Any]:
    f = frozen()
    source, cache = Path(task["caches"]["MS"]), Path(task["frozen_cache"])
    target = Path(task["stripped"])
    partial = target.with_name(target.name + PARTIAL_SUFFIX)
    if target.exists() or partial.exists():
        raise ValueError(f"{target} or its partial directory exists; the driver sets it aside first")
    seal, paths = f.s2_04.verify_cache_episode(source, f.assets, mask_source=f.fc.MASK_SOURCE_INSTANCE)
    ms_seal = f.common.load_json(source / f.adm.MS_SEAL_FILE)
    f.adm.verify_ms_seal(ms_seal, variant="MS", episode_seal=seal)
    partial.mkdir(parents=True)
    seal_inputs = []
    for index in range(len(paths)):
        ms, masks = f.cache_frame(source, index)
        stripped, kept = f.adm.strip_small(ms, masks, descriptor_asset_sha256s=f.assets)
        (partial / f"{index:04d}{f.cache_runner.FRAME_FILE_SUFFIX}").write_bytes(
            gzip.compress(json.dumps(stripped).encode("utf-8"), compresslevel=6))
        f.cache_runner.write_masks_file(partial / f"{index:04d}{f.cache_runner.MASK_FILE_SUFFIX}", kept,
                                        [row["mask_sha256"] for row in stripped["fragments"]], shape=tuple(masks.shape[1:]))
        seal_inputs.append({"tick": stripped["tick"], "frame_seal": stripped["frame_seal"]})
    sealed = f.fc.seal_episode(seal_inputs, frontend_config_sha256=f.fc.D223_FRONTEND_CONFIG_SHA256,
                               mask_source=f.fc.MASK_SOURCE_INSTANCE)
    frozen_seal = f.common.load_json(cache / "episode_seal.json")
    if sealed["payload_sha256"] != frozen_seal["payload_sha256"]:
        raise ValueError("the stripped cache does not reproduce the frozen episode seal")
    (partial / "episode_seal.json").write_text(json.dumps(sealed, indent=1))
    f.common.write_json(partial / STRIP_FILE, {"schema_version": SCHEMA_VERSION, "source_ms_seal_sha256": ms_seal["payload_sha256"],
                                               "episode_seal_sha256": sealed["payload_sha256"],
                                               "frozen_episode_seal_sha256": frozen_seal["payload_sha256"],
                                               "code_commit": task["commit"]})
    f.common.write_json(partial / "receipt.json", {"stage": "P2-03a stripped MS cache (M2 input)", "status": "succeeded",
                                                   "episode_id": task["episode_id"], "mask_source": f.fc.MASK_SOURCE_INSTANCE,
                                                   "code_commit": task["commit"], "frames": len(paths),
                                                   "episode_seal_sha256": sealed["payload_sha256"]})
    os.replace(partial, target)
    return {"frames": len(paths), "episode_seal_sha256": sealed["payload_sha256"], "equals_frozen_episode_seal": True,
            "cache": str(target)}


# --------------------------------------------------------------------------
# pools and the command line
# --------------------------------------------------------------------------

CPU_PHASES = {"plan": plan_episode, "write": write_episode, "check": check_episode, "strip": strip_episode}


def _cpu_task(item: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    phase, task = item
    job.frozen_paths(Path(task["frozen_root"]))  # a spawned worker starts with the parent's sys.path; this is idempotent
    receipt_path = Path(task["work"]) / receipt_name(phase, task.get("variant") if phase in ("write", "check") else None)
    return _run_task(phase, CPU_PHASES[phase], task, receipt_path)


def run_cpu_phase(phase: str, tasks: list[dict[str, Any]], workers: int) -> list[dict[str, Any]]:
    """One spawn pool over the tasks (largest episode first); results in task order of completion."""

    order = sorted(tasks, key=lambda t: (-int(t["frames"]), t["episode_id"], str(t.get("variant"))))
    items = [(phase, task) for task in order]
    if workers <= 1:
        return [_cpu_task(item) for item in items]
    from multiprocessing import get_context

    results = []
    with get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for receipt in pool.imap_unordered(_cpu_task, items):
            results.append(receipt)
            say(f"{phase} {receipt['episode_id']} {receipt.get('variant') or ''}: {receipt['status']} "
                f"({receipt['wall_seconds']} s) [{len(results)}/{len(items)}]")
    return results


def run_encode_phase(tasks: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    f = frozen()
    spec = f.common.load_json(args.protocol)["inputs"]["dinov2"]
    guard = float(f.common.load_json(args.protocol)["admission"]["encoder_guard"]["minimum_cosine_guard"])
    encoder = DualEncoder(args.dinov2_repository, {"vits14": args.vits14_checkpoint, "vitb14": args.vitb14_checkpoint},
                          device=args.device, spec=spec)
    results = []
    for n, task in enumerate(sorted(tasks, key=lambda t: (-int(t["frames"]), t["episode_id"]))):
        receipt = _run_task("encode", lambda t: encode_episode(t, encoder, loader_workers=args.loader_workers,
                                                               batch_size=args.batch_size, guard=guard),
                            task, Path(task["work"]) / receipt_name("encode"))
        receipt.update({"loader_workers": args.loader_workers, "batch_size": args.batch_size})
        f.common.write_json(Path(task["work"]) / receipt_name("encode"), receipt)
        results.append(receipt)
        say(f"encode {task['episode_id']}: {receipt['status']} ({receipt['wall_seconds']} s) [{n + 1}/{len(tasks)}]"
            + (f" -- {receipt.get('detail', '')[:200]}" if receipt["status"] != "succeeded" else ""))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("--tasks", required=True, help="JSON list of tasks written by p2_03a.py")
    parser.add_argument("--frozen-root", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--protocol", default=str(HERE.parents[2] / "configs" / "p2" / "p2_03a_protocol.json"))
    parser.add_argument("--dinov2-repository")
    parser.add_argument("--vits14-checkpoint")
    parser.add_argument("--vitb14-checkpoint")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--loader-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--summary", help="write the phase's receipts here")
    args = parser.parse_args(argv)
    job.frozen_paths(Path(args.frozen_root).resolve())
    tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    f = frozen()
    f.common.refuse_paths([p for t in tasks for p in (t["raw"], t["frozen_cache"], t["work"], *t.get("caches", {}).values(),
                                                       t.get("stripped"))], reader=READER)
    if args.phase == "encode":
        missing = [name for name in ("dinov2_repository", "vits14_checkpoint", "vitb14_checkpoint") if not getattr(args, name)]
        if missing:
            raise SystemExit(f"encode needs --{', --'.join(m.replace('_', '-') for m in missing)}")
        results = run_encode_phase(tasks, args)
    else:
        results = run_cpu_phase(args.phase, tasks, max(1, args.workers))
    failed = [r for r in results if r["status"] != "succeeded"]
    if args.summary:
        f.common.write_json(args.summary, {"phase": args.phase, "tasks": len(tasks), "failed": len(failed),
                                           "results": sorted(results, key=lambda r: (r["episode_id"], str(r.get("variant"))))})
    say(f"{args.phase}: {len(results) - len(failed)} succeeded, {len(failed)} failed of {len(tasks)}")
    if args.phase == "check" and any(r.get("reason") == "mechanism_check_failed" for r in failed):
        return 3
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
