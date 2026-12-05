"""P2-01 episode assembly: region rows from one frame's arrays, crop jobs, pooling plans and per-anchor summaries.

This module sits between the files (read by ``ops/p2/p2_01_separability.py``) and the pure statistics of
``p2_01_core``.  It still reads no file and loads no model: every function takes arrays and mappings.

Region rows.  One row per instance label present in a frame's private instance image (the whole label region,
disconnected pieces kept together, as the frozen front end does), with the fields ``p2_01_core.REGION_FIELDS``:

    {"ref": "0012:7", "frame": 12, "object": "Mug|2|1|0", "pixels": 97, "bin": "S1", "border": False,
     "depth_ok": True, "admitted": False, "asset_id": "Mug_3", "centroid_m": [1.2, 0.8, -0.4]}

``ref`` is ``<frame:04d>:<label>``.  ``admitted`` is True exactly when the frozen cache holds the region as a fragment:
each cached mask, re-digested from its pixels against the sealed frame, must equal one whole label region.  Regions
below 32 px get no bin and are only counted.  The depth rule is evaluated by the caller's function (the frozen
back-projection) for every binned region.

Pooling plans.  For every frame that holds a needed region the encoder runs one full-frame pass; for every needed
region whose crop window is smaller than the frame it runs one crop pass.  Descriptors per region:
``F`` (floor-free pooling of the full-frame tokens), ``C`` (floor-kept pooling of the crop tokens under the resized
mask; the full-frame tokens when the window is the frame), and for anchors the 4-px ring descriptors ``ring_F`` and
``ring_C`` (floor-free; None for an empty ring).
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from identity_revision import p2_01_core as core

STRATA_SAMPLED = ("primary", "moved", "small_to_small")
COMPONENT_CONNECTIVITY = 8


class P2EpisodeError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2EpisodeError(code)


# --------------------------------------------------------------------------
# references
# --------------------------------------------------------------------------

def region_ref(frame: int, label: int) -> str:
    """``region_ref(12, 7) == "0012:7"``."""

    _require(int(frame) >= 0 and int(label) > 0, "region_ref_invalid")
    return f"{int(frame):04d}:{int(label)}"


def parse_ref(ref: str) -> tuple[int, int]:
    frame, label = str(ref).split(":")
    return int(frame), int(label)


# --------------------------------------------------------------------------
# one frame's regions
# --------------------------------------------------------------------------

def label_regions(label_image: Any, object_of_label: Mapping[int, str]) -> list[tuple[int, np.ndarray]]:
    """(label, mask) for every registered label present in the image, by label value."""

    image = np.asarray(label_image)
    _require(image.ndim == 2, "label_image_not_two_dimensional")
    present = {int(v) for v in np.unique(image).tolist()}
    return [(label, np.ascontiguousarray(image == label)) for label in sorted(object_of_label) if label in present]


def admitted_labels(label_image: Any, cached_masks: Any, sealed_digests: Sequence[str],
                    digest_of: Callable[[Any], str]) -> list[int]:
    """The label of every cached fragment, in cache fragment order.

    ``cached_masks`` is the frame's ``NNNN.masks.npz`` stack; ``sealed_digests`` the sealed frame's fragment
    ``mask_sha256`` list; ``digest_of`` the frozen ``mask_sha256_of``.  Each mask must reproduce its sealed digest and
    equal one whole label region of the private image; anything else is refused (``fragment_masks_missing`` or
    ``cached_mask_not_one_label_region``).
    """

    image = np.asarray(label_image)
    masks = np.asarray(cached_masks, dtype=bool)
    if masks.size == 0:
        masks = masks.reshape(0, *image.shape)
    _require(masks.shape[0] == len(sealed_digests), "fragment_masks_missing")
    labels = []
    for index, digest in enumerate(sealed_digests):
        mask = masks[index]
        _require(digest_of(mask) == digest, "fragment_masks_missing")
        under = np.unique(image[mask])
        _require(under.size == 1 and int(under[0]) != 0, "cached_mask_not_one_label_region")
        label = int(under[0])
        _require(bool(np.array_equal(image == label, mask)), "cached_mask_not_one_label_region")
        labels.append(label)
    _require(len(set(labels)) == len(labels), "cached_mask_not_one_label_region")
    return labels


def component_count(mask: Any) -> int:
    """Connected components of a mask (8-connectivity); recorded, never used to split a region."""

    from scipy import ndimage

    _, count = ndimage.label(np.asarray(mask, dtype=bool), structure=np.ones((3, 3), dtype=int))
    return int(count)


def frame_region_rows(frame: int, label_image: Any, object_of_label: Mapping[int, str], admitted: Sequence[int], *,
                      depth_ok: Callable[[np.ndarray], bool], truth: Mapping[str, Mapping[str, Any]],
                      asset_of: Mapping[str, str | None]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, dict[str, int]]]:
    """Region rows of one frame, its count record and the crop window of every binned region.

    ``truth`` is the frozen ``EpisodeTruthTracker.update`` output of this frame (private world centroid per table
    object); ``asset_of`` the geometry table's ``asset_id`` per object.  Objects outside the table (structure) get
    ``asset_id`` and ``centroid_m`` None.  The count record holds masks per bin (``below_32`` for the counted-only
    ones) and components per bin.
    """

    admitted_set = set(int(label) for label in admitted)
    rows: list[dict[str, Any]] = []
    windows: dict[str, dict[str, int]] = {}
    counts: dict[str, Any] = {"masks_per_bin": {}, "components_per_bin": {}, "regions": 0, "below_32_largest": {}}
    for label, mask in label_regions(label_image, object_of_label):
        key = str(object_of_label[label])
        pixels = int(mask.sum())
        bin_name = core.size_bin(pixels)
        name = bin_name or "below_32"
        counts["regions"] += 1
        counts["masks_per_bin"][name] = counts["masks_per_bin"].get(name, 0) + 1
        components = component_count(mask)
        histogram = counts["components_per_bin"].setdefault(name, {})
        histogram[str(components)] = histogram.get(str(components), 0) + 1
        if bin_name is None:
            _require(label not in admitted_set, "region_admitted_below_floor")
            counts["below_32_largest"][key] = max(counts["below_32_largest"].get(key, 0), pixels)
            continue
        entry = truth.get(key) or {}
        centroid = entry.get("centroid_m")
        rows.append({
            "ref": region_ref(frame, label), "frame": int(frame), "object": key, "pixels": pixels, "bin": bin_name,
            "border": core.is_border_mask(mask), "depth_ok": bool(depth_ok(mask)), "admitted": label in admitted_set,
            "asset_id": asset_of.get(key), "centroid_m": None if centroid is None else [float(v) for v in centroid],
        })
        windows[region_ref(frame, label)] = core.crop_window(mask)
    _require(admitted_set <= {parse_ref(row["ref"])[1] for row in rows}, "admitted_label_without_region")
    return rows, counts, windows


def merge_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Frame count records summed (largest counted-only view per object: maximum)."""

    out: dict[str, Any] = {"masks_per_bin": {}, "components_per_bin": {}, "regions": 0, "below_32_largest": {}}
    for record in records:
        out["regions"] += int(record["regions"])
        for key, value in record.get("below_32_largest", {}).items():
            out["below_32_largest"][key] = max(out["below_32_largest"].get(key, 0), int(value))
        for name, value in record["masks_per_bin"].items():
            out["masks_per_bin"][name] = out["masks_per_bin"].get(name, 0) + int(value)
        for name, histogram in record["components_per_bin"].items():
            target = out["components_per_bin"].setdefault(name, {})
            for components, value in histogram.items():
                target[components] = target.get(components, 0) + int(value)
    out["masks_per_bin"] = dict(sorted(out["masks_per_bin"].items()))
    out["below_32_largest"] = dict(sorted(out["below_32_largest"].items()))
    out["components_per_bin"] = {name: dict(sorted(h.items(), key=lambda kv: int(kv[0])))
                                 for name, h in sorted(out["components_per_bin"].items())}
    return out


# --------------------------------------------------------------------------
# episode-level inputs to the sampler
# --------------------------------------------------------------------------

def moved_after(executed_interventions: Sequence[Mapping[str, Any]], window: Sequence[int] | None) -> dict[str, int]:
    """Stratum M: moved object -> window end.  The runner executes every intervention after the last window frame,
    so frames t > window end see the object after its move and frames u <= window end before it."""

    moves = [row for row in executed_interventions if row.get("executed", True) and row.get("kind") == "move"]
    if not moves:
        return {}
    _require(window is not None and len(window) == 2, "moves_without_window")
    return {str(row["object_id"]): int(window[1]) for row in moves}


def largest_view(regions: Sequence[Mapping[str, Any]], counted_only: Mapping[str, int] | None = None) -> dict[str, int]:
    """Largest mask per object over the episode (binned regions; ``counted_only`` adds objects seen only below 32 px)."""

    out: dict[str, int] = dict(counted_only or {})
    for row in regions:
        key = str(row["object"])
        out[key] = max(out.get(key, 0), int(row["pixels"]))
    return out


def sample_episode(regions: Sequence[Mapping[str, Any]], *, episode_id: str,
                   moved: Mapping[str, int]) -> dict[str, dict[str, Any]]:
    """The three sampled strata of one episode, each with its own derived seed (episodes sample independently)."""

    out = {}
    for stratum in STRATA_SAMPLED:
        rng = random.Random(core.derived_seed(core.SAMPLING_SEED, episode_id, stratum))
        out[stratum] = core.sample_pairs(regions, rng=rng, stratum=stratum,
                                         moved_after=moved if stratum == "moved" else None)
    return out


def pose_difference(pose_a: Mapping[str, Any], pose_b: Mapping[str, Any]) -> dict[str, float]:
    """Camera translation (m) and rotation angle (degrees) between two causal poses (near-duplicate-view control)."""

    a = np.asarray(pose_a["position_m"], dtype=np.float64)
    b = np.asarray(pose_b["position_m"], dtype=np.float64)
    qa = np.asarray(pose_a["quaternion_xyzw"], dtype=np.float64)
    qb = np.asarray(pose_b["quaternion_xyzw"], dtype=np.float64)
    dot = abs(float(np.dot(qa / np.linalg.norm(qa), qb / np.linalg.norm(qb))))
    angle = math.degrees(2.0 * math.acos(min(1.0, dot)))
    return {"translation_m": float(np.linalg.norm(a - b)), "rotation_deg": angle}


# --------------------------------------------------------------------------
# what to encode
# --------------------------------------------------------------------------

def encode_plan(needed: Mapping[str, set[str]], regions_by_ref: Mapping[str, Mapping[str, Any]], *,
                windows: Mapping[str, Mapping[str, int]], extra_full_frame: Sequence[str] = ()) -> dict[int, dict[str, list[str]]]:
    """Per frame: refs pooled from the full-frame pass (``full``), refs needing a crop pass (``crop``), anchors
    needing ring descriptors (``ring``).  ``extra_full_frame`` adds refs needing only F (check E1)."""

    plan: dict[int, dict[str, set[str]]] = {}
    for ref in sorted(needed["descriptor"]) + sorted(extra_full_frame):
        _require(ref in regions_by_ref and ref in windows, "plan_ref_unknown")
        frame = int(regions_by_ref[ref]["frame"])
        entry = plan.setdefault(frame, {"full": set(), "crop": set(), "ring": set()})
        entry["full"].add(ref)
        if ref in needed["descriptor"] and not core.is_full_frame(windows[ref]):
            entry["crop"].add(ref)
    for ref in sorted(needed["ring"]):
        plan[int(regions_by_ref[ref]["frame"])]["ring"].add(ref)
    return {frame: {name: sorted(refs) for name, refs in entry.items()} for frame, entry in sorted(plan.items())}


def resize_mask_crop(mask: Any, window: Mapping[str, int]) -> np.ndarray:
    """The mask half of ``p2_01_core.crop_and_resize`` (nearest neighbour), for ring masks that need no RGB crop."""

    binary = np.asarray(mask, dtype=bool)
    if core.is_full_frame(window):
        return np.ascontiguousarray(binary)
    from PIL import Image

    top, left, side = int(window["top"]), int(window["left"]), int(window["side"])
    crop = Image.fromarray(np.ascontiguousarray(binary[top:top + side, left:left + side]).astype(np.uint8) * 255)
    return np.ascontiguousarray(np.asarray(crop.resize(binary.shape[::-1], Image.Resampling.NEAREST)) > 0)


def crop_inputs(rgb: Any, mask: Any, window: Mapping[str, int], *, with_ring: bool) -> dict[str, Any]:
    """The crop pass input of one region: the 224 x 224 RGB crop, the resized mask and (anchors) the resized ring."""

    crop_rgb, resized = core.crop_and_resize(rgb, mask, window)
    ring = resize_mask_crop(core.ring_mask(mask), window) if with_ring else None
    return {"rgb": crop_rgb, "mask": resized, "ring": ring}


def pooled_descriptors(full_tokens: Any, crop_tokens: Mapping[str, Any], *, masks: Mapping[str, np.ndarray],
                       crops: Mapping[str, Mapping[str, Any]], windows: Mapping[str, Mapping[str, int]],
                       plan: Mapping[str, Sequence[str]], c_refs: set[str], config: Any
                       ) -> dict[str, dict[str, np.ndarray | None]]:
    """Descriptors of one frame from its token grids (the pooling half of the encoder, tested without a model).

    ``masks`` holds each planned ref's full-frame mask; ``crops[ref]`` the ``crop_inputs`` of a crop ref and
    ``crop_tokens[ref]`` the token grid of its crop pass.  F for every ``full`` ref; C for refs in ``c_refs`` (the
    needed ones; a floor refusal gives None); ring descriptors for ``ring`` refs (None for an empty ring).
    """

    out: dict[str, dict[str, np.ndarray | None]] = {"F": {}, "C": {}, "ring_F": {}, "ring_C": {}}
    for ref in plan["full"]:
        out["F"][ref] = core.pool_floor_free(full_tokens, masks[ref], config)
        if ref not in c_refs:
            continue
        if core.is_full_frame(windows[ref]):
            out["C"][ref] = core.pool_crop(full_tokens, masks[ref], config)
        else:
            out["C"][ref] = core.pool_crop(crop_tokens[ref], crops[ref]["mask"], config)
    for ref in plan["ring"]:
        ring = core.ring_mask(masks[ref])
        out["ring_F"][ref] = core.pool_floor_free(full_tokens, ring, config) if ring.any() else None
        if core.is_full_frame(windows[ref]):
            out["ring_C"][ref] = out["ring_F"][ref]
            continue
        resized_ring = crops[ref]["ring"]
        out["ring_C"][ref] = core.pool_floor_free(crop_tokens[ref], resized_ring, config) if resized_ring.any() else None
    return out


def _flush(pending: list[Mapping[str, Any]], encode: Callable[[np.ndarray], np.ndarray], batch_size: int):
    stack = []
    for item in pending:
        stack.append(item["full"])
        stack.extend(item["crops"][ref]["input"] for ref in sorted(item["crops"]))
    tokens = [encode(np.stack(stack[start:start + batch_size])) for start in range(0, len(stack), batch_size)]
    flat = np.concatenate(tokens, axis=0)
    _require(flat.shape[0] == len(stack), "encoder_returned_wrong_count")
    position = 0
    for item in pending:
        full = flat[position]
        position += 1
        crops = {}
        for ref in sorted(item["crops"]):
            crops[ref] = flat[position]
            position += 1
        yield item, full, crops


def encode_frame_groups(items: Any, encode: Callable[[np.ndarray], np.ndarray], *, batch_size: int):
    """Yield ``(item, full-frame tokens, {ref: crop tokens})`` per frame, in input order.

    ``items`` are loader outputs (``full``: the preprocessed frame, ``crops[ref]["input"]``: preprocessed crops);
    images of consecutive frames are encoded together, at most ``batch_size`` per ``encode`` call, so the GPU sees
    full batches while every frame keeps its own tokens.
    """

    _require(int(batch_size) >= 1, "batch_size_invalid")
    pending: list[Mapping[str, Any]] = []
    images = 0
    for item in items:
        pending.append(item)
        images += 1 + len(item["crops"])
        if images >= batch_size:
            yield from _flush(pending, encode, batch_size)
            pending, images = [], 0
    if pending:
        yield from _flush(pending, encode, batch_size)


# --------------------------------------------------------------------------
# per-anchor summaries
# --------------------------------------------------------------------------

def attach_pose_differences(rows: Sequence[dict[str, Any]], poses: Mapping[int, Mapping[str, Any]]) -> None:
    for row in rows:
        row["pose_difference"] = pose_difference(poses[int(row["anchor_frame"])], poses[int(row["reference_frame"])])


def leakage_summary(rows: Sequence[Mapping[str, Any]], leakage: Mapping[str, Mapping[str, float | None]]) -> dict[str, Any]:
    """Median ring leakage per stratum, population, bin and raw scheme over the scored anchors (each anchor once).

    ``rows`` need only ``stratum``, ``population``, ``bin``, ``house`` and ``anchor`` (``p2_01_columns.anchor_groups``
    gives one per anchor); ``leakage`` is keyed ``"<house>|<anchor ref>"`` with the ``context_leakage`` values.
    """

    groups: dict[tuple[str, str, str], dict[str, float | None]] = {}
    seen: set[tuple[str, str, str, str]] = set()
    values: dict[tuple[str, str, str], dict[str, list[float]]] = {}
    for row in rows:
        group = (row["stratum"], row["population"], row["bin"])
        key = (*group, f"{row['house']}|{row['anchor']}")
        if key in seen:
            continue
        seen.add(key)
        record = leakage.get(f"{row['house']}|{row['anchor']}", {})
        target = values.setdefault(group, {name: [] for name in core.RAW_SCHEMES})
        for name in core.RAW_SCHEMES:
            if record.get(name) is not None:
                target[name].append(float(record[name]))
    out: dict[str, Any] = {}
    for (stratum, population, bin_name), lists in sorted(values.items()):
        groups[(stratum, population, bin_name)] = {
            name: (float(np.median(v)) if v else None) for name, v in lists.items()}
        out.setdefault(stratum, {}).setdefault(population, {})[bin_name] = {
            "anchors": max(len(v) for v in lists.values()), "median_ring_cosine": groups[(stratum, population, bin_name)]}
    return out


__all__ = [
    "admitted_labels", "attach_pose_differences", "component_count", "crop_inputs", "encode_frame_groups",
    "encode_plan",
    "frame_region_rows", "label_regions", "largest_view", "leakage_summary", "merge_counts", "moved_after",
    "parse_ref", "pooled_descriptors", "pose_difference", "region_ref", "resize_mask_crop",
    "sample_episode",
]
