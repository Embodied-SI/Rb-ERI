"""P2-01 (D-225-P): ReID separability by fragment size, as a pure core.

The question: does crop re-encoding separate the same object across views from the other objects of the same frame
better than the frozen full-frame pooling, for fragments below the 196-px admission floor?  The registered protocol is
docs/DECISIONS.md "D-225-P", section "P2-01"; every constant below is that text.

Inputs (handed in by ``ops/p2/p2_01_separability.py``): per episode a region table (one row per instance-label region
per frame, from the private instance image, with the private object key, its size, border flag, frozen depth rule,
whether the frozen front end admitted it, its asset id and its private centroid), DINOv2 ViT-B/14 patch tokens of whole
frames and of crops, and the frozen instance-mask ReID projection.  Outputs: sampled pairs, per-pair separations under
five schemes, per-bin statistics, house-cluster bootstrap bounds and the item-7 pass rule.

Frozen code is imported, not copied: pooling is ``vsmt.l1_entities.pool_dinov2_region_descriptor`` (the floor-free
variant passes a config whose floor is below one pixel), the depth rule is ``backproject_public_entity_geometry``, and
the pair sampler reduces to ``vsmt.lean_frontend_diagnostics.separation_statistics`` on one bin with a one-frame gap
(tested).  Nothing here reads a file, loads a model or decides a method parameter.

Example.  A 9 x 7 px mask (L = 9) gets a crop of side s = max(27, 28) = 28 centred on its box and shifted into the
frame; the 28 x 28 RGB crop is resized to 224 x 224 (bicubic), the mask crop by nearest neighbour (8 x larger), and a
second ViT-B/14 pass is pooled under the resized mask.  A mask with L >= 75 gets s = 224, the whole frame, so C = F.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from vsmt.l1_entities import (
    DINORegionConfig, L1EntityConstructionError, PublicGeometryConfig, backproject_public_entity_geometry,
    pool_dinov2_region_descriptor,
)
from vsmt.lean_teacher import STRUCTURAL_TYPES_EXCLUDED, structural_type_of

SCHEMA_VERSION = "p2-01-separability-v1"

#: Item 3: size bins in pixels, [low, high); masks below 32 px are only counted.
SIZE_BINS: tuple[tuple[str, int, int | None], ...] = (
    ("S0", 32, 64), ("S1", 64, 128), ("S2", 128, 196),
    ("R1", 196, 392), ("R2", 392, 784), ("R3", 784, None),
)
BIN_ORDER = tuple(name for name, _, _ in SIZE_BINS)
SMALL_BINS = ("S0", "S1", "S2")
REFERENCE_BINS = ("R1", "R2", "R3")
PASS_BINS = ("S1", "S2")
COUNT_ONLY_BELOW_PX = 32
ADMISSION_FLOOR_PX = 196
#: The floor a passing bin lets P2-03 propose (its lower edge).
FLOOR_OF_BIN = {"S0": 32, "S1": 64, "S2": 128}

#: Item 4 C: crop side s = clamp(3 L, 28, 224); BICUBIC for RGB, nearest for the mask; second pass at 224.
FRAME_SIZE_PX = 224
CROP_SCALE = 3
CROP_MIN_PX = 28
CROP_MAX_PX = 224
#: Item 4 F: "without the one-patch floor".  The frozen pooling refuses masks whose pixels cover less than
#: ``minimum_total_patch_weight`` patches; one pixel is 1/196 of a patch, so any floor below that admits every mask.
FLOOR_FREE_MINIMUM_PATCH_WEIGHT = 1e-9

#: Item 5: pairs.
FRAMES_PER_ANCHOR_CAP = 8
ANCHORS_PER_OBJECT_BIN_CAP = 64
MINIMUM_FRAME_GAP = 10
SAMPLING_SEED = 20261205
SAME_PLACE_RADIUS_M = 0.5
RING_WIDTH_PX = 4

#: Five schemes: (anchor source, reference source).  F and C raw; FP and CP through the frozen ReID projection; CF is the
#: mixed column (C anchors against F references, as a multi-scale memory would hold).
SCHEMES: dict[str, tuple[str, str]] = {"F": ("F", "F"), "C": ("C", "C"), "FP": ("FP", "FP"), "CP": ("CP", "CP"),
                                       "CF": ("C", "F")}
RAW_SCHEMES = ("F", "C")
#: Strata of item 5 and their pair kinds.
STRATA = ("primary", "border", "moved", "small_to_small")

#: Item 6: house-cluster bootstrap.
BOOTSTRAP_ITERATIONS = 10000
BOOTSTRAP_SEED = 20261205
CONFIDENCE_ONE_SIDED = 0.95

#: Item 7: the pass rule on raw descriptors, bins S1 and S2 (Q2).
PASS_REFERENCE_BIN = "R1"
PASS_MARGIN_BELOW_REFERENCE = 0.05
PASS_MINIMUM_GAIN = 0.10
STRATUM_MINIMUM_ANCHORS = 200
BIN_MINIMUM_ANCHORS = 1000
BIN_MINIMUM_HOUSES = 30
EXTENSION_EPISODES = 60

FAILURE_CROP_SUPPORT = "crop_support_insufficient"


class P2SeparabilityError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2SeparabilityError(code)


def protocol_constants() -> dict[str, Any]:
    """Every registered P2-01 constant, the form ``configs/p2/p2_01_protocol.json`` must restate."""

    return {
        "schema_version": SCHEMA_VERSION,
        "size_bins_px": [[name, low, high] for name, low, high in SIZE_BINS],
        "count_only_below_px": COUNT_ONLY_BELOW_PX,
        "pass_bins": list(PASS_BINS),
        "crop": {"scale": CROP_SCALE, "min_px": CROP_MIN_PX, "max_px": CROP_MAX_PX, "rgb_resample": "PIL.BICUBIC",
                 "mask_resample": "PIL.NEAREST", "full_frame_when_side_is_frame": True},
        "floor_free_minimum_patch_weight": FLOOR_FREE_MINIMUM_PATCH_WEIGHT,
        "pairs": {"frames_per_anchor_cap": FRAMES_PER_ANCHOR_CAP, "anchors_per_object_bin_cap": ANCHORS_PER_OBJECT_BIN_CAP,
                  "minimum_frame_gap": MINIMUM_FRAME_GAP, "sampling_seed": SAMPLING_SEED,
                  "same_place_radius_m": SAME_PLACE_RADIUS_M, "ring_width_px": RING_WIDTH_PX},
        "schemes": {name: list(sources) for name, sources in SCHEMES.items()},
        "bootstrap": {"iterations": BOOTSTRAP_ITERATIONS, "seed": BOOTSTRAP_SEED, "confidence_one_sided": CONFIDENCE_ONE_SIDED,
                      "cluster": "house_one_episode_per_house"},
        "pass_rule": {"reference_bin": PASS_REFERENCE_BIN, "margin_below_reference": PASS_MARGIN_BELOW_REFERENCE,
                      "minimum_gain": PASS_MINIMUM_GAIN, "stratum_minimum_anchors": STRATUM_MINIMUM_ANCHORS,
                      "bin_minimum_anchors": BIN_MINIMUM_ANCHORS, "bin_minimum_houses": BIN_MINIMUM_HOUSES,
                      "extension_episodes": EXTENSION_EPISODES, "raw_descriptors_only": True},
    }


def validate_protocol(protocol: Mapping[str, Any]) -> dict[str, Any]:
    """Refuse a protocol file that differs from the registered constants in any value (no silent drift)."""

    expected = protocol_constants()
    for key, value in expected.items():
        _require(key in protocol, f"protocol_missing:{key}")
        _require(protocol[key] == value, f"protocol_value_differs:{key}")
    return dict(protocol)


# --------------------------------------------------------------------------
# sizes, boxes and crops
# --------------------------------------------------------------------------

def size_bin(pixel_count: int) -> str | None:
    """The registered bin of a mask size, or None below 32 px (counted only).  63 -> S0, 64 -> S1, 196 -> R1."""

    _require(type(pixel_count) is int and pixel_count >= 0, "pixel_count_invalid")
    for name, low, high in SIZE_BINS:
        if pixel_count >= low and (high is None or pixel_count < high):
            return name
    return None


def mask_box(mask: Any) -> tuple[int, int, int, int]:
    """Tight box (row0, col0, row1, col1), inclusive, of a non-empty boolean mask."""

    array = np.asarray(mask, dtype=bool)
    _require(array.ndim == 2 and bool(array.any()), "mask_empty_or_not_two_dimensional")
    rows = np.flatnonzero(array.any(axis=1))
    columns = np.flatnonzero(array.any(axis=0))
    return int(rows[0]), int(columns[0]), int(rows[-1]), int(columns[-1])


def is_border_mask(mask: Any) -> bool:
    """True when the mask touches any frame edge (the reported border stratum below 196 px)."""

    array = np.asarray(mask, dtype=bool)
    return bool(array[0, :].any() or array[-1, :].any() or array[:, 0].any() or array[:, -1].any())


def crop_window(mask: Any, *, frame_px: int = FRAME_SIZE_PX) -> dict[str, int]:
    """Item 4 C: the square crop of one mask.

    L = longer side of the tight box; s = clamp(3 L, 28, 224); the square is centred on the box centre (pixel-edge
    coordinates, half rounded up) and shifted to lie inside the frame, always possible because s <= 224.
    """

    array = np.asarray(mask, dtype=bool)
    _require(array.shape == (frame_px, frame_px), "mask_shape_not_frame")
    row0, col0, row1, col1 = mask_box(array)
    longer = max(row1 - row0 + 1, col1 - col0 + 1)
    side = int(min(max(math.ceil(CROP_SCALE * longer), CROP_MIN_PX), CROP_MAX_PX))
    centre_row = (row0 + row1 + 1) / 2.0
    centre_col = (col0 + col1 + 1) / 2.0
    top = int(math.floor(centre_row - side / 2.0 + 0.5))
    left = int(math.floor(centre_col - side / 2.0 + 0.5))
    top = min(max(top, 0), frame_px - side)
    left = min(max(left, 0), frame_px - side)
    return {"top": top, "left": left, "side": side, "longer_side": int(longer)}


def is_full_frame(window: Mapping[str, int], *, frame_px: int = FRAME_SIZE_PX) -> bool:
    return int(window["side"]) == frame_px


def crop_and_resize(rgb: Any, mask: Any, window: Mapping[str, int], *, frame_px: int = FRAME_SIZE_PX) -> tuple[np.ndarray, np.ndarray]:
    """The 224 x 224 RGB crop (PIL BICUBIC) and mask crop (nearest) of one window; the whole frame is returned as is."""

    from PIL import Image

    image = np.asarray(rgb)
    binary = np.asarray(mask, dtype=bool)
    _require(image.shape == (frame_px, frame_px, 3) and image.dtype == np.uint8, "rgb_shape_or_dtype_invalid")
    _require(binary.shape == (frame_px, frame_px), "mask_shape_not_frame")
    top, left, side = int(window["top"]), int(window["left"]), int(window["side"])
    if side == frame_px:
        return np.ascontiguousarray(image), np.ascontiguousarray(binary)
    rgb_crop = Image.fromarray(np.ascontiguousarray(image[top:top + side, left:left + side]))
    mask_crop = Image.fromarray(np.ascontiguousarray(binary[top:top + side, left:left + side]).astype(np.uint8) * 255)
    rgb_out = np.asarray(rgb_crop.resize((frame_px, frame_px), Image.Resampling.BICUBIC), dtype=np.uint8)
    mask_out = np.asarray(mask_crop.resize((frame_px, frame_px), Image.Resampling.NEAREST)) > 0
    return np.ascontiguousarray(rgb_out), np.ascontiguousarray(mask_out)


def ring_mask(mask: Any, *, width: int = RING_WIDTH_PX) -> np.ndarray:
    """The outer ring of a mask: its square (Chebyshev) dilation by ``width`` px within the frame, minus the mask."""

    binary = np.asarray(mask, dtype=bool)
    height, frame_width = binary.shape
    padded = np.pad(binary, width)
    dilated = np.zeros_like(binary)
    for dy in range(-width, width + 1):
        for dx in range(-width, width + 1):
            dilated |= padded[width + dy:width + dy + height, width + dx:width + dx + frame_width]
    return dilated & ~binary


# --------------------------------------------------------------------------
# descriptors: the frozen pooling, with and without its floor
# --------------------------------------------------------------------------

def floor_free_config(config: DINORegionConfig) -> DINORegionConfig:
    """The frozen pooling config with the one-patch floor removed (every non-empty mask is pooled)."""

    return DINORegionConfig(
        image_height=config.image_height, image_width=config.image_width, patch_size_pixels=config.patch_size_pixels,
        patch_token_dimension=config.patch_token_dimension, minimum_total_patch_weight=FLOOR_FREE_MINIMUM_PATCH_WEIGHT,
        unit_norm_validation_tolerance=config.unit_norm_validation_tolerance)


def pool_floor_free(patch_tokens: Any, mask: Any, config: DINORegionConfig) -> np.ndarray:
    """Descriptor F (and ring descriptors): ``pool_dinov2_region_descriptor`` under the floor-free config."""

    return np.asarray(pool_dinov2_region_descriptor(patch_tokens, mask, floor_free_config(config)).values, dtype=np.float32)


def pool_crop(patch_tokens: Any, resized_mask: Any, config: DINORegionConfig) -> np.ndarray | None:
    """Descriptor C: the frozen pooling with its floor kept; None when the floor refuses (``crop_support_insufficient``)."""

    try:
        return np.asarray(pool_dinov2_region_descriptor(patch_tokens, resized_mask, config).values, dtype=np.float32)
    except L1EntityConstructionError as exc:
        if exc.reason == "insufficient_dino_patch_support":
            return None
        raise


def passes_depth_rule(mask: Any, depth_m: Any, calibration: Mapping[str, Any], pose: Mapping[str, Any],
                      config: PublicGeometryConfig) -> bool:
    """The frozen depth rule (>= max(32, 25 % of the pixels) valid depth points), by calling the frozen back-projection."""

    try:
        backproject_public_entity_geometry(np.asarray(mask, dtype=bool), depth_m, calibration, pose, config)
    except L1EntityConstructionError as exc:
        if exc.reason in ("insufficient_valid_depth_support", "empty_anonymous_mask"):
            return False
        raise
    return True


def unit(vector: Sequence[float]) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(array))
    _require(math.isfinite(norm) and norm > 0.0, "vector_not_normalisable")
    return array / norm


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    return float(np.dot(unit(left), unit(right)))


#: Check E1 as amended on 2026-12-06 (D-225-P correction, the user's approval): every cosine >= 0.999 and at least
#: 99.5 % of the fragments >= 0.9999.  The registered rule was every cosine >= 0.9999.
E1_MINIMUM_COSINE = 0.999
E1_TIGHT_COSINE = 0.9999
E1_MINIMUM_TIGHT_SHARE = 0.995


def check_e1(recomputed: Mapping[str, Sequence[float]], cached: Mapping[str, Sequence[float]], *,
             minimum_cosine: float = E1_MINIMUM_COSINE, tight_cosine: float = E1_TIGHT_COSINE,
             minimum_tight_share: float = E1_MINIMUM_TIGHT_SHARE) -> dict[str, Any]:
    """Check E1: floor-free full-frame pooling must reproduce the cached ``descriptor_vitb14`` of every admitted fragment.

    Keys are fragment references; every cached key must be recomputed.  ``passed`` needs the smallest cosine
    >= ``minimum_cosine`` and a share >= ``minimum_tight_share`` of fragments >= ``tight_cosine`` (a different GPU need
    not reproduce bits); ``passed_minimum`` is the first condition alone.
    """

    _require(set(cached) <= set(recomputed), "e1_fragment_not_recomputed")
    _require(len(cached) > 0, "e1_no_admitted_fragment")
    values = {key: cosine(recomputed[key], cached[key]) for key in sorted(cached)}
    worst = min(values, key=lambda key: (values[key], key))
    below = sum(1 for value in values.values() if value < tight_cosine)
    share = 1.0 - below / len(values)
    passed_minimum = bool(values[worst] >= minimum_cosine)
    return {"fragments": len(values), "minimum_cosine": values[worst], "worst_fragment": worst,
            "below_tight": below, "tight_share": share,
            "thresholds": {"minimum_cosine": minimum_cosine, "tight_cosine": tight_cosine,
                           "minimum_tight_share": minimum_tight_share},
            "passed_minimum": passed_minimum, "passed": bool(passed_minimum and share >= minimum_tight_share)}


# --------------------------------------------------------------------------
# the region table and pair sampling
# --------------------------------------------------------------------------

REGION_FIELDS = ("ref", "frame", "object", "pixels", "bin", "border", "depth_ok", "admitted", "asset_id", "centroid_m")


def in_scope_object(key: str) -> bool:
    """Item 2: structural types (wall, room/floor, door, window, ceiling) are neither anchors nor negatives."""

    return structural_type_of(key) not in STRUCTURAL_TYPES_EXCLUDED


def derived_seed(seed: int, *parts: object) -> int:
    """A per-episode, per-stratum sampling seed, so episodes can be sampled in any order or process."""

    text = "|".join([str(int(seed)), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def validate_regions(regions: Sequence[Mapping[str, Any]]) -> None:
    refs = set()
    for row in regions:
        _require(tuple(row) == REGION_FIELDS, "region_fields_invalid")
        _require(row["ref"] not in refs, "region_ref_duplicate")
        refs.add(row["ref"])
        _require(row["bin"] == size_bin(int(row["pixels"])), "region_bin_inconsistent")
        _require(not row["admitted"] or int(row["pixels"]) >= ADMISSION_FLOOR_PX, "region_admitted_below_floor")


def _anchor_population(row: Mapping[str, Any]) -> str | None:
    """primary / border for anchors below 196 px that pass the depth rule; primary for admitted ones; None otherwise."""

    if row["bin"] is None or not in_scope_object(str(row["object"])):
        return None
    if row["bin"] in REFERENCE_BINS:
        return "primary" if row["admitted"] else None
    if not row["depth_ok"]:
        return None
    return "border" if row["border"] else "primary"


def _frame_index(regions: Sequence[Mapping[str, Any]]) -> dict[int, list[Mapping[str, Any]]]:
    by_frame: dict[int, list[Mapping[str, Any]]] = {}
    for row in regions:
        by_frame.setdefault(int(row["frame"]), []).append(row)
    return by_frame


def _near(left: Sequence[float] | None, right: Sequence[float] | None, radius: float) -> bool:
    if left is None or right is None:
        return False
    return float(np.linalg.norm(np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64))) <= radius


def _pair(anchor: Mapping[str, Any], u: int, population: str, stratum: str, by_frame: Mapping[int, Sequence[Mapping[str, Any]]],
          *, reference_bin: str | None) -> dict[str, Any] | None:
    """One anchor-reference pair, or None when frame u holds no primary negative (as the frozen statistic skips it)."""

    key = str(anchor["object"])
    frame_rows = by_frame.get(u, [])

    def eligible(row: Mapping[str, Any]) -> bool:
        if not in_scope_object(str(row["object"])):
            return False
        if reference_bin is None:
            return bool(row["admitted"])
        return row["bin"] == reference_bin and bool(row["depth_ok"]) and not row["admitted"]

    positives = [row for row in frame_rows if str(row["object"]) == key and eligible(row)]
    _require(len(positives) == 1, "pair_reference_not_unique")
    positive = positives[0]
    others = [row for row in frame_rows if str(row["object"]) != key and eligible(row)]
    asset = anchor["asset_id"]
    twins = [row for row in others if asset is not None and row["asset_id"] == asset]
    negatives = [row for row in others if not (asset is not None and row["asset_id"] == asset)]
    if not negatives:
        return None
    near = [row for row in negatives if _near(row["centroid_m"], positive["centroid_m"], SAME_PLACE_RADIUS_M)]
    same_frame = [row for row in by_frame.get(int(anchor["frame"]), [])
                  if str(row["object"]) != key and row["admitted"] and in_scope_object(str(row["object"]))]
    return {
        "stratum": stratum, "population": population, "object": key, "bin": anchor["bin"],
        "anchor": anchor["ref"], "anchor_frame": int(anchor["frame"]), "reference_frame": int(u),
        "positive": positive["ref"], "negatives": [row["ref"] for row in negatives],
        "twin_negatives": [row["ref"] for row in twins], "near_negatives": [row["ref"] for row in near],
        "same_frame_negatives": [row["ref"] for row in same_frame],
    }


def sample_pairs(regions: Sequence[Mapping[str, Any]], *, rng: random.Random, stratum: str = "primary",
                 moved_after: Mapping[str, int] | None = None, minimum_gap: int = MINIMUM_FRAME_GAP,
                 frames_cap: int = FRAMES_PER_ANCHOR_CAP, anchors_cap: int = ANCHORS_PER_OBJECT_BIN_CAP,
                 bins: Sequence[str] = BIN_ORDER) -> dict[str, Any]:
    """Item 5: anchors and reference frames of one episode for one stratum.

    ``primary`` (and the border population below 196 px): per object and bin at most 64 anchors, each paired with at
    most 8 frames u, |u - t| >= 10, in which the object has an admitted fragment; negatives are the admitted fragments
    of the other in-scope objects of frame u, twins (same ``asset_id``) set aside.  ``moved``: objects in
    ``moved_after`` (object -> window end), anchors after the window, references at or before it.  ``small_to_small``:
    objects whose largest view is below 196 px, positives and negatives of frame u drawn from the anchor's own bin.

    The draw order follows ``separation_statistics`` (objects sorted, anchors sampled, then frames sampled per anchor),
    so on one bin with gap 1 the frozen statistic's values are reproduced (tested).
    """

    _require(stratum in ("primary", "moved", "small_to_small"), "stratum_invalid")
    validate_regions(regions)
    by_frame = _frame_index(regions)
    by_object: dict[str, list[Mapping[str, Any]]] = {}
    for row in regions:
        by_object.setdefault(str(row["object"]), []).append(row)
    largest = {key: max(int(row["pixels"]) for row in rows) for key, rows in by_object.items()}
    pairs: list[dict[str, Any]] = []
    counts = {"anchors_sampled": 0, "pairs": 0, "pairs_without_negative": 0, "anchors_without_reference_frame": 0}
    for key in sorted(by_object):
        if not in_scope_object(key):
            continue
        rows = sorted(by_object[key], key=lambda row: int(row["frame"]))
        if stratum == "moved":
            if moved_after is None or key not in moved_after:
                continue
            window_end = int(moved_after[key])
        if stratum == "small_to_small" and largest[key] >= ADMISSION_FLOOR_PX:
            continue
        admitted_frames = sorted(int(row["frame"]) for row in rows if row["admitted"])
        for bin_name in bins:
            for population in ("primary", "border"):
                anchors = [row for row in rows if row["bin"] == bin_name and _anchor_population(row) == population]
                if stratum == "moved":
                    anchors = [row for row in anchors if int(row["frame"]) > window_end]
                if stratum == "small_to_small" and bin_name not in SMALL_BINS:
                    anchors = []
                if not anchors:
                    continue
                if len(anchors) > anchors_cap:
                    anchors = rng.sample(anchors, anchors_cap)
                if stratum == "small_to_small":
                    frames = sorted(int(row["frame"]) for row in rows
                                    if row["bin"] == bin_name and row["depth_ok"] and not row["admitted"])
                else:
                    frames = admitted_frames
                for anchor in anchors:
                    counts["anchors_sampled"] += 1
                    t = int(anchor["frame"])
                    candidates = [u for u in frames if abs(u - t) >= minimum_gap]
                    if stratum == "moved":
                        candidates = [u for u in candidates if u <= window_end]
                    if not candidates:
                        counts["anchors_without_reference_frame"] += 1
                        continue
                    if len(candidates) > frames_cap:
                        candidates = rng.sample(candidates, frames_cap)
                    for u in candidates:
                        pair = _pair(anchor, u, population, stratum, by_frame,
                                     reference_bin=bin_name if stratum == "small_to_small" else None)
                        if pair is None:
                            counts["pairs_without_negative"] += 1
                            continue
                        counts["pairs"] += 1
                        pairs.append(pair)
    return {"stratum": stratum, "pairs": pairs, "counts": counts}


def needed_fragments(pairs: Iterable[Mapping[str, Any]]) -> dict[str, set[str]]:
    """Which region refs need a descriptor (every role) and which need a ring descriptor (anchors only)."""

    every: set[str] = set()
    anchors: set[str] = set()
    for pair in pairs:
        anchors.add(pair["anchor"])
        every.add(pair["anchor"])
        every.add(pair["positive"])
        for name in ("negatives", "twin_negatives", "near_negatives", "same_frame_negatives"):
            every.update(pair[name])
    return {"descriptor": every, "ring": anchors}


# --------------------------------------------------------------------------
# separations
# --------------------------------------------------------------------------

def scheme_vectors(descriptors: Mapping[str, Mapping[str, Any]], projector: Callable[[Sequence[Sequence[float]]], list[list[float]]] | None
                   ) -> dict[str, dict[str, np.ndarray]]:
    """F and C per ref (C missing where the crop failed) plus their projections FP and CP."""

    out: dict[str, dict[str, np.ndarray]] = {}
    for name in RAW_SCHEMES:
        out[name] = {ref: np.asarray(vector, dtype=np.float64) for ref, vector in descriptors[name].items() if vector is not None}
    for name in RAW_SCHEMES:
        refs = sorted(out[name])
        if projector is None or not refs:
            out[name + "P"] = {}
            continue
        projected = projector([out[name][ref].tolist() for ref in refs])
        out[name + "P"] = {ref: np.asarray(row, dtype=np.float64) for ref, row in zip(refs, projected, strict=True)}
    return out


def _max_cosine(anchor: np.ndarray, refs: Sequence[str], table: Mapping[str, np.ndarray]) -> float | None:
    if not refs:
        return None
    return max(cosine(anchor, table[ref]) for ref in refs)


def score_pair(pair: Mapping[str, Any], vectors: Mapping[str, Mapping[str, np.ndarray]], scheme: str) -> dict[str, Any] | None:
    """Separation s = cos(a, o_u) - max cos(a, n_u) under one scheme, with the twin, near and same-frame variants.

    None when a fragment of the comparison has no vector under the scheme (a crop refused by the floor): one scheme
    is applied to every fragment of a comparison, so the pair is left out of that scheme and counted.
    """

    anchor_source, reference_source = SCHEMES[scheme]
    anchors, references = vectors[anchor_source], vectors[reference_source]
    roles = [pair["positive"], *pair["negatives"], *pair["twin_negatives"], *pair["same_frame_negatives"]]
    if pair["anchor"] not in anchors or any(ref not in references for ref in roles):
        return None
    a = anchors[pair["anchor"]]
    positive = cosine(a, references[pair["positive"]])
    strongest = _max_cosine(a, pair["negatives"], references)
    separation = positive - strongest
    out = {"positive": positive, "strongest_negative": strongest, "separation": separation, "rank1": bool(separation > 0.0)}
    for name, field in (("twin", "twin_negatives"), ("near", "near_negatives"), ("same_frame", "same_frame_negatives")):
        value = _max_cosine(a, pair[field], references)
        out[f"{name}_separation"] = None if value is None else positive - value
    return out


def context_leakage(anchor_ref: str, vectors: Mapping[str, Mapping[str, np.ndarray]],
                    rings: Mapping[str, Mapping[str, Any]]) -> dict[str, float | None]:
    """Cosine between a fragment's descriptor and its 4-px outer ring's descriptor, per raw scheme."""

    out: dict[str, float | None] = {}
    for name in RAW_SCHEMES:
        ring = rings.get(name, {}).get(anchor_ref)
        own = vectors[name].get(anchor_ref)
        out[name] = None if ring is None or own is None else cosine(own, ring)
    return out


def score_pairs(pairs: Sequence[Mapping[str, Any]], vectors: Mapping[str, Mapping[str, np.ndarray]], *, house: str) -> dict[str, Any]:
    """Per-pair scores of one episode under every scheme; a pair missing any raw vector is dropped and counted."""

    rows = []
    dropped = 0
    for pair in pairs:
        scores = {scheme: score_pair(pair, vectors, scheme) for scheme in SCHEMES}
        if any(scores[name] is None for name in SCHEMES):
            dropped += 1
            continue
        rows.append({"house": house, "stratum": pair["stratum"], "population": pair["population"], "bin": pair["bin"],
                     "object": pair["object"], "anchor": pair["anchor"], "anchor_frame": pair["anchor_frame"],
                     "reference_frame": pair["reference_frame"], "scores": scores})
    return {"rows": rows, "dropped_missing_descriptor": dropped}


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------

def auc(positive: Sequence[float], negative: Sequence[float]) -> float | None:
    """Area under the ROC curve of positive scores against negative scores (Mann-Whitney, ties count one half)."""

    pos = np.asarray(positive, dtype=np.float64)
    neg = np.asarray(negative, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return None
    values = np.concatenate([pos, neg])
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < values.size:
        stop = start
        while stop + 1 < values.size and sorted_values[stop + 1] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop + 1]] = (start + stop) / 2.0 + 1.0
        start = stop + 1
    rank_sum = float(ranks[:pos.size].sum())
    return (rank_sum - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size)


def _weights(houses: int, *, iterations: int, seed: int) -> np.ndarray:
    """Bootstrap draw counts: one row per draw, one column per house (houses drawn with replacement)."""

    generator = np.random.Generator(np.random.PCG64(seed))
    draws = generator.integers(0, houses, size=(iterations, houses))
    weights = np.zeros((iterations, houses), dtype=np.float64)
    np.add.at(weights, (np.repeat(np.arange(iterations), houses), draws.reshape(-1)), 1.0)
    return weights


def _bounds(values: np.ndarray, *, confidence: float) -> tuple[float, float]:
    """One-sided bounds by the order statistic ``lean_teacher.paired_house_bootstrap`` uses for its lower bound."""

    ordered = np.sort(values)
    index = int(math.floor((1.0 - confidence) * ordered.size))
    return float(ordered[min(index, ordered.size - 1)]), float(ordered[max(ordered.size - 1 - index, 0)])


def house_bootstrap_rates(per_house: Mapping[str, Sequence[float]], *, iterations: int = BOOTSTRAP_ITERATIONS,
                          seed: int = BOOTSTRAP_SEED, confidence: float = CONFIDENCE_ONE_SIDED) -> dict[str, Any]:
    """Pooled rates a = sum k_a / sum n and b = sum k_b / sum n and their difference a - b, houses resampled.

    ``per_house[house] = (n, k_a, k_b)``: pairs and the pairs counted by each rate (the same pairs, so the difference is
    paired).  Returns point values and one-sided bounds of a, b and a - b.  A draw with no pair is dropped.
    """

    houses = sorted(per_house)
    _require(len(houses) >= 2, "bootstrap_needs_two_houses")
    table = np.asarray([[float(v) for v in per_house[house]] for house in houses], dtype=np.float64)
    _require(table.shape[1] == 3 and bool((table >= 0).all()), "bootstrap_rows_invalid")
    n, k_a, k_b = table[:, 0], table[:, 1], table[:, 2]
    _require(float(n.sum()) > 0, "bootstrap_no_pairs")
    weights = _weights(len(houses), iterations=iterations, seed=seed)
    total = weights @ n
    keep = total > 0
    rate_a = (weights @ k_a)[keep] / total[keep]
    rate_b = (weights @ k_b)[keep] / total[keep]
    out = {"houses": len(houses), "pairs": int(n.sum()), "iterations": iterations, "seed": seed, "confidence": confidence,
           "draws_used": int(keep.sum())}
    for name, values, point in (("a", rate_a, k_a.sum() / n.sum()), ("b", rate_b, k_b.sum() / n.sum()),
                                ("difference", rate_a - rate_b, (k_a.sum() - k_b.sum()) / n.sum())):
        lower, upper = _bounds(values, confidence=confidence)
        out[name] = {"point": float(point), "lower_bound_one_sided": lower, "upper_bound_one_sided": upper}
    return out


def bin_statistics(rows: Sequence[Mapping[str, Any]], *, scheme: str) -> dict[str, Any]:
    """Item 6 per bin and scheme: rank-1 rate, median separation, AUC, anchors, houses, pairs."""

    scores = [row["scores"][scheme] for row in rows]
    if not scores:
        return {"pairs": 0, "anchors": 0, "houses": 0, "rank1": None, "median_separation": None, "auc": None}
    return {
        "pairs": len(scores),
        "anchors": len({(row["house"], row["anchor"]) for row in rows}),
        "houses": len({row["house"] for row in rows}),
        "rank1": sum(1 for s in scores if s["rank1"]) / len(scores),
        "median_separation": float(np.median([s["separation"] for s in scores])),
        "auc": auc([s["positive"] for s in scores], [s["strongest_negative"] for s in scores]),
    }


def _variant_rank1(score: Mapping[str, Any], variant: str) -> bool | None:
    if variant == "primary":
        return bool(score["rank1"])
    value = score.get(f"{variant}_separation")
    return None if value is None else bool(value > 0.0)


def gain_table(rows: Sequence[Mapping[str, Any]], *, variant: str = "primary", a: str = "C", b: str = "F",
               iterations: int = BOOTSTRAP_ITERATIONS, seed: int = BOOTSTRAP_SEED) -> dict[str, Any] | None:
    """Rank-1 of scheme a minus scheme b on the same pairs (``variant`` near/twin/same_frame uses those negatives)."""

    per_house: dict[str, list[float]] = {}
    anchors = set()
    for row in rows:
        left = _variant_rank1(row["scores"][a], variant)
        right = _variant_rank1(row["scores"][b], variant)
        if left is None or right is None:
            continue
        entry = per_house.setdefault(row["house"], [0.0, 0.0, 0.0])
        entry[0] += 1
        entry[1] += float(left)
        entry[2] += float(right)
        anchors.add((row["house"], row["anchor"]))
    if not per_house:
        return None
    if len(per_house) < 2:
        n, k_a, k_b = next(iter(per_house.values()))
        return {"houses": 1, "pairs": int(n), "anchors": len(anchors), "bootstrap": None,
                "a": k_a / n, "b": k_b / n, "gain": (k_a - k_b) / n}
    boot = house_bootstrap_rates(per_house, iterations=iterations, seed=seed)
    return {"houses": boot["houses"], "pairs": boot["pairs"], "anchors": len(anchors), "bootstrap": boot,
            "a": boot["a"]["point"], "b": boot["b"]["point"], "gain": boot["difference"]["point"]}


def summarise_rows(rows: Sequence[Mapping[str, Any]], *, iterations: int = BOOTSTRAP_ITERATIONS,
                   seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    """Every registered table: per stratum, population, bin and scheme; the C - F gains with bounds."""

    out: dict[str, Any] = {}
    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["stratum"], row["population"], row["bin"]), []).append(row)
    for (stratum, population, bin_name), members in sorted(groups.items()):
        block = out.setdefault(stratum, {}).setdefault(population, {})
        entry = {"schemes": {scheme: bin_statistics(members, scheme=scheme) for scheme in SCHEMES}}
        entry["gain_c_minus_f"] = gain_table(members, iterations=iterations, seed=seed)
        entry["gain_cp_minus_fp"] = gain_table(members, a="CP", b="FP", iterations=iterations, seed=seed)
        if stratum == "primary":
            for variant in ("near", "twin", "same_frame"):
                entry[f"gain_c_minus_f_{variant}"] = gain_table(members, variant=variant, iterations=iterations, seed=seed)
        block[bin_name] = entry
    return out


def pass_rule(summary: Mapping[str, Any], *, extended: bool) -> dict[str, Any]:
    """Item 7: which of S1 and S2 pass, and what the result decides (item 8).

    r = rank-1 of F on primary R1 anchors.  A bin passes if (i) rank-1 of C >= r - 0.05, (ii) the C - F rank-1 gain is
    >= +0.10 with one-sided 95 % lower bound > 0, (iii) the gain is positive in strata N (near negatives) and M (moved
    objects); a stratum with fewer than 200 anchors is not evaluable and does not block.  A bin with fewer than 1,000
    anchors or from fewer than 30 houses is not evaluable; then the sample is extended once (60 more episodes).
    """

    primary = summary.get("primary", {}).get("primary", {})
    reference = primary.get(PASS_REFERENCE_BIN, {}).get("schemes", {}).get("F", {}).get("rank1")
    bins: dict[str, Any] = {}
    for bin_name in PASS_BINS:
        entry = primary.get(bin_name)
        c_stats = (entry or {}).get("schemes", {}).get("C", {})
        anchors, houses = int(c_stats.get("anchors") or 0), int(c_stats.get("houses") or 0)
        evaluable = anchors >= BIN_MINIMUM_ANCHORS and houses >= BIN_MINIMUM_HOUSES and reference is not None
        record: dict[str, Any] = {"anchors": anchors, "houses": houses, "evaluable": evaluable}
        if not evaluable:
            record["passed"] = False
            record["reason"] = "not_evaluable_after_extension" if extended else "not_evaluable_extend_once"
            bins[bin_name] = record
            continue
        gain = entry["gain_c_minus_f"]
        lower = gain["bootstrap"]["difference"]["lower_bound_one_sided"] if gain["bootstrap"] else None
        condition_i = c_stats["rank1"] >= reference - PASS_MARGIN_BELOW_REFERENCE
        condition_ii = gain["gain"] >= PASS_MINIMUM_GAIN and lower is not None and lower > 0.0
        strata: dict[str, Any] = {}
        near = entry.get("gain_c_minus_f_near")
        strata["N"] = _stratum_record(near)
        moved_entry = summary.get("moved", {}).get("primary", {}).get(bin_name)
        strata["M"] = _stratum_record(None if moved_entry is None else moved_entry["gain_c_minus_f"])
        condition_iii = all(item["gain"] > 0.0 for item in strata.values() if item["evaluable"])
        record.update({"reference_rank1_f_r1": reference, "rank1_c": c_stats["rank1"], "gain": gain["gain"],
                       "gain_lower_bound": lower, "strata": strata,
                       "conditions": {"i": bool(condition_i), "ii": bool(condition_ii), "iii": bool(condition_iii)},
                       "passed": bool(condition_i and condition_ii and condition_iii)})
        bins[bin_name] = record
    passing = [name for name in PASS_BINS if bins[name]["passed"]]
    needs_extension = (not extended) and any(not bins[name]["evaluable"] for name in PASS_BINS)
    if passing:
        decision = {"outcome": "floor_proposal", "lowest_passing_bin": passing[0], "floor_px": FLOOR_OF_BIN[passing[0]],
                    "text": f"P2-03 may propose an admission floor of {FLOOR_OF_BIN[passing[0]]} px for a multi-scale head"}
    elif needs_extension:
        decision = {"outcome": "extend_sample_once", "text": "a pass bin is not evaluable: extend by the next 60 succeeded train episodes"}
    else:
        decision = {"outcome": "drop_scope_a", "floor_px": ADMISSION_FLOOR_PX,
                    "text": "no passing bin: scope item (a) is dropped, the floor stays 196 px, revision continues through P2-02 only"}
    return {"reference_rank1_f_r1": reference, "bins": bins, "passing_bins": passing, "decision": decision,
            "extended": bool(extended), "s0_reported_only": True}


def _stratum_record(gain: Mapping[str, Any] | None) -> dict[str, Any]:
    if gain is None:
        return {"anchors": 0, "evaluable": False, "gain": None}
    evaluable = int(gain["anchors"]) >= STRATUM_MINIMUM_ANCHORS
    return {"anchors": int(gain["anchors"]), "evaluable": evaluable, "gain": gain["gain"]}


def descriptive_counts(objects_largest_px: Mapping[str, int], region_bins: Mapping[str, int]) -> dict[str, Any]:
    """Item 8 descriptive outputs of one episode: masks per bin, and in-scope objects never larger than 195 px."""

    in_scope = {key: px for key, px in objects_largest_px.items() if in_scope_object(key)}
    never = sum(1 for px in in_scope.values() if px < ADMISSION_FLOOR_PX)
    return {"masks_per_bin": dict(sorted(region_bins.items())), "in_scope_objects": len(in_scope),
            "in_scope_objects_never_admitted": never,
            "share_never_admitted": (never / len(in_scope)) if in_scope else None}


__all__ = [
    "BIN_ORDER", "SCHEMES", "SIZE_BINS", "P2SeparabilityError", "auc", "bin_statistics", "check_e1", "context_leakage",
    "crop_and_resize", "crop_window", "derived_seed", "descriptive_counts", "floor_free_config", "gain_table",
    "house_bootstrap_rates", "in_scope_object", "is_border_mask", "is_full_frame", "mask_box", "needed_fragments",
    "pass_rule", "passes_depth_rule", "pool_crop", "pool_floor_free", "protocol_constants", "ring_mask", "sample_pairs",
    "scheme_vectors", "score_pair", "score_pairs", "size_bin", "summarise_rows", "validate_protocol", "validate_regions",
]
