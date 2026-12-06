"""P2-03a (D-225-P3 items 2 and 4): multi-scale admission of one cache frame, as a pure core.

The registered arm MS (Rb-ERI-MS) admits every instance-label region of >= 64 px that passes the frozen depth rule.
Regions of >= 196 px are the frozen instance-cache fragments, byte for byte (descriptor F of the frozen front end).  A
region in [64, 196) gets a new fragment record whose descriptors are the crop descriptor C of D-225-P item 4 (arm MS)
or the floor-free full-frame descriptor F (ablation MS-F); a crop failure (``crop_support_insufficient``) or a depth-rule
failure drops the region and is counted.  Order and the per-frame cap are the frozen ones: the frozen
``admit_proposals`` (duplicate digests and more than 64 admitted fragments fail the frame, nothing is truncated; the
order is by mask digest) with its floor set to 64, then fragment IDs by position, as the frozen cache builder numbers
them.  The frame is sealed with the frozen ``build_frame`` (same frontend identity and descriptor asset digests as the
frozen cache, so the frozen reader accepts it); the MS identity is the separate MS seal of ``ms_seal``.

Mechanism checks (D-225-P3 item 4) that are pure functions of one frame:

- M1 (``m1_frame``): the >= 196 px fragments of the MS frame equal the frozen frame's in every field but the positional
  ``fragment_id``, their masks are equal pixel for pixel, and the MS frame with every small fragment removed
  (``strip_small``) serialises to exactly the bytes of the frozen frame (``json.dumps``, the frozen writer's encoding),
  frame seal included;
- M3 (``m3_frame``): every cached mask equals one whole label region of the private instance image (purity 1).

Nothing here reads a file, loads a model or runs a simulator; ``ops/p2/p2_03_cache.py`` does that and calls these.
Frozen code is imported, never copied: ``vsmt.lean_frontend_cache`` (masks, admission, records, seals) and the P2-01
core (crop window, pooling, depth rule, the label-region check).

Example (one frame).  The frozen frame holds a sofa (2,310 px) and a wall (9,800 px) as ``fragment:0000`` and
``fragment:0001``.  The instance image also holds a mug of 97 px and a pen of 40 px.  The pen is below 64 px and only
counted.  The mug passes the depth rule and its crop pool passes the floor, so it is admitted with C.  Sorted by digest
the three masks may come out as mug, sofa, wall: the MS frame then holds ``fragment:0000`` (mug, new record),
``fragment:0001`` (the frozen sofa record with its ID changed) and ``fragment:0002`` (the frozen wall record).
``strip_small`` of it gives back the frozen frame exactly.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np

from identity_revision import p2_01_core as core
from identity_revision import p2_01_episode as ep
from vsmt import lean_frontend_cache as fc
from vsmt.l1_masks import AnonymousMask

SCHEMA_VERSION = "p2-03a-admission-v1"
#: D-225-P3 Q5: the admission floor (the lowest bin that passed P2-01).
FLOOR_PX = 64
#: The frozen floor (``lean_frontend_cache.MINIMUM_VISIBLE_PIXELS``): at and above it a fragment is the frozen one.
FROZEN_FLOOR_PX = fc.MINIMUM_VISIBLE_PIXELS
#: The frozen per-frame cap; more admitted fragments fail the frame (frozen rule), they are never truncated.
CAP = fc.MAXIMUM_PROPOSALS_PER_FRAME
#: Arm MS describes a small fragment by crop re-encoding C, ablation MS-F by floor-free full-frame pooling F (Q4).
VARIANTS = ("MS", "MS-F")
SMALL_SCHEME = {"MS": "C", "MS-F": "F"}
DROP_DEPTH = "depth_rule"
DROP_CROP = core.FAILURE_CROP_SUPPORT
DROP_REASONS = (DROP_DEPTH, DROP_CROP)
#: The admission rule the MS seal binds (its digest is ``ADMISSION_SHA256``).
ADMISSION = {
    "decision": "D-225-P3 item 2 (approved 2026-12-06)",
    "floor_px": FLOOR_PX, "frozen_floor_px": FROZEN_FLOOR_PX, "cap_per_frame": CAP,
    "regions": "every registered instance-label region of the private instance image (lean_frontend_cache.instance_label_masks)",
    "depth_rule": "frozen: at least max(32, 25 %) valid depth points (backproject_public_entity_geometry); a failure drops a small region",
    "order": "lean_frontend_cache.admit_proposals with minimum_pixels 64 (digest order, duplicates and overflow fail the frame)",
    "fragment_ids": "fragment:<position> in that order, as the frozen cache builder numbers them",
    "frozen_fragments": "regions of >= 196 px keep the frozen record in every field but fragment_id",
    "small_descriptor": {"MS": "C, D-225-P item 4 (crop, floor kept); a floor refusal drops the region",
                         "MS-F": "F, D-225-P item 4 (full frame, floor free), on the regions MS admits"},
    "descriptor_sets": list(fc.DESCRIPTOR_SETS),
    "crop": {"scale": core.CROP_SCALE, "min_px": core.CROP_MIN_PX, "max_px": core.CROP_MAX_PX},
    "frame_seal": "lean_frontend_cache.build_frame with the D-223 frontend digest and the registered descriptor asset digests",
}


class P2AdmissionError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2AdmissionError(code)


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


ADMISSION_SHA256 = canonical_sha256(ADMISSION)


# --------------------------------------------------------------------------
# one frame's regions
# --------------------------------------------------------------------------

def anonymous_mask(mask: Any, ordinal: int) -> AnonymousMask:
    """The frozen ``AnonymousMask`` of one boolean mask (the fields the frozen S1-03 builder fills).

    ``mask_sha256`` is ``lean_frontend_cache.mask_sha256_of``, the same bytes as the builder's
    ``sha([height, width, *values])``.
    """

    binary = np.ascontiguousarray(np.asarray(mask, dtype=bool))
    _require(binary.ndim == 2, "mask_not_two_dimensional")
    return AnonymousMask(
        region_id=f"region:{int(ordinal):04d}", mask_sha256=fc.mask_sha256_of(binary),
        height=int(binary.shape[0]), width=int(binary.shape[1]),
        row_major_values=tuple(binary.reshape(-1).astype(np.uint8).tolist()),
        visible_pixel_count=int(binary.sum()),
        touches_border=bool(binary[0].any() or binary[-1].any() or binary[:, 0].any() or binary[:, -1].any()))


def frame_regions(label_image: Any, label_values: Sequence[int], frozen_digests: Sequence[str]) -> dict[str, Any]:
    """Split one frame's instance-label regions by the two floors and check the frozen fragments.

    ``label_values`` are the frame's registered labels (``object_id_to_entity_id`` values); ``frozen_digests`` the
    sealed frozen frame's ``mask_sha256`` list.  The >= 196 px regions, in digest order, must be exactly those digests
    (``frozen_fragments_not_reproduced`` otherwise).  Returns::

        {"frozen": [{"label": 3, "mask": <bool 224x224>, "digest": "...", "pixels": 2310}, ...],
         "small": [{"label": 7, "mask": ..., "digest": "...", "pixels": 97}, ...],
         "below_floor": 1}
    """

    image = np.asarray(label_image)
    present = {int(v) for v in np.unique(image).tolist()}
    masks = fc.instance_label_masks(image, [int(v) for v in label_values])
    rows = []
    for mask in masks:
        under = np.unique(image[mask])
        _require(under.size == 1 and int(under[0]) in present, "region_not_one_label")
        rows.append({"label": int(under[0]), "mask": mask, "digest": fc.mask_sha256_of(mask), "pixels": int(mask.sum())})
    frozen = [row for row in rows if row["pixels"] >= FROZEN_FLOOR_PX]
    _require([row["digest"] for row in frozen] == list(frozen_digests), "frozen_fragments_not_reproduced")
    small = [row for row in rows if FLOOR_PX <= row["pixels"] < FROZEN_FLOOR_PX]
    return {"frozen": frozen, "small": small, "below_floor": sum(1 for row in rows if row["pixels"] < FLOOR_PX)}


def small_plan_row(region: Mapping[str, Any], *, depth_ok: bool) -> dict[str, Any]:
    """The plan of one small region: what the encoder needs (window) and whether the depth rule already dropped it.

    Example: a 9 x 7 px mug region at rows 100-108, columns 50-56 gives
    ``{"label": 7, "digest": "ab...", "pixels": 63, "depth_ok": True,
    "window": {"top": 91, "left": 40, "side": 28, "longer_side": 9}, "full_frame": False}``.
    """

    window = core.crop_window(region["mask"])
    return {"label": int(region["label"]), "digest": str(region["digest"]), "pixels": int(region["pixels"]),
            "depth_ok": bool(depth_ok), "window": window, "full_frame": bool(core.is_full_frame(window))}


# --------------------------------------------------------------------------
# descriptors of a small region
# --------------------------------------------------------------------------

def small_descriptors(pooled: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The per-variant descriptors of one small region from its pooled values, or the drop reason.

    ``pooled[set]`` is ``{"F": vector, "C": vector or None}`` for both descriptor sets (``p2_01_episode.pooled_descriptors``
    on that set's token grids).  The floor treats both sets alike (same mask, same patch grid), so C is missing in both
    or in neither; otherwise ``crop_floor_differs_between_sets``.  Returns
    ``{"admitted": True, "MS": {"vits14": [...], "vitb14": [...]}, "MS-F": {...}}`` or
    ``{"admitted": False, "reason": "crop_support_insufficient"}``.  MS-F uses F on exactly the regions MS admits.
    """

    _require(set(pooled) == set(fc.DESCRIPTOR_SETS), "descriptor_sets_missing")
    missing = [name for name in fc.DESCRIPTOR_SETS if pooled[name].get("C") is None]
    _require(len(missing) in (0, len(fc.DESCRIPTOR_SETS)), "crop_floor_differs_between_sets")
    if missing:
        return {"admitted": False, "reason": DROP_CROP}
    out: dict[str, Any] = {"admitted": True}
    for variant, scheme in SMALL_SCHEME.items():
        out[variant] = {}
        for name in fc.DESCRIPTOR_SETS:
            vector = np.asarray(pooled[name][scheme], dtype=np.float64)
            _require(vector.shape == (fc.DESCRIPTOR_DIMENSIONS[name],) and bool(np.isfinite(vector).all()),
                     f"descriptor_invalid:{name}:{scheme}")
            out[variant][name] = [float(v) for v in vector]
    return out


# --------------------------------------------------------------------------
# the MS frame
# --------------------------------------------------------------------------

def _frame_from(frozen_frame: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], *,
                descriptor_asset_sha256s: Mapping[str, str]) -> dict[str, Any]:
    return fc.build_frame(
        tick=int(frozen_frame["tick"]), frame_digest=str(frozen_frame["frame_digest"]),
        camera_position_m=frozen_frame["camera_position_m"], camera_forward=frozen_frame["camera_forward"],
        fragments=rows, surfaces=frozen_frame["surfaces"], free_space=frozen_frame["free_space"],
        visibility=frozen_frame["visibility"], frontend_config_sha256=fc.D223_FRONTEND_CONFIG_SHA256,
        descriptor_asset_sha256s=descriptor_asset_sha256s)


def ms_frame(frozen_frame: Mapping[str, Any], frozen_masks: Any, small: Sequence[Mapping[str, Any]], *,
             depth_m: Any, calibration: Mapping[str, Any], pose: Mapping[str, Any], geometry_config: Any,
             descriptor_asset_sha256s: Mapping[str, str]) -> tuple[dict[str, Any], list[np.ndarray]]:
    """One sealed MS (or MS-F) frame and its masks in cache fragment order.

    ``frozen_frame`` and ``frozen_masks`` (bool [n, H, W]) are the frozen frame as read; ``small`` holds the admitted
    small regions ``{"mask", "descriptors": {"vits14": [...], "vitb14": [...]}}`` of the variant; the geometry inputs
    are the frozen builder's (public depth, intrinsics, causal pose).  The camera position of ``pose`` must be the
    frozen frame's.  Returns ``(frame, masks)``; ``build_frame`` recomputes the frame seal.
    """

    masks = np.asarray(frozen_masks, dtype=bool)
    records = list(frozen_frame["fragments"])
    _require(masks.shape[0] == len(records), "frozen_masks_do_not_match_the_frame")
    _require([float(v) for v in pose["position_m"]] == [float(v) for v in frozen_frame["camera_position_m"]],
             "pose_is_not_the_frozen_frame_pose")
    big: dict[str, tuple[Mapping[str, Any], np.ndarray]] = {}
    proposals = []
    for index, record in enumerate(records):
        _require(fc.mask_sha256_of(masks[index]) == record["mask_sha256"], "frozen_mask_digest_differs")
        big[str(record["mask_sha256"])] = (record, masks[index])
        proposals.append(anonymous_mask(masks[index], index))
    extra: dict[str, Mapping[str, Any]] = {}
    for offset, item in enumerate(small):
        pixels = int(np.asarray(item["mask"], dtype=bool).sum())
        _require(FLOOR_PX <= pixels < FROZEN_FLOOR_PX, "small_region_outside_the_small_range")
        proposal = anonymous_mask(item["mask"], len(records) + offset)
        extra[proposal.mask_sha256] = item
        proposals.append(proposal)
    try:
        admitted = fc.admit_proposals(proposals, minimum_pixels=FLOOR_PX, maximum=CAP)
    except fc.LeanFrontendCacheError as exc:
        raise P2AdmissionError(f"{exc.reason}:{exc.detail}") from exc
    _require(len(admitted) == len(proposals), "admission_dropped_a_region")
    rows: list[dict[str, Any]] = []
    out_masks: list[np.ndarray] = []
    for ordinal, proposal in enumerate(admitted):
        fragment_id = f"fragment:{ordinal:04d}"
        if proposal.mask_sha256 in big:
            record, mask = big[proposal.mask_sha256]
            rows.append({**record, "fragment_id": fragment_id})
            out_masks.append(np.ascontiguousarray(mask))
            continue
        item = extra[proposal.mask_sha256]
        try:
            rows.append(fc.build_fragment(ordinal=ordinal, mask=proposal, depth_m=depth_m, calibration=calibration, pose=pose,
                                          geometry_config=geometry_config, descriptors=item["descriptors"]))
        except fc.LeanFrontendCacheError as exc:
            raise P2AdmissionError(f"{exc.reason}:{exc.detail}") from exc
        out_masks.append(np.ascontiguousarray(np.asarray(item["mask"], dtype=bool)))
    return _frame_from(frozen_frame, rows, descriptor_asset_sha256s=descriptor_asset_sha256s), out_masks


def strip_small(frame: Mapping[str, Any], masks: Any, *, descriptor_asset_sha256s: Mapping[str, str]
                ) -> tuple[dict[str, Any], list[np.ndarray]]:
    """The frame with every fragment below 196 px removed, the rest renumbered by position, the seal recomputed.

    Applied to an MS frame it must give the frozen frame (M1); M2 replays a cache of stripped frames.
    """

    stack = np.asarray(masks, dtype=bool)
    _require(stack.shape[0] == len(frame["fragments"]), "masks_do_not_match_the_frame")
    rows, kept = [], []
    for index, record in enumerate(frame["fragments"]):
        if int(record["pixel_count"]) < FROZEN_FLOOR_PX:
            continue
        rows.append({**record, "fragment_id": f"fragment:{len(rows):04d}"})
        kept.append(np.ascontiguousarray(stack[index]))
    return _frame_from(frame, rows, descriptor_asset_sha256s=descriptor_asset_sha256s), kept


# --------------------------------------------------------------------------
# mechanism checks M1 and M3 on one frame
# --------------------------------------------------------------------------

def m1_frame(ms: Mapping[str, Any], ms_masks: Any, frozen: Mapping[str, Any], frozen_masks: Any, *,
             descriptor_asset_sha256s: Mapping[str, str]) -> dict[str, Any]:
    """M1 on one frame: the >= 196 px part of an MS frame against the frozen frame.

    Returns ``{"tick", "identical", "fields_equal", "masks_equal", "bytes_equal", "small_fragments",
    "small_out_of_range"}``; ``identical`` needs all three equalities and every small fragment within [64, 196).
    """

    stack = np.asarray(ms_masks, dtype=bool)
    frozen_stack = np.asarray(frozen_masks, dtype=bool)
    big = [(i, row) for i, row in enumerate(ms["fragments"]) if int(row["pixel_count"]) >= FROZEN_FLOOR_PX]
    small = [row for row in ms["fragments"] if int(row["pixel_count"]) < FROZEN_FLOOR_PX]
    frozen_rows = list(frozen["fragments"])
    fields_equal = len(big) == len(frozen_rows) and all(
        {k: v for k, v in row.items() if k != "fragment_id"} == {k: v for k, v in ref.items() if k != "fragment_id"}
        for (_, row), ref in zip(big, frozen_rows))
    masks_equal = (len(big) == frozen_stack.shape[0] and stack.shape[0] == len(ms["fragments"])
                   and all(bool(np.array_equal(stack[i], frozen_stack[n])) for n, (i, _) in enumerate(big)))
    bytes_equal = False
    if stack.shape[0] == len(ms["fragments"]):
        stripped, _ = strip_small(ms, stack, descriptor_asset_sha256s=descriptor_asset_sha256s)
        bytes_equal = json.dumps(stripped) == json.dumps(dict(frozen))
    out_of_range = sum(1 for row in small if int(row["pixel_count"]) < FLOOR_PX)
    return {"tick": int(ms["tick"]), "identical": bool(fields_equal and masks_equal and bytes_equal and out_of_range == 0),
            "fields_equal": bool(fields_equal), "masks_equal": bool(masks_equal), "bytes_equal": bool(bytes_equal),
            "small_fragments": len(small), "small_out_of_range": out_of_range}


def m3_frame(label_image: Any, label_values: Sequence[int], masks: Any, frame: Mapping[str, Any]) -> dict[str, Any]:
    """M3 on one frame: every cached mask is one whole registered label region of the instance image (purity 1).

    Uses the P2-01 check ``admitted_labels`` (each mask reproduces its sealed digest and equals ``image == label`` for
    one non-zero label).  Returns ``{"tick", "pure", "fragments", "small_fragments", "reason"}``.
    """

    digests = [str(row["mask_sha256"]) for row in frame["fragments"]]
    small = sum(1 for row in frame["fragments"] if int(row["pixel_count"]) < FROZEN_FLOOR_PX)
    base = {"tick": int(frame["tick"]), "fragments": len(digests), "small_fragments": small}
    try:
        labels = ep.admitted_labels(label_image, masks, digests, fc.mask_sha256_of)
    except ep.P2EpisodeError as exc:
        return {**base, "pure": False, "reason": str(exc)}
    registered = {int(v) for v in label_values}
    if not set(labels) <= registered:
        return {**base, "pure": False, "reason": "label_not_registered"}
    pixels_ok = all(int(row["pixel_count"]) == int(np.asarray(masks, dtype=bool)[n].sum())
                    for n, row in enumerate(frame["fragments"]))
    if not pixels_ok:
        return {**base, "pure": False, "reason": "pixel_count_differs_from_mask"}
    return {**base, "pure": True, "reason": None}


# --------------------------------------------------------------------------
# the MS seal
# --------------------------------------------------------------------------

MS_SEAL_FILE = "p2_ms_seal.json"


def ms_seal(*, variant: str, frozen_episode_seal: Mapping[str, Any], episode_seal: Mapping[str, Any],
            counts: Mapping[str, Any], encoder: Mapping[str, Any], code_commit: str | None) -> dict[str, Any]:
    """The MS identity of one episode cache, beside the frozen-format ``episode_seal.json``.

    Example::

        {"schema_version": "p2-03a-admission-v1", "variant": "MS", "admission_sha256": "...",
         "frozen_episode_seal_sha256": "...", "episode_seal_sha256": "...", "frames": 808,
         "counts": {"fragments_frozen": 8260, "small_admitted": 1950, "dropped": {"depth_rule": 12, ...}},
         "encoder": {"vitb14": {"sha256": "..."}, ...}, "code_commit": "...", "payload_sha256": "..."}
    """

    _require(variant in VARIANTS, f"variant_unknown:{variant}")
    body = {"schema_version": SCHEMA_VERSION, "variant": variant, "admission": ADMISSION, "admission_sha256": ADMISSION_SHA256,
            "frozen_episode_seal_sha256": str(frozen_episode_seal["payload_sha256"]),
            "episode_seal_sha256": str(episode_seal["payload_sha256"]),
            "frames": int(episode_seal["episode_frame_count"]), "mask_source": fc.sealed_mask_source(episode_seal),
            "counts": dict(counts), "encoder": dict(encoder), "code_commit": code_commit}
    return {**body, "payload_sha256": canonical_sha256(body)}


def verify_ms_seal(seal: Mapping[str, Any], *, variant: str, episode_seal: Mapping[str, Any]) -> None:
    """Refuse an episode cache that is not the registered admission of ``variant`` or whose seals do not chain.

    Codes: ``ms_seal_payload_differs``, ``ms_seal_variant_differs``, ``ms_seal_admission_differs``,
    ``ms_seal_episode_seal_differs``, ``ms_seal_mask_source_differs``.
    """

    body = {k: v for k, v in seal.items() if k != "payload_sha256"}
    _require(canonical_sha256(body) == seal.get("payload_sha256"), "ms_seal_payload_differs")
    _require(seal.get("variant") == variant, "ms_seal_variant_differs")
    _require(seal.get("admission_sha256") == ADMISSION_SHA256 and canonical_sha256(seal.get("admission")) == ADMISSION_SHA256,
             "ms_seal_admission_differs")
    _require(seal.get("episode_seal_sha256") == episode_seal.get("payload_sha256"), "ms_seal_episode_seal_differs")
    _require(seal.get("mask_source") == fc.MASK_SOURCE_INSTANCE == fc.sealed_mask_source(episode_seal),
             "ms_seal_mask_source_differs")


__all__ = [
    "ADMISSION", "ADMISSION_SHA256", "CAP", "DROP_CROP", "DROP_DEPTH", "DROP_REASONS", "FLOOR_PX", "FROZEN_FLOOR_PX",
    "MS_SEAL_FILE", "P2AdmissionError", "SMALL_SCHEME", "VARIANTS", "anonymous_mask", "canonical_sha256", "frame_regions",
    "m1_frame", "m3_frame", "ms_frame", "ms_seal", "small_descriptors", "small_plan_row", "strip_small", "verify_ms_seal",
]
