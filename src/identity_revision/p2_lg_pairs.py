"""L-G (learned grouping): public features of the mask pairs of one SAM 2.1 frame, the O-G target of each pair, and
the grouping of a frame's masks from pair probabilities.

Registered in ``docs/reviews/2026-12-16_p2_sam2_lg_registration.md`` (user ruling of 2026-12-16, "登记学习式分组",
after GR's reading R-G ``short``).  L-G imitates O-G (``p2_gr_grouping.truth_plan``) from public inputs: a head scores
every pair of masks of a frame (``p2_lg_head``), the masks are grouped from those scores (``average_linkage``), and
each group goes through O-G's own plan (``p2_gr_grouping.group_plan``): nested members removed, the rest joined.

Pair rows (``frame_pairs``).  Every unordered pair of the frame's fragments, ``small`` the one with fewer pixels (ties
by fragment ID).  Inputs are public only: the masks, the frame's public depth, each fragment's cached record
(``pixel_count``, ``descriptor_vitb14``, ``centroid_m``, ``aabb_min_m``, ``aabb_max_m``, ``depth_valid_ratio``) and
its projected descriptor (the frozen ReID projection the runner gives the memory).  The fields, in ``FIELDS`` order:

- ``rel_nested``, ``rel_overlapping``, ``rel_touching``, ``rel_apart``: ``p2_03b_candidates.pair_relation`` as 0/1;
- ``containment``: shared pixels over the small mask's pixels; ``iou``: shared over the union; ``ratio``: small
  pixels over large pixels; ``pixels_small``, ``pixels_large``;
- ``cosine_reid``: cosine of the two projected descriptors; ``cosine_vitb14``: cosine of the cached DINOv2 ViT-B/14
  descriptors;
- ``centroid_distance_m``; ``aabb_gap_m``: length of the per-axis gaps between the two 3D boxes (0 when they meet);
  ``aabb_iou``: their volume IoU;
- ``median_depth_gap_m``: the difference of the two masks' median valid depths (0 when either has none);
- ``contact_pixels``: pixels of either mask outside the other and 4-adjacent to it; ``contact_depth_step_m``: the
  difference of the median valid depths of those two bands (0 without contact or valid depth);
- ``union_box_fill``: union pixels over the area of the union's 2D box; ``box_gap_px``: length of the row and column
  gaps between the two 2D boxes (0 when they meet);
- ``depth_valid_min``: the smaller ``depth_valid_ratio``.

Target (``pair_target``), private and training only: 1 when both masks carry the same in-scope private label
(``p2_02_errors.in_scope_instance``), the pairs O-G groups; 0 otherwise, including two masks of one wall or floor and
pairs with an unlabelled mask.

Grouping (``average_linkage``): every fragment starts alone; the two groups with the highest mean pair probability
merge while that mean is at least ``GROUP_MIN_PROBABILITY`` (0.5); ties by the sorted member lists.  Groups of one
are dropped from the output.

Calibrated threshold (``calibrated_threshold``; arm L-G-c, ``docs/reviews/2026-12-16_p2_sam2_lg_registration.md``
Section 13).  The head is trained with binary cross-entropy whose positive term is weighted by w = negatives /
positives (``p2_lg_head.train``).  That loss is minimised by sigma(logit) = w q / (w q + 1 - q), where q is the
probability that the pair is one object; q = 0.5 is therefore the score w / (1 + w), not 0.5.  With the head of seed
7 (w = 40.73) the calibrated threshold is 0.9760.

Example (one 6 x 6 frame): a bin (12 px) and its lid (4 px, all inside the bin) and a mug apart from both.  The pair
(lid, bin) has ``rel_nested`` 1, ``containment`` 1.0, ``ratio`` 0.333; (mug, bin) has ``rel_apart`` 1 and
``containment`` 0.  With probabilities {(lid, bin): 0.93, (mug, bin): 0.04, (mug, lid): 0.02} ``average_linkage``
returns ``[["bin", "lid"]]`` and ``group_plan`` removes the lid into the bin.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from identity_revision import p2_02_errors as errors
from identity_revision import p2_03b_candidates as cands

SCHEMA_VERSION = "p2-lg-pairs-v1"
RELATIONS = ("nested", "overlapping", "touching", "apart")
#: field -> encoding: identity, standardize ((x - mean) / std) or log1p_standardize (log1p first)
ENCODING = {
    "rel_nested": "identity", "rel_overlapping": "identity", "rel_touching": "identity", "rel_apart": "identity",
    "containment": "identity", "iou": "identity", "ratio": "identity",
    "pixels_small": "log1p_standardize", "pixels_large": "log1p_standardize",
    "cosine_reid": "standardize", "cosine_vitb14": "standardize",
    "centroid_distance_m": "log1p_standardize", "aabb_gap_m": "log1p_standardize", "aabb_iou": "identity",
    "median_depth_gap_m": "log1p_standardize", "contact_pixels": "log1p_standardize",
    "contact_depth_step_m": "log1p_standardize", "union_box_fill": "identity", "box_gap_px": "log1p_standardize",
    "depth_valid_min": "identity",
}
FIELDS = tuple(ENCODING)
GROUP_MIN_PROBABILITY = 0.5


class P2LgPairsError(ValueError):
    """A malformed frame or an inconsistent argument."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2LgPairsError(code)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    u, v = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    norm = float(np.linalg.norm(u) * np.linalg.norm(v))
    return float(u @ v) / norm if norm > 0.0 else 0.0


def _median_valid(depth: np.ndarray, mask: np.ndarray) -> float | None:
    values = depth[mask]
    values = values[np.isfinite(values) & (values > 0.0)]
    return float(np.median(values)) if values.size else None


def _gap(a: float | None, b: float | None) -> float:
    return 0.0 if a is None or b is None else abs(a - b)


def _grow(mask: np.ndarray) -> np.ndarray:
    """The mask and its 4-neighbours."""

    out = mask.copy()
    out[1:] |= mask[:-1]
    out[:-1] |= mask[1:]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def _box_gap(lo_a: Sequence[float], hi_a: Sequence[float], lo_b: Sequence[float], hi_b: Sequence[float]) -> float:
    gaps = [max(0.0, float(lo_b[k]) - float(hi_a[k]), float(lo_a[k]) - float(hi_b[k])) for k in range(len(lo_a))]
    return math.sqrt(sum(g * g for g in gaps))


def _box_iou(lo_a: Sequence[float], hi_a: Sequence[float], lo_b: Sequence[float], hi_b: Sequence[float]) -> float:
    inter, vol_a, vol_b = 1.0, 1.0, 1.0
    for k in range(len(lo_a)):
        inter *= max(0.0, min(float(hi_a[k]), float(hi_b[k])) - max(float(lo_a[k]), float(lo_b[k])))
        vol_a *= max(0.0, float(hi_a[k]) - float(lo_a[k]))
        vol_b *= max(0.0, float(hi_b[k]) - float(lo_b[k]))
    union = vol_a + vol_b - inter
    return inter / union if union > 0.0 else 0.0


def frame_pairs(fragments: Sequence[Mapping[str, Any]], masks: Any, depth: Any,
                projected: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    """Every pair of one frame: ``{"pairs": [(small, large), ...], "relations": [...], "x": float64 [P, F]}``.

    ``fragments``: the cached fragment records in frame order; ``masks``: their boolean masks [N, H, W]; ``depth``: the
    public depth [H, W] in metres; ``projected``: fragment ID -> projected descriptor."""

    ids = [str(row["fragment_id"]) for row in fragments]
    stack = np.asarray(masks, dtype=bool)
    depth = np.asarray(depth, dtype=np.float64)
    _require(stack.ndim == 3 and stack.shape[0] == len(ids), "masks_do_not_match_fragments")
    _require(depth.shape == stack.shape[1:], "depth_shape_differs_from_masks")
    _require(len(set(ids)) == len(ids), "fragment_id_duplicate")
    _require(set(projected) >= set(ids), "projected_descriptor_missing")
    sizes = stack.reshape(stack.shape[0], -1).sum(axis=1).astype(np.int64)
    _require(bool((sizes > 0).all()), "mask_empty")
    height, width = stack.shape[1:]
    boxes = []
    for mask in stack:
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        boxes.append((int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])))
    medians = [_median_valid(depth, mask) for mask in stack]
    pairs, relations, rows_out = [], [], []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            s, l = (i, j) if (sizes[i], ids[i]) < (sizes[j], ids[j]) else (j, i)
            a, b = boxes[s], boxes[l]
            # the meeting window of the boxes grown by one pixel holds every shared pixel and every contact
            r0, r1 = max(a[0], b[0]) - 1, min(a[1], b[1]) + 1
            c0, c1 = max(a[2], b[2]) - 1, min(a[3], b[3]) + 1
            inter, contact, step = 0, 0, 0.0
            relation = "apart"
            if r0 <= r1 and c0 <= c1:
                r0, c0, r1, c1 = max(r0, 0), max(c0, 0), min(r1, height - 1), min(c1, width - 1)
                ms, ml = stack[s, r0:r1 + 1, c0:c1 + 1], stack[l, r0:r1 + 1, c0:c1 + 1]
                inter = int(np.logical_and(ms, ml).sum())
                if inter / int(sizes[s]) >= cands.NESTED_MIN_CONTAINMENT:
                    relation = "nested"
                elif inter > 0:
                    relation = "overlapping"
                else:
                    relation = "touching" if bool(np.logical_and(_grow(ms), ml).any()) else "apart"
                band_s = ms & ~ml & _grow(ml)
                band_l = ml & ~ms & _grow(ms)
                contact = int(band_s.sum() + band_l.sum())
                window = depth[r0:r1 + 1, c0:c1 + 1]
                step = _gap(_median_valid(window, band_s), _median_valid(window, band_l))
            fs, fl = fragments[s], fragments[l]
            union = int(sizes[s] + sizes[l] - inter)
            ur0, ur1, uc0, uc1 = min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])
            row_gap = max(0, b[0] - a[1] - 1, a[0] - b[1] - 1)
            col_gap = max(0, b[2] - a[3] - 1, a[2] - b[3] - 1)
            values = {
                "rel_nested": float(relation == "nested"), "rel_overlapping": float(relation == "overlapping"),
                "rel_touching": float(relation == "touching"), "rel_apart": float(relation == "apart"),
                "containment": inter / float(sizes[s]), "iou": inter / float(union), "ratio": float(sizes[s]) / float(sizes[l]),
                "pixels_small": float(sizes[s]), "pixels_large": float(sizes[l]),
                "cosine_reid": _cosine(projected[ids[s]], projected[ids[l]]),
                "cosine_vitb14": _cosine(fs["descriptor_vitb14"], fl["descriptor_vitb14"]),
                "centroid_distance_m": float(np.linalg.norm(np.asarray(fs["centroid_m"], dtype=np.float64)
                                                            - np.asarray(fl["centroid_m"], dtype=np.float64))),
                "aabb_gap_m": _box_gap(fs["aabb_min_m"], fs["aabb_max_m"], fl["aabb_min_m"], fl["aabb_max_m"]),
                "aabb_iou": _box_iou(fs["aabb_min_m"], fs["aabb_max_m"], fl["aabb_min_m"], fl["aabb_max_m"]),
                "median_depth_gap_m": _gap(medians[s], medians[l]),
                "contact_pixels": float(contact), "contact_depth_step_m": step,
                "union_box_fill": union / float((ur1 - ur0 + 1) * (uc1 - uc0 + 1)),
                "box_gap_px": math.hypot(row_gap, col_gap),
                "depth_valid_min": min(float(fs["depth_valid_ratio"]), float(fl["depth_valid_ratio"])),
            }
            pairs.append((ids[s], ids[l]))
            relations.append(relation)
            rows_out.append([values[name] for name in FIELDS])
    x = np.asarray(rows_out, dtype=np.float64).reshape(len(rows_out), len(FIELDS))
    _require(bool(np.isfinite(x).all()), "pair_field_not_finite")
    return {"pairs": pairs, "relations": relations, "x": x}


def pair_target(label_a: str | None, label_b: str | None) -> int:
    """1 when O-G groups the two masks: one in-scope private label."""

    return int(label_a is not None and label_a == label_b and errors.in_scope_instance(label_a))


def calibrated_threshold(pos_weight: float) -> float:
    """The score of a head trained with positive weight ``pos_weight`` at which the pair is one object with
    probability 0.5: w / (1 + w)."""

    w = float(pos_weight)
    _require(math.isfinite(w) and w > 0.0, "pos_weight_not_positive")
    return w / (1.0 + w)


def average_linkage(fragment_ids: Sequence[str], pairs: Sequence[tuple[str, str]], probabilities: Sequence[float], *,
                    threshold: float = GROUP_MIN_PROBABILITY) -> list[list[str]]:
    """The groups of two or more fragments, each sorted, in the order of their first member."""

    ids = [str(f) for f in fragment_ids]
    _require(len(pairs) == len(probabilities), "pairs_and_probabilities_differ")
    index = {f: n for n, f in enumerate(ids)}
    table = np.full((len(ids), len(ids)), np.nan)
    for (a, b), p in zip(pairs, probabilities):
        _require(a in index and b in index and a != b, "pair_names_an_unknown_fragment")
        table[index[a], index[b]] = table[index[b], index[a]] = float(p)
    _require(bool(np.isfinite(table[~np.eye(len(ids), dtype=bool)]).all()) or len(ids) < 2, "pair_table_incomplete")
    groups = [[n] for n in range(len(ids))]
    while len(groups) >= 2:
        best = None
        for g in range(len(groups)):
            for h in range(g + 1, len(groups)):
                mean = float(table[np.ix_(groups[g], groups[h])].mean())
                key = (mean, [-1 * v for v in sorted(groups[g] + groups[h])])
                if mean >= threshold and (best is None or key > best[0]):
                    best = (key, g, h)
        if best is None:
            break
        _, g, h = best
        groups[g] = sorted(groups[g] + groups[h])
        del groups[h]
    out = [sorted(ids[n] for n in group) for group in groups if len(group) >= 2]
    return sorted(out, key=lambda group: index[group[0]])


def grouped_pair_counts(pairs: Sequence[tuple[str, str]], relations: Sequence[str], targets: Sequence[int],
                        groups: Sequence[Sequence[str]]) -> dict[str, dict[str, int]]:
    """Per relation (and ``all``): pairs, positives, pairs put in one group, and of those the positives."""

    member = {f: n for n, group in enumerate(groups) for f in group}
    out = {name: {"pairs": 0, "positives": 0, "grouped": 0, "grouped_positives": 0} for name in (*RELATIONS, "all")}
    for (a, b), relation, y in zip(pairs, relations, targets):
        grouped = a in member and member.get(a) == member.get(b)
        for name in (relation, "all"):
            out[name]["pairs"] += 1
            out[name]["positives"] += int(y)
            out[name]["grouped"] += int(grouped)
            out[name]["grouped_positives"] += int(grouped and y)
    return out


def precision_recall(counts: Mapping[str, Mapping[str, int]]) -> dict[str, dict[str, float | None]]:
    """Grouped-pair precision (positives among grouped pairs) and recall (grouped among positives), per relation."""

    out = {}
    for name, c in counts.items():
        out[name] = {"precision": c["grouped_positives"] / c["grouped"] if c["grouped"] else None,
                     "recall": c["grouped_positives"] / c["positives"] if c["positives"] else None,
                     "pairs": int(c["pairs"]), "positives": int(c["positives"]), "grouped": int(c["grouped"])}
    return out


__all__ = ["ENCODING", "FIELDS", "GROUP_MIN_PROBABILITY", "P2LgPairsError", "RELATIONS", "SCHEMA_VERSION",
           "average_linkage", "calibrated_threshold", "frame_pairs", "grouped_pair_counts", "pair_target", "precision_recall"]
