"""P2-03b (P2-03b-P items 5 and 7): public SPLIT and MERGE candidates at a repair tick, their features and the seal.

Pure functions on public inputs only: the committed memory after the frozen deduplication of the tick, the executor
fields of every committed fragment (``p2_02_observer.FragmentStore``; ``descriptor`` is the projected F, here FP), the
projected crop descriptor of each fragment (C·P, here CP; ``CpTable``) and the same-frame mask relations
(``frame_relations``).  No label, truth or future frame is read here.  ``p2_03b_teacher`` labels the rows only after
``seal_rows`` has sealed them.

Candidate types (item 5):
- ``split`` on a record that is not closed and shares no evidence key with another memory entity, one candidate per
  firing symptom (duplicates of one partition are joined, their symptoms listed together):
  - ``s1`` two fragments of one frame (on SAM 2.1 only pairs that are ``apart`` count, ``S1_MODES``); partition:
    2-means on FP seeded by the counting pair of lowest FP cosine (ties: earliest tick, then keys);
  - ``s2`` consecutive evidence more than 1.0 m apart with no RETRACT or REACTIVATE between; partition: the evidence
    before against after the largest such jump;
  - ``s3`` 2-means on FP (``p2_02_oracle.two_means``) with cluster-mean cosine < 0.6 and at least 2 fragments per
    cluster; partition: the clusters.
- ``merge`` on a pair of records that are not closed, with descriptor-mean cosine >= 0.6 and an OG symptom
  (``p2_02_oracle.merge_symptoms``: ``never_together`` within 1.0 m, or ``reborn``).
- ``hc_m`` on a young record Y (age <= 10 ticks) and an older record A (born before Y) that shares no frame with Y and
  is dormant or retracted, or active within 1.0 m; a candidate if the carried cell's score is >= tau*.
- ``hc_s`` on a record REACTIVATEd in the last 10 ticks (tick - reactivation <= 10, as the HC-M age) whose evidence since the
  reactivation scores below tau* against its evidence before it (same cell); partition: before against since.
Records sharing an evidence key with another entity get no ``split`` or ``hc_s`` candidate (a partition of a shared
fragment is undefined); ``shared_exclusions`` lists, per type, the records so excluded at a tick, which the observer
reports per front end and ``p2_03b_teacher.recall_miss`` lists as its own cause (review of 2026-12-07, item 7).
More than ``RUNAWAY_CANDIDATES`` rows in one tick fails the job (``P2CandidatesError("runaway_candidates")``).

Cells (P2-02h items 4 and 5, applied to records).  Q are the query record's views (its evidence fragments), A the
other record's; descriptor FP or CP; ``R0`` cos(mean A, mean Q), ``R1`` max over q in Q of cos(q, mean A), ``R2`` max over
q in Q and g in the gallery of A (``p2_02h_gallery.select_gallery`` on pixel counts) of cos(q, g).  Means are unit
means of the vectors.  For a merge-type row Q is the younger record and A the older one.

Rows.  One per candidate, JSON-ready, features rounded to 6 decimals::

    {"candidate_id": "500|split|entity:0a1b..|s3", "type": "split", "records": ["entity:0a1b.."],
     "parts": [["<digest>|fragment:0003", ...], ["<digest>|fragment:0011", ...]], "symptoms": ["s3"],
     "scores": {"f_cosine": 0.41, "carried": null}, "features": {"sym_s1": 0.0, ..., "evidence_count": 9.0, ...}}

    {"candidate_id": "500|hc_m|entity:77..|entity:9c..", "type": "hc_m", "records": ["entity:77..", "entity:9c.."],
     "symptoms": [], "scores": {"f_cosine": 0.52, "carried": 0.71, "rank": 1}, "features": {...}}

``records`` of a merge-type row are (older, younger), older by the earliest evidence tick, ties to the smaller ID (the
canonical of ``p2_02_oracle.lineage_start``).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from identity_revision import p2_02_oracle as oracle
from identity_revision import p2_02h_gallery as gallery
from vsmt.lean_geometry import centroid_distance, cosine_similarity

SCHEMA_VERSION = "p2-03b-candidates-v1"
TYPES = ("split", "merge", "hc_m", "hc_s")
SPLIT_TYPES = ("split", "hc_s")
MERGE_TYPES = ("merge", "hc_m")
B1_TYPES = ("split", "merge")
SYMPTOMS = ("s1", "s2", "s3")
#: s1 on the instance front end counts every same-frame pair; on SAM 2.1 only ``apart`` pairs (item 5), unless P2-02i
#: (b) drops s1 for SAM 2.1.
S1_MODES = ("all_pairs", "apart_only", "off")
#: The frozen OG constants (``p2_02_oracle.OG_SYMPTOMS``), restated so the protocol file can be checked against them.
JUMP_M = oracle.OG_SYMPTOMS["split_consecutive_jump_m"]
TWO_MEANS_COSINE_MAX = oracle.OG_SYMPTOMS["split_two_means_cosine_max"]
TWO_MEANS_MIN_FRAGMENTS = oracle.OG_SYMPTOMS["split_two_means_min_fragments"]
MERGE_COSINE_MIN = oracle.OG_SYMPTOMS["merge_cosine_min"]
MERGE_CENTROID_MAX_M = oracle.OG_SYMPTOMS["merge_centroid_max_m"]
HC_YOUNG_MAX_AGE_TICKS = 10
HC_ACTIVE_RADIUS_M = 1.0
HC_REACTIVATION_WINDOW_TICKS = 10
RUNAWAY_CANDIDATES = 50000
#: Mask relations (the rule of the P2-02f pieces core): nested if the smaller mask lies >= 90 % inside the other.
NESTED_MIN_CONTAINMENT = 0.9
RELATIONS = ("nested", "overlapping", "touching", "apart")
CELLS = gallery.CELLS
FEATURE_DECIMALS = 6
STATES = ("active", "dormant", "retracted")

#: Feature names (item 7).  ``FEATURES[head]`` is the full row; ``HEAD_SETS`` selects the columns of each head set.
_RECORD = ("evidence_count", "age_ticks", "ticks_since_last_seen", "missed_count", "state_active", "state_dormant",
           "state_retracted")
SPLIT_FEATURES = (
    "is_hc_s", "sym_s1", "sym_s2", "sym_s3", "part_small", "part_large", "f_part_cosine", "cp_part_cosine",
    "largest_jump_m", "pairs_nested", "pairs_overlapping", "pairs_touching", "pairs_apart", "interleaving",
    *_RECORD, "f_r0", "carried",
)
MERGE_FEATURES = (
    "is_hc_m", "sym_never_together", "sym_reborn",
    *(f"older_{name}" for name in _RECORD), *(f"younger_{name}" for name in _RECORD),
    "centroid_distance_m", "f_mean_cosine", "cp_r0", "carried", "younger_is_young", "competitors_at_tau", "rank_of_older",
)
FEATURES = {"split": SPLIT_FEATURES, "merge": MERGE_FEATURES}
#: Columns that read C (or the HC cell) and so are left out of the B1 heads, which use F features only (item 10).
C_FEATURES = frozenset({"is_hc_s", "cp_part_cosine", "carried", "is_hc_m", "cp_r0", "younger_is_young",
                        "competitors_at_tau", "rank_of_older"})
HEAD_SETS = {
    "B1": {"types": B1_TYPES, "split": tuple(f for f in SPLIT_FEATURES if f not in C_FEATURES),
           "merge": tuple(f for f in MERGE_FEATURES if f not in C_FEATURES)},
    "HC": {"types": TYPES, "split": SPLIT_FEATURES, "merge": MERGE_FEATURES},
}
#: Field-wise encoding of each feature (the ruling 89-2 kinds of ``lean_model.FIELD_ENCODING``).
ENCODING = {
    **{name: "log1p_standardize" for name in (
        "part_small", "part_large", "pairs_nested", "pairs_overlapping", "pairs_touching", "pairs_apart",
        "evidence_count", "age_ticks", "ticks_since_last_seen", "missed_count", "competitors_at_tau", "rank_of_older",
        *(f"{side}_{name}" for side in ("older", "younger")
          for name in ("evidence_count", "age_ticks", "ticks_since_last_seen", "missed_count")))},
    **{name: "standardize" for name in ("largest_jump_m", "centroid_distance_m")},
}


class P2CandidatesError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2CandidatesError(code)


def encoding_of(name: str) -> str:
    return ENCODING.get(name, "identity")


def protocol_constants() -> dict[str, Any]:
    """The registered constants, as ``configs/p2/p2_03b_protocol.json`` must state them under ``candidates``."""

    return {
        "schema_version": SCHEMA_VERSION, "types": list(TYPES), "symptoms": list(SYMPTOMS), "s1_modes": list(S1_MODES),
        "jump_m": JUMP_M, "two_means_cosine_max": TWO_MEANS_COSINE_MAX, "two_means_min_fragments": TWO_MEANS_MIN_FRAGMENTS,
        "merge_cosine_min": MERGE_COSINE_MIN, "merge_centroid_max_m": MERGE_CENTROID_MAX_M,
        "hc_young_max_age_ticks": HC_YOUNG_MAX_AGE_TICKS, "hc_active_radius_m": HC_ACTIVE_RADIUS_M,
        "hc_reactivation_window_ticks": HC_REACTIVATION_WINDOW_TICKS, "runaway_candidates": RUNAWAY_CANDIDATES,
        "nested_min_containment": NESTED_MIN_CONTAINMENT, "cells": list(CELLS),
        "features": {name: list(order) for name, order in FEATURES.items()},
        "head_sets": {name: {"types": list(spec["types"]), "split": list(spec["split"]), "merge": list(spec["merge"])}
                      for name, spec in HEAD_SETS.items()},
        "feature_decimals": FEATURE_DECIMALS,
    }


def validate_protocol(protocol: Mapping[str, Any]) -> None:
    """Refuse a protocol file whose ``candidates`` block differs from this module's registered constants."""

    block = protocol.get("candidates") or {}
    expected = protocol_constants()
    differing = sorted(name for name in expected if block.get(name) != expected[name])
    _require(not differing, "protocol_differs:" + ",".join(differing))


# --------------------------------------------------------------------------
# same-frame mask relations (public masks)
# --------------------------------------------------------------------------

def _touching(a: np.ndarray, b: np.ndarray) -> bool:
    grown = a.copy()
    grown[1:, :] |= a[:-1, :]
    grown[:-1, :] |= a[1:, :]
    grown[:, 1:] |= a[:, :-1]
    grown[:, :-1] |= a[:, 1:]
    return bool(np.logical_and(grown, b).any())


def pair_relation(a: Any, b: Any) -> str:
    """Relation of two non-empty masks of one frame: nested, overlapping, touching (4-neighbour) or apart."""

    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    _require(a.shape == b.shape, "mask_shape_mismatch")
    size_a, size_b = int(a.sum()), int(b.sum())
    _require(size_a > 0 and size_b > 0, "mask_empty")
    inter = int(np.logical_and(a, b).sum())
    if inter / min(size_a, size_b) >= NESTED_MIN_CONTAINMENT:
        return "nested"
    if inter > 0:
        return "overlapping"
    return "touching" if _touching(a, b) else "apart"


def frame_relations(frame_digest: str, fragment_ids: Sequence[str], masks: Any) -> dict[tuple[str, str, str], str]:
    """``pair_relation`` of every pair of one frame's fragments that is not ``apart``, keyed
    ``(frame digest, smaller fragment ID, larger fragment ID)``; a pair absent from the table is ``apart``.

    Boxes grown by one pixel that do not meet mean ``apart``; otherwise the relation is computed on the meeting window
    of the grown boxes, which holds every overlapping pixel and every 4-neighbour contact of the pair.
    """

    stack = np.asarray(masks, dtype=bool)
    _require(stack.ndim == 3 and stack.shape[0] == len(fragment_ids), "masks_do_not_match_fragments")
    height, width = stack.shape[1:]
    boxes, sizes = [], []
    for mask in stack:
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        _require(rows.size > 0, "mask_empty")
        boxes.append((max(rows[0] - 1, 0), min(rows[-1] + 1, height - 1), max(cols[0] - 1, 0), min(cols[-1] + 1, width - 1)))
        sizes.append(int(mask.sum()))
    out: dict[tuple[str, str, str], str] = {}
    for i in range(len(fragment_ids)):
        for j in range(i + 1, len(fragment_ids)):
            r0, r1 = max(boxes[i][0], boxes[j][0]), min(boxes[i][1], boxes[j][1])
            c0, c1 = max(boxes[i][2], boxes[j][2]), min(boxes[i][3], boxes[j][3])
            if r0 > r1 or c0 > c1:
                continue
            a, b = stack[i, r0:r1 + 1, c0:c1 + 1], stack[j, r0:r1 + 1, c0:c1 + 1]
            inter = int(np.logical_and(a, b).sum())
            if inter / min(sizes[i], sizes[j]) >= NESTED_MIN_CONTAINMENT:
                relation = "nested"
            elif inter > 0:
                relation = "overlapping"
            elif _touching(a, b):
                relation = "touching"
            else:
                continue
            x, y = sorted((str(fragment_ids[i]), str(fragment_ids[j])))
            out[(str(frame_digest), x, y)] = relation
    return out


def relation_of(relations: Mapping[tuple[str, str, str], str], key_a: str, key_b: str) -> str:
    digest_a, fragment_a = key_a.split("|", 1)
    digest_b, fragment_b = key_b.split("|", 1)
    _require(digest_a == digest_b, "relation_of_two_frames")
    x, y = sorted((fragment_a, fragment_b))
    return relations.get((digest_a, x, y), "apart")


# --------------------------------------------------------------------------
# C·P lookup
# --------------------------------------------------------------------------

class CpTable:
    """CP per evidence key: the side file's C·P for a crop fragment, else the fragment's FP (P2-03b-P item 4: a fragment
    whose crop window is the frame has C = F; a refused crop falls back to F as in P2-02h)."""

    def __init__(self, cp: Mapping[str, Any] | None = None) -> None:
        self._cp = {str(k): np.asarray(v, dtype=np.float64) for k, v in (cp or {}).items()}

    def add(self, entries: Mapping[str, Any]) -> None:
        for key, vector in entries.items():
            _require(str(key) not in self._cp, f"cp_stored_twice:{key}")
            self._cp[str(key)] = np.asarray(vector, dtype=np.float64)

    def vector(self, key: str, fp: Sequence[float]) -> np.ndarray:
        found = self._cp.get(key)
        return found if found is not None else np.asarray(fp, dtype=np.float64)

    def __contains__(self, key: object) -> bool:
        return key in self._cp

    def __len__(self) -> int:
        return len(self._cp)


# --------------------------------------------------------------------------
# records as the candidate generator sees them
# --------------------------------------------------------------------------

def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    _require(np.isfinite(norm) and norm > 0.0, "vector_not_normalisable")
    return vector / norm


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    _require(bool(np.all(np.isfinite(norms))) and bool(np.all(norms > 0.0)), "vector_not_normalisable")
    return matrix / norms


def _round(value: float | None) -> float | None:
    return None if value is None else round(float(value), FEATURE_DECIMALS)


def evidence_key(item: Mapping[str, Any]) -> str:
    return f"{item['frame_digest']}|{item['fragment_id']}"


class Record:
    """One memory entity with its views (evidence in (tick, fragment) order) and their FP / CP matrices."""

    __slots__ = ("entity_id", "entity", "keys", "ticks", "frames", "pixels", "fp", "cp", "birth_tick", "start_tick",
                 "_means", "_gallery")

    def __init__(self, entity: Mapping[str, Any], fragments: Mapping[str, Mapping[str, Any]], cp: CpTable) -> None:
        self.entity_id = str(entity["entity_id"])
        self.entity = entity
        items = sorted(entity["evidence"], key=lambda item: (int(item["tick"]), str(item["fragment_id"])))
        _require(len(items) > 0, f"record_without_evidence:{self.entity_id}")
        self.keys = [evidence_key(item) for item in items]
        self.ticks = [int(item["tick"]) for item in items]
        self.frames = {str(item["frame_digest"]) for item in items}
        stored = []
        for key in self.keys:
            _require(key in fragments, f"fragment_store_missing:{key}")
            stored.append(fragments[key]["fragment"])
        self.pixels = [int(f["pixel_count"]) for f in stored]
        self.fp = np.asarray([f["descriptor"] for f in stored], dtype=np.float64)
        self.cp = np.stack([cp.vector(key, f["descriptor"]) for key, f in zip(self.keys, stored)])
        self.birth_tick = int(entity["versions"][0]["opened_at"])
        self.start_tick = self.ticks[0]
        self._means: dict[str, np.ndarray] = {}
        self._gallery: list[int] | None = None

    def matrix(self, descriptor: str) -> np.ndarray:
        return self.fp if descriptor == "FP" else self.cp

    def mean(self, descriptor: str) -> np.ndarray:
        if descriptor not in self._means:
            self._means[descriptor] = _unit(self.matrix(descriptor).mean(axis=0))
        return self._means[descriptor]

    def gallery(self) -> list[int]:
        """Indices of the gallery views (P2-02h item 3 on this record's views)."""

        if self._gallery is None:
            views = [{"key": key, "tick": tick, "pixels": pixels} for key, tick, pixels in zip(self.keys, self.ticks, self.pixels)]
            position = {key: n for n, key in enumerate(self.keys)}
            self._gallery = [position[key] for key in gallery.select_gallery(views)]
        return self._gallery

    def summary(self, tick: int) -> dict[str, float]:
        state = str(self.entity["state"])
        return {"evidence_count": float(len(self.keys)), "age_ticks": float(tick - self.birth_tick),
                "ticks_since_last_seen": float(tick - int(self.entity["last_seen_tick"])),
                "missed_count": float(self.entity["missed_opportunity_count"]),
                "state_active": float(state == "active"), "state_dormant": float(state == "dormant"),
                "state_retracted": float(state == "retracted")}

    def last_reactivation(self) -> int | None:
        return last_reactivation(self.entity)

    def breaks(self) -> list[int]:
        return sorted(int(v["opened_at"]) for v in self.entity["versions"] if v["opened_by"] in ("retract", "reactivate"))


def _views_score(q: np.ndarray, a_mean: np.ndarray, a_views: np.ndarray, gallery_index: Sequence[int]) -> dict[str, float]:
    """R0, R1 and R2 of query views ``q`` (rows) against a record's mean and gallery (both unit)."""

    q_unit = _unit_rows(q)
    q_mean = _unit(q.mean(axis=0))
    gallery_rows = _unit_rows(a_views[list(gallery_index)])
    return {"R0": float(q_mean @ a_mean), "R1": float((q_unit @ a_mean).max()),
            "R2": float((q_unit @ gallery_rows.T).max())}


def cell_scores(query: np.ndarray | Record, other: Record, *, query_cp: np.ndarray | None = None) -> dict[str, float]:
    """All six cells of a query (a record, or FP rows with ``query_cp``) against ``other`` (its views as the A side)."""

    q_fp = query.fp if isinstance(query, Record) else np.asarray(query, dtype=np.float64)
    q_cp = query.cp if isinstance(query, Record) else np.asarray(query_cp, dtype=np.float64)
    out = {}
    for descriptor, q in (("FP", q_fp), ("CP", q_cp)):
        scores = _views_score(q, other.mean(descriptor), other.matrix(descriptor), other.gallery())
        for rule, value in scores.items():
            out[f"{descriptor}-{rule}"] = float(value)
    return out


def _split_cell_scores(record: Record, before: Sequence[int], since: Sequence[int]) -> dict[str, float]:
    """Six cells of the views ``since`` (query) against the views ``before`` (the A side) of one record."""

    out = {}
    for descriptor in ("FP", "CP"):
        matrix = record.matrix(descriptor)
        a = matrix[list(before)]
        a_mean = _unit(a.mean(axis=0))
        views = [{"key": record.keys[n], "tick": record.ticks[n], "pixels": record.pixels[n]} for n in before]
        position = {record.keys[n]: m for m, n in enumerate(before)}
        gallery_index = [position[key] for key in gallery.select_gallery(views)]
        for rule, value in _views_score(matrix[list(since)], a_mean, a, gallery_index).items():
            out[f"{descriptor}-{rule}"] = float(value)
    return out


# --------------------------------------------------------------------------
# SPLIT symptoms and partitions
# --------------------------------------------------------------------------

def two_means_seeded(points: np.ndarray, first: int, second: int) -> np.ndarray:
    """Lloyd 2-means (Euclidean) started from the two given rows; the loop and tie rule of ``p2_02_oracle.two_means``."""

    x = np.asarray(points, dtype=np.float64)
    centres = np.stack([x[first], x[second]])
    labels = np.full(x.shape[0], -1)
    for _ in range(oracle.TWO_MEANS_MAX_ITERATIONS):
        d = np.stack([np.sum((x - c) ** 2, axis=1) for c in centres], axis=1)
        new = np.argmin(d, axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
        for c in (0, 1):
            if np.any(labels == c):
                centres[c] = x[labels == c].mean(axis=0)
    return labels


def _parts_from_labels(labels: Sequence[int]) -> list[list[int]] | None:
    parts = [[n for n, label in enumerate(labels) if label == c] for c in (0, 1)]
    return parts if all(parts) else None


def same_frame_pairs(record: Record, relations: Mapping[tuple[str, str, str], str]) -> list[tuple[int, int, str]]:
    """(i, j, relation) of every pair of the record's views from one frame, in view order."""

    by_frame: dict[str, list[int]] = {}
    for n, key in enumerate(record.keys):
        by_frame.setdefault(key.split("|", 1)[0], []).append(n)
    out = []
    for indices in by_frame.values():
        for a in range(len(indices)):
            for b in range(a + 1, len(indices)):
                i, j = indices[a], indices[b]
                out.append((i, j, relation_of(relations, record.keys[i], record.keys[j])))
    return sorted(out)


def jumps(record: Record, fragments: Mapping[str, Mapping[str, Any]]) -> list[tuple[float, int]]:
    """(distance, position) of every consecutive evidence step with no RETRACT or REACTIVATE between; ``position`` is
    the index of the later view."""

    breaks = record.breaks()
    out = []
    for n in range(1, len(record.keys)):
        t0, t1 = record.ticks[n - 1], record.ticks[n]
        if any(t0 < b <= t1 for b in breaks):
            continue
        a = fragments[record.keys[n - 1]]["fragment"]["centroid_m"]
        b = fragments[record.keys[n]]["fragment"]["centroid_m"]
        out.append((centroid_distance({"centroid_m": a}, {"centroid_m": b}), n))
    return out


def split_partitions(record: Record, fragments: Mapping[str, Mapping[str, Any]],
                     relations: Mapping[tuple[str, str, str], str], *, s1_mode: str) -> dict[str, list[list[int]]]:
    """Symptom -> its proposed partition (view indices), for each firing symptom with a two-part partition."""

    _require(s1_mode in S1_MODES, f"s1_mode_unknown:{s1_mode}")
    out: dict[str, list[list[int]]] = {}
    n = len(record.keys)
    if s1_mode != "off":
        counting = [(i, j) for i, j, relation in same_frame_pairs(record, relations)
                    if s1_mode == "all_pairs" or relation == "apart"]
        if counting:
            fp = _unit_rows(record.fp)
            i, j = sorted(counting, key=lambda p: (float(fp[p[0]] @ fp[p[1]]), record.ticks[p[0]], p))[0]
            parts = _parts_from_labels(two_means_seeded(record.fp, i, j))
            if parts:
                out["s1"] = parts
    found = [(distance, position) for distance, position in jumps(record, fragments) if distance > JUMP_M]
    if found:
        _, position = sorted(found, key=lambda item: (-item[0], item[1]))[0]
        out["s2"] = [list(range(position)), list(range(position, n))]
    if n >= 2 * TWO_MEANS_MIN_FRAGMENTS:
        labels, centres = oracle.two_means(record.fp)
        sizes = [int(np.count_nonzero(labels == c)) for c in (0, 1)]
        if min(sizes) >= TWO_MEANS_MIN_FRAGMENTS and \
                cosine_similarity(centres[0].tolist(), centres[1].tolist()) < TWO_MEANS_COSINE_MAX:
            parts = _parts_from_labels(labels)
            if parts:
                out["s3"] = parts
    return out


def _canonical_parts(parts: Sequence[Sequence[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(sorted(tuple(sorted(p)) for p in parts))


def _split_features(record: Record, parts: Sequence[Sequence[int]], *, tick: int, symptoms: Sequence[str], hc: bool,
                    fragments: Mapping[str, Mapping[str, Any]], relations: Mapping[tuple[str, str, str], str],
                    carried_cell: str | None) -> tuple[dict[str, float], dict[str, Any]]:
    a, b = (list(p) for p in parts)
    sizes = sorted((len(a), len(b)))
    side = {n: 0 for n in a}
    side.update({n: 1 for n in b})
    switches = sum(1 for n in range(1, len(record.keys)) if side[n] != side[n - 1])
    pairs = same_frame_pairs(record, relations)
    found = jumps(record, fragments)
    f_part = float(_unit(record.fp[a].mean(axis=0)) @ _unit(record.fp[b].mean(axis=0)))
    cp_part = float(_unit(record.cp[a].mean(axis=0)) @ _unit(record.cp[b].mean(axis=0)))
    before, since = (a, b) if min(a) < min(b) else (b, a)
    cells = _split_cell_scores(record, before, since)
    carried = cells[carried_cell] if carried_cell else None
    features = {
        "is_hc_s": float(hc), **{f"sym_{s}": float(s in symptoms) for s in SYMPTOMS},
        "part_small": float(sizes[0]), "part_large": float(sizes[1]), "f_part_cosine": f_part, "cp_part_cosine": cp_part,
        "largest_jump_m": max((d for d, _ in found), default=0.0),
        **{f"pairs_{r}": float(sum(1 for _, _, rel in pairs if rel == r)) for r in RELATIONS},
        "interleaving": switches / (len(record.keys) - 1), **record.summary(tick),
        "f_r0": cells["FP-R0"], "carried": 0.0 if carried is None else carried,
    }
    return features, {"f_cosine": f_part, "carried": carried, "cells": cells}


# --------------------------------------------------------------------------
# MERGE pairs
# --------------------------------------------------------------------------

def older_younger(x: Record, y: Record) -> tuple[Record, Record]:
    return (x, y) if (x.start_tick, x.entity_id) <= (y.start_tick, y.entity_id) else (y, x)


def hc_partner(young: Record, other: Record) -> bool:
    """Item 5: ``other`` can be the older record A of an HC-M pair with the young record Y."""

    if other.entity_id == young.entity_id or other.birth_tick >= young.birth_tick or (other.frames & young.frames):
        return False
    state = str(other.entity["state"])
    if state in ("dormant", "retracted"):
        return True
    return centroid_distance(other.entity, young.entity) <= HC_ACTIVE_RADIUS_M


def is_young(record: Record, tick: int) -> bool:
    return tick - record.birth_tick <= HC_YOUNG_MAX_AGE_TICKS


class HcRanking:
    """Per young record: the carried cell's score against every HC partner, and the ranking of those at or above tau*."""

    def __init__(self, records: Sequence[Record], *, tick: int, cell: str | None, tau: float | None) -> None:
        self.cell, self.tau = cell, tau
        self.scores: dict[str, dict[str, float]] = {}
        self.partners: dict[str, list[str]] = {}
        if cell is None:
            return
        for young in records:
            if not is_young(young, tick):
                continue
            partners = [other for other in records if hc_partner(young, other)]
            self.partners[young.entity_id] = [other.entity_id for other in partners]
            self.scores[young.entity_id] = {other.entity_id: _round(cell_scores(young, other)[cell]) for other in partners}

    def ranked(self, young_id: str) -> list[tuple[str, float]]:
        """Partners at or above tau*, best first (ties: smaller ID)."""

        scores = self.scores.get(young_id, {})
        return sorted(((rid, s) for rid, s in scores.items() if s >= float(self.tau)), key=lambda item: (-item[1], item[0]))


def _merge_features(older: Record, younger: Record, *, tick: int, symptoms: Sequence[str], hc: bool,
                    ranking: HcRanking) -> tuple[dict[str, float], dict[str, Any]]:
    cells = cell_scores(younger, older)
    f_mean = cosine_similarity(older.entity["descriptor_mean"], younger.entity["descriptor_mean"])
    carried = None
    if ranking.cell is not None:
        carried = ranking.scores.get(younger.entity_id, {}).get(older.entity_id)
        if carried is None:
            carried = _round(cells[ranking.cell])
    ranked = ranking.ranked(younger.entity_id) if ranking.cell is not None else []
    order = [rid for rid, _ in ranked]
    rank = order.index(older.entity_id) + 1 if older.entity_id in order else 0
    features = {
        "is_hc_m": float(hc), "sym_never_together": float("never_together" in symptoms), "sym_reborn": float("reborn" in symptoms),
        **{f"older_{k}": v for k, v in older.summary(tick).items()},
        **{f"younger_{k}": v for k, v in younger.summary(tick).items()},
        "centroid_distance_m": centroid_distance(older.entity, younger.entity), "f_mean_cosine": float(f_mean),
        "cp_r0": cells["CP-R0"], "carried": 0.0 if carried is None else float(carried),
        "younger_is_young": float(is_young(younger, tick) and younger.entity_id in ranking.partners),
        "competitors_at_tau": float(len(ranked)), "rank_of_older": float(rank),
    }
    return features, {"f_cosine": float(f_mean), "carried": carried, "rank": rank, "cells": cells}


# --------------------------------------------------------------------------
# one tick
# --------------------------------------------------------------------------

def _row(candidate_id: str, kind: str, records: Sequence[str], features: Mapping[str, float], scores: Mapping[str, Any], *,
         parts: Sequence[Sequence[str]] | None = None, symptoms: Sequence[str] = ()) -> dict[str, Any]:
    head = "split" if kind in SPLIT_TYPES else "merge"
    _require(set(features) == set(FEATURES[head]), f"features_differ:{kind}")
    row = {"candidate_id": candidate_id, "type": kind, "records": [str(r) for r in records], "symptoms": list(symptoms),
           "scores": {"f_cosine": _round(scores["f_cosine"]), "carried": _round(scores.get("carried")),
                      **({"rank": int(scores["rank"])} if "rank" in scores else {})},
           "features": {name: _round(features[name]) for name in FEATURES[head]}}
    if parts is not None:
        row["parts"] = [list(p) for p in parts]
    return row


def eligible_records(memory: Mapping[str, Any], fragments: Mapping[str, Mapping[str, Any]], cp: CpTable, *,
                     closed: Iterable[str]) -> tuple[list[Record], set[str]]:
    """Records of the memory that are not closed (by ID order), and the IDs whose evidence another entity also holds."""

    shut = {str(c) for c in closed}
    shared = shared_ids(memory)
    records = [Record(e, fragments, cp) for e in sorted(memory["entities"], key=lambda e: str(e["entity_id"]))
               if str(e["entity_id"]) not in shut]
    return records, shared


def shared_ids(memory: Mapping[str, Any]) -> set[str]:
    """IDs of the entities whose evidence another entity also holds."""

    holders: dict[str, int] = {}
    for entity in memory["entities"]:
        for item in entity["evidence"]:
            key = evidence_key(item)
            holders[key] = holders.get(key, 0) + 1
    return {str(e["entity_id"]) for e in memory["entities"] if any(holders[evidence_key(i)] > 1 for i in e["evidence"])}


def last_reactivation(entity: Mapping[str, Any]) -> int | None:
    ticks = [int(v["opened_at"]) for v in entity["versions"] if v["opened_by"] == "reactivate"]
    return max(ticks) if ticks else None


def shared_exclusions(memory: Mapping[str, Any], *, closed: Iterable[str], types: Sequence[str] = TYPES
                      ) -> dict[str, list[str]]:
    """Per split-type candidate type in ``types``, the records not closed that ``generate`` skips at this tick only
    because they share an evidence key: every such record for ``split``; for ``hc_s``, those that would otherwise be
    checked (REACTIVATEd within the window, with evidence before and since the reactivation)."""

    tick = int(memory["tick"])
    shut = {str(c) for c in closed}
    shared = sorted(rid for rid in shared_ids(memory) if rid not in shut)
    by_id = {str(e["entity_id"]): e for e in memory["entities"]}
    out: dict[str, list[str]] = {}
    if "split" in types:
        out["split"] = shared
    if "hc_s" in types:
        hc_s = []
        for rid in shared:
            reactivated = last_reactivation(by_id[rid])
            if reactivated is None or tick - reactivated > HC_REACTIVATION_WINDOW_TICKS:
                continue
            ticks = [int(item["tick"]) for item in by_id[rid]["evidence"]]
            if any(t < reactivated for t in ticks) and any(t >= reactivated for t in ticks):
                hc_s.append(rid)
        out["hc_s"] = hc_s
    return out


def generate(memory: Mapping[str, Any], fragments: Mapping[str, Mapping[str, Any]], *, cp: CpTable,
             relations: Mapping[tuple[str, str, str], str], s1_mode: str, closed: Iterable[str] = (),
             types: Sequence[str] = TYPES, hc_cell: str | None = None, hc_tau: float | None = None) -> list[dict[str, Any]]:
    """Every candidate of the tick (``memory["tick"]``), in the order split, hc_s, merge, hc_m, then by ID.

    HC types need the front end's carried cell and tau* (P2-02i); without them they are not generated.  The rows carry
    every feature of their head (``FEATURES``); the B1 heads read only their columns (``HEAD_SETS``).
    """

    _require(set(types) <= set(TYPES), "candidate_type_unknown")
    hc_wanted = bool({"hc_m", "hc_s"} & set(types))
    _require(not hc_wanted or (hc_cell in CELLS and hc_tau is not None), "hc_types_need_a_cell_and_tau")
    tick = int(memory["tick"])
    records, shared = eligible_records(memory, fragments, cp, closed=closed)
    by_id = {r.entity_id: r for r in records}
    carried_cell = hc_cell if hc_cell in CELLS else None
    rows: list[dict[str, Any]] = []
    if "split" in types:
        for record in records:
            if record.entity_id in shared:
                continue
            joined: dict[tuple[tuple[int, ...], ...], list[str]] = {}
            for symptom, parts in split_partitions(record, fragments, relations, s1_mode=s1_mode).items():
                joined.setdefault(_canonical_parts(parts), []).append(symptom)
            for parts, symptoms in sorted(joined.items(), key=lambda item: item[1]):
                features, scores = _split_features(record, parts, tick=tick, symptoms=symptoms, hc=False, fragments=fragments,
                                                   relations=relations, carried_cell=carried_cell)
                rows.append(_row(f"{tick}|split|{record.entity_id}|{'+'.join(symptoms)}", "split", [record.entity_id],
                                 features, scores, parts=[[record.keys[n] for n in p] for p in parts], symptoms=symptoms))
    if "hc_s" in types:
        for record in records:
            if record.entity_id in shared:
                continue
            reactivated = record.last_reactivation()
            if reactivated is None or tick - reactivated > HC_REACTIVATION_WINDOW_TICKS:
                continue
            before = [n for n, t in enumerate(record.ticks) if t < reactivated]
            since = [n for n, t in enumerate(record.ticks) if t >= reactivated]
            if not before or not since:
                continue
            features, scores = _split_features(record, [before, since], tick=tick, symptoms=[], hc=True, fragments=fragments,
                                               relations=relations, carried_cell=hc_cell)
            if scores["carried"] >= float(hc_tau):
                continue
            rows.append(_row(f"{tick}|hc_s|{record.entity_id}", "hc_s", [record.entity_id], features, scores,
                             parts=[[record.keys[n] for n in before], [record.keys[n] for n in since]]))
    ranking = HcRanking(records, tick=tick, cell=carried_cell, tau=hc_tau if carried_cell else None)
    if "merge" in types and records:
        means = _unit_rows(np.asarray([r.entity["descriptor_mean"] for r in records], dtype=np.float64))
        close = np.argwhere(np.triu(means @ means.T >= MERGE_COSINE_MIN - 1e-9, k=1))
        for i, j in close:
            x, y = records[int(i)], records[int(j)]
            symptoms = oracle.merge_symptoms(x.entity, y.entity)
            if not symptoms:
                continue
            older, younger = older_younger(x, y)
            features, scores = _merge_features(older, younger, tick=tick, symptoms=symptoms, hc=False, ranking=ranking)
            rows.append(_row(f"{tick}|merge|{older.entity_id}|{younger.entity_id}", "merge", [older.entity_id, younger.entity_id],
                             features, scores, symptoms=symptoms))
    if "hc_m" in types:
        for young_id in sorted(ranking.partners):
            for other_id, _ in ranking.ranked(young_id):
                older, younger = by_id[other_id], by_id[young_id]
                features, scores = _merge_features(older, younger, tick=tick, symptoms=[], hc=True, ranking=ranking)
                rows.append(_row(f"{tick}|hc_m|{other_id}|{young_id}", "hc_m", [other_id, young_id], features, scores))
    rows.sort(key=lambda r: (TYPES.index(r["type"]) if r["type"] in SPLIT_TYPES else 2 + MERGE_TYPES.index(r["type"]),
                             r["candidate_id"]))
    _require(len({r["candidate_id"] for r in rows}) == len(rows), "candidate_id_duplicate")
    _require(len(rows) <= RUNAWAY_CANDIDATES, f"runaway_candidates:{tick}:{len(rows)}")
    return rows


# --------------------------------------------------------------------------
# the seal
# --------------------------------------------------------------------------

def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def rows_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(_canonical(list(rows))).hexdigest()


def seal_rows(previous: str | None, tick: int, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The tick's seal: sha256 over (previous seal, tick, rows digest), chained so no earlier tick can change later."""

    digest = rows_sha256(rows)
    seal = hashlib.sha256(_canonical({"previous": previous, "tick": int(tick), "rows_sha256": digest})).hexdigest()
    return {"tick": int(tick), "previous": previous, "rows_sha256": digest, "seal": seal, "rows": len(rows)}


def verify_chain(sealed: Sequence[Mapping[str, Any]]) -> None:
    """Recompute every seal of a run's sealed ticks, as the observer writes them:
    ``{"tick", "previous", "seal", "rows_sha256", "candidates": [rows]}`` in tick order."""

    previous = None
    for entry in sealed:
        expected = seal_rows(previous, int(entry["tick"]), entry["candidates"])
        _require(entry["seal"] == expected["seal"] and entry["previous"] == previous, f"seal_broken:{entry['tick']}")
        previous = entry["seal"]


__all__ = [
    "B1_TYPES", "C_FEATURES", "CELLS", "CpTable", "ENCODING", "FEATURES", "HEAD_SETS", "HcRanking", "MERGE_TYPES",
    "P2CandidatesError", "RELATIONS", "RUNAWAY_CANDIDATES", "Record", "S1_MODES", "SCHEMA_VERSION", "SPLIT_TYPES", "SYMPTOMS",
    "TYPES", "cell_scores", "eligible_records", "encoding_of", "frame_relations", "generate", "hc_partner", "is_young",
    "jumps", "last_reactivation", "older_younger", "pair_relation", "protocol_constants", "relation_of", "rows_sha256", "same_frame_pairs",
    "seal_rows", "shared_exclusions", "shared_ids", "split_partitions", "two_means_seeded", "validate_protocol", "verify_chain",
]
