"""P2-03c (constrained repair): the candidate rows of families F, G and CF (design items 2 to 4).

Registered in docs/DECISIONS.md, "Ruling on 2026-12-08: P2-03c, constrained repair after B1".  Planned: reviewed by
the user before any run (D-059).  Everything here is public: the memory, the fragment store, the same-frame mask
relations, the fold entries and the registered rows of the tick.  No label is read.  The registered generator
(``p2_03b_candidates.generate``) is called by the observer as before and is not changed.

Rows (every row has ``candidate_id``, ``type``, ``family``, ``records`` and ``symptoms``):

=======  ======  ==========================  ===========================================================================
family   type    candidate_id                what it proposes
=======  ======  ==========================  ===========================================================================
F        split   ``<tick>|split|<r>|s4|<n>``  one fold entry of record r against the rest of r (``parts``: two key lists);
                                             ``n`` counts the record's entries, oldest first
F_kway   split   ``<tick>|split|<r>|s4k``     all fold groups of r at once (``parts``: k key lists, k >= 2).  Measured in
                                             M1 beside F; not a candidate of any arm
G        split   ``<tick>|split|<r>|g:<s>``   2-means on the 3D centroids of r's fragments, seeded as the registered
                                             partition of symptom ``s`` (s1: the counting same-frame pair; s2: the two
                                             fragments around the largest jump).  Only for a record with a registered
                                             s1 or s2 row at the tick; no row when the partition equals a registered or
                                             an F partition of r
CF       merge   ``<tick>|merge|<a>|<b>|cf``  records a (older) and b that each hold a fragment of one frame of the
                                             window, the two masks nested, overlapping or touching.  ``relations``
                                             counts those fragment pairs by relation, ``strongest`` is the first of
                                             nested, overlapping, touching that occurs, ``scores.f_cosine`` the cosine
                                             of the two descriptor means (not a condition)
CF_x     merge   ``<tick>|merge|<a>|<b>|cfx`` records a and b that each hold a fragment of one frame of the window and
                                             whose masks never meet there (``apart``).  With CF these are all the
                                             same-frame pairs, the candidate set of an exhaustive rule (ruling R1).
                                             Measured in M1 beside CF; not a candidate of any arm
=======  ======  ==========================  ===========================================================================

Key lists are in view order ((tick, fragment ID), as ``p2_03b_candidates.Record.keys``).  The rows carry no head
feature (implementer's reading 6): no head is trained under this ruling.

Example (G).  Record r holds mug fragments at x = 0.0, 0.1 and bowl fragments at x = 2.0, 2.1 in the tick order
mug, bowl, mug, bowl.  s2 fires on the largest jump (first to second view); its registered partition cuts time,
{view 0} | {views 1, 2, 3}.  The G row seeds 2-means with views 0 and 1 and returns {mug, mug} | {bowl, bowl}.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

from identity_revision import p2_03b_candidates as cands
from identity_revision.p2_03c_constraints import FoldLines
from vsmt.lean_geometry import cosine_similarity

SCHEMA_VERSION = "p2-03c-candidates-v1"
FAMILIES = ("F", "F_kway", "G", "CF", "CF_x")
FOLD_LINE_SYMPTOM = "s4"
POSITION_SYMPTOMS = ("s1", "s2")
CO_VISIBLE_SYMPTOM = "co_visible"
#: Mask relations that make a CF pair, strongest first (``p2_03b_candidates.pair_relation``; never ``apart``).
CF_RELATIONS = ("nested", "overlapping", "touching")
#: Every relation of two same-frame fragments: the CF relations, then ``apart`` (family CF_x, measured only).
PAIR_RELATIONS = (*CF_RELATIONS, "apart")
COSINE_DECIMALS = 6


class P2ConstrainedCandidatesError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2ConstrainedCandidatesError(code)


def view_keys(entity: Mapping[str, Any]) -> list[str]:
    """The entity's evidence keys in view order."""

    items = sorted(entity["evidence"], key=lambda item: (int(item["tick"]), str(item["fragment_id"])))
    return [cands.evidence_key(item) for item in items]


def partition_of(parts: Sequence[Sequence[str]]) -> frozenset[frozenset[str]]:
    """A partition as a set of key sets, to compare partitions whatever the order of parts and keys."""

    return frozenset(frozenset(str(key) for key in part) for part in parts)


# --------------------------------------------------------------------------
# F: fold lines
# --------------------------------------------------------------------------

def fold_line_rows(tick: int, entities: Mapping[str, Mapping[str, Any]], folds: FoldLines) -> list[dict[str, Any]]:
    """The F rows of every record with a fold entry, and its F_kway row (table in the module docstring)."""

    rows: list[dict[str, Any]] = []
    for entity_id in sorted(folds.entries):
        _require(entity_id in entities, f"fold_entries_of_a_record_not_in_memory:{entity_id}")
        keys = view_keys(entities[entity_id])
        _require(set(keys) == folds.keys[entity_id], f"fold_lines_differ_from_memory:{entity_id}")
        for n, entry in enumerate(folds.lines(entity_id)):
            parts = [[key for key in keys if key in entry], [key for key in keys if key not in entry]]
            rows.append({"candidate_id": f"{int(tick)}|split|{entity_id}|{FOLD_LINE_SYMPTOM}|{n}", "type": "split",
                         "family": "F", "records": [entity_id], "symptoms": [FOLD_LINE_SYMPTOM], "parts": parts})
        groups = folds.groups(entity_id)
        if len(groups) >= 2:
            rows.append({"candidate_id": f"{int(tick)}|split|{entity_id}|{FOLD_LINE_SYMPTOM}k", "type": "split",
                         "family": "F_kway", "records": [entity_id], "symptoms": [FOLD_LINE_SYMPTOM],
                         "parts": [[key for key in keys if key in group] for group in groups]})
    return rows


# --------------------------------------------------------------------------
# G: position partitions
# --------------------------------------------------------------------------

def seeded_partitions(record: cands.Record, fragments: Mapping[str, Mapping[str, Any]],
                      relations: Mapping[tuple[str, str, str], str], *, s1_mode: str, points: np.ndarray
                      ) -> dict[str, list[list[int]]]:
    """Symptom -> seeded 2-means of ``points`` (one row per view), for each firing symptom of s1 and s2.

    The seeds are those of the registered partition (``p2_03b_candidates.split_partitions``): s1, the counting
    same-frame pair of lowest descriptor cosine (ties: the earlier tick, then the pair); s2, the views on both sides
    of the largest jump above the registered length.  With ``points = record.fp`` the s1 result is the registered s1
    partition; the registered s2 partition is the cut in time at that jump.
    """

    _require(s1_mode in cands.S1_MODES, f"s1_mode_unknown:{s1_mode}")
    points = np.asarray(points, dtype=np.float64)
    _require(points.ndim == 2 and points.shape[0] == len(record.keys), "points_do_not_match_views")
    seeds: dict[str, tuple[int, int]] = {}
    if s1_mode != "off":
        counting = [(i, j) for i, j, relation in cands.same_frame_pairs(record, relations)
                    if s1_mode == "all_pairs" or relation == "apart"]
        if counting:
            fp = record.fp / np.linalg.norm(record.fp, axis=1, keepdims=True)
            seeds["s1"] = sorted(counting, key=lambda p: (float(fp[p[0]] @ fp[p[1]]), record.ticks[p[0]], p))[0]
    found = [(distance, position) for distance, position in cands.jumps(record, fragments) if distance > cands.JUMP_M]
    if found:
        _, position = sorted(found, key=lambda item: (-item[0], item[1]))[0]
        seeds["s2"] = (position - 1, position)
    out: dict[str, list[list[int]]] = {}
    for symptom, (first, second) in seeds.items():
        labels = cands.two_means_seeded(points, first, second)
        parts = [[n for n, label in enumerate(labels) if label == c] for c in (0, 1)]
        if all(parts):
            out[symptom] = parts
    return out


def position_rows(tick: int, record: cands.Record, fragments: Mapping[str, Mapping[str, Any]],
                  relations: Mapping[tuple[str, str, str], str], *, s1_mode: str,
                  taken: set[frozenset[frozenset[str]]]) -> list[dict[str, Any]]:
    """The G rows of one record.  ``taken`` holds the partitions the record's registered and F rows already propose."""

    centroids = np.asarray([fragments[key]["fragment"]["centroid_m"] for key in record.keys], dtype=np.float64)
    joined: dict[frozenset[frozenset[str]], tuple[list[list[str]], list[str]]] = {}
    for symptom, parts in seeded_partitions(record, fragments, relations, s1_mode=s1_mode, points=centroids).items():
        keys = [[record.keys[n] for n in part] for part in parts]
        joined.setdefault(partition_of(keys), (keys, []))[1].append(symptom)
    rows = []
    for partition, (keys, symptoms) in sorted(joined.items(), key=lambda item: item[1][1]):
        if partition in taken:
            continue
        rows.append({"candidate_id": f"{int(tick)}|split|{record.entity_id}|g:{'+'.join(symptoms)}", "type": "split",
                     "family": "G", "records": [record.entity_id], "symptoms": list(symptoms), "parts": keys})
    return rows


# --------------------------------------------------------------------------
# CF: co-visible folds
# --------------------------------------------------------------------------

def covisible_rows(tick: int, window: Sequence[tuple[str, Sequence[str], Mapping[tuple[str, str, str], str]]],
                   owner: Mapping[str, str], entities: Mapping[str, Mapping[str, Any]], *, exhaustive: bool = False
                   ) -> list[dict[str, Any]]:
    """The CF rows of the tick and, with ``exhaustive``, the CF_x rows.

    ``window`` holds, for each frame since the previous repair tick, its digest, its fragment IDs and its
    mask-relation table (``p2_03b_candidates.frame_relations``: a pair absent from the table is ``apart``);
    ``owner`` maps an evidence key to the live record that owns it (``FoldLines.owner``); ``entities`` are the
    memory's entities by ID.  A CF row is the same with and without ``exhaustive``.
    """

    found: dict[tuple[str, str], Counter] = {}
    for digest, fragment_ids, table in window:
        _require(set(table.values()) <= set(CF_RELATIONS), "relation_unknown")
        ids = sorted(str(fragment_id) for fragment_id in fragment_ids)
        for n, a in enumerate(ids):
            one = owner.get(f"{digest}|{a}")
            if one is None or one not in entities:  # a fragment no record took
                continue
            for b in ids[n + 1:]:
                relation = table.get((digest, a, b), "apart")
                if relation == "apart" and not exhaustive:
                    continue
                other = owner.get(f"{digest}|{b}")
                if other is None or other == one or other not in entities:
                    continue
                found.setdefault(tuple(sorted((one, other))), Counter())[relation] += 1
    rows = []
    for pair, counts in found.items():
        older, younger = sorted(pair, key=lambda rid: (min(int(item["tick"]) for item in entities[rid]["evidence"]), rid))
        cosine = cosine_similarity(entities[older]["descriptor_mean"], entities[younger]["descriptor_mean"])
        strongest = next(name for name in PAIR_RELATIONS if counts[name])
        meeting = strongest in CF_RELATIONS
        names = CF_RELATIONS if meeting else ("apart",)
        rows.append({"candidate_id": f"{int(tick)}|merge|{older}|{younger}|{'cf' if meeting else 'cfx'}", "type": "merge",
                     "family": "CF" if meeting else "CF_x", "records": [older, younger], "symptoms": [CO_VISIBLE_SYMPTOM],
                     "relations": {name: int(counts[name]) for name in names if counts[name]}, "strongest": strongest,
                     "scores": {"f_cosine": round(float(cosine), COSINE_DECIMALS)}})
    return sorted(rows, key=lambda row: row["candidate_id"])


def protocol_constants() -> dict[str, Any]:
    """The registered constants, as ``configs/p2/p2_03c_protocol.json`` must state them under ``candidates``."""

    return {"schema_version": SCHEMA_VERSION, "families": list(FAMILIES), "fold_line_symptom": FOLD_LINE_SYMPTOM,
            "position_symptoms": list(POSITION_SYMPTOMS), "cf_relations": list(CF_RELATIONS),
            "cf_cosine_condition": None}


__all__ = ["CF_RELATIONS", "CO_VISIBLE_SYMPTOM", "FAMILIES", "FOLD_LINE_SYMPTOM", "P2ConstrainedCandidatesError",
           "PAIR_RELATIONS", "POSITION_SYMPTOMS", "SCHEMA_VERSION", "covisible_rows", "fold_line_rows", "partition_of", "position_rows",
           "protocol_constants", "seeded_partitions", "view_keys"]
