"""P2-04-1, Stage A (P2-04-P Section 5 item 7, "Candidates"): public LINK and UNLINK candidates of the ``on`` and
``part_of`` edges at a repair tick, their features and the seal.

Planned: reviewed by the user before any run (D-059).  Pure functions on public inputs only: the committed node
memory after the tick's deduplication and the base memory's own repairs, the edge store after its propagation, and
the pair evidence (``p2_04a_pairs``).  No label, truth or future frame is read here.  The teacher labels the rows
only after ``seal_rows`` (the P2-03b seal, reused unchanged) has sealed them.

Candidate types (the surface types of R1 are not written):

- ``on_link`` for an ordered pair (child, parent) of records when
  - the pair has an ``on`` observation since the previous repair tick (``p2_04a_pairs``: a mask contact within
    ``contact_max_gap_m`` in 3D with the child's bottom not more than ``on_below_tolerance_m`` below the parent's);
  - the edge store would execute LINK(on, child, parent) now: both records present and not retracted, the child
    without an open ``on`` edge, no cycle.  An open edge therefore removes its child's candidates (Section 7 item 9),
    with one exception: a child whose open edge has an ``on_unlink`` row at this tick gets rows to other parents,
    marked ``"replaces": <edge_id>``.  Such a row can execute only in a program that closes that edge first
    (RELINK = UNLINK + LINK, Section 5 item 4);
  - the parent is among the child's ``parents_per_child`` (3) such parents with the smallest absolute vertical gap
    seen in a contact row (ties to the smaller record ID).
- ``on_unlink`` for an open ``on`` edge between two records when, since the previous repair tick,
  - ``seen_away``: the child has a fragment whose box lies more than ``away_pad_m`` from the parent's stored box; or
  - ``parent_without_child``: in a frame in which the parent has a fragment, the node memory wrote a NOOP for the
    child (its place was in view and no fragment was bound to it).

- ``part_of_link`` (R3-b) for an ordered pair (child, parent) of records when
  - the pair has contact rows (nested, overlapping or touching masks within ``contact_max_gap_m``) in at least
    ``part_of_min_contact_frames`` (2) frames, one of them since the previous repair tick;
  - at least ``part_of_box_inside_min`` (0.9) of the child's stored box volume lies inside the parent's stored box
    widened by ``part_of_flush_pad_m`` on every side ("inside or flush with"), and the parent's box is the larger;
  - the edge store would execute LINK(part_of, child, parent) now (both present and not retracted, the child without
    an open ``part_of`` edge, no cycle, depth at most 2), with the same ``replaces`` exception as ``on_link``;
  - the parent is among the child's ``parents_per_child`` (3) such parents with the smallest box volume (ties to the
    smaller record ID).
- ``part_of_unlink`` for an open ``part_of`` edge between two records when, since the previous repair tick, the child
  has a fragment whose box lies more than ``away_pad_m`` from the parent's stored box (``seen_away``).  A part keeps
  its whole across a move (Section 5 item 5), so this row questions a link, not a move; ``parent_without_child`` is
  not a reason here (a part is often hidden while its whole is in view).

Edges and candidates at a composite are left to R3-a and R1.  More than ``RUNAWAY_CANDIDATES`` rows in one tick fails
the job.

Rows.  One per candidate, JSON-ready, features rounded to 6 decimals::

    {"candidate_id": "500|on_link|entity:0a..|entity:9c..", "type": "on_link", "edge_type": "on",
     "child": "entity:0a..", "parent": "entity:9c..", "reasons": [],
     "scores": {"rank": 1, "gap_abs_min_m": 0.02, "top_test": true, "parent_volume_m3": 0.31},
     "features": {"frames_on": 4.0, "gap_mean_m": 0.021, ...}}

A link row of a child whose edge is questioned also has ``"replaces": "edge:3f.."``.

    {"candidate_id": "500|on_unlink|edge:3f..", "type": "on_unlink", "edge_type": "on", "edge_id": "edge:3f..",
     "child": "entity:0a..", "parent": "entity:9c..", "reasons": ["seen_away"],
     "scores": {"frames_away": 3, "frames_parent_without_child": 0}, "features": {...}}

``scores.top_test`` is the approved ``derived`` variant ``on.top`` (ruling R1 of 2026-12-07) evaluated on the two
records' stored boxes: the parent's box is the larger, at least ``footprint_containment_min`` of the child's
footprint lies inside the parent's, and the child's bottom is within ``vertical_tolerance_m`` of the parent's top.
The rule arm reads it; it is also a feature.  ``scores.box_test`` of a ``part_of_link`` row is the approved variant
``part_of.box`` on the same boxes: at least ``box_containment_min`` of the child's volume inside the parent's box
(not widened), and the parent's box the larger.

Proposed constants of R3-b (P2-04-P names the rule, not these values): ``part_of_min_contact_frames`` 2 is the
protocol's "in at least 2 frames"; ``part_of_box_inside_min`` 0.9 reuses the nested containment of P2-03b;
``part_of_flush_pad_m`` 0.25 reuses ``NODE_BOX_PAD_M`` of ruling 77, as the three ``on`` constants do.

Features hold scalars only: counts, geometric quantities and cosines.  No descriptor vector, type, asset or label
enters a row (Section 4 item 3).
"""

from __future__ import annotations

from typing import Any, Collection, Mapping, Sequence

import numpy as np

from identity_revision import p2_03b_candidates as cands
from identity_revision import p2_04a_pairs as pairs
from identity_revision import p2_04a_store as stores
from vsmt.lean_geometry import centroid_distance, cosine_similarity

SCHEMA_VERSION = "p2-04a-candidates-v1"
TYPES = ("on_link", "on_unlink", "part_of_link", "part_of_unlink")
EDGE_TYPE_OF = {"on_link": "on", "on_unlink": "on", "part_of_link": "part_of", "part_of_unlink": "part_of"}
LINK_TYPES = ("on_link", "part_of_link")
UNLINK_TYPES = ("on_unlink", "part_of_unlink")
#: Edge type -> its row types.  A layer evaluates, labels and counts each edge type apart.
TYPES_OF = {"on": ("on_link", "on_unlink"), "part_of": ("part_of_link", "part_of_unlink")}
UNLINK_REASONS = ("seen_away", "parent_without_child")
#: Proposed constants (the protocol names the rules, not these values); each reuses the 0.25 m of ruling 77.
CONTACT_MAX_GAP_M = 0.25
ON_BELOW_TOLERANCE_M = 0.25
AWAY_PAD_M = 0.25
PARENTS_PER_CHILD = 3
PART_OF_MIN_CONTACT_FRAMES = 2
PART_OF_BOX_INSIDE_MIN = 0.9
PART_OF_FLUSH_PAD_M = 0.25
RUNAWAY_CANDIDATES = cands.RUNAWAY_CANDIDATES
FEATURE_DECIMALS = cands.FEATURE_DECIMALS

_RECORD = ("evidence_count", "age_ticks", "ticks_since_last_seen", "missed_count", "state_active", "state_dormant",
           "volume_m3")
_SIDES = tuple(f"{side}_{name}" for side in ("child", "parent") for name in _RECORD)
_GEOMETRY = ("record_gap_m", "record_rise_m", "record_footprint", "record_box_inside", "record_centroid_distance_m",
             "record_cosine", "record_top_test")
_EVIDENCE = tuple(name for name in pairs.STATISTICS if name not in ("first_tick", "last_tick"))
ON_LINK_FEATURES = (*_EVIDENCE, "ticks_since_first_contact", "ticks_since_last_contact", "frames_covisible",
                    "contact_share", *_GEOMETRY, *_SIDES, "rank", "competitors", "parent_open_children",
                    "child_closed_edges", "replaces_open_edge")
ON_UNLINK_FEATURES = ("flag_seen_away", "flag_parent_without_child", "frames_away", "away_gap_max_m",
                      "frames_parent_without_child", "frames_child_seen", "frames_parent_seen", "edge_age_ticks",
                      "confirmations", "ticks_since_confirmed", "has_contact_rows", *_EVIDENCE,
                      "ticks_since_last_contact", *_GEOMETRY, *_SIDES)
_PART_GEOMETRY = ("record_box_inside_padded", "record_volume_ratio", "record_box_test")
PART_OF_LINK_FEATURES = (*_EVIDENCE, "ticks_since_first_contact", "ticks_since_last_contact", "frames_covisible",
                         "contact_share", *_GEOMETRY, *_PART_GEOMETRY, *_SIDES, "rank", "competitors",
                         "parent_open_children", "child_closed_edges", "replaces_open_edge")
PART_OF_UNLINK_FEATURES = ("frames_away", "away_gap_max_m", "frames_child_seen", "frames_parent_seen", "edge_age_ticks",
                           "confirmations", "ticks_since_confirmed", "has_contact_rows", *_EVIDENCE,
                           "ticks_since_last_contact", *_GEOMETRY, *_PART_GEOMETRY, *_SIDES)
FEATURES = {"on_link": ON_LINK_FEATURES, "on_unlink": ON_UNLINK_FEATURES, "part_of_link": PART_OF_LINK_FEATURES,
            "part_of_unlink": PART_OF_UNLINK_FEATURES}
#: Field-wise encoding of each feature (the ruling 89-2 kinds, as ``p2_03b_candidates.ENCODING``); others identity.
_COUNTS = ("rows", "frames_contact", "frames_nested", "frames_overlapping", "frames_touching", "frames_on",
           "frames_on_since", "contact_px_mean", "contact_px_max", "plane_rows", "ticks_since_first_contact",
           "ticks_since_last_contact", "frames_covisible", "competitors", "parent_open_children", "child_closed_edges",
           "frames_away", "frames_parent_without_child", "frames_child_seen", "frames_parent_seen", "edge_age_ticks",
           "confirmations", "ticks_since_confirmed",
           *(f"{side}_{name}" for side in ("child", "parent")
             for name in ("evidence_count", "age_ticks", "ticks_since_last_seen", "missed_count", "volume_m3")))
_METRIC = ("size_ratio_mean", "gap_mean_m", "gap_min_m", "gap_max_m", "gap_abs_min_m", "rise_mean_m", "box_gap_mean_m",
           "plane_angle_mean_deg", "plane_offset_mean_m", "record_gap_m", "record_rise_m", "record_centroid_distance_m",
           "away_gap_max_m", "record_volume_ratio")
ENCODING = {**{name: "log1p_standardize" for name in _COUNTS}, **{name: "standardize" for name in _METRIC}}


class P2EdgeCandidatesError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2EdgeCandidatesError(code)


def encoding_of(name: str) -> str:
    return ENCODING.get(name, "identity")


def protocol_constants() -> dict[str, Any]:
    """The registered constants, as ``configs/p2/p2_04a_protocol.json`` must state them under ``candidates``."""

    return {"schema_version": SCHEMA_VERSION, "types": list(TYPES), "contact_max_gap_m": CONTACT_MAX_GAP_M,
            "on_below_tolerance_m": ON_BELOW_TOLERANCE_M, "away_pad_m": AWAY_PAD_M, "parents_per_child": PARENTS_PER_CHILD,
            "unlink_reasons": list(UNLINK_REASONS), "runaway_candidates": RUNAWAY_CANDIDATES,
            "part_of_min_contact_frames": PART_OF_MIN_CONTACT_FRAMES, "part_of_box_inside_min": PART_OF_BOX_INSIDE_MIN,
            "part_of_flush_pad_m": PART_OF_FLUSH_PAD_M,
            "nested_min_containment": pairs.NESTED_MIN_CONTAINMENT, "plane_min_points": pairs.PLANE_MIN_POINTS,
            "feature_decimals": FEATURE_DECIMALS, "features": {name: list(order) for name, order in FEATURES.items()}}


def validate_protocol(protocol: Mapping[str, Any]) -> None:
    """Refuse a protocol file whose ``candidates`` block differs from this module's registered constants."""

    block = protocol.get("candidates") or {}
    expected = protocol_constants()
    differing = sorted(name for name in expected if block.get(name) != expected[name])
    _require(not differing, "protocol_differs:" + ",".join(differing))


def evidence_for(vertical_axis: int) -> pairs.PairEvidence:
    """The run's ``PairEvidence`` with the registered constants."""

    return pairs.PairEvidence(vertical_axis=vertical_axis, contact_max_gap_m=CONTACT_MAX_GAP_M,
                              on_below_tolerance_m=ON_BELOW_TOLERANCE_M)


def memory_owner(memory: Mapping[str, Any], *, closed: Collection[str] = ()) -> dict[str, str]:
    """Evidence key -> the record that holds it.  ``closed``: records closed by a SPLIT of the base memory, which a
    base may keep, retracted, beside the successors that now hold their evidence (P2-03b); they own nothing here.
    A key held by two other entities is refused."""

    owner: dict[str, str] = {}
    for entity in memory["entities"]:
        if str(entity["entity_id"]) in closed:
            continue
        for item in entity["evidence"]:
            key = cands.evidence_key(item)
            _require(key not in owner, f"evidence_key_shared:{key}")
            owner[key] = str(entity["entity_id"])
    return owner


# --------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------

def _round(value: float) -> float:
    return round(float(value), FEATURE_DECIMALS)


def _box(entity: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    return (np.asarray(entity["aabb_min_m"], dtype=np.float64).reshape(1, 3),
            np.asarray(entity["aabb_max_m"], dtype=np.float64).reshape(1, 3))


def _volume(entity: Mapping[str, Any]) -> float:
    lower, upper = _box(entity)
    return float(np.clip(upper - lower, 0.0, None).prod())


def record_summary(entity: Mapping[str, Any], tick: int) -> dict[str, float]:
    state = str(entity["state"])
    return {"evidence_count": float(len(entity["evidence"])),
            "age_ticks": float(tick - int(entity["versions"][0]["opened_at"])),
            "ticks_since_last_seen": float(tick - int(entity["last_seen_tick"])),
            "missed_count": float(entity["missed_opportunity_count"]),
            "state_active": float(state == "active"), "state_dormant": float(state == "dormant"),
            "volume_m3": _volume(entity)}


def record_geometry(child: Mapping[str, Any], parent: Mapping[str, Any], rule: Mapping[str, Any]) -> dict[str, float]:
    """Geometry of the two records' stored boxes and descriptor means; ``rule`` is the protocol's ``derived`` block
    (``vertical_axis`` and the ``on.top`` constants)."""

    vertical = int(rule["vertical_axis"])
    flat = [axis for axis in range(3) if axis != vertical]
    (lo_c, hi_c), (lo_p, hi_p) = _box(child), _box(parent)
    gap = float(lo_c[0, vertical] - hi_p[0, vertical])
    footprint = float(pairs.inside_share(lo_c, hi_c, lo_p, hi_p, flat)[0])
    top = rule["on"]["top"]
    passes = (_volume(parent) > _volume(child) and footprint >= float(top["footprint_containment_min"])
              and abs(gap) <= float(top["vertical_tolerance_m"]))
    return {"record_gap_m": gap, "record_rise_m": float(lo_c[0, vertical] - lo_p[0, vertical]),
            "record_footprint": footprint,
            "record_box_inside": float(pairs.inside_share(lo_c, hi_c, lo_p, hi_p, (0, 1, 2))[0]),
            "record_centroid_distance_m": float(centroid_distance(child, parent)),
            "record_cosine": float(cosine_similarity(child["descriptor_mean"], parent["descriptor_mean"])),
            "record_top_test": float(passes)}


def part_geometry(child: Mapping[str, Any], parent: Mapping[str, Any], rule: Mapping[str, Any]) -> dict[str, float]:
    """The ``part_of`` quantities of the two records' stored boxes: the child's volume share inside the parent's box
    widened by ``PART_OF_FLUSH_PAD_M``, the volume ratio child / parent and the ``part_of.box`` test."""

    (lo_c, hi_c), (lo_p, hi_p) = _box(child), _box(parent)
    padded = float(pairs.inside_share(lo_c, hi_c, lo_p - PART_OF_FLUSH_PAD_M, hi_p + PART_OF_FLUSH_PAD_M, (0, 1, 2))[0])
    inside = float(pairs.inside_share(lo_c, hi_c, lo_p, hi_p, (0, 1, 2))[0])
    child_volume, parent_volume = _volume(child), _volume(parent)
    passes = parent_volume > child_volume and inside >= float(rule["part_of"]["box"]["box_containment_min"])
    return {"record_box_inside_padded": padded,
            "record_volume_ratio": child_volume / parent_volume if parent_volume > 0.0 else 0.0,
            "record_box_test": float(passes)}


def _sides(child: Mapping[str, Any], parent: Mapping[str, Any], tick: int) -> dict[str, float]:
    return {**{f"child_{k}": v for k, v in record_summary(child, tick).items()},
            **{f"parent_{k}": v for k, v in record_summary(parent, tick).items()}}


def _row(candidate_id: str, kind: str, child: str, parent: str, features: Mapping[str, float],
         scores: Mapping[str, Any], *, edge_id: str | None = None, reasons: Sequence[str] = (),
         replaces: str | None = None) -> dict[str, Any]:
    _require(set(features) == set(FEATURES[kind]), f"features_differ:{kind}")
    row = {"candidate_id": candidate_id, "type": kind, "edge_type": EDGE_TYPE_OF[kind], "child": child, "parent": parent,
           "reasons": list(reasons), "scores": dict(scores),
           "features": {name: _round(features[name]) for name in FEATURES[kind]}}
    if edge_id is not None:
        row["edge_id"] = edge_id
    if replaces is not None:
        row["replaces"] = replaces
    return row


# --------------------------------------------------------------------------
# one tick
# --------------------------------------------------------------------------

def _link_rows(tick: int, entities: Mapping[str, Mapping[str, Any]], store: stores.EdgeStore, table: pairs.PairTable,
               rule: Mapping[str, Any], questioned: Mapping[str, str]) -> list[dict[str, Any]]:
    """``questioned``: child -> its open ``on`` edge that has an unlink row at this tick."""

    nodes = {rid: str(e["state"]) for rid, e in entities.items()}
    trial = store
    if questioned:  # what the store would accept once the questioned edges are closed
        trial = store.copy()
        closing = [{"atom": "UNLINK", "edge_id": edge_id, "reason": "relink"} for edge_id in sorted(questioned.values())]
        _require(trial.execute(closing, tick=tick, transaction="trial", nodes=nodes)["committed"], "trial_unlink_refused")
    old_parent = {child: store.parent_edge("on", child)["parent"] for child in questioned}
    by_child: dict[str, list[tuple[float, str, dict[str, float]]]] = {}
    for child, parent in table.pairs():
        if child not in entities or parent not in entities:
            continue
        sums = table.row(child, parent)
        if sums["frames_on_since"] < 1 or old_parent.get(child) == parent:
            continue
        if trial.link_refusal("on", child, parent, nodes) is not None:
            continue
        by_child.setdefault(child, []).append((sums["gap_abs_min_m"], parent, sums))
    open_children: dict[str, int] = {}
    for edge in store.open_edges("on"):
        open_children[edge["parent"]] = open_children.get(edge["parent"], 0) + 1
    closed_edges: dict[str, int] = {}
    for edge in store.closed_edges("on"):
        resolved = store.resolve(edge["child"])
        closed_edges[resolved] = closed_edges.get(resolved, 0) + 1
    rows = []
    for child in sorted(by_child):
        ranked = sorted(by_child[child], key=lambda item: (item[0], item[1]))
        for rank, (gap_abs, parent, sums) in enumerate(ranked[:PARENTS_PER_CHILD], start=1):
            geometry = record_geometry(entities[child], entities[parent], rule)
            covisible = table.covisible_frames(child, parent)
            features = {
                **{name: sums[name] for name in _EVIDENCE},
                "ticks_since_first_contact": tick - sums["first_tick"], "ticks_since_last_contact": tick - sums["last_tick"],
                "frames_covisible": float(covisible), "contact_share": sums["frames_contact"] / covisible,
                **geometry, **_sides(entities[child], entities[parent], tick), "rank": float(rank),
                "competitors": float(len(ranked)), "parent_open_children": float(open_children.get(parent, 0)),
                "child_closed_edges": float(closed_edges.get(child, 0)),
                "replaces_open_edge": float(child in questioned),
            }
            scores = {"rank": rank, "gap_abs_min_m": _round(gap_abs), "top_test": bool(geometry["record_top_test"]),
                      "parent_volume_m3": _round(_volume(entities[parent]))}
            rows.append(_row(f"{tick}|on_link|{child}|{parent}", "on_link", child, parent, features, scores,
                             replaces=questioned.get(child)))
    return rows


def _unlink_rows(tick: int, entities: Mapping[str, Mapping[str, Any]], store: stores.EdgeStore, table: pairs.PairTable,
                 evidence: pairs.PairEvidence, rule: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for edge in store.open_edges("on"):
        child, parent = edge["child"], edge["parent"]
        if stores.is_composite(child) or stores.is_composite(parent):
            continue
        _require(child in entities and parent in entities, f"edge_endpoint_not_in_memory:{edge['edge_id']}")
        seen = table.sightings(child)
        lower, upper = _box(entities[parent])
        gaps = pairs.box_gap(table.lo[seen], table.hi[seen], lower, upper) if seen.size else np.zeros(0)
        away = gaps > AWAY_PAD_M
        parent_ticks = set(table.tick[table.sightings(parent)].tolist())
        without = [t for t in evidence.missed_since(child, table.since) if t in parent_ticks]
        reasons = [name for name, fired in (("seen_away", bool(away.any())), ("parent_without_child", bool(without))) if fired]
        if not reasons:
            continue
        sums = table.row(child, parent)
        confirmed = edge["last_confirmed_at"]
        features = {
            "flag_seen_away": float("seen_away" in reasons), "flag_parent_without_child": float(bool(without)),
            "frames_away": float(np.unique(table.tick[seen][away]).size), "away_gap_max_m": float(gaps.max()) if seen.size else 0.0,
            "frames_parent_without_child": float(len(without)),
            "frames_child_seen": float(np.unique(table.tick[seen]).size), "frames_parent_seen": float(len(parent_ticks)),
            "edge_age_ticks": float(tick - int(edge["opened_at"])), "confirmations": float(len(edge["observed"])),
            "ticks_since_confirmed": float(tick - int(confirmed if confirmed is not None else edge["opened_at"])),
            "has_contact_rows": float(sums is not None),
            **{name: (sums[name] if sums is not None else 0.0) for name in _EVIDENCE},
            "ticks_since_last_contact": (tick - sums["last_tick"]) if sums is not None else float(tick - int(edge["opened_at"])),
            **record_geometry(entities[child], entities[parent], rule), **_sides(entities[child], entities[parent], tick),
        }
        scores = {"frames_away": int(features["frames_away"]), "frames_parent_without_child": len(without)}
        rows.append(_row(f"{tick}|on_unlink|{edge['edge_id']}", "on_unlink", child, parent, features, scores,
                         edge_id=edge["edge_id"], reasons=reasons))
    return rows


def _part_link_rows(tick: int, entities: Mapping[str, Mapping[str, Any]], store: stores.EdgeStore, table: pairs.PairTable,
                    rule: Mapping[str, Any], questioned: Mapping[str, str]) -> list[dict[str, Any]]:
    """``part_of_link`` rows; ``questioned``: child -> its open ``part_of`` edge that has an unlink row at this tick."""

    nodes = {rid: str(e["state"]) for rid, e in entities.items()}
    trial = store
    if questioned:
        trial = store.copy()
        closing = [{"atom": "UNLINK", "edge_id": edge_id, "reason": "relink"} for edge_id in sorted(questioned.values())]
        _require(trial.execute(closing, tick=tick, transaction="trial", nodes=nodes)["committed"], "trial_unlink_refused")
    old_parent = {child: store.parent_edge("part_of", child)["parent"] for child in questioned}
    by_child: dict[str, list[tuple[float, str, dict[str, float], dict[str, float]]]] = {}
    for child, parent in table.pairs():
        if child not in entities or parent not in entities or old_parent.get(child) == parent:
            continue
        sums = table.row(child, parent)
        if sums["frames_contact"] < PART_OF_MIN_CONTACT_FRAMES or not table.contact_ticks_since(child, parent):
            continue
        part = part_geometry(entities[child], entities[parent], rule)
        if part["record_box_inside_padded"] < PART_OF_BOX_INSIDE_MIN or not _volume(entities[parent]) > _volume(entities[child]):
            continue
        if trial.link_refusal("part_of", child, parent, nodes) is not None:
            continue
        by_child.setdefault(child, []).append((_volume(entities[parent]), parent, sums, part))
    open_children: dict[str, int] = {}
    for edge in store.open_edges("part_of"):
        open_children[edge["parent"]] = open_children.get(edge["parent"], 0) + 1
    closed_edges: dict[str, int] = {}
    for edge in store.closed_edges("part_of"):
        resolved = store.resolve(edge["child"])
        closed_edges[resolved] = closed_edges.get(resolved, 0) + 1
    rows = []
    for child in sorted(by_child):
        ranked = sorted(by_child[child], key=lambda item: (item[0], item[1]))
        for rank, (volume, parent, sums, part) in enumerate(ranked[:PARENTS_PER_CHILD], start=1):
            covisible = table.covisible_frames(child, parent)
            features = {
                **{name: sums[name] for name in _EVIDENCE},
                "ticks_since_first_contact": tick - sums["first_tick"], "ticks_since_last_contact": tick - sums["last_tick"],
                "frames_covisible": float(covisible), "contact_share": sums["frames_contact"] / covisible,
                **record_geometry(entities[child], entities[parent], rule), **part,
                **_sides(entities[child], entities[parent], tick), "rank": float(rank), "competitors": float(len(ranked)),
                "parent_open_children": float(open_children.get(parent, 0)),
                "child_closed_edges": float(closed_edges.get(child, 0)), "replaces_open_edge": float(child in questioned),
            }
            scores = {"rank": rank, "box_test": bool(part["record_box_test"]), "parent_volume_m3": _round(volume),
                      "box_inside_padded": _round(part["record_box_inside_padded"])}
            rows.append(_row(f"{tick}|part_of_link|{child}|{parent}", "part_of_link", child, parent, features, scores,
                             replaces=questioned.get(child)))
    return rows


def _part_unlink_rows(tick: int, entities: Mapping[str, Mapping[str, Any]], store: stores.EdgeStore, table: pairs.PairTable,
                      rule: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for edge in store.open_edges("part_of"):
        child, parent = edge["child"], edge["parent"]
        if stores.is_composite(child) or stores.is_composite(parent):
            continue
        _require(child in entities and parent in entities, f"edge_endpoint_not_in_memory:{edge['edge_id']}")
        seen = table.sightings(child)
        if not seen.size:
            continue
        lower, upper = _box(entities[parent])
        gaps = pairs.box_gap(table.lo[seen], table.hi[seen], lower, upper)
        away = gaps > AWAY_PAD_M
        if not away.any():
            continue
        sums = table.row(child, parent)
        confirmed = edge["last_confirmed_at"]
        features = {
            "frames_away": float(np.unique(table.tick[seen][away]).size), "away_gap_max_m": float(gaps.max()),
            "frames_child_seen": float(np.unique(table.tick[seen]).size),
            "frames_parent_seen": float(np.unique(table.tick[table.sightings(parent)]).size),
            "edge_age_ticks": float(tick - int(edge["opened_at"])), "confirmations": float(len(edge["observed"])),
            "ticks_since_confirmed": float(tick - int(confirmed if confirmed is not None else edge["opened_at"])),
            "has_contact_rows": float(sums is not None),
            **{name: (sums[name] if sums is not None else 0.0) for name in _EVIDENCE},
            "ticks_since_last_contact": (tick - sums["last_tick"]) if sums is not None else float(tick - int(edge["opened_at"])),
            **record_geometry(entities[child], entities[parent], rule), **part_geometry(entities[child], entities[parent], rule),
            **_sides(entities[child], entities[parent], tick),
        }
        scores = {"frames_away": int(features["frames_away"]), "frames_parent_without_child": 0}
        rows.append(_row(f"{tick}|part_of_unlink|{edge['edge_id']}", "part_of_unlink", child, parent, features, scores,
                         edge_id=edge["edge_id"], reasons=["seen_away"]))
    return rows


def generate(memory: Mapping[str, Any], store: stores.EdgeStore, table: pairs.PairTable, evidence: pairs.PairEvidence, *,
             rule: Mapping[str, Any], types: Sequence[str] = TYPES, closed: Collection[str] = ()) -> list[dict[str, Any]]:
    """Every candidate of the tick (``memory["tick"]``): ``on`` unlink rows, ``on`` link rows, then the same for
    ``part_of``, each block by candidate ID.

    ``store``: the edge store after this tick's propagation; ``table``: ``evidence.table(owner, since=previous
    repair tick)`` under the ownership of ``memory``; ``rule``: the protocol's ``derived`` block; ``closed``: the
    records closed by a SPLIT of the base memory, which are never an end of a candidate.
    """

    _require(set(types) <= set(TYPES), "candidate_type_unknown")
    tick = int(memory["tick"])
    entities = {str(e["entity_id"]): e for e in memory["entities"] if str(e["entity_id"]) not in closed}
    rows: list[dict[str, Any]] = []
    if "on_unlink" in types:
        rows.extend(sorted(_unlink_rows(tick, entities, store, table, evidence, rule), key=lambda r: r["candidate_id"]))
    if "on_link" in types:
        questioned = {row["child"]: row["edge_id"] for row in rows if row["type"] == "on_unlink"}
        rows.extend(sorted(_link_rows(tick, entities, store, table, rule, questioned), key=lambda r: r["candidate_id"]))
    part_unlinks: list[dict[str, Any]] = []
    if "part_of_unlink" in types:
        part_unlinks = sorted(_part_unlink_rows(tick, entities, store, table, rule), key=lambda r: r["candidate_id"])
        rows.extend(part_unlinks)
    if "part_of_link" in types:
        questioned = {row["child"]: row["edge_id"] for row in part_unlinks}
        rows.extend(sorted(_part_link_rows(tick, entities, store, table, rule, questioned), key=lambda r: r["candidate_id"]))
    _require(len({r["candidate_id"] for r in rows}) == len(rows), "candidate_id_duplicate")
    _require(len(rows) <= RUNAWAY_CANDIDATES, f"runaway_candidates:{tick}:{len(rows)}")
    return rows


def confirmations(store: stores.EdgeStore, table: pairs.PairTable) -> dict[int, list[tuple[str, str, str]]]:
    """Tick -> the open edges (type, child, parent) observed at that tick since the previous repair tick: an ``on``
    edge by an ``on`` observation of its pair, a ``part_of`` edge by any contact row of its pair.  The caller passes
    each to ``EdgeStore.confirm``."""

    out: dict[int, list[tuple[str, str, str]]] = {}
    for edge in store.open_edges("on"):
        for tick in table.on_ticks_since(edge["child"], edge["parent"]):
            out.setdefault(tick, []).append(("on", edge["child"], edge["parent"]))
    for edge in store.open_edges("part_of"):
        for tick in table.contact_ticks_since(edge["child"], edge["parent"]):
            out.setdefault(tick, []).append(("part_of", edge["child"], edge["parent"]))
    return dict(sorted(out.items()))


seal_rows = cands.seal_rows
verify_chain = cands.verify_chain

__all__ = [
    "AWAY_PAD_M", "CONTACT_MAX_GAP_M", "EDGE_TYPE_OF", "ENCODING", "FEATURES", "LINK_TYPES", "ON_BELOW_TOLERANCE_M",
    "ON_LINK_FEATURES", "ON_UNLINK_FEATURES", "P2EdgeCandidatesError", "PARENTS_PER_CHILD", "PART_OF_BOX_INSIDE_MIN",
    "PART_OF_FLUSH_PAD_M", "PART_OF_LINK_FEATURES", "PART_OF_MIN_CONTACT_FRAMES", "PART_OF_UNLINK_FEATURES",
    "RUNAWAY_CANDIDATES",
    "SCHEMA_VERSION", "TYPES", "TYPES_OF", "UNLINK_REASONS", "UNLINK_TYPES", "confirmations", "encoding_of", "evidence_for",
    "generate", "memory_owner", "part_geometry", "protocol_constants", "record_geometry", "record_summary", "seal_rows",
    "validate_protocol", "verify_chain",
]
