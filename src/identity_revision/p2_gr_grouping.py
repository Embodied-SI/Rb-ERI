"""GR (grouping before association): which masks of one SAM 2.1 frame are removed or joined before the frozen memory
reads the frame, and the grouped frame in the frozen cache format.

Registered in ``docs/reviews/2026-12-16_p2_sam2_gr_registration.md`` (user release of 2026-12-16; proposal
``docs/reviews/2026-12-16_p2_sam2_rescue_proposal.md`` Section 4, option GR).  The frozen memory makes one
rectangular assignment per frame, so a record takes at most one mask of a frame; a second mask of the same object
is born as a second record.  GR changes the frame, not the memory: the memory, its heads and its evaluator are the
frozen ``dea8c20`` code.

Two arms, one plan per frame:

- **R-G** (``rule_plan``), public inputs only.  A pair of masks is *nested* when at least ``NESTED_MIN_CONTAINMENT``
  (0.9) of the smaller mask lies in the larger (``p2_03b_candidates.frame_relations``).  The smaller mask of a nested
  pair is removed when its pixel count is at least ``RULE_MIN_RATIO`` (0.5) of the larger mask's, or when the cosine
  of the two masks' descriptors is at least ``RULE_MIN_COSINE`` (0.8).  The descriptors are the ones the runner gives
  the memory (the frozen ReID projection).  Nothing is joined.  The largest mask of a frame is never removed, and
  every removed mask lies in a mask that stays.
- **O-G** (``truth_plan``), the ceiling: the plan reads each mask's private label.  For every in-scope object label
  with two or more masks in the frame, the masks are taken from the largest to the smallest; a mask nested in a
  larger mask of the label that stays is removed; if two or more stay, they are joined into one mask, their union.
  Masks with a structural label or no label are untouched.

``grouped_frame`` builds the frame.  A mask that stays keeps its record as it is (descriptors, geometry, mask digest)
under a new fragment ID.  A joined mask is a new fragment: its geometry is the frozen builder's on the union mask and
the frame's public depth; its two descriptors are the pixel-weighted mean of the members' descriptors, renormalised
(``joined_descriptor``).  That mean is an approximation of the descriptor the front end would give the union: the
host has no GPU to compute it.  Fragments are ordered by mask digest and numbered by position, as the frozen builder
does.  A union the frozen builder refuses for lack of depth support is not joined: its members stay as they are and
the join is reported as failed.

Example.  A frame holds ``fragment:0000`` (a bin, 1,480 px), ``fragment:0001`` (its lid, 420 px, 0.97 of it inside the
bin's mask, cosine 0.86) and ``fragment:0002`` (a wall, 9,000 px).  ``rule_plan`` returns::

    {"drops": [{"fragment": "fragment:0001", "into": "fragment:0000", "why": "cosine", "containment": 0.97,
                "ratio": 0.2838, "cosine": 0.86}], "joins": []}

and ``grouped_frame`` returns a frame of two fragments, the bin and the wall, numbered by mask digest.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from identity_revision import p2_02_errors as errors
from identity_revision import p2_03_admission as adm
from identity_revision import p2_03b_candidates as cands
from vsmt import lean_frontend_cache as fc

SCHEMA_VERSION = "p2-gr-grouping-v1"
#: L-G with the pair head of another seed, for the variation read of the P2-dev2 confirmation
#: (docs/reviews/2026-12-17_p2_sam2_lg_confirmation.md): arm -> head seed.  L-G and L-G-c read the head of seed 7.
SEED_ARMS = {"L-G-s19": 19, "L-G-s31": 31, "L-G-s43": 43, "L-G-s59": 59}
ARMS = ("O-G", "R-G", "L-G", "L-G-c", *SEED_ARMS)  # L-G, L-G-c: docs/reviews/2026-12-16_p2_sam2_lg_registration.md
#: the arms grouped by the learned pair head: L-G-c at the calibrated threshold (Section 13), the others at 0.5
LEARNED_ARMS = ("L-G", "L-G-c", *SEED_ARMS)
CALIBRATED_ARM = "L-G-c"
NESTED_MIN_CONTAINMENT = cands.NESTED_MIN_CONTAINMENT
#: R-G: the smaller mask of a nested pair is removed at this pixel ratio (smaller / larger) or above ...
RULE_MIN_RATIO = 0.5
#: ... or at this descriptor cosine or above.
RULE_MIN_COSINE = 0.8
DEPTH_REFUSAL = "fragment_depth_support_insufficient"


class P2GroupingError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2GroupingError(code)


def cosine(a: Any, b: Any) -> float | None:
    """The cosine of two vectors; None when either has no length."""

    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    norm = float(np.linalg.norm(x) * np.linalg.norm(y))
    return None if norm == 0.0 else float(np.dot(x, y)) / norm


def _stack(fragment_ids: Sequence[str], masks: Any) -> tuple[list[str], np.ndarray, dict[str, int], dict[str, int]]:
    ids = [str(f) for f in fragment_ids]
    stack = np.asarray(masks, dtype=bool)
    _require(stack.ndim == 3 and stack.shape[0] == len(ids), "masks_do_not_match_fragments")
    _require(len(set(ids)) == len(ids), "fragment_id_duplicate")
    position = {fragment_id: n for n, fragment_id in enumerate(ids)}
    sizes = {fragment_id: int(stack[n].sum()) for fragment_id, n in position.items()}
    return ids, stack, position, sizes


# --------------------------------------------------------------------------
# the two plans
# --------------------------------------------------------------------------

def rule_plan(fragment_ids: Sequence[str], masks: Any, descriptors: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    """R-G on one frame.  ``descriptors``: fragment ID -> the descriptor the runner gives the memory.

    Returns ``{"drops": [...], "joins": []}``; one drop per removed mask, ``into`` the mask that stays in its place
    (the largest container that meets the rule, followed upwards while that container is itself removed).
    """

    ids, stack, position, sizes = _stack(fragment_ids, masks)
    order = lambda f: (sizes[f], f)  # noqa: E731  (smaller first; equal sizes by fragment ID)
    found: dict[str, dict[str, Any]] = {}
    for (_, a, b), relation in sorted(cands.frame_relations("", ids, stack).items()):
        if relation != "nested":
            continue
        small, large = sorted((a, b), key=order)
        inter = int(np.logical_and(stack[position[small]], stack[position[large]]).sum())
        ratio = sizes[small] / sizes[large]
        similarity = cosine(descriptors[small], descriptors[large])
        if ratio >= RULE_MIN_RATIO:
            why = "ratio"
        elif similarity is not None and similarity >= RULE_MIN_COSINE:
            why = "cosine"
        else:
            continue
        if small not in found or order(large) > order(found[small]["into"]):
            found[small] = {"fragment": small, "into": large, "why": why, "containment": inter / sizes[small],
                            "ratio": ratio, "cosine": similarity}
    for drop in found.values():
        while drop["into"] in found:  # the container is removed too: name the one above it
            drop["into"] = found[drop["into"]]["into"]
    return {"drops": [found[f] for f in ids if f in found], "joins": []}


def group_plan(fragment_ids: Sequence[str], masks: Any, groups: Mapping[str, Sequence[str]], *,
               why: str = "nested_same_label") -> dict[str, Any]:
    """O-G's plan for given groups of one frame (``groups``: group name -> fragment IDs, two or more each).

    Per group, in name order, the members are taken from the largest to the smallest; a member nested in a larger
    member that stays is removed; if two or more stay, they are joined.  Returns ``{"drops": [...], "joins": [...]}``;
    a join is ``{"label", "members", "pixels"}`` with the members from the largest to the smallest, a drop names the
    member it is nested in.  ``truth_plan`` passes the private labels as groups, L-G its predicted groups.
    """

    ids, stack, position, sizes = _stack(fragment_ids, masks)
    seen = [str(f) for members in groups.values() for f in members]
    _require(len(set(seen)) == len(seen) and set(seen) <= set(ids), "groups_overlap_or_name_unknown_fragments")
    drops: dict[str, dict[str, Any]] = {}
    joins = []
    for label in sorted(groups):
        members = sorted((str(f) for f in groups[label]), key=lambda f: (-sizes[f], f))
        if len(members) < 2:
            continue
        kept = [members[0]]
        for fragment_id in members[1:]:
            mask = stack[position[fragment_id]]
            container = None
            for other in kept:
                inter = int(np.logical_and(mask, stack[position[other]]).sum())
                if inter / sizes[fragment_id] >= NESTED_MIN_CONTAINMENT:
                    container = (other, inter)
                    break
            if container is None:
                kept.append(fragment_id)
                continue
            drops[fragment_id] = {"fragment": fragment_id, "into": container[0], "why": why,
                                  "label": label, "containment": container[1] / sizes[fragment_id],
                                  "ratio": sizes[fragment_id] / sizes[container[0]], "cosine": None}
        if len(kept) >= 2:
            joins.append({"label": label, "members": kept, "pixels": [sizes[f] for f in kept]})
    return {"drops": [drops[f] for f in ids if f in drops], "joins": joins}


def truth_plan(fragment_ids: Sequence[str], masks: Any, labels: Mapping[str, str | None]) -> dict[str, Any]:
    """O-G on one frame.  ``labels``: fragment ID -> the evaluator's private label (None: unlabelled).

    The groups are the in-scope labels with their masks (``group_plan``); masks with a structural label or no label
    are untouched.
    """

    by_label: dict[str, list[str]] = {}
    for fragment_id in fragment_ids:
        label = labels[str(fragment_id)]
        if errors.in_scope_instance(label):
            by_label.setdefault(str(label), []).append(str(fragment_id))
    return group_plan(fragment_ids, masks, by_label)


def check_plan(plan: Mapping[str, Any], fragment_ids: Sequence[str]) -> None:
    """A fragment is removed or joined at most once, never both, and every name is a fragment of the frame."""

    known = {str(f) for f in fragment_ids}
    dropped = [str(d["fragment"]) for d in plan["drops"]]
    joined = [str(f) for join in plan["joins"] for f in join["members"]]
    _require(len(set(dropped)) == len(dropped) and len(set(joined)) == len(joined), "plan_names_a_fragment_twice")
    _require(not set(dropped) & set(joined), "plan_removes_a_joined_fragment")
    _require(set(dropped) | set(joined) <= known, "plan_names_an_unknown_fragment")
    _require(all(str(d["into"]) in known - set(dropped) for d in plan["drops"]), "plan_drops_into_a_removed_fragment")
    _require(all(len(join["members"]) >= 2 for join in plan["joins"]), "plan_joins_fewer_than_two")


# --------------------------------------------------------------------------
# the grouped frame
# --------------------------------------------------------------------------

def joined_descriptor(vectors: Sequence[Sequence[float]], weights: Sequence[float]) -> list[float]:
    """The weighted mean of unit descriptors, renormalised to unit length."""

    _require(len(vectors) == len(weights) and len(vectors) >= 2, "join_needs_two_descriptors")
    matrix = np.asarray(vectors, dtype=np.float64)
    mean = (matrix * np.asarray(weights, dtype=np.float64)[:, None]).sum(axis=0)
    norm = float(np.linalg.norm(mean))
    _require(norm > 0.0, "joined_descriptor_has_no_length")
    return [float(v) for v in mean / norm]


def grouped_frame(frame: Mapping[str, Any], masks: Any, plan: Mapping[str, Any], *,
                  descriptor_asset_sha256s: Mapping[str, str], depth_m: Any = None,
                  calibration: Mapping[str, Any] | None = None, pose: Mapping[str, Any] | None = None,
                  geometry_config: Any = None) -> tuple[dict[str, Any], list[np.ndarray], dict[str, Any]]:
    """One sealed frame after the plan, its masks in fragment order, and what became of each source fragment.

    ``frame`` and ``masks`` (bool [n, H, W]) are the frozen cache frame as read.  The geometry inputs (public depth,
    intrinsics, causal pose, the frozen geometry configuration) are needed only when the plan joins.  Returns
    ``(frame, masks, sources)`` with ``sources = {"fragments": {new ID: {"kind": "kept", "source": old ID} or
    {"kind": "joined", "members": [old IDs], "label": ...}}, "dropped": {old ID: old ID it lies in},
    "joins_failed": [{"label", "members", "reason"}]}``.  An empty plan gives back the frame it was given.
    """

    records = list(frame["fragments"])
    stack = np.asarray(masks, dtype=bool)
    _require(stack.ndim == 3 and stack.shape[0] == len(records), "masks_do_not_match_the_frame")
    ids = [str(record["fragment_id"]) for record in records]
    check_plan(plan, ids)
    position = {fragment_id: n for n, fragment_id in enumerate(ids)}
    for n, record in enumerate(records):
        _require(fc.mask_sha256_of(stack[n]) == record["mask_sha256"], "mask_digest_differs")
    dropped = {str(d["fragment"]): str(d["into"]) for d in plan["drops"]}
    built: list[tuple[Any, dict[str, Any], np.ndarray, dict[str, Any]]] = []  # proposal, record, mask, source
    failed = []
    gone = set(dropped)
    for join in plan["joins"]:
        members = [str(f) for f in join["members"]]
        _require(depth_m is not None and calibration is not None and pose is not None and geometry_config is not None,
                 "join_needs_the_geometry_inputs")
        _require([float(v) for v in pose["position_m"]] == [float(v) for v in frame["camera_position_m"]],
                 "pose_is_not_the_frame_pose")
        union = np.ascontiguousarray(np.logical_or.reduce([stack[position[f]] for f in members]))
        weights = [int(records[position[f]]["pixel_count"]) for f in members]
        descriptors = {name: joined_descriptor([records[position[f]][f"descriptor_{name}"] for f in members], weights)
                       for name in fc.DESCRIPTOR_SETS}
        proposal = adm.anonymous_mask(union, len(records) + len(built))
        try:
            record = fc.build_fragment(ordinal=0, mask=proposal, depth_m=depth_m, calibration=calibration, pose=pose,
                                       geometry_config=geometry_config, descriptors=descriptors)
        except fc.LeanFrontendCacheError as exc:
            if exc.reason != DEPTH_REFUSAL:
                raise P2GroupingError(f"{exc.reason}:{exc.detail}") from exc
            failed.append({"label": join.get("label"), "members": members, "reason": exc.reason})
            continue
        gone |= set(members)
        built.append((proposal, record, union, {"kind": "joined", "members": members, "label": join.get("label")}))
    kept: dict[str, tuple[dict[str, Any], np.ndarray, dict[str, Any]]] = {}
    proposals = []
    for n, record in enumerate(records):
        if ids[n] in gone:
            continue
        proposal = adm.anonymous_mask(stack[n], n)
        kept[proposal.mask_sha256] = (record, stack[n], {"kind": "kept", "source": ids[n]})
        proposals.append(proposal)
    for proposal, record, union, source in built:
        kept[proposal.mask_sha256] = (record, union, source)
        proposals.append(proposal)
    try:
        admitted = fc.admit_proposals(proposals)
    except fc.LeanFrontendCacheError as exc:
        raise P2GroupingError(f"{exc.reason}:{exc.detail}") from exc
    _require(len(admitted) == len(proposals), "admission_dropped_a_mask")
    rows, out_masks, sources = [], [], {}
    for ordinal, proposal in enumerate(admitted):
        record, mask, source = kept[proposal.mask_sha256]
        fragment_id = f"fragment:{ordinal:04d}"
        rows.append({**record, "fragment_id": fragment_id})
        out_masks.append(np.ascontiguousarray(mask))
        sources[fragment_id] = source
    out = fc.build_frame(
        tick=int(frame["tick"]), frame_digest=str(frame["frame_digest"]), camera_position_m=frame["camera_position_m"],
        camera_forward=frame["camera_forward"], fragments=rows, surfaces=frame["surfaces"], free_space=frame["free_space"],
        visibility=frame["visibility"], frontend_config_sha256=fc.D223_FRONTEND_CONFIG_SHA256,
        descriptor_asset_sha256s=descriptor_asset_sha256s)
    return out, out_masks, {"fragments": sources, "dropped": dropped, "joins_failed": failed}


def plan_counts(plan: Mapping[str, Any], sources: Mapping[str, Any]) -> dict[str, int]:
    """The counts of one frame the job sums: masks removed by reason, joins made and failed, masks joined."""

    joined = [s for s in sources["fragments"].values() if s["kind"] == "joined"]
    out = {"drops": len(plan["drops"]), "joins": len(joined), "joins_failed": len(sources["joins_failed"]),
           "masks_joined": sum(len(s["members"]) for s in joined),
           "frames_changed": int(bool(plan["drops"]) or bool(joined))}
    for drop in plan["drops"]:
        out[f"drops_{drop['why']}"] = out.get(f"drops_{drop['why']}", 0) + 1
    return out


__all__ = ["ARMS", "CALIBRATED_ARM", "LEARNED_ARMS", "NESTED_MIN_CONTAINMENT", "P2GroupingError", "RULE_MIN_COSINE",
           "RULE_MIN_RATIO", "SCHEMA_VERSION", "SEED_ARMS",
           "check_plan", "cosine", "group_plan", "grouped_frame", "joined_descriptor", "plan_counts", "rule_plan", "truth_plan"]
