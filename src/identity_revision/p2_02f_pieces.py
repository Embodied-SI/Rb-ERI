"""P2-02f (approved 2026-12-06, PLAN Section 10 row P2-02f): SAM 2.1 pieces of one instance, as a pure core.

Descriptive: validation, SAM 2.1 front end, seed 7 (the P2-02 descriptive reading of D-225-P Q5), variants frozen, O
and OG.  Input to PLAN Section 10.1 only; nothing here sets a threshold or tunes the memory.  Nothing in this module
reads a file; ``ops/p2/p2_02f_job.py`` feeds it.

Terms.

- Label: the teacher's label of a fragment, the frozen dominance key at 0.5 share (``labels`` of the P2-02 history
  log; None when ambiguous or mostly background).
- Piece group: two or more fragments of one frame with the same label.  Its scope is ``object`` (in scope, P2-02 item
  4), ``floor`` (``room|N``) or ``structural`` (wall, door, window, ceiling, objects spawned after the reload).  Its
  type is the ProcTHOR type prefix of the label (``Mug|3|4`` -> ``Mug``, a part ``Dresser|4|1___2`` -> ``Dresser``;
  ``lean_teacher.structural_type_of``); groups, group outcomes and folds are also counted by type (review of
  2026-12-07, item 13).
- Pair relation of two pieces with masks A and B, containment c = |A and B| / min(|A|, |B|):
  - ``nested``: c >= 0.9, the smaller piece lies at least 90 % inside the other (the rule of the 2026-12-06
    ARKitScenes reading in PLAN Section 10.1);
  - ``overlapping``: 0 < c < 0.9;
  - ``touching``: disjoint, and a 4-neighbour of a pixel of A is in B;
  - ``apart``: otherwise.
  The relation itself is ``p2_03b_candidates.pair_relation`` (the one definition shared with P2-03b-0 and P2-02i,
  P2-03b-P item 15); this module adds the containment, IoU and size ratio.  A group takes the first relation in that
  order that any of its pairs has.
- X1 keeper: the piece first in the teacher's X1 order (pixels on the labelled instance, then pixel count, then
  fragment ID; ``lean_teacher.association_targets``, D-224-X ruling X1).  The teacher applies X1 only to pieces
  labelled towards the same recalled entity.  The history log has no recall sets, so the keeper here is the X1 order
  over the whole group.  ``largest`` is the piece with the most pixels (ties: fragment ID).
- Piece outcome in a run, against P2-02's ledger before the tick:
  - ``carrier``: BIND or REACTIVATE into a record whose strict-majority label is the piece's label;
  - ``other``: BIND or REACTIVATE into any other record (a split-closed record included);
  - ``birth``: BIRTH;
  - ``uncommitted``: no atom names the fragment.
  Group outcome: ``no_carrier`` (no record carried the label before the tick), else ``one_to_carrier``,
  ``several_to_carriers`` or ``none_to_carrier``.  The winner of a ``one_to_carrier`` group is compared with the X1
  keeper and with the largest piece.
- Fold of pieces: a deduplication fold, or an oracle MERGE (kind ``merge``), of two records that hold two pieces of
  one label from one frame.  Per scope present, the fold takes the closest relation of those pairs and lists the types
  of their labels; a fold row with pieces of two types counts once under each type.  Over the object scope this is
  P2-02's ``part_whole_double_folds`` (checked on every run).
- Floor: per frame the number of fragments labelled ``room|N``; at the end of a run, per room, the records holding
  its evidence, the records it is the strict majority of, and the share of its evidence in the largest holder.

Example (one frame).  Fragments 0 (a cabinet, 900 px), 1 (60 px of the same cabinet, all inside 0), 2 (``room|3``,
400 px) and 3 (``room|3``, 380 px, touching 2).  Groups: the cabinet (nested, keeper 0, scope object) and ``room|3``
(touching, scope floor).  If the run binds 1 to the cabinet's carrier and births 0, the cabinet group is
``one_to_carrier`` with a winner that is neither the keeper nor the largest piece.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from identity_revision import p2_02_errors as errors
from identity_revision import p2_03b_candidates as cands
from vsmt import lean_teacher as lt

SCHEMA_VERSION = "p2-02f-pieces-v1"
NESTED_MIN_CONTAINMENT = cands.NESTED_MIN_CONTAINMENT
RELATIONS = cands.RELATIONS
SCOPES = ("object", "floor", "structural")
OUTCOMES = ("carrier", "other", "birth", "uncommitted")
GROUP_OUTCOMES = ("no_carrier", "one_to_carrier", "several_to_carriers", "none_to_carrier")
FOLD_KINDS = ("dedup", "merge")
BIND_ATOMS = ("BIND", "REACTIVATE")
FLOOR_TYPE = "room"
#: Floor pieces of a frame with floor (inclusive upper bounds).
FLOOR_PIECE_BINS = ((1, "1"), (2, "2"), (3, "3"), (5, "4-5"), (None, "6+"))
#: Smaller-to-larger pixel ratio of a nested pair (exclusive upper bounds).
SIZE_RATIO_BINS = ((0.05, "<0.05"), (0.2, "0.05-0.2"), (0.5, "0.2-0.5"), (None, ">=0.5"))


class P2PiecesError(ValueError):
    pass


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2PiecesError(code)


def scope_of(label: str) -> str:
    if errors.in_scope_instance(label):
        return "object"
    return "floor" if lt.structural_type_of(label) == FLOOR_TYPE else "structural"


def type_of(label: str) -> str:
    """The ProcTHOR type prefix of a label (everything up to the first ``|``)."""

    return lt.structural_type_of(label)


def floor_bin(pieces: int) -> str:
    return next(name for upper, name in FLOOR_PIECE_BINS if upper is None or pieces <= upper)


def ratio_bin(ratio: float) -> str:
    return next(name for upper, name in SIZE_RATIO_BINS if upper is None or ratio < upper)


# --------------------------------------------------------------------------
# one frame: piece groups and their geometry
# --------------------------------------------------------------------------

def pair_relation(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Relation (``p2_03b_candidates.pair_relation``), containment, IoU and size ratio of two non-empty masks of one
    frame."""

    try:
        relation = cands.pair_relation(a, b)
    except cands.P2CandidatesError as exc:  # mask_shape_mismatch, mask_empty
        raise P2PiecesError(str(exc)) from exc
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    size_a, size_b = int(a.sum()), int(b.sum())
    inter = int(np.logical_and(a, b).sum())
    return {"relation": relation, "containment": inter / min(size_a, size_b), "iou": inter / (size_a + size_b - inter),
            "size_ratio": min(size_a, size_b) / max(size_a, size_b)}


def frame_groups(*, tick: int, frame_digest: str, fragment_ids: Sequence[str], masks: np.ndarray,
                 labels: Mapping[str, str | None], object_pixels: Mapping[str, float],
                 pixel_counts: Mapping[str, int]) -> list[dict[str, Any]]:
    """Piece groups of one frame.  ``masks[n]`` is the mask of ``fragment_ids[n]``; ``labels`` maps each fragment to
    its label; ``object_pixels`` to its pixels on that label's instance; ``pixel_counts`` to its public pixel count."""

    masks = np.asarray(masks, dtype=bool)
    _require(masks.shape[0] == len(fragment_ids), "masks_do_not_match_fragments")
    by_label: dict[str, list[int]] = {}
    for n, fragment_id in enumerate(fragment_ids):
        label = labels[str(fragment_id)]
        if label is not None:
            by_label.setdefault(str(label), []).append(n)
    groups = []
    for label, indices in sorted(by_label.items()):
        if len(indices) < 2:
            continue
        pieces = [str(fragment_ids[n]) for n in indices]
        keeper = sorted(pieces, key=lambda f: (-float(object_pixels[f]), -int(pixel_counts[f]), f))[0]
        largest = sorted(pieces, key=lambda f: (-int(pixel_counts[f]), f))[0]
        pairs = []
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                pairs.append({"a": pieces[i], "b": pieces[j], **pair_relation(masks[indices[i]], masks[indices[j]])})
        present = {p["relation"] for p in pairs}
        groups.append({"tick": int(tick), "frame_digest": str(frame_digest), "label": label, "scope": scope_of(label),
                       "type": type_of(label), "pieces": pieces, "keeper": keeper, "largest": largest, "pairs": pairs,
                       "relation": next(r for r in RELATIONS if r in present)})
    return groups


def pair_table(groups: Iterable[Mapping[str, Any]]) -> dict[tuple[str, str, str], str]:
    """(frame digest, fragment, fragment) with the fragments sorted -> relation, for every pair of every group."""

    table = {}
    for group in groups:
        for pair in group["pairs"]:
            a, b = sorted((str(pair["a"]), str(pair["b"])))
            table[(str(group["frame_digest"]), a, b)] = str(pair["relation"])
    return table


# --------------------------------------------------------------------------
# one run: outcomes, folds, floor
# --------------------------------------------------------------------------

def group_outcome(group: Mapping[str, Any], operations: Sequence[Mapping[str, Any]],
                  ledger: errors.IdentityLedger) -> dict[str, Any]:
    """The pieces' outcomes against the ledger before the tick (call it before the tick's record is applied)."""

    label = str(group["label"])
    atoms = {str(op["fragment_id"]): op for op in operations if op.get("fragment_id") is not None}
    outcomes = {}
    for piece in group["pieces"]:
        op = atoms.get(str(piece))
        if op is None:
            outcomes[piece] = "uncommitted"
        elif op["atom"] == "BIRTH":
            outcomes[piece] = "birth"
        elif op["atom"] in BIND_ATOMS:
            outcomes[piece] = "carrier" if ledger.majority_of(str(op["entity_id"])) == label else "other"
        else:
            raise P2PiecesError(f"fragment_atom_unknown:{op['atom']}")
    winners = [p for p in group["pieces"] if outcomes[p] == "carrier"]
    if not ledger.carriers_of(label):
        kind = "no_carrier"
    elif len(winners) == 1:
        kind = "one_to_carrier"
    elif winners:
        kind = "several_to_carriers"
    else:
        kind = "none_to_carrier"
    winner = winners[0] if kind == "one_to_carrier" else None
    return {"tick": int(group["tick"]), "label": label, "scope": group["scope"], "type": type_of(label),
            "relation": group["relation"], "pieces": len(group["pieces"]), "outcomes": outcomes, "group_outcome": kind,
            "winner_is_keeper": None if winner is None else winner == group["keeper"],
            "winner_is_largest": None if winner is None else winner == group["largest"],
            "keeper_among_winners": (group["keeper"] in winners) if winners else None}


def _keys_by_frame(keys: Iterable[str], digests: set[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for key in sorted(keys):
        digest = key.split("|", 1)[0]
        if digest in digests:
            out.setdefault(digest, []).append(key)
    return out


class PieceLedger(errors.IdentityLedger):
    """P2-02's ledger, unchanged, that also records the same-label same-frame pieces of the two records of each fold."""

    def __init__(self, labels: Mapping[str, str | None]) -> None:
        super().__init__(labels)
        self.piece_folds: list[dict[str, Any]] = []

    def _fold(self, canonical_id: str, folded_id: str, tick: int, *, subtype: str | None = None) -> None:
        canonical, folded = self.records.get(canonical_id), self.records.get(folded_id)
        if canonical is not None and folded is not None:
            shared = set(canonical.frames) & set(folded.frames)
            pairs = []
            if shared:
                left, right = _keys_by_frame(canonical.keys, shared), _keys_by_frame(folded.keys, shared)
                for digest in sorted(shared):
                    for key_a in left.get(digest, ()):
                        label = self.labels.get(key_a)
                        if label is not None:
                            pairs.extend((key_a, key_b, str(label)) for key_b in right.get(digest, ())
                                         if self.labels.get(key_b) == label)
            if pairs:
                self.piece_folds.append({"tick": int(tick), "kind": "merge" if subtype == "OM" else "dedup",
                                         "canonical": canonical_id, "folded": folded_id, "pairs": pairs})
        super()._fold(canonical_id, folded_id, tick, subtype=subtype)


def classify_folds(piece_folds: Sequence[Mapping[str, Any]], table: Mapping[tuple[str, str, str], str]
                   ) -> tuple[list[dict[str, Any]], int]:
    """One row per (fold, scope present) with the closest relation among that scope's pairs and the sorted types of
    their labels; also the number of pairs missing from the frame pair table (a mechanism check: must be 0)."""

    rows, missing = [], 0
    for fold in piece_folds:
        by_scope: dict[str, set[str]] = {}
        pairs_by_scope: dict[str, int] = {}
        types_by_scope: dict[str, set[str]] = {}
        for key_a, key_b, label in fold["pairs"]:
            digest, fragment_a = key_a.split("|", 1)
            a, b = sorted((fragment_a, key_b.split("|", 1)[1]))
            relation = table.get((digest, a, b))
            if relation is None:
                missing += 1
                continue
            scope = scope_of(label)
            by_scope.setdefault(scope, set()).add(relation)
            pairs_by_scope[scope] = pairs_by_scope.get(scope, 0) + 1
            types_by_scope.setdefault(scope, set()).add(type_of(label))
        for scope, relations in sorted(by_scope.items()):
            rows.append({"tick": fold["tick"], "kind": fold["kind"], "scope": scope, "pairs": pairs_by_scope[scope],
                         "relation": next(r for r in RELATIONS if r in relations),
                         "types": sorted(types_by_scope[scope])})
    return rows, missing


def floor_holdings(ledger: errors.IdentityLedger) -> dict[str, dict[str, Any]]:
    """Per ``room|N`` label at the end of the run: evidence held, holders, carriers, share of the largest holder."""

    held: dict[str, list[int]] = {}
    carriers: dict[str, int] = {}
    for entity_id, record in ledger.records.items():
        for label, count in record.counts.items():
            if label is not None and scope_of(label) == "floor":
                held.setdefault(label, []).append(int(count))
        major = ledger.majority_of(entity_id)
        if major is not None and scope_of(major) == "floor":
            carriers[major] = carriers.get(major, 0) + 1
    return {label: {"evidence": sum(counts), "holders": len(counts), "carriers": carriers.get(label, 0),
                    "largest_holder": max(counts), "largest_holder_share": max(counts) / sum(counts)}
            for label, counts in sorted(held.items())}


def _normal(value: Any) -> Any:
    return json.loads(json.dumps(value))


def replay_run(history: Mapping[str, Any], *, groups: Sequence[Mapping[str, Any]],
               table: Mapping[tuple[str, str, str], str], released_analysis: Mapping[str, Any] | None = None
               ) -> dict[str, Any]:
    """One run's history log through P2-02's ledger (oracle edits after each tick's folds, as ``analyse_run`` does),
    with the group outcomes taken before each tick, the folds of pieces, the floor at the end and the checks:
    every fold pair is in the frame pair table; the object-scope piece folds equal P2-02's ``part_whole_double_folds``
    counter; with ``released_analysis`` (the released ``p2_job.json`` analysis), the replayed conflation and
    fragmentation reports equal the released ones."""

    ledger = PieceLedger(history["labels"])
    recall = {int(t): v for t, v in (history.get("recall_births") or {}).items()}
    edits = {int(t): v for t, v in (history.get("oracle_edits_by_tick") or {}).items()}
    by_tick: dict[int, list[Mapping[str, Any]]] = {}
    for group in groups:
        by_tick.setdefault(int(group["tick"]), []).append(group)
    outcomes = []
    seen = set()
    for record in sorted(history["transaction_log"], key=lambda r: int(r["tick"])):
        tick = int(record["tick"])
        seen.add(tick)
        for group in by_tick.get(tick, ()):
            _require(str(group["frame_digest"]) == str(record["frame_digest"]), f"frame_digest_differs_at_tick:{tick}")
            outcomes.append(group_outcome(group, record["operations"], ledger))
        ledger.apply_log_record(record, recall=recall.get(tick))
        for edit in edits.get(tick, ()):
            if edit["kind"] == "split":
                ledger.apply_split(tick, str(edit["closed"]), edit["successors"])
            elif edit["kind"] == "merge":
                ledger.apply_merge(tick, str(edit["canonical"]), [str(s) for s in edit["sources"]])
            else:
                raise P2PiecesError(f"oracle_edit_kind_unknown:{edit['kind']}")
        ledger.close_tick(tick)
    _require(set(by_tick) <= seen, "group_tick_not_in_log")
    folds, missing = classify_folds(ledger.piece_folds, table)
    conflation = ledger.conflation_report()
    object_folds = sum(1 for fold in ledger.piece_folds if any(scope_of(label) == "object" for _, _, label in fold["pairs"]))
    checks: dict[str, Any] = {
        "fold_pairs_missing_from_table": missing, "object_piece_folds": object_folds,
        "part_whole_double_folds": int(conflation["part_whole_double_folds"]),
        "object_folds_match_p2_02_counter": object_folds == int(conflation["part_whole_double_folds"])}
    if released_analysis is not None:
        mine = {"conflation": _normal(conflation), "fragmentation": _normal(ledger.fragmentation_report(history["totals"]))}
        checks["analysis_differing"] = sorted(name for name in mine if mine[name] != _normal(released_analysis[name]))
        checks["analysis_reproduced"] = not checks["analysis_differing"]
    return {"outcomes": outcomes, "folds": folds, "floor": floor_holdings(ledger), "checks": checks}


def run_checks_passed(checks: Mapping[str, Any]) -> bool:
    return (checks["fold_pairs_missing_from_table"] == 0 and bool(checks["object_folds_match_p2_02_counter"])
            and bool(checks.get("analysis_reproduced", True)))


# --------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------

def count_by(rows: Iterable[Mapping[str, Any]], *fields: str) -> dict[str, int]:
    """Rows counted by the joined values of ``fields`` (``object:nested``)."""

    out: dict[str, int] = {}
    for row in rows:
        name = ":".join(str(row[f]) for f in fields)
        out[name] = out.get(name, 0) + 1
    return dict(sorted(out.items()))


def summarise_frames(groups: Sequence[Mapping[str, Any]], floor_pieces_per_frame: Sequence[int],
                     fragments: Mapping[str, int]) -> dict[str, Any]:
    """The front end's pieces over one episode (the same in every variant)."""

    pairs = [{**p, "scope": g["scope"]} for g in groups for p in g["pairs"]]
    nested = [{"scope": p["scope"], "bin": ratio_bin(p["size_ratio"])} for p in pairs if p["relation"] == "nested"]
    sizes = [{"scope": g["scope"], "size": str(len(g["pieces"])) if len(g["pieces"]) < 4 else "4+"} for g in groups]
    keeper = [{"scope": g["scope"], "relation": g["relation"], "same": g["keeper"] == g["largest"]} for g in groups]
    with_floor = [int(n) for n in floor_pieces_per_frame if n > 0]
    typed = [{**g, "type": type_of(str(g["label"]))} for g in groups]
    return {
        "fragments": dict(sorted(fragments.items())),
        "groups": len(groups), "groups_by_scope_relation": count_by(groups, "scope", "relation"),
        "groups_by_scope_size": count_by(sizes, "scope", "size"),
        "pieces_in_groups_by_scope": {s: sum(len(g["pieces"]) for g in groups if g["scope"] == s) for s in SCOPES},
        "groups_by_scope_type_relation": count_by(typed, "scope", "type", "relation"),
        "pieces_in_groups_by_scope_type": count_by([g for g in typed for _ in g["pieces"]], "scope", "type"),
        "pairs_by_scope_relation": count_by(pairs, "scope", "relation"),
        "nested_pairs_by_scope_size_ratio": count_by(nested, "scope", "bin"),
        "keeper_is_largest_by_scope_relation": count_by(keeper, "scope", "relation", "same"),
        "floor": {"frames": len(floor_pieces_per_frame), "frames_with_floor": len(with_floor),
                  "fragments": int(sum(with_floor)),
                  "pieces_per_floor_frame": count_by([{"bin": floor_bin(n)} for n in with_floor], "bin")},
    }


def summarise_run(run: Mapping[str, Any]) -> dict[str, Any]:
    """One run's outcomes, folds and floor, as counts."""

    outcomes = run["outcomes"]
    pieces = [{"scope": o["scope"], "relation": o["relation"], "outcome": v} for o in outcomes for v in o["outcomes"].values()]
    one = [o for o in outcomes if o["group_outcome"] == "one_to_carrier"]
    several = [o for o in outcomes if o["group_outcome"] == "several_to_carriers"]
    floor = list(run["floor"].values())
    typed_folds = [{**row, "type": name} for row in run["folds"] for name in row["types"]]
    return {
        "piece_outcomes": count_by(pieces, "scope", "relation", "outcome"),
        "group_outcomes": count_by(outcomes, "scope", "relation", "group_outcome"),
        "winner_is_keeper": count_by(one, "scope", "relation", "winner_is_keeper"),
        "winner_is_largest": count_by(one, "scope", "relation", "winner_is_largest"),
        "several_keeper_among_winners": count_by(several, "scope", "relation", "keeper_among_winners"),
        "folds": count_by(run["folds"], "kind", "scope", "relation"),
        "group_outcomes_by_scope_type": count_by(outcomes, "scope", "type", "group_outcome"),
        "folds_by_kind_scope_type": count_by(typed_folds, "kind", "scope", "type"),
        "floor_end": {"rooms": len(floor), "holders": sum(r["holders"] for r in floor),
                      "carriers": sum(r["carriers"] for r in floor),
                      "rooms_with_several_holders": sum(1 for r in floor if r["holders"] >= 2),
                      "evidence": sum(r["evidence"] for r in floor),
                      "evidence_in_largest_holders": sum(r["largest_holder"] for r in floor)},
        "checks": dict(run["checks"]),
    }


def add_counts(total: dict[str, Any], part: Mapping[str, Any]) -> dict[str, Any]:
    """Sums count summaries key by key (nested dicts of ints); booleans, None, floats and lists are not summed."""

    for name, value in part.items():
        if isinstance(value, bool) or not isinstance(value, (int, dict)):
            continue
        if isinstance(value, int):
            total[name] = total.get(name, 0) + value
        else:
            total[name] = add_counts(total.get(name, {}), value)
    return total


__all__ = [
    "FOLD_KINDS", "GROUP_OUTCOMES", "NESTED_MIN_CONTAINMENT", "OUTCOMES", "P2PiecesError", "PieceLedger", "RELATIONS",
    "SCHEMA_VERSION", "SCOPES", "add_counts", "classify_folds", "count_by", "floor_bin", "floor_holdings",
    "frame_groups", "group_outcome", "pair_relation", "pair_table", "ratio_bin", "replay_run", "run_checks_passed",
    "scope_of", "summarise_frames", "summarise_run", "type_of",
]
