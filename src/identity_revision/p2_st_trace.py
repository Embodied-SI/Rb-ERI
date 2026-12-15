"""ST: stage trace of SAM 2.1 object-frames, as a pure core (exploratory; user release of 2026-12-16).

Proposal: ``docs/reviews/2026-12-16_p2_sam2_rescue_proposal.md`` Section 4, option ST.  Exploratory and read-only: the
code was not reviewed before it ran (the user chose that form), so its counts support no claim of the paper; they
choose which option is proposed next.  P2-dev, SAM 2.1 front end, seed 7, the frozen memory of the P2-03b ``p2-02i``
observe jobs.  Nothing here reads a file; ``ops/p2/p2_st_job.py`` feeds it.

An object-frame is a private instance X with at least ``MIN_VISIBLE_PX`` pixels in the private instance image of one
frame.  Its scope is ``p2_02f_pieces.scope_of``: ``object`` (in scope), ``floor`` (``room|N``) or ``structural``
(wall, door, window, ceiling, objects spawned after the reload).  A mask's label is the history log's label (the
frozen dominance rule at 0.5 share); the masks of X are the admitted masks of the frame with label X.

Mask stage, one class per object-frame:

- ``own``: one mask of X covering at least ``OWN_MIN_COVERAGE`` of X's visible pixels;
- ``partial``: one mask of X covering less;
- ``pieces``: two or more masks of X.  Kind, the first that any pair of them has: ``near_duplicate`` (containment at
  least 0.9 and pixel ratio at least ``NEAR_DUPLICATE_MIN_RATIO``), ``part_in_whole`` (containment at least 0.9, ratio
  below it), ``overlapping``, ``touching``, ``apart`` (``p2_03b_candidates.pair_relation``);
- ``absorbed``: no mask of X, and one admitted mask holds at least ``ABSORBED_MIN_SHARE`` of X's visible pixels; the
  absorber is that mask's label, by scope (``object``, ``floor``, ``structural``) or ``unlabelled``;
- ``none``: neither.  The cache keeps no mask under 196 px, so masks of X below the floor cannot be told from no mask.

``has_whole`` is true when a mask of X covers at least ``WHOLE_MIN_COVERAGE`` of X's visible pixels.

Assignment stage, one outcome per mask, against the ledger before the tick: ``bind_primary`` (BIND or REACTIVATE into
the carrier of the mask's label that holds most of its evidence; ties by record ID), ``bind_second`` (into another
carrier of the label), ``bind_other`` (into a record of another strict majority), ``bind_no_majority``,
``birth_with_carrier``, ``birth_first`` (no carrier before the tick) and ``uncommitted``.  A carrier is a record whose
strict-majority label is the instance (``p2_02_errors.IdentityLedger``), in any state.

Record stage, one class per object-frame, read before and after the tick: ``one`` or ``several`` carriers that are not
retracted; ``none_retracted`` (carriers exist, all retracted); ``none_drift`` and ``none_fold`` (X had a carrier and
its last one lost the strict majority through added evidence, or through a deduplication fold); ``none_never_held``
(X never had a carrier, but some record holds evidence of X); ``none_never_unseen`` (no evidence of X is committed).

Same-frame mask pairs for the rule ledger: every pair that is not ``apart`` (``p2_03b_candidates.frame_relations``),
smaller mask first, with containment, IoU, pixel ratio, the cosine of the two projected descriptors and its class:
``same_object``, ``same_floor``, ``same_structural`` (one label), ``object_object``, ``object_structure``,
``structure_structure`` (two labels) or ``unlabelled`` (a mask without a label).  ``only_small`` says that the smaller
mask is the only mask of its label in the frame: a rule that drops it takes that instance's mask away.

Base level (a second reading, ``level`` ``base`` of the job).  The private map gives every drawer and door of a piece
of furniture its own instance (``Dresser|4|1___2`` beside ``Dresser|4|1``).  At the base level those part instances
are merged into their base (``merge_parts``) before anything is counted, and a mask's label is the frozen dominance
rule at 0.5 share over the merged instances.  The ledger then runs on those labels, so the record classes are the
base level's own and are not checked against the released analysis.  The private level is the evaluator's truth; the
base level says how much of a difference is the part granularity of the truth.

Example (one frame, 20 x 20, ``MIN_VISIBLE_PX`` lowered to 20).  A cabinet of 100 px with masks m0 (all of it) and m1
(30 px inside m0); a mug of 40 px with no mask of its own, 30 of its pixels inside a mask m2 labelled ``room|3``.
The cabinet is ``pieces`` of kind ``part_in_whole`` with ``has_whole``; the mug is ``absorbed`` by ``floor``; the
pair (m1, m0) is ``same_object``, nested, ratio 0.3.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from identity_revision import p2_02_errors as errors
from identity_revision import p2_02f_pieces as pieces
from identity_revision import p2_03b_candidates as cands

SCHEMA_VERSION = "p2-st-trace-v1"
MIN_VISIBLE_PX = errors.ADMISSION_FLOOR_PX
OWN_MIN_COVERAGE = 0.5
ABSORBED_MIN_SHARE = 0.5
WHOLE_MIN_COVERAGE = 0.9
NEAR_DUPLICATE_MIN_RATIO = 0.5
NESTED_MIN_CONTAINMENT = cands.NESTED_MIN_CONTAINMENT
MASK_CLASSES = ("own", "pieces", "partial", "absorbed", "none")
PIECE_KINDS = ("near_duplicate", "part_in_whole", "overlapping", "touching", "apart")
ABSORBERS = ("object", "floor", "structural", "unlabelled")
OUTCOMES = ("bind_primary", "bind_second", "bind_other", "bind_no_majority", "birth_with_carrier", "birth_first",
            "uncommitted")
RECORD_CLASSES = ("one", "several", "none_retracted", "none_drift", "none_fold", "none_never_held", "none_never_unseen")
PAIR_CLASSES = ("same_object", "same_floor", "same_structural", "object_object", "object_structure",
                "structure_structure", "unlabelled")
BIND_ATOMS = ("BIND", "REACTIVATE")
LEVELS = ("private", "base")
#: A private key with this mark is a part instance of its base (``p2_04_truth.part_base``).
PART_MARK = "___"


class P2StageError(ValueError):
    pass


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2StageError(code)


# --------------------------------------------------------------------------
# one frame: the mask stage
# --------------------------------------------------------------------------

def key_image(image: Any, label_to_object: Mapping[int, str]) -> tuple[np.ndarray, list[str]]:
    """The private instance image as indices into the sorted object keys it shows (-1: background or no object)."""

    array = np.asarray(image)
    _require(array.ndim == 2, "instance_image_not_2d")
    values, inverse = np.unique(array, return_inverse=True)
    keys = sorted({str(label_to_object[int(v)]) for v in values.tolist() if int(v) in label_to_object})
    index = {key: n for n, key in enumerate(keys)}
    lookup = np.array([index[str(label_to_object[int(v)])] if int(v) in label_to_object else -1 for v in values.tolist()],
                      dtype=np.int32)
    return lookup[np.asarray(inverse).reshape(array.shape)], keys


def base_of(key: str) -> str:
    return str(key).split(PART_MARK, 1)[0]


def merge_parts(kid: np.ndarray, keys: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """The key image with every part instance merged into its base."""

    bases = sorted({base_of(key) for key in keys})
    index = {base: n for n, base in enumerate(bases)}
    lookup = np.array([index[base_of(key)] for key in keys] + [-1], dtype=np.int32)  # kid -1 reads the last entry
    return lookup[kid], bases


def pixels_on_keys(stack: np.ndarray, kid: np.ndarray, count: int) -> np.ndarray:
    """``out[n, k]``: pixels of mask ``n`` on key ``k``."""

    out = np.zeros((stack.shape[0], count), dtype=np.int64)
    for n in range(stack.shape[0]):
        out[n] = np.bincount(kid[stack[n]] + 1, minlength=count + 1)[1:]
    return out


def overlap_shares(on: np.ndarray, sizes: np.ndarray, keys: Sequence[str], n: int) -> dict[str, float]:
    """The S0-04 overlap of mask ``n`` (share of its pixels on each key), as the teacher's label rule reads it."""

    return {keys[k]: float(on[n, k]) / float(sizes[n]) for k in np.flatnonzero(on[n]).tolist()}


def piece_kind(masks: np.ndarray) -> str:
    """The first of ``PIECE_KINDS`` that any pair of the masks has."""

    found = set()
    sizes = masks.reshape(masks.shape[0], -1).sum(axis=1)
    for i in range(masks.shape[0]):
        for j in range(i + 1, masks.shape[0]):
            relation = cands.pair_relation(masks[i], masks[j])
            if relation == "nested":
                ratio = min(int(sizes[i]), int(sizes[j])) / max(int(sizes[i]), int(sizes[j]))
                relation = "near_duplicate" if ratio >= NEAR_DUPLICATE_MIN_RATIO else "part_in_whole"
            found.add(relation)
    return next(kind for kind in PIECE_KINDS if kind in found)


def absorber_of(label: str | None) -> str:
    return "unlabelled" if label is None else pieces.scope_of(label)


def frame_objects(*, masks: Any, fragment_ids: Sequence[str], labels: Mapping[str, str | None], kid: np.ndarray,
                  keys: Sequence[str], on: np.ndarray | None = None, min_visible: int = MIN_VISIBLE_PX
                  ) -> list[dict[str, Any]]:
    """The mask stage of every object-frame of one frame, in key order."""

    stack = np.asarray(masks, dtype=bool)
    _require(stack.shape[0] == len(fragment_ids), "masks_do_not_match_fragments")
    count = len(keys)
    visible = np.bincount(kid[kid >= 0], minlength=count)
    if on is None:
        on = pixels_on_keys(stack, kid, count)
    covered = stack.any(axis=0) if stack.shape[0] else np.zeros(kid.shape, dtype=bool)
    by_label: dict[str, list[int]] = {}
    for n, fragment_id in enumerate(fragment_ids):
        label = labels[str(fragment_id)]
        if label is not None:
            by_label.setdefault(str(label), []).append(n)
    rows = []
    for k, key in enumerate(keys):
        pixels = int(visible[k])
        if pixels < min_visible:
            continue
        own = by_label.get(key, [])
        here = kid == k
        row: dict[str, Any] = {"key": key, "scope": pieces.scope_of(key), "type": pieces.type_of(key),
                               "visible_px": pixels, "masks": [str(fragment_ids[n]) for n in own],
                               "covered_by_any": float(np.logical_and(covered, here).sum()) / pixels,
                               "kind": None, "absorber": None, "absorber_label": None, "absorber_mask": None}
        if own:
            best = max(float(on[n, k]) for n in own) / pixels
            union = best if len(own) == 1 else float(np.logical_and(stack[own].any(axis=0), here).sum()) / pixels
            row.update({"best_coverage": best, "union_coverage": union, "has_whole": best >= WHOLE_MIN_COVERAGE})
            if len(own) == 1:
                row["mask_class"] = "own" if best >= OWN_MIN_COVERAGE else "partial"
            else:
                row.update({"mask_class": "pieces", "kind": piece_kind(stack[own])})
        else:
            holder = int(np.argmax(on[:, k])) if stack.shape[0] else None
            share = 0.0 if holder is None else float(on[holder, k]) / pixels
            row.update({"best_coverage": 0.0, "union_coverage": 0.0, "has_whole": False, "largest_share": share})
            if holder is not None and share >= ABSORBED_MIN_SHARE:
                label = labels[str(fragment_ids[holder])]
                row.update({"mask_class": "absorbed", "absorber": absorber_of(label), "absorber_label": label,
                            "absorber_mask": str(fragment_ids[holder])})
            else:
                row["mask_class"] = "none"
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# one frame: same-frame mask pairs
# --------------------------------------------------------------------------

def pair_class(small: str | None, large: str | None) -> str:
    if small is None or large is None:
        return "unlabelled"
    if small == large:
        return "same_" + pieces.scope_of(small)
    scopes = {pieces.scope_of(small), pieces.scope_of(large)}
    if scopes == {"object"}:
        return "object_object"
    return "object_structure" if "object" in scopes else "structure_structure"


def cosine(a: Any, b: Any) -> float | None:
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    norm = float(np.linalg.norm(x) * np.linalg.norm(y))
    return None if norm == 0.0 else float(np.dot(x, y)) / norm


def frame_pairs(*, frame_digest: str, fragment_ids: Sequence[str], masks: Any, labels: Mapping[str, str | None],
                descriptors: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Every pair of the frame's masks that is not ``apart`` (smaller mask first; ties by fragment ID), and the
    number of same-label pairs of the frame by scope, ``apart`` ones included (the rule ledger's denominator)."""

    stack = np.asarray(masks, dtype=bool)
    ids = [str(f) for f in fragment_ids]
    position = {fragment_id: n for n, fragment_id in enumerate(ids)}
    sizes = stack.reshape(stack.shape[0], -1).sum(axis=1) if stack.shape[0] else np.zeros(0, dtype=np.int64)
    per_label: dict[str, int] = {}
    for fragment_id in ids:
        label = labels[fragment_id]
        if label is not None:
            per_label[str(label)] = per_label.get(str(label), 0) + 1
    same_label = {scope: 0 for scope in pieces.SCOPES}
    for label, n in per_label.items():
        same_label[pieces.scope_of(label)] += n * (n - 1) // 2
    rows = []
    for (_, a, b), relation in sorted(cands.frame_relations(str(frame_digest), ids, stack).items()):
        small, large = sorted((a, b), key=lambda f: (int(sizes[position[f]]), f))
        ns, nl = position[small], position[large]
        inter = int(np.logical_and(stack[ns], stack[nl]).sum())
        ps, pl = int(sizes[ns]), int(sizes[nl])
        ls, ll = labels[small], labels[large]
        rows.append({"small": small, "large": large, "relation": relation, "containment": inter / ps,
                     "iou": inter / (ps + pl - inter), "ratio": ps / pl, "px_small": ps, "px_large": pl,
                     "label_small": ls, "label_large": ll, "class": pair_class(ls, ll),
                     "only_small": ls is not None and per_label[str(ls)] == 1,
                     "only_large": ll is not None and per_label[str(ll)] == 1,
                     "cosine": None if descriptors is None else cosine(descriptors[small], descriptors[large])})
    return {"pairs": rows, "same_label_pairs": same_label}


# --------------------------------------------------------------------------
# the run: assignment and record stages
# --------------------------------------------------------------------------

class StageLedger:
    """P2-02's ledger, unchanged, with the record states and the reason a label lost its last carrier."""

    def __init__(self, labels: Mapping[str, str | None]) -> None:
        self.labels = labels
        self.ledger = errors.IdentityLedger(labels)
        self.retracted: set[str] = set()
        self.committed: set[str] = set()     # labels with committed evidence
        self.ever: set[str] = set()          # labels that had a carrier at the end of some step
        self.had: set[str] = set()           # labels with a carrier at the end of the last step
        self.loss: dict[str, str] = {}       # label -> "drift" or "fold": how it last lost every carrier

    def _note(self, reason: str) -> None:
        current = {label for label, ids in self.ledger.carriers.items() if ids}
        for label in self.had - current:
            self.loss[label] = reason
        self.ever |= current
        self.had = current

    def primary_carrier(self, label: str) -> str | None:
        carriers = self.ledger.carriers_of(label)
        if not carriers:
            return None
        return sorted(carriers, key=lambda c: (-int(self.ledger.records[c].counts.get(label, 0)), c))[0]

    def live_carriers(self, label: str) -> list[str]:
        return [c for c in self.ledger.carriers_of(label) if c not in self.retracted]

    def record_class(self, label: str) -> str:
        carriers = self.ledger.carriers_of(label)
        live = [c for c in carriers if c not in self.retracted]
        if live:
            return "one" if len(live) == 1 else "several"
        if carriers:
            return "none_retracted"
        if label in self.ever:
            return "none_" + self.loss[label]
        return "none_never_held" if label in self.committed else "none_never_unseen"

    def fragment_outcomes(self, frame_digest: str, operations: Sequence[Mapping[str, Any]],
                          fragment_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Per fragment of the frame: atom, target record, the target's strict majority and the outcome, against the
        ledger before the tick (call it before ``apply``)."""

        atoms = {str(op["fragment_id"]): op for op in operations if op.get("fragment_id") is not None}
        out = {}
        for fragment_id in fragment_ids:
            fragment_id = str(fragment_id)
            label = self.labels.get(errors.evidence_key(str(frame_digest), fragment_id))
            op = atoms.get(fragment_id)
            row: dict[str, Any] = {"atom": None, "entity": None, "target_majority": None}
            if op is None:
                row["outcome"] = "uncommitted"
            elif op["atom"] == "BIRTH":
                row.update({"atom": "BIRTH", "entity": str(op["entity_id"])})
                row["outcome"] = "birth_with_carrier" if label is not None and self.ledger.carriers_of(label) else "birth_first"
            elif op["atom"] in BIND_ATOMS:
                entity = str(op["entity_id"])
                major = self.ledger.majority_of(entity)
                row.update({"atom": str(op["atom"]), "entity": entity, "target_majority": major})
                if major is None:
                    row["outcome"] = "bind_no_majority"
                elif label is not None and major == label:
                    row["outcome"] = "bind_primary" if entity == self.primary_carrier(label) else "bind_second"
                else:
                    row["outcome"] = "bind_other"
            else:
                raise P2StageError(f"fragment_atom_unknown:{op['atom']}")
            out[fragment_id] = row
        return out

    def apply(self, record: Mapping[str, Any], *, recall: Mapping[str, Sequence[str]] | None) -> None:
        """One tick of the log: the atoms, then the deduplication folds, with the loss reasons noted after each."""

        tick = int(record["tick"])
        digest = str(record["frame_digest"])
        maintenance = dict(record["post_maintenance"])
        folds = list(maintenance.get("dedup") or ())
        maintenance["dedup"] = []
        self.ledger.apply_log_record({**record, "post_maintenance": maintenance}, recall=recall)
        for op in record["operations"]:
            atom = str(op["atom"])
            if atom == "RETRACT":
                self.retracted.add(str(op["entity_id"]))
            elif atom == "REACTIVATE":
                self.retracted.discard(str(op["entity_id"]))
            if atom in errors.FRAGMENT_ATOMS:
                label = self.labels.get(errors.evidence_key(digest, str(op["fragment_id"])))
                if label is not None:
                    self.committed.add(str(label))
        self._note("drift")
        for fold in folds:
            canonical, folded = str(fold["canonical_entity_id"]), str(fold["folded_entity_id"])
            self.ledger._fold(canonical, folded, tick)  # what apply_log_record does with the tick's folds
            self.retracted.discard(folded)
        self._note("fold")
        self.ledger.close_tick(tick)


def outcome_code(outcomes: Sequence[str]) -> str:
    """The outcomes of an object-frame's masks as one sorted string (``bind_primary+birth_with_carrier``)."""

    return "+".join(sorted(outcomes, key=OUTCOMES.index)) if outcomes else "no_mask"


__all__ = [
    "ABSORBED_MIN_SHARE", "ABSORBERS", "LEVELS", "MASK_CLASSES", "PART_MARK", "base_of", "merge_parts", "MIN_VISIBLE_PX", "NEAR_DUPLICATE_MIN_RATIO", "OUTCOMES",
    "OWN_MIN_COVERAGE", "P2StageError", "PAIR_CLASSES", "PIECE_KINDS", "RECORD_CLASSES", "SCHEMA_VERSION",
    "StageLedger", "WHOLE_MIN_COVERAGE", "absorber_of", "cosine", "frame_objects", "frame_pairs", "key_image",
    "outcome_code", "overlap_shares", "pair_class", "piece_kind", "pixels_on_keys",
]
