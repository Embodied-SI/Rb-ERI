"""P2-03c (constrained repair): what the repair layer keeps between ticks.  Fold entries (design item 2, candidate
family F) and cannot-links with the deduplication filter (design item 1, persistence ``veto``).

Registered in docs/DECISIONS.md, "Ruling on 2026-12-08: P2-03c, constrained repair after B1".  Planned: reviewed by
the user before any run (D-059).

``FoldLines`` and ``Links`` are public: they read the transaction log and the executed repair edits, and no label.
They follow a run under the ``archived`` closure of amendment R1 (a split-closed record leaves the memory), so every
live record owns its evidence and no key is shared.

- A *fold* is one record taken into another: by the shared deduplication (``post_maintenance.dedup`` of a log
  record) or by an executed MERGE (implementer's reading 2 of the ruling).
- A *fold entry* of a record is the set of evidence keys a folded record brought.  The folded record's own entries
  move to the survivor with it.  At a SPLIT each entry is cut to the keys each successor received; an entry that
  covers a whole successor or none of it is dropped.
- Entries of one record are nested or disjoint (each fold brings a whole record, and a cut keeps that), so every
  key has a smallest entry that holds it.  ``groups`` is the k-way partition by that smallest entry; keys in no
  entry form one group.

Example.  Ticks 1 to 3: record a binds a1, a2; record b binds b1; record c binds c1.  Tick 4: the deduplication
folds c into b, then b into a.  Now a owns {a1, a2, b1, c1} with entries [{c1}, {b1, c1}] and groups
[{a1, a2}, {c1}, {b1}].  A SPLIT of a into s1 = {a1, a2, b1} and s2 = {c1} leaves s1 the entry {b1} (cut from
{b1, c1}) and s2 none ({c1} covers it whole).

Cannot-links (``Links``).  A link is an unordered pair of live records.

- An executed SPLIT links every two of its successors, and each successor inherits the links of the closed record.
- A fold (deduplication or executed MERGE) passes the folded record's links to the survivor.  A link between the
  two folded records is removed: by an executed MERGE as the ruling states; by the deduplication only through a
  chain within one deduplication tick (below).
- ``install_dedup_veto`` wraps ``lean_memory._dedup_pair_candidates`` at run time, as
  ``p2_02_observer.install_instance_capture`` wraps its function.  The wrapper drops the index pairs whose two
  records carry a link and returns the frozen list itself when no link exists.  No file of the frozen worktree
  changes.  It counts the dropped pairs and how many of them pass the three scalar tests of the frozen rule
  (cosine, centroid distance, box IoU), computed with the frozen module's own functions.
- Chain within one tick (implementer's reading; counted as ``removed_by_dedup``).  The filter acts on the pair list
  before any fold of the tick.  With a and b linked and c older than both, the pairs (a, c) and (b, c) can fold a
  into c and then b into c, which joins a and b.  The ruling filters the pair list and states no rule for this
  case, so it is left to the frozen deduplication and the link is removed.

Example (links).  Tick 20: record r is split into s1 and s2: link {s1, s2}.  Tick 30: the deduplication's pair
list holds (s1, s2) and (s2, b); the filter drops the first, and s2 folds into the older record b: link {s1, b}.
Tick 30, repair: an executed MERGE of s1 into b removes the link.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Any, Iterable, Mapping, Sequence

from identity_revision import p2_02_errors as errors

SCHEMA_VERSION = "p2-03c-constraints-v1"
PERSISTENCE = "veto"


class P2ConstraintsError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2ConstraintsError(code)


def _distinct(entries: Iterable[frozenset[str]]) -> list[frozenset[str]]:
    seen: set[frozenset[str]] = set()
    out = []
    for entry in entries:
        if entry not in seen:
            seen.add(entry)
            out.append(entry)
    return out


class FoldLines:
    """Per live record: the evidence keys it owns and the fold entries inside them (module docstring)."""

    def __init__(self) -> None:
        self.keys: dict[str, set[str]] = {}
        self.entries: dict[str, list[frozenset[str]]] = {}   # oldest fold first; each a proper, non-empty subset
        self.owner: dict[str, str] = {}                      # evidence key -> the live record that owns it
        self.last_tick = 0
        self.folds = 0

    # -- the run -----------------------------------------------------------------

    def apply_log_record(self, record: Mapping[str, Any]) -> None:
        """One tick of ``memory["transaction_log"]``: the fragment atoms in order, then the deduplication folds."""

        tick = int(record["tick"])
        _require(tick > self.last_tick, "log_tick_not_increasing")
        digest = str(record["frame_digest"])
        for op in record["operations"]:
            if op["atom"] not in errors.FRAGMENT_ATOMS:
                continue
            entity_id = str(op["entity_id"])
            key = errors.evidence_key(digest, str(op["fragment_id"]))
            _require(key not in self.owner, f"evidence_held_twice:{key}")
            if op["atom"] == "BIRTH":
                _require(entity_id not in self.keys, f"record_id_reused:{entity_id}")
                self.keys[entity_id] = set()
            _require(entity_id in self.keys, f"bind_to_unknown_record:{entity_id}")
            self.keys[entity_id].add(key)
            self.owner[key] = entity_id
        for fold in record["post_maintenance"]["dedup"]:
            self.fold(str(fold["canonical_entity_id"]), str(fold["folded_entity_id"]))
        self.last_tick = tick

    def fold(self, canonical_id: str, folded_id: str) -> None:
        _require(canonical_id in self.keys and folded_id in self.keys and canonical_id != folded_id,
                 f"fold_of_unknown_record:{canonical_id}:{folded_id}")
        brought = self.keys.pop(folded_id)
        inherited = self.entries.pop(folded_id, [])
        self.keys[canonical_id] |= brought
        for key in brought:
            self.owner[key] = canonical_id
        self.entries[canonical_id] = _distinct([*self.entries.get(canonical_id, []), *inherited, frozenset(brought)])
        self.folds += 1

    def apply_edits(self, tick: int, edits: Sequence[Mapping[str, Any]]) -> None:
        """The executed edits of one repair tick, in order (``Observer.edits_by_tick[tick]``)."""

        _require(int(tick) == self.last_tick, "edits_not_of_the_current_tick")
        for edit in edits:
            if edit["kind"] == "split":
                closed = str(edit["closed"])
                _require(closed in self.keys, f"split_of_unknown_record:{closed}")
                held = self.keys.pop(closed)
                entries = self.entries.pop(closed, [])
                given = [str(key) for keys in edit["successors"].values() for key in keys]
                _require(len(given) == len(set(given)) and set(given) == held, f"split_not_an_exact_partition:{closed}")
                for new_id in sorted(edit["successors"]):
                    part = {str(key) for key in edit["successors"][new_id]}
                    _require(str(new_id) not in self.keys and len(part) > 0, f"split_successor_invalid:{new_id}")
                    self.keys[str(new_id)] = part
                    for key in part:
                        self.owner[key] = str(new_id)
                    cut = _distinct(entry & part for entry in entries if 0 < len(entry & part) < len(part))
                    if cut:
                        self.entries[str(new_id)] = cut
            elif edit["kind"] == "merge":
                for source in edit["sources"]:
                    self.fold(str(edit["canonical"]), str(source))
            else:
                raise P2ConstraintsError(f"edit_kind_unknown:{edit['kind']}")

    # -- queries -----------------------------------------------------------------

    def lines(self, entity_id: str) -> list[frozenset[str]]:
        """The record's fold entries, oldest first, one per distinct two-part partition (an entry and its complement
        state the same partition; the older is kept)."""

        held = frozenset(self.keys[entity_id])
        seen: set[frozenset[frozenset[str]]] = set()
        out = []
        for entry in self.entries.get(entity_id, []):
            partition = frozenset((entry, held - entry))
            if partition not in seen:
                seen.add(partition)
                out.append(entry)
        return out

    def groups(self, entity_id: str) -> list[frozenset[str]]:
        """The k-way partition of the record's keys by the smallest entry that holds each key (keys in no entry: one
        group, first).  One group when the record has no entry."""

        entries = sorted(self.entries.get(entity_id, []), key=lambda entry: (len(entry), sorted(entry)))
        rest = set(self.keys[entity_id])
        out = []
        for entry in entries:  # smallest first: a key is taken by the smallest entry that holds it
            taken = entry & rest
            if taken:
                out.append(frozenset(taken))
                rest -= taken
        return ([frozenset(rest)] if rest else []) + out


# --------------------------------------------------------------------------
# cannot-links and the deduplication filter
# --------------------------------------------------------------------------

class Links:
    """The cannot-links of one run (module docstring).  ``counts``: links written, inherited and removed."""

    def __init__(self) -> None:
        self.pairs: set[frozenset[str]] = set()
        self.counts: Counter = Counter()

    def linked(self, a: str, b: str) -> bool:
        return frozenset((str(a), str(b))) in self.pairs

    def partners(self, entity_id: str) -> list[str]:
        return sorted(other for pair in self.pairs if entity_id in pair for other in pair if other != entity_id)

    def _take(self, entity_id: str) -> list[str]:
        found = self.partners(entity_id)
        self.pairs -= {frozenset((entity_id, other)) for other in found}
        return found

    def split(self, closed: str, successors: Sequence[str]) -> None:
        new = sorted(str(s) for s in successors)
        _require(len(new) >= 2 and len(set(new)) == len(new) and str(closed) not in new, f"split_successors_invalid:{closed}")
        for partner in self._take(str(closed)):
            for successor in new:
                self.pairs.add(frozenset((successor, partner)))
                self.counts["inherited"] += 1
        for a, b in combinations(new, 2):
            self.pairs.add(frozenset((a, b)))
            self.counts["written"] += 1

    def fold(self, canonical_id: str, folded_id: str, *, by: str) -> None:
        """``folded_id`` is taken into ``canonical_id`` by the deduplication (``by="dedup"``) or a MERGE."""

        canonical_id, folded_id = str(canonical_id), str(folded_id)
        _require(by in ("dedup", "merge") and canonical_id != folded_id, f"fold_invalid:{canonical_id}:{folded_id}")
        pair = frozenset((canonical_id, folded_id))
        if pair in self.pairs:
            self.pairs.discard(pair)
            self.counts[f"removed_by_{by}"] += 1
        for partner in self._take(folded_id):
            self.pairs.add(frozenset((canonical_id, partner)))

    def apply_log_record(self, record: Mapping[str, Any]) -> None:
        """The deduplication folds of one tick of ``memory["transaction_log"]``, in order."""

        for fold in record["post_maintenance"]["dedup"]:
            self.fold(str(fold["canonical_entity_id"]), str(fold["folded_entity_id"]), by="dedup")

    def apply_edits(self, edits: Sequence[Mapping[str, Any]]) -> None:
        """The executed edits of one repair pass, in order."""

        for edit in edits:
            if edit["kind"] == "split":
                self.split(str(edit["closed"]), list(edit["successors"]))
            elif edit["kind"] == "merge":
                for source in edit["sources"]:
                    self.fold(str(edit["canonical"]), str(source), by="merge")
            else:
                raise P2ConstraintsError(f"edit_kind_unknown:{edit['kind']}")

    def require_live(self, live: Iterable[str]) -> None:
        """Every linked record is a memory entity (a closed or folded record must have passed its links on)."""

        known = {str(entity_id) for entity_id in live}
        stray = sorted(other for pair in self.pairs for other in pair if other not in known)
        _require(not stray, f"link_of_a_record_not_in_memory:{stray[:1]}")


def install_dedup_veto(memory_module: Any) -> dict[str, Any]:
    """Wrap ``memory_module._dedup_pair_candidates`` (looked up as a module global by ``_apply_dedup``) with the
    ``veto`` filter and return its slot: ``{"links": None, "counts": Counter()}``.  The run's observer puts its
    ``Links`` into ``slot["links"]``; until then, and while no link exists, the frozen list is returned as it is."""

    current = memory_module._dedup_pair_candidates
    slot = getattr(current, "p2_veto", None)
    if slot is not None:
        return slot
    slot = {"links": None, "counts": Counter()}

    def passes(left: Mapping[str, Any], right: Mapping[str, Any], policy: Mapping[str, Any]) -> bool:
        # the three scalar tests of ``_apply_dedup``, in its order, with the module's own functions
        if memory_module.cosine_similarity(left["descriptor_mean"], right["descriptor_mean"]) < policy["descriptor_cosine_min"]:
            return False
        distance = memory_module.centroid_distance({"centroid_m": left["centroid_m"]}, {"centroid_m": right["centroid_m"]})
        if distance > policy["centroid_distance_max_m"]:
            return False
        return memory_module._aabb_iou(left, right) >= policy["aabb_iou_min"]

    def filtered(entities: Sequence[Mapping[str, Any]], policy: Mapping[str, Any]) -> list[tuple[int, int]]:
        pairs = current(entities, policy)
        links = slot["links"]
        if links is None or not links.pairs:
            return pairs
        ids = [str(entity["entity_id"]) for entity in entities]
        kept = []
        for left, right in pairs:
            if links.linked(ids[left], ids[right]):
                slot["counts"]["vetoed_candidates"] += 1
                slot["counts"]["vetoed_passing"] += int(passes(entities[left], entities[right], policy))
            else:
                kept.append((left, right))
        return kept

    filtered.p2_veto = slot  # type: ignore[attr-defined]
    memory_module._dedup_pair_candidates = filtered
    return slot


__all__ = ["FoldLines", "Links", "P2ConstraintsError", "PERSISTENCE", "SCHEMA_VERSION", "install_dedup_veto"]
