"""P2-03c (constrained repair): the fold entries the repair layer keeps (design item 2, candidate family F).

Registered in docs/DECISIONS.md, "Ruling on 2026-12-08: P2-03c, constrained repair after B1".  Planned: reviewed by
the user before any run (D-059).  The cannot-link of design item 1 and the deduplication filter are delivery 2.

``FoldLines`` is public: it reads the transaction log and the executed repair edits, and no label.  It follows a
run under the ``archived`` closure of amendment R1 (a split-closed record leaves the memory), so every live record
owns its evidence and no key is shared.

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
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from identity_revision import p2_02_errors as errors

SCHEMA_VERSION = "p2-03c-constraints-v1"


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


__all__ = ["FoldLines", "P2ConstraintsError", "SCHEMA_VERSION"]
