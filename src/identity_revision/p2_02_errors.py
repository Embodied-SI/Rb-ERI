"""P2-02 (D-225-P items 4, 5 and 7): identity errors and the P2 diagnostic metrics, as a pure core.

The frozen memory keeps its whole history in ``transaction_log``: per tick the committed atoms (BIRTH, BIND and
REACTIVATE with their fragment and entity) and the deduplication folds.  ``IdentityLedger`` replays that log, plus the
oracle's SPLIT and MERGE edits (which happen outside the executor), against the fragment labels.  For each record it
keeps which instances its evidence covers.  Everything below is computed from the ledger, and nothing reads a file.

Labels (item 4).  A fragment's label is ``lean_teacher.fragment_dominance`` at the frozen 0.5 share.  On the instance
front end that is the fragment's own instance (purity 1).  On SAM 2.1 it is the dominant instance, or None
(``identity_ambiguous`` or mostly background).  In scope means not structural (wall, room, door, window, ceiling) and
not spawned after the reload: the node-scope exclusions of rulings 56 and 69.  Structural and unlabelled evidence is
counted apart.  As in ``lean_teacher.entity_identity``, every non-None label votes in a record's strict majority.

A record is a memory entity after following the deduplication folds: folded entities live on inside their canonical.
An oracle SPLIT closes a record and gives its evidence to one successor per instance.  The closed entity stays in the
memory (retracted, evidence kept, D-021 rule 1).  If the frozen runner later binds or reactivates it, the ledger
reopens it as a new lineage that holds only the evidence added after the split.  The evidence the successors received
is the record's ``shadow``, which ``check_against`` adds back when it compares the ledger with the memory.

Errors (item 5), on the records:

- conflated record: its evidence covers two or more in-scope instances.  An event is a transaction that brings an
  in-scope instance new to a record that already covers another one.
  - C2: a BIND or REACTIVATE.
  - C1: a fold of two records that hold fragments of one frame with different instances (a same-frame double).
  - C3: a fold of two records whose plurality in-scope instances differ.
  - OM: an oracle MERGE (bookkeeping).
  - A fold of a pure record into a record of the same plurality is not an event, since the foreign evidence was
    already counted when it entered.  On SAM 2.1, two same-frame fragments of the same dominant instance make a
    part-and-whole double, which is counted apart.
  - A record's subtype is that of its earliest event (events are inherited through folds).
  - Reported: records, entity-frames (live conflated records summed over ticks) and minority evidence (in-scope
    evidence not of the record's plurality instance), each by subtype.
- fragmented instance: its committed fragments lie in two or more records.
  - The primary record holds the instance's earliest evidence.
  - Each extra record is classified by the earliest BIRTH of the instance in its lineage.  A carrier is a record whose
    strict-majority instance is the object, in any state.
  - F1: a carrier was in memory but not in the fragment's recall set (``recall_miss``).
  - F2: a carrier was recalled and BIRTH won.
  - F3: no carrier was in memory, so the BIRTH was not itself an error, and the deduplication did not fold the two
    lineages.  ``f3_instance_held_without_majority`` counts the F3 births whose instance was then held only by records
    of another majority.
  - revived: the lineage reopened from a split-closed record.
  - via_conflation: the record holds the instance without any of these.
- identity-continuity failures (the ruling 102-0 events): see ``attribute_continuity``.

Metrics (item 7):

- IDF1, by optimal one-to-one record-instance matching: IDF1 = 2 IDTP / (committed + all), which equals IDP = IDR when
  every in-scope fragment is committed.
- B-cubed precision and recall; an uncommitted fragment is its own singleton cluster.
- History continuity HC@10 and HC@end.

Example (instance front end).
- Tick 1: BIRTH e1 <- mug.
- Tick 2: BIND e1 <- bowl, a C2 event, so e1 is conflated.
- Tick 3: BIRTH e2 <- mug.  e1 is not a carrier, because one mug against one bowl is not a strict majority; hence F3.
- Result: e1 {mug: 1, bowl: 1} and e2 {mug: 1}.  The mug is fragmented (primary e1, extra e2: F3).  Entity-frames is 2
  (ticks 2 and 3).
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from vsmt import lean_teacher as lt

SCHEMA_VERSION = "p2-02-errors-v1"
DOMINANCE_MIN_SHARE = 0.5
HC_DELAY_FRAMES = 10
ADMISSION_FLOOR_PX = 196
BIRTH_COLUMN_PREFIX = "birth:"
CONFLATION_SUBTYPES = ("C1", "C2", "C3", "OM", "unattributed")
BIRTH_SUBTYPES = ("F1", "F2", "F3")
FRAGMENTATION_SUBTYPES = ("F1", "F2", "F3", "revived", "via_conflation")
CONTINUITY_CATEGORIES = (
    "kept", "no_prior_carrier_never_visible", "no_prior_carrier_only_small_views", "carrier_conflated",
    "no_prior_carrier_other", "born_new_carrier_recalled", "born_new_carrier_not_recalled", "bound_to_other_object",
    "not_committed",
)
FRAGMENT_ATOMS = ("BIND", "REACTIVATE", "BIRTH")


class P2ErrorsError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2ErrorsError(code)


# --------------------------------------------------------------------------
# labels and scope
# --------------------------------------------------------------------------

def in_scope_instance(key: str | None) -> bool:
    return key is not None and lt.structural_type_of(key) not in lt.STRUCTURAL_TYPES_EXCLUDED \
        and not lt.is_spawned_after_reload(key)


def evidence_key(frame_digest: str, fragment_id: str) -> str:
    """The evaluator's evidence key ``<frame digest>|<fragment id>``."""

    return f"{frame_digest}|{fragment_id}"


def fragment_label(overlap: Mapping[str, float]) -> dict[str, Any]:
    """Item 4: the frozen dominance rule at 0.5 (``key`` None when ambiguous or mostly background); ``dominant`` is the
    largest instance share whatever its size (the SAM 2.1 oracle sends an ambiguous fragment there, item 6)."""

    result = lt.fragment_dominance(dict(overlap), dominance_min_share=DOMINANCE_MIN_SHARE)
    instances = {k: float(v) for k, v in overlap.items() if k is not None and float(v) > 0.0}
    dominant = sorted(instances.items(), key=lambda item: (-item[1], item[0]))[0][0] if instances else None
    return {"key": result["key"], "status": result["status"], "dominant": dominant}


def strict_majority(counts: Mapping[str, int]) -> str | None:
    """``lean_teacher.entity_identity``'s rule on label counts: the top key if it holds more than half."""

    total = sum(int(v) for v in counts.values())
    if total == 0:
        return None
    key, best = sorted(counts.items(), key=lambda item: (-int(item[1]), item[0]))[0]
    return key if best / total > 0.5 else None


def plurality(counts: Mapping[str, int]) -> str | None:
    if not counts:
        return None
    return sorted(counts.items(), key=lambda item: (-int(item[1]), item[0]))[0][0]


def _in_scope_counts(counts: Mapping[str, int]) -> dict[str, int]:
    return {k: int(v) for k, v in counts.items() if in_scope_instance(k)}


# --------------------------------------------------------------------------
# the ledger
# --------------------------------------------------------------------------

class _Record:
    __slots__ = ("entity_id", "keys", "shadow", "counts", "frames", "events", "births")

    def __init__(self, entity_id: str) -> None:
        self.entity_id = entity_id
        self.keys: set[str] = set()
        self.shadow: set[str] = set()                   # evidence the memory entity holds but split successors own
        self.counts: dict[str, int] = {}                # non-None label -> fragments (structural ones included)
        self.frames: dict[str, list[str | None]] = {}   # frame digest -> labels of this record's fragments there
        self.events: list[tuple[int, str]] = []         # (tick, subtype) of conflation events of the lineage
        self.births: list[dict[str, Any]] = []          # {"tick", "instance", "subtype"} of in-scope openings

    def in_scope(self) -> set[str]:
        return {key for key in self.counts if in_scope_instance(key)}


class IdentityLedger:
    """Replays committed atoms, folds and oracle edits; answers who holds what at the end of every tick."""

    def __init__(self, labels: Mapping[str, str | None], *, open_loop: bool = False) -> None:
        self.labels = labels
        self.open_loop = open_loop                      # OL: the frozen log may name records the oracle closed or merged
        self.alias: dict[str, str] = {}                 # folded record -> the record it was folded into
        self.records: dict[str, _Record] = {}
        self.closed: dict[str, set[str]] = {}           # split-closed entity -> its shadow (all evidence it holds)
        self.ever: set[str] = set()
        self.owner_of: dict[str, str] = {}
        self.key_tick: dict[str, int] = {}
        self.carriers: dict[str, set[str]] = {}
        self.majority: dict[str, str | None] = {}
        self.conflated: set[str] = set()
        self.split_events: list[dict[str, Any]] = []
        self.split_of: dict[str, str] = {}
        self.revivals = 0
        self.event_counts = {name: 0 for name in CONFLATION_SUBTYPES}
        self.same_frame_double_folds = 0
        self.part_whole_double_folds = 0
        self.entity_frames = {name: 0 for name in CONFLATION_SUBTYPES}
        self.ticks_closed = 0
        self.last_tick = 0
        self.births_by_subtype = {name: 0 for name in BIRTH_SUBTYPES}
        self.f3_held_without_majority = 0

    # -- bookkeeping -----------------------------------------------------------

    def _refresh(self, record: _Record) -> None:
        old = self.majority.get(record.entity_id)
        new = strict_majority(record.counts)
        if old is not None and old != new:
            self.carriers.get(old, set()).discard(record.entity_id)
        if new is not None:
            self.carriers.setdefault(new, set()).add(record.entity_id)
        self.majority[record.entity_id] = new
        if len(record.in_scope()) >= 2:
            self.conflated.add(record.entity_id)
        else:
            self.conflated.discard(record.entity_id)

    def _new_record(self, entity_id: str) -> _Record:
        _require(entity_id not in self.ever, f"record_id_reused:{entity_id}")
        self.ever.add(entity_id)
        record = self.records[entity_id] = _Record(entity_id)
        return record

    def _resolve(self, entity_id: str) -> str:
        seen = set()
        while entity_id in self.alias:
            _require(entity_id not in seen, f"alias_cycle:{entity_id}")
            seen.add(entity_id)
            entity_id = self.alias[entity_id]
        return entity_id

    def _revive(self, entity_id: str) -> _Record:
        """A split-closed entity named again by the frozen run reopens as a new lineage (its old evidence stays with
        the successors, as its shadow)."""

        record = self.records[entity_id] = _Record(entity_id)
        record.shadow = self.closed.pop(entity_id)
        self.revivals += 1
        return record

    def _drop(self, entity_id: str) -> _Record:
        record = self.records.pop(entity_id)
        major = self.majority.pop(entity_id, None)
        if major is not None:
            self.carriers.get(major, set()).discard(entity_id)
        self.conflated.discard(entity_id)
        return record

    def _hold(self, record: _Record, key: str) -> None:
        record.keys.add(key)
        self.owner_of[key] = record.entity_id
        label = self.labels.get(key)
        if label is not None:
            record.counts[label] = record.counts.get(label, 0) + 1
        record.frames.setdefault(key.split("|", 1)[0], []).append(label)

    def _absorb(self, canonical: _Record, folded: _Record) -> None:
        for key in sorted(folded.keys):
            canonical.keys.add(key)
            self.owner_of[key] = canonical.entity_id
        # A shadow key that is now the canonical's own evidence leaves the shadow: folding a revived record into its
        # split successor (or the reverse) brings back evidence that successor owns.
        canonical.shadow = (canonical.shadow | folded.shadow) - canonical.keys
        for label, count in folded.counts.items():
            canonical.counts[label] = canonical.counts.get(label, 0) + count
        for digest, labels in folded.frames.items():
            canonical.frames.setdefault(digest, []).extend(labels)
        canonical.events = sorted([*canonical.events, *folded.events])
        canonical.births = sorted([*canonical.births, *folded.births], key=lambda b: (b["tick"], str(b["instance"])))

    # -- queries -----------------------------------------------------------

    def owner(self, key: str) -> str | None:
        return self.owner_of.get(key)

    def majority_of(self, entity_id: str) -> str | None:
        return self.majority.get(entity_id)

    def carriers_of(self, instance: str) -> list[str]:
        return sorted(self.carriers.get(instance, ()))

    def holders_of(self, instance: str) -> list[str]:
        return sorted(rid for rid, record in self.records.items() if record.counts.get(instance, 0) > 0)

    def record_view(self, entity_id: str) -> dict[str, Any]:
        """What the oracle needs of one record: its own evidence keys, label counts and whether it is conflated."""

        record = self.records[entity_id]
        return {"entity_id": entity_id, "keys": sorted(record.keys), "counts": dict(record.counts),
                "in_scope": sorted(record.in_scope()), "conflated": entity_id in self.conflated,
                "first_birth_tick": min((b["tick"] for b in record.births), default=None)}

    def first_event(self, entity_id: str) -> tuple[int, str] | None:
        events = self.records[entity_id].events
        return events[0] if events else None

    # -- the frozen transaction log ------------------------------------------------

    def apply_log_record(self, record: Mapping[str, Any], *, recall: Mapping[str, Sequence[str]] | None) -> dict[str, str]:
        """One tick of ``memory["transaction_log"]``: BIRTHs classified on the pre-tick carriers, atoms applied in
        order, then the deduplication folds.  ``recall`` maps each BIRTH fragment of the tick to its recall set (needed
        only when the BIRTH's instance had a carrier).  Returns fragment -> F subtype of the tick's in-scope BIRTHs."""

        tick = int(record["tick"])
        _require(tick > self.last_tick, "log_tick_not_increasing")
        digest = str(record["frame_digest"])
        operations = list(record["operations"])
        births: dict[str, str] = {}
        held_elsewhere: set[str] = set()
        for op in operations:
            if op["atom"] != "BIRTH":
                continue
            fragment = str(op["fragment_id"])
            label = self.labels.get(evidence_key(digest, fragment))
            if not in_scope_instance(label):
                continue
            carriers = self.carriers_of(label)
            if not carriers:
                births[fragment] = "F3"
                if self.holders_of(label):
                    held_elsewhere.add(fragment)
                continue
            _require(recall is not None and fragment in recall, f"birth_recall_missing:{fragment}")
            births[fragment] = "F2" if any(c in set(recall[fragment]) for c in carriers) else "F1"
        for op in operations:
            atom = op["atom"]
            if atom not in FRAGMENT_ATOMS:
                continue
            entity_id = str(op["entity_id"])
            fragment = str(op["fragment_id"])
            key = evidence_key(digest, fragment)
            _require(key not in self.owner_of, f"evidence_held_twice:{key}")
            label = self.labels.get(key)
            if atom == "BIRTH":
                target = self._new_record(entity_id)
                if fragment in births:
                    target.births.append({"tick": tick, "instance": label, "subtype": births[fragment]})
                    self.births_by_subtype[births[fragment]] += 1
                    self.f3_held_without_majority += int(fragment in held_elsewhere)
            elif (entity_id := self._resolve(entity_id) if self.open_loop else entity_id) in self.closed:
                target = self._revive(entity_id)  # the frozen runner bound a split-closed entity: a new lineage
                if in_scope_instance(label):
                    target.births.append({"tick": tick, "instance": label, "subtype": "revived"})
            else:
                _require(entity_id in self.records, f"bind_to_unknown_record:{entity_id}")
                target = self.records[entity_id]
                if in_scope_instance(label) and target.in_scope() and label not in target.counts:
                    target.events.append((tick, "C2"))
                    self.event_counts["C2"] += 1
            self._hold(target, key)
            self.key_tick[key] = tick
            self._refresh(target)
        for fold in record["post_maintenance"]["dedup"]:
            canonical_id, folded_id = str(fold["canonical_entity_id"]), str(fold["folded_entity_id"])
            if self.open_loop:  # the frozen memory never saw the oracle's edits
                canonical_id, folded_id = self._resolve(canonical_id), self._resolve(folded_id)
                if canonical_id == folded_id:
                    continue
                if folded_id in self.closed:  # a split-closed record holds no evidence of its own here
                    self.closed.pop(folded_id)
                    self.alias[folded_id] = canonical_id
                    continue
                if canonical_id in self.closed:
                    self._revive(canonical_id)
            self._fold(canonical_id, folded_id, tick)
        self.last_tick = tick
        return births

    def _fold(self, canonical_id: str, folded_id: str, tick: int, *, subtype: str | None = None) -> None:
        _require(canonical_id in self.records and folded_id in self.records and canonical_id != folded_id,
                 f"fold_of_unknown_record:{canonical_id}:{folded_id}")
        canonical, folded = self.records[canonical_id], self.records[folded_id]
        left, right = _in_scope_counts(canonical.counts), _in_scope_counts(folded.counts)
        different, same = False, False
        for digest in set(canonical.frames) & set(folded.frames):
            a = [x for x in canonical.frames[digest] if in_scope_instance(x)]
            b = [x for x in folded.frames[digest] if in_scope_instance(x)]
            different |= any(x != y for x in a for y in b)
            same |= any(x == y for x in a for y in b)
        self.same_frame_double_folds += int(different)
        self.part_whole_double_folds += int(same)
        event = bool(left) and bool(right) and len(set(left) | set(right)) >= 2 \
            and (different or plurality(left) != plurality(right))
        self._drop(folded_id)
        self._absorb(canonical, folded)
        self.alias[folded_id] = canonical_id
        if event:
            kind = subtype or ("C1" if different else "C3")
            canonical.events = sorted([*canonical.events, (tick, kind)])
            self.event_counts[kind] += 1
        self._refresh(canonical)

    # -- the oracle (D-225-P item 6) ------------------------------------------------

    def apply_split(self, tick: int, closed_id: str, successors: Mapping[str, Sequence[str]]) -> None:
        """Oracle SPLIT: the record is closed and its own evidence is partitioned exactly once over the successors.

        Each successor inherits the lineage's BIRTHs of its plurality instance (so an F subtype survives the split) and,
        if it is itself still conflated, the lineage's events.
        """

        _require(int(tick) == self.last_tick, "split_tick_not_current")
        _require(closed_id in self.records, f"split_of_unknown_record:{closed_id}")
        closed = self.records[closed_id]
        given = [str(key) for keys in successors.values() for key in keys]
        _require(len(given) == len(set(given)) and set(given) == closed.keys, "split_not_an_exact_partition")
        _require(all(len(keys) > 0 for keys in successors.values()), "split_successor_empty")
        self._drop(closed_id)
        self.closed[closed_id] = set(closed.shadow) | set(closed.keys)
        for new_id in sorted(successors):
            record = self._new_record(str(new_id))
            for key in sorted(str(k) for k in successors[new_id]):
                self._hold(record, key)
            own = plurality(_in_scope_counts(record.counts))
            record.births = [dict(birth) for birth in closed.births if birth["instance"] == own]
            record.events = list(closed.events) if len(record.in_scope()) >= 2 else []
            self.split_of[str(new_id)] = closed_id
            self._refresh(record)
        self.split_events.append({"tick": int(tick), "closed": closed_id, "successors": sorted(str(s) for s in successors)})

    def apply_merge(self, tick: int, canonical_id: str, source_ids: Sequence[str]) -> None:
        """Oracle MERGE: every source folds into the canonical (and becomes its alias), in the given order."""

        _require(int(tick) == self.last_tick, "merge_tick_not_current")
        for source in source_ids:
            self._fold(canonical_id, str(source), int(tick), subtype="OM")

    def close_tick(self, tick: int) -> None:
        """Count the live conflated records of this tick (entity-frames), by their first event's subtype."""

        _require(int(tick) == self.last_tick, "close_tick_out_of_order")
        for entity_id in self.conflated:
            first = self.first_event(entity_id)
            self.entity_frames[first[1] if first else "unattributed"] += 1
        self.ticks_closed += 1

    # -- consistency with the frozen memory ------------------------------------------------

    def check_against(self, memory: Mapping[str, Any]) -> None:
        """Each memory entity is a ledger record (own evidence plus shadow) or a split-closed entity (shadow only)."""

        entities = {str(e["entity_id"]): e for e in memory["entities"]}
        _require(set(entities) == set(self.records) | set(self.closed), "ledger_records_differ_from_memory")
        for entity_id, entity in entities.items():
            keys = {evidence_key(str(item["frame_digest"]), str(item["fragment_id"])) for item in entity["evidence"]}
            if entity_id in self.closed:
                _require(keys == self.closed[entity_id], f"ledger_closed_evidence_differs:{entity_id}")
                continue
            record = self.records[entity_id]
            held = record.keys | record.shadow
            _require(not (record.keys & record.shadow) and keys == held,
                     f"ledger_evidence_differs:{entity_id}:overlap={len(record.keys & record.shadow)}"
                     f":memory_only={len(keys - held)}:ledger_only={len(held - keys)}")

    # -- reports ------------------------------------------------------------

    def contingency(self) -> dict[str, dict[str, int]]:
        """Record -> in-scope instance -> committed fragments (records without in-scope evidence left out)."""

        out = {}
        for entity_id, record in sorted(self.records.items()):
            counts = _in_scope_counts(record.counts)
            if counts:
                out[entity_id] = counts
        return out

    def conflation_report(self) -> dict[str, Any]:
        records = {name: 0 for name in CONFLATION_SUBTYPES}
        minority = {name: 0 for name in CONFLATION_SUBTYPES}
        total_in_scope = conflated_in_scope = structural = unlabelled = 0
        for entity_id, record in self.records.items():
            counts = _in_scope_counts(record.counts)
            total_in_scope += sum(counts.values())
            structural += sum(int(v) for k, v in record.counts.items() if not in_scope_instance(k))
            unlabelled += len(record.keys) - sum(int(v) for v in record.counts.values())
            if len(counts) < 2:
                continue
            first = self.first_event(entity_id)
            subtype = first[1] if first else "unattributed"
            records[subtype] += 1
            minority[subtype] += sum(counts.values()) - counts[plurality(counts)]
            conflated_in_scope += sum(counts.values())
        return {
            "records": sum(records.values()), "records_by_subtype": records,
            "entity_frames": sum(self.entity_frames.values()), "entity_frames_by_subtype": dict(self.entity_frames),
            "minority_evidence": sum(minority.values()), "minority_evidence_by_subtype": minority,
            "in_scope_evidence": total_in_scope, "in_scope_evidence_in_conflated_records": conflated_in_scope,
            "minority_evidence_share": (sum(minority.values()) / total_in_scope) if total_in_scope else None,
            "events_by_subtype": dict(self.event_counts),
            "same_frame_double_folds": self.same_frame_double_folds,
            "part_whole_double_folds": self.part_whole_double_folds,
            "out_of_scope_labelled_evidence": structural, "unlabelled_evidence": unlabelled,
        }

    def fragmentation_report(self, totals: Mapping[str, int]) -> dict[str, Any]:
        """``totals``: in-scope instance -> labelled fragments of the episode (committed or not)."""

        holders: dict[str, list[str]] = {}
        for entity_id, record in self.records.items():
            for label in _in_scope_counts(record.counts):
                holders.setdefault(label, []).append(entity_id)
        earliest: dict[tuple[str, str], tuple[int, str]] = {}
        for key, entity_id in self.owner_of.items():
            label = self.labels.get(key)
            if in_scope_instance(label):
                stamp = (self.key_tick[key], key)
                slot = (label, entity_id)
                if slot not in earliest or stamp < earliest[slot]:
                    earliest[slot] = stamp
        extra = {name: 0 for name in FRAGMENTATION_SUBTYPES}
        lineages = []
        per_instance = {}
        for instance in sorted(holders):
            records = sorted(holders[instance], key=lambda rid: earliest[(instance, rid)])
            lineages.append(len(records))
            if len(records) < 2:
                continue
            kinds = []
            for entity_id in records[1:]:
                births = [b for b in self.records[entity_id].births if b["instance"] == instance]
                kind = births[0]["subtype"] if births else "via_conflation"
                extra[kind] += 1
                kinds.append(kind)
            per_instance[instance] = {"records": len(records), "primary": records[0], "extra": kinds}
        fragmented = len(per_instance)
        observed = [k for k, n in totals.items() if in_scope_instance(k) and int(n) > 0]
        return {
            "instances_labelled": len(observed), "instances_in_memory": len(holders), "fragmented_instances": fragmented,
            "extra_lineages": sum(extra.values()), "extra_lineages_by_subtype": extra,
            "records_per_instance_mean": float(np.mean(lineages)) if lineages else None,
            "records_per_fragmented_instance_mean": (float(np.mean([n for n in lineages if n >= 2]))
                                                     if fragmented else None),
            "records_per_instance_max": max(lineages) if lineages else None,
            "births_by_subtype": dict(self.births_by_subtype),
            "f3_instance_held_without_majority": self.f3_held_without_majority,
            "revivals_of_split_closed_records": self.revivals, "per_instance": per_instance,
        }


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def idf1(contingency: Mapping[str, Mapping[str, int]], totals: Mapping[str, int]) -> dict[str, Any]:
    """Optimal one-to-one record-instance matching over in-scope fragments.

    IDTP = matched fragments; IDP = IDTP / committed; IDR = IDTP / all labelled; IDF1 = 2 IDTP / (committed + all).
    """

    from scipy.optimize import linear_sum_assignment

    instances = sorted(k for k, n in totals.items() if in_scope_instance(k) and int(n) > 0)
    _require(all(k in set(instances) for row in contingency.values() for k in row), "contingency_instance_without_total")
    records = sorted(contingency)
    every = int(sum(int(totals[k]) for k in instances))
    committed = int(sum(int(v) for row in contingency.values() for v in row.values()))
    _require(committed <= every, "more_committed_than_labelled")
    if every == 0:
        return {"idf1": None, "idp": None, "idr": None, "idtp": 0, "committed": committed, "labelled": 0}
    matched = 0
    if records:
        column = {k: n for n, k in enumerate(instances)}
        matrix = np.zeros((len(records), len(instances)), dtype=np.int64)
        for r, entity_id in enumerate(records):
            for label, count in contingency[entity_id].items():
                matrix[r, column[label]] = int(count)
        rows, cols = linear_sum_assignment(-matrix)
        matched = int(matrix[rows, cols].sum())
    return {"idf1": 2.0 * matched / (committed + every), "idp": matched / committed if committed else None,
            "idr": matched / every, "idtp": matched, "committed": committed, "labelled": every}


def b_cubed(contingency: Mapping[str, Mapping[str, int]], totals: Mapping[str, int]) -> dict[str, Any]:
    """B-cubed precision (falls with conflation) and recall (falls with fragmentation) over in-scope fragments."""

    instances = {k: int(n) for k, n in totals.items() if in_scope_instance(k) and int(n) > 0}
    every = sum(instances.values())
    if every == 0:
        return {"precision": None, "recall": None, "fragments": 0, "uncommitted": 0}
    held = {k: 0 for k in instances}
    precision_sum = 0.0
    recall_sum = 0.0
    for row in contingency.values():
        size = sum(int(v) for v in row.values())
        for label, count in row.items():
            _require(label in instances, "contingency_instance_without_total")
            count = int(count)
            held[label] += count
            precision_sum += count * count / size
            recall_sum += count * count / instances[label]
    uncommitted = {k: instances[k] - held[k] for k in instances}
    _require(all(v >= 0 for v in uncommitted.values()), "more_committed_than_labelled")
    precision_sum += sum(uncommitted.values())
    recall_sum += sum(u / instances[k] for k, u in uncommitted.items())
    return {"precision": precision_sum / every, "recall": recall_sum / every, "fragments": every,
            "uncommitted": sum(uncommitted.values())}


def history_kept(ledger: IdentityLedger, *, reappearance_key: str, pre_move_keys: Iterable[str], object_key: str) -> bool:
    """HC: the reappearance fragment and some pre-move evidence of the object lie in one record (folds followed as
    aliases, SPLIT successors through the partition) whose strict-majority instance is the object."""

    holder = ledger.owner(reappearance_key)
    if holder is None or ledger.majority_of(holder) != object_key:
        return False
    return any(ledger.owner(key) == holder for key in pre_move_keys)


def attribute_continuity(*, carriers: Sequence[str], assigned: str | None, recall: Sequence[str],
                         pre_move_evidence_held: bool, max_pre_move_pixels: int) -> str:
    """One ruling 102-0 event, attributed.  Judged on the frame's assignment like the frozen IdC, so ``kept`` here is
    exactly the frozen ``kept``.

    ``carriers``: the frozen ``carriers_before_move`` (entities whose majority was the object at the window end);
    ``assigned``: the entity or ``birth:`` column the reappearance fragment got (None if not committed);
    ``recall``: the fragment's recall set; ``pre_move_evidence_held``: whether some record held committed pre-move
    evidence of the object before this frame; ``max_pre_move_pixels``: the object's largest instance-image region up to
    the window end (0 if never visible).
    """

    if assigned is not None and assigned in set(carriers):
        return "kept"
    if not carriers:
        if pre_move_evidence_held:
            return "carrier_conflated"
        if max_pre_move_pixels <= 0:
            return "no_prior_carrier_never_visible"
        if max_pre_move_pixels < ADMISSION_FLOOR_PX:
            return "no_prior_carrier_only_small_views"
        return "no_prior_carrier_other"
    if assigned is None:
        return "not_committed"
    if str(assigned).startswith(BIRTH_COLUMN_PREFIX):
        return "born_new_carrier_recalled" if any(c in set(recall) for c in carriers) else "born_new_carrier_not_recalled"
    return "bound_to_other_object"


# --------------------------------------------------------------------------
# one run
# --------------------------------------------------------------------------

def analyse_run(log_records: Sequence[Mapping[str, Any]], *, labels: Mapping[str, str | None],
                totals: Mapping[str, int], recall_by_tick: Mapping[int, Mapping[str, Sequence[str]]],
                oracle_edits_by_tick: Mapping[int, Sequence[Mapping[str, Any]]],
                continuity_events: Sequence[Mapping[str, Any]], pre_move_keys: Mapping[str, Sequence[str]],
                max_pre_move_pixels: Mapping[str, int], final_memory: Mapping[str, Any] | None = None,
                open_loop: bool = False) -> dict[str, Any]:
    """Errors and P2 metrics of one run: its log replayed tick by tick, the oracle edits applied after each tick's folds.

    ``continuity_events``: one per 102-0 event, ``{"object", "tick", "reappearance_key", "carriers", "assigned",
    "recall"}`` with ``tick`` the reappearance frame's tick.  ``oracle_edits_by_tick[t]``: ``{"kind": "split",
    "closed", "successors"}`` or ``{"kind": "merge", "canonical", "sources"}`` in application order.  With
    ``final_memory`` the ledger is checked against the memory at the end.  ``open_loop`` (variant OL): the log is the
    frozen run's, so it may name records the oracle closed or merged; they are followed through their aliases.
    """

    _require(not (open_loop and final_memory is not None), "open_loop_has_no_memory_to_check")
    ledger = IdentityLedger(labels, open_loop=open_loop)
    events = sorted(continuity_events, key=lambda e: (int(e["tick"]), str(e["object"])))
    _require(len({(str(e["object"]), int(e["tick"])) for e in events}) == len(events), "continuity_event_duplicate")
    by_tick: dict[int, list[int]] = {}
    due: dict[int, list[int]] = {}
    for index, event in enumerate(events):
        by_tick.setdefault(int(event["tick"]), []).append(index)
        due.setdefault(int(event["tick"]) + HC_DELAY_FRAMES, []).append(index)
    rows: list[dict[str, Any]] = [{"object": str(e["object"]), "tick": int(e["tick"]), "category": None,
                                   "carriers_conflated": None, "hc10": None, "hc_end": None} for e in events]

    def kept(index: int) -> bool:
        event = events[index]
        return history_kept(ledger, reappearance_key=str(event["reappearance_key"]),
                            pre_move_keys=pre_move_keys.get(str(event["object"]), ()), object_key=str(event["object"]))

    for record in sorted(log_records, key=lambda r: int(r["tick"])):
        tick = int(record["tick"])
        for index in by_tick.get(tick, ()):  # judged on the state before this frame's transaction
            event = events[index]
            key = str(event["object"])
            held = any(ledger.owner(k) is not None for k in pre_move_keys.get(key, ()))
            rows[index]["category"] = attribute_continuity(
                carriers=[str(c) for c in event["carriers"]], assigned=event["assigned"],
                recall=[str(c) for c in event.get("recall") or ()], pre_move_evidence_held=held,
                max_pre_move_pixels=int(max_pre_move_pixels.get(key, 0)))
            rows[index]["carriers_conflated"] = any(str(c) in ledger.conflated for c in event["carriers"])
        ledger.apply_log_record(record, recall=recall_by_tick.get(tick))
        for edit in oracle_edits_by_tick.get(tick, ()):
            if edit["kind"] == "split":
                ledger.apply_split(tick, str(edit["closed"]), edit["successors"])
            elif edit["kind"] == "merge":
                ledger.apply_merge(tick, str(edit["canonical"]), [str(s) for s in edit["sources"]])
            else:
                raise P2ErrorsError(f"oracle_edit_kind_unknown:{edit['kind']}")
        ledger.close_tick(tick)
        for index in due.pop(tick, ()):
            rows[index]["hc10"] = kept(index)
    for index, row in enumerate(rows):
        row["hc_end"] = kept(index)
        if row["hc10"] is None:  # the episode ended within 10 frames of the reappearance
            row["hc10"] = row["hc_end"]
    _require(all(row["category"] is not None for row in rows), "continuity_event_tick_not_in_log")
    if final_memory is not None:
        ledger.check_against(final_memory)
    table = ledger.contingency()
    n = len(rows)
    categories = {name: sum(1 for row in rows if row["category"] == name) for name in CONTINUITY_CATEGORIES}
    return {
        "schema_version": SCHEMA_VERSION, "ticks": ledger.ticks_closed,
        "conflation": ledger.conflation_report(), "fragmentation": ledger.fragmentation_report(totals),
        "idf1": idf1(table, totals), "b_cubed": b_cubed(table, totals),
        "continuity": {"events": n, "categories": categories, "kept": categories["kept"],
                       "identity_continuity": categories["kept"] / n if n else None,
                       "events_with_conflated_carrier": sum(1 for row in rows if row["carriers_conflated"])},
        "history_continuity": {
            "events": n, "kept10": sum(1 for row in rows if row["hc10"]),
            "kept_end": sum(1 for row in rows if row["hc_end"]),
            "hc10": (sum(1 for row in rows if row["hc10"]) / n) if n else None,
            "hc_end": (sum(1 for row in rows if row["hc_end"]) / n) if n else None},
        "per_event": rows,
        "oracle": {"splits": len(ledger.split_events), "split_successors": len(ledger.split_of),
                   "merge_events": ledger.event_counts["OM"], "revivals": ledger.revivals},
    }


__all__ = [
    "BIRTH_SUBTYPES", "CONFLATION_SUBTYPES", "CONTINUITY_CATEGORIES", "FRAGMENTATION_SUBTYPES", "IdentityLedger",
    "P2ErrorsError", "analyse_run", "attribute_continuity", "b_cubed", "evidence_key", "fragment_label",
    "history_kept", "idf1", "in_scope_instance", "plurality", "strict_majority",
]
