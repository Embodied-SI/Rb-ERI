"""P2-03c-2, reported beside the gate C-CR and not gating: the cause table and the strata of the misplaced
fragments at the episode end (planned; reviewed by the user before it reads, D-059).

Registered in docs/DECISIONS.md, "Ruling on 2026-12-08: P2-03c, constrained repair after B1", item P2-03c-2,
"Reported, not gating: ... the cause table and the strata same object, same type, other type, recomputed by reviewed
code".  The table is that of Section 1.2 item 3 of docs/reviews/2026-12-08_p2_03c_constrained_repair_draft.md, which
an unreviewed script had read on P2-dev.  Pure core: the entry ``ops/p2/p2_03c.py causes`` reads each stored job's
``history.json.gz`` and calls ``read_job``.  It sets no threshold and no arm reads it.

One job is replayed on a fresh ``p2_02_errors.IdentityLedger``, as ``p2_02_errors.analyse_run`` replays it: each
transaction-log record (atoms, then the deduplication folds), then the tick's executed edits in order.  Beside the
ledger, a public record of where each evidence key was last placed by a decision:

- ``origin`` of a key: the record that took it at its BIRTH, BIND or REACTIVATE; then the successor that holds it
  after a SPLIT; then the canonical record after an executed MERGE of the record that held it.  A deduplication fold
  does not change it, so the keys of one record that have different origins were joined by the deduplication.
- how it was placed there: ``bind``, ``split`` or ``merge``.
- ``wrong at bind``: an in-scope key bound by BIND or REACTIVATE to a record whose in-scope strict majority before
  that tick was another instance.  A SPLIT or MERGE that moves the key clears the mark.
- ``in place at merge``: at an executed MERGE, whether a key of a source record was of that source's in-scope strict
  majority.
- the lineage root of every split successor.

At the episode end a fragment is misplaced as D-B1 counts it: an in-scope key of a live record whose in-scope strict
majority is another instance, or every in-scope key of a record that has none.  The home of a record is the origin
that holds most keys of its majority (ties: the smaller ID); a record without a majority is its own home.  Each
misplaced key has exactly one cause, the first that applies:

- ``refold``: its origin is not the home, and both are split successors of one lineage (successors folded back);
- ``fold_other``: its origin is not the home (it arrived when the deduplication folded two records);
- ``split_residual``: its origin is the home and a SPLIT placed it there (left on the wrong side of a split);
- ``merge_joined``: an executed MERGE placed it there and it was in place in the source record;
- ``merge_carried``: an executed MERGE placed it there and it was already misplaced in the source record (its earlier
  cause is not followed through the MERGE);
- ``wrong_bind``: it is marked wrong at bind;
- ``other``: none of these (a BIRTH key, or a key bound in place or to a record without a majority).

and one stratum, the relation of its instance to the record's majority: ``same_object`` (the labels are equal up to
the part suffix ``___k``), ``same_type`` (the same first label field), ``other_type``, or ``no_majority``.

Beside the table: the in-scope fragments, the misplaced ones, and the fragmented ones (in-place fragments outside the
largest record that carries their instance), and the IDF1 counts of the replayed ledger, which the entry compares
with the job's stored ones.

Differences from the unreviewed script of the draft (its numbers are not reproduced here): ``wrong at bind`` reads
the record before the tick, where the script read it after the tick's folds; the script's "wrong B1 MERGE" was every
misplaced key that a MERGE had moved, which this table splits into ``merge_joined`` and ``merge_carried``; ties of
the home are broken by ID.

Example.  Record r holds mug x3 (bound to r) and bowl x2 that record q brought when the deduplication folded q into
r: both bowl keys are ``fold_other``, stratum ``other_type``.  After a SPLIT of r into s1 {mug, mug, bowl} and
s2 {mug, bowl}, the bowl key of s1 is ``split_residual``; s2 has no majority, so its two keys are misplaced with
stratum ``no_majority`` and cause ``split_residual``.  If the deduplication then folds s2 into s1, the record holds
mug x3 and bowl x2 with home s1: the bowl key that came with s2 is ``refold`` and the bowl key of s1 stays
``split_residual``.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping

from identity_revision import p2_02_errors as errors
from identity_revision import p2_03b_revision as revision
from identity_revision import p2_03b_teacher as teacher

SCHEMA_VERSION = "p2-03c-causes-v1"
CAUSES = ("split_residual", "fold_other", "refold", "wrong_bind", "merge_joined", "merge_carried", "other")
STRATA = ("same_object", "same_type", "other_type", "no_majority")
PART_SEPARATOR = "___"
BIND_ATOMS = ("BIND", "REACTIVATE")


class P2CausesError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2CausesError(code)


def protocol_constants() -> dict[str, Any]:
    """What ``configs/p2/p2_03c_protocol.json`` must state under ``p2_03c_2.causes``."""

    return {"schema": SCHEMA_VERSION, "causes": list(CAUSES), "strata": list(STRATA)}


def validate_protocol(config: Mapping[str, Any]) -> None:
    block = (config.get("p2_03c_2") or {}).get("causes") or {}
    differing = sorted(key for key, value in protocol_constants().items() if block.get(key) != value)
    _require(not differing, "p2_03c_2_causes_config_differs:" + ",".join(differing))


def stratum_of(majority: str | None, label: str) -> str:
    """The relation of a misplaced fragment's instance to the record's in-scope strict majority."""

    if majority is None:
        return "no_majority"
    if str(majority).split(PART_SEPARATOR, 1)[0] == str(label).split(PART_SEPARATOR, 1)[0]:
        return "same_object"
    return "same_type" if str(majority).split("|", 1)[0] == str(label).split("|", 1)[0] else "other_type"


class Provenance:
    """Where each evidence key was last placed by a decision (module docstring).  Reads labels: private."""

    def __init__(self, evidence: Mapping[str, str | None]) -> None:
        self.evidence = evidence
        self.origin: dict[str, str] = {}
        self.placed_by: dict[str, str] = {}
        self.wrong_at_bind: set[str] = set()
        self.in_place_at_merge: dict[str, bool] = {}
        self.root: dict[str, str] = {}

    def before_log_record(self, ledger: errors.IdentityLedger, record: Mapping[str, Any]) -> None:
        """The atoms of one tick, read on the ledger before the tick is applied."""

        digest = str(record["frame_digest"])
        for op in record["operations"]:
            if op["atom"] not in errors.FRAGMENT_ATOMS:
                continue
            key = errors.evidence_key(digest, str(op["fragment_id"]))
            entity_id = str(op["entity_id"])
            self.origin[key] = entity_id
            self.placed_by[key] = "bind"
            label = self.evidence.get(key)
            if op["atom"] in BIND_ATOMS and entity_id in ledger.records and errors.in_scope_instance(label):
                before = teacher.in_scope_majority(ledger.records[entity_id].keys, self.evidence)
                if before is not None and before != label:
                    self.wrong_at_bind.add(key)

    def before_edit(self, ledger: errors.IdentityLedger, edit: Mapping[str, Any]) -> None:
        """One executed edit, read on the ledger before the edit is applied."""

        if edit["kind"] == "split":
            closed = str(edit["closed"])
            for new_id, keys in edit["successors"].items():
                self.root[str(new_id)] = self.root.get(closed, closed)
                for key in keys:
                    self._place(str(key), str(new_id), "split")
        elif edit["kind"] == "merge":
            canonical = str(edit["canonical"])
            for source in edit["sources"]:
                _require(str(source) in ledger.records, f"merge_source_not_live:{source}")
                keys = sorted(ledger.records[str(source)].keys)
                majority = teacher.in_scope_majority(keys, self.evidence)
                for key in keys:
                    self._place(key, canonical, "merge")
                    self.in_place_at_merge[key] = majority is not None and self.evidence.get(key) == majority
        else:
            raise P2CausesError(f"edit_kind_unknown:{edit['kind']}")

    def _place(self, key: str, record_id: str, how: str) -> None:
        self.origin[key] = record_id
        self.placed_by[key] = how
        self.wrong_at_bind.discard(key)
        self.in_place_at_merge.pop(key, None)

    def cause_of(self, key: str, home: str) -> str:
        """The cause of one misplaced key of a record whose home is ``home``."""

        group = self.origin[key]
        if group != home:
            together = group in self.root and home in self.root and self.root[group] == self.root[home]
            return "refold" if together else "fold_other"
        how = self.placed_by[key]
        if how == "split":
            return "split_residual"
        if how == "merge":
            return "merge_joined" if self.in_place_at_merge[key] else "merge_carried"
        return "wrong_bind" if key in self.wrong_at_bind else "other"


def end_reading(ledger: errors.IdentityLedger, provenance: Provenance) -> dict[str, Any]:
    """The cause table, the strata and the fragment counts of the ledger as it stands."""

    evidence = provenance.evidence
    table: Counter = Counter()
    in_scope = misplaced = in_place = 0
    largest: Counter = Counter()
    for record_id in sorted(ledger.records):
        keys = sorted(ledger.records[record_id].keys)
        scoped = [key for key in keys if errors.in_scope_instance(evidence.get(key))]
        if not scoped:
            continue
        majority = teacher.in_scope_majority(keys, evidence)
        own = [key for key in scoped if evidence.get(key) == majority]
        in_scope += len(scoped)
        in_place += len(own)
        misplaced += len(scoped) - len(own)
        if majority is not None:
            largest[majority] = max(largest[majority], len(own))
        if len(own) == len(scoped):
            continue
        groups = Counter(provenance.origin[key] for key in own)
        home = min(groups, key=lambda group: (-groups[group], group)) if groups else record_id
        for key in scoped:
            if evidence.get(key) != majority:
                table[(provenance.cause_of(key, home), stratum_of(majority, str(evidence.get(key))))] += 1
    _require(sum(table.values()) == misplaced, "cause_table_does_not_sum_to_the_misplaced_fragments")
    return {"in_scope": in_scope, "misplaced": misplaced, "fragmented": in_place - sum(largest.values()),
            "causes": {cause: sum(table[(cause, stratum)] for stratum in STRATA) for cause in CAUSES},
            "strata": {stratum: sum(table[(cause, stratum)] for cause in CAUSES) for stratum in STRATA},
            "cause_by_stratum": {cause: {stratum: table[(cause, stratum)] for stratum in STRATA} for cause in CAUSES}}


def read_job(history: Mapping[str, Any]) -> dict[str, Any]:
    """The reading of one stored job (its ``history.json.gz``): ``end_reading`` at the episode end, the executed
    edits by kind and the IDF1 counts of the replayed ledger."""

    evidence = history["labels"]
    ledger = errors.IdentityLedger(evidence)
    provenance = Provenance(evidence)
    recall = {int(t): v for t, v in (history.get("recall_births") or {}).items()}
    edits = {int(t): v for t, v in (history.get("oracle_edits_by_tick") or {}).items()}
    log = sorted(history["transaction_log"], key=lambda record: int(record["tick"]))
    _require(set(edits) <= {int(record["tick"]) for record in log}, "edit_tick_not_in_log")
    executed: Counter = Counter()
    for record in log:
        tick = int(record["tick"])
        provenance.before_log_record(ledger, record)
        ledger.apply_log_record(record, recall=recall.get(tick))
        for edit in edits.get(tick, ()):
            provenance.before_edit(ledger, edit)
            if edit["kind"] == "split":
                ledger.apply_split(tick, str(edit["closed"]), edit["successors"])
            else:
                ledger.apply_merge(tick, str(edit["canonical"]), [str(source) for source in edit["sources"]])
            executed[edit["kind"]] += 1
        if edits.get(tick):  # engineering: see p2_03b_revision.compact_ledger; no reading changes
            revision.compact_ledger(ledger)
    score = errors.idf1(ledger.contingency(), history["totals"])
    return {"schema_version": SCHEMA_VERSION, "ticks": len(log), **end_reading(ledger, provenance),
            "executed": {kind: int(executed[kind]) for kind in ("split", "merge")},
            "idf1_counts": {name: score[name] for name in ("idtp", "committed", "labelled")}}


def pool(readings: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Episode -> ``read_job`` reading, summed; shares of the misplaced fragments and rates per in-scope fragment."""

    total: Counter = Counter()
    table: Counter = Counter()
    for episode in sorted(readings):
        reading = readings[episode]
        for name in ("in_scope", "misplaced", "fragmented"):
            total[name] += int(reading[name])
        for kind, count in reading["executed"].items():
            total[f"executed_{kind}"] += int(count)
        for cause in CAUSES:
            for stratum in STRATA:
                table[(cause, stratum)] += int(reading["cause_by_stratum"][cause][stratum])

    def block(counts: Mapping[str, int]) -> dict[str, Any]:
        return {name: {"fragments": int(count),
                       "share_of_misplaced": count / total["misplaced"] if total["misplaced"] else None,
                       "per_in_scope": count / total["in_scope"] if total["in_scope"] else None}
                for name, count in counts.items()}

    return {"episodes": len(readings), "in_scope": total["in_scope"], "misplaced": total["misplaced"],
            "fragmented": total["fragmented"],
            "misplaced_share": total["misplaced"] / total["in_scope"] if total["in_scope"] else None,
            "fragmented_share": total["fragmented"] / total["in_scope"] if total["in_scope"] else None,
            "executed": {kind: total[f"executed_{kind}"] for kind in ("split", "merge")},
            "causes": block({cause: sum(table[(cause, stratum)] for stratum in STRATA) for cause in CAUSES}),
            "strata": block({stratum: sum(table[(cause, stratum)] for cause in CAUSES) for stratum in STRATA}),
            "cause_by_stratum": {cause: {stratum: table[(cause, stratum)] for stratum in STRATA} for cause in CAUSES}}


__all__ = ["BIND_ATOMS", "CAUSES", "P2CausesError", "PART_SEPARATOR", "Provenance", "SCHEMA_VERSION", "STRATA",
           "end_reading", "pool", "protocol_constants", "read_job", "stratum_of", "validate_protocol"]
