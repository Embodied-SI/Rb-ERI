"""P2-03b (P2-03b-P item 6): teacher labels of sealed candidate rows, and the repairs no candidate offers.

Private.  Called only after ``p2_03b_candidates.seal_rows`` has sealed the tick's rows; it labels the rows it is given
and never adds, drops or reorders a candidate.  ``labels`` are the frozen teacher's evidence labels (``EpisodeTeacher
.evidence``: the dominance key at share 0.5 on both front ends, None when ambiguous or mostly background), so on SAM
2.1 an ambiguous fragment counts for no instance (item 6).

- SPLIT and HC-S: positive if the partition raises the number of the record's in-scope fragments that lie in a part
  whose in-scope majority (strict, ``p2_02_errors.strict_majority`` over in-scope labels) is their own instance.  The
  whole record counts as one part before the split.  ``gain`` is that rise.
- MERGE and HC-M: positive if both records have the same in-scope majority instance.
- ``recall_miss`` (P2-02 oracle needs, P2-03b-P item 6): a conflated record (two or more in-scope instances) with no
  split-type candidate; and a lineage of an instance held as the strict majority of two or more records (the
  ``p2_02_oracle.merge_groups`` lineages other than the canonical) with no merge-type candidate pairing it with another
  lineage of that instance.  Counted per candidate-type set (B1: split and merge; all four types).  A conflated record
  that shares an evidence key with another entity gets no split-type candidate by construction; such misses are
  listed as their own cause, ``split_recall_miss_excluded_shared_key``, beside ``split_recall_miss_no_candidate``
  (review of 2026-12-07, item 7).

Example.  Record r holds mug, mug, mug, bowl, bowl (in-scope majority mug, 3 fragments in place).  Partition
{mug, mug, mug} | {bowl, bowl}: 5 in place, gain 2, positive.  Partition {mug, bowl} | {mug, mug, bowl}: 2 in place
(the first part has no strict majority), gain -1, negative.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from identity_revision import p2_02_errors as errors
from identity_revision import p2_02_oracle as oracle
from identity_revision import p2_03b_candidates as cands

SCHEMA_VERSION = "p2-03b-teacher-v1"


class P2TeacherError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2TeacherError(code)


def in_scope_majority(keys: Iterable[str], labels: Mapping[str, str | None]) -> str | None:
    counts: dict[str, int] = {}
    for key in keys:
        label = labels.get(key)
        if errors.in_scope_instance(label):
            counts[str(label)] = counts.get(str(label), 0) + 1
    return errors.strict_majority(counts)


def in_place(parts: Sequence[Sequence[str]], labels: Mapping[str, str | None]) -> int:
    """In-scope fragments that lie in a part whose in-scope majority is their own instance."""

    total = 0
    for part in parts:
        majority = in_scope_majority(part, labels)
        if majority is not None:
            total += sum(1 for key in part if labels.get(key) == majority)
    return total


def split_label(parts: Sequence[Sequence[str]], labels: Mapping[str, str | None]) -> dict[str, Any]:
    whole = [key for part in parts for key in part]
    before, after = in_place([whole], labels), in_place(parts, labels)
    return {"positive": after > before, "gain": after - before, "in_place_before": before, "in_place_after": after}


def merge_label(older: Sequence[str], younger: Sequence[str], labels: Mapping[str, str | None]) -> dict[str, Any]:
    a, b = in_scope_majority(older, labels), in_scope_majority(younger, labels)
    return {"positive": a is not None and a == b, "older_majority": a, "younger_majority": b}


def _keys_of(memory: Mapping[str, Any]) -> dict[str, list[str]]:
    return {str(e["entity_id"]): [cands.evidence_key(item) for item in e["evidence"]] for e in memory["entities"]}


def label_rows(rows: Sequence[Mapping[str, Any]], memory: Mapping[str, Any], labels: Mapping[str, str | None]) -> dict[str, Any]:
    """Candidate ID -> label, for every sealed row (split types read the row's parts, merge types the records'
    evidence in ``memory``, the memory the rows were generated from)."""

    keys = _keys_of(memory)
    out: dict[str, Any] = {}
    for row in rows:
        if row["type"] in cands.SPLIT_TYPES:
            out[row["candidate_id"]] = split_label(row["parts"], labels)
        else:
            older, younger = row["records"]
            _require(older in keys and younger in keys, f"merge_record_not_in_memory:{row['candidate_id']}")
            out[row["candidate_id"]] = merge_label(keys[older], keys[younger], labels)
    return out


def recall_miss(rows: Sequence[Mapping[str, Any]], labels_by_id: Mapping[str, Mapping[str, Any]],
                ledger: errors.IdentityLedger, *, closed: Iterable[str], shared: Iterable[str] = ()) -> dict[str, Any]:
    """Repairs the P2-02 oracle would make at this tick that no candidate offers (see the module docstring).

    ``offered_positive`` also asks for a positive candidate.  The ledger must be at the tick the rows were generated.
    ``shared`` are the records sharing an evidence key (``p2_03b_candidates.shared_ids``).
    """

    shut = {str(c) for c in closed}
    sharing = {str(r) for r in shared}
    out: dict[str, Any] = {}
    for name, types in (("B1", cands.B1_TYPES), ("all", cands.TYPES)):
        chosen = [r for r in rows if r["type"] in types]
        split_on = {r["records"][0] for r in chosen if r["type"] in cands.SPLIT_TYPES}
        split_positive = {r["records"][0] for r in chosen if r["type"] in cands.SPLIT_TYPES
                          and labels_by_id[r["candidate_id"]]["positive"]}
        conflated = sorted(rid for rid in ledger.conflated if rid not in shut)
        pairs = {frozenset(r["records"]) for r in chosen if r["type"] in cands.MERGE_TYPES}
        positive_pairs = {frozenset(r["records"]) for r in chosen if r["type"] in cands.MERGE_TYPES
                          and labels_by_id[r["candidate_id"]]["positive"]}
        needed, offered, offered_positive = 0, 0, 0
        for _, lineages in oracle.merge_groups(ledger).items():
            members = [rid for rid in lineages if rid not in shut]
            for rid in members[1:]:
                needed += 1
                others = [frozenset((rid, other)) for other in members if other != rid]
                offered += int(any(pair in pairs for pair in others))
                offered_positive += int(any(pair in positive_pairs for pair in others))
        out[name] = {
            "split_needed": len(conflated), "split_offered": sum(1 for rid in conflated if rid in split_on),
            "split_offered_positive": sum(1 for rid in conflated if rid in split_positive),
            "merge_needed": needed, "merge_offered": offered, "merge_offered_positive": offered_positive,
        }
        out[name]["split_recall_miss"] = out[name]["split_needed"] - out[name]["split_offered"]
        excluded = sum(1 for rid in conflated if rid not in split_on and rid in sharing)
        out[name]["split_recall_miss_excluded_shared_key"] = excluded
        out[name]["split_recall_miss_no_candidate"] = out[name]["split_recall_miss"] - excluded
        out[name]["merge_recall_miss"] = needed - offered
    return out


def positives(labels_by_id: Mapping[str, Mapping[str, Any]]) -> int:
    return sum(1 for label in labels_by_id.values() if label["positive"])


__all__ = ["P2TeacherError", "SCHEMA_VERSION", "in_place", "in_scope_majority", "label_rows", "merge_label", "positives",
           "recall_miss", "split_label"]
