"""P2-03b diagnosis D-B1: why the T-B1 ceiling misses C-B1 on the instance front end (planned; descriptive).

Registered in docs/DECISIONS.md, "Ruling on 2026-12-07: C-B1 fails on instance", item "Diagnosis D-B1", with the
implementer's amendment (classes (0)-(5) replace the five spec classes; confirmed by the user at code review).  Pure
core: the entry ``ops/p2/p2_03b_d_b1.py`` reads the job files and calls these functions.  It sets no threshold.

One T-B1 job is replayed tick by tick on a fresh ``p2_02_errors.IdentityLedger``: each transaction-log record, then,
at a repair tick, the reading on the ledger before that tick's edits (the ledger the teacher labelled on), then the
tick's edits.  At each repair tick every conflated record (two or more in-scope instances) falls into exactly one
class:

- ``0``  no symptom: no split candidate, not excluded, no two fragments of one frame;
- ``1a`` recall miss, shared key: no split candidate, the record shares an evidence key with another entity (after a
  T-B1 split the closed record keeps its evidence, so every successor is in this class);
- ``1b`` recall miss, closed or revived: the record's ID was closed by an earlier split;
- ``1c`` recall miss, s1 mode: no split candidate, two of its fragments share a frame, ``s1_mode`` is not
  ``all_pairs`` (on ``all_pairs`` the case is listed as an anomaly);
- ``2``  partition miss: split candidates, every one negative (the best share of in-scope fragments placed is kept);
- ``3``  positive not executed;
- ``4``  executed complete (every in-scope fragment of the record in place after the split);
- ``5``  executed partial.

Beside the classes: the loss check of each executed split (share of the keys it placed still owned at the episode end
by a record whose strict majority is their own instance), the first-gated reading per record, the merge side, the
cascade (a minority instance with a carrier elsewhere, waiting behind an unsplit conflated record), the fragment
proxy per class, the teacher's positive rate by type and the edit journal.  The classes are read on T-B1's own
trajectory; OG is another trajectory, so the class counts and the OG minus frozen gap cannot be summed.

Example.  At tick 20 record r holds mug x3 and bowl x2 (conflated, not shared) and has two split candidates, both
negative: class ``2``, best share 2/5 when the better partition places two fragments.  If a positive candidate
{mug x3} | {bowl x2} is executed instead: class ``4``, five keys placed; if at the episode end the bowl part has been
merged into a mug-majority record, the loss check reports 3 of 5 retained.

Revised jobs (amendment R1, ``p2_03b_revision``).  ``closure`` names the job's rule for split-closed records; the
default ``kept`` is the registered reading, unchanged.  Under ``archived`` no memory entity is a closed record and no
key is shared; under ``revivable`` sharing is judged on owned evidence and a revived record is a candidate again.  In
both, classes ``1a`` and ``1b`` are empty by construction, so a record that was in them is read in the class its own
candidates give it, and each record carries its lineage: ``original``, ``successor`` (created by a split) or
``revived`` (a split-closed ID bound again).  Beside the classes: splits per lineage (a successor and a revived
record count for the lineage they come from), the second-pass rows, and the failing condition of every needed MERGE
that no row offers (written by the job).
"""

from __future__ import annotations

from collections import Counter
from statistics import median
from typing import Any, Iterable, Mapping, Sequence

from identity_revision import p2_02_errors as errors
from identity_revision import p2_02_oracle as oracle
from identity_revision import p2_03b_candidates as cands
from identity_revision import p2_03b_report as report
from identity_revision import p2_03b_teacher as teacher

SCHEMA_VERSION = "p2-03b-d-b1-v1"
CLASSES = ("0", "1a", "1b", "1c", "2", "3", "4", "5")
CLOSURES = ("kept", "archived", "revivable")
LINEAGES = ("original", "successor", "revived")
HEADLINE_METRICS = ("idf1", "node_f1")
COMPARISONS = (("OG", "frozen"), ("T_B1", "frozen"), ("T_B1", "OG"))


class P2DiagnosisError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2DiagnosisError(code)


# --------------------------------------------------------------------------
# ledger queries
# --------------------------------------------------------------------------

def held_keys(ledger: errors.IdentityLedger, entity_id: str) -> set[str]:
    """The memory entity's evidence: own keys plus shadow (a split-closed entity: its shadow)."""

    if entity_id in ledger.records:
        record = ledger.records[entity_id]
        return set(record.keys) | set(record.shadow)
    return set(ledger.closed[entity_id])


def shared_entities(ledger: errors.IdentityLedger) -> set[str]:
    """``p2_03b_candidates.shared_ids`` on the ledger: entities whose evidence another entity also holds."""

    holders: Counter = Counter()
    ids = sorted(set(ledger.records) | set(ledger.closed))
    for entity_id in ids:
        holders.update(held_keys(ledger, entity_id))
    return {entity_id for entity_id in ids if any(holders[key] > 1 for key in held_keys(ledger, entity_id))}


def lineage_of(ledger: errors.IdentityLedger, entity_id: str, ever_closed: Iterable[str]) -> str:
    """``revived``: a split-closed ID that is a live record again; ``successor``: created by a split; else
    ``original``."""

    if entity_id in set(ever_closed):
        return "revived"
    return "successor" if entity_id in ledger.split_of else "original"


def has_same_frame_pair(keys: Iterable[str]) -> bool:
    frames = Counter(str(key).split("|", 1)[0] for key in keys)
    return any(count >= 2 for count in frames.values())


def in_scope_count(keys: Iterable[str], labels: Mapping[str, str | None]) -> int:
    return sum(1 for key in keys if errors.in_scope_instance(labels.get(key)))


def placed_keys(parts: Sequence[Sequence[str]], labels: Mapping[str, str | None]) -> list[str]:
    """Keys of a partition that lie in a part whose in-scope majority is their own instance."""

    out = []
    for part in parts:
        majority = teacher.in_scope_majority(part, labels)
        if majority is not None:
            out.extend(str(key) for key in part if labels.get(key) == majority)
    return sorted(out)


# --------------------------------------------------------------------------
# one repair tick
# --------------------------------------------------------------------------

def read_tick(ledger: errors.IdentityLedger, *, tick: int, rows: Sequence[Mapping[str, Any]],
              labelled: Mapping[str, Any], executed: Iterable[str], closed: Iterable[str], s1_mode: str,
              labels: Mapping[str, str | None], closure: str = "kept") -> dict[str, Any]:
    """The reading of one repair tick on the ledger before the tick's edits (see the module docstring).

    ``rows`` are the tick's sealed candidates (of the first pass), ``labelled`` its ``labels.json.gz`` entry
    (``labels`` and ``recall_miss``), ``executed`` its executed candidate IDs (first pass), ``closed`` the IDs closed
    by earlier splits, ``closure`` the job's rule for them.
    """

    _require(s1_mode in cands.S1_MODES, f"s1_mode_unknown:{s1_mode}")
    _require(closure in CLOSURES, f"closure_unknown:{closure}")
    ever_closed = {str(c) for c in closed}
    shut = ever_closed if closure == "kept" else set()  # only the registered rule excludes a closed ID for good
    done = {str(c) for c in executed}
    by_id = {row["candidate_id"]: row for row in rows if row["type"] in cands.B1_TYPES}
    _require(done <= set(by_id), f"executed_candidate_not_sealed:{tick}")
    row_labels = labelled["labels"]
    split_rows: dict[str, list[Mapping[str, Any]]] = {}
    for row in by_id.values():
        if row["type"] == "split":
            split_rows.setdefault(str(row["records"][0]), []).append(row)
    split_done = {str(by_id[c]["records"][0]): by_id[c] for c in sorted(done) if by_id[c]["type"] == "split"}
    shared = shared_entities(ledger) if closure == "kept" else set()  # revised rules: no record is excluded for sharing
    records: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    placed: list[dict[str, Any]] = []
    for rid in sorted(ledger.conflated):
        own = sorted(ledger.records[rid].keys)
        total = in_scope_count(own, labels)
        misplaced = total - teacher.in_place([own], labels)
        entry: dict[str, Any] = {"record": rid, "in_scope": total, "misplaced": misplaced}
        if closure != "kept":
            entry["lineage"] = lineage_of(ledger, rid, ever_closed)
        if rid in shut:
            entry["class"] = "1b"
        elif rid not in split_rows:
            if rid in shared:
                entry["class"] = "1a"
            elif has_same_frame_pair(own if closure == "revivable" else held_keys(ledger, rid)):
                entry["class"] = "1c"
                if s1_mode == "all_pairs":
                    anomalies.append({"tick": tick, "record": rid, "kind": "same_frame_pair_without_candidate"})
            else:
                entry["class"] = "0"
        else:
            candidates = split_rows[rid]
            marks = [row_labels[row["candidate_id"]] for row in candidates]
            if rid in split_done:
                row = split_done[rid]
                label = row_labels[row["candidate_id"]]
                _require(bool(label["positive"]), f"executed_split_not_positive:{row['candidate_id']}")
                parts_total = in_scope_count([k for part in row["parts"] for k in part], labels)
                entry["class"] = "4" if int(label["in_place_after"]) == parts_total else "5"
                keys = placed_keys(row["parts"], labels)
                entry["placed"] = len(keys)
                placed.append({"tick": tick, "record": rid, "candidate_id": row["candidate_id"], "class": entry["class"],
                               "keys": keys, "in_scope": parts_total})
            elif any(mark["positive"] for mark in marks):
                entry["class"] = "3"
            else:
                entry["class"] = "2"
                best = max(int(mark["in_place_after"]) for mark in marks)
                parts_total = in_scope_count([k for part in candidates[0]["parts"] for k in part], labels)
                entry["best_share"] = (best / parts_total) if parts_total else None
                entry["candidates"] = len(candidates)
        records.append(entry)

    # merge side: the lineages the P2-02 oracle would merge (canonical excluded)
    pairs = {frozenset(map(str, r["records"])) for r in by_id.values() if r["type"] == "merge"}
    positive_pairs = {frozenset(map(str, r["records"])) for r in by_id.values()
                      if r["type"] == "merge" and row_labels[r["candidate_id"]]["positive"]}
    executed_pairs = {frozenset(map(str, by_id[c]["records"])) for c in done if by_id[c]["type"] == "merge"}
    merge = Counter()
    for _, lineages in oracle.merge_groups(ledger).items():
        members = [rid for rid in lineages if rid not in shut]
        for rid in members[1:]:
            others = [frozenset((rid, other)) for other in members if other != rid]
            offered = any(p in pairs for p in others)
            positive = any(p in positive_pairs for p in others)
            run = any(p in executed_pairs for p in others)
            merge["needed"] += 1
            merge["offered"] += int(offered)
            merge["offered_positive"] += int(positive)
            merge["executed"] += int(run)
            merge["positive_not_executed"] += int(positive and not run)
    merge["executed_all"] = len(executed_pairs)

    # cascade: minority instances with a carrier elsewhere, behind a conflated record not split at this tick
    cascade = []
    for rid in sorted(ledger.conflated):
        if rid in split_done:
            continue
        record = ledger.records[rid]
        major = ledger.majority_of(rid)
        for instance in sorted(record.in_scope()):
            if instance == major:
                continue
            elsewhere = [c for c in ledger.carriers_of(instance) if c != rid]
            if elsewhere:
                cascade.append({"record": rid, "instance": instance, "keys": int(record.counts.get(instance, 0)),
                                "carriers": elsewhere})

    # consistency with the job's own recall_miss (B1)
    stored = labelled["recall_miss"]["B1"]
    counts = Counter(entry["class"] for entry in records)
    found = {"split_needed": sum(1 for entry in records if entry["class"] != "1b"),
             "split_recall_miss_excluded_shared_key": counts["1a"],
             "merge_needed": merge["needed"], "merge_offered": merge["offered"],
             "merge_offered_positive": merge["offered_positive"]}
    mismatches = [{"tick": tick, "field": name, "stored": int(stored[name]), "found": value}
                  for name, value in found.items() if int(stored[name]) != value]
    return {"tick": tick, "records": records, "merge": dict(merge), "cascade": cascade, "placed": placed,
            "anomalies": anomalies, "mismatches": mismatches}


# --------------------------------------------------------------------------
# one job
# --------------------------------------------------------------------------

def _by_tick(entries: Sequence[Mapping[str, Any]]) -> dict[int, Mapping[str, Any]]:
    out: dict[int, Mapping[str, Any]] = {}
    for entry in entries:
        tick = int(entry["tick"])
        _require(tick not in out, f"tick_repeated:{tick}")
        out[tick] = entry
    return out


def edit_journal(edits_by_tick: Mapping[Any, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Splits, merges and the merges that involve a split successor (or a record a successor was merged into)."""

    successors: set[str] = set()
    out = Counter()
    for tick in sorted(edits_by_tick, key=int):
        for edit in edits_by_tick[tick]:
            if edit["kind"] == "split":
                out["splits"] += 1
                out["split_successors"] += len(edit["successors"])
                successors |= {str(s) for s in edit["successors"]}
            elif edit["kind"] == "merge":
                members = {str(edit["canonical"]), *(str(s) for s in edit["sources"])}
                out["merges"] += 1
                if members & successors:
                    out["merges_with_successor"] += 1
                    successors.add(str(edit["canonical"]))
            else:
                raise P2DiagnosisError(f"edit_kind_unknown:{edit['kind']}")
    body = dict(out)
    body.setdefault("splits", 0)
    body.setdefault("merges", 0)
    body.setdefault("merges_with_successor", 0)
    body["share_of_merges_with_successor"] = (body["merges_with_successor"] / body["merges"]) if body["merges"] else None
    return body


def sum_journals(journals: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """``edit_journal`` blocks of several jobs, summed (each job's successors tracked within the job)."""

    total = Counter()
    for block in journals:
        total.update({k: int(v) for k, v in block.items() if isinstance(v, int) and not isinstance(v, bool)})
    body = {k: total[k] for k in sorted(total)}
    for name in ("splits", "merges", "merges_with_successor"):
        body.setdefault(name, 0)
    body["share_of_merges_with_successor"] = (body["merges_with_successor"] / body["merges"]) if body["merges"] else None
    return body


def positive_rates(candidates: Sequence[Mapping[str, Any]], labels: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    types = {row["candidate_id"]: row["type"] for entry in candidates for row in entry["candidates"]}
    labelled, positive = Counter(), Counter()
    for entry in labels:
        for block in (entry, entry.get("second_pass") or {"labels": {}}):  # second pass: revised jobs only
            for cid, label in block["labels"].items():
                labelled[types[cid]] += 1
                positive[types[cid]] += int(bool(label["positive"]))
    return {kind: {"labelled": labelled[kind], "positive": positive[kind],
                   "rate": positive[kind] / labelled[kind] if labelled[kind] else None} for kind in sorted(labelled)}


def splits_per_lineage(edits_by_tick: Mapping[Any, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """How often each lineage is split: a successor belongs to the lineage of the record it was split from, and a
    record closed again after a revival keeps its ID, so repeated splits of one object's records add up."""

    root: dict[str, str] = {}
    count: Counter = Counter()
    for tick in sorted(edits_by_tick, key=int):
        for edit in edits_by_tick[tick]:
            if edit["kind"] != "split":
                continue
            origin = root.get(str(edit["closed"]), str(edit["closed"]))
            count[origin] += 1
            for new_id in edit["successors"]:
                root[str(new_id)] = origin
    histogram = Counter(count.values())
    return {"lineages": len(count), "splits": sum(count.values()), "max": max(count.values(), default=0),
            "histogram": {str(n): histogram[n] for n in sorted(histogram)}}


def classify_job(history: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]], labels: Sequence[Mapping[str, Any]],
                 decisions: Sequence[Mapping[str, Any]], *, s1_mode: str, closure: str = "kept") -> dict[str, Any]:
    """The D-B1 reading of one T-B1 job (``history.json.gz``, ``candidates.json.gz``, ``labels.json.gz``,
    ``decisions.json.gz``).  ``closure`` is the job's rule for split-closed records (``kept``: a registered job)."""

    _require(closure in CLOSURES, f"closure_unknown:{closure}")
    evidence = history["labels"]
    ledger = errors.IdentityLedger(evidence)
    recall = {int(t): v for t, v in (history.get("recall_births") or {}).items()}
    edits = {int(t): v for t, v in (history.get("oracle_edits_by_tick") or {}).items()}
    second_at = _by_tick([entry for entry in candidates if entry.get("pass") == 2])
    _require(closure != "kept" or not second_at, "second_pass_in_a_registered_job")
    rows_at = _by_tick([entry for entry in candidates if entry.get("pass") != 2])
    labels_at, decided_at = _by_tick(labels), _by_tick(decisions)
    _require(set(rows_at) == set(labels_at) == set(decided_at), "repair_ticks_differ_between_files")
    _require(set(edits) <= set(rows_at), "edit_outside_a_repair_tick")
    log = sorted(history["transaction_log"], key=lambda r: int(r["tick"]))
    _require({int(r["tick"]) for r in log} >= set(rows_at), "repair_tick_not_in_log")
    closed: set[str] = set()
    ticks: list[dict[str, Any]] = []
    first: dict[str, dict[str, Any]] = {}
    mismatches: list[dict[str, Any]] = []
    for record in log:
        tick = int(record["tick"])
        ledger.apply_log_record(record, recall=recall.get(tick))
        if tick in rows_at:
            reading = read_tick(ledger, tick=tick, rows=rows_at[tick]["candidates"], labelled=labels_at[tick],
                                executed=decided_at[tick]["executed"], closed=closed, s1_mode=s1_mode, labels=evidence,
                                closure=closure)
            kinds = Counter(edit["kind"] for edit in edits.get(tick, ()))
            types = {row["candidate_id"]: row["type"] for row in rows_at[tick]["candidates"]}
            ran = Counter(types[c] for c in decided_at[tick]["executed"])
            if tick in second_at:  # the second MERGE pass of a revised job
                later = decided_at[tick].get("second_pass") or {}
                marks = (labels_at[tick].get("second_pass") or {}).get("labels") or {}
                _require(later.get("seal") == second_at[tick]["seal"], f"second_pass_seal_differs:{tick}")
                sealed = {row["candidate_id"] for row in second_at[tick]["candidates"]}
                _require(set(later["executed"]) <= sealed and set(marks) == sealed, f"second_pass_rows_differ:{tick}")
                ran["merge"] += len(later["executed"])
                reading["second_pass"] = {"rows": len(sealed), "positive": sum(1 for m in marks.values() if m["positive"]),
                                          "executed": len(later["executed"])}
            if closure != "kept":
                reading["merge_misses"] = dict(labels_at[tick].get("merge_misses") or {})
            for kind in ("split", "merge"):
                if kinds[kind] != ran[kind]:
                    reading["mismatches"].append({"tick": tick, "field": f"executed_{kind}", "stored": kinds[kind],
                                                  "found": ran[kind]})
            mismatches.extend(reading["mismatches"])
            for entry in reading["records"]:
                rid = entry["record"]
                seen = first.setdefault(rid, {"record": rid, "first_conflated_tick": tick, "first_class": entry["class"],
                                              "first_offered_tick": None, "split_tick": None, "last_class": None})
                if entry["class"] in ("2", "3", "4", "5") and seen["first_offered_tick"] is None:
                    seen["first_offered_tick"] = tick
                if entry["class"] in ("4", "5"):
                    seen["split_tick"] = tick
                seen["last_class"] = entry["class"]
            ticks.append(reading)
        for edit in edits.get(tick, ()):
            if edit["kind"] == "split":
                ledger.apply_split(tick, str(edit["closed"]), edit["successors"])
                closed.add(str(edit["closed"]))
            else:
                ledger.apply_merge(tick, str(edit["canonical"]), [str(s) for s in edit["sources"]])
        if closure != "kept" and edits.get(tick):  # engineering, 2026-12-08: see p2_03b_revision.compact_ledger
            from identity_revision import p2_03b_revision as revision

            revision.compact_ledger(ledger)
    # the loss check and the end snapshot
    losses = []
    for tick in ticks:
        for item in tick["placed"]:
            kept = 0
            for key in item["keys"]:
                owner = ledger.owner(key)
                kept += int(owner is not None and owner in ledger.records and ledger.majority_of(owner) == evidence.get(key))
            losses.append({"tick": item["tick"], "record": item["record"], "class": item["class"], "placed": len(item["keys"]),
                           "retained": kept})
    end = []
    for rid in sorted(ledger.conflated):
        own = sorted(ledger.records[rid].keys)
        total = in_scope_count(own, evidence)
        end.append({"record": rid, "last_class": (first.get(rid) or {}).get("last_class") or "unread", "in_scope": total,
                    "misplaced": total - teacher.in_place([own], evidence)})
        if closure != "kept":
            end[-1]["lineage"] = lineage_of(ledger, rid, closed)
    body = {"schema_version": SCHEMA_VERSION, "s1_mode": s1_mode, "repair_ticks": len(ticks), "ticks": ticks,
            "per_record": [first[rid] for rid in sorted(first)], "losses": losses, "end": end,
            "positive_rates": positive_rates(candidates, labels), "journal": edit_journal(edits),
            "mismatches": mismatches, "anomalies": [a for t in ticks for a in t["anomalies"]]}
    if closure != "kept":
        body.update({"closure": closure, "splits_per_lineage": splits_per_lineage(edits), "revivals": int(ledger.revivals)})
    return body


# --------------------------------------------------------------------------
# across jobs
# --------------------------------------------------------------------------

def _spread(values: Sequence[float]) -> dict[str, Any]:
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0, "median": None, "min": None, "max": None}
    return {"n": len(values), "median": median(values), "min": min(values), "max": max(values)}


def summarise(readings: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Episode -> ``classify_job`` reading, summed in episode order."""

    record_ticks, records, misplaced = Counter(), {c: set() for c in CLASSES}, Counter()
    shares: list[float] = []
    merge, cascade = Counter(), Counter()
    journals = []
    cascade_pairs: set[tuple[str, str, str]] = set()
    first_class, delays = Counter(), []
    offered, split = 0, 0
    losses = Counter()
    loss_shares: dict[str, list[float]] = {"4": [], "5": []}
    end_by_class, end_misplaced = Counter(), Counter()
    rates_l, rates_p = Counter(), Counter()
    mismatches, anomalies = [], []
    by_lineage: dict[str, Counter] = {name: Counter() for name in LINEAGES}
    end_lineage: dict[str, Counter] = {name: Counter() for name in LINEAGES}
    second, conditions, lineage_splits, revivals = Counter(), Counter(), Counter(), 0
    revised = [episode for episode in readings if "closure" in readings[episode]]
    _require(not revised or len(revised) == len(readings), "registered_and_revised_jobs_mixed")
    _require(len({readings[episode]["closure"] for episode in revised}) <= 1, "closures_mixed")
    for episode in sorted(readings):
        reading = readings[episode]
        if revised:
            revivals += int(reading["revivals"])
            block = reading["splits_per_lineage"]
            lineage_splits.update({"lineages": block["lineages"], "splits": block["splits"]})
            lineage_splits.update({f"histogram:{n}": count for n, count in block["histogram"].items()})
            lineage_splits["max"] = max(lineage_splits["max"], block["max"])
            for row in reading["end"]:
                end_lineage[row["lineage"]].update({"records": 1, "misplaced": int(row["misplaced"])})
        for tick in reading["ticks"]:
            second.update(tick.get("second_pass") or {})
            second["ticks"] += int("second_pass" in tick)
            conditions.update(tick.get("merge_misses") or {})
            for entry in tick["records"]:
                if "lineage" in entry:
                    by_lineage[entry["lineage"]].update({f"record_ticks:{entry['class']}": 1,
                                                        f"misplaced:{entry['class']}": int(entry["misplaced"])})
                record_ticks[entry["class"]] += 1
                records[entry["class"]].add((episode, entry["record"]))
                misplaced[entry["class"]] += int(entry["misplaced"])
                if entry["class"] == "2" and entry.get("best_share") is not None:
                    shares.append(float(entry["best_share"]))
            merge.update(tick["merge"])
            for item in tick["cascade"]:
                cascade["record_instance_ticks"] += 1
                cascade["keys_ticks"] += int(item["keys"])
                cascade_pairs.add((episode, item["record"], item["instance"]))
            cascade["record_ticks"] += len({item["record"] for item in tick["cascade"]})
        for row in reading["per_record"]:
            first_class[row["first_class"]] += 1
            offered += int(row["first_offered_tick"] is not None)
            split += int(row["split_tick"] is not None)
            if row["split_tick"] is not None:
                delays.append(int(row["split_tick"]) - int(row["first_conflated_tick"]))
        for row in reading["losses"]:
            losses[f"placed:{row['class']}"] += int(row["placed"])
            losses[f"retained:{row['class']}"] += int(row["retained"])
            if row["placed"]:
                loss_shares[row["class"]].append(row["retained"] / row["placed"])
        for row in reading["end"]:
            end_by_class[row["last_class"]] += 1
            end_misplaced[row["last_class"]] += int(row["misplaced"])
        journals.append(reading["journal"])
        for kind, block in reading["positive_rates"].items():
            rates_l[kind] += int(block["labelled"])
            rates_p[kind] += int(block["positive"])
        mismatches.extend({"episode": episode, **m} for m in reading["mismatches"])
        anomalies.extend({"episode": episode, **a} for a in reading["anomalies"])
    cascade["distinct_record_instances"] = len(cascade_pairs)
    extra: dict[str, Any] = {}
    if revised:  # amendment R1: the readings a revised job adds
        extra = {"revision": {
            "closure": readings[revised[0]]["closure"], "revivals": revivals,
            "lineage": {name: {c: {"record_ticks": by_lineage[name][f"record_ticks:{c}"],
                                   "misplaced_fragment_ticks": by_lineage[name][f"misplaced:{c}"]} for c in CLASSES}
                        for name in LINEAGES},
            "end_by_lineage": {name: {"records": end_lineage[name]["records"], "misplaced": end_lineage[name]["misplaced"]}
                               for name in LINEAGES},
            "splits_per_lineage": {"lineages": lineage_splits["lineages"], "splits": lineage_splits["splits"],
                                   "max": lineage_splits["max"],
                                   "histogram": {k.split(":", 1)[1]: v for k, v in sorted(
                                       lineage_splits.items(), key=lambda item: (len(item[0]), item[0]))
                                       if k.startswith("histogram:")}},
            "second_pass": {name: second[name] for name in ("ticks", "rows", "positive", "executed")},
            "merge_misses": dict(sorted(conditions.items()))}}
    return {
        **extra,
        "episodes": len(readings),
        "classes": {c: {"record_ticks": record_ticks[c], "records": len(records[c]), "misplaced_fragment_ticks": misplaced[c]}
                    for c in CLASSES},
        "partition_miss_best_share": _spread(shares),
        "first_gated": {"records": sum(first_class.values()), "first_class": {c: first_class[c] for c in CLASSES},
                        "ever_offered": offered, "split": split, "delay_ticks": _spread(delays)},
        "loss_check": {**{k: losses[k] for k in sorted(losses)},
                       "retained_share": {c: _spread(v) for c, v in loss_shares.items()}},
        "end": {"conflated_records": dict(sorted(end_by_class.items())), "misplaced": dict(sorted(end_misplaced.items()))},
        "merge_side": dict(sorted(merge.items())),
        "cascade": dict(sorted(cascade.items())),
        "journal": sum_journals(journals),
        "positive_rates": {k: {"labelled": rates_l[k], "positive": rates_p[k], "rate": rates_p[k] / rates_l[k] if rates_l[k] else None}
                           for k in sorted(rates_l)},
        "consistency": {"mismatches": mismatches, "anomalies": anomalies, "passed": not mismatches and not anomalies},
    }


def headline(rows: Sequence[Mapping[str, Any]], *, seed: int = report.DEV_SEED) -> dict[str, Any]:
    """OG minus frozen, T-B1 minus frozen and T-B1 minus OG for IDF1 and node F1 (paired house bootstrap)."""

    arms = {str(row["arm"]) for row in rows}
    _require({"frozen", "OG", "T_B1"} <= arms, f"headline_arms_missing:{sorted({'frozen', 'OG', 'T_B1'} - arms)}")
    return {f"{arm}-{control}:{metric}": report.house_comparison(rows, metric=metric, arm=arm, control=control, seed=seed)
            for arm, control in COMPARISONS for metric in HEADLINE_METRICS}


__all__ = ["CLASSES", "CLOSURES", "COMPARISONS", "HEADLINE_METRICS", "P2DiagnosisError", "SCHEMA_VERSION", "classify_job", "edit_journal",
           "has_same_frame_pair", "headline", "held_keys", "in_scope_count", "lineage_of", "placed_keys", "positive_rates", "read_tick",
           "shared_entities", "splits_per_lineage", "sum_journals", "summarise"]
