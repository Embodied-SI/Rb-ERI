"""P2-03b (P2-03b-P items 7, 8 and 10): decisions on sealed candidates, their execution, and the arm observer.

The arm observer is a ``p2_02_observer.Observer`` whose repair at every deduplication tick (after the frozen
deduplication, as P2-02) is:

1. ``p2_03b_candidates.generate`` on the public state (the observer's fragment store, the C·P table and the same-frame
   mask relations it computes from each frame's public masks), then ``seal_rows``;
2. only then, if the arm labels rows, ``p2_03b_teacher.label_rows`` and ``recall_miss``;
3. the arm's decision (``decide``) and ``select``: per record the best accepted split-type row; then accepted
   merge-type rows by score, greedily and one to one, skipping records split this tick;
4. ``execute`` on the committed memory, the ledger edits in the same order, and the runner state written in place as
   P2-02 does (existence history by successor initialisation (a) or (b), surface points, arm state).

Arms (item 10; ``T_B1`` and ``T_HC`` are the ceilings of item 11, ``observe`` executes nothing):

=========  ==============  ==========  =========================================================================
arm        types           decision    accept / order
=========  ==============  ==========  =========================================================================
observe    as configured   none        nothing (harvest r0 and P2-02i; the run equals the frozen run)
rule       split, merge    rule        every split and merge row; split rows by symptom (s3, s1, s2), merges by F cosine
rule_hc    all four        rule        as rule, plus hc_s rows and the hc_m row of rank 1 (by the carried score)
B1         split, merge    learned     sigmoid >= 0.5 with head set B1; order by probability
B1_HC      all four        learned     sigmoid >= 0.5 with head set HC; order by probability
T_B1       split, merge    teacher     positive labels; splits by gain, merges by F cosine
T_HC       all four        teacher     positive labels; splits by gain, merges by F cosine, hc_m by the carried score
=========  ==============  ==========  =========================================================================

Successor initialisation (item 8):
- ``a``: each successor continues its closed record's existence-history summary (``p2_02_oracle.inherit_history``).
- ``b``: recomputed from the successor's own evidence: ``matches_since_birth`` = distinct evidence ticks - 1, and the
  eligible-frame count, the coverage sum and the two RAC run counters 0, as for a record born at the split.  The
  history of eligible frames is per entity and not kept per fragment, so it cannot be split between successors;
  ``b`` starts it again.  Observation count, missed count and last-seen tick come from the rebuild in both.

A record closed by a repair stays in the memory, retracted, with its evidence (D-021).  The frozen runner may still
reactivate it; it is never a candidate again (``p2_03b_candidates.generate(closed=...)``).
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Mapping, Sequence

from identity_revision import p2_02_observer as obs
from identity_revision import p2_02_oracle as oracle
from identity_revision import p2_03b_candidates as cands
from identity_revision import p2_03b_teacher as teacher
from vsmt import lean_memory as lm
from vsmt.lean_geometry import opaque_id

SCHEMA_VERSION = "p2-03b-arms-v1"
DECISIONS = ("none", "rule", "learned", "teacher")
ARMS: dict[str, dict[str, Any]] = {
    "observe": {"types": None, "decision": "none", "head_set": None},
    "rule": {"types": cands.B1_TYPES, "decision": "rule", "head_set": None},
    "rule_hc": {"types": cands.TYPES, "decision": "rule", "head_set": None},
    "B1": {"types": cands.B1_TYPES, "decision": "learned", "head_set": "B1"},
    "B1_HC": {"types": cands.TYPES, "decision": "learned", "head_set": "HC"},
    "T_B1": {"types": cands.B1_TYPES, "decision": "teacher", "head_set": None},
    "T_HC": {"types": cands.TYPES, "decision": "teacher", "head_set": None},
}
INITIALISATIONS = ("a", "b")
#: The rule arm's order among one record's split rows (item 10 executes every candidate; one partition per record).
RULE_SPLIT_PRIORITY = {"s3": 3.0, "s1": 2.0, "s2": 1.0}
RULE_HC_S_PRIORITY = 0.5
ACCEPT_PROBABILITY = 0.5
STATE_RANK = oracle.STATE_RANK


class P2ArmsError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2ArmsError(code)


# --------------------------------------------------------------------------
# decisions
# --------------------------------------------------------------------------

def decide(decision: str, rows: Sequence[Mapping[str, Any]], *, labels: Mapping[str, Mapping[str, Any]] | None = None,
           probabilities: Mapping[str, float] | None = None) -> tuple[set[str], dict[str, float]]:
    """(accepted candidate IDs, ordering score per row) of one decision kind (see the module table)."""

    _require(decision in DECISIONS, f"decision_unknown:{decision}")
    accepted: set[str] = set()
    score: dict[str, float] = {}
    for row in rows:
        cid, kind = row["candidate_id"], row["type"]
        if decision == "none":
            continue
        if decision == "learned":
            _require(probabilities is not None and cid in probabilities, f"probability_missing:{cid}")
            score[cid] = float(probabilities[cid])
            if score[cid] >= ACCEPT_PROBABILITY:
                accepted.add(cid)
            continue
        if kind == "split":
            rule_score = max(RULE_SPLIT_PRIORITY[s] for s in row["symptoms"])
        elif kind == "hc_s":
            rule_score = RULE_HC_S_PRIORITY
        elif kind == "merge":
            rule_score = float(row["scores"]["f_cosine"])
        else:
            rule_score = float(row["scores"]["carried"])
        if decision == "rule":
            score[cid] = rule_score
            if kind != "hc_m" or int(row["scores"].get("rank", 0)) == 1:
                accepted.add(cid)
            continue
        _require(labels is not None and cid in labels, f"label_missing:{cid}")
        label = labels[cid]
        score[cid] = float(label["gain"]) if kind in cands.SPLIT_TYPES else rule_score
        if label["positive"]:
            accepted.add(cid)
    return accepted, score


def select(rows: Sequence[Mapping[str, Any]], accepted: set[str], score: Mapping[str, float]
           ) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """The tick's executed SPLITs (one per record, best score, ties to the smaller candidate ID) and MERGEs (by score,
    greedily, one to one, no record split this tick)."""

    best: dict[str, Mapping[str, Any]] = {}
    for row in sorted((r for r in rows if r["type"] in cands.SPLIT_TYPES and r["candidate_id"] in accepted),
                      key=lambda r: (-score[r["candidate_id"]], r["candidate_id"])):
        best.setdefault(row["records"][0], row)
    splits = [best[rid] for rid in sorted(best)]
    used = set(best)
    merges = []
    for row in sorted((r for r in rows if r["type"] in cands.MERGE_TYPES and r["candidate_id"] in accepted),
                      key=lambda r: (-score[r["candidate_id"]], r["candidate_id"])):
        if used & set(row["records"]):
            continue
        used |= set(row["records"])
        merges.append(row)
    return splits, merges


# --------------------------------------------------------------------------
# execution
# --------------------------------------------------------------------------

def transaction_id(memory: Mapping[str, Any], *, arm: str, stage: str | None = None) -> str:
    """One transaction ID per execution of a tick.  ``stage`` names a further execution in the same tick (the
    revision's second MERGE pass, ``p2_03b_revision``); without it the ID is the registered one."""

    _require(bool(memory["transaction_log"]), "repair_before_first_frame")
    parts = ("p2_03b", arm) if stage is None else ("p2_03b", arm, stage)
    return opaque_id(memory["transaction_log"][-1]["transaction_id"], *parts, prefix="transaction")


def _sealed_like(memory: Mapping[str, Any], entities: list[dict[str, Any]]) -> dict[str, Any]:
    out = {key: value for key, value in memory.items() if key not in ("entities", "memory_digest")}
    out["entities"] = entities
    out["memory_digest"] = lm.memory_digest(out)
    return lm.validate_memory(out, copy=False)


def execute(memory: Mapping[str, Any], *, splits: Sequence[Mapping[str, Any]], merges: Sequence[Mapping[str, Any]],
            fragments: Mapping[str, Mapping[str, Any]], arm: str, owned: Mapping[str, Sequence[str]] | None = None,
            stage: str | None = None) -> dict[str, Any]:
    """SPLITs then MERGEs on the committed memory (D-021 rules, the P2-02 oracle's field rules).

    SPLIT: the record is closed (its version closed, reopened retracted, evidence kept); one successor per part,
    rebuilt from its own evidence by ``p2_02_oracle.rebuild_entity`` in the closed record's state, ID
    ``opaque_id(transaction, closed, "p2_03b_split", ordinal)``.  MERGE: the younger record folds into the older one
    (``p2_02_oracle.merge_fields``), the survivor's state the best of the two.  Returns ``{"memory", "edits",
    "journal"}``; ``edits`` are in the ``p2_02_errors.analyse_run`` format.

    The two optional arguments serve the revision (``p2_03b_revision``) and leave the registered behaviour as it is
    when omitted.  ``owned`` maps a record to the evidence keys it owns; a SPLIT of a listed record must partition
    exactly those keys (a revived split-closed record also holds, as provenance, evidence its earlier successors own).
    ``stage`` gives a further execution in the same tick its own transaction ID.
    """

    tick = int(memory["tick"])
    transaction = transaction_id(memory, arm=arm, stage=stage)
    entities = {str(e["entity_id"]): e for e in memory["entities"]}
    changed: dict[str, dict[str, Any]] = {}
    removed: set[str] = set()
    edits: list[dict[str, Any]] = []
    journal: list[dict[str, Any]] = []
    ordinal = 0
    for row in splits:
        closed_id = str(row["records"][0])
        _require(closed_id in entities and closed_id not in changed, f"split_record_unavailable:{closed_id}")
        held = {cands.evidence_key(item) for item in entities[closed_id]["evidence"]}
        if owned is not None and closed_id in owned:
            _require({str(k) for k in owned[closed_id]} <= held, f"owned_keys_not_held:{closed_id}")
            held = {str(k) for k in owned[closed_id]}
        given = [str(k) for part in row["parts"] for k in part]
        _require(len(given) == len(set(given)) and set(given) == held, f"split_not_a_partition:{closed_id}")
        closed = lm._entity_for_write(entities[closed_id])
        state = str(closed["state"])
        lm._close_version(closed, tick=tick, transaction_id=transaction)
        closed["state"] = "retracted"
        lm._open_version(closed, tick=tick, transaction_id=transaction, purpose="retract")
        changed[closed_id] = closed
        successors: dict[str, list[str]] = {}
        for part in row["parts"]:
            new_id = opaque_id(transaction, closed_id, "p2_03b_split", ordinal, prefix="entity")
            ordinal += 1
            changed[new_id] = oracle.rebuild_entity(part, fragments, entity_id=new_id, tick=tick, transaction_id=transaction,
                                                    state=state)
            successors[new_id] = sorted(str(k) for k in part)
        edits.append({"kind": "split", "closed": closed_id, "successors": successors})
        journal.append({"tick": tick, "kind": "split", "closed": closed_id, "successors": sorted(successors),
                        "candidate_id": row["candidate_id"], "type": row["type"], "symptoms": list(row["symptoms"])})
    for row in merges:
        older_id, younger_id = (str(r) for r in row["records"])
        _require(older_id in entities and younger_id in entities and older_id not in removed and younger_id not in removed,
                 f"merge_record_unavailable:{row['candidate_id']}")
        survivor = lm._entity_for_write(changed.get(older_id) or entities[older_id])
        source = changed.get(younger_id) or entities[younger_id]
        rank = min(STATE_RANK[str(survivor["state"])], STATE_RANK[str(source["state"])])
        oracle.merge_fields(survivor, source, tick=tick, transaction_id=transaction, state=lm.ENTITY_STATES[rank])
        changed[older_id] = survivor
        removed.add(younger_id)
        edits.append({"kind": "merge", "canonical": older_id, "sources": [younger_id]})
        journal.append({"tick": tick, "kind": "merge", "canonical": older_id, "sources": [younger_id],
                        "candidate_id": row["candidate_id"], "type": row["type"], "symptoms": list(row["symptoms"])})
    if not edits:
        return {"memory": memory, "edits": [], "journal": []}
    merged = {**entities, **changed}
    return {"memory": _sealed_like(memory, [merged[i] for i in sorted(merged) if i not in removed]),
            "edits": edits, "journal": journal}


def recomputed_history(entity: Mapping[str, Any], names: Sequence[str]) -> dict[str, float]:
    """Initialisation (b) of one successor (see the module docstring)."""

    out = {name: 0.0 for name in names}
    _require("matches_since_birth" in out, "history_fields_unexpected")
    out["matches_since_birth"] = float(len({int(item["tick"]) for item in entity["evidence"]}) - 1)
    return out


def history_after(history: Mapping[str, Mapping[str, float]], memory: Mapping[str, Any], journal: Sequence[Mapping[str, Any]],
                  *, initialisation: str, names: Sequence[str]) -> dict[str, dict[str, float]]:
    _require(initialisation in INITIALISATIONS, f"initialisation_unknown:{initialisation}")
    live = sorted(str(e["entity_id"]) for e in memory["entities"])
    splits = [{"kind": "split", "closed": e["closed"], "successors": {s: None for s in e["successors"]}}
              for e in journal if e["kind"] == "split"]
    out = oracle.inherit_history(history, splits, live)
    if initialisation == "b":
        by_id = {str(e["entity_id"]): e for e in memory["entities"]}
        for entry in splits:
            for new_id in entry["successors"]:
                out[new_id] = recomputed_history(by_id[new_id], names)
    return {k: out[k] for k in sorted(out)}


# --------------------------------------------------------------------------
# the arm observer
# --------------------------------------------------------------------------

def masks_teacher_class(base: type, slot: dict[str, Any]) -> type:
    """A subclass of the frozen teacher that keeps the frame's public masks for the observer (call it inside
    ``p2_02_observer.observed_teacher_class``).  It returns the frozen record unchanged."""

    class MasksTeacher(base):  # type: ignore[valid-type, misc]
        def label_frame(self, step: Any, **kwargs: Any) -> Any:
            slot["masks"] = kwargs["masks"]
            slot["fragment_ids"] = [str(f["fragment_id"]) for f in kwargs["cache_frame"]["fragments"]]
            slot["frame_digest"] = str(kwargs["cache_frame"]["frame_digest"])
            return super().label_frame(step, **kwargs)

    MasksTeacher.__name__ = f"P2Masks{base.__name__}"
    return MasksTeacher


class ArmObserver(obs.Observer):
    """The P2 observer with the P2-03b repair (module docstring).  ``scorer`` (learned arms) maps the sealed rows to
    probabilities; ``reading`` (P2-02i) gets each frame's relations and each repair tick's rows."""

    def __init__(self, *, arm: str, dedup_period: int, s1_mode: str, cp: cands.CpTable, masks_slot: dict[str, Any],
                 history_fields: Sequence[str], types: Sequence[str] | None = None, hc_cell: str | None = None,
                 hc_tau: float | None = None, initialisation: str = "a", scorer: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, float]] | None = None,
                 label_rows: bool = True, reading: Any = None) -> None:
        _require(arm in ARMS, f"arm_unknown:{arm}")
        super().__init__(variant="O", dedup_period=dedup_period)
        spec = ARMS[arm]
        self.variant = f"p2_03b:{arm}"
        self.arm = arm
        self.decision = spec["decision"]
        self.types = tuple(types if types is not None else spec["types"] or cands.B1_TYPES)
        _require(spec["types"] is None or set(self.types) == set(spec["types"]), f"arm_types_fixed:{arm}")
        _require(self.decision != "learned" or scorer is not None, "learned_arm_needs_a_scorer")
        _require(self.decision != "teacher" or label_rows, "teacher_arm_needs_labels")
        _require(initialisation in INITIALISATIONS, f"initialisation_unknown:{initialisation}")
        _require((hc_cell is None) == (hc_tau is None), "hc_cell_and_tau_go_together")
        self.s1_mode, self.cp, self.masks_slot = s1_mode, cp, masks_slot
        self.hc_cell, self.hc_tau, self.initialisation = hc_cell, hc_tau, initialisation
        self.history_fields = tuple(history_fields)
        self.scorer, self.label_rows, self.reading = scorer, label_rows, reading
        self.relations: dict[tuple[str, str, str], str] = {}
        self.closed: set[str] = set()
        self.successors: set[str] = set()
        self.excluded_shared: dict[str, set[str]] = {}
        self.sealed: list[dict[str, Any]] = []
        self.labels_by_tick: dict[int, dict[str, Any]] = {}
        self.decisions_by_tick: dict[int, dict[str, Any]] = {}
        self.counts: Counter = Counter()

    def observe(self, step: Mapping[str, Any], record: Mapping[str, Any], **kwargs: Any) -> None:
        slot = self.masks_slot
        receipt = step["receipt"]
        _require(slot.get("frame_digest") == str(receipt["frame_digest"]), "masks_not_of_this_frame")
        masks = slot["masks"]
        frame = cands.frame_relations(slot["frame_digest"], slot["fragment_ids"], masks["masks"])
        self.relations.update(frame)
        if self.reading is not None:
            self.reading.frame(self, tick=int(receipt["tick"]), frame_digest=slot["frame_digest"],
                               fragment_ids=slot["fragment_ids"], relations=frame)
        decisions = receipt["existence"]["decisions"]
        existence = record["existence_labels"]
        for entity_id, decision in decisions.items():
            if decision != "RETRACT" or entity_id not in self.successors:
                continue
            status = existence[entity_id]["status"]
            self.counts["successor_retracts"] += 1
            self.counts["successor_retracts_judged"] += int(status in ("gone", "present"))
            self.counts["successor_false_retracts"] += int(status == "present")
        super().observe(step, record, **kwargs)

    def _repair(self, state: dict[str, Any], tick: int) -> None:
        memory = state["memory"]
        rows = cands.generate(memory, self.fragments, cp=self.cp, relations=self.relations, s1_mode=self.s1_mode,
                              closed=self.closed, types=self.types, hc_cell=self.hc_cell, hc_tau=self.hc_tau)
        previous = self.sealed[-1]["seal"] if self.sealed else None
        self.sealed.append({**cands.seal_rows(previous, tick, rows), "candidates": rows})
        self.counts["candidates"] += len(rows)
        for row in rows:
            self.counts[f"candidates:{row['type']}"] += 1
        excluded = cands.shared_exclusions(memory, closed=self.closed, types=self.types)
        for kind, ids in excluded.items():  # record-ticks; distinct records in ``excluded_shared_key``
            self.counts[f"excluded_shared_key:{kind}"] += len(ids)
            self.excluded_shared.setdefault(kind, set()).update(ids)
        labels = None
        if self.label_rows:  # after the seal
            labels = teacher.label_rows(rows, memory, self.labels)
            misses = teacher.recall_miss(rows, labels, self.ledger, closed=self.closed,
                                         shared=cands.shared_ids(memory))
            self.labels_by_tick[tick] = {"seal": self.sealed[-1]["seal"], "labels": labels, "recall_miss": misses}
        if self.reading is not None:
            self.reading.repair_tick(self, memory=memory, tick=tick, rows=rows)
        probabilities = self.scorer(rows) if self.decision == "learned" and rows else {}
        accepted, score = decide(self.decision, rows, labels=labels, probabilities=probabilities)
        splits, merges = select(rows, accepted, score)
        result = execute(memory, splits=splits, merges=merges, fragments=self.fragments, arm=self.arm)
        self.decisions_by_tick[tick] = {
            "seal": self.sealed[-1]["seal"], "accepted": sorted(accepted),
            "executed": [entry["candidate_id"] for entry in result["journal"]],
            "probabilities": {cid: round(float(p), 6) for cid, p in sorted(probabilities.items())}}
        if not result["edits"]:
            return
        for edit in result["edits"]:
            if edit["kind"] == "split":
                _require(set(self.ledger.record_view(edit["closed"])["keys"])
                         == {k for keys in edit["successors"].values() for k in keys}, f"ledger_differs:{edit['closed']}")
                self.ledger.apply_split(tick, edit["closed"], edit["successors"])
                self.closed.add(edit["closed"])
                self.successors |= set(edit["successors"])
                self.counts["splits"] += 1
            else:
                self.ledger.apply_merge(tick, edit["canonical"], edit["sources"])
                self.counts["merges"] += 1
        self.edits_by_tick[tick] = result["edits"]
        self.journal.extend(result["journal"])
        repaired = result["memory"]
        live = sorted(str(e["entity_id"]) for e in repaired["entities"])
        state["memory"] = repaired
        state["existence_history"] = history_after(state["existence_history"], repaired, result["journal"],
                                                   initialisation=self.initialisation, names=self.history_fields)
        state["surface_points"] = oracle.surface_store_after(state["surface_points"], repaired, self.surface)
        state["arm_state"] = {name: {k: v for k, v in table.items() if k in set(live)} for name, table in state["arm_state"].items()}
        self.repairs_changing_memory += 1

    # -- after the run --------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        """Counts of the run: candidates by type, labels and positives by type, recall_miss summed, executions."""

        positives: Counter = Counter()
        labelled: Counter = Counter()
        types = {row["candidate_id"]: row["type"] for entry in self.sealed for row in entry["candidates"]}
        misses: Counter = Counter()
        for entry in self.labels_by_tick.values():
            for cid, label in entry["labels"].items():
                labelled[types[cid]] += 1
                positives[types[cid]] += int(label["positive"])
            for name, block in entry["recall_miss"].items():
                for field, value in block.items():
                    misses[f"{name}:{field}"] += int(value)
        executed = Counter(e["type"] for e in self.journal)
        agreement: Counter = Counter()
        if self.decision in ("learned", "rule"):
            for tick, decided in self.decisions_by_tick.items():
                labels = (self.labels_by_tick.get(tick) or {}).get("labels") or {}
                accepted = set(decided["accepted"])
                for cid, label in labels.items():
                    kind = types[cid]
                    agreement[f"{kind}:rows"] += 1
                    agreement[f"{kind}:disagree"] += int((cid in accepted) != bool(label["positive"]))
        return {"arm": self.arm, "types": list(self.types), "initialisation": self.initialisation, "s1_mode": self.s1_mode,
                "hc_cell": self.hc_cell, "hc_tau": self.hc_tau, "repair_ticks": len(self.sealed),
                "counts": dict(sorted(self.counts.items())), "labelled": dict(sorted(labelled.items())),
                "positives": dict(sorted(positives.items())), "recall_miss": dict(sorted(misses.items())),
                "executed": dict(sorted(executed.items())), "amortization": dict(sorted(agreement.items())),
                "closed_records": len(self.closed), "successors": len(self.successors),
                "excluded_shared_key": {kind: len(ids) for kind, ids in sorted(self.excluded_shared.items())},
                "last_seal": self.sealed[-1]["seal"] if self.sealed else None}

    def outputs(self) -> dict[str, Any]:
        """The run's sealed candidates, labels and decisions, JSON-ready (written to separate files by the job)."""

        return {"candidates": list(self.sealed),
                "labels": [{"tick": t, **v} for t, v in sorted(self.labels_by_tick.items())],
                "decisions": [{"tick": t, **v} for t, v in sorted(self.decisions_by_tick.items())]}


__all__ = ["ACCEPT_PROBABILITY", "ARMS", "ArmObserver", "DECISIONS", "INITIALISATIONS", "P2ArmsError", "RULE_SPLIT_PRIORITY",
           "SCHEMA_VERSION", "decide", "execute", "history_after", "masks_teacher_class", "recomputed_history", "select",
           "transaction_id"]
