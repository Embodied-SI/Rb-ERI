"""P2-03c-2 (constrained repair): the observers of the ceilings T-P and T-CR.

Registered in docs/DECISIONS.md, "Ruling on 2026-12-08: P2-03c, constrained repair after B1".  Planned: reviewed by
the user before any run (D-059).

Both arms are the revised T-B1 (``p2_03b_revision.RevisedArmObserver``: B1 candidates, the registered teacher,
the ``archived`` closure with the second MERGE pass) with the repair layer of this ruling:

=====  =====================  ==============================================================================
arm    extra candidate rows   what differs from T-B1 under ``archived``
=====  =====================  ==============================================================================
T_P    none                   cannot-links (``p2_03c_constraints.Links``) and the ``veto`` filter on the
                              shared deduplication
T_CR   F, and G if included   the same, and at every repair tick the F rows (one per fold entry) and, on a
                              front end where the M1 rule included G, the G rows (position partitions) are
                              sealed with the registered rows
=====  =====================  ==============================================================================

One repair tick (after the frozen deduplication of that tick, as P2-02):

1. public: the registered rows (``p2_03b_candidates.generate``, unchanged), then the extra rows
   (``p2_03c_candidates``), all sealed together; no label has been read;
2. private: ``p2_03b_teacher.label_rows`` on every sealed row;
3. decision: every teacher-positive row is accepted.  Per record one SPLIT: the largest gain; ties go to the
   registered row, then F, then G, then the smaller candidate ID (implementer's reading: with equal gains T-CR
   executes what T-P would).  MERGE rows by descriptor cosine, greedily and one to one, as B1.
4. execution, archive and the second MERGE pass as ``RevisedArmObserver``; the links and the fold entries follow
   every executed edit.

MERGE execution stays one to one (implementer's reading).  The ruling's execution by connected components is part
of design item 4 (CF), which the M1 line did not build on either front end; it is not implemented.

Transaction IDs keep the base arm's name (``T_B1``), so the IDs of successors are those T-B1 gives.  Consequences
used as integrity checks: T-P ends in T-B1's final memory when no pair is vetoed, and T-CR decides as T-P while no
extra row is accepted.

Example (the split and refold cycle).  Records a (mug) and b (bowl) look alike and lie close.  Tick 4: the
deduplication folds b into a; no registered symptom fires on a (class 0).  T-B1 and T-P offer no row and a stays
conflated.  T-CR offers the F row {bowl} | {mug}; the teacher labels it positive; the SPLIT is executed and the
successors are linked.  Tick 8: the pair of successors passes the deduplication rule; the filter drops it, and
the memory keeps one mug record and one bowl record.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

from identity_revision import p2_02_oracle as oracle
from identity_revision import p2_03b_arms as arms
from identity_revision import p2_03b_candidates as cands
from identity_revision import p2_03b_d_b1 as d_b1
from identity_revision import p2_03b_revision as revision
from identity_revision import p2_03b_teacher as teacher
from identity_revision import p2_03c_candidates as rows_c
from identity_revision import p2_03c_constraints as constraints

SCHEMA_VERSION = "p2-03c-arms-v1"
BASE_ARM = "T_B1"
CLOSURE = "archived"
#: Arm -> the family sets it may run with (T_CR: F, and G where the M1 rule included it).
ARMS: dict[str, tuple[tuple[str, ...], ...]] = {"T_P": ((),), "T_CR": (("F",), ("F", "G"))}
REGISTERED = "registered"
#: Order among one record's accepted SPLIT rows of equal gain.
FAMILY_ORDER = {REGISTERED: 0, "F": 1, "G": 2}


class P2ConstrainedArmsError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2ConstrainedArmsError(code)


def protocol_constants() -> dict[str, Any]:
    """The registered constants, as ``configs/p2/p2_03c_protocol.json`` must state them under ``p2_03c_2``."""

    return {"arms_schema": SCHEMA_VERSION, "base_arm": BASE_ARM, "closure": CLOSURE,
            "persistence": constraints.PERSISTENCE, "constrained_arms": {name: [list(f) for f in sets] for name, sets in ARMS.items()},
            "merge_execution": "one_to_one"}


def validate_protocol(config: Mapping[str, Any]) -> None:
    block = config.get("p2_03c_2") or {}
    differing = sorted(key for key, value in protocol_constants().items() if block.get(key) != value)
    _require(not differing, "p2_03c_2_config_differs:" + ",".join(differing))


def family_of(row: Mapping[str, Any]) -> str:
    return str(row.get("family", REGISTERED))


def decide(rows: Sequence[Mapping[str, Any]], labels: Mapping[str, Mapping[str, Any]]) -> tuple[set[str], dict[str, float]]:
    """(accepted candidate IDs, ordering score per row) of the teacher decision on split and merge rows.  On the
    registered rows it is ``p2_03b_arms.decide("teacher", ...)``, which cannot read symptom ``s4``."""

    accepted: set[str] = set()
    score: dict[str, float] = {}
    for row in rows:
        cid = row["candidate_id"]
        _require(row["type"] in cands.B1_TYPES, f"row_type_not_of_the_base_arm:{cid}")
        _require(cid in labels, f"label_missing:{cid}")
        score[cid] = float(labels[cid]["gain"]) if row["type"] == "split" else float(row["scores"]["f_cosine"])
        if labels[cid]["positive"]:
            accepted.add(cid)
    return accepted, score


def select(rows: Sequence[Mapping[str, Any]], accepted: set[str], score: Mapping[str, float]
           ) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """``p2_03b_arms.select`` with the family order among one record's SPLIT rows of equal score."""

    best: dict[str, Mapping[str, Any]] = {}
    for row in sorted((r for r in rows if r["type"] == "split" and r["candidate_id"] in accepted),
                      key=lambda r: (-score[r["candidate_id"]], FAMILY_ORDER[family_of(r)], r["candidate_id"])):
        best.setdefault(row["records"][0], row)
    splits = [best[rid] for rid in sorted(best)]
    _, merges = arms.select([r for r in rows if r["type"] == "merge" and not set(r["records"]) & set(best)], accepted, score)
    return splits, merges


class ConstrainedArmObserver(revision.RevisedArmObserver):
    """T-P or T-CR (module docstring).  ``veto_slot`` is the slot of ``p2_03c_constraints.install_dedup_veto`` on
    the memory module the run executes; the observer puts its links into it."""

    def __init__(self, *, arm: str, families: Sequence[str], veto_slot: dict[str, Any], **kwargs: Any) -> None:
        _require(arm in ARMS, f"constrained_arm_unknown:{arm}")
        _require(tuple(families) in ARMS[arm], f"families_not_of_the_arm:{arm}:{list(families)}")
        _require(veto_slot.get("links") is None, "veto_slot_already_holds_links")
        super().__init__(variant=CLOSURE, arm=BASE_ARM, **kwargs)
        _require(self.decision == "teacher" and self.closure == CLOSURE and self.ownership is None, "base_arm_unexpected")
        _require(self.reading is None and self.label_rows, "constrained_arm_runs_labelled_without_a_reading_hook")
        self.constrained_arm = arm
        self.variant = f"p2_03c:{arm}"
        self.families = tuple(families)
        self.links = constraints.Links()
        self.folds = constraints.FoldLines()
        self.veto = veto_slot
        self.veto["links"] = self.links
        self.family_of_row: dict[str, str] = {}

    def observe(self, step: Mapping[str, Any], record: Mapping[str, Any], **kwargs: Any) -> None:
        log_record = step["state"]["memory"]["transaction_log"][-1]
        self.links.apply_log_record(log_record)  # the folds of this tick's deduplication, before the repair reads them
        self.folds.apply_log_record(log_record)
        super().observe(step, record, **kwargs)

    def _apply(self, tick: int, edits: Sequence[Mapping[str, Any]]) -> None:
        super()._apply(tick, edits)
        self.links.apply_edits(edits)
        self.folds.apply_edits(tick, edits)

    def _extra_rows(self, tick: int, entities: Mapping[str, Mapping[str, Any]], registered: Sequence[Mapping[str, Any]]
                    ) -> list[dict[str, Any]]:
        """The F rows of the tick and, when included, the G rows, generated as the M1 reading generated them."""

        if not self.families:
            return []
        made = [row for row in rows_c.fold_line_rows(tick, entities, self.folds) if row["family"] == "F"]
        if "G" in self.families:
            taken: dict[str, set] = {}
            firing: set[str] = set()
            for row in [*registered, *made]:
                if row["type"] != "split":
                    continue
                entity_id = str(row["records"][0])
                taken.setdefault(entity_id, set()).add(rows_c.partition_of(row["parts"]))
                if family_of(row) == REGISTERED and set(row["symptoms"]) & set(rows_c.POSITION_SYMPTOMS):
                    firing.add(entity_id)
            for entity_id in sorted(firing):
                record = cands.Record(entities[entity_id], self.fragments, self.cp)
                made.extend(rows_c.position_rows(tick, record, self.fragments, self.relations, s1_mode=self.s1_mode,
                                                 taken=taken[entity_id]))
        return made

    def _repair(self, state: dict[str, Any], tick: int) -> None:
        memory = state["memory"]
        entities = {str(e["entity_id"]): e for e in memory["entities"]}
        _require(set(entities) == set(self.folds.keys), f"fold_lines_differ_from_memory:{tick}")
        self.links.require_live(entities)
        # ---- public: rows and seal ----
        registered = cands.generate(memory, self.fragments, cp=self.cp, relations=self.relations, s1_mode=self.s1_mode,
                                    closed=(), types=self.types, hc_cell=self.hc_cell, hc_tau=self.hc_tau)
        rows = [*registered, *self._extra_rows(tick, entities, registered)]
        _require(len({row["candidate_id"] for row in rows}) == len(rows), f"candidate_id_duplicate:{tick}")
        seal = self._seal(tick, rows, second=False)
        for row in rows:
            self.family_of_row[row["candidate_id"]] = family_of(row)
            self.counts[f"rows:{family_of(row)}:{row['type']}"] += 1
        excluded = cands.shared_exclusions(memory, closed=(), types=self.types)
        for kind, ids in excluded.items():  # zero by construction; counted so the job shows it
            self.counts[f"excluded_shared_key:{kind}"] += len(ids)
            self.excluded_shared.setdefault(kind, set()).update(ids)
        # ---- private, after the seal: labels, decision, execution ----
        labels = teacher.label_rows(rows, memory, self.labels)
        self.labels_by_tick[tick] = {
            "seal": seal, "labels": labels,
            "recall_miss": teacher.recall_miss(rows, labels, self.ledger, closed=(), shared=cands.shared_ids(memory)),
            "merge_misses": revision.merge_misses(rows, self.ledger, memory)}
        for row in rows:
            self.counts[f"positive:{family_of(row)}:{row['type']}"] += int(labels[row["candidate_id"]]["positive"])
        accepted, score = decide(rows, labels)
        splits, merges = select(rows, accepted, score)
        result = arms.execute(memory, splits=splits, merges=merges, fragments=self.fragments, arm=self.arm)
        self.decisions_by_tick[tick] = {"seal": seal, "accepted": sorted(accepted),
                                        "executed": [entry["candidate_id"] for entry in result["journal"]],
                                        "probabilities": {}}
        if not result["edits"]:
            return
        self._apply(tick, result["edits"])
        edits, journal = list(result["edits"]), list(result["journal"])
        closed_now = [edit["closed"] for edit in result["edits"] if edit["kind"] == "split"]
        repaired, taken = revision.archive_closed(result["memory"], closed_now)
        self.archive.update(taken)
        if closed_now:
            repaired, more_edits, more_journal = self._second_pass(repaired, tick, result["edits"])
            edits.extend(more_edits)
            journal.extend(more_journal)
        self.edits_by_tick[tick] = edits
        self.journal.extend(journal)
        live = {str(e["entity_id"]) for e in repaired["entities"]}
        state["memory"] = repaired
        state["existence_history"] = revision.history_after(state["existence_history"], repaired, edits, self.fragments,
                                                            initialisation=self.initialisation, names=self.history_fields)
        state["surface_points"] = oracle.surface_store_after(state["surface_points"], repaired, self.surface)
        state["arm_state"] = {name: {k: v for k, v in table.items() if k in live} for name, table in state["arm_state"].items()}
        self.repairs_changing_memory += 1

    def summary(self) -> dict[str, Any]:
        body = super().summary()
        executed: Counter = Counter()
        for entry in self.journal:
            if entry.get("pass") != 2:
                executed[f"{self.family_of_row[entry['candidate_id']]}:{entry['type']}"] += 1
        families = {}
        for name in (REGISTERED, *self.families):
            families[name] = {kind: {"rows": int(self.counts[f"rows:{name}:{kind}"]),
                                     "positive": int(self.counts[f"positive:{name}:{kind}"]),
                                     "executed": int(executed[f"{name}:{kind}"])}
                              for kind in cands.B1_TYPES if self.counts[f"rows:{name}:{kind}"]}
        body.update({
            "constrained_arm": self.constrained_arm, "families": list(self.families), "first_pass": families,
            "persistence": constraints.PERSISTENCE,
            "links": {"live": len(self.links.pairs), **{name: int(self.links.counts[name]) for name in
                                                       ("written", "inherited", "removed_by_merge", "removed_by_dedup")}},
            "veto": {name: int(self.veto["counts"][name]) for name in ("vetoed_candidates", "vetoed_passing")},
            "fold_entries": {"folds": int(self.folds.folds), "records_with_entries": len(self.folds.entries)},
            "splits_per_lineage": d_b1.splits_per_lineage(self.edits_by_tick)})
        return body


__all__ = ["ARMS", "BASE_ARM", "CLOSURE", "ConstrainedArmObserver", "FAMILY_ORDER", "P2ConstrainedArmsError", "REGISTERED",
           "SCHEMA_VERSION", "decide", "family_of", "protocol_constants", "select", "validate_protocol"]
