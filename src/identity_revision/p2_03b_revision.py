"""P2-03b amendment R1: what happens to a split-closed record, and a second MERGE pass in the tick.

Registered in docs/DECISIONS.md, "Ruling on 2026-12-07: one B1 execution revision round; P2-03b-P amendment R1".
Planned: reviewed by the user before any run (D-059).

D-B1 (LOG-330, LOG-332) read the T-B1 ceiling on both front ends: at the episode end 93.6 % (instance) and 94.2 %
(SAM 2.1) of the misplaced in-scope fragments sit in records the registered candidates cannot reach, because a
split-closed record stays in the memory with its evidence: the frozen runner revives it and it is never a candidate
again (class 1b), and its successors share its evidence keys and get no SPLIT candidate (class 1a).  The revision
changes the executor and the eligibility only.  No symptom constant, teacher rule or gate threshold changes.

Variants (``VARIANTS``; the gate variant is ``archived``, the other is reported beside it):

==========  ======================  ===================================================================================
variant     options of the review   rule
==========  ======================  ===================================================================================
archived    E1 + E4b                A split-closed record leaves the memory the runner reads.  It is kept whole (state
                                    retracted, version chain, evidence) in the observer's archive, as D-021 rule 1
                                    requires; the frozen runner can no longer recall or reactivate it.  Every memory
                                    entity is then an ordinary record, so candidates are generated on the memory as it
                                    is and no record shares an evidence key.
revivable   E2 + E3 + E4a + E4b     The split-closed record stays in the memory and the frozen runner may revive it,
                                    as under the P2-02 oracle.  Candidates are generated on the ownership view
                                    (``Ownership.view``): each entity with the evidence it owns.  A closed record that
                                    was not revived owns nothing and is left out; a revived one enters with the
                                    evidence bound to it since the split; successors share no key with it.
==========  ======================  ===================================================================================

Second MERGE pass (E4b, both variants).  When the tick executed a SPLIT, MERGE candidates are generated again on the
edited memory, restricted to pairs that hold a successor of this tick.  They are sealed (chained after the first
seal), then labelled, decided and executed under their own transaction ID.  The second-pass rows depend on the
first-pass decisions, as the rows of every later tick already do in closed loop; no label is read before the seal.

Ownership (public).  ``p2_02_errors.IdentityLedger`` replayed with no labels tracks, from the transaction log and the
executed edits alone, which evidence each entity owns and which it only keeps as provenance (its shadow).  The view
of an entity with a shadow is rebuilt from the fragments it owns by the frozen executor's own functions
(``p2_02_oracle.rebuild_entity``: evidence, descriptor mean and count, best view, observation count); state, geometry,
last-seen tick and missed count stay as held; the version chain of a revived record starts at the split that closed
it.

Example (variant archived).  Tick 20: record r holds mug x3 and bowl x2 and is split into s1 (mug) and s2 (bowl); r
goes to the archive, the memory holds s1, s2 and an older bowl record b.  Second pass: (b, s2) fires
``never_together``, is sealed, labelled positive and executed, so the bowl is one record at tick 20, not at tick 30.
Tick 23: a mug fragment that the registered executor let the frozen runner bind to the revived r can only reach s1, b
or a new record.

``ArchivingOracleObserver`` is the OG oracle of P2-02 under the ``archived`` rule (ruling item D3): the registered
``p2_02_oracle.repair``, after which the records it closed leave the memory.  It is the OG reference of the gate
variant on P2-dev; the registered OG keeps closed records and is another executor rule.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

from identity_revision import p2_02_errors as errors
from identity_revision import p2_02_observer as obs
from identity_revision import p2_02_oracle as oracle
from identity_revision import p2_03b_arms as arms
from identity_revision import p2_03b_candidates as cands
from identity_revision import p2_03b_teacher as teacher
from vsmt import lean_memory as lm
from vsmt.lean_geometry import centroid_distance, cosine_similarity

SCHEMA_VERSION = "p2-03b-revision-v1"
VARIANTS: dict[str, dict[str, Any]] = {
    "archived": {"closure": "archived", "second_merge_pass": True, "options": ["E1", "E4b"]},
    "revivable": {"closure": "revivable", "second_merge_pass": True, "options": ["E2", "E3", "E4a", "E4b"]},
}
GATE_VARIANT = "archived"
#: The revision concerns the B1 candidate types; the HC arms are not revised.
ARMS = ("rule", "B1", "T_B1")
ORACLE_ARM = "OG"
SECOND_PASS_STAGE = "merge_pass_2"
SECOND_PASS_TYPES = ("merge",)
#: Why the pair (canonical lineage, lineage) of a needed MERGE is not a candidate (``merge_condition``).
MERGE_CONDITIONS = ("cosine_below_min", "shared_frame", "centroid_beyond_max", "symptom_present")
LINEAGES = ("original", "successor", "revived")


class P2RevisionError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2RevisionError(code)


def protocol_constants() -> dict[str, Any]:
    """The registered constants, as ``configs/p2/p2_03b_revision.json`` must state them under ``revision``."""

    return {"schema_version": SCHEMA_VERSION, "variants": {name: dict(spec) for name, spec in VARIANTS.items()},
            "gate_variant": GATE_VARIANT, "arms": list(ARMS), "oracle_arm": ORACLE_ARM,
            "second_pass_types": list(SECOND_PASS_TYPES), "merge_conditions": list(MERGE_CONDITIONS)}


def validate_protocol(config: Mapping[str, Any]) -> None:
    block = config.get("revision") or {}
    expected = protocol_constants()
    differing = sorted(name for name in expected if block.get(name) != expected[name])
    _require(not differing, "revision_config_differs:" + ",".join(differing))


# --------------------------------------------------------------------------
# the archive (variant archived)
# --------------------------------------------------------------------------

def _sealed_like(memory: Mapping[str, Any], entities: list[dict[str, Any]]) -> dict[str, Any]:
    out = {key: value for key, value in memory.items() if key not in ("entities", "memory_digest")}
    out["entities"] = entities
    out["memory_digest"] = lm.memory_digest(out)
    return lm.validate_memory(out, copy=False)


def archive_closed(memory: Mapping[str, Any], closed: Iterable[str]) -> tuple[Mapping[str, Any], dict[str, dict[str, Any]]]:
    """(the memory without the named entities, sealed and validated; the entities taken out, by ID).

    The entities are the records a SPLIT of this tick closed: state retracted, version chain and evidence complete.
    Nothing of them is changed or dropped; they are no longer in the list the frozen runner reads.
    """

    shut = {str(c) for c in closed}
    if not shut:
        return memory, {}
    taken = {str(e["entity_id"]): e for e in memory["entities"] if str(e["entity_id"]) in shut}
    _require(set(taken) == shut, f"archive_of_unknown_record:{sorted(shut - set(taken))[:1]}")
    _require(all(e["state"] == "retracted" for e in taken.values()), "archive_of_open_record")
    kept = [e for e in memory["entities"] if str(e["entity_id"]) not in shut]
    return _sealed_like(memory, kept), taken


def memory_with_archive(memory: Mapping[str, Any], archive: Mapping[str, Mapping[str, Any]]) -> Mapping[str, Any]:
    """The final memory with the archived records beside it, for ``IdentityLedger.check_against`` only (which expects
    every split-closed entity, with exactly the evidence it held when it was closed)."""

    if not archive:
        return memory
    live = {str(e["entity_id"]) for e in memory["entities"]}
    _require(not (live & set(archive)), "archived_record_in_memory")
    return {**memory, "entities": [*memory["entities"], *(archive[i] for i in sorted(archive))]}


def compact_ledger(ledger: errors.IdentityLedger) -> None:
    """Drop exact duplicates from each live record's ``events`` and ``births`` (engineering, 2026-12-08).

    ``IdentityLedger.apply_split`` copies the lineage's events (and births) to every successor and ``_fold``
    concatenates both lists.  Under the second MERGE pass a successor merges again in the tick of its split, so a
    lineage split and re-merged at every repair doubles its lists each time; on P2-dev train-06806 the job grew from
    0.7 GiB to over 10 GiB within five repairs.  The ledger reads these lists only through their first element
    (``first_event``: the least event; ``first_birth_tick``: the least tick; a successor keeps the births of its
    plurality instance and the first of them names the BIRTH subtype), so removing exact duplicates while keeping the
    order of the first occurrences changes no reading.  ``p2_02_errors`` is not changed (its bytes are guarded).
    """

    for record in ledger.records.values():
        if len(record.events) > 1:
            record.events = sorted(set(record.events))
        if len(record.births) > 1:
            seen: set[tuple[tuple[str, Any], ...]] = set()
            kept = []
            for birth in record.births:
                key = tuple(sorted((str(k), v) for k, v in birth.items()))
                if key not in seen:
                    seen.add(key)
                    kept.append(birth)
            record.births = kept


class CompactingLedger(errors.IdentityLedger):
    """``IdentityLedger`` that applies ``compact_ledger`` at every ``close_tick`` (engineering, 2026-12-08)."""

    def close_tick(self, tick: int) -> None:
        compact_ledger(self)
        super().close_tick(tick)


def analyse_compacting(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """``p2_02_errors.analyse_run`` with its replay ledger compacted at every tick (engineering, 2026-12-08).

    ``analyse_run`` replays the whole run on a fresh ledger after the episode, and that replay repeats the doubling
    ``compact_ledger`` removes during the run (the second failure on westc: train-00624 reached 17 GiB in the replay
    after a run that had stayed near 1 GiB).  ``p2_02_errors`` is not edited; the module's ledger class is swapped for
    the duration of the call and restored afterwards.  No reading changes (``compact_ledger``).
    """

    original = errors.IdentityLedger
    errors.IdentityLedger = CompactingLedger
    try:
        return errors.analyse_run(*args, **kwargs)
    finally:
        errors.IdentityLedger = original


# --------------------------------------------------------------------------
# ownership (variant revivable)
# --------------------------------------------------------------------------

class Ownership:
    """Public: the evidence each memory entity owns, from the transaction log and the executed edits (no label)."""

    def __init__(self) -> None:
        self.ledger = errors.IdentityLedger({})
        self.closed_at: dict[str, int] = {}

    def apply_log_record(self, record: Mapping[str, Any]) -> None:
        self.ledger.apply_log_record(record, recall=None)

    def apply_edits(self, tick: int, edits: Sequence[Mapping[str, Any]]) -> None:
        for edit in edits:
            if edit["kind"] == "split":
                self.ledger.apply_split(tick, str(edit["closed"]), edit["successors"])
                self.closed_at[str(edit["closed"])] = int(tick)
            else:
                self.ledger.apply_merge(tick, str(edit["canonical"]), [str(s) for s in edit["sources"]])
        compact_ledger(self.ledger)

    def owned(self, entity_id: str) -> list[str]:
        """Own evidence keys of a live record (a closed record that was not revived is not live)."""

        _require(entity_id in self.ledger.records, f"record_owns_nothing:{entity_id}")
        return sorted(self.ledger.records[entity_id].keys)

    def view(self, memory: Mapping[str, Any], fragments: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        """``{"tick", "entities"}`` as candidate generation reads the memory under ``revivable`` (module docstring)."""

        entities = []
        for entity in memory["entities"]:
            entity_id = str(entity["entity_id"])
            if entity_id in self.ledger.closed:
                continue
            _require(entity_id in self.ledger.records, f"memory_entity_unknown_to_ownership:{entity_id}")
            record = self.ledger.records[entity_id]
            if not record.shadow:
                entities.append(entity)
                continue
            entities.append(owned_entity(entity, sorted(record.keys), fragments, since=self.closed_at.get(entity_id)))
        return {"tick": int(memory["tick"]), "entities": entities}


def owned_entity(entity: Mapping[str, Any], keys: Sequence[str], fragments: Mapping[str, Mapping[str, Any]], *,
                 since: int | None) -> dict[str, Any]:
    """The view of an entity that also holds provenance: rebuilt from the evidence it owns (module docstring).
    ``since`` is the tick of the split that closed it, when it is a revived record."""

    last = entity["versions"][-1]
    rebuilt = oracle.rebuild_entity(keys, fragments, entity_id=str(entity["entity_id"]), tick=int(last["opened_at"]),
                                    transaction_id=str(last["opening_transaction"]), state="active")
    view = dict(entity)
    for name in ("evidence", "descriptor_mean", "descriptor_count", "best_view_descriptor", "best_view_pixel_count",
                 "observation_count"):
        view[name] = rebuilt[name]
    if since is not None:
        view["versions"] = [v for v in entity["versions"] if int(v["opened_at"]) >= int(since)]
        _require(bool(view["versions"]), f"revived_record_without_version:{entity['entity_id']}")
    return view


# --------------------------------------------------------------------------
# readings after the seal (private)
# --------------------------------------------------------------------------

def merge_condition(canonical: Mapping[str, Any], other: Mapping[str, Any]) -> str:
    """Which registered MERGE condition the pair fails (P2-03b-P item 5), in the order the generator tests them."""

    if cosine_similarity(canonical["descriptor_mean"], other["descriptor_mean"]) < cands.MERGE_COSINE_MIN:
        return "cosine_below_min"
    if oracle.merge_symptoms(canonical, other):
        return "symptom_present"
    frames = {str(item["frame_digest"]) for item in canonical["evidence"]}
    if frames & {str(item["frame_digest"]) for item in other["evidence"]}:
        return "shared_frame"
    _require(centroid_distance(canonical, other) > cands.MERGE_CENTROID_MAX_M, "merge_condition_unexplained")
    return "centroid_beyond_max"


def merge_misses(rows: Sequence[Mapping[str, Any]], ledger: errors.IdentityLedger, public: Mapping[str, Any]) -> dict[str, int]:
    """For every lineage the P2-02 oracle would merge that no sealed merge row pairs with another lineage of its
    instance (the ``merge_recall_miss`` of ``p2_03b_teacher.recall_miss``): the condition its pair with the canonical
    lineage fails.  ``public`` is the memory the rows were generated from."""

    entities = {str(e["entity_id"]): e for e in public["entities"]}
    pairs = {frozenset(map(str, row["records"])) for row in rows if row["type"] == "merge"}
    out: Counter = Counter()
    for _, lineages in oracle.merge_groups(ledger).items():
        for rid in lineages[1:]:
            if any(frozenset((rid, other)) in pairs for other in lineages if other != rid):
                continue
            _require(rid in entities and lineages[0] in entities, f"lineage_not_in_public_memory:{rid}")
            out[merge_condition(entities[lineages[0]], entities[rid])] += 1
    return {name: out[name] for name in MERGE_CONDITIONS if out[name]}


def history_after(history: Mapping[str, Mapping[str, float]], memory: Mapping[str, Any], edits: Sequence[Mapping[str, Any]],
                  fragments: Mapping[str, Mapping[str, Any]], *, initialisation: str, names: Sequence[str]
                  ) -> dict[str, dict[str, float]]:
    """Existence history after the tick's edits (P2-03b-P item 8), for an edit list in which a successor may already
    have been merged again.  (a): ``p2_02_oracle.inherit_history``.  (b): a successor that is still a memory entity
    starts from the evidence of its own part, as ``p2_03b_arms.recomputed_history``; a MERGE survivor keeps its own."""

    _require(initialisation in arms.INITIALISATIONS, f"initialisation_unknown:{initialisation}")
    live = {str(e["entity_id"]) for e in memory["entities"]}
    splits = [edit for edit in edits if edit["kind"] == "split"]
    out = oracle.inherit_history(history, splits, sorted(live))
    if initialisation == "b":
        _require("matches_since_birth" in names, "history_fields_unexpected")
        for edit in splits:
            for new_id, keys in edit["successors"].items():
                if new_id not in live:
                    continue
                out[new_id] = {name: 0.0 for name in names}
                out[new_id]["matches_since_birth"] = float(len({int(fragments[str(k)]["tick"]) for k in keys}) - 1)
    return {k: out[k] for k in sorted(out)}


# --------------------------------------------------------------------------
# the revised arm observer
# --------------------------------------------------------------------------

class RevisedArmObserver(arms.ArmObserver):
    """``p2_03b_arms.ArmObserver`` with the repair of one revision variant (module docstring).

    Outputs keep the registered layout.  A second pass adds one sealed entry with ``"pass": 2`` after the tick's first
    entry, and a ``second_pass`` block in the tick's labels and decisions.  The tick's labels also carry
    ``merge_misses`` (``merge_misses``)."""

    def __init__(self, *, variant: str, **kwargs: Any) -> None:
        _require(variant in VARIANTS, f"revision_variant_unknown:{variant}")
        super().__init__(**kwargs)
        _require(self.arm in ARMS, f"arm_not_revised:{self.arm}")
        spec = VARIANTS[variant]
        self.revision = variant
        self.closure = spec["closure"]
        self.second_pass = bool(spec["second_merge_pass"])
        self.variant = f"p2_03b:{self.arm}:{variant}"
        self.archive: dict[str, dict[str, Any]] = {}
        self.ownership = Ownership() if self.closure == "revivable" else None

    # -- the memory candidate generation reads ------------------------------------

    def public(self, memory: Mapping[str, Any]) -> Mapping[str, Any]:
        return memory if self.ownership is None else self.ownership.view(memory, self.fragments)

    def observe(self, step: Mapping[str, Any], record: Mapping[str, Any], **kwargs: Any) -> None:
        if self.ownership is not None:  # before the repair of this tick reads it
            self.ownership.apply_log_record(step["state"]["memory"]["transaction_log"][-1])
        super().observe(step, record, **kwargs)

    # -- one pass: seal, then labels, decision and execution ------------------------

    def _seal(self, tick: int, rows: list[dict[str, Any]], *, second: bool) -> str:
        previous = self.sealed[-1]["seal"] if self.sealed else None
        entry = {**cands.seal_rows(previous, tick, rows), "candidates": rows}
        if second:
            entry["pass"] = 2
        self.sealed.append(entry)
        prefix = "second_pass_candidates" if second else "candidates"
        self.counts[prefix] += len(rows)
        for row in rows:
            self.counts[f"{prefix}:{row['type']}"] += 1
        return entry["seal"]

    def _decide(self, rows: Sequence[Mapping[str, Any]], labels: Mapping[str, Any] | None
                ) -> tuple[set[str], dict[str, float], dict[str, float]]:
        probabilities = self.scorer(rows) if self.decision == "learned" and rows else {}
        accepted, score = arms.decide(self.decision, rows, labels=labels, probabilities=probabilities)
        return accepted, score, {cid: round(float(p), 6) for cid, p in sorted(probabilities.items())}

    def _apply(self, tick: int, edits: Sequence[Mapping[str, Any]]) -> None:
        for edit in edits:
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
        compact_ledger(self.ledger)
        if self.ownership is not None:
            self.ownership.apply_edits(tick, edits)

    def _repair(self, state: dict[str, Any], tick: int) -> None:
        memory = state["memory"]
        public = self.public(memory)
        rows = cands.generate(public, self.fragments, cp=self.cp, relations=self.relations, s1_mode=self.s1_mode,
                              closed=(), types=self.types, hc_cell=self.hc_cell, hc_tau=self.hc_tau)
        seal = self._seal(tick, rows, second=False)
        excluded = cands.shared_exclusions(public, closed=(), types=self.types)
        for kind, ids in excluded.items():  # zero by construction; counted so the job shows it
            self.counts[f"excluded_shared_key:{kind}"] += len(ids)
            self.excluded_shared.setdefault(kind, set()).update(ids)
        labels = None
        if self.label_rows:  # after the seal
            labels = teacher.label_rows(rows, public, self.labels)
            misses = teacher.recall_miss(rows, labels, self.ledger, closed=(), shared=cands.shared_ids(public))
            self.labels_by_tick[tick] = {"seal": seal, "labels": labels, "recall_miss": misses,
                                         "merge_misses": merge_misses(rows, self.ledger, public)}
        if self.reading is not None:
            self.reading.repair_tick(self, memory=memory, tick=tick, rows=rows)
        accepted, score, probabilities = self._decide(rows, labels)
        splits, merges = arms.select(rows, accepted, score)
        owned = None if self.ownership is None else {row["records"][0]: self.ownership.owned(row["records"][0])
                                                     for row in splits}
        result = arms.execute(memory, splits=splits, merges=merges, fragments=self.fragments, arm=self.arm, owned=owned)
        self.decisions_by_tick[tick] = {"seal": seal, "accepted": sorted(accepted),
                                        "executed": [entry["candidate_id"] for entry in result["journal"]],
                                        "probabilities": probabilities}
        if not result["edits"]:
            return
        self._apply(tick, result["edits"])
        edits, journal = list(result["edits"]), list(result["journal"])
        repaired = result["memory"]
        closed_now = [edit["closed"] for edit in result["edits"] if edit["kind"] == "split"]
        if self.closure == "archived":
            repaired, taken = archive_closed(repaired, closed_now)
            self.archive.update(taken)
        if self.second_pass and closed_now:
            repaired, more_edits, more_journal = self._second_pass(repaired, tick, result["edits"])
            edits.extend(more_edits)
            journal.extend(more_journal)
        self.edits_by_tick[tick] = edits
        self.journal.extend(journal)
        live = {str(e["entity_id"]) for e in repaired["entities"]}
        state["memory"] = repaired
        state["existence_history"] = history_after(state["existence_history"], repaired, edits, self.fragments,
                                                   initialisation=self.initialisation, names=self.history_fields)
        state["surface_points"] = oracle.surface_store_after(state["surface_points"], repaired, self.surface)
        state["arm_state"] = {name: {k: v for k, v in table.items() if k in live} for name, table in state["arm_state"].items()}
        self.repairs_changing_memory += 1

    def _second_pass(self, memory: Mapping[str, Any], tick: int, first_edits: Sequence[Mapping[str, Any]]
                     ) -> tuple[Mapping[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
        """MERGE candidates on the memory after the tick's first execution, for pairs holding a successor of this
        tick: sealed, then labelled, decided (one to one, by score) and executed."""

        fresh = {str(s) for edit in first_edits if edit["kind"] == "split" for s in edit["successors"]}
        public = self.public(memory)
        rows = [row for row in cands.generate(public, self.fragments, cp=self.cp, relations=self.relations,
                                              s1_mode=self.s1_mode, closed=(), types=SECOND_PASS_TYPES)
                if fresh & set(map(str, row["records"]))]
        seal = self._seal(tick, rows, second=True)
        self.counts["second_pass_ticks"] += 1
        labels = None
        if self.label_rows:  # after the seal
            labels = teacher.label_rows(rows, public, self.labels)
            self.labels_by_tick[tick]["second_pass"] = {"seal": seal, "labels": labels}
        accepted, score, probabilities = self._decide(rows, labels)
        _, merges = arms.select(rows, accepted, score)
        result = arms.execute(memory, splits=[], merges=merges, fragments=self.fragments, arm=self.arm,
                              stage=SECOND_PASS_STAGE)
        journal = [{**entry, "pass": 2} for entry in result["journal"]]
        self.decisions_by_tick[tick]["second_pass"] = {
            "seal": seal, "accepted": sorted(accepted), "executed": [entry["candidate_id"] for entry in journal],
            "probabilities": probabilities}
        self._apply(tick, result["edits"])
        self.counts["second_pass_merges"] += len(result["edits"])
        return result["memory"], list(result["edits"]), journal

    # -- after the run --------------------------------------------------------

    def analyse(self, transaction_log: Sequence[Mapping[str, Any]], *, open_loop: bool = False) -> dict[str, Any]:
        """``analyse_run`` of the closed loop; the ledger is checked against the final memory and the archive."""

        _require(not open_loop, "revised_arm_has_no_open_loop")
        return analyse_compacting(
            transaction_log, labels=self.labels, totals=self.totals, recall_by_tick=self.recall_births,
            oracle_edits_by_tick=self.edits_by_tick, continuity_events=self.events, pre_move_keys=self.pre_move_keys,
            max_pre_move_pixels=self.max_pre_move_pixels, final_memory=memory_with_archive(self.final_memory, self.archive))

    def summary(self) -> dict[str, Any]:
        body = super().summary()
        labelled, positive, executed, conditions = Counter(), Counter(), Counter(), Counter()
        for entry in self.labels_by_tick.values():
            conditions.update(entry["merge_misses"])
            for label in (entry.get("second_pass") or {}).get("labels", {}).values():
                labelled["merge"] += 1
                positive["merge"] += int(label["positive"])
        for entry in self.journal:
            if entry.get("pass") == 2:
                executed[entry["type"]] += 1
        body.update({
            "revision": self.revision, "closure": self.closure, "archived_records": len(self.archive),
            "revivals": None if self.ownership is None else int(self.ownership.ledger.revivals),
            "second_pass": {"ticks": int(self.counts["second_pass_ticks"]),
                            "candidates": int(self.counts["second_pass_candidates"]),
                            "labelled": dict(sorted(labelled.items())), "positives": dict(sorted(positive.items())),
                            "executed": dict(sorted(executed.items()))},
            "merge_misses": {name: conditions[name] for name in MERGE_CONDITIONS}})
        return body


# --------------------------------------------------------------------------
# OG under the archived rule
# --------------------------------------------------------------------------

class ArchivingOracleObserver(obs.Observer):
    """The P2-02 observer of variant OG whose repair archives the records it closes (module docstring).  It has the
    attributes ``ops/p2/p2_03b_job.py`` reads of an arm observer; it generates no candidate."""

    arm = ORACLE_ARM
    types: tuple[str, ...] = ()

    def __init__(self, *, dedup_period: int, history_fields: Sequence[str], initialisation: str = "a") -> None:
        _require(initialisation in arms.INITIALISATIONS, f"initialisation_unknown:{initialisation}")
        super().__init__(variant="OG", dedup_period=dedup_period)
        self.revision = "archived"
        self.initialisation = initialisation
        self.history_fields = tuple(history_fields)
        self.archive: dict[str, dict[str, Any]] = {}
        self.counts: Counter = Counter()

    def _repair(self, state: dict[str, Any], tick: int) -> None:
        memory = state["memory"]
        result = oracle.repair(memory, self.ledger, variant="OG", fragments=self.fragments, partition_of=self.partition)
        if result["edits"]:
            compact_ledger(self.ledger)
            self.edits_by_tick[tick] = result["edits"]
            self.journal.extend(result["journal"])
        repaired = result["memory"]
        if repaired is memory:
            return
        repaired, taken = archive_closed(repaired, [e["closed"] for e in result["edits"] if e["kind"] == "split"])
        self.archive.update(taken)
        for edit in result["edits"]:
            self.counts["splits" if edit["kind"] == "split" else "merges"] += 1
        live = {str(e["entity_id"]) for e in repaired["entities"]}
        state["memory"] = repaired
        state["existence_history"] = history_after(state["existence_history"], repaired, result["edits"], self.fragments,
                                                   initialisation=self.initialisation, names=self.history_fields)
        state["surface_points"] = oracle.surface_store_after(state["surface_points"], repaired, self.surface)
        state["arm_state"] = {name: {k: v for k, v in table.items() if k in live} for name, table in state["arm_state"].items()}
        self.repairs_changing_memory += 1

    def analyse(self, transaction_log: Sequence[Mapping[str, Any]], *, open_loop: bool = False) -> dict[str, Any]:
        _require(not open_loop, "archiving_oracle_has_no_open_loop")
        return analyse_compacting(
            transaction_log, labels=self.labels, totals=self.totals, recall_by_tick=self.recall_births,
            oracle_edits_by_tick=self.edits_by_tick, continuity_events=self.events, pre_move_keys=self.pre_move_keys,
            max_pre_move_pixels=self.max_pre_move_pixels, final_memory=memory_with_archive(self.final_memory, self.archive))

    def summary(self) -> dict[str, Any]:
        return {"arm": self.arm, "revision": self.revision, "closure": "archived", "initialisation": self.initialisation,
                "counts": dict(sorted(self.counts.items())), "archived_records": len(self.archive)}

    def outputs(self) -> dict[str, Any]:
        return {"candidates": [], "labels": [], "decisions": []}


def observer(revision: Mapping[str, Any], **kwargs: Any) -> obs.Observer:
    """The observer of a job spec that names a revision: ``{"variant": "archived" | "revivable"}``.  ``kwargs`` are
    the arguments ``ops/p2/p2_03b_job.py`` gives ``p2_03b_arms.ArmObserver``."""

    variant = str(revision["variant"])
    _require(variant in VARIANTS, f"revision_variant_unknown:{variant}")
    if kwargs["arm"] == ORACLE_ARM:
        _require(variant == "archived", "oracle_runs_under_the_archived_rule_only")
        return ArchivingOracleObserver(dedup_period=kwargs["dedup_period"], history_fields=kwargs["history_fields"],
                                       initialisation=kwargs.get("initialisation", "a"))
    return RevisedArmObserver(variant=variant, **kwargs)


__all__ = ["ARMS", "ArchivingOracleObserver", "GATE_VARIANT", "LINEAGES", "MERGE_CONDITIONS", "ORACLE_ARM", "Ownership",
           "CompactingLedger", "P2RevisionError", "RevisedArmObserver", "SCHEMA_VERSION", "SECOND_PASS_STAGE",
           "SECOND_PASS_TYPES", "VARIANTS", "analyse_compacting", "archive_closed", "compact_ledger", "history_after",
           "memory_with_archive", "merge_condition", "merge_misses", "observer",
           "owned_entity", "protocol_constants", "validate_protocol"]
