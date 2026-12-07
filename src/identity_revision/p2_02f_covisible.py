"""P2-02f on P2-dev: co-visible duplicate record pairs of the frozen SAM 2.1 memory, as a pure core.

Descriptive (task of 2026-12-07, option (c): check on P2-dev whether the validation reading of P2-02f, LOG-326, holds
before choosing between keeping P2-03b's ``merge`` candidate (a) and adding a merge symptom (b)).  P2-dev, SAM 2.1
front end, seed 7, frozen memory only (the P2-03b ``p2-02i`` observe jobs; P2-dev has no O or OG runs).  Nothing here
sets a threshold.  Nothing in this module reads a file; ``ops/p2/p2_02f_job.py`` feeds it.

Terms.

- Co-visible pair: two memory records that, at one tick, each receive a piece of one label (P2-02f piece groups,
  ``p2_02f_pieces.frame_groups``).  Both then hold evidence of that frame, so ``never_together``
  (``p2_02_oracle.merge_symptoms``) can never fire on them again.  Two populations:
  - ``carrier``: both pieces were bound (BIND or REACTIVATE) into records whose strict-majority label was the pieces'
    label before the tick (piece outcome ``carrier``; the ``several_to_carriers`` groups of P2-02f);
  - ``any``: both pieces went into a record by any fragment atom (BIND, REACTIVATE or BIRTH), whatever it carried.
    ``carrier`` pairs are ``any`` pairs too.
  A pair is the unordered pair of record IDs of the log; its first tick is the first tick at which it is co-visible in
  that population, and its shape is the relation of its two pieces there (``nested`` with the P2-02f size-ratio bin,
  else the relation name).
- Memory states, replayed from the history log as the frozen executor sets them (``lean_memory``): BIRTH opens an
  active record (birth tick = the tick); BIND and REACTIVATE attach the fragment (REACTIVATE also makes it active);
  RETRACT makes it retracted; ``post_maintenance.dormancy`` makes active records dormant; each deduplication fold keeps
  the canonical, active if either record was, with the later last-seen tick.  The descriptor mean is the mean of the
  record's attached descriptors (the frozen running blend by count is that mean); a descriptor is the fragment's
  projected F, ``reid_projection:vitb14``, as the runner computes it.
- At every repair tick (tick divisible by the deduplication period, after that tick's folds, the memory P2-03b's
  ``merge`` candidates read), for every pair whose two records both exist: the descriptor-mean cosine and the
  ``reborn`` test of ``merge_symptoms`` (one record retracted or dormant, the other born after it was last seen,
  cosine >= 0.6).  From the first tick on, the state test cannot hold (both are last seen at or after that tick, both
  were born at or before it); a replay in which it does fails the ``reborn_after_first_tick`` check.
- Per pair: ``reborn_could_fire`` (at some repair tick), ``reborn_state`` (the state test alone, at any cosine), the
  cosine at the first repair tick at or after the first tick (``none`` when the pair ends before one), whether it
  passes the 0.6 gate (``gate``: pass, below, none), and its fate: ``folded_together`` (a deduplication fold of the
  two), ``folded_elsewhere`` (one is folded into a third record) or ``alive_at_end``.

Checks (every one must hold; ``checks_passed``): every logged deduplication cosine is reproduced from the replayed
descriptor means within ``DEDUP_COSINE_TOLERANCE`` (this checks the descriptors and the replay); every atom is legal for
the replayed state (``lean_memory.STATE_ALLOWED_ATOMS``); dormancy only takes active records; folds only take active or
dormant records, the canonical born no later than the folded record; no fragment of an atom lacks a descriptor;
``reborn_after_first_tick`` is 0.

Example.  Tick 1: fragments m0 and m1 of a mug (m1 nested in m0) are born as e1 and e2 (an ``any`` pair, first tick 1).
Tick 2: e1 carries the mug and e2 carries it too; m0 binds into e1 and m1 into e2 (a ``carrier`` pair, first tick 2).
With period 2 the repair tick 2 reads the cosine of the two descriptor means; if no fold ever joins them the pair is
``alive_at_end``.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from identity_revision import p2_02_errors as errors
from identity_revision import p2_02_oracle as oracle
from identity_revision import p2_02f_pieces as pieces
from vsmt import lean_memory as lm

SCHEMA_VERSION = "p2-02f-covisible-v1"
POPULATIONS = ("carrier", "any")
FATES = ("folded_together", "folded_elsewhere", "alive_at_end")
MERGE_COSINE_MIN = oracle.OG_SYMPTOMS["merge_cosine_min"]
#: Descriptor-mean cosine at the first repair tick (exclusive upper bounds); 0.6 is the frozen merge gate.
COSINE_BINS = ((0.3, "<0.3"), (MERGE_COSINE_MIN, "0.3-0.6"), (0.8, "0.6-0.8"), (None, ">=0.8"))
DEDUP_COSINE_TOLERANCE = 1e-6
BIND_ATOMS = pieces.BIND_ATOMS
CHECK_COUNTERS = ("illegal_atoms", "dormancy_not_active", "dedup_not_eligible", "dedup_canonical_born_later",
                  "missing_descriptors", "dedup_cosine_mismatch", "reborn_after_first_tick")


class P2CovisibleError(ValueError):
    pass


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2CovisibleError(code)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """``lean_geometry.cosine_similarity`` on vectors: -1 for a zero vector, clipped to [-1, 1]."""

    norm = float(np.linalg.norm(a)) * float(np.linalg.norm(b))
    return -1.0 if norm == 0.0 else max(-1.0, min(1.0, float(np.dot(a, b)) / norm))


def cosine_bin(value: float | None) -> str:
    if value is None:
        return "none"
    return next(name for upper, name in COSINE_BINS if upper is None or value < upper)


# --------------------------------------------------------------------------
# the frozen memory's record states, replayed from the history log
# --------------------------------------------------------------------------

class MemoryStates:
    """Record state, birth tick, last-seen tick and descriptor sum of every live record of the frozen memory."""

    def __init__(self, descriptors: Mapping[str, Sequence[float]]) -> None:
        self.descriptors = descriptors
        self.records: dict[str, dict[str, Any]] = {}
        self.ever: set[str] = set()
        self.folds: list[tuple[int, str, str]] = []          # (tick, canonical, folded)
        self.checks: dict[str, Any] = {name: 0 for name in CHECK_COUNTERS}
        self.checks.update({"dedup_cosines_checked": 0, "dedup_cosine_max_error": 0.0})

    def _vector(self, key: str) -> np.ndarray | None:
        vector = self.descriptors.get(key)
        if vector is None:
            self.checks["missing_descriptors"] += 1
            return None
        return np.asarray(vector, dtype=np.float64)

    def _attach(self, record: dict[str, Any], key: str, tick: int) -> None:
        vector = self._vector(key)
        if vector is not None:
            record["sum"] = vector.copy() if record["sum"] is None else record["sum"] + vector
            record["count"] += 1
        record["last_seen_tick"] = tick

    def mean(self, entity_id: str) -> np.ndarray:
        record = self.records[entity_id]
        _require(record["count"] > 0, f"record_without_descriptor:{entity_id}")
        return record["sum"] / record["count"]

    def cosine(self, a: str, b: str) -> float:
        return cosine(self.mean(a), self.mean(b))

    def reborn_state(self, a: str, b: str) -> bool:
        """The state half of ``merge_symptoms``' ``reborn``: one retracted or dormant, the other born after it was last seen."""

        x, y = self.records[a], self.records[b]
        return any(old["state"] in ("retracted", "dormant") and new["birth_tick"] > old["last_seen_tick"]
                   for old, new in ((x, y), (y, x)))

    def apply(self, record: Mapping[str, Any]) -> list[tuple[int, str, str]]:
        """One tick of the log: atoms in order, dormancy, then the deduplication folds.  Returns the tick's folds."""

        tick = int(record["tick"])
        digest = str(record["frame_digest"])
        for op in record["operations"]:
            atom = str(op["atom"])
            entity_id = str(op["entity_id"])
            if atom == "BIRTH":
                _require(entity_id not in self.ever, f"record_id_reused:{entity_id}")
                self.ever.add(entity_id)
                born = self.records[entity_id] = {"state": "active", "birth_tick": tick, "last_seen_tick": tick,
                                                  "sum": None, "count": 0}
                self._attach(born, errors.evidence_key(digest, str(op["fragment_id"])), tick)
                continue
            _require(entity_id in self.records, f"atom_on_unknown_record:{entity_id}")
            target = self.records[entity_id]
            if atom not in lm.STATE_ALLOWED_ATOMS[target["state"]]:
                self.checks["illegal_atoms"] += 1
            if atom in BIND_ATOMS:
                if atom == "REACTIVATE":
                    target["state"] = "active"
                self._attach(target, errors.evidence_key(digest, str(op["fragment_id"])), tick)
            elif atom == "RETRACT":
                target["state"] = "retracted"
            else:
                _require(atom == "NOOP", f"atom_unknown:{atom}")
        maintenance = record["post_maintenance"]
        for change in maintenance.get("dormancy") or ():
            target = self.records[str(change["entity_id"])]
            if target["state"] != "active":
                self.checks["dormancy_not_active"] += 1
            target["state"] = "dormant"
        changes = list(maintenance.get("dedup") or ())
        # the frozen dedup scores every pair before folding any, so the logged cosines are of the pre-fold means
        for change in changes:
            canonical_id, folded_id = str(change["canonical_entity_id"]), str(change["folded_entity_id"])
            _require(canonical_id in self.records and folded_id in self.records, f"fold_of_unknown_record:{folded_id}")
            if change.get("descriptor_cosine") is not None:
                error = abs(self.cosine(canonical_id, folded_id) - float(change["descriptor_cosine"]))
                self.checks["dedup_cosines_checked"] += 1
                self.checks["dedup_cosine_max_error"] = max(self.checks["dedup_cosine_max_error"], error)
                self.checks["dedup_cosine_mismatch"] += int(error > DEDUP_COSINE_TOLERANCE)
        folds = []
        for change in changes:
            canonical_id, folded_id = str(change["canonical_entity_id"]), str(change["folded_entity_id"])
            canonical, folded = self.records[canonical_id], self.records.pop(folded_id)
            if canonical["state"] not in lm.DEDUP_ELIGIBLE_STATES or folded["state"] not in lm.DEDUP_ELIGIBLE_STATES:
                self.checks["dedup_not_eligible"] += 1
            if canonical["birth_tick"] > folded["birth_tick"]:
                self.checks["dedup_canonical_born_later"] += 1
            canonical["state"] = "active" if "active" in (canonical["state"], folded["state"]) else "dormant"
            canonical["last_seen_tick"] = max(canonical["last_seen_tick"], folded["last_seen_tick"])
            if folded["sum"] is not None:
                canonical["sum"] = folded["sum"].copy() if canonical["sum"] is None else canonical["sum"] + folded["sum"]
            canonical["count"] += folded["count"]
            folds.append((tick, canonical_id, folded_id))
        self.folds.extend(folds)
        return folds


# --------------------------------------------------------------------------
# co-visible pairs
# --------------------------------------------------------------------------

def _shape(group: Mapping[str, Any], piece_a: str, piece_b: str) -> tuple[str, float]:
    pair = next(p for p in group["pairs"] if {str(p["a"]), str(p["b"])} == {piece_a, piece_b})
    return str(pair["relation"]), float(pair["size_ratio"])


def covisible_pairs(transaction_log: Sequence[Mapping[str, Any]], outcomes: Sequence[Mapping[str, Any]],
                    groups: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Per population, every pair of records that receive two pieces of one label at one tick.  ``outcomes`` are the
    group outcomes of ``p2_02f_pieces.replay_run`` (one per group, in tick order); ``groups`` the frame groups."""

    entity_of: dict[int, dict[str, str]] = {}
    for record in transaction_log:
        entity_of[int(record["tick"])] = {str(op["fragment_id"]): str(op["entity_id"]) for op in record["operations"]
                                          if op.get("fragment_id") is not None}
    group_of = {(int(g["tick"]), str(g["label"])): g for g in groups}
    pairs: dict[tuple[str, str, str], dict[str, Any]] = {}
    for outcome in outcomes:
        tick, label = int(outcome["tick"]), str(outcome["label"])
        group = group_of[(tick, label)]
        chosen = {"carrier": [p for p, o in outcome["outcomes"].items() if o == "carrier"],
                  "any": [p for p, o in outcome["outcomes"].items() if o != "uncommitted"]}
        for population in POPULATIONS:
            held = sorted((entity_of[tick][str(p)], str(p)) for p in chosen[population])
            for (entity_a, piece_a), (entity_b, piece_b) in combinations(held, 2):
                _require(entity_a != entity_b, f"one_record_two_pieces:{tick}:{entity_a}")
                name = (population, entity_a, entity_b)
                if name in pairs:
                    pairs[name]["covisible_ticks"] += 1
                    continue
                relation, ratio = _shape(group, piece_a, piece_b)
                pairs[name] = {"population": population, "records": [entity_a, entity_b], "label": label,
                               "scope": outcome["scope"], "type": outcome["type"], "first_tick": tick,
                               "covisible_ticks": 1, "relation": relation, "size_ratio": round(ratio, 6),
                               "shape": pieces.ratio_bin(ratio) if relation == "nested" else relation}
    return [pairs[name] for name in sorted(pairs, key=lambda n: (POPULATIONS.index(n[0]), pairs[n]["first_tick"], n))]


def read_run(history: Mapping[str, Any], *, outcomes: Sequence[Mapping[str, Any]], groups: Sequence[Mapping[str, Any]],
             descriptors: Mapping[str, Sequence[float]], period: int) -> dict[str, Any]:
    """The co-visible pairs of one frozen run with their cosine, ``reborn`` and fate, and the replay checks."""

    _require(int(period) > 0, "period_not_positive")
    _require(not history.get("oracle_edits_by_tick"), "history_has_oracle_edits")
    log = sorted(history["transaction_log"], key=lambda r: int(r["tick"]))
    rows = covisible_pairs(log, outcomes, groups)
    for row in rows:
        row.update({"cosine_first_repair": None, "cosine_tick": None, "reborn_could_fire": False, "reborn_state": False,
                    "first_reborn_tick": None, "fate": "alive_at_end", "end_tick": None})
    states = MemoryStates(descriptors)
    by_record: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        for entity_id in row["records"]:
            by_record.setdefault(entity_id, []).append(row)
    for record in log:
        tick = int(record["tick"])
        for _, canonical_id, folded_id in states.apply(record):
            for row in by_record.get(folded_id, ()):
                if row["end_tick"] is None:
                    together = set(row["records"]) == {canonical_id, folded_id}
                    row.update({"fate": "folded_together" if together else "folded_elsewhere", "end_tick": tick})
        if tick % int(period):
            continue
        for row in rows:
            a, b = row["records"]
            if row["end_tick"] is not None or a not in states.records or b not in states.records:
                continue
            value = states.cosine(a, b)
            if states.reborn_state(a, b):
                row["reborn_state"] = True
                states.checks["reborn_after_first_tick"] += int(tick >= row["first_tick"])
                if value >= MERGE_COSINE_MIN and not row["reborn_could_fire"]:
                    row.update({"reborn_could_fire": True, "first_reborn_tick": tick})
            if row["cosine_tick"] is None and tick >= row["first_tick"]:
                row.update({"cosine_first_repair": round(value, 6), "cosine_tick": tick})
    for row in rows:
        row["cosine_bin"] = cosine_bin(row["cosine_first_repair"])
        row["gate"] = "none" if row["cosine_first_repair"] is None else (
            "pass" if row["cosine_first_repair"] >= MERGE_COSINE_MIN else "below")
    checks = dict(states.checks)
    checks["dedup_cosine_max_error"] = float(f"{checks['dedup_cosine_max_error']:.3g}")
    return {"pairs": rows, "checks": checks}


def checks_passed(checks: Mapping[str, Any]) -> bool:
    return not any(checks[name] for name in CHECK_COUNTERS)


def summarise(run: Mapping[str, Any]) -> dict[str, Any]:
    """One run's pairs as counts (``population:scope:...``)."""

    rows = run["pairs"]
    count = pieces.count_by
    return {
        "pairs": count(rows, "population", "scope"),
        "pairs_by_shape": count(rows, "population", "scope", "shape"),
        "pairs_by_type": count(rows, "population", "scope", "type"),
        "pairs_by_cosine_bin": count(rows, "population", "scope", "cosine_bin"),
        "pairs_by_fate_gate": count(rows, "population", "scope", "fate", "gate"),
        "reborn_could_fire": count(rows, "population", "scope", "reborn_could_fire"),
        "reborn_state": count(rows, "population", "scope", "reborn_state"),
        "covisible_ticks": {name: sum(r["covisible_ticks"] for r in rows if f"{r['population']}:{r['scope']}" == name)
                            for name in count(rows, "population", "scope")},
        "checks": dict(run["checks"]),
    }


__all__ = [
    "CHECK_COUNTERS", "COSINE_BINS", "DEDUP_COSINE_TOLERANCE", "FATES", "MERGE_COSINE_MIN", "MemoryStates",
    "P2CovisibleError", "POPULATIONS", "SCHEMA_VERSION", "checks_passed", "cosine", "cosine_bin", "covisible_pairs",
    "read_run", "summarise",
]
