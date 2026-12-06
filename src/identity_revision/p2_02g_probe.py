"""P2-02g (ruling of 2026-12-06 on check K): why the symptom-gated oracle OG misses history continuity, and where the
extra RETRACT decisions of the SPLIT variants land.  Descriptive, validation only; no constant here is tuned.

Part A, the probe (``Recorder``, ``install``).  A probed OG replay runs a released P2-02 OG job again with four
read-only wrappers in force: ``p2_02_observer.Observer._repair`` (opens and closes one deduplication tick) and
``p2_02_oracle.split_symptoms``, ``merge_groups`` and ``merge_symptoms`` (record their inputs and results).  Every
wrapper returns the wrapped function's result unchanged, and the job checks that the replay equals the released OG
job (final memory digest, trajectory, per-event history continuity), so the probe cannot have changed the run.

At each OG deduplication tick t the recorder keeps, for every moved object X with a 102-0 event at a tick <= t:
- ``reappearance``: for each event of X, the record that owns the reappearance key after this tick's SPLITs, its
  strict-majority instance and whether it is conflated;
- ``pre_move``: the records that own X's pre-move keys after this tick's SPLITs, with their majorities;
- ``lineages``: the records whose strict majority is X (``merge_groups`` folds only when there are two or more);
- ``split``: each conflated record that OG examined and that holds a key of X, with the symptoms found and their
  inputs (``split_detail``);
- ``pairs``: each lineage pair of X whose MERGE symptoms OG read, with the symptoms and their inputs
  (``merge_detail``);
- ``merged``: the MERGE journal entries of X at t.
``split_detail`` and ``merge_detail`` re-derive the symptoms from their inputs; a record whose re-derived symptoms
differ from the oracle's is counted as inconsistent (a check of the probe, expected to be zero).

Part B, ``attribute``: one event that O keeps and OG misses at a horizon (10 frames after the reappearance, or the
end of the episode) is attributed on the last probed tick in [event tick, horizon tick], first match:
1. ``reappearance_not_committed``: no record owns the reappearance key;
2. ``reappearance_not_in_lineage``: the reappearance key's record does not have X as its strict majority;
3. ``pre_move_not_in_lineage``: no record with majority X owns a pre-move key;
4. ``no_symptom_cosine``: every pair (reappearance record, pre-move lineage) has descriptor-mean cosine < 0.6;
5. ``no_symptom_geometry_or_state``: some pair has cosine >= 0.6, but neither ``never_together`` (a shared frame, or
   centroids more than 1.0 m apart) nor ``reborn`` (one record retracted or dormant and the other born after it was
   last seen) holds;
6. ``other`` (the reappearance record already holds pre-move evidence, a pair with a symptom, or a pair OG did not
   read).
Without a probed tick in the interval: ``no_probe_tick``.

Part C, ``retract_origins``: the RETRACT atoms of one run's transaction log by the origin of their target, first
match: a SPLIT successor, a split-closed record (revived later), the canonical of an oracle MERGE, else untouched by
the oracle.  The first-paper FRR counts the runner's RETRACT decisions (``lean_teacher.false_retract_rate``), so this
says where the extra decisions under SPLIT land; it does not say which of them were false.

Example.  The mug X was seen at ticks 40 to 60 (pre-move keys in record e7), was moved in the unobserved window and
reappears at tick 233 as a new record e19 (BIRTH).  At tick 240 OG splits nothing that holds X; e7 and e19 both have
majority X, so the recorder keeps the pair (e7, e19) with cosine 0.52, no shared frame, 2.4 m apart, e7 dormant and
e19 born at 233 after e7 was last seen at 60.  ``merge_symptoms`` found nothing (cosine below 0.6), so at 10 frames
the event is ``no_symptom_cosine``.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from identity_revision import p2_02_errors as errors
from identity_revision import p2_02_oracle as oracle
from vsmt.lean_geometry import centroid_distance, cosine_similarity

SCHEMA_VERSION = "p2-02g-probe-v1"
HORIZON_FRAMES = errors.HC_DELAY_FRAMES
CATEGORIES = ("reappearance_not_committed", "reappearance_not_in_lineage", "pre_move_not_in_lineage",
              "no_symptom_cosine", "no_symptom_geometry_or_state", "other", "no_probe_tick")
RETRACT_ORIGINS = ("split_successor", "split_closed", "merge_canonical", "untouched")
REBORN_STATES = ("retracted", "dormant")


class P2ProbeError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2ProbeError(code)


# --------------------------------------------------------------------------
# symptom inputs (the OG tests of p2_02_oracle, with their numbers)
# --------------------------------------------------------------------------

def split_detail(entity: Mapping[str, Any], fragments: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The inputs of ``oracle.split_symptoms``: same-frame fragments, the largest consecutive jump without an
    intervening RETRACT or REACTIVATE, and the 2-means cluster sizes and mean cosine (when there are enough fragments)."""

    keys = oracle._ordered([oracle._key(item) for item in entity["evidence"]], fragments)
    frames = [key.split("|", 1)[0] for key in keys]
    breaks = sorted(int(v["opened_at"]) for v in entity["versions"] if v["opened_by"] in ("retract", "reactivate"))
    jump = 0.0
    for previous, current in zip(keys, keys[1:]):
        t0, t1 = int(fragments[previous]["tick"]), int(fragments[current]["tick"])
        if any(t0 < b <= t1 for b in breaks):
            continue
        a, b = fragments[previous]["fragment"]["centroid_m"], fragments[current]["fragment"]["centroid_m"]
        jump = max(jump, float(centroid_distance({"centroid_m": a}, {"centroid_m": b})))
    two = None
    least = int(oracle.OG_SYMPTOMS["split_two_means_min_fragments"])
    if len(keys) >= 2 * least:
        labels, centres = oracle.two_means(np.asarray([fragments[k]["fragment"]["descriptor"] for k in keys],
                                                      dtype=np.float64))
        two = {"sizes": sorted(int(np.count_nonzero(labels == c)) for c in (0, 1)),
               "cosine": float(cosine_similarity(centres[0].tolist(), centres[1].tolist()))}
    return {"fragments": len(keys), "same_frame_extra": len(frames) - len(set(frames)), "max_jump_m": jump,
            "two_means": two}


def split_symptoms_from(detail: Mapping[str, Any]) -> list[str]:
    """``oracle.split_symptoms`` re-derived from ``split_detail`` (same order of names)."""

    found = []
    if detail["same_frame_extra"] > 0:
        found.append("two_fragments_of_one_frame")
    if detail["max_jump_m"] > oracle.OG_SYMPTOMS["split_consecutive_jump_m"]:
        found.append("consecutive_evidence_jump")
    two = detail["two_means"]
    if two is not None and min(two["sizes"]) >= oracle.OG_SYMPTOMS["split_two_means_min_fragments"] \
            and two["cosine"] < oracle.OG_SYMPTOMS["split_two_means_cosine_max"]:
        found.append("two_means_separated")
    return found


def merge_detail(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    """The inputs of ``oracle.merge_symptoms`` for the pair (a, b)."""

    frames_a = {str(item["frame_digest"]) for item in a["evidence"]}
    frames_b = {str(item["frame_digest"]) for item in b["evidence"]}
    return {"cosine": float(cosine_similarity(a["descriptor_mean"], b["descriptor_mean"])),
            "shared_frames": len(frames_a & frames_b),
            "centroid_distance_m": float(centroid_distance(a, b)),
            "states": [str(a["state"]), str(b["state"])],
            "birth_ticks": [oracle._birth_tick(a), oracle._birth_tick(b)],
            "last_seen_ticks": [int(a["last_seen_tick"]), int(b["last_seen_tick"])]}


def merge_symptoms_from(detail: Mapping[str, Any]) -> list[str]:
    """``oracle.merge_symptoms`` re-derived from ``merge_detail``."""

    if detail["cosine"] < oracle.OG_SYMPTOMS["merge_cosine_min"]:
        return []
    found = []
    if detail["shared_frames"] == 0 and detail["centroid_distance_m"] <= oracle.OG_SYMPTOMS["merge_centroid_max_m"]:
        found.append("never_together")
    for old, new in ((0, 1), (1, 0)):
        if detail["states"][old] in REBORN_STATES and detail["birth_ticks"][new] > detail["last_seen_ticks"][old]:
            found.append("reborn")
            break
    return found


def missing_merge_tests(detail: Mapping[str, Any]) -> list[str]:
    """Why a pair with cosine >= 0.6 shows no MERGE symptom: which parts of ``never_together`` and ``reborn`` fail."""

    reasons = []
    if detail["shared_frames"] > 0:
        reasons.append("seen_together")
    if detail["centroid_distance_m"] > oracle.OG_SYMPTOMS["merge_centroid_max_m"]:
        reasons.append("farther_than_1m")
    states = detail["states"]
    if not any(state in REBORN_STATES for state in states):
        reasons.append("neither_retracted_nor_dormant")
    else:
        reasons.append("born_before_last_seen")
    return reasons


# --------------------------------------------------------------------------
# Part A: the recorder and its wrappers
# --------------------------------------------------------------------------

def moved_objects(events: Sequence[Mapping[str, Any]], pre_move_keys: Mapping[str, Sequence[str]],
                  tick: int) -> dict[str, dict[str, Any]]:
    """The objects with a 102-0 event at or before ``tick``: their events and pre-move keys."""

    out: dict[str, dict[str, Any]] = {}
    for event in events:
        if int(event["tick"]) > tick:
            continue
        name = str(event["object"])
        entry = out.setdefault(name, {"events": [], "pre_move_keys": sorted(str(k) for k in pre_move_keys.get(name, ()))})
        entry["events"].append({"tick": int(event["tick"]), "reappearance_key": str(event["reappearance_key"])})
    return dict(sorted(out.items()))


class Recorder:
    """What OG saw at each deduplication tick, for the moved objects with an event (Part A of the module docstring)."""

    def __init__(self) -> None:
        self.ticks: list[dict[str, Any]] = []
        self.checks = Counter()
        self._open: dict[str, Any] | None = None
        self._moved: Mapping[str, Mapping[str, Any]] = {}
        self._key_objects: dict[str, set[str]] = {}
        self._lineages: dict[str, set[str]] = {}

    def begin(self, tick: int, moved: Mapping[str, Mapping[str, Any]]) -> None:
        _require(self._open is None, "probe_tick_already_open")
        if not moved:
            return
        self._open = {"tick": int(tick), "objects": {
            name: {"events": list(spec["events"]), "pre_move_key_count": len(spec["pre_move_keys"]),
                   "reappearance": None, "pre_move": None, "lineages": None, "split": [], "pairs": [], "merged": []}
            for name, spec in moved.items()}}
        self._key_objects = {}
        for name, spec in moved.items():
            for key in [*spec["pre_move_keys"], *(e["reappearance_key"] for e in spec["events"])]:
                self._key_objects.setdefault(str(key), set()).add(name)
        self._moved = moved
        self._lineages = {}

    def on_split(self, entity: Mapping[str, Any], fragments: Mapping[str, Mapping[str, Any]], found: Sequence[str]) -> None:
        if self._open is None:
            return
        names = sorted({name for item in entity["evidence"] for name in self._key_objects.get(oracle._key(item), ())})
        if not names:
            return
        detail = split_detail(entity, fragments)
        self.checks["split_read"] += 1
        if split_symptoms_from(detail) != list(found):
            self.checks["split_inconsistent"] += 1
        for name in names:
            self._open["objects"][name]["split"].append(
                {"entity_id": str(entity["entity_id"]), "symptoms": list(found), "detail": detail})

    def on_groups(self, ledger: errors.IdentityLedger) -> None:
        """The ledger after this tick's SPLITs, before any MERGE (``merge_groups`` is called there)."""

        if self._open is None:
            return
        for name, spec in self._moved.items():
            info = self._open["objects"][name]
            reappearance = []
            for event in spec["events"]:
                owner = ledger.owner(event["reappearance_key"])
                reappearance.append({"event_tick": event["tick"], "key": event["reappearance_key"], "owner": owner,
                                     "majority": None if owner is None else ledger.majority_of(owner),
                                     "conflated": owner is not None and owner in ledger.conflated})
            owners = Counter(ledger.owner(key) for key in spec["pre_move_keys"])
            info["reappearance"] = reappearance
            info["pre_move"] = [{"record": owner, "keys": count,
                                 "majority": None if owner is None else ledger.majority_of(owner),
                                 "conflated": owner is not None and owner in ledger.conflated}
                                for owner, count in sorted(owners.items(), key=lambda item: (item[0] is None, str(item[0])))]
            info["lineages"] = ledger.carriers_of(name)
            self._lineages[name] = set(info["lineages"])

    def on_merge(self, a: Mapping[str, Any], b: Mapping[str, Any], found: Sequence[str]) -> None:
        if self._open is None:
            return
        pair = {str(a["entity_id"]), str(b["entity_id"])}
        names = [name for name, lineages in self._lineages.items() if pair <= lineages]
        if not names:
            return
        detail = merge_detail(a, b)
        self.checks["merge_read"] += 1
        if merge_symptoms_from(detail) != list(found):
            self.checks["merge_inconsistent"] += 1
        for name in names:
            self._open["objects"][name]["pairs"].append(
                {"a": str(a["entity_id"]), "b": str(b["entity_id"]), "symptoms": list(found), "detail": detail})

    def end(self, journal: Sequence[Mapping[str, Any]]) -> None:
        if self._open is None:
            return
        for entry in journal:
            if entry["kind"] == "merge" and str(entry["instance"]) in self._open["objects"]:
                self._open["objects"][str(entry["instance"])]["merged"].append(
                    {"canonical": str(entry["canonical"]), "sources": [str(s) for s in entry["sources"]],
                     "symptoms": list(entry["symptoms"])})
        self.ticks.append(self._open)
        self._open = None
        self._moved, self._key_objects, self._lineages = {}, {}, {}

    def payload(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "checks": dict(sorted(self.checks.items())), "ticks": self.ticks}


def install(recorder: Recorder, *, observer_module: Any, oracle_module: Any) -> Callable[[], None]:
    """Wrap ``Observer._repair`` and the three OG functions of ``oracle_module`` (read only); returns ``restore``."""

    originals = {"repair": observer_module.Observer._repair, "split": oracle_module.split_symptoms,
                 "groups": oracle_module.merge_groups, "merge": oracle_module.merge_symptoms}

    def _repair(self: Any, state: dict[str, Any], tick: int) -> Any:
        if self.variant != "OG":
            return originals["repair"](self, state, tick)
        recorder.begin(tick, moved_objects(self.events, self.pre_move_keys, tick))
        start = len(self.journal)
        try:
            return originals["repair"](self, state, tick)
        finally:
            recorder.end(self.journal[start:])

    def split_symptoms(entity: Mapping[str, Any], fragments: Mapping[str, Mapping[str, Any]]) -> list[str]:
        found = originals["split"](entity, fragments)
        recorder.on_split(entity, fragments, found)
        return found

    def merge_groups(ledger: errors.IdentityLedger) -> dict[str, list[str]]:
        groups = originals["groups"](ledger)
        recorder.on_groups(ledger)
        return groups

    def merge_symptoms(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
        found = originals["merge"](a, b)
        recorder.on_merge(a, b, found)
        return found

    observer_module.Observer._repair = _repair
    oracle_module.split_symptoms = split_symptoms
    oracle_module.merge_groups = merge_groups
    oracle_module.merge_symptoms = merge_symptoms

    def restore() -> None:
        observer_module.Observer._repair = originals["repair"]
        oracle_module.split_symptoms = originals["split"]
        oracle_module.merge_groups = originals["groups"]
        oracle_module.merge_symptoms = originals["merge"]

    return restore


# --------------------------------------------------------------------------
# Part B: events and their attribution
# --------------------------------------------------------------------------

def select_events(o_rows: Sequence[Mapping[str, Any]], og_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The 102-0 events of one (house, seed) that O keeps and OG misses, at 10 frames or at the end.

    ``o_rows``/``og_rows``: ``analysis.per_event`` of the released O and OG jobs (the events are the frozen teacher's,
    so both runs list the same (object, tick) pairs)."""

    o = {(str(r["object"]), int(r["tick"])): r for r in o_rows}
    g = {(str(r["object"]), int(r["tick"])): r for r in og_rows}
    _require(set(o) == set(g), "o_and_og_events_differ")
    selected, table = [], Counter()
    for key in sorted(o):
        a, b = o[key], g[key]
        for horizon, field in (("10", "hc10"), ("end", "hc_end")):
            table[f"{horizon}:O_{'kept' if a[field] else 'missed'}:OG_{'kept' if b[field] else 'missed'}"] += 1
        horizons = [h for h, field in (("10", "hc10"), ("end", "hc_end")) if a[field] and not b[field]]
        if horizons:
            selected.append({"object": key[0], "tick": key[1], "horizons": horizons,
                             "og_hc10": bool(b["hc10"]), "og_hc_end": bool(b["hc_end"])})
    return {"events": len(o), "selected": selected, "table": dict(sorted(table.items()))}


def attribute(event: Mapping[str, Any], ticks: Sequence[Mapping[str, Any]], *, horizon_tick: int) -> dict[str, Any]:
    """Part B of the module docstring for one event (``{"object", "tick"}``) at one horizon tick."""

    name, event_tick = str(event["object"]), int(event["tick"])
    probes = [p for p in ticks if event_tick <= int(p["tick"]) <= int(horizon_tick) and name in p["objects"]]
    if not probes:
        return {"category": "no_probe_tick"}
    probe = probes[-1]
    info = probe["objects"][name]
    out: dict[str, Any] = {"probe_tick": int(probe["tick"])}
    reappearance = next((r for r in info["reappearance"] or () if int(r["event_tick"]) == event_tick), None)
    if reappearance is None:
        return {**out, "category": "other", "reason": "event_not_snapshotted"}
    split_by_id = {s["entity_id"]: s for s in info["split"]}
    owner = reappearance["owner"]
    if owner is None:
        return {**out, "category": "reappearance_not_committed"}
    if reappearance["majority"] != name:
        examined = split_by_id.get(owner)
        return {**out, "category": "reappearance_not_in_lineage", "record_conflated": bool(reappearance["conflated"]),
                "split_examined": examined is not None, "split_symptoms": None if examined is None else examined["symptoms"],
                "split_detail": None if examined is None else examined["detail"]}
    lineages = sorted(o["record"] for o in info["pre_move"] if o["record"] is not None and o["majority"] == name)
    if not lineages:
        holders = [o for o in info["pre_move"] if o["record"] is not None]
        return {**out, "category": "pre_move_not_in_lineage",
                "holders": [{"conflated": o["conflated"], "keys": o["keys"],
                             "split_symptoms": split_by_id[o["record"]]["symptoms"] if o["record"] in split_by_id else None}
                            for o in holders],
                "unowned_keys": sum(o["keys"] for o in info["pre_move"] if o["record"] is None)}
    if owner in lineages:
        return {**out, "category": "other", "reason": "reappearance_record_holds_pre_move_evidence"}
    pairs = [p for p in info["pairs"] if owner in (p["a"], p["b"]) and ({p["a"], p["b"]} - {owner}) <= set(lineages)]
    if not pairs:
        return {**out, "category": "other", "reason": "pair_not_read"}
    if any(p["symptoms"] for p in pairs):
        return {**out, "category": "other", "reason": "pair_with_symptom"}
    best = max(pairs, key=lambda p: p["detail"]["cosine"])
    detail = best["detail"]
    if detail["cosine"] < oracle.OG_SYMPTOMS["merge_cosine_min"]:
        return {**out, "category": "no_symptom_cosine", "best_pair": detail, "pairs": len(pairs)}
    return {**out, "category": "no_symptom_geometry_or_state", "best_pair": detail, "pairs": len(pairs),
            "missing": missing_merge_tests(detail)}


def attribute_episode(selection: Mapping[str, Any], ticks: Sequence[Mapping[str, Any]], *, frames: int) -> list[dict[str, Any]]:
    """Every selected event of one (house, seed) at each horizon where O keeps it and OG misses it."""

    rows = []
    for event in selection["selected"]:
        for horizon in event["horizons"]:
            horizon_tick = int(event["tick"]) + HORIZON_FRAMES if horizon == "10" else int(frames)
            rows.append({"object": event["object"], "tick": event["tick"], "horizon": horizon,
                         "og_kept_at_end": event["og_hc_end"],
                         **attribute(event, ticks, horizon_tick=min(horizon_tick, int(frames)))})
    return rows


# --------------------------------------------------------------------------
# Part C: RETRACT atoms by origin
# --------------------------------------------------------------------------

def retract_origins(transaction_log: Sequence[Mapping[str, Any]], journal: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Part C of the module docstring for one run.  An oracle edit at tick t follows the log record of t, so a target
    counts as edited only when the edit's tick is earlier than the RETRACT's."""

    successors: dict[str, int] = {}
    closed: dict[str, int] = {}
    canonicals: dict[str, int] = {}
    for entry in journal:
        tick = int(entry["tick"])
        if entry["kind"] == "split":
            closed.setdefault(str(entry["closed"]), tick)
            for successor in entry["successors"]:
                successors.setdefault(str(successor), tick)
        elif entry["kind"] == "merge":
            canonicals.setdefault(str(entry["canonical"]), tick)
        else:
            raise P2ProbeError(f"journal_kind_unknown:{entry['kind']}")
    counts = {origin: 0 for origin in RETRACT_ORIGINS}
    ages: list[int] = []
    for record in transaction_log:
        tick = int(record["tick"])
        for op in record["operations"]:
            if op["atom"] != "RETRACT":
                continue
            target = str(op["entity_id"])
            if successors.get(target, tick) < tick:
                counts["split_successor"] += 1
                ages.append(tick - successors[target])
            elif closed.get(target, tick) < tick:
                counts["split_closed"] += 1
            elif canonicals.get(target, tick) < tick:
                counts["merge_canonical"] += 1
            else:
                counts["untouched"] += 1
    return {"retracts": sum(counts.values()), "by_origin": counts, "successor_ages": ages}


def _quantiles(values: Sequence[float]) -> dict[str, Any] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {"n": int(array.size), "min": float(array.min()), "q25": float(np.quantile(array, 0.25)),
            "median": float(np.median(array)), "q75": float(np.quantile(array, 0.75)), "max": float(array.max())}


def summarise_attributions(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts by horizon and category, the missing MERGE tests, and the best-pair cosines."""

    out: dict[str, Any] = {}
    for horizon in ("10", "end"):
        members = [r for r in rows if r["horizon"] == horizon]
        missing = Counter(reason for r in members for reason in r.get("missing", ()))
        reasons = Counter(r["reason"] for r in members if r["category"] == "other")
        out[horizon] = {
            "events": len(members),
            "categories": {name: sum(1 for r in members if r["category"] == name) for name in CATEGORIES},
            "og_kept_at_end": sum(1 for r in members if r["og_kept_at_end"]),
            "missing_merge_tests": dict(sorted(missing.items())),
            "other_reasons": dict(sorted(reasons.items())),
            "best_pair_cosine": _quantiles([r["best_pair"]["cosine"] for r in members if "best_pair" in r]),
            "best_pair_distance_m": _quantiles([r["best_pair"]["centroid_distance_m"] for r in members if "best_pair" in r]),
            "reappearance_record_split_examined": sum(1 for r in members if r.get("split_examined")),
        }
    return out


def summarise_retracts(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per variant: RETRACT atoms by origin, successor ages, and the first-paper FRR counts summed over the runs."""

    out: dict[str, Any] = {}
    for variant in sorted({str(r["variant"]) for r in runs}):
        members = [r for r in runs if r["variant"] == variant]
        out[variant] = {
            "runs": len(members),
            "retracts": sum(r["retracts"] for r in members),
            "by_origin": {o: sum(r["by_origin"][o] for r in members) for o in RETRACT_ORIGINS},
            "successor_age_ticks": _quantiles([a for r in members for a in r["successor_ages"]]),
            "false_retracts": sum(int(r["frr"]["false_retracts"]) for r in members),
            "judged_retracts": sum(int(r["frr"]["judged_retracts"]) for r in members),
        }
    return out


__all__ = ["CATEGORIES", "HORIZON_FRAMES", "P2ProbeError", "RETRACT_ORIGINS", "Recorder", "attribute",
           "attribute_episode", "install", "merge_detail", "merge_symptoms_from", "missing_merge_tests",
           "moved_objects", "retract_origins", "select_events", "split_detail", "split_symptoms_from",
           "summarise_attributions", "summarise_retracts"]
