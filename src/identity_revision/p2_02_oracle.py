"""P2-02 (D-225-P item 6): the oracle SPLIT and MERGE, an upper bound that reads the private labels.

At every deduplication tick (after the frozen deduplication) ``repair`` edits the committed memory, and the frozen
runner continues from the repaired memory.  It reads the run's ``IdentityLedger`` (``p2_02_errors``), which says
which record holds which instances, and a fragment store with the executor fields of every committed fragment (the
memory keeps only evidence keys).

SPLIT (D-021 rules 1 to 4), on every conflated record (two or more in-scope instances):
- The record is closed: its version is closed and it is reopened as ``retracted``; record and evidence are kept.
- One successor per instance gets the instance's evidence, partitioned exactly once.  ``partition_of`` gives each
  key's instance: on the instance front end the label, on SAM 2.1 the dominant instance even when ambiguous.  A key
  without any instance goes with the record's plurality in-scope instance.
- Each successor is rebuilt from its own evidence with the frozen executor functions: ``_birth_entity`` on the first
  fragment, then ``_attach_fragment`` in evidence order.  So descriptor mean, count and best view follow the frozen
  blending, and centroid and box come from its fragments of its last evidence frame (ruling 56).
- The successor ID is ``opaque_id(transaction, closed id, "p2_oracle_split", ordinal)``.  Its version chain opens
  at the split tick by ``birth``, because a successor is a new identity.  It takes the closed record's state with a
  missed count of 0 (the registered deviation from D-021 rule 2).  ``split_of`` lives in the P2 journal, because the
  frozen entity schema has no such field.

MERGE (D-021 rules 5 to 7), after SPLIT, on every in-scope instance held as the strict majority of two or more records
(its lineages), retracted ones included:
- The canonical is the lineage with the earliest own evidence, ties to the smaller entity ID.  For a born record that
  is its BIRTH; a SPLIT successor counts from its earliest inherited evidence.
- Sources are folded in that order by the frozen deduplication's field rules, which are inline in
  ``lean_memory._apply_dedup``: descriptor blend by count, the larger best view, and geometry from the later-seen
  record (ruling 76 (2)(a); same tick: union box, count-weighted centroid).  ``merge_fields`` builds them from the
  frozen helpers and is tested equal to ``_apply_dedup``.
- Sources leave the entity list and become aliases in ``canonical_of``.  The state is active if any is active, else
  dormant if any is dormant, else retracted.

Variants:
- O: SPLIT and MERGE.
- OS: SPLIT only.
- OM: MERGE only.  Lineages are strict-majority records, so a conflated record joins its majority's group.
- OG: only errors that show a registered public symptom are repaired (``split_symptoms``, ``merge_symptoms``; frozen
  first-paper constants).  Same-instance lineages linked by a symptom merge by connected component.
- OL: O's edits applied to the ledger only, with no replay.  ``relabelled_memory`` builds the frozen memory as the
  oracle partition of its own history would show it.
- frozen: no edit.

Example.  Record e1 holds mug fragments at ticks 1 and 3 and a bowl fragment at tick 2, and the deduplication tick
is 10.  SPLIT closes e1 (retracted) and opens two successors: mug, rebuilt from ticks 1 and 3; bowl, rebuilt from tick
2.  The journal records ``split_of`` = e1 for both.  If an older pure mug record e0 exists, MERGE folds the mug
successor into e0.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np

from cpmt.hashing import clone_json
from identity_revision import p2_02_errors as errors
from vsmt import lean_memory as lm
from vsmt.lean_geometry import centroid_distance, cosine_similarity, opaque_id

SCHEMA_VERSION = "p2-02-oracle-v1"
VARIANTS = ("frozen", "O", "OS", "OM", "OG", "OL")
SPLITS = frozenset({"O", "OS", "OG", "OL"})
MERGES = frozenset({"O", "OM", "OG", "OL"})
#: OG public symptoms (D-225-P item 6): frozen first-paper constants, not tuned.
OG_SYMPTOMS = {
    "split_consecutive_jump_m": 1.0,          # consecutive evidence bound without RETRACT/REACTIVATE between
    "split_two_means_cosine_max": 0.6,        # 2-means cluster means below this cosine ...
    "split_two_means_min_fragments": 2,       # ... with at least this many fragments each
    "merge_cosine_min": 0.6,                  # descriptor means
    "merge_centroid_max_m": 1.0,              # pair never observed in one frame
}
TWO_MEANS_MAX_ITERATIONS = 100
STATE_RANK = {"active": 0, "dormant": 1, "retracted": 2}
OPENED_BY_FOR_STATE = {"active": "dedup", "dormant": "dedup_dormant", "retracted": "retract"}


class P2OracleError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2OracleError(code)


def _key(item: Mapping[str, Any]) -> str:
    return errors.evidence_key(str(item["frame_digest"]), str(item["fragment_id"]))


def oracle_transaction_id(memory: Mapping[str, Any], *, variant: str) -> str:
    """One transaction ID per repair, derived from the frame's own transaction (so it is unique per tick and run)."""

    _require(memory["transaction_log"], "oracle_before_first_frame")
    last = memory["transaction_log"][-1]
    return opaque_id(last["transaction_id"], "p2_oracle", variant, prefix="transaction")


def _sealed_like(memory: Mapping[str, Any], entities: list[dict[str, Any]]) -> dict[str, Any]:
    """``memory`` with another entity list, sealed and validated without a deep copy.

    Unchanged entities and the transaction log are shared with ``memory``: a sealed record is never changed in place
    (``apply_program`` copies on write), so sharing is what the frozen executor itself does between frames.
    """

    out = {key: value for key, value in memory.items() if key not in ("entities", "memory_digest")}
    out["entities"] = entities
    out["memory_digest"] = lm.memory_digest(out)
    return lm.validate_memory(out, copy=False)


# --------------------------------------------------------------------------
# rebuilding records with the frozen executor's functions
# --------------------------------------------------------------------------

def _ordered(keys: Sequence[str], fragments: Mapping[str, Mapping[str, Any]]) -> list[str]:
    for key in keys:
        _require(key in fragments, f"fragment_store_missing:{key}")
    return sorted(keys, key=lambda k: (int(fragments[k]["tick"]), str(fragments[k]["fragment"]["fragment_id"])))


def rebuild_entity(keys: Sequence[str], fragments: Mapping[str, Mapping[str, Any]], *, entity_id: str, tick: int,
                   transaction_id: str, state: str) -> dict[str, Any]:
    """A record built from its own evidence: ``_birth_entity`` then ``_attach_fragment`` in (tick, fragment) order,
    with a version chain opened at ``tick`` by ``birth`` (then ``dormant`` or ``retract`` for those states)."""

    _require(state in lm.ENTITY_STATES, "rebuild_state_invalid")
    ordered = _ordered(keys, fragments)
    _require(len(ordered) > 0, "rebuild_without_evidence")
    first = fragments[ordered[0]]
    entity = lm._birth_entity(first["fragment"], tick=int(first["tick"]), frame_digest=ordered[0].split("|", 1)[0],
                              transaction_id=transaction_id, ordinal=0)
    for key in ordered[1:]:
        item = fragments[key]
        lm._attach_fragment(entity, item["fragment"], tick=int(item["tick"]), frame_digest=key.split("|", 1)[0])
    entity["entity_id"] = entity_id
    entity["versions"] = []
    entity["state"] = "active"
    entity["missed_opportunity_count"] = 0
    lm._open_version(entity, tick=tick, transaction_id=transaction_id, purpose="birth")
    if state != "active":
        lm._close_version(entity, tick=tick, transaction_id=transaction_id)
        entity["state"] = state
        lm._open_version(entity, tick=tick, transaction_id=transaction_id,
                         purpose="dormant" if state == "dormant" else "retract")
    return entity


def merge_fields(canonical: dict[str, Any], folded: Mapping[str, Any], *, tick: int, transaction_id: str,
                 state: str) -> None:
    """Fold ``folded`` into ``canonical`` (a writable copy) with the frozen deduplication's field rules; ``state`` is
    the survivor's state (D-225-P item 6: active > dormant > retracted)."""

    lm._close_version(canonical, tick=tick, transaction_id=transaction_id)
    canonical_count, folded_count = int(canonical["descriptor_count"]), int(folded["descriptor_count"])
    canonical["descriptor_mean"] = lm._blend(canonical["descriptor_mean"], canonical_count,
                                             folded["descriptor_mean"], folded_count)
    canonical["descriptor_count"] = canonical_count + folded_count
    if int(folded["best_view_pixel_count"]) > int(canonical["best_view_pixel_count"]):
        canonical["best_view_descriptor"] = clone_json(folded["best_view_descriptor"])
        canonical["best_view_pixel_count"] = int(folded["best_view_pixel_count"])
    if int(canonical["last_seen_tick"]) == int(folded["last_seen_tick"]):
        lower, upper = lm._union_aabb(canonical["aabb_min_m"], canonical["aabb_max_m"],
                                      folded["aabb_min_m"], folded["aabb_max_m"])
        canonical["centroid_m"] = lm._blend(canonical["centroid_m"], int(canonical["observation_count"]),
                                            folded["centroid_m"], int(folded["observation_count"]))
    elif int(folded["last_seen_tick"]) > int(canonical["last_seen_tick"]):
        lower, upper = clone_json(folded["aabb_min_m"]), clone_json(folded["aabb_max_m"])
        canonical["centroid_m"] = clone_json(folded["centroid_m"])
    else:
        lower, upper = clone_json(canonical["aabb_min_m"]), clone_json(canonical["aabb_max_m"])
    canonical["aabb_min_m"], canonical["aabb_max_m"] = lower, upper
    canonical["state"] = state
    canonical["observation_count"] = int(canonical["observation_count"]) + int(folded["observation_count"])
    canonical["last_seen_tick"] = max(int(canonical["last_seen_tick"]), int(folded["last_seen_tick"]))
    canonical["missed_opportunity_count"] = min(int(canonical["missed_opportunity_count"]),
                                                int(folded["missed_opportunity_count"]))
    if canonical["supported_by"] is None:
        canonical["supported_by"] = clone_json(folded["supported_by"])
    known = {(item["frame_digest"], item["fragment_id"]) for item in canonical["evidence"]}
    for item in folded["evidence"]:
        if (item["frame_digest"], item["fragment_id"]) not in known:
            known.add((item["frame_digest"], item["fragment_id"]))
            canonical["evidence"].append(clone_json(item))
    canonical["evidence"].sort(key=lambda item: (int(item["tick"]), str(item["fragment_id"])))
    canonical["canonical_of"] = sorted(set(canonical["canonical_of"]) | set(folded["canonical_of"])
                                       | {str(folded["entity_id"])})
    lm._open_version(canonical, tick=tick, transaction_id=transaction_id, purpose=OPENED_BY_FOR_STATE[state])


# --------------------------------------------------------------------------
# OG: the registered public symptoms
# --------------------------------------------------------------------------

def two_means(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 2-means (Lloyd, Euclidean), seeded by the farthest pair (lowest index pair on ties).

    Returns (labels, the two cluster means).  ``points`` needs at least two rows.
    """

    x = np.asarray(points, dtype=np.float64)
    _require(x.ndim == 2 and x.shape[0] >= 2, "two_means_needs_two_points")
    squared = np.sum(x * x, axis=1)
    distance = squared[:, None] + squared[None, :] - 2.0 * (x @ x.T)
    flat = int(np.argmax(np.triu(distance, k=1)))
    i, j = divmod(flat, x.shape[0])
    centres = np.stack([x[i], x[j]])
    labels = np.full(x.shape[0], -1)
    for _ in range(TWO_MEANS_MAX_ITERATIONS):
        d = np.stack([np.sum((x - c) ** 2, axis=1) for c in centres], axis=1)
        new = np.argmin(d, axis=1)  # ties to cluster 0
        if np.array_equal(new, labels):
            break
        labels = new
        for c in (0, 1):
            if np.any(labels == c):
                centres[c] = x[labels == c].mean(axis=0)
    return labels, centres


def split_symptoms(entity: Mapping[str, Any], fragments: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Public SPLIT symptoms of one memory entity (its evidence as the memory holds it)."""

    keys = _ordered([_key(item) for item in entity["evidence"]], fragments)
    found = []
    frames = [key.split("|", 1)[0] for key in keys]
    if len(set(frames)) < len(frames):
        found.append("two_fragments_of_one_frame")
    breaks = sorted(int(v["opened_at"]) for v in entity["versions"] if v["opened_by"] in ("retract", "reactivate"))
    for previous, current in zip(keys, keys[1:]):
        t0, t1 = int(fragments[previous]["tick"]), int(fragments[current]["tick"])
        if any(t0 < b <= t1 for b in breaks):
            continue
        a, b = fragments[previous]["fragment"]["centroid_m"], fragments[current]["fragment"]["centroid_m"]
        if centroid_distance({"centroid_m": a}, {"centroid_m": b}) > OG_SYMPTOMS["split_consecutive_jump_m"]:
            found.append("consecutive_evidence_jump")
            break
    least = OG_SYMPTOMS["split_two_means_min_fragments"]
    if len(keys) >= 2 * least:
        labels, centres = two_means(np.asarray([fragments[k]["fragment"]["descriptor"] for k in keys], dtype=np.float64))
        sizes = [int(np.count_nonzero(labels == c)) for c in (0, 1)]
        if min(sizes) >= least and cosine_similarity(centres[0].tolist(), centres[1].tolist()) \
                < OG_SYMPTOMS["split_two_means_cosine_max"]:
            found.append("two_means_separated")
    return found


def _birth_tick(entity: Mapping[str, Any]) -> int:
    return int(entity["versions"][0]["opened_at"])


def merge_symptoms(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """Public MERGE symptoms of a pair of memory entities.

    ``never_together``: never observed in one frame, descriptor means at cosine >= 0.6, centroids within 1.0 m.
    ``reborn``: one is retracted or dormant and the other was born after it was last seen, cosine >= 0.6 at any
    distance.
    """

    cosine = cosine_similarity(a["descriptor_mean"], b["descriptor_mean"])
    if cosine < OG_SYMPTOMS["merge_cosine_min"]:
        return []
    found = []
    frames_a = {str(item["frame_digest"]) for item in a["evidence"]}
    frames_b = {str(item["frame_digest"]) for item in b["evidence"]}
    if not (frames_a & frames_b) and centroid_distance(a, b) <= OG_SYMPTOMS["merge_centroid_max_m"]:
        found.append("never_together")
    for old, new in ((a, b), (b, a)):
        if old["state"] in ("retracted", "dormant") and _birth_tick(new) > int(old["last_seen_tick"]):
            found.append("reborn")
            break
    return found


# --------------------------------------------------------------------------
# planning on the ledger
# --------------------------------------------------------------------------

def split_plan(ledger: errors.IdentityLedger, closed_id: str, *, partition_of: Mapping[str, str | None]) -> dict[str, list[str]]:
    """Instance -> own keys of one conflated record (unassigned keys go with its plurality in-scope instance)."""

    record = ledger.record_view(closed_id)
    own = errors.plurality({k: v for k, v in record["counts"].items() if errors.in_scope_instance(k)})
    groups: dict[str, list[str]] = {}
    for key in record["keys"]:
        instance = partition_of.get(key)
        groups.setdefault(instance if instance is not None else own, []).append(key)
    return {instance: sorted(keys) for instance, keys in sorted(groups.items())}


def lineage_start(ledger: errors.IdentityLedger, entity_id: str) -> tuple[int, str]:
    keys = ledger.record_view(entity_id)["keys"]
    return (min(ledger.key_tick[k] for k in keys), entity_id)


def merge_groups(ledger: errors.IdentityLedger) -> dict[str, list[str]]:
    """In-scope instance -> its lineages (records whose strict majority it is), canonical first, if two or more."""

    out = {}
    for instance in sorted({ledger.majority_of(rid) for rid in ledger.records} - {None}):
        if not errors.in_scope_instance(instance):
            continue
        lineages = sorted(ledger.carriers_of(instance), key=lambda rid: lineage_start(ledger, rid))
        if len(lineages) >= 2:
            out[instance] = lineages
    return out


def _components(nodes: Sequence[str], edges: Sequence[tuple[str, str]]) -> list[list[str]]:
    parent = {n: n for n in nodes}

    def find(n: str) -> str:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups: dict[str, list[str]] = {}
    for n in nodes:  # ``nodes`` is in canonical order, so each component keeps it
        groups.setdefault(find(n), []).append(n)
    return [members for members in groups.values() if len(members) >= 2]


# --------------------------------------------------------------------------
# one repair
# --------------------------------------------------------------------------

def repair(memory: Mapping[str, Any], ledger: errors.IdentityLedger, *, variant: str, fragments: Mapping[str, Mapping[str, Any]],
           partition_of: Mapping[str, str | None]) -> dict[str, Any]:
    """Run the variant's SPLIT then MERGE at the current tick (the ledger must have applied this tick's log record).

    Returns ``{"memory", "edits", "journal"}``: the repaired, sealed and validated memory (the input object when
    nothing changed, or for OL, which edits only the ledger), the ledger edits in application order (already applied to
    ``ledger``; ``analyse_run`` replays them) and the journal.
    """

    _require(variant in VARIANTS, f"oracle_variant_unknown:{variant}")
    tick = int(memory["tick"])
    _require(ledger.last_tick == tick, "ledger_not_at_memory_tick")
    if variant == "frozen":
        return {"memory": memory, "edits": [], "journal": []}
    transaction_id = oracle_transaction_id(memory, variant=variant)
    feed_back = variant != "OL"
    entities = {str(e["entity_id"]): e for e in memory["entities"]}
    changed: dict[str, dict[str, Any]] = {}
    edits: list[dict[str, Any]] = []
    journal: list[dict[str, Any]] = []

    def current(entity_id: str) -> Mapping[str, Any]:
        return changed.get(entity_id) or entities[entity_id]

    if variant in SPLITS:
        ordinal = 0
        for closed_id in sorted(ledger.conflated):
            symptoms = split_symptoms(entities[closed_id], fragments) if variant == "OG" else []
            if variant == "OG" and not symptoms:
                continue
            plan = split_plan(ledger, closed_id, partition_of=partition_of)
            successors = {}
            for instance in plan:
                successors[opaque_id(transaction_id, closed_id, "p2_oracle_split", ordinal, prefix="entity")] = instance
                ordinal += 1
            if feed_back:
                closed = lm._entity_for_write(entities[closed_id])
                state = str(closed["state"])
                lm._close_version(closed, tick=tick, transaction_id=transaction_id)
                closed["state"] = "retracted"
                lm._open_version(closed, tick=tick, transaction_id=transaction_id, purpose="retract")
                changed[closed_id] = closed
                for new_id, instance in successors.items():
                    changed[new_id] = rebuild_entity(plan[instance], fragments, entity_id=new_id, tick=tick,
                                                     transaction_id=transaction_id, state=state)
            edit = {"kind": "split", "closed": closed_id,
                    "successors": {new_id: plan[instance] for new_id, instance in successors.items()}}
            ledger.apply_split(tick, closed_id, edit["successors"])
            edits.append(edit)
            journal.append({"tick": tick, "kind": "split", "closed": closed_id, "split_of": closed_id,
                            "successors": {new_id: instance for new_id, instance in successors.items()},
                            "symptoms": symptoms})
    removed: set[str] = set()
    if variant in MERGES:
        for instance, lineages in merge_groups(ledger).items():
            found: dict[tuple[str, str], list[str]] = {}
            if variant == "OG":  # symptoms read before any fold of this group
                for n, a in enumerate(lineages):
                    for b in lineages[n + 1:]:
                        if symptoms := merge_symptoms(current(a), current(b)):
                            found[(a, b)] = symptoms
                components = _components(lineages, list(found))
            else:
                components = [lineages]
            for members in components:
                canonical_id, sources = members[0], members[1:]
                if feed_back:
                    survivor = lm._entity_for_write(current(canonical_id))
                    rank = STATE_RANK[str(survivor["state"])]
                    for source_id in sources:
                        source = current(source_id)
                        rank = min(rank, STATE_RANK[str(source["state"])])
                        merge_fields(survivor, source, tick=tick, transaction_id=transaction_id,
                                     state=lm.ENTITY_STATES[rank])
                        removed.add(source_id)
                    changed[canonical_id] = survivor
                edit = {"kind": "merge", "canonical": canonical_id, "sources": list(sources)}
                ledger.apply_merge(tick, canonical_id, sources)
                edits.append(edit)
                journal.append({"tick": tick, "kind": "merge", "instance": instance, "canonical": canonical_id,
                                "sources": list(sources),
                                "symptoms": sorted({s for (a, b), names in found.items()
                                                    if a in members and b in members for s in names})})
    if not feed_back or not edits:
        return {"memory": memory, "edits": edits, "journal": journal}
    merged = {**entities, **changed}
    return {"memory": _sealed_like(memory, [merged[i] for i in sorted(merged) if i not in removed]),
            "edits": edits, "journal": journal}


# --------------------------------------------------------------------------
# runner state around a repair
# --------------------------------------------------------------------------

def inherit_history(history: Mapping[str, Mapping[str, float]], journal: Sequence[Mapping[str, Any]],
                    live_ids: Sequence[str]) -> dict[str, dict[str, float]]:
    """Existence-history summaries (ruling 89-2) after a repair: a SPLIT successor continues its closed record's
    summary, a MERGE canonical keeps its own (as the frozen deduplication does), aliases are dropped."""

    out = {str(k): dict(v) for k, v in history.items()}
    for entry in journal:
        if entry["kind"] == "split" and entry["closed"] in out:
            for new_id in entry["successors"]:
                out[new_id] = dict(out[entry["closed"]])
    live = set(live_ids)
    return {k: v for k, v in sorted(out.items()) if k in live}


def surface_store_after(store: Mapping[str, Any], memory: Mapping[str, Any], full_store: Mapping[str, Any]) -> dict[str, Any]:
    """The runner's kept surface points after a repair: every key some entity's latest evidence names, filled from
    ``full_store`` (the P2 observer's points of every fragment) where the frozen store had already dropped it."""

    wanted = {_key(item) for entity in memory["entities"] for item in entity["evidence"]
              if int(item["tick"]) == int(entity["last_seen_tick"])}
    out = {}
    for key in sorted(wanted):
        if key in store:
            out[key] = store[key]
        elif key in full_store:
            out[key] = full_store[key]
    return out


# --------------------------------------------------------------------------
# OL: the frozen memory relabelled by the oracle partition
# --------------------------------------------------------------------------

def relabelled_memory(memory: Mapping[str, Any], ledger: errors.IdentityLedger, fragments: Mapping[str, Mapping[str, Any]],
                      *, cache: dict[tuple[str, ...], dict[str, Any]] | None = None) -> dict[str, Any]:
    """The frozen memory as the OL ledger partitions it (for the first-paper metrics of variant OL).

    A memory entity whose evidence is exactly its ledger record's (no shadow) is kept.  Every other ledger record is
    rebuilt from its own evidence (``rebuild_entity``) in the best state of the memory entities that hold its
    evidence (active > dormant > retracted).  A split-closed entity is kept, retracted.  Sources the oracle merged
    away are left out.  ``cache`` (keyed by the record's sorted keys and state) avoids rebuilding unchanged records.
    """

    tick = int(memory["tick"])
    transaction_id = oracle_transaction_id(memory, variant="OL")
    holder = {_key(item): entity for entity in memory["entities"] for item in entity["evidence"]}
    entities = {str(e["entity_id"]): e for e in memory["entities"]}
    out = []
    for entity_id, entity in entities.items():
        if entity_id in ledger.closed:
            closed = lm._entity_for_write(entity)
            if closed["state"] != "retracted":
                lm._close_version(closed, tick=tick, transaction_id=transaction_id)
                closed["state"] = "retracted"
                lm._open_version(closed, tick=tick, transaction_id=transaction_id, purpose="retract")
            out.append(closed)
    for entity_id in sorted(ledger.records):
        view = ledger.record_view(entity_id)
        keys = view["keys"]
        same = entity_id in entities and not ledger.records[entity_id].shadow \
            and {_key(item) for item in entities[entity_id]["evidence"]} == set(keys)
        if same:
            out.append(entities[entity_id])
            continue
        state = lm.ENTITY_STATES[min(STATE_RANK[str(holder[k]["state"])] for k in keys)]
        slot = (entity_id, state, *keys)
        if cache is not None and slot in cache:
            out.append(cache[slot])
            continue
        built = rebuild_entity(keys, fragments, entity_id=entity_id, tick=tick, transaction_id=transaction_id, state=state)
        if cache is not None:
            cache[slot] = built
        out.append(built)
    return _sealed_like(memory, sorted(out, key=lambda e: str(e["entity_id"])))


__all__ = [
    "MERGES", "OG_SYMPTOMS", "SPLITS", "VARIANTS", "inherit_history", "lineage_start", "merge_fields", "merge_groups",
    "merge_symptoms", "rebuild_entity", "relabelled_memory", "repair", "split_plan", "split_symptoms",
    "surface_store_after", "two_means",
]
