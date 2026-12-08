"""P2-03c-1: the mechanism check M1, an open-loop reading on the T-B1 trajectory (P2-dev, design set).

Registered in docs/DECISIONS.md, "Ruling on 2026-12-08: P2-03c, constrained repair after B1".  Planned: reviewed by
the user before any run (D-059).

``M1Reading`` is the ``reading`` hook of ``p2_03b_revision.RevisedArmObserver`` in a replay of a ``T_B1`` job under
the ``archived`` closure.  It executes nothing, so the replay is the stored job.  At every repair tick, before that
tick's decisions:

1. public: the fold entries are brought up to the tick (``FoldLines``: the edits of the previous repair tick, then
   the log records since), and the rows of families F, F_kway, G and, on the CF front end, CF and CF_x are
   generated (``p2_03c_candidates``) and sealed (chained, as the registered rows);
2. only then private: the rows are labelled by the registered teacher rules, and the tick is read.

Quantities (the ruling's M1 item and implementer's readings 1, 3, 4 and 6):

- Population of ``a``: every conflated record of the tick (two or more in-scope instances) with no teacher-positive
  registered SPLIT row.  Its class is ``2`` (registered SPLIT rows, all negative), ``1c`` (none, two of its
  fragments share a frame) or ``0`` (none).  ``misplaced`` is its in-scope fragments outside its strict in-scope
  majority (all of them when it has none), as D-B1 counts them.
- Gain of a family on a record-tick: the largest teacher gain among that family's positive rows of the record (0 when
  it has none); ``F+G`` is the larger of F and G, since one SPLIT is executed per record and tick.
- ``a`` of a family = sum of gains / sum of misplaced, over the population, pooled over the episodes.
- Piece pair (CF): two live records with the same in-scope strict majority X and one common frame in which each
  holds a fragment labelled X.  ``b_tick`` = pair-ticks with a CF row at that tick / pair-ticks.  ``b_pair`` =
  distinct pairs with a CF row at some tick while they are a piece pair / distinct pairs.  ``b_first`` = distinct
  pairs with a CF row at the first repair tick at which they are a piece pair / distinct pairs.  CF precision =
  CF rows whose two records have the same in-scope strict majority / CF rows.  Each is also read for a subset of
  the mask relations and with the descriptor-mean cosine at or above the registered MERGE minimum.
- The exhaustive rule (ruling R1; the user, 2026-12-08: test it with one variable changed).  The last relation
  subset adds ``apart`` (family CF_x), so its rows are every pair of records that share a frame of the window,
  whatever their masks.  It is read on the same replay, rows and labels as CF, and differs from it in the
  candidate rule only.  No line reads it.
- Scope of a CF row (the user, 2026-12-08; measured only, no line reads it).  Each of its two records is ``x``
  (it has an in-scope strict majority), ``m`` (it holds in-scope fragments and has no strict majority) or ``o`` (it
  holds no in-scope fragment: structure, unlabelled or spawned after reload).  The row's scope is the two letters
  in order: ``oo``, ``mo``, ``mm``, ``ox``, ``mx`` or ``xx``.  Positive rows are ``xx`` rows with one majority, so
  CF precision counts every other row, ``oo`` included, as a negative.

Decision (``decision``): G is included on a front end when ``a(F+G) - a(F)`` is at least ``G_MIN_ADDED``; the front
end proceeds to P2-03c-2 when ``a`` of the included families is at least its line; CF is built when its recall
(the quantity named in the protocol: ``b_pair``, ruled by the user on 2026-12-08) and its precision are at least
their lines.

Example.  Tick 20: record r holds mug x3 and bowl x2 (the bowl fragments came with a record the deduplication
folded into r at tick 10); no registered symptom fires, so r is class ``0`` with 2 misplaced fragments.  Its F row
{bowl, bowl} | {mug, mug, mug} is positive with gain 2.  If r is the only record of the population, ``a(F)`` = 2/2.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Any, Mapping, Sequence

from identity_revision import p2_02_errors as errors
from identity_revision import p2_03b_candidates as cands
from identity_revision import p2_03b_d_b1 as d_b1
from identity_revision import p2_03b_teacher as teacher
from identity_revision import p2_03c_candidates as rows_c
from identity_revision.p2_03c_constraints import FoldLines

SCHEMA_VERSION = "p2-03c-m1-v1"
CLASSES = ("0", "1c", "2")
REACH_FAMILIES = ("F", "F_kway", "G", "F+G")
#: The included families before the G rule, and with G.
BASE_FAMILY, WITH_G = "F", "F+G"
A_MIN = {"instance": 0.10, "sam2": 0.39}
G_MIN_ADDED = 0.05
REALISED_FACTOR = 0.57
CF_FRONT_ENDS = ("sam2",)
CF_B_MIN = 0.88
CF_PRECISION_MIN = 0.5
CF_QUANTITIES = ("b_tick", "b_pair", "b_first")
CF_COSINE_MIN = cands.MERGE_COSINE_MIN
#: Relation subsets the CF reading is repeated on: the ruled candidate rule is the third (without the cosine
#: condition), the fourth is the exhaustive rule.
CF_RELATION_SETS = (("nested",), ("nested", "overlapping"), rows_c.CF_RELATIONS, rows_c.PAIR_RELATIONS)
CF_FAMILIES = ("CF", "CF_x")
#: Scopes of a CF row: the two records' kinds (``o``, ``m``, ``x``; module docstring), sorted.
CF_SCOPES = ("oo", "mo", "mm", "ox", "mx", "xx")
JOB = {"arm": "T_B1", "variant": "archived"}


class P2ReadingError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2ReadingError(code)


def protocol_constants() -> dict[str, Any]:
    """The registered constants, as ``configs/p2/p2_03c_protocol.json`` must state them under ``m1``."""

    return {"schema_version": SCHEMA_VERSION, "job": dict(JOB), "classes": list(CLASSES), "a_min": dict(A_MIN),
            "g_min_added": G_MIN_ADDED, "realised_factor": REALISED_FACTOR, "cf_front_ends": list(CF_FRONT_ENDS),
            "cf_b_min": CF_B_MIN, "cf_precision_min": CF_PRECISION_MIN, "cf_quantities": list(CF_QUANTITIES),
            "cf_cosine_min": CF_COSINE_MIN}


def validate_protocol(config: Mapping[str, Any]) -> None:
    """The configuration states the constants of this module and of the candidate module, and a CF quantity."""

    for name, expected in (("m1", protocol_constants()), ("candidates", rows_c.protocol_constants())):
        block = config.get(name) or {}
        differing = sorted(key for key in expected if block.get(key) != expected[key])
        _require(not differing, f"{name}_config_differs:" + ",".join(differing))
    _require(config["m1"].get("cf_line_quantity") in CF_QUANTITIES, "cf_line_quantity_unknown")


# --------------------------------------------------------------------------
# private readings (after the seal)
# --------------------------------------------------------------------------

def label_rows(rows: Sequence[Mapping[str, Any]], keys_of: Mapping[str, Any], labels: Mapping[str, str | None]
               ) -> dict[str, dict[str, Any]]:
    """Candidate ID -> the registered teacher label (``split_label`` on the parts, ``merge_label`` on the records)."""

    out = {}
    for row in rows:
        if row["type"] == "split":
            out[row["candidate_id"]] = teacher.split_label(row["parts"], labels)
        else:
            older, younger = row["records"]
            out[row["candidate_id"]] = teacher.merge_label(sorted(keys_of[older]), sorted(keys_of[younger]), labels)
    return out


def in_scope_majorities(ledger: errors.IdentityLedger) -> dict[str, str]:
    """Live record -> its in-scope strict majority (records without one are left out)."""

    out = {}
    for entity_id, record in ledger.records.items():
        majority = errors.strict_majority({k: v for k, v in record.counts.items() if errors.in_scope_instance(k)})
        if majority is not None:
            out[entity_id] = majority
    return out


def piece_pairs(ledger: errors.IdentityLedger) -> set[tuple[str, str]]:
    """The piece pairs of the ledger's live records (module docstring), each as a sorted pair of record IDs."""

    carriers: dict[str, list[str]] = {}
    for entity_id, majority in in_scope_majorities(ledger).items():
        carriers.setdefault(majority, []).append(entity_id)
    out = set()
    for instance, members in carriers.items():
        for a, b in combinations(sorted(members), 2):
            small, large = sorted((ledger.records[a].frames, ledger.records[b].frames), key=len)
            if any(instance in found and instance in large.get(digest, ()) for digest, found in small.items()):
                out.add((a, b))
    return out


def record_scope(keys: Sequence[str], labels: Mapping[str, str | None]) -> str:
    """``x``, ``m`` or ``o`` (module docstring) of a record's evidence keys."""

    if teacher.in_scope_majority(keys, labels) is not None:
        return "x"
    return "m" if d_b1.in_scope_count(keys, labels) else "o"


def offer_tag(row: Mapping[str, Any]) -> str:
    """``<strongest relation>:<1 when the descriptor-mean cosine passes the MERGE minimum, else 0>`` of a CF row."""

    return f"{row['strongest']}:{int(float(row['scores']['f_cosine']) >= CF_COSINE_MIN)}"


# --------------------------------------------------------------------------
# the hook
# --------------------------------------------------------------------------

class M1Reading:
    """The reading hook (``frame`` per frame, ``repair_tick`` per repair tick; module docstring)."""

    def __init__(self, *, front_end: str) -> None:
        _require(front_end in A_MIN, f"front_end_unknown:{front_end}")
        self.front_end = front_end
        self.cf = front_end in CF_FRONT_ENDS
        self.folds = FoldLines()
        self.window: list[tuple[str, list[str], Mapping[tuple[str, str, str], str]]] = []
        self.last_repair: int | None = None
        self.seals: list[dict[str, Any]] = []
        self.rows = {family: Counter() for family in rows_c.FAMILIES}
        self.reach = {name: {"record_ticks": 0, "misplaced": 0, "gain": Counter(), "with_rows": Counter(),
                             "with_positive": Counter()} for name in CLASSES}
        self.cf_rows: Counter = Counter()             # "<tag>" -> rows; "<tag>|positive" -> positive rows
        self.cf_scope: Counter = Counter()            # "<tag>|<scope>" -> rows
        self.pair_ticks = 0
        self.pair_ticks_offered: Counter = Counter()  # tag -> pair-ticks with a CF row of that tag
        self.pairs: dict[tuple[str, str], dict[str, Any]] = {}

    def frame(self, observer: Any, *, tick: int, frame_digest: str, fragment_ids: Sequence[str],
              relations: Mapping[tuple[str, str, str], str]) -> None:
        if self.cf:
            self.window.append((str(frame_digest), [str(f) for f in fragment_ids], relations))

    def _catch_up(self, observer: Any, memory: Mapping[str, Any], tick: int) -> None:
        if self.last_repair is not None:
            self.folds.apply_edits(self.last_repair, observer.edits_by_tick.get(self.last_repair, []))
        log = memory["transaction_log"]
        pending = int(tick) - self.folds.last_tick
        _require(0 < pending <= len(log), f"log_does_not_reach_the_tick:{tick}")
        for record in log[len(log) - pending:]:
            self.folds.apply_log_record(record)
        _require(self.folds.last_tick == int(tick), f"log_does_not_end_at_the_tick:{tick}")
        self.last_repair = int(tick)

    def repair_tick(self, observer: Any, *, memory: Mapping[str, Any], tick: int, rows: Sequence[Mapping[str, Any]]) -> None:
        # ---- public: fold entries, rows, seal ----
        self._catch_up(observer, memory, tick)
        entities = {str(e["entity_id"]): e for e in memory["entities"]}
        _require(set(entities) == set(self.folds.keys), f"fold_lines_differ_from_memory:{tick}")
        registered: dict[str, list[Mapping[str, Any]]] = {}
        for row in rows:
            if row["type"] == "split":
                registered.setdefault(str(row["records"][0]), []).append(row)
        made = rows_c.fold_line_rows(tick, entities, self.folds)
        taken: dict[str, set] = {}
        for row in [*rows, *made]:
            if row["type"] == "split" and row.get("family", "registered") != "F_kway":
                taken.setdefault(str(row["records"][0]), set()).add(rows_c.partition_of(row["parts"]))
        for entity_id in sorted(registered):
            if not any(set(row["symptoms"]) & set(rows_c.POSITION_SYMPTOMS) for row in registered[entity_id]):
                continue
            record = cands.Record(entities[entity_id], observer.fragments, observer.cp)
            made.extend(rows_c.position_rows(tick, record, observer.fragments, observer.relations,
                                             s1_mode=observer.s1_mode, taken=taken[entity_id]))
        if self.cf:
            made.extend(rows_c.covisible_rows(tick, self.window, self.folds.owner, entities, exhaustive=True))
            self.window = []
        _require(len({row["candidate_id"] for row in made}) == len(made), f"candidate_id_duplicate:{tick}")
        previous = self.seals[-1]["seal"] if self.seals else None
        self.seals.append(cands.seal_rows(previous, tick, made))

        # ---- private, after the seal: labels, the population of ``a``, the piece pairs ----
        labels, ledger = observer.labels, observer.ledger
        _require({rid: record.keys for rid, record in ledger.records.items()} == self.folds.keys,
                 f"fold_lines_differ_from_the_ledger:{tick}")
        marks = label_rows(made, self.folds.keys, labels)
        best: dict[str, dict[str, int]] = {}
        offered: dict[str, set[str]] = {}
        for row in made:
            family, mark = row["family"], marks[row["candidate_id"]]
            self.rows[family]["rows"] += 1
            self.rows[family]["positive"] += int(mark["positive"])
            if row["type"] != "split":
                continue
            entity_id = str(row["records"][0])
            offered.setdefault(entity_id, set()).add(family)
            if mark["positive"]:
                found = best.setdefault(entity_id, {})
                found[family] = max(found.get(family, 0), int(mark["gain"]))
        registered_marks = observer.labels_by_tick[tick]["labels"]
        for entity_id in sorted(ledger.conflated):
            own_rows = registered.get(entity_id, [])
            if any(registered_marks[row["candidate_id"]]["positive"] for row in own_rows):
                continue  # classes 3, 4 and 5: the registered candidates reach the record at this tick
            own = sorted(ledger.records[entity_id].keys)
            name = "2" if own_rows else ("1c" if d_b1.has_same_frame_pair(own) else "0")
            entry = self.reach[name]
            entry["record_ticks"] += 1
            entry["misplaced"] += d_b1.in_scope_count(own, labels) - teacher.in_place([own], labels)
            gains = best.get(entity_id, {})
            for family in offered.get(entity_id, ()):
                entry["with_rows"][family] += 1
            for family, gain in gains.items():
                entry["with_positive"][family] += 1
                entry["gain"][family] += gain
            both = max(gains.get("F", 0), gains.get("G", 0))
            entry["gain"][WITH_G] += both
            entry["with_positive"][WITH_G] += int(both > 0)
        if not self.cf:
            return
        tags = {tuple(sorted(row["records"])): offer_tag(row) for row in made if row["family"] in CF_FAMILIES}
        kinds: dict[str, str] = {}
        for row in made:
            if row["family"] in CF_FAMILIES:
                tag = offer_tag(row)
                self.cf_rows[tag] += 1
                self.cf_rows[f"{tag}|positive"] += int(marks[row["candidate_id"]]["positive"])
                for entity_id in row["records"]:
                    if entity_id not in kinds:
                        kinds[entity_id] = record_scope(sorted(self.folds.keys[entity_id]), labels)
                self.cf_scope[f"{tag}|{''.join(sorted(kinds[entity_id] for entity_id in row['records']))}"] += 1
        for pair in sorted(piece_pairs(ledger)):
            known = pair in self.pairs
            entry = self.pairs.setdefault(pair, {"first_tick": int(tick), "offers": set(), "first_offer": None})
            self.pair_ticks += 1
            tag = tags.get(pair)
            if tag is None:
                continue
            self.pair_ticks_offered[tag] += 1
            entry["offers"].add(tag)
            if not known:
                entry["first_offer"] = tag

    def outputs(self) -> dict[str, Any]:
        """The episode's reading, JSON-ready (``summarise`` reads it)."""

        body: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION, "front_end": self.front_end, "repair_ticks": len(self.seals),
            "folds": self.folds.folds,
            "seal": {"last": self.seals[-1]["seal"] if self.seals else None, "rows": sum(s["rows"] for s in self.seals)},
            "rows": {family: {"rows": int(count["rows"]), "positive": int(count["positive"])}
                     for family, count in self.rows.items()},
            "reach": {name: {"record_ticks": entry["record_ticks"], "misplaced": entry["misplaced"],
                             **{field: {family: int(entry[field][family]) for family in REACH_FAMILIES}
                                for field in ("gain", "with_rows", "with_positive")}}
                      for name, entry in self.reach.items()},
            "cf": None}
        if self.cf:
            offers, first = Counter(), Counter()
            for entry in self.pairs.values():
                offers["|".join(sorted(entry["offers"]))] += 1
                first[entry["first_offer"] or ""] += 1
            body["cf"] = {"rows": dict(sorted(self.cf_rows.items())), "scope": dict(sorted(self.cf_scope.items())),
                          "pair_ticks": self.pair_ticks,
                          "pair_ticks_offered": dict(sorted(self.pair_ticks_offered.items())), "pairs": len(self.pairs),
                          "pairs_by_offers": dict(sorted(offers.items())), "pairs_by_first_offer": dict(sorted(first.items()))}
        return body


# --------------------------------------------------------------------------
# after the runs: the pooled reading and the decision
# --------------------------------------------------------------------------

def _ratio(numerator: int, denominator: int) -> float | None:
    return (numerator / denominator) if denominator else None


def _kept(tag: str, relations: Sequence[str], cosine: bool) -> bool:
    relation, passes = tag.split(":")
    return relation in relations and (not cosine or passes == "1")


def cf_variant(cf: Mapping[str, Any], relations: Sequence[str], *, cosine: bool) -> dict[str, Any]:
    """Recall and precision of the CF rule restricted to ``relations`` (and to rows that pass the cosine minimum)."""

    rows = sum(n for tag, n in cf["rows"].items() if "|" not in tag and _kept(tag, relations, cosine))
    positive = sum(n for tag, n in cf["rows"].items() if tag.endswith("|positive") and _kept(tag.split("|")[0], relations, cosine))
    ticks = sum(n for tag, n in cf["pair_ticks_offered"].items() if _kept(tag, relations, cosine))
    pairs = sum(n for offers, n in cf["pairs_by_offers"].items()
                if offers and any(_kept(tag, relations, cosine) for tag in offers.split("|")))
    first = sum(n for tag, n in cf["pairs_by_first_offer"].items() if tag and _kept(tag, relations, cosine))
    scope = {name: sum(n for key, n in cf["scope"].items()
                       if key.endswith(f"|{name}") and _kept(key.split("|")[0], relations, cosine)) for name in CF_SCOPES}
    _require(sum(scope.values()) == rows and positive <= scope["xx"], "cf_scope_counts_differ")
    return {"relations": list(relations), "cosine_condition": bool(cosine), "rows": rows, "positive": positive,
            "precision": _ratio(positive, rows), "b_tick": _ratio(ticks, cf["pair_ticks"]),
            "b_pair": _ratio(pairs, cf["pairs"]), "b_first": _ratio(first, cf["pairs"]),
            "scope": scope, "same_among_xx": _ratio(positive, scope["xx"])}


def summarise(episodes: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Episode -> ``M1Reading.outputs``, pooled in episode order: ``a`` per family (by class and over the three
    classes) and, on the CF front end, the CF reading of every relation subset with and without the cosine."""

    _require(len(episodes) > 0, "no_episode")
    fronts = {body["front_end"] for body in episodes.values()}
    _require(len(fronts) == 1, "episodes_of_several_front_ends")
    (front_end,) = fronts
    rows = {family: Counter() for family in rows_c.FAMILIES}
    reach = {name: {"record_ticks": 0, "misplaced": 0, "gain": Counter(), "with_rows": Counter(), "with_positive": Counter()}
             for name in CLASSES}
    cf: dict[str, Any] = {"rows": Counter(), "scope": Counter(), "pair_ticks": 0, "pair_ticks_offered": Counter(), "pairs": 0,
                          "pairs_by_offers": Counter(), "pairs_by_first_offer": Counter()}
    for episode in sorted(episodes):
        body = episodes[episode]
        _require(body["schema_version"] == SCHEMA_VERSION, f"reading_schema_differs:{episode}")
        for family in rows_c.FAMILIES:
            rows[family].update(body["rows"][family])
        for name in CLASSES:
            for field in ("record_ticks", "misplaced"):
                reach[name][field] += int(body["reach"][name][field])
            for field in ("gain", "with_rows", "with_positive"):
                reach[name][field].update(body["reach"][name][field])
        if body["cf"] is not None:
            for field in ("pair_ticks", "pairs"):
                cf[field] += int(body["cf"][field])
            for field in ("rows", "scope", "pair_ticks_offered", "pairs_by_offers", "pairs_by_first_offer"):
                cf[field].update(body["cf"][field])
    misplaced = sum(reach[name]["misplaced"] for name in CLASSES)
    out: dict[str, Any] = {
        "front_end": front_end, "episodes": len(episodes),
        "rows": {family: {"rows": int(rows[family]["rows"]), "positive": int(rows[family]["positive"])}
                 for family in rows_c.FAMILIES},
        "population": {"record_ticks": sum(reach[name]["record_ticks"] for name in CLASSES), "misplaced": misplaced},
        "a": {family: _ratio(sum(reach[name]["gain"][family] for name in CLASSES), misplaced) for family in REACH_FAMILIES},
        "by_class": {name: {"record_ticks": reach[name]["record_ticks"], "misplaced": reach[name]["misplaced"],
                            "a": {family: _ratio(reach[name]["gain"][family], reach[name]["misplaced"])
                                  for family in REACH_FAMILIES},
                            "record_ticks_with_rows": {family: int(reach[name]["with_rows"][family])
                                                       for family in REACH_FAMILIES if family != WITH_G},
                            "record_ticks_with_positive": {family: int(reach[name]["with_positive"][family])
                                                           for family in REACH_FAMILIES}}
                     for name in CLASSES},
        "per_episode_a": {episode: {family: _ratio(sum(body["reach"][name]["gain"][family] for name in CLASSES),
                                                   sum(body["reach"][name]["misplaced"] for name in CLASSES))
                                    for family in (BASE_FAMILY, WITH_G)} for episode, body in sorted(episodes.items())},
        "cf": None}
    if front_end in CF_FRONT_ENDS:
        totals = {field: (dict(sorted(value.items())) if isinstance(value, Counter) else value) for field, value in cf.items()}
        out["cf"] = {"counts": totals,
                     "variants": [cf_variant(totals, relations, cosine=cosine)
                                  for relations in CF_RELATION_SETS for cosine in (False, True)]}
    return out


def decision(summary: Mapping[str, Any], *, cf_line_quantity: str) -> dict[str, Any]:
    """The M1 rules on a front end's pooled reading (module docstring).  ``cf_line_quantity`` names the recall the
    CF line reads (the protocol's ``m1.cf_line_quantity``)."""

    front_end = summary["front_end"]
    _require(cf_line_quantity in CF_QUANTITIES, f"cf_line_quantity_unknown:{cf_line_quantity}")
    base, with_g = summary["a"][BASE_FAMILY], summary["a"][WITH_G]
    _require(base is not None and with_g is not None, "empty_population")
    g_included = (with_g - base) >= G_MIN_ADDED
    a = with_g if g_included else base
    out: dict[str, Any] = {
        "front_end": front_end, "a_f": base, "a_f_with_g": with_g, "g_added": with_g - base, "g_min_added": G_MIN_ADDED,
        "g_included": bool(g_included), "families": ["F", "G"] if g_included else ["F"], "a": a,
        "a_min": A_MIN[front_end], "proceeds": bool(a >= A_MIN[front_end]), "cf": None}
    if front_end in CF_FRONT_ENDS:
        (ruled,) = [v for v in summary["cf"]["variants"]
                    if tuple(v["relations"]) == tuple(rows_c.CF_RELATIONS) and not v["cosine_condition"]]
        recall, precision = ruled[cf_line_quantity], ruled["precision"]
        _require(recall is not None and precision is not None, "no_piece_pair_or_no_cf_row")
        out["cf"] = {"quantity": cf_line_quantity, "recall": recall, "b_min": CF_B_MIN, "precision": precision,
                     "precision_min": CF_PRECISION_MIN, **{name: ruled[name] for name in CF_QUANTITIES},
                     "built": bool(recall >= CF_B_MIN and precision >= CF_PRECISION_MIN)}
    return out


__all__ = ["A_MIN", "CF_B_MIN", "CF_FRONT_ENDS", "CF_PRECISION_MIN", "CF_QUANTITIES", "CF_SCOPES", "CLASSES", "G_MIN_ADDED", "JOB",
           "M1Reading", "P2ReadingError", "REACH_FAMILIES", "REALISED_FACTOR", "SCHEMA_VERSION", "cf_variant", "decision",
           "in_scope_majorities", "label_rows", "offer_tag", "piece_pairs", "protocol_constants", "record_scope", "summarise",
           "validate_protocol"]
