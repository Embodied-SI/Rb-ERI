"""P2-S3 for constrained repair (CR): the learned arm CR, its tables and the selection reading.

Registered in docs/DECISIONS.md, "Ruling on 2026-12-10: P2-S3 supplement of P2-03b-P for the learned CR heads"
(items S3 to S5), and "Ruling on 2026-12-13: rounds r1 and t1 run under U on both front ends" (the check S-sel-t1).
Planned: reviewed by the user before any run (D-059).

``LearnedObserver`` is the harvest observer of T-CR (``p2_03c_harvest.HarvestObserver``: same rows, same columns,
same seal, same links and ``veto`` filter, same executor and second pass) in which head set CR decides:

- first pass: a row is accepted when its head's sigmoid is at least 0.5 (``p2_03b_arms.decide("learned", ...)``)
  and the row is ordered by that probability; ``p2_03c_arms.select`` then picks as for T-CR (one SPLIT per record,
  equal scores in the order registered, F, G; MERGE one to one, not on a record being split);
- second pass: the MERGE head on the second-pass rows, as ``p2_03b_revision`` decides for a learned arm;
- ``refuse``: ``"none"``; ``"FG"`` accepts no F or G row (the reported arm of item S6); ``"all"`` accepts no row
  (the integrity check of item S5: the run must end in the frozen job's final memory).

Rows are still labelled after the seal: the labels are the targets of round r1 and give the amortization error
per family.  No label reaches a decision.  The probabilities of each pass go to the stream.

Example of the block ``learned`` in the observer summary::

    {"arm": "CR", "configuration": "W", "refuse": "none",
     "agreement": {"registered:split": {"rows": 46092, "positives": 52, "accepted": 61, "accepted_positive": 40,
                                        "false_accept": 21, "false_refuse": 12}, ...,
                   "second_pass:merge": {...}}}

Tables.  ``stream_tables`` builds, house by house, the tables ``p2_03c_heads.table`` builds from groups, so that
the rows of a front end never exist as row dictionaries; ``concat`` joins the houses' tables for
``p2_03c_heads.train_tables``.

Selection reading (items S3 and S5).  ``selection_reading`` takes, per selection house, the IDF1 of the frozen
job, of the T-CR job (round r0) and of CR under each configuration::

    selection_reading({"h1": {"frozen": 0.40, "T_CR": 0.52, "W": 0.47, "U": 0.48}, ...})
    -> {"houses": 47, "mean_idf1": {...}, "configuration": {"chosen": "U", ...},
        "s_sel": {"passed": True, "learned_minus_frozen": 0.08, "ceiling_minus_frozen": 0.12, ...}}

S-sel-t1 (ruling of 2026-12-13).  ``selection_reading_t1`` takes, per selection house, the IDF1 of the frozen job,
of the T-CR job and of CR of the chosen configuration under the t0 heads and under the t1 heads (head seed 7), and
reads the check S-sel on the t1 heads::

    selection_reading_t1({"h1": {"frozen": 0.40, "T_CR": 0.52, "t0": 0.41, "t1": 0.47}, ...})
    -> {"houses": 47, "mean_idf1": {...}, "t1_minus_t0": 0.06,
        "s_sel": {"passed": True, "learned_minus_frozen": 0.07, "ceiling_minus_frozen": 0.12, "needed": 0.06, ...}}
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from identity_revision import p2_03b_arms as arms
from identity_revision import p2_03c_arms as arms_c
from identity_revision import p2_03c_harvest as harvest
from identity_revision import p2_03c_heads as heads

SCHEMA_VERSION = "p2-03c-learned-v1"
ARM = "CR"
#: refuse -> the SPLIT families whose rows are never accepted; "all" also refuses every MERGE row.
REFUSALS = {"none": (), "FG": ("F", "G"), "all": heads.SPLIT_FAMILIES}
SECOND_PASS = "second_pass:merge"
PROBABILITY_DECIMALS = 6
SELECTION_ARMS = ("frozen", "T_CR", *heads.CONFIGURATIONS)
#: The arms of the check S-sel-t1: ``t0`` and ``t1`` are CR of the chosen configuration under those heads.
T1_ARMS = ("frozen", "T_CR", "t0", "t1")
#: The head seed of the t1 heads read by S-sel-t1: the seed of the t0 heads, so that t1 - t0 changes the rows only.
S_SEL_T1_SEED = 7
AGREEMENT_FIELDS = ("rows", "positives", "accepted", "accepted_positive")


class P2LearnedError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2LearnedError(code)


def protocol_constants() -> dict[str, Any]:
    """The registered constants, as ``configs/p2/p2_03c_heads.json`` must state them under ``learned``."""

    return {"schema_version": SCHEMA_VERSION, "arm": ARM, "accept_probability": arms.ACCEPT_PROBABILITY,
            "refusals": {name: list(families) for name, families in REFUSALS.items()},
            "selection_arms": list(SELECTION_ARMS), "t0_seed": 7, "t1_seeds": [7, 19, 31, 43, 59],
            "selection_arms_t1": list(T1_ARMS), "s_sel_t1_seed": S_SEL_T1_SEED}


def validate_protocol(config: Mapping[str, Any]) -> None:
    block = config.get("learned") or {}
    differing = sorted(key for key, value in protocol_constants().items() if block.get(key) != value)
    _require(not differing, "p2_03c_learned_config_differs:" + ",".join(differing))


class LearnedObserver(harvest.HarvestObserver):
    """CR: head set CR decides on the rows of T-CR (module docstring)."""

    def __init__(self, *, scorer: Any, refuse: str = "none", **kwargs: Any) -> None:
        _require(refuse in REFUSALS, f"refusal_unknown:{refuse}")
        super().__init__(**kwargs)  # built as T-CR: its families, links, fold facts and sink
        self.scorer = scorer
        self.decision = "learned"  # read by the second pass and by the summary's agreement counts
        self.constrained_arm = ARM
        self.variant = f"p2_03c:{ARM}"
        self.refuse = refuse
        self.agreement: Counter = Counter()
        self._probabilities: dict[int, dict[str, float]] = {}

    # -- decisions ------------------------------------------------------------

    def _kept(self, rows: Sequence[Mapping[str, Any]], accepted: set[str]) -> set[str]:
        if self.refuse == "all":
            return set()
        refused = REFUSALS[self.refuse]
        return {row["candidate_id"] for row in rows if row["candidate_id"] in accepted
                and not (row["type"] == "split" and arms_c.family_of(row) in refused)}

    def _learned(self, rows: Sequence[Mapping[str, Any]], which: int) -> tuple[set[str], dict[str, float]]:
        probabilities = self.scorer(rows) if rows else {}
        self._probabilities[which] = probabilities
        accepted, score = arms.decide("learned", rows, probabilities=probabilities)
        return self._kept(rows, accepted), score

    def _first(self, rows: Sequence[Mapping[str, Any]], labels: Mapping[str, Any]) -> tuple[set[str], dict[str, float]]:
        """In place of ``p2_03c_arms.decide`` during this observer's repair; ``labels`` is not read."""

        return self._learned(rows, 1)

    def _decide(self, rows: Sequence[Mapping[str, Any]], labels: Mapping[str, Any] | None
                ) -> tuple[set[str], dict[str, float], dict[str, float]]:
        accepted, score = self._learned(rows, 2)
        return accepted, score, {}  # the probabilities go to the stream, not to memory

    def _repair(self, state: dict[str, Any], tick: int) -> None:
        self._probabilities = {}
        registered = arms_c.decide
        arms_c.decide = self._first  # ConstrainedArmObserver._repair looks the decision up by this name
        try:
            super()._repair(state, tick)
        finally:
            arms_c.decide = registered

    # -- stream and counts ----------------------------------------------------

    def _pass_fields(self, tick: int, second: bool) -> dict[str, Any]:
        found = self._probabilities.pop(2 if second else 1, {})
        return {"probabilities": {cid: round(float(p), PROBABILITY_DECIMALS) for cid, p in sorted(found.items())}}

    def _flush(self, tick: int) -> None:
        decided, block = self.decisions_by_tick[tick], self.labels_by_tick[tick]
        for entry in self._pending:  # before the labels are slimmed
            second = entry.get("pass") == 2
            accepted = set((decided["second_pass"] if second else decided)["accepted"])
            labels = (block["second_pass"] if second else block)["labels"]
            for row in entry["candidates"]:
                name = SECOND_PASS if second else f"{row['family']}:{row['type']}"
                positive, took = bool(labels[row["candidate_id"]]["positive"]), row["candidate_id"] in accepted
                self.agreement[f"{name}|rows"] += 1
                self.agreement[f"{name}|positives"] += int(positive)
                self.agreement[f"{name}|accepted"] += int(took)
                self.agreement[f"{name}|accepted_positive"] += int(took and positive)
        super()._flush(tick)

    def summary(self) -> dict[str, Any]:
        body = super().summary()
        names = sorted({key.split("|")[0] for key in self.agreement})
        table = {}
        for name in names:
            entry = {field: int(self.agreement[f"{name}|{field}"]) for field in AGREEMENT_FIELDS}
            entry["false_accept"] = entry["accepted"] - entry["accepted_positive"]
            entry["false_refuse"] = entry["positives"] - entry["accepted_positive"]
            table[name] = entry
        body["learned"] = {"schema_version": SCHEMA_VERSION, "arm": ARM, "configuration": self.scorer.configuration,
                           "refuse": self.refuse, "agreement": table}
        return body


# --------------------------------------------------------------------------
# tables from streams
# --------------------------------------------------------------------------

def stream_tables(path: Path | str, *, episode: str, house: str) -> dict[str, dict[str, Any]]:
    """Per head, the rows of one job's stream as ``p2_03c_heads.table`` builds them: ``fields``, ``x`` (float64),
    ``y``, ``group`` (the index of the sealed pass among the stream's passes with rows) and ``houses`` (the house).
    One read of the stream; its chain is checked on the way."""

    parts: dict[str, list] = {head: [] for head in heads.HEADS}
    targets: dict[str, list] = {head: [] for head in heads.HEADS}
    group: dict[str, list] = {head: [] for head in heads.HEADS}
    for index, entry in enumerate(harvest.iter_groups(path, episode=episode, house=house)):
        for head in heads.HEADS:
            rows = [row for row in entry["rows"] if row["type"] == head]
            if not rows:
                continue
            parts[head].append(np.asarray([heads.row_values(row, heads.COLUMNS[head]) for row in rows], dtype=np.float64))
            targets[head].append(np.asarray([float(bool(entry["labels"][row["candidate_id"]]["positive"])) for row in rows]))
            group[head].append(np.full(len(rows), index, dtype=np.int64))
    out = {}
    for head in heads.HEADS:
        names, empty = heads.COLUMNS[head], not parts[head]
        out[head] = {"fields": names, "houses": [house],
                     "x": np.zeros((0, len(names))) if empty else np.concatenate(parts[head]),
                     "y": np.zeros(0) if empty else np.concatenate(targets[head]),
                     "group": np.zeros(0, dtype=np.int64) if empty else np.concatenate(group[head])}
    return out


def stream_table(path: Path | str, head: str, *, episode: str, house: str) -> dict[str, Any]:
    _require(head in heads.HEADS, f"head_unknown:{head}")
    return stream_tables(path, episode=episode, house=house)[head]


def concat(tables: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Several houses' tables (or rounds of one house) as one table; groups stay apart and keep the order given."""

    _require(len(tables) > 0, "no_table")
    fields = tuple(tables[0]["fields"])
    _require(all(tuple(table["fields"]) == fields for table in tables), "tables_of_other_columns")
    groups, offset = [], 0
    for table in tables:
        groups.append(table["group"] + offset)
        offset += int(table["group"].max()) + 1 if table["group"].size else 0
    return {"fields": fields, "houses": sorted({house for table in tables for house in table["houses"]}),
            "x": np.concatenate([table["x"] for table in tables]), "y": np.concatenate([table["y"] for table in tables]),
            "group": np.concatenate(groups)}


# --------------------------------------------------------------------------
# the selection reading (items S3 and S5)
# --------------------------------------------------------------------------

def selection_reading(idf1: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    """Per selection house the IDF1 of ``SELECTION_ARMS`` -> the configuration of item S3 and the check S-sel."""

    houses = sorted(idf1)
    _require(len(houses) > 0, "no_selection_house")
    for house in houses:
        _require(set(idf1[house]) == set(SELECTION_ARMS), f"selection_arms_differ:{house}")
    mean = {name: float(np.mean([float(idf1[house][name]) for house in houses])) for name in SELECTION_ARMS}
    chosen = heads.choose_configuration({name: mean[name] for name in heads.CONFIGURATIONS})
    check = heads.s_sel(learned_minus_frozen=mean[chosen["chosen"]] - mean["frozen"],
                        ceiling_minus_frozen=mean["T_CR"] - mean["frozen"])
    return {"houses": len(houses), "mean_idf1": mean, "configuration": chosen, "s_sel": check,
            "per_house": {house: {name: float(idf1[house][name]) for name in SELECTION_ARMS} for house in houses}}


def selection_reading_t1(idf1: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    """Per selection house the IDF1 of ``T1_ARMS`` -> the check S-sel on the t1 heads (ruling of 2026-12-13): CR
    under the t1 heads minus frozen is at least half of T-CR minus frozen, on the houses and jobs of the t0 reading."""

    houses = sorted(idf1)
    _require(len(houses) > 0, "no_selection_house")
    for house in houses:
        _require(set(idf1[house]) == set(T1_ARMS), f"selection_arms_differ:{house}")
    mean = {name: float(np.mean([float(idf1[house][name]) for house in houses])) for name in T1_ARMS}
    check = heads.s_sel(learned_minus_frozen=mean["t1"] - mean["frozen"], ceiling_minus_frozen=mean["T_CR"] - mean["frozen"])
    return {"houses": len(houses), "mean_idf1": mean, "s_sel": check, "t1_minus_t0": mean["t1"] - mean["t0"],
            "per_house": {house: {name: float(idf1[house][name]) for name in T1_ARMS} for house in houses}}


__all__ = ["ARM", "LearnedObserver", "P2LearnedError", "REFUSALS", "SCHEMA_VERSION", "SECOND_PASS", "SELECTION_ARMS",
           "S_SEL_T1_SEED", "T1_ARMS", "concat", "protocol_constants", "selection_reading", "selection_reading_t1",
           "stream_table", "stream_tables", "validate_protocol"]
