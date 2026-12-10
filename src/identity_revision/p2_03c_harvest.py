"""P2-S3 for constrained repair (CR): the harvest of head set CR (the feature writer of the T-CR job).

Registered in docs/DECISIONS.md, "Ruling on 2026-12-10: P2-S3 supplement of P2-03b-P for the learned CR heads"
(items S2 and S9).  Planned: reviewed by the user before any run (D-059).

``HarvestObserver`` is the T-CR observer (``p2_03c_arms.ConstrainedArmObserver``; the teacher decides) with two
changes, neither of which reaches a label, a decision or the memory:

1. *Columns before the seal.*  At each pass the rows get the columns of head set CR (``p2_03c_heads.attach``) and
   are sealed in their compact form (``compact_row``): the row without its ``parts`` key lists, which are replaced
   by their digest.  The fold entries are kept by ``p2_03c_heads.FoldFacts``, whose rows are those of ``FoldLines``.
2. *Rows leave the process at each tick (item S9).*  The stored T-CR jobs hold every sealed row with its key lists
   until the job ends and then serialize them in one piece; their peak memory follows the size of that file
   (P2-dev2, SAM 2.1: correlation 0.97, largest file 2.0 GB compressed, largest peak 20.4 GiB; receipts, not a
   profile).  The harvest writes each pass to ``cr_rows.jsonl.gz`` when the repair of the tick returns, with its
   labels, and keeps in memory only what the job's summary reads: per row the candidate ID and type, per label
   ``positive``.

One line of ``cr_rows.jsonl.gz`` is one sealed pass::

    {"tick": 30, "pass": 1, "previous": "<seal of the pass before>", "rows_sha256": "...", "seal": "...",
     "rows": [{"candidate_id": "30|split|e7|s4|0", "type": "split", "family": "F", "records": ["e7"],
               "symptoms": ["s4"], "parts_sha256": "...", "features": {...}, "cr": {...}}, ...],
     "labels": {"30|split|e7|s4|0": {"positive": true, "gain": 4, ...}, ...}}

The seal is ``p2_03b_candidates.seal_rows`` over the compact rows, chained over the passes of the run, and is
computed before the labels of the pass are read.  ``candidates.json.gz`` and ``labels.json.gz`` of a harvest job
hold the chain and the slim rows and labels only; ``groups`` reads the stream and checks the chain.

Replay check (item S2).  A harvest job of a P2-dev2 house must be the stored T-CR job: the same final memory, the
same accepted and executed candidates at every tick and pass, the same analysis and the same observer summary
(``compare``).  Seals are left out of the comparison, since the sealed rows now carry columns.

A group, as ``groups`` returns it for ``p2_03c_heads.table``::

    {"episode": "<episode>", "house": "<episode>", "tick": 30, "pass": 1, "seal": "...", "rows": [...],
     "labels": {...}}
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from identity_revision import p2_03b_candidates as cands
from identity_revision import p2_03c_arms as arms_c
from identity_revision import p2_03c_heads as heads

SCHEMA_VERSION = "p2-03c-harvest-v1"
ROWS_FILE = "cr_rows.jsonl.gz"
#: Fields of a compact row, beside ``parts_sha256`` on SPLIT rows.
ROW_FIELDS = ("candidate_id", "type", "family", "records", "symptoms", "scores", "features", "cr")
#: What a stored decision entry states beside its seal and probabilities.
DECISION_FIELDS = ("accepted", "executed")
#: Fields of the observer summary that state a seal.
SEAL_FIELDS = ("last_seal",)


class P2HarvestError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2HarvestError(code)


def protocol_constants() -> dict[str, Any]:
    """The registered constants, as ``configs/p2/p2_03c_heads.json`` must state them under ``harvest``."""

    return {"schema_version": SCHEMA_VERSION, "rows_file": ROWS_FILE, "row_fields": list(ROW_FIELDS),
            "arm": "T_CR", "replay_fields": ["final_memory", "decisions", "analysis", "summary"]}


def validate_protocol(config: Mapping[str, Any]) -> None:
    block = config.get("harvest") or {}
    differing = sorted(key for key, value in protocol_constants().items() if block.get(key) != value)
    _require(not differing, "p2_03c_harvest_config_differs:" + ",".join(differing))


def parts_sha256(parts: Sequence[Sequence[str]]) -> str:
    return hashlib.sha256(cands._canonical([list(part) for part in parts])).hexdigest()


def compact_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """The sealed form of a row with columns: every field but ``parts``, whose digest is kept."""

    _require("features" in row and "cr" in row, f"row_without_columns:{row.get('candidate_id')}")
    out = {name: row[name] for name in ROW_FIELDS if name in row}
    out["family"] = arms_c.family_of(row)
    if row["type"] == "split":
        out["parts_sha256"] = parts_sha256(row["parts"])
    return out


class Sink:
    """The stream of sealed passes of one job, written line by line to a temporary file and renamed on ``close``."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.temporary = self.path.with_name(self.path.name + f".tmp{os.getpid()}")
        self.handle = gzip.open(self.temporary, "wb", compresslevel=6)
        self.passes = 0
        self.rows = 0

    def write(self, entry: Mapping[str, Any]) -> None:
        _require(self.handle is not None, "sink_closed")
        self.handle.write(json.dumps(entry, allow_nan=False).encode("utf-8") + b"\n")
        self.passes += 1
        self.rows += len(entry["rows"])

    def close(self, *, keep: bool = True) -> None:
        if self.handle is None:
            return
        self.handle.close()
        self.handle = None
        if keep:
            os.replace(self.temporary, self.path)
        else:
            self.temporary.unlink(missing_ok=True)


class HarvestObserver(arms_c.ConstrainedArmObserver):
    """T-CR with the columns of head set CR sealed on every row and the sealed passes streamed to ``sink``."""

    def __init__(self, *, sink: Sink, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        _require(self.constrained_arm == "T_CR", f"harvest_arm_not_t_cr:{self.constrained_arm}")
        self.folds = heads.FoldFacts()  # before the first frame: the rows of FoldLines, and the fold of every entry
        self.sink = sink
        self._entities: dict[str, Mapping[str, Any]] = {}
        self._pending: list[dict[str, Any]] = []

    def _seal(self, tick: int, rows: list[dict[str, Any]], *, second: bool) -> str:
        """Attach the columns (in place: the decision and the execution of the pass read the same rows), then seal
        the compact rows.  No label of the pass exists yet."""

        rows[:] = heads.attach(rows, tick=tick, entities=self._entities, fragments=self.fragments, cp=self.cp,
                               relations=self.relations, folds=self.folds, links=self.links, second_pass=second)
        seal = super()._seal(tick, [compact_row(row) for row in rows], second=second)
        self._pending.append(self.sealed[-1])
        return seal

    def _repair(self, state: dict[str, Any], tick: int) -> None:
        self._entities = {str(e["entity_id"]): e for e in state["memory"]["entities"]}
        _require(not self._pending, f"pass_not_written:{tick}")
        try:
            super()._repair(state, tick)
        finally:
            self._entities = {}
        self._flush(tick)

    def _flush(self, tick: int) -> None:
        """Write the tick's passes with their labels, then keep the slim rows and labels (module docstring)."""

        block = self.labels_by_tick[tick]
        for entry in self._pending:
            second = entry.get("pass") == 2
            labelled = block["second_pass"] if second else block
            _require(labelled["seal"] == entry["seal"], f"labels_not_of_the_pass:{tick}")
            _require(set(labelled["labels"]) == {row["candidate_id"] for row in entry["candidates"]},
                     f"labels_differ_from_rows:{tick}")
            self.sink.write({"tick": int(entry["tick"]), "pass": 2 if second else 1, "previous": entry["previous"],
                             "rows_sha256": entry["rows_sha256"], "seal": entry["seal"], "rows": entry["candidates"],
                             "labels": labelled["labels"], **self._pass_fields(tick, second)})
            entry["candidates"] = [{"candidate_id": row["candidate_id"], "type": row["type"]} for row in entry["candidates"]]
            entry["rows_in"] = ROWS_FILE
            labelled["labels"] = {cid: {"positive": bool(label["positive"])} for cid, label in labelled["labels"].items()}
            labelled["labels_in"] = ROWS_FILE
        self._pending.clear()

    def _pass_fields(self, tick: int, second: bool) -> dict[str, Any]:
        """Further fields of a pass in the stream; none for T-CR (the learned arm adds its probabilities)."""

        return {}

    def summary(self) -> dict[str, Any]:
        body = super().summary()
        body["harvest"] = {"schema_version": SCHEMA_VERSION, "rows_file": ROWS_FILE, "passes": self.sink.passes,
                           "rows": self.sink.rows, "fold_events": len(self.folds.events)}
        return body


# --------------------------------------------------------------------------
# reading a stream
# --------------------------------------------------------------------------

def passes(path: Path | str) -> Iterator[dict[str, Any]]:
    with gzip.open(path, "rb") as handle:
        for line in handle:
            yield json.loads(line.decode("utf-8"))


def iter_groups(path: Path | str, *, episode: str, house: str) -> Iterator[dict[str, Any]]:
    """The training groups of one job's stream, one per sealed pass that has rows, one at a time; the chain, the
    row digests and the cover of the labels are checked as the stream is read."""

    previous = None
    for entry in passes(path):
        expected = cands.seal_rows(previous, int(entry["tick"]), entry["rows"])
        _require(entry["previous"] == previous and entry["seal"] == expected["seal"]
                 and entry["rows_sha256"] == expected["rows_sha256"], f"seal_broken:{episode}:{entry['tick']}")
        previous = entry["seal"]
        if not entry["rows"]:
            continue
        _require(set(entry["labels"]) == {row["candidate_id"] for row in entry["rows"]},
                 f"labels_differ_from_rows:{episode}:{entry['tick']}")
        yield {"episode": episode, "house": house, "tick": int(entry["tick"]), "pass": int(entry["pass"]),
               "seal": entry["seal"], "rows": entry["rows"], "labels": entry["labels"]}


def groups(path: Path | str, *, episode: str, house: str) -> list[dict[str, Any]]:
    return list(iter_groups(path, episode=episode, house=house))


# --------------------------------------------------------------------------
# coverage (item S5), counted house by house
# --------------------------------------------------------------------------

def house_counts(groups_of_house: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Rows and positive rows of one house per head and per SPLIT family, read one group at a time."""

    rows: Counter = Counter()
    positives: Counter = Counter()
    for group in groups_of_house:
        for row in group["rows"]:
            _require(row["type"] in heads.HEADS, f"row_type_outside_head_set:{row['candidate_id']}")
            names = [f"head:{row['type']}"]
            if row["type"] == "split":
                _require(row["family"] in heads.SPLIT_FAMILIES, f"family_unknown:{row['candidate_id']}")
                names.append(f"family:{row['family']}")
            positive = bool(group["labels"][row["candidate_id"]]["positive"])
            for name in names:
                rows[name] += 1
                positives[name] += int(positive)
    return {"rows": dict(sorted(rows.items())), "positives": dict(sorted(positives.items()))}


def pool_coverage(per_house: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """``p2_03c_heads.coverage`` from the counts of each training house (``house_counts``)."""

    def entry(name: str) -> dict[str, Any]:
        positives = sum(int(counts["positives"].get(name, 0)) for counts in per_house.values())
        houses = sum(1 for counts in per_house.values() if counts["positives"].get(name, 0) > 0)
        return {"rows": sum(int(counts["rows"].get(name, 0)) for counts in per_house.values()), "positives": positives,
                "houses": houses,
                "passed": positives >= heads.COVERAGE_POSITIVES and houses >= heads.COVERAGE_TRAINING_HOUSES}

    out: dict[str, Any] = {"heads": {head: entry(f"head:{head}") for head in heads.HEADS},
                           "split_families": {family: entry(f"family:{family}") for family in heads.SPLIT_FAMILIES},
                           "lines": {"positives": heads.COVERAGE_POSITIVES, "training_houses": heads.COVERAGE_TRAINING_HOUSES}}
    out["failing"] = sorted([f"head:{name}" for name, e in out["heads"].items() if not e["passed"]] +
                            [f"family:{name}" for name, e in out["split_families"].items() if not e["passed"]])
    out["passed"] = not out["failing"]
    return out


# --------------------------------------------------------------------------
# the replay check
# --------------------------------------------------------------------------

def decided(decisions: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Per tick what was accepted and executed in each pass, without seals and probabilities."""

    out = []
    for entry in decisions:
        item = {"tick": int(entry["tick"]), **{name: list(entry[name]) for name in DECISION_FIELDS}}
        if "second_pass" in entry:
            item["second_pass"] = {name: list(entry["second_pass"][name]) for name in DECISION_FIELDS}
        out.append(item)
    return out


def _without(summary: Mapping[str, Any], names: Sequence[str]) -> dict[str, Any]:
    return {key: value for key, value in summary.items() if key not in names}


def compare(job: Mapping[str, Any], decisions: Sequence[Mapping[str, Any]], stored_job: Mapping[str, Any],
            stored_decisions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The harvest job against the stored T-CR job of the same episode, seed and settings (module docstring)."""

    same_run = all(job.get(name) == stored_job.get(name) for name in
                   ("arm", "front_end", "episode_id", "seed", "initialisation", "s1_mode", "revision", "types"))
    _require(same_run, "stored_job_is_another_run")
    ours = _without(job["observer"]["summary"], ("harvest", *SEAL_FIELDS))
    theirs = _without(stored_job["observer"]["summary"], SEAL_FIELDS)
    found = {
        "final_memory": job["first_paper"]["final_memory_digest"] == stored_job["first_paper"]["final_memory_digest"],
        "decisions": decided(decisions) == decided(stored_decisions),
        "analysis": job["analysis"] == stored_job["analysis"],
        "summary": ours == theirs}
    return {"identical": found, "passed": all(found.values()), "repair_ticks": len(decisions),
            "summary_fields_differing": sorted(key for key in set(ours) | set(theirs) if ours.get(key) != theirs.get(key))}


__all__ = ["DECISION_FIELDS", "HarvestObserver", "P2HarvestError", "ROWS_FILE", "ROW_FIELDS", "SCHEMA_VERSION", "Sink",
           "compact_row", "compare", "decided", "groups", "house_counts", "iter_groups", "parts_sha256", "passes",
           "pool_coverage", "protocol_constants", "validate_protocol"]
