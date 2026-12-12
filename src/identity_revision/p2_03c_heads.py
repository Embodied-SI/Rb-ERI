"""P2-S3 for constrained repair (CR): the columns of head set CR, its two loss configurations and its checks.

Registered in docs/DECISIONS.md, "Ruling on 2026-12-10: P2-S3 supplement of P2-03b-P for the learned CR heads"
(items S1, S3 and S5).  Planned: reviewed by the user before any run (D-059).  Nothing here runs a job; the feature
writer of the T-CR job, the harvests and the learned arm are later deliveries.

Head set CR has two heads per front end:

=====  ==========================================  ====================================================
head   rows                                        columns
=====  ==========================================  ====================================================
split  type ``split``: registered rows, F rows     the B1 split columns of ``p2_03b_candidates`` (20) and
       (one fold entry), G rows (position)         ``SPLIT_EXTRA`` (9)
merge  type ``merge``: first and second pass       the B1 merge columns (18) and ``MERGE_EXTRA`` (4)
=====  ==========================================  ====================================================

Every column is public: it is computed from the memory, the fragment store, the fold entries and the cannot-links
before the rows are sealed, and no label is read (``attach``).  A sealed row then carries ``features`` (the
registered feature set of its head; computed for F and G rows by the registered function on the row's parts) and
``cr`` (the extra columns).

Extra columns of a SPLIT row of record r::

    sym_s4                    1 on an F row
    is_position               1 on a G row
    fold_age_ticks            F: ticks since the fold that brought the entry; else 0
    fold_by_dedup             F: that fold was a deduplication fold
    fold_by_merge             F: that fold was an executed MERGE
    fold_of_successor         F: the folded record was a successor of an executed SPLIT
    fold_entry_count          fold entries of r that state distinct partitions (``FoldLines.lines``)
    part_centroid_distance_m  distance between the mean fragment centroids of the two parts
    link_count                cannot-links of r

Extra columns of a MERGE row: ``pair_linked`` (the two records carry a cannot-link), ``older_link_count``,
``younger_link_count``, ``second_pass``.

The fold behind an entry (``FoldFacts``).  ``FoldLines`` keeps an entry as a set of keys and cuts it at a SPLIT, so
an entry does not name its fold.  ``FoldFacts`` is ``FoldLines`` that also keeps, for every fold, its tick, its
kind, whether the folded record was a successor, and the keys it brought.  An entry is always a subset of the keys
its fold brought.  Implementer's reading: the fold of an entry is the fold with the fewest keys among those that
brought every key of the entry (ties: the later fold).  Example: ticks 1 to 3, a binds a1, a2, b binds b1, c binds
c1; tick 4, the deduplication folds c into b, then b into a.  The entry {c1} has the fold c into b; the entry
{b1, c1} the fold b into a.  After a SPLIT of a into {a1, a2, b1} and {c1}, the first successor keeps the entry {b1},
cut from {b1, c1}; its fold is still b into a.

Loss configurations (item S3), one variable apart:

- ``W``: binary cross-entropy with ``pos_weight`` = negatives / positives over the training rows, the registered
  recipe of P2-03b-P item 9;
- ``U``: the same without the weight.

Both start from the same weights (seed name ``p2_03c:CR:<head>``) and see the batches in the same order.  The
checkpoint is the epoch of the lowest selection-house loss under the configuration's own loss.  Everything else is
``p2_03b_heads`` (architecture, optimiser, schedule, clipping, threads, encoding rule); on B1 columns
``train_head`` under ``W`` returns the weights of ``p2_03b_heads.train_head`` when given its seed name (tested).

A training group is the group of ``p2_03b_heads.groups_from_outputs``, its rows carrying ``features`` and ``cr``.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

from identity_revision import p2_03b_arms as arms
from identity_revision import p2_03b_candidates as cands
from identity_revision import p2_03b_heads as heads_b
from identity_revision import p2_03c_arms as arms_c
from identity_revision import p2_03c_candidates as rows_c
from identity_revision import p2_03c_constraints as constraints
from vsmt import lean_model

SCHEMA_VERSION = "p2-03c-heads-v1"
HEAD_SET = "CR"
HEADS = heads_b.HEADS
BASE_COLUMNS = {head: tuple(cands.HEAD_SETS["B1"][head]) for head in HEADS}
SPLIT_EXTRA = ("sym_s4", "is_position", "fold_age_ticks", "fold_by_dedup", "fold_by_merge", "fold_of_successor",
               "fold_entry_count", "part_centroid_distance_m", "link_count")
MERGE_EXTRA = ("pair_linked", "older_link_count", "younger_link_count", "second_pass")
EXTRA = {"split": SPLIT_EXTRA, "merge": MERGE_EXTRA}
COLUMNS = {head: (*BASE_COLUMNS[head], *EXTRA[head]) for head in HEADS}
#: Encoding of the extra columns; the base columns keep ``p2_03b_candidates.ENCODING``.  Unlisted: identity.
EXTRA_ENCODING = {"fold_age_ticks": "log1p_standardize", "fold_entry_count": "log1p_standardize",
                  "link_count": "log1p_standardize", "older_link_count": "log1p_standardize",
                  "younger_link_count": "log1p_standardize", "part_centroid_distance_m": "standardize"}
FOLD_KINDS = ("dedup", "merge")
#: SPLIT families of the head (``p2_03c_arms.family_of``).
SPLIT_FAMILIES = (arms_c.REGISTERED, "F", "G")
CONFIGURATIONS = ("W", "U")
#: Item S3 as revised on 2026-12-13: the configuration kept below the margin (W before the revision).
REGISTERED_CONFIGURATION = "U"
#: The all-refused jobs of item S5 load the W heads; they accept no row, so the configuration does not act in them.
INTEGRITY_CONFIGURATION = "W"
#: Item S3 as revised: W replaces U only if its mean IDF1 on the selection houses is higher by at least this.
SELECTION_MARGIN = 0.005
#: Item S5: positives per head and per SPLIT family on the r0 rows of the training houses, and their houses.
COVERAGE_POSITIVES = 200
COVERAGE_TRAINING_HOUSES = 15
#: Item S5, check S-sel: the learned arm keeps at least this share of the ceiling's IDF1 gain on the selection houses.
S_SEL_SHARE = 0.5
#: Rows per forward pass of a loss on a whole table, and per chunk of the encoding (engineering; no registered constant).
LOSS_CHUNK_ROWS = 1_000_000


class P2ConstrainedHeadsError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2ConstrainedHeadsError(code)


def encoding_of(name: str) -> str:
    return EXTRA_ENCODING.get(name) or cands.encoding_of(name)


def protocol_constants() -> dict[str, Any]:
    """The registered constants, as ``configs/p2/p2_03c_heads.json`` must state them."""

    return {"schema_version": SCHEMA_VERSION, "head_set": HEAD_SET, "heads": list(HEADS),
            "columns": {head: list(COLUMNS[head]) for head in HEADS},
            "extra_columns": {head: list(EXTRA[head]) for head in HEADS},
            "extra_encoding": dict(EXTRA_ENCODING), "split_families": list(SPLIT_FAMILIES),
            "configurations": {"W": {"pos_weight": "negatives / positives"}, "U": {"pos_weight": None}},
            "registered_configuration": REGISTERED_CONFIGURATION, "integrity_configuration": INTEGRITY_CONFIGURATION,
            "selection_margin": SELECTION_MARGIN,
            "coverage": {"positives": COVERAGE_POSITIVES, "training_houses": COVERAGE_TRAINING_HOUSES},
            "s_sel_share": S_SEL_SHARE, "recipe": "configs/p2/p2_03b_protocol.json, heads (P2-03b-P item 9)",
            "seeds": list(heads_b.SEEDS), "accept_probability": arms.ACCEPT_PROBABILITY}


def validate_protocol(config: Mapping[str, Any]) -> None:
    differing = sorted(key for key, value in protocol_constants().items() if config.get(key) != value)
    _require(not differing, "p2_03c_heads_config_differs:" + ",".join(differing))


# --------------------------------------------------------------------------
# the fold behind an entry
# --------------------------------------------------------------------------

class FoldFacts(constraints.FoldLines):
    """``FoldLines`` that also keeps every fold's tick, kind, keys and whether it folded a split successor (module
    docstring).  Keys, entries, owners, lines and groups are those of ``FoldLines``."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []
        self.events_of_key: dict[str, list[int]] = {}
        self.successors: set[str] = set()
        self._tick = 0
        self._kind = FOLD_KINDS[0]

    def apply_log_record(self, record: Mapping[str, Any]) -> None:
        self._tick, self._kind = int(record["tick"]), "dedup"
        super().apply_log_record(record)

    def apply_edits(self, tick: int, edits: Sequence[Mapping[str, Any]]) -> None:
        self._tick, self._kind = int(tick), "merge"
        for edit in edits:
            if edit["kind"] == "split":
                self.successors.update(str(new_id) for new_id in edit["successors"])
        super().apply_edits(tick, edits)

    def fold(self, canonical_id: str, folded_id: str) -> None:
        brought = frozenset(self.keys.get(folded_id, ()))
        super().fold(canonical_id, folded_id)  # refuses an unknown record before anything is kept
        index = len(self.events)
        self.events.append({"tick": self._tick, "kind": self._kind, "successor": folded_id in self.successors,
                            "keys": brought})
        for key in brought:
            self.events_of_key.setdefault(key, []).append(index)

    def fold_of(self, entry: frozenset[str]) -> dict[str, Any]:
        """The fold of a fold entry: the one with the fewest keys that brought every key of it (ties: the later)."""

        _require(len(entry) > 0, "fold_entry_empty")
        found = [index for index in self.events_of_key.get(min(entry), ()) if entry <= self.events[index]["keys"]]
        _require(bool(found), "fold_entry_without_a_fold")
        return self.events[min(found, key=lambda index: (len(self.events[index]["keys"]), -index))]


# --------------------------------------------------------------------------
# columns
# --------------------------------------------------------------------------

def _mean_centroid(keys: Sequence[str], fragments: Mapping[str, Mapping[str, Any]]) -> np.ndarray:
    return np.asarray([fragments[key]["fragment"]["centroid_m"] for key in keys], dtype=np.float64).mean(axis=0)


def split_extra(row: Mapping[str, Any], *, tick: int, fragments: Mapping[str, Mapping[str, Any]], folds: FoldFacts,
                links: constraints.Links) -> dict[str, float]:
    """The extra columns of one SPLIT row (module docstring)."""

    entity_id = str(row["records"][0])
    family = arms_c.family_of(row)
    _require(family in SPLIT_FAMILIES and len(row["parts"]) == 2, f"split_row_not_of_the_head:{row['candidate_id']}")
    fold = None
    if family == "F":
        entry = frozenset(row["parts"][0])
        _require(entry in folds.entries.get(entity_id, ()), f"fold_row_without_its_entry:{row['candidate_id']}")
        fold = folds.fold_of(entry)
    first, second = (_mean_centroid(part, fragments) for part in row["parts"])
    return {"sym_s4": float(family == "F"), "is_position": float(family == "G"),
            "fold_age_ticks": float(tick - fold["tick"]) if fold else 0.0,
            "fold_by_dedup": float(bool(fold) and fold["kind"] == "dedup"),
            "fold_by_merge": float(bool(fold) and fold["kind"] == "merge"),
            "fold_of_successor": float(bool(fold) and fold["successor"]),
            "fold_entry_count": float(len(folds.lines(entity_id))),
            "part_centroid_distance_m": float(np.linalg.norm(first - second)),
            "link_count": float(len(links.partners(entity_id)))}


def merge_extra(row: Mapping[str, Any], *, links: constraints.Links, second_pass: bool) -> dict[str, float]:
    """The extra columns of one MERGE row; ``records`` is (older, younger) as the registered generator writes it."""

    older, younger = (str(entity_id) for entity_id in row["records"])
    return {"pair_linked": float(links.linked(older, younger)), "older_link_count": float(len(links.partners(older))),
            "younger_link_count": float(len(links.partners(younger))), "second_pass": float(second_pass)}


def registered_features(row: Mapping[str, Any], record: cands.Record, *, tick: int,
                        fragments: Mapping[str, Mapping[str, Any]], relations: Mapping[tuple[str, str, str], str]
                        ) -> dict[str, float]:
    """The registered SPLIT features of a row's partition, by the registered function (no HC cell: the B1 columns
    read none).  On a registered row of a B1 run this is the row's own ``features``."""

    position = {key: n for n, key in enumerate(record.keys)}
    parts = [[position[key] for key in part] for part in row["parts"]]
    symptoms = [s for s in row["symptoms"] if s in cands.SYMPTOMS]
    features, _ = cands._split_features(record, parts, tick=tick, symptoms=symptoms, hc=False, fragments=fragments,
                                        relations=relations, carried_cell=None)
    return {name: cands._round(features[name]) for name in cands.FEATURES["split"]}


def attach(rows: Sequence[Mapping[str, Any]], *, tick: int, entities: Mapping[str, Mapping[str, Any]],
           fragments: Mapping[str, Mapping[str, Any]], cp: cands.CpTable,
           relations: Mapping[tuple[str, str, str], str], folds: FoldFacts, links: constraints.Links,
           second_pass: bool = False) -> list[dict[str, Any]]:
    """The rows of one repair pass with ``features`` on every row and the extra columns under ``cr``.

    Public: called before the seal, on the memory the rows were generated from.  Registered rows keep their
    ``features``; F and G rows get them from ``registered_features``.  A second pass holds MERGE rows only.
    """

    records: dict[str, cands.Record] = {}
    out = []
    for row in rows:
        _require(row["type"] in HEADS, f"row_type_outside_head_set:{row['candidate_id']}")
        _require("cr" not in row, f"row_already_has_columns:{row['candidate_id']}")
        new = dict(row)
        if row["type"] == "split":
            _require(not second_pass, f"split_row_in_the_second_pass:{row['candidate_id']}")
            if "features" not in row:
                entity_id = str(row["records"][0])
                if entity_id not in records:
                    records[entity_id] = cands.Record(entities[entity_id], fragments, cp)
                new["features"] = registered_features(row, records[entity_id], tick=tick, fragments=fragments,
                                                      relations=relations)
            extra = split_extra(row, tick=tick, fragments=fragments, folds=folds, links=links)
        else:
            _require("features" in row, f"merge_row_without_features:{row['candidate_id']}")
            extra = merge_extra(row, links=links, second_pass=second_pass)
        new["cr"] = {name: cands._round(extra[name]) for name in EXTRA[row["type"]]}
        out.append(new)
    return out


# --------------------------------------------------------------------------
# tables and encoding
# --------------------------------------------------------------------------

def row_values(row: Mapping[str, Any], names: Sequence[str]) -> list[float]:
    values = [row["cr"][name] if name in row["cr"] else row["features"].get(name) for name in names]
    _require(all(value is not None for value in values), f"feature_missing:{row['candidate_id']}")
    return values


def table(groups: Sequence[Mapping[str, Any]], head: str, *, names: Sequence[str] | None = None) -> dict[str, Any]:
    """The rows of one head as a float64 matrix in group order, with labels, group indices, houses and families.
    ``names`` defaults to the head's columns (a subset is for tests and ablations)."""

    _require(head in HEADS, f"head_unknown:{head}")
    names = tuple(COLUMNS[head] if names is None else names)
    matrix, targets, group_index, houses, ids, families = [], [], [], [], [], []
    for index, group in enumerate(groups):
        for row in group["rows"]:
            _require(row["type"] in HEADS, f"row_type_outside_head_set:{row['candidate_id']}")
            if row["type"] != head:
                continue
            matrix.append(row_values(row, names))
            targets.append(float(bool(group["labels"][row["candidate_id"]]["positive"])))
            group_index.append(index)
            houses.append(group["house"])
            ids.append(row["candidate_id"])
            families.append(arms_c.family_of(row))
    return {"fields": names, "x": np.asarray(matrix, dtype=np.float64).reshape(-1, len(names)),
            "y": np.asarray(targets, dtype=np.float64), "group": np.asarray(group_index, dtype=np.int64),
            "houses": houses, "candidate_ids": ids, "families": families}


def _logged(x: np.ndarray, kinds: Sequence[str]) -> np.ndarray:
    out = np.array(x, dtype=np.float64, copy=True).reshape(-1, len(kinds))
    for index, kind in enumerate(kinds):
        if kind == "log1p_standardize":
            out[:, index] = np.log1p(np.clip(out[:, index], 0.0, None))
    return out


def encoding_statistics(x: np.ndarray, names: Sequence[str]) -> dict[str, Any]:
    """As ``p2_03b_heads.encoding_statistics``, with the kinds of the extra columns."""

    kinds = [encoding_of(name) for name in names]
    x = np.asarray(x, dtype=np.float64).reshape(-1, len(names))
    mean, std = [0.0] * len(names), [1.0] * len(names)
    for index, kind in enumerate(kinds):  # one column at a time: no second copy of the table
        if kind == "identity" or x.shape[0] == 0:
            continue
        column = _logged(x[:, index:index + 1], [kind])[:, 0]
        mean[index] = float(column.mean())
        spread = float(column.std())
        std[index] = spread if spread >= heads_b.STD_FLOOR else 1.0
    return {"fields": list(names), "kinds": kinds, "mean": mean, "std": std, "rows": int(x.shape[0])}


def encode(x: np.ndarray, statistics: Mapping[str, Any]) -> np.ndarray:
    return (_logged(x, statistics["kinds"]) - np.asarray(statistics["mean"])) / np.asarray(statistics["std"])


def encoded_tensor(x: np.ndarray, statistics: Mapping[str, Any]) -> Any:
    """``torch.tensor(encode(x, statistics), dtype=torch.float32)``, built ``LOSS_CHUNK_ROWS`` rows at a time (the
    encoding is per element, so the tensor is the same)."""

    import torch

    x = np.asarray(x, dtype=np.float64).reshape(-1, len(statistics["kinds"]))
    out = torch.empty(x.shape, dtype=torch.float32)
    for start in range(0, x.shape[0], LOSS_CHUNK_ROWS):
        stop = min(x.shape[0], start + LOSS_CHUNK_ROWS)
        out[start:stop] = torch.tensor(encode(x[start:stop], statistics), dtype=torch.float32)
    return out


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------

def seed_name(head: str) -> str:
    return f"p2_03c:{HEAD_SET}:{head}"


def group_batches(group: np.ndarray) -> list[np.ndarray]:
    """One batch of row indices per group, groups ascending, rows ascending within a group: the batches of
    ``p2_03b_heads.train_head``, built in one stable sort so that tens of thousands of groups stay cheap."""

    order = np.argsort(group, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(group[order])) + 1) if order.size else []


def mean_loss(model: Any, x: Any, y: Any, pos_weight: Any) -> float:
    """``p2_03b_heads._mean_loss``; above ``LOSS_CHUNK_ROWS`` rows it is the row-weighted mean of the chunks'
    means, which bounds the memory of the forward pass (the same value up to the order of the sum)."""

    rows = int(x.shape[0])
    if rows <= LOSS_CHUNK_ROWS:
        return heads_b._mean_loss(model, x, y, pos_weight)
    total = 0.0
    for start in range(0, rows, LOSS_CHUNK_ROWS):
        stop = min(rows, start + LOSS_CHUNK_ROWS)
        total += heads_b._mean_loss(model, x[start:stop], y[start:stop], pos_weight) * (stop - start)
    return total / rows


def train_head(train_groups: Sequence[Mapping[str, Any]], select_groups: Sequence[Mapping[str, Any]], *, head: str,
               seed: int, configuration: str, epochs: int = heads_b.EPOCHS, names: Sequence[str] | None = None,
               name: str | None = None) -> dict[str, Any]:
    """Train one CR head under ``configuration`` on the training houses' groups and keep the epoch of the lowest
    selection-house loss; JSON payload.  Refused without rows of both classes or without selection rows.

    ``names`` and ``name`` (columns and seed name) are for the equality test against ``p2_03b_heads``.
    """

    return train_tables(table(train_groups, head, names=names), table(select_groups, head, names=names), head=head,
                        seed=seed, configuration=configuration, epochs=epochs, name=name)


def train_tables(train: Mapping[str, Any], held: Mapping[str, Any], *, head: str, seed: int, configuration: str,
                 epochs: int = heads_b.EPOCHS, name: str | None = None) -> dict[str, Any]:
    """``train_head`` on two tables of ``table`` (or of ``p2_03c_learned.stream_table``, which builds the same
    table house by house): ``fields``, ``x``, ``y``, ``group`` (one batch per group) and ``houses``."""

    import torch

    _require(configuration in CONFIGURATIONS, f"configuration_unknown:{configuration}")
    _require(tuple(train["fields"]) == tuple(held["fields"]), f"tables_of_other_columns:{head}")
    positives = int(train["y"].sum())
    negatives = int(train["y"].shape[0] - positives)
    _require(positives > 0 and negatives > 0, f"single_class:{head}")
    _require(held["y"].shape[0] > 0, f"no_selection_rows:{head}")
    statistics = encoding_statistics(train["x"], train["fields"])
    name = seed_name(head) if name is None else name
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(heads_b.THREADS)
    try:
        model = heads_b.build_head(len(train["fields"]), seed=seed, name=name)
        optimiser = torch.optim.AdamW(model.parameters(), lr=heads_b.LEARNING_RATE, weight_decay=heads_b.WEIGHT_DECAY)
        pos_weight = torch.tensor([negatives / positives], dtype=torch.float32) if configuration == "W" else None
        x_train = encoded_tensor(train["x"], statistics)
        y_train = torch.tensor(train["y"], dtype=torch.float32)
        x_held = encoded_tensor(held["x"], statistics)
        y_held = torch.tensor(held["y"], dtype=torch.float32)
        batches = group_batches(train["group"])
        order_rng = np.random.default_rng(lean_model.head_seed(seed, f"{name}:order"))
        history, best, best_state = [], None, None
        for epoch in range(epochs):
            rate = heads_b.learning_rate(epoch, epochs)
            for group in optimiser.param_groups:
                group["lr"] = rate
            model.train()
            total = 0.0
            for position in order_rng.permutation(len(batches)):
                index = torch.as_tensor(batches[position])
                logits = model(x_train[index]).reshape(-1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y_train[index], pos_weight=pos_weight)
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), heads_b.GRADIENT_CLIP)
                optimiser.step()
                total += float(loss.detach()) * len(batches[position])
            model.eval()
            held_loss = mean_loss(model, x_held, y_held, pos_weight)
            history.append({"epoch": epoch, "learning_rate": rate, "train_loss": total / x_train.shape[0],
                            "train_loss_after": mean_loss(model, x_train, y_train, pos_weight),
                            "select_loss": held_loss})
            _require(not math.isnan(held_loss), f"selection_loss_not_a_number:{head}:{epoch}")
            if best is None or held_loss < best[1]:
                best, best_state = (epoch, held_loss), heads_b._state_to_json(model)
    finally:
        torch.set_num_threads(previous_threads)
    return {"schema_version": SCHEMA_VERSION, "head_set": HEAD_SET, "head": head, "seed": int(seed),
            "configuration": configuration, "seed_name": name, "fields": list(train["fields"]), "encoding": statistics,
            "rows": {"train": int(train["y"].shape[0]), "train_positives": positives, "select": int(held["y"].shape[0]),
                     "select_positives": int(held["y"].sum())},
            "train_houses": sorted(set(train["houses"])), "select_houses": sorted(set(held["houses"])),
            "pos_weight": negatives / positives if configuration == "W" else None, "epochs": history,
            "best_epoch": best[0], "selection": "select_loss", "state": best_state}


def train_head_set(train_groups: Sequence[Mapping[str, Any]], select_groups: Sequence[Mapping[str, Any]], *, seed: int,
                   configuration: str, epochs: int = heads_b.EPOCHS) -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "head_set": HEAD_SET, "seed": int(seed), "configuration": configuration,
            "heads": {head: train_head(train_groups, select_groups, head=head, seed=seed, configuration=configuration,
                                       epochs=epochs) for head in HEADS}}


class Scorer:
    """``scorer(rows) -> {candidate_id: sigmoid}`` from a CR head-set payload; rows carry ``features`` and ``cr``."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        _require(payload.get("schema_version") == SCHEMA_VERSION and payload.get("head_set") == HEAD_SET, "payload_differs")
        self.configuration = payload["configuration"]
        self.heads: dict[str, tuple[Any, Mapping[str, Any]]] = {}
        for head in HEADS:
            entry = payload["heads"][head]
            _require(tuple(entry["fields"]) == COLUMNS[head], f"payload_fields_differ:{head}")
            model = heads_b.build_head(len(entry["fields"]), seed=entry["seed"], name=entry["seed_name"])
            heads_b._state_from_json(model, entry["state"])
            model.eval()
            self.heads[head] = (model, entry["encoding"])

    def __call__(self, rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        import torch

        out: dict[str, float] = {}
        for head, (model, statistics) in self.heads.items():
            chosen = [row for row in rows if row["type"] == head]
            if not chosen:
                continue
            x = np.asarray([row_values(row, statistics["fields"]) for row in chosen], dtype=np.float64)
            with torch.no_grad():
                logits = model(torch.tensor(encode(x, statistics), dtype=torch.float32)).reshape(-1)
                probabilities = torch.sigmoid(logits).tolist()
            out.update({row["candidate_id"]: float(p) for row, p in zip(chosen, probabilities)})
        _require(len(out) == len(rows), "row_type_outside_head_set")
        return out


# --------------------------------------------------------------------------
# checks and the configuration rule (items S3 and S5)
# --------------------------------------------------------------------------

def coverage(train_groups: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Positive rows and their houses per head and per SPLIT family, against the lines of item S5."""

    def entry(houses: Sequence[str]) -> dict[str, Any]:
        return {"positives": len(houses), "houses": len(set(houses)),
                "passed": len(houses) >= COVERAGE_POSITIVES and len(set(houses)) >= COVERAGE_TRAINING_HOUSES}

    out: dict[str, Any] = {"heads": {}, "split_families": {}}
    for head in HEADS:
        t = table(train_groups, head)
        positive = [n for n, y in enumerate(t["y"].tolist()) if y > 0]
        out["heads"][head] = {"rows": int(t["y"].shape[0]), **entry([t["houses"][n] for n in positive])}
        if head == "split":
            rows_of = Counter(t["families"])
            for family in SPLIT_FAMILIES:
                out["split_families"][family] = {
                    "rows": int(rows_of[family]),
                    **entry([t["houses"][n] for n in positive if t["families"][n] == family])}
    out["lines"] = {"positives": COVERAGE_POSITIVES, "training_houses": COVERAGE_TRAINING_HOUSES}
    out["failing"] = sorted([f"head:{name}" for name, e in out["heads"].items() if not e["passed"]] +
                            [f"family:{name}" for name, e in out["split_families"].items() if not e["passed"]])
    out["passed"] = not out["failing"]
    return out


def choose_configuration(mean_idf1: Mapping[str, float]) -> dict[str, Any]:
    """Item S3 as revised on 2026-12-13: U is kept unless W's mean IDF1 on the selection houses is higher by the margin.

    Example: ``{"W": 0.9445, "U": 0.9430}`` -> ``{"chosen": "U", "u_minus_w": -0.0015, "margin": 0.005, ...}``;
    ``{"W": 0.950, "U": 0.943}`` -> ``"chosen": "W"``.
    """

    _require(set(mean_idf1) == set(CONFIGURATIONS), "configurations_differ")
    difference = float(mean_idf1["U"]) - float(mean_idf1["W"])
    chosen = "W" if -difference >= SELECTION_MARGIN else REGISTERED_CONFIGURATION
    return {"chosen": chosen, "u_minus_w": difference, "margin": SELECTION_MARGIN,
            "mean_idf1": {name: float(mean_idf1[name]) for name in CONFIGURATIONS}}


def s_sel(*, learned_minus_frozen: float, ceiling_minus_frozen: float) -> dict[str, Any]:
    """Item S5, check S-sel on the selection houses (mean IDF1 differences of the same houses and seed)."""

    needed = S_SEL_SHARE * float(ceiling_minus_frozen)
    return {"learned_minus_frozen": float(learned_minus_frozen), "ceiling_minus_frozen": float(ceiling_minus_frozen),
            "share": S_SEL_SHARE, "needed": needed,
            "passed": float(ceiling_minus_frozen) > 0.0 and float(learned_minus_frozen) >= needed}


__all__ = ["BASE_COLUMNS", "COLUMNS", "CONFIGURATIONS", "COVERAGE_POSITIVES", "COVERAGE_TRAINING_HOUSES", "EXTRA",
           "EXTRA_ENCODING", "FOLD_KINDS", "FoldFacts", "HEADS", "HEAD_SET", "INTEGRITY_CONFIGURATION", "MERGE_EXTRA",
           "P2ConstrainedHeadsError",
           "REGISTERED_CONFIGURATION", "SCHEMA_VERSION", "SELECTION_MARGIN", "SPLIT_EXTRA", "SPLIT_FAMILIES", "S_SEL_SHARE",
           "Scorer", "attach", "choose_configuration", "coverage", "encode", "encoded_tensor", "encoding_of", "encoding_statistics",
           "group_batches", "mean_loss", "merge_extra", "protocol_constants", "registered_features", "row_values", "s_sel",
           "seed_name", "split_extra", "table", "train_head", "train_head_set", "train_tables", "validate_protocol"]
