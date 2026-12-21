"""L-G (learned grouping): the pair head, its training recipe, the scorer and the two checks made before any cache.

Registered in ``docs/reviews/2026-12-16_p2_sam2_lg_registration.md``.  The head scores whether O-G would group two
masks of one SAM 2.1 frame (``p2_lg_pairs.pair_target``) from the public fields ``p2_lg_pairs.FIELDS``.

Recipe: the P2-03b head recipe (``p2_03b_heads``, from ruling 99-1) on the L-G fields:

- field-wise encoding by ``p2_lg_pairs.ENCODING``: identity fields as they are; the others (after log1p for
  ``log1p_standardize``) minus the training rows' mean over their population std (a std below 1e-8 is taken as 1);
- Linear(20, 128), GELU, Linear(128, 128), GELU, Linear(128, 1), weights drawn after
  ``torch.manual_seed(lean_model.head_seed(seed, "p2_lg:pair"))`` (``p2_03b_heads.build_head``);
- binary cross-entropy with ``pos_weight`` = negatives / positives of the training rows; AdamW, weight decay 1e-4, the
  cosine learning rate of ``p2_03b_heads.learning_rate`` over 20 epochs, gradient norm clipped to 1.0, one thread;
- one batch per sampled frame (all its pairs), frame order shuffled per epoch by a seeded generator;
- the weights of the epoch with the lowest loss on the selection houses are kept (ties to the earlier epoch).  Per-epoch
  training and selection losses are kept in the payload.

Tables (``table``), one per house from ``ops/p2/p2_lg_pairs_job.py``::

    {"house": "procthor10k-0.1.2-train-06630", "x": float [P, 20], "y": int [P], "frame": int [P] (frame index),
     "relation": int [P] (index into p2_lg_pairs.RELATIONS), "small": int [P], "large": int [P] (positions of the
     pair's fragments in the frame)}

Checks, limits fixed before any run (``coverage``, ``imitation``):

- coverage: at least ``COVERAGE_POSITIVES`` (2,000) positive training pairs from at least ``COVERAGE_HOUSES`` (30)
  training houses, and at least ``COVERAGE_PER_RELATION`` (200) positives in each relation;
- imitation sufficiency (open loop, selection houses): the head of seed ``SEED`` scores every pair of every sampled
  selection frame, ``p2_lg_pairs.average_linkage`` groups the frame, and the grouped-pair precision (pairs put in one
  group that O-G groups too) is at least ``IMITATION_MIN_PRECISION`` (0.90).  Recall and the other seeds' figures are
  reported and decide nothing.

Example: a training table of 3 frames with 2 positive pairs among 40 trains to a payload with ``rows`` {"train": 40,
"train_positives": 2, ...}, ``best_epoch`` and ``state``; ``Scorer(payload)(x)`` returns one probability per row.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from identity_revision import p2_03b_heads as heads
from identity_revision import p2_lg_pairs as pairs
from vsmt import lean_model

SCHEMA_VERSION = "p2-lg-head-v1"
SEED_NAME = "p2_lg:pair"
SEEDS = heads.SEEDS
SEED = 7
EPOCHS = heads.EPOCHS
COVERAGE_POSITIVES = 2000
COVERAGE_HOUSES = 30
COVERAGE_PER_RELATION = 200
IMITATION_MIN_PRECISION = 0.90
#: L-G-c pre-run check: grouped-pair precision on the selection houses at the calibrated threshold (Section 13)
CALIBRATED_MIN_PRECISION = 0.5


class P2LgHeadError(ValueError):
    """An inconsistent table or payload."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2LgHeadError(code)


def recipe() -> dict[str, Any]:
    return {"fields": list(pairs.FIELDS), "encoding": dict(pairs.ENCODING), "hidden": heads.HIDDEN, "epochs": EPOCHS,
            "learning_rate": heads.LEARNING_RATE, "learning_rate_min": heads.LEARNING_RATE_MIN,
            "weight_decay": heads.WEIGHT_DECAY, "gradient_clip": heads.GRADIENT_CLIP, "threads": heads.THREADS,
            "seed_name": SEED_NAME, "seeds": list(SEEDS), "decision_seed": SEED,
            "group_min_probability": pairs.GROUP_MIN_PROBABILITY,
            "selection": "the epoch of the lowest selection-house loss (ties to the earlier epoch)"}


def check_table(table: Mapping[str, Any]) -> None:
    x = np.asarray(table["x"])
    n = x.shape[0]
    _require(x.ndim == 2 and x.shape[1] == len(pairs.FIELDS), "table_width_differs_from_fields")
    _require(all(np.asarray(table[k]).shape == (n,) for k in ("y", "frame", "relation", "small", "large")),
             "table_columns_differ_in_length")
    _require(bool(np.isin(np.asarray(table["y"]), (0, 1)).all()), "target_not_binary")


def stacked(tables: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Rows of several houses; ``group`` numbers the (house, frame) batches."""

    xs, ys, groups, relations, houses = [], [], [], [], []
    offset = 0
    for table in tables:
        check_table(table)
        frame = np.asarray(table["frame"], dtype=np.int64)
        _, inverse = np.unique(frame, return_inverse=True)
        xs.append(np.asarray(table["x"], dtype=np.float64))
        ys.append(np.asarray(table["y"], dtype=np.int64))
        groups.append(inverse.reshape(-1) + offset)
        relations.append(np.asarray(table["relation"], dtype=np.int64))
        houses.extend([str(table["house"])] * frame.shape[0])
        offset += int(inverse.max()) + 1 if frame.shape[0] else 0
    width = len(pairs.FIELDS)
    return {"x": np.concatenate(xs) if xs else np.zeros((0, width)), "y": np.concatenate(ys) if ys else np.zeros(0, np.int64),
            "group": np.concatenate(groups) if groups else np.zeros(0, np.int64),
            "relation": np.concatenate(relations) if relations else np.zeros(0, np.int64), "houses": houses}


def encoding_statistics(x: np.ndarray) -> dict[str, Any]:
    kinds = [pairs.ENCODING[name] for name in pairs.FIELDS]
    logged = _logged(x, kinds)
    mean, std = [0.0] * len(kinds), [1.0] * len(kinds)
    for index, kind in enumerate(kinds):
        if kind == "identity" or logged.shape[0] == 0:
            continue
        mean[index] = float(logged[:, index].mean())
        spread = float(logged[:, index].std())
        std[index] = spread if spread >= heads.STD_FLOOR else 1.0
    return {"fields": list(pairs.FIELDS), "kinds": kinds, "mean": mean, "std": std, "rows": int(logged.shape[0])}


def _logged(x: np.ndarray, kinds: Sequence[str]) -> np.ndarray:
    out = np.array(x, dtype=np.float64, copy=True).reshape(-1, len(kinds))
    for index, kind in enumerate(kinds):
        if kind == "log1p_standardize":
            out[:, index] = np.log1p(np.clip(out[:, index], 0.0, None))
    return out


def encode(x: np.ndarray, statistics: Mapping[str, Any]) -> np.ndarray:
    _require(list(statistics["fields"]) == list(pairs.FIELDS), "encoding_fields_differ")
    return (_logged(x, statistics["kinds"]) - np.asarray(statistics["mean"])) / np.asarray(statistics["std"])


def train(train_tables: Sequence[Mapping[str, Any]], select_tables: Sequence[Mapping[str, Any]], *, seed: int,
          epochs: int = EPOCHS) -> dict[str, Any]:
    """One head; the JSON payload with the weights of the epoch of the lowest selection loss."""

    import torch

    train_rows, held = stacked(train_tables), stacked(select_tables)
    positives = int(train_rows["y"].sum())
    negatives = int(train_rows["y"].shape[0] - positives)
    _require(positives > 0 and negatives > 0, "single_class")
    _require(held["y"].shape[0] > 0, "no_selection_rows")
    statistics = encoding_statistics(train_rows["x"])
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(heads.THREADS)
    try:
        model = heads.build_head(len(pairs.FIELDS), seed=seed, name=SEED_NAME)
        optimiser = torch.optim.AdamW(model.parameters(), lr=heads.LEARNING_RATE, weight_decay=heads.WEIGHT_DECAY)
        pos_weight = torch.tensor([negatives / positives], dtype=torch.float32)
        x_train = torch.tensor(encode(train_rows["x"], statistics), dtype=torch.float32)
        y_train = torch.tensor(train_rows["y"], dtype=torch.float32)
        x_held = torch.tensor(encode(held["x"], statistics), dtype=torch.float32)
        y_held = torch.tensor(held["y"], dtype=torch.float32)
        order = np.argsort(train_rows["group"], kind="stable")
        bounds = np.flatnonzero(np.diff(train_rows["group"][order])) + 1
        batches = np.split(order, bounds)
        order_rng = np.random.default_rng(lean_model.head_seed(seed, f"{SEED_NAME}:order"))
        history, best, best_state = [], None, None
        for epoch in range(epochs):
            rate = heads.learning_rate(epoch, epochs)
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), heads.GRADIENT_CLIP)
                optimiser.step()
                total += float(loss.detach()) * len(batches[position])
            model.eval()
            held_loss = heads._mean_loss(model, x_held, y_held, pos_weight)
            history.append({"epoch": epoch, "learning_rate": rate, "train_loss": total / x_train.shape[0],
                            "train_loss_after": heads._mean_loss(model, x_train, y_train, pos_weight),
                            "select_loss": held_loss})
            if best is None or held_loss < best[1]:
                best, best_state = (epoch, held_loss), heads._state_to_json(model)
    finally:
        torch.set_num_threads(previous_threads)
    return {"schema_version": SCHEMA_VERSION, "seed": int(seed), "seed_name": SEED_NAME, "recipe": recipe(),
            "encoding": statistics,
            "rows": {"train": int(train_rows["y"].shape[0]), "train_positives": positives,
                     "select": int(held["y"].shape[0]), "select_positives": int(held["y"].sum())},
            "train_houses": sorted(set(train_rows["houses"])), "select_houses": sorted(set(held["houses"])),
            "pos_weight": negatives / positives, "epochs": history, "best_epoch": best[0], "state": best_state}


class Scorer:
    """``scorer(x) -> probabilities`` for raw pair rows (``p2_lg_pairs.frame_pairs``'s ``x``), from a payload."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        import torch

        _require(payload.get("schema_version") == SCHEMA_VERSION, "payload_schema_differs")
        self.statistics = payload["encoding"]
        self.model = heads.build_head(len(pairs.FIELDS), seed=int(payload["seed"]), name=SEED_NAME)
        heads._state_from_json(self.model, payload["state"])
        self.model.eval()
        self._torch = torch

    def __call__(self, x: Any) -> np.ndarray:
        torch = self._torch
        rows = np.asarray(x, dtype=np.float64).reshape(-1, len(pairs.FIELDS))
        if rows.shape[0] == 0:
            return np.zeros(0)
        with torch.no_grad():
            logits = self.model(torch.tensor(encode(rows, self.statistics), dtype=torch.float32)).reshape(-1)
        return torch.sigmoid(logits).double().numpy()


def coverage(train_tables: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The coverage check on the training tables."""

    positives_by_house = {str(t["house"]): int(np.asarray(t["y"]).sum()) for t in train_tables}
    per_relation = {name: 0 for name in pairs.RELATIONS}
    for table in train_tables:
        y, relation = np.asarray(table["y"]), np.asarray(table["relation"])
        for k, name in enumerate(pairs.RELATIONS):
            per_relation[name] += int(y[relation == k].sum())
    total = sum(positives_by_house.values())
    houses = sum(1 for n in positives_by_house.values() if n > 0)
    passed = (total >= COVERAGE_POSITIVES and houses >= COVERAGE_HOUSES
              and all(n >= COVERAGE_PER_RELATION for n in per_relation.values()))
    return {"passed": bool(passed), "positives": total, "houses_with_positives": houses, "per_relation": per_relation,
            "limits": {"positives": COVERAGE_POSITIVES, "houses": COVERAGE_HOUSES, "per_relation": COVERAGE_PER_RELATION}}


def open_loop(tables: Sequence[Mapping[str, Any]], scorer: Any, *,
              threshold: float = pairs.GROUP_MIN_PROBABILITY) -> dict[str, Any]:
    """Grouped-pair counts of a scorer on the sampled frames of the tables: per frame, every pair scored, the frame's
    fragments grouped by ``p2_lg_pairs.average_linkage`` at ``threshold``, and each pair counted as grouped or not."""

    total = {name: {"pairs": 0, "positives": 0, "grouped": 0, "grouped_positives": 0} for name in (*pairs.RELATIONS, "all")}
    for table in tables:
        check_table(table)
        frame_of = np.asarray(table["frame"])
        small, large = np.asarray(table["small"]), np.asarray(table["large"])
        probabilities = scorer(table["x"])
        for frame in sorted(set(frame_of.tolist())):
            rows = np.flatnonzero(frame_of == frame)
            names = [(int(small[r]), int(large[r])) for r in rows]
            ids = sorted({f for pair in names for f in pair})
            groups = pairs.average_linkage([str(f) for f in ids], [(str(a), str(b)) for a, b in names],
                                           probabilities[rows].tolist(), threshold=threshold)
            counts = pairs.grouped_pair_counts([(str(a), str(b)) for a, b in names],
                                               [pairs.RELATIONS[int(r)] for r in np.asarray(table["relation"])[rows]],
                                               np.asarray(table["y"])[rows].tolist(), groups)
            for name, c in counts.items():
                for key, value in c.items():
                    total[name][key] += int(value)
    return {"counts": total, "rates": pairs.precision_recall(total)}


def imitation(result: Mapping[str, Any]) -> dict[str, Any]:
    precision = result["rates"]["all"]["precision"]
    return {"passed": precision is not None and precision >= IMITATION_MIN_PRECISION, "precision": precision,
            "recall": result["rates"]["all"]["recall"], "limit": IMITATION_MIN_PRECISION}


def calibration(result: Mapping[str, Any], *, threshold: float, reference: Mapping[str, Any]) -> dict[str, Any]:
    """L-G-c's pre-run check: at the calibrated threshold, grouped-pair precision is at least
    ``CALIBRATED_MIN_PRECISION`` and above the precision of ``reference`` (the open loop at 0.5)."""

    precision = result["rates"]["all"]["precision"]
    before = reference["rates"]["all"]["precision"]
    passed = precision is not None and precision >= CALIBRATED_MIN_PRECISION and (before is None or precision > before)
    return {"passed": bool(passed), "threshold": float(threshold), "precision": precision,
            "recall": result["rates"]["all"]["recall"], "limit": CALIBRATED_MIN_PRECISION,
            "precision_at_0.5": before, "recall_at_0.5": reference["rates"]["all"]["recall"]}


__all__ = ["CALIBRATED_MIN_PRECISION", "COVERAGE_HOUSES", "COVERAGE_PER_RELATION", "COVERAGE_POSITIVES", "EPOCHS", "IMITATION_MIN_PRECISION",
           "P2LgHeadError", "SCHEMA_VERSION", "SEED", "SEEDS", "SEED_NAME", "Scorer", "calibration", "check_table", "coverage",
           "encode", "encoding_statistics", "imitation", "open_loop", "recipe", "stacked", "train"]
