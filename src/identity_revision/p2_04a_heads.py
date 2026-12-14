"""P2-04-1, Stage A (P2-04-P Section 5 item 7, "Heads"; Section 7 items 7, 8, 9 and 11): the LINK and UNLINK heads of
the ``on`` and ``part_of`` edges, their training tables, the scorer and the mechanism checks.

Planned: reviewed by the user before any run (D-059).  One head per row type: ``on_link``, ``on_unlink``,
``part_of_link`` and ``part_of_unlink``.  The heads of an edge type are trained only where check 5 leaves room on
that type (T-E minus ``rule``); that reading belongs to the report, not to this module.  A payload holds the heads
that were trained; the ``Scorer`` names the other row types (``rule_types``) and a learned arm leaves them to the
rule (``p2_04a_arms.decide``).

Recipe: the frozen one of ruling 99-1 as P2-03b adapted it (``p2_03b_heads``; its constants, initialisation, schedule
and loop are used unchanged):

- field-wise encoding by ``p2_04a_candidates.ENCODING``: log1p on counts, then (x - mean) / population std over the
  training houses' rows of the head; a std below 1e-8 is replaced by 1; identity fields keep mean 0 and std 1;
- Linear(d, 128), GELU, Linear(128, 128), GELU, Linear(128, 1), weights drawn after
  ``torch.manual_seed(lean_model.head_seed(seed, "p2_04a:<head>"))``;
- binary cross-entropy with ``pos_weight`` = negatives / positives; AdamW (weight decay 1e-4), cosine learning rate
  1e-3 to 1e-5 over 20 epochs, gradient norm clipped to 1.0, one torch thread; one batch per (episode, tick) group,
  group order shuffled per epoch by a seeded generator;
- the weights of the epoch with the lowest loss on the selection houses are kept (ties to the earlier epoch); a head
  with no selection rows is refused.  Per-epoch train and selection losses are kept in the payload.

Decision: sigmoid(logit) >= 0.5 (``p2_04a_arms.ACCEPT_PROBABILITY``).

A training group is one sealed tick of a job with its labels, as ``p2_03b_heads.groups_from_outputs`` builds it::

    {"episode": "...", "house": "house_0412", "tick": 30, "seal": "<sha256>", "rows": [...], "labels": {...}}

Mechanism checks:

- leakage (item 11, ``check_schema``): every feature of every row is one finite number and the fields are the
  registered ones, so no descriptor vector, type or asset can reach a head;
- coverage (item 8): in r0 at least 200 positive rows per head, 100 for an unlink head, from at least 15 training
  houses;
- imitation sufficiency (item 7): a head of the same recipe fitted to the ``rule`` arm's acceptance reaches
  class-balanced agreement >= 0.99 on the training houses (0.95 to 0.99 partial; below, a ruling).  The rule accepts
  every unlink row, so an unlink head's target has one class and its status is ``not_applicable``;
- open- and closed-loop gap (item 9, ``held_out_loss``): a trained head's loss on the selection houses' r0 and r1
  rows; the report takes the difference.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from identity_revision import p2_03b_heads as recipe_of
from identity_revision import p2_04a_arms as arms
from identity_revision import p2_04a_candidates as cand
from vsmt import lean_model

SCHEMA_VERSION = "p2-04a-heads-v1"
HEADS = ("on_link", "on_unlink", "part_of_link", "part_of_unlink")
TARGETS = ("label", "rule")
SEEDS = recipe_of.SEEDS
EPOCHS = recipe_of.EPOCHS
COVERAGE_POSITIVES = {"on_link": 200, "on_unlink": 100, "part_of_link": 200, "part_of_unlink": 100}
COVERAGE_TRAINING_HOUSES = 15
IMITATION_PASS = recipe_of.IMITATION_PASS
IMITATION_PARTIAL = recipe_of.IMITATION_PARTIAL

groups_from_outputs = recipe_of.groups_from_outputs
split_groups = recipe_of.split_groups


class P2EdgeHeadsError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2EdgeHeadsError(code)


def recipe() -> dict[str, Any]:
    """The registered recipe, as ``configs/p2/p2_04a_protocol.json`` states it under ``heads``."""

    return {"schema_version": SCHEMA_VERSION, "heads": list(HEADS), "recipe_of": recipe_of.SCHEMA_VERSION,
            "hidden": recipe_of.HIDDEN, "epochs": EPOCHS, "learning_rate": recipe_of.LEARNING_RATE,
            "learning_rate_min": recipe_of.LEARNING_RATE_MIN, "weight_decay": recipe_of.WEIGHT_DECAY,
            "gradient_clip": recipe_of.GRADIENT_CLIP, "threads": recipe_of.THREADS, "std_floor": recipe_of.STD_FLOOR,
            "seeds": list(SEEDS), "accept_probability": arms.ACCEPT_PROBABILITY,
            "coverage": {"positives": dict(COVERAGE_POSITIVES), "training_houses": COVERAGE_TRAINING_HOUSES},
            "imitation": {"pass": IMITATION_PASS, "partial": IMITATION_PARTIAL}}


def heads_of(edge_types: Sequence[str]) -> tuple[str, ...]:
    """The heads of ``edge_types``, in ``HEADS`` order."""

    _require(set(edge_types) <= set(cand.TYPES_OF), "edge_type_unknown")
    return tuple(head for head in HEADS if cand.EDGE_TYPE_OF[head] in edge_types)


def validate_protocol(protocol: Mapping[str, Any]) -> None:
    _require(dict(protocol.get("heads") or {}) == recipe(), "protocol_heads_differs")


def columns(head: str) -> tuple[str, ...]:
    _require(head in HEADS, f"head_unknown:{head}")
    return tuple(cand.FEATURES[head])


def check_schema(rows: Sequence[Mapping[str, Any]]) -> int:
    """Item 11: refuse a row whose features are not exactly the registered scalar fields; returns the rows checked."""

    for row in rows:
        _require(row["type"] in HEADS, f"row_type_unknown:{row['type']}")
        features = row["features"]
        _require(tuple(features) == columns(row["type"]), f"feature_fields_differ:{row['candidate_id']}")
        for name, value in features.items():
            scalar = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            _require(scalar, f"feature_not_a_finite_scalar:{row['candidate_id']}:{name}")
    return len(rows)


# --------------------------------------------------------------------------
# tables and encoding
# --------------------------------------------------------------------------

def rule_target(row: Mapping[str, Any]) -> bool:
    """The ``rule`` arm's acceptance of one row (``p2_04a_arms``): the type's test for a link, every unlink row."""

    return bool(row["scores"][arms.LINK_OF[row["type"]]["rule_test"]]) if row["type"] in cand.LINK_TYPES else True


def table(groups: Sequence[Mapping[str, Any]], head: str, *, target: str = "label") -> dict[str, Any]:
    """The rows of one head as a float64 matrix in group order, with targets, group indices and houses."""

    _require(target in TARGETS, f"target_unknown:{target}")
    names = columns(head)
    matrix, targets, group_index, houses, ids = [], [], [], [], []
    for index, group in enumerate(groups):
        chosen = [row for row in group["rows"] if row["type"] == head]
        check_schema(chosen)
        for row in chosen:
            matrix.append([row["features"][name] for name in names])
            wanted = group["labels"][row["candidate_id"]]["positive"] if target == "label" else rule_target(row)
            targets.append(float(wanted))
            group_index.append(index)
            houses.append(group["house"])
            ids.append(row["candidate_id"])
    return {"fields": names, "x": np.asarray(matrix, dtype=np.float64).reshape(-1, len(names)),
            "y": np.asarray(targets, dtype=np.float64), "group": np.asarray(group_index, dtype=np.int64),
            "houses": houses, "candidate_ids": ids}


def _logged(x: np.ndarray, kinds: Sequence[str]) -> np.ndarray:
    out = np.array(x, dtype=np.float64, copy=True).reshape(-1, len(kinds))
    for index, kind in enumerate(kinds):
        if kind == "log1p_standardize":
            out[:, index] = np.log1p(np.clip(out[:, index], 0.0, None))
    return out


def encoding_statistics(x: np.ndarray, names: Sequence[str]) -> dict[str, Any]:
    """Per field: its kind, and the mean and population std the encoding subtracts and divides by."""

    kinds = [cand.encoding_of(name) for name in names]
    logged = _logged(x, kinds)
    mean, std = [0.0] * len(names), [1.0] * len(names)
    for index, kind in enumerate(kinds):
        if kind == "identity" or logged.shape[0] == 0:
            continue
        mean[index] = float(logged[:, index].mean())
        spread = float(logged[:, index].std())
        std[index] = spread if spread >= recipe_of.STD_FLOOR else 1.0
    return {"fields": list(names), "kinds": kinds, "mean": mean, "std": std, "rows": int(logged.shape[0])}


def encode(x: np.ndarray, statistics: Mapping[str, Any]) -> np.ndarray:
    return (_logged(x, statistics["kinds"]) - np.asarray(statistics["mean"])) / np.asarray(statistics["std"])


# --------------------------------------------------------------------------
# training (the loop of ``p2_03b_heads.train_head`` on this module's tables)
# --------------------------------------------------------------------------

def seed_name(head: str, target: str = "label") -> str:
    return f"p2_04a:{head}" if target == "label" else f"p2_04a:{head}:{target}"


def train_head(train_groups: Sequence[Mapping[str, Any]], select_groups: Sequence[Mapping[str, Any]], *, head: str,
               seed: int, target: str = "label", epochs: int = EPOCHS, allow_no_selection: bool = False) -> dict[str, Any]:
    """Train one head on the training houses' groups and keep the epoch of the lowest selection loss; JSON payload.

    Refused without selection rows unless ``allow_no_selection`` (the imitation check only)."""

    import torch

    train = table(train_groups, head, target=target)
    held = table(select_groups, head, target=target)
    positives = int(train["y"].sum())
    negatives = int(train["y"].shape[0] - positives)
    _require(positives > 0 and negatives > 0, f"single_class:{head}:{target}")
    _require(held["y"].shape[0] > 0 or allow_no_selection, f"no_selection_rows:{head}:{target}")
    statistics = encoding_statistics(train["x"], train["fields"])
    name = seed_name(head, target)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(recipe_of.THREADS)
    try:
        model = recipe_of.build_head(len(train["fields"]), seed=seed, name=name)
        optimiser = torch.optim.AdamW(model.parameters(), lr=recipe_of.LEARNING_RATE, weight_decay=recipe_of.WEIGHT_DECAY)
        pos_weight = torch.tensor([negatives / positives], dtype=torch.float32)
        x_train = torch.tensor(encode(train["x"], statistics), dtype=torch.float32)
        y_train = torch.tensor(train["y"], dtype=torch.float32)
        x_held = torch.tensor(encode(held["x"], statistics), dtype=torch.float32)
        y_held = torch.tensor(held["y"], dtype=torch.float32)
        batches = [np.flatnonzero(train["group"] == g) for g in sorted(set(train["group"].tolist()))]
        order_rng = np.random.default_rng(lean_model.head_seed(seed, f"{name}:order"))
        history, best, best_state = [], None, None
        for epoch in range(epochs):
            rate = recipe_of.learning_rate(epoch, epochs)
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), recipe_of.GRADIENT_CLIP)
                optimiser.step()
                total += float(loss.detach()) * len(batches[position])
            model.eval()
            held_loss = recipe_of._mean_loss(model, x_held, y_held, pos_weight)
            history.append({"epoch": epoch, "learning_rate": rate, "train_loss": total / x_train.shape[0],
                            "train_loss_after": recipe_of._mean_loss(model, x_train, y_train, pos_weight),
                            "select_loss": held_loss})
            criterion = held_loss if not math.isnan(held_loss) else history[-1]["train_loss_after"]
            if best is None or criterion < best[1]:
                best, best_state = (epoch, criterion), recipe_of._state_to_json(model)
    finally:
        torch.set_num_threads(previous_threads)
    return {"schema_version": SCHEMA_VERSION, "head": head, "seed": int(seed), "target": target, "seed_name": name,
            "fields": list(train["fields"]), "encoding": statistics,
            "rows": {"train": int(train["y"].shape[0]), "train_positives": positives, "select": int(held["y"].shape[0]),
                     "select_positives": int(held["y"].sum())},
            "train_houses": sorted(set(train["houses"])), "select_houses": sorted(set(held["houses"])),
            "pos_weight": negatives / positives, "epochs": history, "best_epoch": best[0],
            "selection": "select_loss" if held["y"].shape[0] else "train_loss_after (no selection rows)",
            "state": best_state}


def train_heads(train_groups: Sequence[Mapping[str, Any]], select_groups: Sequence[Mapping[str, Any]], *, seed: int,
                heads: Sequence[str] = HEADS, epochs: int = EPOCHS) -> dict[str, Any]:
    """The payload a ``Scorer`` reads: one entry per trained head (check 5 may leave a type to the rule)."""

    _require(set(heads) <= set(HEADS) and len(heads) > 0, "heads_unknown")
    return {"schema_version": SCHEMA_VERSION, "seed": int(seed),
            "heads": {head: train_head(train_groups, select_groups, head=head, seed=seed, epochs=epochs) for head in heads}}


def _logits(payload: Mapping[str, Any], x: np.ndarray) -> Any:
    import torch

    model = recipe_of.build_head(len(payload["fields"]), seed=payload["seed"], name=payload["seed_name"])
    recipe_of._state_from_json(model, payload["state"])
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(encode(x, payload["encoding"]), dtype=torch.float32)).reshape(-1)


class Scorer:
    """``scorer(rows) -> {candidate_id: sigmoid}`` for the learned arms.  ``rule_types``: the row types without a
    trained head, which a learned arm leaves to the rule; a row of such a type passed here is refused."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        _require(payload.get("schema_version") == SCHEMA_VERSION, "payload_schema_differs")
        self.heads = dict(payload["heads"])
        _require(len(self.heads) > 0, "payload_without_heads")
        for head, entry in self.heads.items():
            _require(tuple(entry["fields"]) == columns(head), f"payload_fields_differ:{head}")
        self.rule_types = tuple(head for head in HEADS if head not in self.heads)

    def __call__(self, rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        import torch

        check_schema(rows)
        out: dict[str, float] = {}
        for head in sorted({row["type"] for row in rows}):
            _require(head in self.heads, f"no_trained_head:{head}")
            chosen = [row for row in rows if row["type"] == head]
            x = np.asarray([[row["features"][name] for name in columns(head)] for row in chosen], dtype=np.float64)
            probabilities = torch.sigmoid(_logits(self.heads[head], x)).tolist()
            out.update({row["candidate_id"]: float(p) for row, p in zip(chosen, probabilities)})
        return out


# --------------------------------------------------------------------------
# mechanism checks
# --------------------------------------------------------------------------

def coverage(train_groups: Sequence[Mapping[str, Any]], heads: Sequence[str] = HEADS) -> dict[str, Any]:
    """Item 8: r0 positives per head of ``heads`` on the training houses and the houses they come from."""

    _require(set(heads) <= set(HEADS) and len(heads) > 0, "heads_unknown")
    report: dict[str, Any] = {"heads": {}, "training_houses": len({group["house"] for group in train_groups})}
    for head in heads:
        rows = positives = 0
        houses: set[str] = set()
        for group in train_groups:
            for row in group["rows"]:
                if row["type"] != head:
                    continue
                rows += 1
                if group["labels"][row["candidate_id"]]["positive"]:
                    positives += 1
                    houses.add(group["house"])
        passed = positives >= COVERAGE_POSITIVES[head] and len(houses) >= COVERAGE_TRAINING_HOUSES
        report["heads"][head] = {"rows": rows, "positives": positives, "positives_min": COVERAGE_POSITIVES[head],
                                 "houses_with_positives": len(houses), "status": "pass" if passed else "ruling"}
    report["status"] = "pass" if all(entry["status"] == "pass" for entry in report["heads"].values()) else "ruling"
    return report


def imitation(train_groups: Sequence[Mapping[str, Any]], select_groups: Sequence[Mapping[str, Any]], *, seed: int = 7,
              epochs: int = EPOCHS, heads: Sequence[str] = HEADS) -> dict[str, Any]:
    """Item 7: fit each head of ``heads`` to the rule arm's acceptance; class-balanced agreement on the training
    houses."""

    import torch

    _require(set(heads) <= set(HEADS) and len(heads) > 0, "heads_unknown")
    report: dict[str, Any] = {"seed": int(seed), "target": "rule acceptance", "heads": {}}
    for head in heads:
        rows = table(train_groups, head, target="rule")
        accepted = int(rows["y"].sum())
        entry: dict[str, Any] = {"rows": int(rows["y"].shape[0]), "rule_accepted": accepted}
        if accepted in (0, rows["y"].shape[0]):
            which = "accepts" if accepted else "refuses"
            entry.update({"agreement": None, "status": "not_applicable",
                          "reason": f"the rule arm {which} every {head} row: the target has one class"})
        else:
            payload = train_head(train_groups, select_groups, head=head, seed=seed, target="rule", epochs=epochs,
                                 allow_no_selection=True)
            probabilities = torch.sigmoid(_logits(payload, rows["x"])).tolist()
            agreement = recipe_of.class_balanced_agreement([p >= arms.ACCEPT_PROBABILITY for p in probabilities],
                                                           [bool(v) for v in rows["y"]])
            entry.update({"agreement": agreement, "status": recipe_of.imitation_status(agreement),
                          "best_epoch": payload["best_epoch"]})
        report["heads"][head] = entry
    statuses = [entry["status"] for entry in report["heads"].values()]
    report["status"] = next((s for s in ("ruling", "partial", "pass", "not_applicable") if s in statuses), "not_applicable")
    return report


def held_out_loss(payload: Mapping[str, Any], groups: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Item 9: one trained head's mean BCE (its own pos_weight) on the label rows of ``groups``."""

    import torch

    rows = table(groups, payload["head"], target=payload["target"])
    if rows["y"].shape[0] == 0:
        return {"rows": 0, "loss": None}
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        _logits(payload, rows["x"]), torch.tensor(rows["y"], dtype=torch.float32),
        pos_weight=torch.tensor([payload["pos_weight"]], dtype=torch.float32))
    return {"rows": int(rows["y"].shape[0]), "positives": int(rows["y"].sum()), "loss": float(loss)}


__all__ = ["COVERAGE_POSITIVES", "COVERAGE_TRAINING_HOUSES", "EPOCHS", "HEADS", "P2EdgeHeadsError", "SCHEMA_VERSION",
           "heads_of",
           "SEEDS", "Scorer", "check_schema", "columns", "coverage", "encode", "encoding_statistics",
           "groups_from_outputs", "held_out_loss", "imitation", "recipe", "rule_target", "seed_name", "split_groups",
           "table", "train_head", "train_heads", "validate_protocol"]
