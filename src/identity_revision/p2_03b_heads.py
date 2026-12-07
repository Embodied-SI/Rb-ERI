"""P2-03b learned SPLIT / MERGE heads: training tables, the frozen recipe, the scorer and two mechanism checks.

DECISIONS P2-03b-P items 7, 9 and 11.  One head set per arm family (``p2_03b_candidates.HEAD_SETS``): B1 reads the F
columns of split and merge rows; HC reads every column of every row type.  Each head set has a SPLIT head (rows of
type split, and hc_s in HC) and a MERGE head (merge, and hc_m in HC).

Recipe (ruling 99-1, adapted; item 9):

- field-wise encoding: log1p on counts, then (x - mean) / population std over the training houses' rows of that head;
  a std below 1e-8 is replaced by 1; identity fields keep mean 0 and std 1 (``p2_03b_candidates.ENCODING``);
- Linear(d, 128), GELU, Linear(128, 128), GELU, Linear(128, 1), weights drawn after
  ``torch.manual_seed(lean_model.head_seed(seed, "p2_03b:<set>:<head>"))``;
- binary cross-entropy with ``pos_weight`` = negatives / positives over the training houses' rows;
- AdamW (weight decay 1e-4), learning rate of epoch e = 1e-5 + (1e-3 - 1e-5) (1 + cos(pi e / 20)) / 2, 20 epochs,
  gradient norm clipped to 1.0 before each step, one torch thread;
- one batch per (episode, tick) group, group order shuffled per epoch by a seeded generator;
- the weights of the epoch with the lowest held-out loss on the selection houses are kept (ties to the earlier
  epoch; every epoch runs).  Per-epoch train and selection losses are kept in the payload.  A head with no selection
  rows is refused (``no_selection_rows``): the stage stops for a ruling instead of selecting on the training loss
  (review of 2026-12-07, item 16).  Only the imitation check, which reads its fit on the training houses, keeps the
  epoch of the lowest training loss when the selection houses have no row of the head.

Decision (item 7): sigmoid(logit) >= 0.5 (``p2_03b_arms.ACCEPT_PROBABILITY``); the scorer returns the probabilities.

A training group, as ``groups_from_outputs`` builds it from one job's sealed candidates and labels::

    {"episode": "val/house_0412/ep0", "house": "house_0412", "tick": 30, "seal": "<sha256>",
     "rows": [<sealed candidate rows>], "labels": {"30|merge|e1|e4": {"positive": true, ...}, ...}}

Mechanism checks (item 11):

- coverage: in r0, at least 200 positive rows per head and (HC set) at least 100 hc_m or hc_s positives, the
  positives of each head coming from at least 15 training houses;
- imitation sufficiency: a head of the same recipe fitted to the rule arm's acceptance (``p2_03b_arms.decide("rule",
  ...)``, a per-row function of the sealed row) reaches class-balanced agreement >= 0.99 on the training houses
  (0.95 to 0.99 partial; below 0.95 a ruling).  When the rule accepts (or refuses) every row of a head (the B1 heads:
  the rule accepts every split and merge candidate) the target has one class: the status is ``not_applicable`` with
  the reason, neither a pass nor a failure, and triggers no ruling (review of 2026-12-07, item 6).
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from identity_revision import p2_03b_arms as arms
from identity_revision import p2_03b_candidates as cands
from vsmt import lean_model

SCHEMA_VERSION = "p2-03b-heads-v1"
HEADS = ("split", "merge")
HEAD_TYPES = {"split": cands.SPLIT_TYPES, "merge": cands.MERGE_TYPES}
TARGETS = ("label", "rule")
HIDDEN = 128
EPOCHS = 20
LEARNING_RATE = 1e-3
LEARNING_RATE_MIN = 1e-5
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP = 1.0
THREADS = 1
STD_FLOOR = 1e-8
#: t1 seeds (item 9); head seed s runs with memory seed s.  SAM 2.1 trains t1 with seed 7 only.
SEEDS = (7, 19, 31, 43, 59)
COVERAGE_POSITIVES_PER_HEAD = 200
COVERAGE_HC_POSITIVES = 100
COVERAGE_TRAINING_HOUSES = 15
IMITATION_PASS = 0.99
IMITATION_PARTIAL = 0.95


class P2HeadsError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2HeadsError(code)


SELECTION_RULE = ("the epoch of the lowest selection-house loss (ties to the earlier epoch); a head with no selection "
                  "rows stops the train step with exit 3 for a ruling, never selecting on the training loss (review "
                  "of 2026-12-07, item 16)")


def recipe() -> dict[str, Any]:
    """The registered recipe, as ``configs/p2/p2_03b_protocol.json`` states it under ``heads``."""

    return {"schema_version": SCHEMA_VERSION, "heads": list(HEADS), "hidden": HIDDEN, "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE, "learning_rate_min": LEARNING_RATE_MIN, "weight_decay": WEIGHT_DECAY,
            "gradient_clip": GRADIENT_CLIP, "threads": THREADS, "std_floor": STD_FLOOR, "seeds": list(SEEDS),
            "accept_probability": arms.ACCEPT_PROBABILITY, "selection": SELECTION_RULE,
            "coverage": {"positives_per_head": COVERAGE_POSITIVES_PER_HEAD, "hc_positives": COVERAGE_HC_POSITIVES,
                         "training_houses": COVERAGE_TRAINING_HOUSES},
            "imitation": {"pass": IMITATION_PASS, "partial": IMITATION_PARTIAL, "one_class": IMITATION_ONE_CLASS}}


def validate_protocol(protocol: Mapping[str, Any]) -> None:
    _require(dict(protocol.get("heads") or {}) == recipe(), "protocol_heads_differs")


def head_of(row_type: str) -> str:
    for head, types in HEAD_TYPES.items():
        if row_type in types:
            return head
    raise P2HeadsError(f"row_type_unknown:{row_type}")


def columns(head_set: str, head: str) -> tuple[str, ...]:
    _require(head_set in cands.HEAD_SETS, f"head_set_unknown:{head_set}")
    _require(head in HEADS, f"head_unknown:{head}")
    return tuple(cands.HEAD_SETS[head_set][head])


def _row_in(head_set: str, head: str, row: Mapping[str, Any]) -> bool:
    return row["type"] in cands.HEAD_SETS[head_set]["types"] and row["type"] in HEAD_TYPES[head]


# --------------------------------------------------------------------------
# training groups and tables
# --------------------------------------------------------------------------

def groups_from_outputs(outputs: Mapping[str, Any], *, episode: str, house: str) -> list[dict[str, Any]]:
    """One group per sealed tick of a job (``ArmObserver.outputs``), with its labels; the chain and the seals are checked.

    A tick with candidates but without labels is refused (harvest jobs label every tick).
    """

    candidates = list(outputs["candidates"])
    cands.verify_chain(candidates)
    labels = {int(entry["tick"]): entry for entry in outputs["labels"]}
    groups = []
    for entry in candidates:
        tick = int(entry["tick"])
        if not entry["candidates"]:
            continue
        _require(tick in labels, f"labels_missing:{episode}:{tick}")
        block = labels[tick]
        _require(block["seal"] == entry["seal"], f"label_seal_differs:{episode}:{tick}")
        ids = {row["candidate_id"] for row in entry["candidates"]}
        _require(set(block["labels"]) == ids, f"labels_differ_from_rows:{episode}:{tick}")
        groups.append({"episode": episode, "house": house, "tick": tick, "seal": entry["seal"],
                       "rows": list(entry["candidates"]), "labels": dict(block["labels"])})
    return groups


def _target(group: Mapping[str, Any], target: str) -> dict[str, bool]:
    if target == "label":
        return {cid: bool(label["positive"]) for cid, label in group["labels"].items()}
    accepted, _ = arms.decide("rule", group["rows"])
    return {row["candidate_id"]: row["candidate_id"] in accepted for row in group["rows"]}


def table(groups: Sequence[Mapping[str, Any]], head_set: str, head: str, *, target: str = "label") -> dict[str, Any]:
    """The rows of one head as a float64 matrix in group order, with targets, group indices and houses."""

    _require(target in TARGETS, f"target_unknown:{target}")
    names = columns(head_set, head)
    matrix, targets, group_index, houses, ids, types = [], [], [], [], [], []
    for index, group in enumerate(groups):
        wanted = _target(group, target)
        for row in group["rows"]:
            if not _row_in(head_set, head, row):
                continue
            values = [row["features"].get(name) for name in names]
            _require(all(v is not None for v in values), f"feature_missing:{row['candidate_id']}")
            matrix.append(values)
            targets.append(float(wanted[row["candidate_id"]]))
            group_index.append(index)
            houses.append(group["house"])
            ids.append(row["candidate_id"])
            types.append(row["type"])
    return {"fields": names, "x": np.asarray(matrix, dtype=np.float64).reshape(-1, len(names)),
            "y": np.asarray(targets, dtype=np.float64), "group": np.asarray(group_index, dtype=np.int64),
            "houses": houses, "candidate_ids": ids, "types": types}


# --------------------------------------------------------------------------
# field-wise encoding
# --------------------------------------------------------------------------

def _log1p_columns(x: np.ndarray, names: Sequence[str]) -> np.ndarray:
    out = np.array(x, dtype=np.float64, copy=True).reshape(-1, len(names))
    for index, name in enumerate(names):
        if cands.encoding_of(name) == "log1p_standardize":
            out[:, index] = np.log1p(np.clip(out[:, index], 0.0, None))
    return out


def encoding_statistics(x: np.ndarray, names: Sequence[str]) -> dict[str, Any]:
    """Per field: its kind, and the mean and population std the encoding subtracts and divides by."""

    kinds = [cands.encoding_of(name) for name in names]
    logged = _log1p_columns(x, names)
    mean, std = [0.0] * len(names), [1.0] * len(names)
    for index, kind in enumerate(kinds):
        if kind == "identity" or logged.shape[0] == 0:
            continue
        mean[index] = float(logged[:, index].mean())
        spread = float(logged[:, index].std())
        std[index] = spread if spread >= STD_FLOOR else 1.0
    return {"fields": list(names), "kinds": kinds, "mean": mean, "std": std, "rows": int(logged.shape[0])}


def encode(x: np.ndarray, statistics: Mapping[str, Any]) -> np.ndarray:
    names = statistics["fields"]
    logged = _log1p_columns(x, names)
    return (logged - np.asarray(statistics["mean"])) / np.asarray(statistics["std"])


# --------------------------------------------------------------------------
# the head and its training
# --------------------------------------------------------------------------

def _seed_name(head_set: str, head: str, target: str) -> str:
    base = f"p2_03b:{head_set}:{head}"
    return base if target == "label" else f"{base}:{target}"


def build_head(width: int, *, seed: int, name: str) -> Any:
    import torch

    torch.manual_seed(lean_model.head_seed(seed, name))
    return torch.nn.Sequential(torch.nn.Linear(width, HIDDEN), torch.nn.GELU(), torch.nn.Linear(HIDDEN, HIDDEN),
                               torch.nn.GELU(), torch.nn.Linear(HIDDEN, 1))


def learning_rate(epoch: int, epochs: int = EPOCHS) -> float:
    return LEARNING_RATE_MIN + (LEARNING_RATE - LEARNING_RATE_MIN) * (1.0 + math.cos(math.pi * epoch / epochs)) / 2.0


def _state_to_json(module: Any) -> dict[str, Any]:
    return {name: {"shape": list(tensor.shape), "values": tensor.detach().reshape(-1).tolist()}
            for name, tensor in module.state_dict().items()}


def _state_from_json(module: Any, state: Mapping[str, Any]) -> None:
    import torch

    module.load_state_dict({name: torch.tensor(entry["values"], dtype=torch.float32).reshape(entry["shape"])
                            for name, entry in state.items()})


def _mean_loss(model: Any, x: Any, y: Any, pos_weight: Any) -> float:
    import torch

    if x.shape[0] == 0:
        return float("nan")
    with torch.no_grad():
        logits = model(x).reshape(-1)
        return float(torch.nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight))


def train_head(train_groups: Sequence[Mapping[str, Any]], select_groups: Sequence[Mapping[str, Any]], *,
               head_set: str, head: str, seed: int, target: str = "label", epochs: int = EPOCHS,
               allow_no_selection: bool = False) -> dict[str, Any]:
    """Train one head on the training houses' groups, keep the epoch of the lowest selection loss; JSON payload.

    Refused without selection rows unless ``allow_no_selection`` (the imitation check only)."""

    import torch

    train = table(train_groups, head_set, head, target=target)
    held = table(select_groups, head_set, head, target=target)
    positives = int(train["y"].sum())
    negatives = int(train["y"].shape[0] - positives)
    _require(positives > 0 and negatives > 0, f"single_class:{head_set}:{head}:{target}")
    _require(held["y"].shape[0] > 0 or allow_no_selection, f"no_selection_rows:{head_set}:{head}:{target}")
    statistics = encoding_statistics(train["x"], train["fields"])
    name = _seed_name(head_set, head, target)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(THREADS)
    try:
        model = build_head(len(train["fields"]), seed=seed, name=name)
        optimiser = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        pos_weight = torch.tensor([negatives / positives], dtype=torch.float32)
        x_train = torch.tensor(encode(train["x"], statistics), dtype=torch.float32)
        y_train = torch.tensor(train["y"], dtype=torch.float32)
        x_held = torch.tensor(encode(held["x"], statistics), dtype=torch.float32)
        y_held = torch.tensor(held["y"], dtype=torch.float32)
        batches = [np.flatnonzero(train["group"] == g) for g in sorted(set(train["group"].tolist()))]
        order_rng = np.random.default_rng(lean_model.head_seed(seed, f"{name}:order"))
        history, best, best_state = [], None, None
        for epoch in range(epochs):
            rate = learning_rate(epoch, epochs)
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
                optimiser.step()
                total += float(loss.detach()) * len(batches[position])
            model.eval()
            held_loss = _mean_loss(model, x_held, y_held, pos_weight)
            history.append({"epoch": epoch, "learning_rate": rate, "train_loss": total / x_train.shape[0],
                            "train_loss_after": _mean_loss(model, x_train, y_train, pos_weight),
                            "select_loss": held_loss})
            criterion = held_loss if not math.isnan(held_loss) else history[-1]["train_loss_after"]
            if best is None or criterion < best[1]:
                best, best_state = (epoch, criterion), _state_to_json(model)
    finally:
        torch.set_num_threads(previous_threads)
    return {"schema_version": SCHEMA_VERSION, "head_set": head_set, "head": head, "seed": int(seed), "target": target,
            "seed_name": name, "fields": list(train["fields"]), "encoding": statistics,
            "rows": {"train": int(train["y"].shape[0]), "train_positives": positives, "select": int(held["y"].shape[0]),
                     "select_positives": int(held["y"].sum())},
            "train_houses": sorted(set(train["houses"])), "select_houses": sorted(set(held["houses"])),
            "pos_weight": negatives / positives, "epochs": history, "best_epoch": best[0],
            "selection": "select_loss" if held["y"].shape[0] else "train_loss_after (no selection rows)",
            "state": best_state}


def selection_rows(select_groups: Sequence[Mapping[str, Any]], head_set: str) -> dict[str, int]:
    """Rows of each head on the selection houses; a head with none stops the train step for a ruling."""

    return {head: int(table(select_groups, head_set, head)["y"].shape[0]) for head in HEADS}


def train_head_set(train_groups: Sequence[Mapping[str, Any]], select_groups: Sequence[Mapping[str, Any]], *,
                   head_set: str, seed: int, epochs: int = EPOCHS) -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "head_set": head_set, "seed": int(seed),
            "heads": {head: train_head(train_groups, select_groups, head_set=head_set, head=head, seed=seed,
                                       epochs=epochs) for head in HEADS}}


class Scorer:
    """``scorer(rows) -> {candidate_id: sigmoid}`` for ``ArmObserver(decision="learned")``, from a head-set payload."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        _require(payload.get("schema_version") == SCHEMA_VERSION, "payload_schema_differs")
        self.head_set = payload["head_set"]
        self.heads: dict[str, tuple[Any, Mapping[str, Any]]] = {}
        for head in HEADS:
            entry = payload["heads"][head]
            _require(tuple(entry["fields"]) == columns(self.head_set, head), f"payload_fields_differ:{head}")
            model = build_head(len(entry["fields"]), seed=entry["seed"], name=entry["seed_name"])
            _state_from_json(model, entry["state"])
            model.eval()
            self.heads[head] = (model, entry["encoding"])

    def __call__(self, rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        import torch

        out: dict[str, float] = {}
        for head, (model, statistics) in self.heads.items():
            chosen = [row for row in rows if row["type"] in HEAD_TYPES[head]]
            if not chosen:
                continue
            for row in chosen:
                _require(row["type"] in cands.HEAD_SETS[self.head_set]["types"], f"row_type_outside_head_set:{row['type']}")
            x = np.asarray([[row["features"][name] for name in statistics["fields"]] for row in chosen], dtype=np.float64)
            with torch.no_grad():
                logits = model(torch.tensor(encode(x, statistics), dtype=torch.float32)).reshape(-1)
                probabilities = torch.sigmoid(logits).tolist()
            out.update({row["candidate_id"]: float(p) for row, p in zip(chosen, probabilities)})
        return out


# --------------------------------------------------------------------------
# mechanism checks (item 11)
# --------------------------------------------------------------------------

def coverage(train_groups: Sequence[Mapping[str, Any]], head_set: str) -> dict[str, Any]:
    """r0 positives per head on the training houses, the houses they come from, and (HC) the hc_m + hc_s positives."""

    report: dict[str, Any] = {"head_set": head_set, "heads": {}}
    hc_positives = 0
    for head in HEADS:
        by_type: Counter = Counter()
        houses: set[str] = set()
        rows = 0
        for group in train_groups:
            for row in group["rows"]:
                if not _row_in(head_set, head, row):
                    continue
                rows += 1
                if group["labels"][row["candidate_id"]]["positive"]:
                    by_type[row["type"]] += 1
                    houses.add(group["house"])
        positives = sum(by_type.values())
        hc_positives += by_type.get("hc_m", 0) + by_type.get("hc_s", 0)
        passed = positives >= COVERAGE_POSITIVES_PER_HEAD and len(houses) >= COVERAGE_TRAINING_HOUSES
        report["heads"][head] = {"rows": rows, "positives": positives, "positives_by_type": dict(sorted(by_type.items())),
                                 "houses_with_positives": len(houses), "status": "pass" if passed else "ruling"}
    if head_set == "HC":
        report["hc_positives"] = hc_positives
        report["hc_status"] = "pass" if hc_positives >= COVERAGE_HC_POSITIVES else "ruling"
    report["training_houses"] = len({group["house"] for group in train_groups})
    report["status"] = "pass" if all(h["status"] == "pass" for h in report["heads"].values()) and \
        report.get("hc_status", "pass") == "pass" else "ruling"
    return report


def class_balanced_agreement(predicted: Sequence[bool], wanted: Sequence[bool]) -> float | None:
    """Mean of the per-class agreement rates; None when a class is absent from ``wanted``."""

    pairs = list(zip(predicted, wanted))
    rates = []
    for cls in (True, False):
        members = [p for p, w in pairs if w == cls]
        if not members:
            return None
        rates.append(sum(1 for p in members if p == cls) / len(members))
    return sum(rates) / len(rates)


IMITATION_ONE_CLASS = ("not_applicable: the rule arm accepts (or refuses) every row of the head (the B1 heads); neither a "
                       "pass nor a failure, no ruling (review of 2026-12-07, item 6); below the partial bound on any "
                       "other head the train step stops with exit 3 for a ruling")


def imitation_status(agreement: float | None) -> str:
    if agreement is None:
        return "not_applicable"
    if agreement >= IMITATION_PASS:
        return "pass"
    return "partial" if agreement >= IMITATION_PARTIAL else "ruling"


def imitation(train_groups: Sequence[Mapping[str, Any]], select_groups: Sequence[Mapping[str, Any]], *, head_set: str,
              seed: int = 7, epochs: int = EPOCHS) -> dict[str, Any]:
    """Fit each head of the set to the rule arm's acceptance; class-balanced agreement on the training houses."""

    report: dict[str, Any] = {"head_set": head_set, "seed": int(seed), "target": "rule acceptance", "heads": {}}
    for head in HEADS:
        rows = table(train_groups, head_set, head, target="rule")
        accepted = int(rows["y"].sum())
        entry: dict[str, Any] = {"rows": int(rows["y"].shape[0]), "rule_accepted": accepted}
        if accepted in (0, rows["y"].shape[0]):
            which = "accepts" if accepted else "refuses"
            entry.update({"agreement": None, "status": "not_applicable",
                          "reason": f"the rule arm {which} every {head} row of the {head_set} set: the target has one class"})
        else:
            payload = train_head(train_groups, select_groups, head_set=head_set, head=head, seed=seed, target="rule",
                                 epochs=epochs, allow_no_selection=True)
            probabilities = _predict(payload, rows["x"])
            agreement = class_balanced_agreement([p >= arms.ACCEPT_PROBABILITY for p in probabilities],
                                                 [bool(v) for v in rows["y"]])
            entry.update({"agreement": agreement, "status": imitation_status(agreement), "best_epoch": payload["best_epoch"]})
        report["heads"][head] = entry
    statuses = [entry["status"] for entry in report["heads"].values()]
    order = ("ruling", "partial", "pass", "not_applicable")
    report["status"] = next((s for s in order if s in statuses), "not_applicable")
    return report


def _logits(payload: Mapping[str, Any], x: np.ndarray) -> Any:
    import torch

    model = build_head(len(payload["fields"]), seed=payload["seed"], name=payload["seed_name"])
    _state_from_json(model, payload["state"])
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(encode(x, payload["encoding"]), dtype=torch.float32)).reshape(-1)


def _predict(payload: Mapping[str, Any], x: np.ndarray) -> list[float]:
    import torch

    return torch.sigmoid(_logits(payload, x)).tolist()


def held_out_loss(payload: Mapping[str, Any], groups: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One trained head's mean BCE (its own pos_weight) on the label rows of ``groups``: the item-11 reading r1 - r0
    compares it on the selection houses' r0 and r1 rows (the open- and closed-loop gap)."""

    import torch

    rows = table(groups, payload["head_set"], payload["head"], target=payload["target"])
    if rows["y"].shape[0] == 0:
        return {"rows": 0, "loss": None}
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        _logits(payload, rows["x"]), torch.tensor(rows["y"], dtype=torch.float32),
        pos_weight=torch.tensor([payload["pos_weight"]], dtype=torch.float32))
    return {"rows": int(rows["y"].shape[0]), "positives": int(rows["y"].sum()), "loss": float(loss)}


def split_groups(groups: Iterable[Mapping[str, Any]], *, train_houses: Iterable[str], select_houses: Iterable[str]
                 ) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Groups of the training houses and of the selection houses; a group of any other house is refused."""

    train, select = set(train_houses), set(select_houses)
    _require(not (train & select), "train_select_overlap")
    out_train, out_select = [], []
    for group in groups:
        if group["house"] in train:
            out_train.append(group)
        elif group["house"] in select:
            out_select.append(group)
        else:
            raise P2HeadsError(f"group_house_outside_split:{group['house']}")
    return out_train, out_select


__all__ = ["EPOCHS", "HEADS", "HEAD_TYPES", "P2HeadsError", "SCHEMA_VERSION", "SEEDS", "Scorer", "build_head",
           "class_balanced_agreement", "columns", "coverage", "encode", "encoding_statistics", "groups_from_outputs",
           "head_of", "held_out_loss", "imitation", "imitation_status", "learning_rate", "recipe", "selection_rows", "split_groups", "table", "train_head",
           "train_head_set", "validate_protocol"]
