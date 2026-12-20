"""F-RL (learned far-retracted acceptance): the gate that decides where F-R's bonus applies, its rows and its fit.

Registered in ``docs/reviews/2026-12-20_p2_sam2_frl_registration.md`` (user ruling of 2026-12-20, "Approve as
recommended").  The memory, its heads, recall, the solve, the existence step and the executor are the frozen
``dea8c20`` code.  The scope is F-R's (``p2_fr_bonus.raised_rows``: record retracted and farther than 3.0 m); within
it the gate gives a probability p(x) that the record is the mask's own object, and F-R's +2.0 is added only where
p(x) >= tau.  No other row, no birth logit and no feature changes.

Inputs x (``INPUTS``, 18, all public): the 14 association features of the row and the 4 birth features of its mask.
Inside the scope ``state_is_retracted`` is 1 and the other two state flags are 0, so after standardization those
three columns are 0 and carry no weight; they stay in x so that the order is the frozen one.

Label of a row (after the rows are sealed): positive when the record's strict-majority object before the frame
(evaluator ledger) is the mask's dominant object at 0.5 share (teacher rule), negative otherwise, including masks
without an in-scope object and records without a majority (``labels``, through ``p2_fr_report.bind_classes``).

Fit (``fit_gate``): class-balanced logistic regression with an L2 penalty, C = 1.0, intercept not penalized
(objective 0.5 |w|^2 + C sum_i s_i logloss_i, s_i = n / (2 n_class)), on inputs standardized with the training
mean and standard deviation (a column with standard deviation 0 is divided by 1), solved by Newton steps.
Cross-fitting: five folds by house (houses sorted, permuted with seed 20261205, fold = position mod 5); tau is the
out-of-fold probability at which half of the positive rows are kept (the ceil(n/2)-th largest out-of-fold
probability among positives).  The gate applied in the runs is the fit on all training rows with that tau.

Checks before any F-RL run (``CHECKS``): G1 at least 100 positive rows of at least 20 objects (else the gate is not
fit), G2 out-of-fold AUC at least 0.80, G3 out-of-fold precision at tau at least three times the base rate.

Example (one frame, one far retracted row)::

    stage_a["association_rows"] = [{"fragment_id": "fragment:0003", "entity_id": "entity:1", "features": [14 values]}]
    stage_a["birth_rows"] = [{"fragment_id": "fragment:0003", "features": [0.81, 0.0, 5120.0, 0.97]}]
    scope_rows(stage_a, min_distance_m=3.0)
    -> [{"pair": "fragment:0003|entity:1", "fragment_id": "fragment:0003", "entity_id": "entity:1",
         "distance_m": 7.2, "x": [18 values]}]
    Gate(payload).probability(x) -> 0.71; with tau 0.62 the row gets +2.0, with tau 0.80 it does not.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from identity_revision import p2_fr_bonus as bonus

SCHEMA_VERSION = "p2-frl-gate-v1"
#: the frozen orders (``vsmt.lean_assignment.ASSOCIATION_FEATURES`` and ``BIRTH_FEATURES``), checked at every frame
ASSOCIATION_INPUTS = ("cosine_to_descriptor_mean", "cosine_to_best_view_descriptor", "centroid_distance_m", "aabb_iou",
                      "log_size_ratio", "ticks_since_last_seen", "missed_opportunity_count", "state_is_active",
                      "state_is_dormant", "state_is_retracted", "cosine_rank_within_recall",
                      "cosine_margin_to_runner_up", "mutual_best", "support_height_difference_m")
BIRTH_INPUTS = ("best_cosine_to_any_entity", "active_entities_within_radius", "pixel_count", "depth_valid_ratio")
INPUTS = ASSOCIATION_INPUTS + BIRTH_INPUTS
#: F-R's scope and bonus; ``F-RL0`` is the gate hook with a bonus of 0.0 (the mechanism check that it changes nothing)
SCOPE = dict(bonus.ARMS["F-R"])
ARMS = {"F-RL": {"bonus": SCOPE["bonus"], "min_distance_m": SCOPE["min_distance_m"]},
        "F-RL0": {"bonus": 0.0, "min_distance_m": SCOPE["min_distance_m"]}}
RECORD = "rows"  # the hook without a gate: records the scope rows of a frozen replay and changes nothing
FIT = {"C": 1.0, "class_weight": "balanced", "folds": 5, "seed": 20261205, "keep_positive_share": 0.5,
       "newton_steps_max": 100, "newton_tolerance": 1e-10}
CHECKS = {"positive_rows_at_least": 100, "positive_objects_at_least": 20, "auc_at_least": 0.80,
          "precision_over_base_rate_at_least": 3.0}
POSITIVE = "same_object"


class P2FrlGateError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2FrlGateError(code)


# --------------------------------------------------------------------------
# rows
# --------------------------------------------------------------------------

def scope_rows(stage_a: Mapping[str, Any], *, min_distance_m: float) -> list[dict[str, Any]]:
    """F-R's raised rows of one frame, each with its 18 inputs."""

    _require(tuple(stage_a["association_feature_order"]) == ASSOCIATION_INPUTS, "association_feature_order_not_frozen")
    _require(tuple(stage_a["birth_feature_order"]) == BIRTH_INPUTS, "birth_feature_order_not_frozen")
    births = {str(row["fragment_id"]): row["features"] for row in stage_a["birth_rows"]}
    features = {f"{row['fragment_id']}|{row['entity_id']}": row["features"] for row in stage_a["association_rows"]}
    out = []
    for row in bonus.raised_rows(stage_a, min_distance_m=min_distance_m):
        birth = births.get(row["fragment_id"])
        _require(birth is not None and len(birth) == len(BIRTH_INPUTS), "scope_row_without_birth_features")
        x = [float(v) for v in features[row["pair"]]] + [float(v) for v in birth]
        _require(all(math.isfinite(v) for v in x), "input_not_finite")
        out.append({**row, "x": x})
    return out


class Gate:
    """The fitted gate: p(x) = sigmoid(w . (x - mean) / scale + b), raised when p(x) >= tau."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        _require(payload.get("schema_version") == SCHEMA_VERSION, "gate_schema")
        _require(tuple(payload["inputs"]) == INPUTS, "gate_inputs_not_registered")
        model = payload["model"]
        self.mean = np.asarray(model["mean"], dtype=np.float64)
        self.scale = np.asarray(model["scale"], dtype=np.float64)
        self.weights = np.asarray(model["weights"], dtype=np.float64)
        self.intercept = float(model["intercept"])
        self.tau = float(payload["tau"])
        _require(self.mean.shape == self.scale.shape == self.weights.shape == (len(INPUTS),), "gate_shape")
        _require(bool(np.all(self.scale > 0)) and 0.0 < self.tau < 1.0, "gate_values")

    def probability(self, x: Sequence[float]) -> float:
        z = float(((np.asarray(x, dtype=np.float64) - self.mean) / self.scale) @ self.weights) + self.intercept
        return float(_sigmoid(np.asarray([z]))[0])


class Hook:
    """Around the frozen ``_association_logits`` of one run: records the scope rows and, with a gate, raises some.

    ``gate`` None: record only (``RECORD``), the logits are returned unchanged.  With a gate: ``setting["bonus"]`` is
    added to the rows with p(x) >= tau (``F-RL``; ``F-RL0`` adds 0.0).
    """

    def __init__(self, setting: Mapping[str, Any], *, arm: str, gate: Gate | None) -> None:
        self.setting = bonus.checked_setting(setting)
        _require(self.setting["min_distance_m"] == SCOPE["min_distance_m"], "scope_not_registered")
        _require(gate is not None or self.setting["bonus"] == 0.0, "a_bonus_needs_a_gate")
        self.arm = str(arm)
        self.gate = gate
        self.calls = 0
        self.frames: dict[int, str] = {}
        #: tick -> pair -> the scope row with the head's logit, the mask's birth logit, p and whether it was raised
        self.rows: dict[int, dict[str, dict[str, Any]]] = {}

    def apply(self, stage_a: Mapping[str, Any], logits: Mapping[str, Mapping[str, float]]) -> dict[str, dict[str, float]]:
        _require(set(logits) == {"association_logits", "birth_logits"}, "logits_malformed")
        association, births = dict(logits["association_logits"]), dict(logits["birth_logits"])
        tick, digest = int(stage_a["tick"]), str(stage_a["frame_digest"])
        _require(self.frames.setdefault(tick, digest) == digest, f"tick_seen_with_two_frames:{tick}")
        frame = self.rows.setdefault(tick, {})
        for row in scope_rows(stage_a, min_distance_m=self.setting["min_distance_m"]):
            _require(row["pair"] in association and row["fragment_id"] in births, "scope_row_without_logit")
            row.update({"tick": tick, "frame_digest": digest, "logit": float(association[row["pair"]]),
                        "birth_logit": float(births[row["fragment_id"]]), "p": None, "raised": False})
            if self.gate is not None:
                row["p"] = self.gate.probability(row["x"])
                row["raised"] = row["p"] >= self.gate.tau
            known = frame.setdefault(row["pair"], row)
            _require(known["logit"] == row["logit"] and known["x"] == row["x"], "scope_row_differs_between_calls")
            if row["raised"]:
                association[row["pair"]] = row["logit"] + self.setting["bonus"]
        self.calls += 1
        return {"association_logits": association, "birth_logits": births}

    def wrap(self, original: Callable[..., Mapping[str, Any]]) -> Callable[..., dict[str, Any]]:
        def association_logits(arm: str, config: Mapping[str, Any], stage_a: Mapping[str, Any], scorer: Any) -> dict[str, Any]:
            _require(str(arm) == self.arm, f"hook_called_for_another_arm:{arm}")
            return self.apply(stage_a, original(arm, config, stage_a, scorer))

        return association_logits

    def table(self) -> list[dict[str, Any]]:
        """Every scope row of the run, by tick and pair (public fields only)."""

        return [self.rows[tick][pair] for tick in sorted(self.rows) for pair in sorted(self.rows[tick])]

    def summary(self, log_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """The scope rows and the binds of the run's transaction log that took a raised row (as ``p2_fr_bonus``)."""

        log = {int(record["tick"]): record for record in log_records}
        _require(len(log) == len(log_records), "log_tick_duplicate")
        _require(set(self.frames) <= set(log), "hook_saw_a_tick_outside_the_log")
        binds = []
        for tick in sorted(self.rows):
            _require(str(log[tick]["frame_digest"]) == self.frames[tick], f"log_frame_differs_from_the_hook:{tick}")
            for operation in log[tick]["operations"]:
                if str(operation["atom"]) not in bonus.BIND_ATOMS:
                    continue
                row = self.rows[tick].get(f"{operation['fragment_id']}|{operation['entity_id']}")
                if row is not None and row["raised"]:
                    binds.append({"tick": tick, "atom": str(operation["atom"]),
                                  **{k: row[k] for k in ("pair", "fragment_id", "entity_id", "distance_m", "logit",
                                                         "birth_logit", "p")}})
        rows = self.table()
        raised = [row for row in rows if row["raised"]]
        return {"schema_version": SCHEMA_VERSION, "arm": self.arm, "setting": dict(self.setting),
                "gated": self.gate is not None, "tau": None if self.gate is None else self.gate.tau,
                "calls": self.calls, "frames_seen": len(self.frames),
                "scope_rows": len(rows), "frames_with_scope_rows": sum(1 for frame in self.rows.values() if frame),
                "rows_raised": len(raised), "frames_with_raised_rows": len({row["tick"] for row in raised}),
                "min_distance_scope_m": min((row["distance_m"] for row in rows), default=None),
                "min_p_raised": min((row["p"] for row in raised), default=None),
                "max_p_not_raised": max((row["p"] for row in rows if row["p"] is not None and not row["raised"]),
                                        default=None),
                "binds_on_raised_rows": len(binds),
                "binds_below_birth": sum(1 for bind in binds if bind["logit"] < bind["birth_logit"]),
                "binds": binds}


def install(runner_module: Any, setting: Mapping[str, Any], *, arm: str, gate: Gate | None) -> Hook:
    """Replace ``runner_module._association_logits`` (the frozen ``vsmt.lean_runner``) by the hooked function."""

    _require(callable(getattr(runner_module, "_association_logits", None)), "runner_has_no_association_logits")
    hook = Hook(setting, arm=arm, gate=gate)
    runner_module._association_logits = hook.wrap(runner_module._association_logits)
    return hook


# --------------------------------------------------------------------------
# labels
# --------------------------------------------------------------------------

def labels(history: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The class of every scope row of one run (``p2_fr_report.bind_classes`` on the state before its frame).

    ``history``: the run's ``history.json.gz`` (private); ``rows``: its sealed scope rows.  Returns, in the order of
    ``rows``, ``{"tick", "pair", "class", "mask_object", "record_object", "positive"}``.
    """

    from identity_revision import p2_fr_report as fr_report

    classified = fr_report.bind_classes(history, [{k: row[k] for k in ("tick", "pair", "fragment_id", "entity_id",
                                                                         "logit", "birth_logit")} for row in rows])
    by_key = {(int(item["tick"]), str(item["pair"])): item for item in classified}
    _require(len(by_key) == len(rows), "row_duplicate")
    out = []
    for row in rows:
        item = by_key[(int(row["tick"]), str(row["pair"]))]
        out.append({"tick": int(row["tick"]), "pair": str(row["pair"]), "class": item["class"],
                    "mask_object": item["mask_object"], "record_object": item["record_object"],
                    "positive": item["class"] == POSITIVE})
    return out


# --------------------------------------------------------------------------
# fit
# --------------------------------------------------------------------------

def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1.0 + np.exp(-np.abs(z))))


def standardization(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    return mean, np.where(scale > 0, scale, 1.0)


def fit_logistic(x: np.ndarray, y: np.ndarray, *, c: float = FIT["C"]) -> dict[str, Any]:
    """Class-balanced L2 logistic regression on standardized inputs (intercept not penalized), by Newton steps."""

    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    _require(x.ndim == 2 and x.shape[0] == y.shape[0] and set(np.unique(y)) == {0.0, 1.0}, "fit_needs_both_classes")
    mean, scale = standardization(x)
    z = np.hstack([(x - mean) / scale, np.ones((x.shape[0], 1))])
    n, positives = len(y), float(y.sum())
    weight = np.where(y == 1.0, n / (2.0 * positives), n / (2.0 * (n - positives)))
    penalty = np.ones(z.shape[1]) / c
    penalty[-1] = 0.0
    beta = np.zeros(z.shape[1])
    steps = 0
    for steps in range(1, int(FIT["newton_steps_max"]) + 1):
        p = _sigmoid(z @ beta)
        gradient = z.T @ (weight * (p - y)) + penalty * beta
        hessian = (z * (weight * p * (1.0 - p))[:, None]).T @ z + np.diag(penalty)
        step = np.linalg.solve(hessian + 1e-12 * np.eye(len(beta)), gradient)
        beta -= step
        if float(np.max(np.abs(step))) < FIT["newton_tolerance"]:
            break
    return {"mean": mean.tolist(), "scale": scale.tolist(), "weights": beta[:-1].tolist(), "intercept": float(beta[-1]),
            "newton_steps": steps}


def predict(model: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    z = ((np.asarray(x, dtype=np.float64) - np.asarray(model["mean"])) / np.asarray(model["scale"])) @ np.asarray(
        model["weights"]) + float(model["intercept"])
    return _sigmoid(z)


def folds_of(houses: Sequence[str], *, folds: int = FIT["folds"], seed: int = FIT["seed"]) -> dict[str, int]:
    ordered = sorted(set(houses))
    order = np.random.default_rng(int(seed)).permutation(len(ordered))
    return {ordered[int(i)]: position % int(folds) for position, i in enumerate(order)}


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney, ties counted one half)."""

    y, p = np.asarray(y, dtype=bool), np.asarray(p, dtype=np.float64)
    _require(y.any() and (~y).any(), "auc_needs_both_classes")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    sorted_p = p[order]
    start = 0
    while start < len(p):
        end = start
        while end + 1 < len(p) and sorted_p[end + 1] == sorted_p[start]:
            end += 1
        ranks[order[start:end + 1]] = (start + end) / 2.0 + 1.0
        start = end + 1
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def tau_keeping(p_positive: np.ndarray, share: float = FIT["keep_positive_share"]) -> float:
    """The probability at which ``share`` of the positive rows are kept: the ceil(share n)-th largest."""

    ordered = np.sort(np.asarray(p_positive, dtype=np.float64))[::-1]
    _require(len(ordered) > 0, "tau_needs_positives")
    return float(ordered[max(1, math.ceil(share * len(ordered))) - 1])


def cross_fit(x: np.ndarray, y: np.ndarray, houses: Sequence[str]) -> dict[str, Any]:
    """Out-of-fold probabilities (five folds by house), AUC, tau and the precision at tau."""

    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    fold_of = folds_of(houses)
    fold = np.asarray([fold_of[h] for h in houses])
    oof = np.empty(len(y))
    for k in range(int(FIT["folds"])):
        held = fold == k
        _require(bool(held.any()), f"fold_empty:{k}")
        oof[held] = predict(fit_logistic(x[~held], y[~held]), x[held])
    positive = y == 1.0
    tau = tau_keeping(oof[positive])
    kept = oof >= tau
    base_rate = float(positive.mean())
    precision = float(positive[kept].mean())
    return {"auc": auc(positive, oof), "tau": tau, "base_rate": base_rate, "precision_at_tau": precision,
            "kept_rows": int(kept.sum()), "kept_positive_rows": int((kept & positive).sum()),
            "positive_rows": int(positive.sum()), "folds": {h: int(f) for h, f in sorted(fold_of.items())},
            "oof": oof}


def fit_gate(table: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The gate payload and the checks G1 to G3 from the labelled scope rows of the training houses.

    ``table``: one item per row, ``{"house", "x", "positive", "mask_object"}``.  G1 is evaluated first; when it fails
    nothing is fitted (``model`` and ``tau`` are None).
    """

    _require(len(table) > 0, "no_rows")
    x = np.asarray([row["x"] for row in table], dtype=np.float64)
    _require(x.shape[1] == len(INPUTS), "row_arity")
    y = np.asarray([1.0 if row["positive"] else 0.0 for row in table])
    houses = [str(row["house"]) for row in table]
    objects = sorted({(str(row["house"]), str(row["mask_object"])) for row in table if row["positive"]})
    g1 = {"passed": int(y.sum()) >= CHECKS["positive_rows_at_least"] and len(objects) >= CHECKS["positive_objects_at_least"],
          "positive_rows": int(y.sum()), "positive_objects": len(objects), "rows": len(y), "houses": len(set(houses)),
          "limits": {k: CHECKS[k] for k in ("positive_rows_at_least", "positive_objects_at_least")}}
    payload: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "inputs": list(INPUTS), "scope": dict(SCOPE),
                               "fit": dict(FIT), "model": None, "tau": None, "cross_fit": None}
    checks: dict[str, Any] = {"G1_positives": g1}
    if g1["passed"]:
        crossed = cross_fit(x, y, houses)
        oof = crossed.pop("oof")
        model = fit_logistic(x, y)
        in_sample = predict(model, x)
        payload.update({"model": model, "tau": crossed["tau"], "cross_fit": crossed,
                        "in_sample": {"auc": auc(y == 1.0, in_sample),
                                      "kept_rows": int((in_sample >= crossed["tau"]).sum()),
                                      "kept_positive_rows": int(((in_sample >= crossed["tau"]) & (y == 1.0)).sum())},
                        "oof_summary": {"positive_mean": float(oof[y == 1.0].mean()),
                                        "negative_mean": float(oof[y == 0.0].mean())}})
        checks["G2_separation"] = {"passed": crossed["auc"] >= CHECKS["auc_at_least"], "auc": crossed["auc"],
                                   "limit": CHECKS["auc_at_least"]}
        ratio = crossed["precision_at_tau"] / crossed["base_rate"]
        checks["G3_selectivity"] = {"passed": ratio >= CHECKS["precision_over_base_rate_at_least"],
                                    "precision_at_tau": crossed["precision_at_tau"], "base_rate": crossed["base_rate"],
                                    "ratio": ratio, "limit": CHECKS["precision_over_base_rate_at_least"]}
    else:
        checks["G2_separation"] = {"passed": False, "not_evaluated": "G1 failed"}
        checks["G3_selectivity"] = {"passed": False, "not_evaluated": "G1 failed"}
    payload["checks"] = checks
    payload["passed"] = all(item["passed"] for item in checks.values())
    return payload


__all__ = ["ARMS", "ASSOCIATION_INPUTS", "BIRTH_INPUTS", "CHECKS", "FIT", "Gate", "Hook", "INPUTS", "P2FrlGateError",
           "POSITIVE", "RECORD", "SCHEMA_VERSION", "SCOPE", "auc", "cross_fit", "fit_gate", "fit_logistic", "folds_of",
           "install", "labels", "predict", "scope_rows", "standardization", "tau_keeping"]
