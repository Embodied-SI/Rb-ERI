"""F-R (far-retracted acceptance): a bonus on the frozen association logit of far retracted records.

Registered as a diagnostic closed loop in ``docs/reviews/2026-12-19_p2_sam2_fr_registration.md`` (user ruling of
2026-12-19, "批准 A 登记").  The memory, its heads, recall, the solve, the existence step and the executor are the
frozen ``dea8c20`` code.  The one change: for an association row whose record is retracted
(``state_is_retracted`` = 1) and whose centroid is farther than ``min_distance_m`` from the mask
(``centroid_distance_m``), ``bonus`` is added to the logit the frozen head gave it.  No other row, no birth logit and
no feature changes.  The bonus is a hand-set value read on the development houses; the arm tests whether the
open-loop count of the far-retracted acceptance holds in a closed loop and is not a learned cost.

Arms (``ARMS``): ``F-R`` (bonus 2.0 beyond 3.0 m, the reach of the local recall) and ``F-R0`` (bonus 0.0, the
mechanism check that the hook alone changes nothing).

Example.  A frame with two candidate rows for mask ``fragment:0003``::

    stage_a = {"tick": 1044, "frame_digest": "ab12...",
               "association_feature_order": [..., "centroid_distance_m", ..., "state_is_retracted", ...],
               "association_rows": [{"fragment_id": "fragment:0003", "entity_id": "entity:1", "features": [...]},   # retracted, 7.2 m
                                    {"fragment_id": "fragment:0003", "entity_id": "entity:2", "features": [...]}]}  # active, 0.4 m
    logits  = {"association_logits": {"fragment:0003|entity:1": -1.41, "fragment:0003|entity:2": -2.80},
               "birth_logits": {"fragment:0003": -0.24}}
    with_bonus(stage_a, logits, bonus=2.0, min_distance_m=3.0)
    -> ({"association_logits": {"fragment:0003|entity:1": 0.59, "fragment:0003|entity:2": -2.80},
         "birth_logits": {"fragment:0003": -0.24}},
        [{"pair": "fragment:0003|entity:1", "fragment_id": "fragment:0003", "entity_id": "entity:1",
          "distance_m": 7.2, "logit": -1.41, "birth_logit": -0.24}])

``Hook`` wraps the frozen ``lean_runner._association_logits`` for one run and keeps the raised rows per tick;
``Hook.summary`` reads the run's transaction log for the binds that took a raised row.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

SCHEMA_VERSION = "p2-fr-bonus-v1"
STATE_FEATURE = "state_is_retracted"
DISTANCE_FEATURE = "centroid_distance_m"
#: arm -> the registered setting; 3.0 m is the frozen local recall radius (``lean_assignment.RECALL_LOCAL_RADIUS_M``)
ARMS = {"F-R": {"bonus": 2.0, "min_distance_m": 3.0}, "F-R0": {"bonus": 0.0, "min_distance_m": 3.0}}
#: atoms of the frozen transaction log that give a mask to an existing record
BIND_ATOMS = ("BIND", "REACTIVATE")


class P2FrBonusError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2FrBonusError(code)


def checked_setting(setting: Mapping[str, Any]) -> dict[str, float]:
    """``{"bonus", "min_distance_m"}`` as finite, non-negative floats."""

    _require({"bonus", "min_distance_m"} <= set(setting), "setting_fields_missing")
    out = {name: float(setting[name]) for name in ("bonus", "min_distance_m")}
    _require(all(math.isfinite(v) and v >= 0.0 for v in out.values()), "setting_not_finite_non_negative")
    return out


def raised_rows(stage_a: Mapping[str, Any], *, min_distance_m: float) -> list[dict[str, Any]]:
    """The association rows the bonus applies to: record retracted and farther than ``min_distance_m``."""

    order = list(stage_a["association_feature_order"])
    _require(STATE_FEATURE in order and DISTANCE_FEATURE in order, "feature_order_lacks_state_or_distance")
    state_at, distance_at = order.index(STATE_FEATURE), order.index(DISTANCE_FEATURE)
    out = []
    for row in stage_a["association_rows"]:
        features = row["features"]
        _require(len(features) == len(order), "feature_arity")
        state, distance = float(features[state_at]), float(features[distance_at])
        _require(state in (0.0, 1.0), "state_flag_not_binary")
        if state == 1.0 and distance > min_distance_m:
            out.append({"pair": f"{row['fragment_id']}|{row['entity_id']}", "fragment_id": str(row["fragment_id"]),
                        "entity_id": str(row["entity_id"]), "distance_m": distance})
    return out


def with_bonus(stage_a: Mapping[str, Any], logits: Mapping[str, Mapping[str, float]], *, bonus: float,
               min_distance_m: float) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]]]:
    """The logits with ``bonus`` added on the raised rows, and those rows with the logit the head gave them.

    Every other value is passed through as the frozen function returned it.
    """

    _require(set(logits) == {"association_logits", "birth_logits"}, "logits_malformed")
    association = dict(logits["association_logits"])
    births = dict(logits["birth_logits"])
    rows = raised_rows(stage_a, min_distance_m=min_distance_m)
    for row in rows:
        _require(row["pair"] in association and row["fragment_id"] in births, "raised_row_without_logit")
        row["logit"] = float(association[row["pair"]])
        row["birth_logit"] = float(births[row["fragment_id"]])
        association[row["pair"]] = row["logit"] + bonus
    return {"association_logits": association, "birth_logits": births}, rows


class Hook:
    """The bonus around the frozen ``_association_logits`` of one run."""

    def __init__(self, setting: Mapping[str, Any], *, arm: str) -> None:
        self.setting = checked_setting(setting)
        self.arm = str(arm)
        self.calls = 0
        #: tick -> the frame digest the hook saw (the node audit asks for a frame's logits more than once)
        self.frames: dict[int, str] = {}
        #: tick -> pair -> the raised row
        self.raised: dict[int, dict[str, dict[str, Any]]] = {}

    def wrap(self, original: Callable[..., Mapping[str, Any]]) -> Callable[..., dict[str, Any]]:
        def association_logits(arm: str, config: Mapping[str, Any], stage_a: Mapping[str, Any], scorer: Any) -> dict[str, Any]:
            _require(str(arm) == self.arm, f"hook_called_for_another_arm:{arm}")
            logits, rows = with_bonus(stage_a, original(arm, config, stage_a, scorer), **self.setting)
            self.calls += 1
            tick, digest = int(stage_a["tick"]), str(stage_a["frame_digest"])
            _require(self.frames.setdefault(tick, digest) == digest, f"tick_seen_with_two_frames:{tick}")
            frame = self.raised.setdefault(tick, {})
            for row in rows:
                known = frame.setdefault(row["pair"], row)
                _require(known["logit"] == row["logit"], "raised_row_logit_differs_between_calls")
            return logits

        return association_logits

    def summary(self, log_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """The raised rows of the run and the binds of its transaction log that took one.

        ``binds``: one per committed BIND or REACTIVATE on a raised row, with the logit the head gave the row and the
        mask's birth logit; ``binds_below_birth`` counts those whose unraised logit was below the birth logit, so
        without the bonus the mask would at best have opened a new record.
        """

        log = {int(record["tick"]): record for record in log_records}
        _require(len(log) == len(log_records), "log_tick_duplicate")
        _require(set(self.frames) <= set(log), "hook_saw_a_tick_outside_the_log")
        binds = []
        for tick in sorted(self.raised):
            record = log[tick]
            _require(str(record["frame_digest"]) == self.frames[tick], f"log_frame_differs_from_the_hook:{tick}")
            for operation in record["operations"]:
                if str(operation["atom"]) not in BIND_ATOMS:
                    continue
                row = self.raised[tick].get(f"{operation['fragment_id']}|{operation['entity_id']}")
                if row is not None:
                    binds.append({"tick": tick, "atom": str(operation["atom"]), **row})
        rows = [row for frame in self.raised.values() for row in frame.values()]
        return {"schema_version": SCHEMA_VERSION, "arm": self.arm, "setting": dict(self.setting), "calls": self.calls,
                "frames_seen": len(self.frames),
                "frames_with_raised_rows": sum(1 for frame in self.raised.values() if frame),
                "rows_raised": len(rows),
                "min_distance_raised_m": min((row["distance_m"] for row in rows), default=None),
                "binds_on_raised_rows": len(binds),
                "binds_below_birth": sum(1 for bind in binds if bind["logit"] < bind["birth_logit"]),
                "binds_by_atom": {atom: sum(1 for bind in binds if bind["atom"] == atom)
                                  for atom in sorted({bind["atom"] for bind in binds})},
                "binds": binds}


def install(runner_module: Any, setting: Mapping[str, Any], *, arm: str) -> Hook:
    """Replace ``runner_module._association_logits`` (the frozen ``vsmt.lean_runner``) by the hooked function."""

    _require(callable(getattr(runner_module, "_association_logits", None)), "runner_has_no_association_logits")
    hook = Hook(setting, arm=arm)
    runner_module._association_logits = hook.wrap(runner_module._association_logits)
    return hook


__all__ = ["ARMS", "BIND_ATOMS", "DISTANCE_FEATURE", "Hook", "P2FrBonusError", "SCHEMA_VERSION", "STATE_FEATURE",
           "checked_setting", "install", "raised_rows", "with_bonus"]
