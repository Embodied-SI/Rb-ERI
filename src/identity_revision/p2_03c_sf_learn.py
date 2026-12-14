"""P2-S3 SF-L: offline learnability of same-frame MERGE on SAM 2.1 (rules only; no job, no file).

Registered in docs/DECISIONS.md, "Proposal: SF-L, offline learnability of same-frame MERGE on SAM 2.1", approved by
the user on 2026-12-15 with Q1 (precision >= 0.5 and reach >= 0.30), Q2 (the ``together`` rows) and Q3 (offline
first).  Planned: reviewed by the user before any run (D-059).  The entry ``ops/p2/p2_03c_sf_learn.py`` builds the
tables and trains the heads; this module holds the columns, the split, the threshold rule, the measures and the line.

Rows.  The first-pass MERGE rows of the stored ``together`` jobs of the 58-house trial (SAM 2.1, P2-dev, seed 7),
each with the teacher's label (``labels.json.gz``).  Second-pass rows carry no label there and are counted, not used.

Columns.  ``ROW_COLUMNS``: the 24 stored MERGE features less the two symptom flags (22).  ``PAIR_COLUMNS``: the 14
same-frame columns of ``ops/p2/p2_03c_s3_same_frame.py`` (``d77c8e9``) computed at the row's tick from the replayed
ledger, and two flags: ``pair_no_common_frame`` (the records share no frame in the ledger: the ten frame columns are
0, the cosine of the means and the fragment counts are kept) and ``pair_unavailable`` (a record of the row is not a
live ledger record at the tick: every pair column is 0).

Heads (``HEADS``).  ``sf``, the line's head: the MERGE head recipe of head set CR (``p2_03c_heads.train_tables``,
configuration U, seed 7, seed name of the CR MERGE head) on ``ROW_COLUMNS`` + ``PAIR_COLUMNS``.  ``stored``: the same
recipe on ``ROW_COLUMNS`` alone.  ``probe``: the two-layer probe of ``d77c8e9`` (``fit_scores``, 32 hidden, 30 epochs)
on ``PAIR_COLUMNS``.  Only ``sf`` is read by the line.

Split.  Houses in sorted episode order; even positions form half 0, odd ones half 1.  For each held-out half H the
other half T is cut again by position within T: even positions fit the weights, odd ones (``T_sel``) select the
epoch (the recipe's selection loss) and the threshold.  Implementer's reading of "the threshold is chosen on the
training half only": on ``T_sel``, whose rows the weights did not fit.

Threshold (``lowest_threshold``).  The lowest score s such that the rows of ``T_sel`` with score >= s have precision
>= 0.5; applied unchanged to H (rows with score >= s are accepted).

Measures, pooled over both held-out halves.  Precision: positive accepted rows / accepted rows.  Reach: distinct
teacher-positive record pairs accepted at a positive row at least once / distinct teacher-positive record pairs.

Line (``line``).  ``learnable`` if precision >= 0.5 and reach >= 0.30; otherwise ``not learnable``.  The outcome is
called only when every house's table passed its count check against the trial (``tables_check``).

Example::

  >>> lowest_threshold(np.array([0.9, 0.8, 0.7, 0.6]), np.array([True, False, True, False]), 0.5)
  0.6
"""

from __future__ import annotations

from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from identity_revision import p2_03b_candidates as cands

SCHEMA_VERSION = "p2-03c-sf-learn-v1"
FRONT_END = "sam2"
SEED = 7
RULE = "together"
HOUSES = 58
PRECISION_MIN = 0.5
REACH_MIN = 0.30
#: The trial's sums over 58 houses (docs/DECISIONS.md, the 58-house ceiling): first-pass MERGE rows and positives.
TRIAL_ROWS, TRIAL_POSITIVES = 10_375_498, 17_994
#: A survivor that takes at least this many executed MERGEs in the ceiling run (the trial's ``MANY_MERGES``).
MANY_MERGES = 10
DROPPED = ("sym_never_together", "sym_reborn")
ROW_COLUMNS = tuple(name for name in cands.MERGE_FEATURES if name not in DROPPED)
#: ``p2_03c_s3_same_frame.COLUMNS`` and ``LOGGED`` restated (a test checks them against the script).
SAME_FRAME_COLUMNS = ("common_frames", "common_share", "share_nested", "share_overlapping", "share_touching",
                      "share_apart", "centroid_distance_m", "box_gap_m", "pixel_ratio", "offset_spread_m",
                      "frame_cosine", "mean_cosine", "fragments_smaller", "fragments_larger")
SAME_FRAME_LOGGED = ("common_frames", "centroid_distance_m", "box_gap_m", "offset_spread_m", "fragments_smaller",
                     "fragments_larger")
#: Kept when the records share no frame (the rest of the same-frame columns are 0 then).
RECORD_LEVEL = ("mean_cosine", "fragments_smaller", "fragments_larger")
FLAGS = ("pair_no_common_frame", "pair_unavailable")
PAIR_COLUMNS = (*SAME_FRAME_COLUMNS, *FLAGS)
HEADS = {"sf": ("row", "pair"), "stored": ("row",), "probe": ("pair",)}
LINE_HEAD = "sf"
CONFIGURATION = "U"
PROBE = {"hidden": 32, "epochs": 30}
#: Symptom codes of a row: the ``together`` symptom alone, registered symptoms alone, or both.
SYMPTOM_CODES = ("together", "registered", "both")
SCOPES = ("oo", "mo", "mm", "ox", "mx", "xx")
CURVE_POINTS = 200


class P2SameFrameLearnError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2SameFrameLearnError(code)


def protocol_constants() -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "front_end": FRONT_END, "seed": SEED, "rule": RULE, "houses": HOUSES,
            "precision_min": PRECISION_MIN, "reach_min": REACH_MIN,
            "trial": {"rows": TRIAL_ROWS, "positives": TRIAL_POSITIVES, "many_merges": MANY_MERGES},
            "row_columns": list(ROW_COLUMNS), "pair_columns": list(PAIR_COLUMNS),
            "heads": {name: list(parts) for name, parts in HEADS.items()}, "line_head": LINE_HEAD,
            "configuration": CONFIGURATION, "probe": dict(PROBE)}


# --------------------------------------------------------------------------
# reading a JSON list one element at a time
# --------------------------------------------------------------------------

def iter_json_list(handle: Any, *, chunk: int = 1 << 24) -> Iterator[Any]:
    """The elements (objects or lists) of the JSON list in the text stream ``handle``, one at a time.

    Only one element and one chunk are held at once, so a list of a few GiB of text is read in the memory of its
    largest element.  An element is decoded only when the buffer holds all of it (an object or a list is complete
    only at its closing bracket, so a truncated buffer never decodes).  Note: a decode attempt on a partial element
    is repeated after each new chunk, so an element of k chunks costs about k decodes.
    """

    import json

    decoder = json.JSONDecoder()
    buffer, position, started, ended = "", 0, False, False

    def more() -> bool:
        nonlocal buffer, position
        text = handle.read(chunk)
        if not text:
            return False
        buffer, position = buffer[position:] + text, 0
        return True

    while True:
        while True:
            while position < len(buffer) and buffer[position] in " \t\r\n":
                position += 1
            if position < len(buffer):
                break
            if not more():
                _require(ended, "json_list_truncated")
                return
        if not started:
            _require(buffer[position] == "[", "json_not_a_list")
            started, position = True, position + 1
            continue
        if buffer[position] == "]":
            ended = True
            position += 1
            continue
        _require(not ended, "json_text_after_the_list")
        if buffer[position] == ",":
            position += 1
            continue
        _require(buffer[position] in "{[", "json_list_element_not_an_object")
        while True:
            try:
                value, stop = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError:
                _require(more(), "json_list_truncated")
                continue
            break
        position = stop
        yield value


# --------------------------------------------------------------------------
# one row
# --------------------------------------------------------------------------

def symptom_code(symptoms: Sequence[str]) -> int:
    together = RULE in symptoms
    registered = any(name != RULE for name in symptoms)
    _require(together or registered, "merge_row_without_a_symptom")
    return SYMPTOM_CODES.index("both" if together and registered else "together" if together else "registered")


def offered_near(symptoms: Sequence[str], centroid_distance_m: float) -> bool:
    """Whether the ``together_near`` rule would offer the row at this tick (derived from the row; the trajectory of
    that rule differs): a registered symptom, or ``together`` within ``MERGE_CENTROID_MAX_M``."""

    return any(name != RULE for name in symptoms) or float(centroid_distance_m) <= cands.MERGE_CENTROID_MAX_M


def row_values(row: Mapping[str, Any]) -> list[float]:
    features = row["features"]
    values = [features.get(name) for name in ROW_COLUMNS]
    _require(all(value is not None for value in values), f"feature_missing:{row['candidate_id']}")
    return [float(value) for value in values]


def pair_values(same_frame: Sequence[float] | None, *, common: bool, record_level: Sequence[float] | None) -> list[float]:
    """The 16 pair columns: ``same_frame`` (14) when the records share a frame; else the record-level columns only
    (``RECORD_LEVEL``, in that order) with flag ``pair_no_common_frame``; all 0 with ``pair_unavailable`` when
    ``record_level`` is None."""

    if record_level is None:
        return [0.0] * len(SAME_FRAME_COLUMNS) + [0.0, 1.0]
    if common:
        _require(same_frame is not None and len(same_frame) == len(SAME_FRAME_COLUMNS), "same_frame_columns_differ")
        return [float(value) for value in same_frame] + [0.0, 0.0]
    out = [0.0] * len(SAME_FRAME_COLUMNS)
    for name, value in zip(RECORD_LEVEL, record_level):
        out[SAME_FRAME_COLUMNS.index(name)] = float(value)
    return out + [1.0, 0.0]


def head_fields(head: str) -> tuple[str, ...]:
    """Field names of a head's table; pair columns carry the prefix ``pair:`` (one row column has the same name,
    and the pair columns enter the recipe already transformed and standardised, so their encoding is identity)."""

    _require(head in HEADS, f"head_unknown:{head}")
    parts = {"row": ROW_COLUMNS, "pair": tuple(f"pair:{name}" for name in PAIR_COLUMNS)}
    return tuple(name for part in HEADS[head] for name in parts[part])


def pair_transform(x: np.ndarray) -> np.ndarray:
    """``log1p`` of the logged same-frame columns (the transform of ``d77c8e9``); the flags pass."""

    out = np.array(x, dtype=np.float64, copy=True).reshape(-1, len(PAIR_COLUMNS))
    for name in SAME_FRAME_LOGGED:
        index = PAIR_COLUMNS.index(name)
        out[:, index] = np.log1p(np.clip(out[:, index], 0.0, None))
    return out


def standardiser(x: np.ndarray) -> dict[str, list[float]]:
    x = np.asarray(x, dtype=np.float64)
    spread = x.std(axis=0)
    return {"mean": x.mean(axis=0).tolist(), "std": np.where(spread >= 1e-8, spread, 1.0).tolist()}


def standardise(x: np.ndarray, statistics: Mapping[str, Sequence[float]]) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) - np.asarray(statistics["mean"])) / np.asarray(statistics["std"])


# --------------------------------------------------------------------------
# split, threshold, measures, line
# --------------------------------------------------------------------------

def halves(episodes: Sequence[str]) -> dict[str, Any]:
    """Half 0 (even positions) and half 1 (odd) of the sorted episodes; for each held-out half the fitting and
    selection houses of the other half (even and odd positions within it)."""

    ordered = sorted(episodes)
    _require(list(episodes) == ordered and len(set(ordered)) == len(ordered), "episodes_not_sorted_or_repeated")
    half = [ordered[0::2], ordered[1::2]]
    out = {}
    for held in (0, 1):
        training = half[1 - held]
        out[str(held)] = {"held": half[held], "fit": training[0::2], "select": training[1::2]}
    return out


def lowest_threshold(scores: np.ndarray, y: np.ndarray, precision_min: float = PRECISION_MIN) -> float | None:
    """The lowest score s with precision(score >= s) >= ``precision_min``; None if no score reaches it."""

    scores, y = np.asarray(scores, dtype=np.float64), np.asarray(y, dtype=bool)
    if scores.size == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    ranked, hits = scores[order], np.cumsum(y[order])
    last = np.r_[np.flatnonzero(ranked[1:] != ranked[:-1]), len(ranked) - 1]
    precision = hits[last] / (last + 1)
    passing = np.flatnonzero(precision >= precision_min)
    return float(ranked[last[passing[-1]]]) if passing.size else None


def accepted_mask(scores: np.ndarray, threshold: float | None) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    return np.zeros(scores.shape, dtype=bool) if threshold is None else scores >= threshold


def reach(accepted: np.ndarray, y: np.ndarray, pair: np.ndarray) -> dict[str, Any]:
    positive_pairs = np.unique(pair[y])
    taken = np.unique(pair[accepted & y])
    return {"pairs": int(positive_pairs.size), "accepted_pairs": int(taken.size),
            "reach": float(taken.size / positive_pairs.size) if positive_pairs.size else None}


def operating_point(accepted: np.ndarray, y: np.ndarray, pair: np.ndarray, scope: np.ndarray) -> dict[str, Any]:
    n = int(accepted.sum())
    out = {"accepted": n, "positive": int((accepted & y).sum()),
           "precision": float((accepted & y).sum() / n) if n else None, **reach(accepted, y, pair)}
    xx = accepted & (scope == SCOPES.index("xx"))
    out["precision_among_xx"] = float(y[xx].mean()) if xx.any() else None
    out["accepted_negative_by_scope"] = {name: int((accepted & ~y & (scope == index)).sum())
                                         for index, name in enumerate(SCOPES)}
    out["accepted_negative_scope_unknown"] = int((accepted & ~y & (scope < 0)).sum())
    return out


def line(precision: float | None, reach_value: float | None) -> str:
    met = precision is not None and reach_value is not None and precision >= PRECISION_MIN and reach_value >= REACH_MIN
    return "learnable" if met else "not learnable"


def auc(scores: np.ndarray, y: np.ndarray) -> float | None:
    """Area under the ROC curve with ties at the mean rank (``d77c8e9``)."""

    scores, y = np.asarray(scores, dtype=np.float64), np.asarray(y, dtype=bool)
    positives = int(y.sum())
    if positives == 0 or positives == len(y):
        return None
    order = np.argsort(scores, kind="mergesort")
    ranked = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    starts = np.flatnonzero(np.r_[True, ranked[1:] != ranked[:-1]])
    ends = np.r_[starts[1:], len(scores)]
    for start, end in zip(starts, ends):
        ranks[order[start:end]] = (start + end + 1) / 2.0
    return float((ranks[y].sum() - positives * (positives + 1) / 2.0) / (positives * (len(y) - positives)))


def average_precision(scores: np.ndarray, y: np.ndarray) -> float | None:
    scores, y = np.asarray(scores, dtype=np.float64), np.asarray(y, dtype=bool)
    if not y.any():
        return None
    order = np.argsort(-scores, kind="mergesort")
    ranked, hits = scores[order], np.cumsum(y[order])
    last = np.r_[np.flatnonzero(ranked[1:] != ranked[:-1]), len(ranked) - 1]
    precision, recall = hits[last] / (last + 1), hits[last] / int(y.sum())
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def curve(scores: np.ndarray, y: np.ndarray, pair: np.ndarray, *, points: int = CURVE_POINTS) -> dict[str, Any]:
    """Precision (rows) against reach (pairs) over the thresholds of the pooled scores, at about ``points`` reach
    values; and the point of the largest reach at precision >= 0.5 chosen on these held-out scores (named so)."""

    scores, y = np.asarray(scores, dtype=np.float64), np.asarray(y, dtype=bool)
    order = np.argsort(-scores, kind="mergesort")
    ranked, hits = scores[order], np.cumsum(y[order])
    first = np.zeros(len(order), dtype=bool)
    positive_rank = np.flatnonzero(y[order])
    _, first_of_pair = np.unique(pair[order][positive_rank], return_index=True)
    first[positive_rank[first_of_pair]] = True
    pairs = max(int(first.sum()), 1)
    last = np.r_[np.flatnonzero(ranked[1:] != ranked[:-1]), len(ranked) - 1] if len(ranked) else np.zeros(0, int)
    precision, reached = hits[last] / (last + 1), np.cumsum(first)[last] / pairs
    out: dict[str, Any] = {"pairs": int(first.sum())}
    if not len(last):
        return {**out, "points": [], "held_out_chosen_at_precision": None}
    grid = np.unique(np.searchsorted(reached, np.linspace(0.0, reached[-1], points), side="left").clip(0, len(last) - 1))
    out["points"] = [{"threshold": float(ranked[last[i]]), "precision": float(precision[i]), "reach": float(reached[i])}
                     for i in grid]
    passing = np.flatnonzero(precision >= PRECISION_MIN)
    out["held_out_chosen_at_precision"] = (
        {"threshold": float(ranked[last[passing[-1]]]), "precision": float(precision[passing[-1]]),
         "reach": float(reached[passing[-1]]), "note": "threshold chosen on the held-out scores themselves"}
        if passing.size else None)
    return out


def tables_check(houses: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Every house's labelled first-pass MERGE rows and positives equal the trial's counts, and the sums equal the
    recorded totals."""

    equal = [h["episode_id"] for h in houses if h["rows"] == h["trial_rows"] and h["positives"] == h["trial_positives"]]
    out = {"houses": len(houses), "houses_equal": len(equal), "rows": sum(h["rows"] for h in houses),
           "positives": sum(h["positives"] for h in houses), "trial_rows": TRIAL_ROWS, "trial_positives": TRIAL_POSITIVES}
    out["passed"] = (len(houses) == HOUSES and len(equal) == HOUSES and out["rows"] == TRIAL_ROWS
                     and out["positives"] == TRIAL_POSITIVES)
    return out


def evaluate(scores: np.ndarray, thresholds: Mapping[str, float | None], data: Mapping[str, np.ndarray],
             half_of_row: np.ndarray, episodes: Sequence[str]) -> dict[str, Any]:
    """The reading of one head: held-out scores ``scores`` (every row is held out once), the threshold each held-out
    half takes from its training half, and the row arrays ``data`` (``y``, ``pair``, ``scope``, ``symptom``,
    ``near``, ``many``, ``house``)."""

    y, pair, scope = data["y"], data["pair"], data["scope"]
    accepted = np.zeros(len(y), dtype=bool)
    for held, threshold in thresholds.items():
        rows = half_of_row == int(held)
        accepted[rows] = accepted_mask(scores[rows], threshold)
    out: dict[str, Any] = {"thresholds": dict(thresholds), "auc": auc(scores, y), "average_precision": average_precision(scores, y),
                           "operating_point": operating_point(accepted, y, pair, scope)}
    point = out["operating_point"]
    out["line"] = line(point["precision"], point["reach"])
    out["by_half"] = {held: operating_point(accepted & (half_of_row == int(held)), y & (half_of_row == int(held)),
                                            pair, scope) for held in thresholds}
    out["by_symptom"] = {name: operating_point(accepted & (data["symptom"] == code), y & (data["symptom"] == code), pair, scope)
                         for code, name in enumerate(SYMPTOM_CODES)}
    out["offered_near"] = operating_point(accepted & data["near"], y & data["near"], pair, scope)
    out["survivor_with_many_merges"] = {"pairs_with": reach(accepted & data["many"], y & data["many"], pair),
                                        "pairs_without": reach(accepted & ~data["many"], y & ~data["many"], pair)}
    out["per_house"] = {episode: {k: v for k, v in operating_point(accepted & (data["house"] == index),
                                                                   y & (data["house"] == index), pair, scope).items()
                                  if k in ("accepted", "positive", "precision", "pairs", "accepted_pairs", "reach")}
                        for index, episode in enumerate(episodes)}
    out["curve"] = curve(scores, y, pair)
    return out


def outcome(check: Mapping[str, Any], reading_of_line_head: Mapping[str, Any] | None) -> str | None:
    if not check.get("passed") or reading_of_line_head is None:
        return None
    return reading_of_line_head["line"]
