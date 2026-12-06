"""P2-02h (ruling of 2026-12-07): cross-move re-identification by view gallery and crop descriptor, on P2-dev.

DECISIONS, section "P2-02h", items 3 to 8.  Pure functions: no file is read and no model is loaded here.
``ops/p2/p2_02h.py`` reads the released P2-02 histories and the sealed caches, runs the crop passes and calls these
functions.

Views.  One row per labelled cached fragment of the instance front end::

    {"key": "<frame digest>|fragment:0007", "tick": 412, "label": "Bowl|surface|6|38", "pixels": 611, "slot": 7,
     "mask_sha256": "...", "window": {"top": 40, "left": 91, "side": 36, "longer_side": 12}}

``tick`` is the memory tick (frame index + 1); ``label`` is the P2-02 job's private label; ``slot`` the fragment's
position in the cached frame (and in its mask file); ``window`` the P2-01 crop window of the mask.

Event rows (``score_event``).  For one 102-0 event (moved label X, reappearance tick t) and each of the six cells
(descriptor FP or CP, rule R0, R1 or R2): X's score at offsets k = 0 to 10, and per competitor class the largest score
of an eligible competitor at each k (None when the class has no eligible competitor)::

    {"episode_id": "procthor10k-0.1.2-train-00086", "object": "Laptop|surface|7|46", "tick": 494, "type": "Laptop",
     "largest_pre_move_px": 1460, "stratum": "from_392", "query_views": [1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5],
     "competitors": {"same_type": 0, "other_type": 58, "structural": 17},
     "cells": {"FP-R0": {"x": [0.462, ...], "max": {"same_type": [None, ...], "other_type": [0.51, ...],
                                                     "structural": [0.18, ...]},
                         "top": "Book|surface|7|35"}, ...}}

Readings and the registered rule (items 6 and 7) are computed from these rows alone.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from identity_revision import p2_01_core as core

SCHEMA_VERSION = "p2-02h-gallery-v1"

#: Item 3.  Query offsets k = 0..10: the HC@10 horizon (``p2_02_errors.HC_DELAY_FRAMES``).
QUERY_OFFSETS = 10
#: Item 3.  Gallery: at most 8 views, at least 10 ticks apart (the P2-01 frame cap and gap).
GALLERY_CAP = core.FRAMES_PER_ANCHOR_CAP
GALLERY_MIN_GAP = core.MINIMUM_FRAME_GAP
#: Item 4 and 5.
DESCRIPTORS = ("FP", "CP")
RULES = ("R0", "R1", "R2")
CELLS = tuple(f"{descriptor}-{rule}" for descriptor in DESCRIPTORS for rule in RULES)
#: Item 3.  Competitor classes; the rule constrains the cross-type ones only (item 6).
CLASSES = ("same_type", "other_type", "structural")
CROSS_CLASSES = ("other_type", "structural")
#: Item 6.
TAU_GRID = tuple(round(0.40 + 0.05 * step, 2) for step in range(11))
STRATUM_SPLIT_PX = 392
STRATA = ("below_392", "from_392")
#: Item 7.  The frozen MERGE gate (``p2_02_oracle.OG_SYMPTOMS["merge_cosine_min"]``).
BASELINE_CELL = "FP-R0"
BASELINE_TAU = 0.60
MINIMUM_GAIN = 0.10
#: Scores are stored and compared at this precision.
SCORE_DECIMALS = 6


class P2GalleryError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2GalleryError(code)


def protocol_constants() -> dict[str, Any]:
    """The registered constants, as ``configs/p2/p2_02h_protocol.json`` must state them."""

    return {
        "schema_version": SCHEMA_VERSION, "query_offsets": QUERY_OFFSETS, "gallery_cap": GALLERY_CAP,
        "gallery_min_gap": GALLERY_MIN_GAP, "descriptors": list(DESCRIPTORS), "rules": list(RULES),
        "classes": list(CLASSES), "cross_classes": list(CROSS_CLASSES), "tau_grid": list(TAU_GRID),
        "stratum_split_px": STRATUM_SPLIT_PX, "baseline": {"cell": BASELINE_CELL, "tau": BASELINE_TAU},
        "minimum_gain": MINIMUM_GAIN, "score_decimals": SCORE_DECIMALS,
        "bootstrap": {"iterations": core.BOOTSTRAP_ITERATIONS, "seed": core.BOOTSTRAP_SEED,
                      "confidence_one_sided": core.CONFIDENCE_ONE_SIDED},
    }


def validate_protocol(protocol: Mapping[str, Any]) -> None:
    """Refuse a protocol file whose registered constants differ from this module's."""

    expected = protocol_constants()
    found = {name: protocol.get(name) for name in expected}
    if isinstance(found.get("bootstrap"), Mapping):
        found["bootstrap"] = {name: found["bootstrap"].get(name) for name in expected["bootstrap"]}
    differing = sorted(name for name in expected if found[name] != expected[name])
    _require(not differing, "protocol_differs:" + ",".join(differing))


# --------------------------------------------------------------------------
# labels and views
# --------------------------------------------------------------------------

def label_type(label: str) -> str:
    """``label_type("Bowl|surface|6|38") == "Bowl"``."""

    return str(label).split("|", 1)[0]


def competitor_class(label: str, moved: str) -> str:
    """Item 3: structural (wall, room or floor, door, window, ceiling), else same type as the moved object, else other."""

    if not core.in_scope_object(str(label)):
        return "structural"
    return "same_type" if label_type(label) == label_type(moved) else "other_type"


def frame_views(tick: int, frame_digest: str, fragments: Sequence[Mapping[str, Any]], masks: Any,
                mask_sha256s: Sequence[str], labels: Mapping[str, str | None]) -> tuple[list[dict[str, Any]], int]:
    """View rows of one cached frame and the number of fragments without a label.

    ``fragments`` is the cached frame's fragment list, ``masks``/``mask_sha256s`` its mask file (cache fragment
    order); ``labels`` the P2-02 job's ``labels``.  Each mask must carry the fragment's digest and pixel count.
    """

    stack = np.asarray(masks, dtype=bool)
    _require(stack.shape[0] == len(fragments) == len(mask_sha256s), "mask_file_does_not_match_frame")
    rows: list[dict[str, Any]] = []
    unlabelled = 0
    for slot, fragment in enumerate(fragments):
        _require(str(mask_sha256s[slot]) == str(fragment["mask_sha256"]), "mask_digest_differs")
        _require(int(stack[slot].sum()) == int(fragment["pixel_count"]), "mask_pixels_differ")
        key = f"{frame_digest}|{fragment['fragment_id']}"
        label = labels.get(key)
        if label is None:
            unlabelled += 1
            continue
        rows.append({"key": key, "tick": int(tick), "label": str(label), "pixels": int(fragment["pixel_count"]),
                     "slot": slot, "mask_sha256": str(fragment["mask_sha256"]), "window": core.crop_window(stack[slot])})
    return rows, unlabelled


def validate_views(views: Sequence[Mapping[str, Any]]) -> None:
    keys = [str(view["key"]) for view in views]
    _require(len(set(keys)) == len(keys), "view_key_duplicate")
    for view in views:
        _require(type(view["tick"]) is int and view["tick"] >= 1, "view_tick_invalid")
        _require(isinstance(view["label"], str) and view["label"], "view_label_invalid")
        _require(type(view["pixels"]) is int and view["pixels"] > 0, "view_pixels_invalid")


def needs_crop_pass(view: Mapping[str, Any]) -> bool:
    """Item 4: a crop pass only where the crop window is smaller than the frame (else C is the cached descriptor)."""

    return not core.is_full_frame(view["window"])


def select_gallery(views: Sequence[Mapping[str, Any]], *, cap: int = GALLERY_CAP, gap: int = GALLERY_MIN_GAP) -> list[str]:
    """Item 3: largest pixel count first (ties: earlier tick, then key); a view is taken when its tick is at least
    ``gap`` from every view already taken; at most ``cap`` views.  Returns keys in the order taken."""

    taken: list[Mapping[str, Any]] = []
    for view in sorted(views, key=lambda v: (-int(v["pixels"]), int(v["tick"]), str(v["key"]))):
        if len(taken) >= cap:
            break
        if all(abs(int(view["tick"]) - int(other["tick"])) >= gap for other in taken):
            taken.append(view)
    return [str(view["key"]) for view in taken]


def check_event(event: Mapping[str, Any], views_by_key: Mapping[str, Mapping[str, Any]],
                pre_move_keys: Mapping[str, Sequence[str]]) -> list[str]:
    """Check K1 for one event: the reappearance key is a view of X at tick t; every pre-move key of X is a view of X
    before t (and there is at least one).  Returns the failures (empty when the event passes)."""

    moved, tick = str(event["object"]), int(event["tick"])
    failures = []
    view = views_by_key.get(str(event["reappearance_key"]))
    if view is None or view["label"] != moved or int(view["tick"]) != tick:
        failures.append(f"reappearance_key:{event['reappearance_key']}")
    keys = list(pre_move_keys.get(moved, ()))
    if not keys:
        failures.append("no_pre_move_keys")
    for key in keys:
        view = views_by_key.get(str(key))
        if view is None or view["label"] != moved or int(view["tick"]) >= tick:
            failures.append(f"pre_move_key:{key}")
    return failures


# --------------------------------------------------------------------------
# crop descriptors
# --------------------------------------------------------------------------

def crop_table(views: Sequence[Mapping[str, Any]], raw_f: Mapping[str, Any], raw_c: Mapping[str, Any | None]
               ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Raw C per view key (item 4) and the fallback counts.

    A view whose window is the whole frame takes its cached descriptor (``raw_f``); a crop view takes its crop
    descriptor (``raw_c``), or its cached descriptor when the pooling floor refused the crop (None or NaN), counted per
    P2-01 size bin.  Every crop view must have been encoded.
    """

    table: dict[str, np.ndarray] = {}
    fallbacks: dict[str, int] = {}
    crop_views = 0
    for view in views:
        key = str(view["key"])
        if not needs_crop_pass(view):
            table[key] = np.asarray(raw_f[key], dtype=np.float64)
            continue
        crop_views += 1
        _require(key in raw_c, "crop_view_not_encoded")
        vector = raw_c[key]
        if vector is None or not np.isfinite(np.asarray(vector, dtype=np.float64)).all():
            name = core.size_bin(int(view["pixels"])) or "below_32"
            fallbacks[name] = fallbacks.get(name, 0) + 1
            table[key] = np.asarray(raw_f[key], dtype=np.float64)
        else:
            table[key] = np.asarray(vector, dtype=np.float64)
    return table, {"crop_views": crop_views, "fallback_to_f": sum(fallbacks.values()),
                   "fallback_per_bin": dict(sorted(fallbacks.items()))}


def project_table(table: Mapping[str, Any], projector: Callable[[Sequence[Sequence[float]]], list[list[float]]],
                  *, batch: int = 4096) -> dict[str, np.ndarray]:
    """Raw descriptors through the frozen ReID head (unit 128-d vectors), keys in sorted order."""

    keys = sorted(table)
    out: dict[str, np.ndarray] = {}
    for start in range(0, len(keys), batch):
        part = keys[start:start + batch]
        rows = projector([np.asarray(table[key], dtype=np.float64).tolist() for key in part])
        _require(len(rows) == len(part), "projector_returned_wrong_count")
        for key, row in zip(part, rows):
            out[key] = np.asarray(row, dtype=np.float64)
    return out


# --------------------------------------------------------------------------
# one event
# --------------------------------------------------------------------------

def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    _require(np.isfinite(norm) and norm > 0.0, "vector_not_normalisable")
    return vector / norm


def _round(value: float) -> float:
    return round(float(value), SCORE_DECIMALS)


def score_event(event: Mapping[str, Any], views: Sequence[Mapping[str, Any]],
                vectors: Mapping[str, Mapping[str, np.ndarray]], *, episode_id: str) -> dict[str, Any]:
    """The event row of items 3 to 5 (see the module docstring).

    ``vectors[d][key]`` holds the projected vector of every view for d in FP and CP.  Rules, for a label o at offset k
    with A_o the views of o before t, G_o its gallery and Q_k the views of X at ticks t..t+k:
    R0 = cos(mean A_o, mean Q_k); R1 = max over q in Q_k of cos(q, mean A_o); R2 = max over q in Q_k, g in G_o of
    cos(q, g).  A competitor with a view in a frame that holds a view of Q_k is not eligible at k.
    """

    moved, tick = str(event["object"]), int(event["tick"])
    before: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    labels_at: dict[int, set[str]] = defaultdict(set)
    query: list[Mapping[str, Any]] = []
    for view in views:
        at = int(view["tick"])
        if at < tick:
            before[str(view["label"])].append(view)
        elif at <= tick + QUERY_OFFSETS:
            labels_at[at].add(str(view["label"]))
            if view["label"] == moved:
                query.append(view)
    _require(bool(before.get(moved)), "moved_object_has_no_view_before_t")
    query.sort(key=lambda v: (int(v["tick"]), str(v["key"])))
    _require(bool(query) and int(query[0]["tick"]) == tick, "moved_object_has_no_view_at_t")
    counts = [sum(1 for v in query if int(v["tick"]) <= tick + k) for k in range(QUERY_OFFSETS + 1)]
    covisible: list[frozenset[str]] = []
    seen: set[str] = set()
    for k in range(QUERY_OFFSETS + 1):
        if any(int(v["tick"]) == tick + k for v in query):
            seen |= labels_at[tick + k]
        covisible.append(frozenset(seen))
    competitors = sorted(label for label in before if label != moved)
    classes = {label: competitor_class(label, moved) for label in competitors}
    galleries = {label: select_gallery(before[label]) for label in before}
    largest = max(int(v["pixels"]) for v in before[moved])
    row: dict[str, Any] = {
        "episode_id": str(episode_id), "object": moved, "tick": tick, "type": label_type(moved),
        "largest_pre_move_px": largest, "stratum": STRATA[0] if largest < STRATUM_SPLIT_PX else STRATA[1],
        "query_views": counts,
        "competitors": {name: sum(1 for label in competitors if classes[label] == name) for name in CLASSES},
        "cells": {},
    }
    for descriptor in DESCRIPTORS:
        table = vectors[descriptor]
        q = np.stack([np.asarray(table[str(v["key"])], dtype=np.float64) for v in query])
        q_unit = np.stack([_unit(vector) for vector in q])
        query_means = [_unit(q[:counts[k]].mean(axis=0)) for k in range(QUERY_OFFSETS + 1)]

        def scores(label: str) -> dict[str, list[float]]:
            mean = _unit(np.stack([np.asarray(table[str(v["key"])], dtype=np.float64) for v in before[label]]).mean(axis=0))
            gallery = np.stack([_unit(np.asarray(table[key], dtype=np.float64)) for key in galleries[label]])
            to_mean = q_unit @ mean
            to_gallery = (q_unit @ gallery.T).max(axis=1)
            return {"R0": [_round(query_means[k] @ mean) for k in range(QUERY_OFFSETS + 1)],
                    "R1": [_round(to_mean[:counts[k]].max()) for k in range(QUERY_OFFSETS + 1)],
                    "R2": [_round(to_gallery[:counts[k]].max()) for k in range(QUERY_OFFSETS + 1)]}

        own = scores(moved)
        maxima = {rule: {name: [None] * (QUERY_OFFSETS + 1) for name in CLASSES} for rule in RULES}
        top: dict[str, tuple[float, str] | None] = {rule: None for rule in RULES}
        for label in competitors:
            values = scores(label)
            name = classes[label]
            for rule in RULES:
                for k in range(QUERY_OFFSETS + 1):
                    if label in covisible[k]:
                        continue
                    value = values[rule][k]
                    current = maxima[rule][name][k]
                    if current is None or value > current:
                        maxima[rule][name][k] = value
                    if k == QUERY_OFFSETS and (top[rule] is None or (value, label) > top[rule]):
                        top[rule] = (value, label)
        for rule in RULES:
            row["cells"][f"{descriptor}-{rule}"] = {"x": own[rule], "max": maxima[rule],
                                                     "top": None if top[rule] is None else top[rule][1]}
    return row


# --------------------------------------------------------------------------
# readings (item 6)
# --------------------------------------------------------------------------

def flags(row: Mapping[str, Any], cell: str, tau: float, *, k: int = QUERY_OFFSETS) -> dict[str, bool]:
    """One event at one cell and threshold: recall, cross-type / same-type / structural false acceptance, rank-1."""

    entry = row["cells"][cell]
    x = float(entry["x"][k])
    best = {name: entry["max"][name][k] for name in CLASSES}
    present = [float(v) for v in best.values() if v is not None]
    return {
        "recall": x >= tau,
        "fa_cross": any(best[name] is not None and float(best[name]) >= tau for name in CROSS_CLASSES),
        "fa_same": best["same_type"] is not None and float(best["same_type"]) >= tau,
        "fa_structural": best["structural"] is not None and float(best["structural"]) >= tau,
        "rank1": all(x > value for value in present),
    }


FLAG_NAMES = ("recall", "fa_cross", "fa_same", "fa_structural", "rank1")


def counts_at(rows: Sequence[Mapping[str, Any]], cell: str, tau: float, *, k: int = QUERY_OFFSETS) -> dict[str, int]:
    out = {name: 0 for name in FLAG_NAMES}
    for row in rows:
        for name, value in flags(row, cell, tau, k=k).items():
            out[name] += int(value)
    return {"events": len(rows), **out}


def shares(counts: Mapping[str, int]) -> dict[str, float | None]:
    n = int(counts["events"])
    return {name: (counts[name] / n if n else None) for name in FLAG_NAMES}


def select_tau(rows: Sequence[Mapping[str, Any]], cell: str, fa_cross_limit: int) -> float | None:
    """Item 7: the smallest grid value at which the cross-type false acceptances do not exceed ``fa_cross_limit``."""

    for tau in TAU_GRID:
        if counts_at(rows, cell, tau)["fa_cross"] <= int(fa_cross_limit):
            return tau
    return None


def offset_curve(rows: Sequence[Mapping[str, Any]], cell: str, tau: float) -> list[float | None]:
    """Share of events with X's score at least tau at each offset k = 0..10."""

    n = len(rows)
    return [(sum(1 for row in rows if float(row["cells"][cell]["x"][k]) >= tau) / n if n else None)
            for k in range(QUERY_OFFSETS + 1)]


def _per_house(rows: Sequence[Mapping[str, Any]], cell: str, tau: float) -> dict[str, tuple[int, int, int]]:
    """house -> (events, recalls of the cell at tau, recalls of the baseline at its tau), paired by event."""

    out: dict[str, list[int]] = {}
    for row in rows:
        entry = out.setdefault(str(row["episode_id"]), [0, 0, 0])
        entry[0] += 1
        entry[1] += int(flags(row, cell, tau)["recall"])
        entry[2] += int(flags(row, BASELINE_CELL, BASELINE_TAU)["recall"])
    return {house: tuple(values) for house, values in sorted(out.items())}


def registered_rule(rows: Sequence[Mapping[str, Any]], *, iterations: int = core.BOOTSTRAP_ITERATIONS,
                    seed: int = core.BOOTSTRAP_SEED, confidence: float = core.CONFIDENCE_ONE_SIDED) -> dict[str, Any]:
    """Item 7.  Baseline FP-R0 at 0.60; per other cell, tau* (smallest grid value whose cross-type false acceptances
    do not exceed the baseline's) and the paired recall gain over the baseline, house-cluster bootstrap.  A cell is
    carried when the gain is at least 0.10 and its one-sided lower bound is above 0."""

    _require(len(rows) > 0, "no_event_rows")
    baseline = counts_at(rows, BASELINE_CELL, BASELINE_TAU)
    out: dict[str, Any] = {"baseline": {"cell": BASELINE_CELL, "tau": BASELINE_TAU, **baseline, "shares": shares(baseline)},
                           "minimum_gain": MINIMUM_GAIN, "cells": {}, "carried": [], "tau_star": {}}
    for cell in CELLS:
        if cell == BASELINE_CELL:
            continue
        tau = select_tau(rows, cell, baseline["fa_cross"])
        record: dict[str, Any] = {"tau_star": tau}
        if tau is None:
            record.update({"carried": False, "reason": "no_grid_value_meets_the_false_acceptance_limit"})
            out["cells"][cell] = record
            continue
        at = counts_at(rows, cell, tau)
        boot = core.house_bootstrap_rates(_per_house(rows, cell, tau), iterations=iterations, seed=seed,
                                          confidence=confidence)
        gain = boot["difference"]["point"]
        lower = boot["difference"]["lower_bound_one_sided"]
        carried = gain >= MINIMUM_GAIN - 1e-12 and lower > 0.0
        record.update({**at, "shares": shares(at), "recall_gain": boot["difference"], "cell_recall": boot["a"],
                       "baseline_recall": boot["b"], "houses": boot["houses"], "carried": bool(carried)})
        out["cells"][cell] = record
        if carried:
            out["carried"].append(cell)
            out["tau_star"][cell] = tau
    return out


def summarise(rows: Sequence[Mapping[str, Any]], rule: Mapping[str, Any]) -> dict[str, Any]:
    """Item 6 tables: per cell, the tau grid (counts and shares at k = 10, all events and per stratum), rank-1, and the
    offset curves at the baseline tau and at the cell's tau*."""

    by_stratum = {name: [row for row in rows if row["stratum"] == name] for name in STRATA}
    tables: dict[str, Any] = {}
    for cell in CELLS:
        tau_star = BASELINE_TAU if cell == BASELINE_CELL else rule["cells"][cell]["tau_star"]
        grid = []
        for tau in TAU_GRID:
            entry = {"tau": tau, "all": counts_at(rows, cell, tau)}
            for name, part in by_stratum.items():
                entry[name] = counts_at(part, cell, tau)
            grid.append(entry)
        tables[cell] = {
            "grid": grid,
            "offset_curve": {"tau_baseline": offset_curve(rows, cell, BASELINE_TAU),
                             "tau_star": None if tau_star is None else offset_curve(rows, cell, tau_star)},
            "tau_star": tau_star,
        }
    competitors = {name: [int(row["competitors"][name]) for row in rows] for name in CLASSES}
    return {
        "events": len(rows), "houses": len({str(row["episode_id"]) for row in rows}),
        "events_per_stratum": {name: len(part) for name, part in by_stratum.items()},
        "competitors_median": {name: (float(np.median(v)) if v else None) for name, v in competitors.items()},
        "query_views_at_10_median": float(np.median([row["query_views"][QUERY_OFFSETS] for row in rows])) if rows else None,
        "cells": tables,
    }


def iter_rows(groups: Iterable[Sequence[Mapping[str, Any]]]) -> list[Mapping[str, Any]]:
    """Episode row lists concatenated in the given (sorted) order, each row's episode checked unique per event."""

    out: list[Mapping[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for group in groups:
        for row in group:
            key = (str(row["episode_id"]), str(row["object"]), int(row["tick"]))
            _require(key not in seen, "event_row_duplicate")
            seen.add(key)
            out.append(row)
    return out


__all__ = [
    "BASELINE_CELL", "BASELINE_TAU", "CELLS", "CLASSES", "CROSS_CLASSES", "DESCRIPTORS", "FLAG_NAMES", "GALLERY_CAP",
    "GALLERY_MIN_GAP", "MINIMUM_GAIN", "P2GalleryError", "QUERY_OFFSETS", "RULES", "SCHEMA_VERSION", "STRATA",
    "STRATUM_SPLIT_PX", "TAU_GRID", "check_event", "competitor_class", "counts_at", "crop_table", "flags",
    "frame_views", "iter_rows", "label_type", "needs_crop_pass", "offset_curve", "project_table", "protocol_constants",
    "registered_rule", "score_event", "select_gallery", "select_tau", "shares", "summarise", "validate_protocol",
    "validate_views",
]
