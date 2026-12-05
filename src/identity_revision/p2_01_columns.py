"""P2-01 scored pairs in columns, and the item-6 tables computed from them.

P2-dev yields a few million scored pairs (up to 64 anchors per object and bin, up to 8 reference frames each).  As
Python dicts that is several GB, so each episode's scored rows are stored as numeric columns (``scores.npz``) and the
report computes the registered tables from the columns.  ``summarise_columns`` returns exactly what
``p2_01_core.summarise_rows`` returns on the same rows (tested for equality), using the core's ``auc`` and
``house_bootstrap_rates``; it only avoids holding one dict per pair.

Columns of one episode (one entry per scored pair, the row order of ``score_pairs``):
``stratum``, ``population``, ``bin`` (int8 codes into ``STRATUM_CODES``, ``POPULATION_CODES``, ``core.BIN_ORDER``),
``anchor`` (int32 index into the episode's anchor ref list), ``anchor_frame``, ``reference_frame`` (int32),
``translation_m``, ``rotation_deg`` (pose difference, float64) and ``<scheme>.<field>`` for the five schemes and the
six score fields (float64, NaN where the core gives None).  A pair's rank-1 success is ``separation > 0``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from identity_revision import p2_01_core as core

STRATUM_CODES = ("primary", "moved", "small_to_small")
POPULATION_CODES = ("primary", "border")
SCORE_FIELDS = ("positive", "strongest_negative", "separation", "twin_separation", "near_separation",
                "same_frame_separation")
VARIANT_FIELDS = {"primary": "separation", "near": "near_separation", "twin": "twin_separation",
                  "same_frame": "same_frame_separation"}
META_FIELDS = ("stratum", "population", "bin", "anchor", "anchor_frame", "reference_frame", "translation_m",
               "rotation_deg")


class P2ColumnsError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2ColumnsError(code)


def column_names() -> list[str]:
    return [*META_FIELDS, *(f"{scheme}.{field}" for scheme in core.SCHEMES for field in SCORE_FIELDS)]


def rows_to_columns(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, np.ndarray], list[str]]:
    """One episode's scored rows (``score_pairs`` rows, optionally with ``pose_difference``) as columns plus the
    anchor ref list the ``anchor`` column indexes."""

    anchors = sorted({str(row["anchor"]) for row in rows})
    index = {ref: n for n, ref in enumerate(anchors)}
    n = len(rows)
    out: dict[str, np.ndarray] = {
        "stratum": np.asarray([STRATUM_CODES.index(row["stratum"]) for row in rows], dtype=np.int8).reshape(n),
        "population": np.asarray([POPULATION_CODES.index(row["population"]) for row in rows], dtype=np.int8).reshape(n),
        "bin": np.asarray([core.BIN_ORDER.index(row["bin"]) for row in rows], dtype=np.int8).reshape(n),
        "anchor": np.asarray([index[str(row["anchor"])] for row in rows], dtype=np.int32).reshape(n),
        "anchor_frame": np.asarray([int(row["anchor_frame"]) for row in rows], dtype=np.int32).reshape(n),
        "reference_frame": np.asarray([int(row["reference_frame"]) for row in rows], dtype=np.int32).reshape(n),
    }
    for name in ("translation_m", "rotation_deg"):
        out[name] = np.asarray([float(row["pose_difference"][name]) if "pose_difference" in row else np.nan
                                for row in rows], dtype=np.float64).reshape(n)
    for scheme in core.SCHEMES:
        for field in SCORE_FIELDS:
            out[f"{scheme}.{field}"] = np.asarray(
                [np.nan if row["scores"][scheme][field] is None else float(row["scores"][scheme][field]) for row in rows],
                dtype=np.float64).reshape(n)
    return out, anchors


def validate_columns(columns: Mapping[str, Any]) -> int:
    _require(set(columns) == set(column_names()), "columns_fields_invalid")
    lengths = {int(np.asarray(columns[name]).shape[0]) for name in columns}
    _require(len(lengths) == 1, "columns_lengths_differ")
    return lengths.pop()


def _groups(columns_by_house: Mapping[str, Mapping[str, np.ndarray]]) -> dict[tuple[str, str, str], list[tuple[str, np.ndarray]]]:
    out: dict[tuple[str, str, str], list[tuple[str, np.ndarray]]] = {}
    for house in sorted(columns_by_house):
        columns = columns_by_house[house]
        validate_columns(columns)
        keys = np.stack([np.asarray(columns[name], dtype=np.int64) for name in ("stratum", "population", "bin")], axis=1)
        for key in sorted({tuple(int(v) for v in row) for row in keys.tolist()}):
            mask = (keys[:, 0] == key[0]) & (keys[:, 1] == key[1]) & (keys[:, 2] == key[2])
            name = (STRATUM_CODES[key[0]], POPULATION_CODES[key[1]], core.BIN_ORDER[key[2]])
            out.setdefault(name, []).append((house, mask))
    return out


def _bin_statistics(parts: Sequence[tuple[str, Mapping[str, np.ndarray], np.ndarray]], scheme: str) -> dict[str, Any]:
    separation = np.concatenate([columns[f"{scheme}.separation"][mask] for _, columns, mask in parts])
    n = int(separation.size)
    if n == 0:
        return {"pairs": 0, "anchors": 0, "houses": 0, "rank1": None, "median_separation": None, "auc": None}
    positive = np.concatenate([columns[f"{scheme}.positive"][mask] for _, columns, mask in parts])
    negative = np.concatenate([columns[f"{scheme}.strongest_negative"][mask] for _, columns, mask in parts])
    anchors = sum(int(np.unique(columns["anchor"][mask]).size) for _, columns, mask in parts if mask.any())
    houses = sum(1 for _, _, mask in parts if mask.any())
    return {"pairs": n, "anchors": anchors, "houses": houses,
            "rank1": int(np.count_nonzero(separation > 0.0)) / n,
            "median_separation": float(np.median(separation)),
            "auc": core.auc(positive.tolist(), negative.tolist())}


def _gain(parts: Sequence[tuple[str, Mapping[str, np.ndarray], np.ndarray]], *, variant: str, a: str, b: str,
          iterations: int, seed: int) -> dict[str, Any] | None:
    field = VARIANT_FIELDS[variant]
    per_house: dict[str, list[float]] = {}
    anchors = 0
    for house, columns, mask in parts:
        left = columns[f"{a}.{field}"][mask]
        right = columns[f"{b}.{field}"][mask]
        both = ~(np.isnan(left) | np.isnan(right))
        if not both.any():
            continue
        per_house[house] = [float(np.count_nonzero(both)), float(np.count_nonzero(left[both] > 0.0)),
                            float(np.count_nonzero(right[both] > 0.0))]
        anchors += int(np.unique(columns["anchor"][mask][both]).size)
    if not per_house:
        return None
    if len(per_house) < 2:
        n, k_a, k_b = next(iter(per_house.values()))
        return {"houses": 1, "pairs": int(n), "anchors": anchors, "bootstrap": None,
                "a": k_a / n, "b": k_b / n, "gain": (k_a - k_b) / n}
    boot = core.house_bootstrap_rates(per_house, iterations=iterations, seed=seed)
    return {"houses": boot["houses"], "pairs": boot["pairs"], "anchors": anchors, "bootstrap": boot,
            "a": boot["a"]["point"], "b": boot["b"]["point"], "gain": boot["difference"]["point"]}


def summarise_columns(columns_by_house: Mapping[str, Mapping[str, np.ndarray]], *,
                      iterations: int = core.BOOTSTRAP_ITERATIONS, seed: int = core.BOOTSTRAP_SEED) -> dict[str, Any]:
    """``p2_01_core.summarise_rows`` on columns: per stratum, population, bin and scheme, and the C - F gains."""

    out: dict[str, Any] = {}
    for (stratum, population, bin_name), members in sorted(_groups(columns_by_house).items()):
        parts = [(house, columns_by_house[house], mask) for house, mask in members]
        entry: dict[str, Any] = {"schemes": {scheme: _bin_statistics(parts, scheme) for scheme in core.SCHEMES}}
        entry["gain_c_minus_f"] = _gain(parts, variant="primary", a="C", b="F", iterations=iterations, seed=seed)
        entry["gain_cp_minus_fp"] = _gain(parts, variant="primary", a="CP", b="FP", iterations=iterations, seed=seed)
        if stratum == "primary":
            for variant in ("near", "twin", "same_frame"):
                entry[f"gain_c_minus_f_{variant}"] = _gain(parts, variant=variant, a="C", b="F",
                                                           iterations=iterations, seed=seed)
        out.setdefault(stratum, {}).setdefault(population, {})[bin_name] = entry
    return out


def anchor_groups(columns_by_house: Mapping[str, Mapping[str, np.ndarray]],
                  anchors_by_house: Mapping[str, Sequence[str]]) -> list[dict[str, str]]:
    """One record per (stratum, population, bin, house, anchor ref): the input of ``leakage_summary``."""

    out = []
    for house in sorted(columns_by_house):
        columns = columns_by_house[house]
        keys = np.stack([np.asarray(columns[name], dtype=np.int64)
                         for name in ("stratum", "population", "bin", "anchor")], axis=1)
        for stratum, population, bin_code, anchor in sorted({tuple(int(v) for v in row) for row in keys.tolist()}):
            out.append({"stratum": STRATUM_CODES[stratum], "population": POPULATION_CODES[population],
                        "bin": core.BIN_ORDER[bin_code], "house": house, "anchor": anchors_by_house[house][anchor]})
    return out


def pose_summary(columns_by_house: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, Any]:
    """Median and 10th percentile of the pair pose differences per stratum and bin (near-duplicate-view control)."""

    collected: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray]]] = {}
    for house in sorted(columns_by_house):
        columns = columns_by_house[house]
        for stratum_code, stratum in enumerate(STRATUM_CODES):
            for bin_code, bin_name in enumerate(core.BIN_ORDER):
                mask = (columns["stratum"] == stratum_code) & (columns["bin"] == bin_code) & ~np.isnan(columns["translation_m"])
                if mask.any():
                    collected.setdefault((stratum, bin_name), []).append(
                        (columns["translation_m"][mask], columns["rotation_deg"][mask]))
    out: dict[str, Any] = {}
    for (stratum, bin_name), items in sorted(collected.items()):
        translation = np.concatenate([t for t, _ in items])
        rotation = np.concatenate([r for _, r in items])
        out.setdefault(stratum, {})[bin_name] = {
            "pairs": int(translation.size), "translation_m_median": float(np.median(translation)),
            "translation_m_p10": float(np.percentile(translation, 10)),
            "rotation_deg_median": float(np.median(rotation)), "rotation_deg_p10": float(np.percentile(rotation, 10))}
    return out


__all__ = ["POPULATION_CODES", "SCORE_FIELDS", "STRATUM_CODES", "anchor_groups", "column_names", "pose_summary",
           "rows_to_columns", "summarise_columns", "validate_columns"]
