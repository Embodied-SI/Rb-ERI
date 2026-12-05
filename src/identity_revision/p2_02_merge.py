"""P2-02: one row per (reading, episode, seed, variant) from the job outputs, in the registered merge order.

A replayed job (``p2_job.json``) gives one row; a frozen job that also scored OL gives a second row, variant OL.
Rows keep the counts behind every ratio, so the stop rule can pool or pair them (``p2_02_stop_rule``), and only the
fields the report needs; the per-event and per-instance detail stays in the job files.

Merge order (D-225-P compute plan): episode ID, then seed, then variant in ``p2_02_oracle.VARIANTS`` order (frozen,
O, OS, OM, OG, OL).

Example row (abridged)::

  {"set": "validation", "front_end": "instance", "episode_id": "procthor10k-0.1.2-train-00269", "seed": 7,
   "variant": "O", "node": {"node_f1": 0.87, "matched": 51234, "predicted": 58010, "truth": 59500, ...},
   "idf1": {"idf1": 0.81, "idtp": 40211, "committed": 49000, "labelled": 49650, ...},
   "hc": {"events": 2, "kept10": 2, "kept_end": 2, "hc10": 1.0, "hc_end": 1.0}, ...}
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from identity_revision import p2_02_oracle as oracle

SCHEMA_VERSION = "p2-02-merge-v1"
#: Scalars averaged over rows in the descriptive summary: (name, path into the row).
SUMMARY_SCALARS = (
    ("node_f1", ("node", "node_f1")), ("node_f1_iou", ("node_iou", "node_f1")),
    ("identity_continuity", ("idc", "identity_continuity")), ("missing_residual_rate", ("mrr", "missing_residual_rate")),
    ("false_retract_rate", ("frr", "false_retract_rate")), ("idf1", ("idf1", "idf1")),
    ("b_cubed_precision", ("b_cubed", "precision")), ("b_cubed_recall", ("b_cubed", "recall")),
    ("hc10", ("hc", "hc10")), ("hc_end", ("hc", "hc_end")),
)
SUMMARY_COUNTS = (
    ("conflated_records", ("conflation", "records")), ("conflated_entity_frames", ("conflation", "entity_frames")),
    ("fragmented_instances", ("fragmentation", "fragmented_instances")),
    ("extra_lineages", ("fragmentation", "extra_lineages")), ("continuity_events", ("hc", "events")),
)


class P2MergeError(ValueError):
    """Job outputs that cannot be merged as registered."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2MergeError(code)


def merge_key(row: Mapping[str, Any]) -> tuple[str, int, int]:
    return (str(row["episode_id"]), int(row["seed"]), oracle.VARIANTS.index(str(row["variant"])))


def _row(job: Mapping[str, Any], *, report: Mapping[str, Any], analysis: Mapping[str, Any], oracle_summary: Mapping[str, Any],
         variant: str, e2_identical: bool | None) -> dict[str, Any]:
    conflation, fragmentation = analysis["conflation"], analysis["fragmentation"]
    return {
        "set": job["set"], "front_end": job["front_end"], "episode_id": job["episode_id"], "seed": int(job["seed"]),
        "variant": variant, "config_index": job["config_index"],
        "node": dict(report["node_prf1"]), "node_iou": dict(report["node_prf1_iou"]),
        "idc": dict(report["identity_continuity"]), "mrr": dict(report["missing_residual_rate"]),
        "frr": dict(report["false_retract_rate"]), "retrieval": dict(report["retrieval_success"]),
        "idf1": dict(analysis["idf1"]), "b_cubed": dict(analysis["b_cubed"]),
        "hc": dict(analysis["history_continuity"]),
        "conflation": {name: conflation[name] for name in ("records", "records_by_subtype", "entity_frames",
                                                            "minority_evidence", "minority_evidence_share",
                                                            "in_scope_evidence", "events_by_subtype",
                                                            "same_frame_double_folds", "part_whole_double_folds")},
        "fragmentation": {name: fragmentation[name] for name in ("instances_labelled", "instances_in_memory",
                                                                  "fragmented_instances", "extra_lineages",
                                                                  "extra_lineages_by_subtype", "births_by_subtype",
                                                                  "f3_instance_held_without_majority",
                                                                  "revivals_of_split_closed_records")},
        "continuity_categories": dict(analysis["continuity"]["categories"]),
        "oracle": dict(oracle_summary), "e2_identical": e2_identical,
    }


def rows_of_job(job: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The job's own row, plus the OL row when the frozen job scored the open loop."""

    e2 = job.get("e2")
    out = [_row(job, report=job["first_paper"]["report"], analysis=job["analysis"], oracle_summary=job["oracle"],
                variant=str(job["variant"]), e2_identical=None if e2 is None else bool(e2["identical"]))]
    if job.get("open_loop") is not None:
        _require(job["variant"] == "frozen", "open_loop_row_from_a_non_frozen_job")
        ol = job["open_loop"]
        out.append(_row(job, report=ol["first_paper"]["report"], analysis=ol["analysis"], oracle_summary=ol["oracle"],
                        variant="OL", e2_identical=None))
    return out


def merge_rows(jobs: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """All rows in the registered order; a duplicate (reading, episode, seed, variant) is refused."""

    rows = [row for job in jobs for row in rows_of_job(job)]
    seen = {(r["set"], r["front_end"], *merge_key(r)) for r in rows}
    _require(len(seen) == len(rows), "duplicate_row")
    return sorted(rows, key=lambda r: (r["set"], r["front_end"], *merge_key(r)))


def _get(row: Mapping[str, Any], path: Sequence[str]) -> Any:
    value: Any = row
    for name in path:
        value = value[name]
    return value


def summarise(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Descriptive only: per (set, front end, variant) the mean of each scalar over its rows (None skipped) and the sums
    of the error counts.  The registered bounds are computed by ``p2_02_stop_rule``."""

    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["set"], row["front_end"], row["variant"]), []).append(row)
    out: dict[str, Any] = {}
    for (name, front, variant), members in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1], oracle.VARIANTS.index(item[0][2]))):
        block: dict[str, Any] = {"rows": len(members), "episodes": len({r["episode_id"] for r in members}),
                                 "seeds": sorted({int(r["seed"]) for r in members})}
        for label, path in SUMMARY_SCALARS:
            values = [float(v) for v in (_get(r, path) for r in members) if v is not None]
            block[f"mean_{label}"] = sum(values) / len(values) if values else None
            block[f"rows_with_{label}"] = len(values)
        for label, path in SUMMARY_COUNTS:
            block[f"sum_{label}"] = int(sum(int(_get(r, path)) for r in members))
        out.setdefault(name, {}).setdefault(front, {})[variant] = block
    return out


__all__ = ["P2MergeError", "SUMMARY_COUNTS", "SUMMARY_SCALARS", "merge_key", "merge_rows", "rows_of_job", "summarise"]
