#!/usr/bin/env python3
"""P2-S3 CR: where the learned arm loses against T-CR on the selection houses (read-only diagnostic).

Asked for by the user on 2026-12-14 after S-sel-t1 on SAM 2.1 was not met and the offline ranking reading gave
``columns``.  Nothing is run in closed loop, nothing is trained, no validation or test path is read.  It writes
the numbers behind the figures of ``p2_03c_s3_attribution_figures.py``:

1. ``houses``: per selection house and arm (frozen, T_CR, t0, t1) the executed splits and merges, the conflated
   records, the fragmented instances and extra lineages, IDF1 and B³ of the done jobs, and the agreement counts
   of the learned arms.
2. ``scores``: the t0 and t1 heads of head seed 7 on five row sets: ``r0``, ``sel`` and ``sel_t1`` of the
   selection houses (as ``p2_03c_s3_ranking.py``) and ``train_r0`` and ``train_r1``, the r0 and r1 rows of every
   fourth training house (sorted).  Per head round, candidate type and row set: the ranking figures, a
   precision-recall curve, the score histogram of positive and negative rows, counts at the thresholds 0.5 to
   0.9, a calibration table and, for SPLIT, the same per family (registered, F, G).
3. ``columns``: per candidate type and row set, the AUC of each column taken alone and the positive share of
   each family.  A column whose AUC is above 0.5 on one row set and below on another means the opposite there.

All figures are per row: a positive row repeats on every tick on which the edit stays undone.

Example::

  python3.12 p2_03c_s3_attribution.py --front-end sam2 --entry-dir /root/Rb-ERI-p203c-a/ops/p2 \
      --write /root/autodl-tmp/p2-03c-2/s3/p2_03c_s3_attribution_sam2.json

  {"front_end": "sam2", "houses": {"<episode>": {"t1": {"splits": 10, "merges": 12, "conflated_records": 31, ...}}},
   "scores": {"t1": {"split": {"sel": {"auc": 0.81, "curve": {"recall": [...], "precision": [...]}, ...}}}},
   "columns": {"split": {"sel": {"sym_s2": {"auc": 0.61, ...}, ...}}}}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_03c_s3_ranking as rk  # noqa: E402  (curve, ranking, house_auc, probabilities, area)

READER = "p2_03c_s3_attribution"
ARMS = ("frozen", "T_CR", "t0", "t1")
STATES = ("r0", "sel", "sel_t1", "train_r0", "train_r1")
TRAINING_HOUSE_STEP = 4
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
CURVE_POINTS = 200
BINS = 40
FAMILY_COLUMNS = {"F": "sym_s4", "G": "is_position"}


def pr_curve(scores: np.ndarray, y: np.ndarray) -> dict[str, list[float]]:
    """Precision and score threshold at ``CURVE_POINTS`` row recalls from 0.005 to 1."""

    if y.sum() == 0:
        return {"recall": [], "precision": [], "threshold": []}
    c = rk.curve(scores, y)
    precision, recall = c["hit"] / c["taken"], c["hit"] / y.sum()
    grid = np.linspace(0.005, 1.0, CURVE_POINTS)
    index = np.minimum(np.searchsorted(recall, grid, side="left"), recall.size - 1)
    return {"recall": [round(float(v), 4) for v in recall[index]], "precision": [round(float(v), 4) for v in precision[index]],
            "threshold": [round(float(v), 4) for v in c["score"][index]]}


def detail(scores: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    edges = np.linspace(0.0, 1.0, BINS + 1)
    out: dict[str, Any] = {"curve": pr_curve(scores, y),
                           "histogram": {"positive": np.histogram(scores[y > 0], edges)[0].tolist(),
                                         "negative": np.histogram(scores[y == 0], edges)[0].tolist()},
                           "thresholds": {str(t): {"accepted": int((scores >= t).sum()),
                                                   "accepted_positive": int(((scores >= t) & (y > 0)).sum())} for t in THRESHOLDS}}
    tenth = np.minimum((scores * 10).astype(np.int64), 9)
    out["calibration"] = [{"rows": int((tenth == k).sum()),
                           "mean_score": round(float(scores[tenth == k].mean()), 4) if (tenth == k).any() else None,
                           "positive_share": round(float(y[tenth == k].mean()), 4) if (tenth == k).any() else None}
                          for k in range(10)]
    return out


def families(x: np.ndarray, fields: tuple[str, ...]) -> np.ndarray:
    """0 registered, 1 F, 2 G, from the family columns of the SPLIT table."""

    out = np.zeros(x.shape[0], dtype=np.int64)
    out[x[:, fields.index(FAMILY_COLUMNS["F"])] > 0] = 1
    out[x[:, fields.index(FAMILY_COLUMNS["G"])] > 0] = 2
    return out


def column_reading(x: np.ndarray, y: np.ndarray, fields: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    positives, rows = y.sum(), y.size
    for index, name in enumerate(fields):
        values = x[:, index]
        cell: dict[str, Any] = {"mean_positive": round(float(values[y > 0].mean()), 4) if positives else None,
                                "mean_negative": round(float(values[y == 0].mean()), 4) if positives < rows else None}
        if 0 < positives < rows:
            c = rk.curve(values, y)
            cell["auc"] = round(rk.area(np.r_[0.0, c["hit"] / positives], np.r_[0.0, (c["taken"] - c["hit"]) / (rows - positives)]), 4)
        out[name] = cell
    return out


def house_facts(body: dict[str, Any]) -> dict[str, Any]:
    analysis, observer = body["analysis"], body.get("observer") or {}
    journal = observer.get("journal") or {}
    summary = observer.get("summary") or {}
    out = {"idf1": analysis["idf1"]["idf1"], "b3_precision": analysis["b_cubed"]["precision"],
           "b3_recall": analysis["b_cubed"]["recall"], "conflated_records": analysis["conflation"]["records"],
           "conflated_by_subtype": analysis["conflation"].get("records_by_subtype"),
           "fragmented_instances": analysis["fragmentation"]["fragmented_instances"],
           "extra_lineages": analysis["fragmentation"]["extra_lineages"],
           "instances_labelled": analysis["fragmentation"]["instances_labelled"],
           "splits": journal.get("splits", 0), "merges": journal.get("merges", 0),
           "recall_miss": summary.get("recall_miss"), "candidate_counts": summary.get("counts")}
    if "learned" in summary:
        out["agreement"] = summary["learned"].get("agreement")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--front-end", required=True)
    parser.add_argument("--entry-dir", default=str(HERE.parent), help="the ops/p2 directory of the released checkout")
    parser.add_argument("--data-root", default="/root/autodl-tmp")
    parser.add_argument("--out", default="/root/autodl-tmp/p2_runs/p2-03b")
    parser.add_argument("--workers", type=int, default=8, help="stream readers")
    parser.add_argument("--write", required=True, help="the JSON file (not overwritten)")
    args = parser.parse_args(argv)
    target = Path(args.write)
    if target.exists():
        print(f"[{READER}] refused: {target} exists")
        return 2
    sys.path.insert(0, args.entry_dir)
    import p2_03c_s3_learn as entry  # the job sets and the stream reader of the released code
    from identity_revision import p2_03c_heads as heads
    from identity_revision import p2_03c_learned as learned
    import torch

    torch.set_num_threads(4)
    common, stage = entry.common, entry.stage
    spec = argparse.Namespace(data_root=args.data_root, out=args.out, frozen_root=None, front_end=args.front_end,
                              workers=None, allow_dirty=False)
    config = entry.load_config()
    ctx = stage.context(spec)
    front, out = args.front_end, Path(args.out)
    found = entry.setting(ctx, config, front)
    houses = found["houses"]["selection"]
    training = found["houses"]["training"][::TRAINING_HOUSE_STEP]
    chosen = entry.chosen_configuration(out, front)
    first = entry.selection_jobs(ctx, config, front, found)
    arms = {"frozen": first["frozen"], "T_CR": [found["r0"][episode] for episode in houses], "t0": first[chosen],
            "t1": entry.selection_t1_jobs(ctx, config, front, found, chosen)}
    r1 = {job["episode_id"]: job for job in entry.r1_jobs(ctx, config, front, found, chosen)}
    sets = {"r0": arms["T_CR"], "sel": arms["t0"], "sel_t1": arms["t1"],
            "train_r0": [found["r0"][episode] for episode in training], "train_r1": [r1[episode] for episode in training]}
    for jobs in (*arms.values(), *sets.values()):
        stage.done_jobs(jobs)
    common.refuse_paths([job["out"] for jobs in (*arms.values(), *sets.values()) for job in jobs], reader=READER)

    # 1. the closed-loop facts of the done jobs
    house_table = {episode: {} for episode in houses}
    for arm, jobs in arms.items():
        for job in jobs:
            house_table[job["episode_id"]][arm] = house_facts(entry.job_body(job))

    # 2 and 3. the rows
    sources = [{"state": state, "episode": job["episode_id"], "job": job["out"]}
               for state in STATES for job in sorted(sets[state], key=lambda item: item["episode_id"])]
    seed = int(config["learned"]["t0_seed"])
    payload_paths = {"t0": entry.heads_file(out, front, "t0", chosen, seed),
                     "t1": entry.heads_file(out, front, "t1", chosen, int(config["learned"]["s_sel_t1_seed"]))}
    scorers = {name: heads.Scorer(common.load_json(path)) for name, path in payload_paths.items()}
    started = time.time()
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        read = list(pool.map(entry.table_task, sources, chunksize=1))
    print(f"[{READER}] {front}: {len(read)} streams read in {round(time.time() - started, 1)} s", flush=True)
    scores_out: dict[str, Any] = {name: {head: {} for head in heads.HEADS} for name in scorers}
    columns_out: dict[str, Any] = {head: {} for head in heads.HEADS}
    for state in STATES:
        items = [item for item in read if item["state"] == state]
        for head in heads.HEADS:
            per_house = [item["tables"][head] for item in items]
            whole = learned.concat(per_house)
            fields = tuple(whole["fields"])
            x, y, group = whole["x"], whole["y"], whole["group"]
            family = families(x, fields) if head == "split" else None
            columns_out[head][state] = {"columns": column_reading(x, y, fields)}
            if family is not None:
                columns_out[head][state]["families"] = {
                    name: {"rows": int((family == k).sum()), "positives": int(y[family == k].sum())}
                    for k, name in enumerate(("registered", "F", "G"))}
            for name, scorer in scorers.items():
                model, statistics = scorer.heads[head]
                parts = [rk.probabilities(model, statistics, part["x"], heads) for part in per_house]
                s = np.concatenate(parts)
                cell = {**rk.ranking(s, y, group), "house_auc": rk.house_auc(parts, [part["y"] for part in per_house]),
                        **detail(s, y)}
                if family is not None:
                    cell["families"] = {label: {**rk.ranking(s[family == k], y[family == k], group[family == k]),
                                                **detail(s[family == k], y[family == k])}
                                        for k, label in enumerate(("registered", "F", "G")) if (family == k).any()}
                scores_out[name][head][state] = cell
                print(f"[{READER}] {name} {head} {state}: rows {cell['rows']} positives {cell['positives']} "
                      f"auc {cell.get('auc')} ap {cell.get('average_precision')}", flush=True)
    digest = {state: hashlib.sha256("\n".join(f"{item['episode']}:{item['stream_sha256']}" for item in read
                                              if item["state"] == state).encode("utf-8")).hexdigest() for state in STATES}
    body = {"reading": "P2-S3 CR, attribution of the learned arm's shortfall on the selection houses (read-only)",
            "decision": config["decision"], "code": ctx["state"],
            "script_sha256": {"attribution": common.file_sha256(HERE), "ranking": common.file_sha256(Path(rk.__file__))},
            "config_sha256": common.file_sha256(entry.r0_entry.CONFIG_PATH), "written_utc": common.utc_now(),
            "front_end": front, "configuration": chosen, "head_seed": seed,
            "payloads": {name: common.file_sha256(path) for name, path in payload_paths.items()},
            "selection_houses": len(houses), "training_houses_read": len(training), "training_house_step": TRAINING_HOUSE_STEP,
            "streams": {state: {"jobs": len(sets[state]), "sha256": digest[state]} for state in STATES},
            "bins": BINS, "houses": house_table, "scores": scores_out, "columns": columns_out}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")
    print(f"[{READER}] {front}: wrote {target}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
