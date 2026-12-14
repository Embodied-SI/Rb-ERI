#!/usr/bin/env python3
"""P2-S3 CR: offline reading of how the CR heads rank the rows of the selection houses (read-only diagnostic).

Released by the user on 2026-12-14 after S-sel-t1 on SAM 2.1 was not met.  The reading separates two explanations
of that outcome: the columns do not separate the positive rows (the head ranks poorly on fixed rows), or the states
shift once the head acts (the head ranks fixed rows well and its own closed-loop rows poorly).

Nothing is run in closed loop and nothing is trained.  The heads of head seed 7 (t0 and t1, the configuration of
the front end's S-sel step) score the sealed rows of three done job sets on the 47 selection houses:

- ``r0``: the rows of the T-CR jobs (the teacher acts);
- ``sel``: the rows of the selection run of the t0 heads (the t0 heads act; states of the kind round r1 collected);
- ``sel_t1``: the rows of the selection run of the t1 heads (the t1 heads act).

Per head round, candidate type and job set: rows, positive rows, ROC AUC, average precision, the counts at the
acting threshold 0.5, the largest row recall at a precision of at least 0.9 and 0.8, the precision at a row recall
of 0.1, 0.25 and 0.5, the share of passes with a positive row whose top-scored row is positive, and the per-house
AUC.  A positive row repeats on every tick on which the edit stays undone, so the figures are per row, not per
needed edit.  The thresholds of the recall and precision figures are chosen on the rows they are read on.

The reading of the t1 split head, fixed before the run (docs/DECISIONS.md), from the recall at precision 0.8:
``columns`` when it is below 0.10 on ``sel``; ``states`` when it is at least 0.30 on ``sel`` and less than half of
that on ``sel_t1``; ``mixed`` otherwise.

It imports the job sets and the stream reader of ``p2_03c_s3_learn.py`` from ``--entry-dir`` (default: this
file's directory), so that it can run from outside a released worktree without changing it.

Example::

  python3.12 p2_03c_s3_ranking.py --front-end sam2 --entry-dir /root/Rb-ERI-p203c-a/ops/p2 \
      --write /root/autodl-tmp/p2-03c-2/s3/p2_03c_s3_ranking_sam2.json

  {"front_end": "sam2", "houses": 47, "rule": {"quantity": "recall_at_precision_0.8", "sel": 0.04,
   "sel_t1": 0.03, "result": "columns"},
   "table": {"t1": {"split": {"sel": {"rows": 1877175, "positives": 248766, "auc": 0.71, ...}, ...}, ...}, ...}}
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
READER = "p2_03c_s3_ranking"
HEAD_ROUNDS = ("t0", "t1")
STATES = ("r0", "sel", "sel_t1")
PRECISION_LEVELS = (0.9, 0.8)
RECALL_LEVELS = (0.1, 0.25, 0.5)
#: the reading of the t1 split head, fixed before the run
READ_HEAD = ("t1", "split")
READ_PRECISION = 0.8
COLUMNS_BELOW = 0.10
STATES_AT_LEAST = 0.30


def area(y: np.ndarray, x: np.ndarray) -> float:
    """Trapezoid area under ``y`` over ``x``.  Example: area([0, 1], [0, 1]) -> 0.5."""

    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2.0))


def curve(scores: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Per distinct score, from the highest: rows taken at that threshold and the positive rows among them.
    Example: curve([0.9, 0.9, 0.2], [1, 0, 1]) -> {"score": [0.9, 0.2], "taken": [2, 3], "hit": [1, 2]}."""

    order = np.argsort(-scores, kind="stable")
    s, t = scores[order], y[order]
    last = np.r_[np.nonzero(np.diff(s))[0], s.size - 1]
    return {"score": s[last], "taken": (last + 1).astype(np.float64), "hit": np.cumsum(t)[last].astype(np.float64)}


def ranking(scores: np.ndarray, y: np.ndarray, group: np.ndarray) -> dict[str, Any]:
    """The figures of one table (module docstring); ``None`` where a class is empty."""

    rows, positives = int(y.size), int(y.sum())
    out: dict[str, Any] = {"rows": rows, "positives": positives}
    if rows == 0:
        return out
    taken = scores >= 0.5
    out["at_0.5"] = {"accepted": int(taken.sum()), "accepted_positive": int((taken & (y > 0)).sum())}
    if positives == 0 or positives == rows:
        return out
    c = curve(scores, y)
    precision, recall = c["hit"] / c["taken"], c["hit"] / positives
    false_rate = (c["taken"] - c["hit"]) / (rows - positives)
    out["auc"] = round(area(np.r_[0.0, recall], np.r_[0.0, false_rate]), 4)
    out["average_precision"] = round(float(np.sum(np.diff(np.r_[0.0, recall]) * precision)), 4)
    for level in PRECISION_LEVELS:
        kept = precision >= level
        out[f"recall_at_precision_{level}"] = round(float(recall[kept].max()) if kept.any() else 0.0, 4)
    for level in RECALL_LEVELS:
        out[f"precision_at_recall_{level}"] = round(float(precision[np.argmax(recall >= level)]), 4)
    # passes with a positive row: is the top-scored row positive, against the positive share of those passes' rows
    order = np.lexsort((-scores, group))
    g, t = group[order], y[order]
    first = np.r_[0, np.nonzero(np.diff(g))[0] + 1]
    in_group = np.add.reduceat(t, first)
    size = np.diff(np.r_[first, g.size])
    with_positive = in_group > 0
    out["passes_with_positive"] = int(with_positive.sum())
    out["top_row_positive"] = round(float(t[first][with_positive].mean()), 4)
    out["top_row_positive_by_chance"] = round(float((in_group[with_positive] / size[with_positive]).mean()), 4)
    return out


def house_auc(scores: list[np.ndarray], labels: list[np.ndarray]) -> dict[str, Any]:
    values = []
    for s, y in zip(scores, labels):
        if 0 < y.sum() < y.size:
            c = curve(s, y)
            values.append(area(np.r_[0.0, c["hit"] / y.sum()], np.r_[0.0, (c["taken"] - c["hit"]) / (y.size - y.sum())]))
    if not values:
        return {"houses": 0}
    q25, q50, q75 = np.percentile(values, [25, 50, 75])
    return {"houses": len(values), "q25": round(float(q25), 4), "median": round(float(q50), 4), "q75": round(float(q75), 4)}


def probabilities(model: Any, statistics: dict[str, Any], x: np.ndarray, heads: Any) -> np.ndarray:
    import torch

    if x.shape[0] == 0:
        return np.zeros(0)
    with torch.no_grad():
        return torch.sigmoid(model(heads.encoded_tensor(x, statistics)).reshape(-1)).numpy().astype(np.float64)


def reading(table: dict[str, Any]) -> dict[str, Any]:
    """The rule fixed before the run, on the t1 split head.
    Example: sel 0.04 -> "columns"; sel 0.40 and sel_t1 0.10 -> "states"; sel 0.20 -> "mixed"."""

    key = f"recall_at_precision_{READ_PRECISION}"
    cell = table[READ_HEAD[0]][READ_HEAD[1]]
    fixed, own = cell["sel"].get(key), cell["sel_t1"].get(key)
    if fixed is None or own is None:
        result = "not_readable"
    elif fixed < COLUMNS_BELOW:
        result = "columns"
    elif fixed >= STATES_AT_LEAST and own < 0.5 * fixed:
        result = "states"
    else:
        result = "mixed"
    return {"head": list(READ_HEAD), "quantity": key, "sel": fixed, "sel_t1": own, "columns_below": COLUMNS_BELOW,
            "states_at_least": STATES_AT_LEAST, "result": result}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--front-end", required=True)
    parser.add_argument("--entry-dir", default=str(HERE.parent), help="the ops/p2 directory of the released checkout")
    parser.add_argument("--data-root", default="/root/autodl-tmp")
    parser.add_argument("--out", default="/root/autodl-tmp/p2_runs/p2-03b")
    parser.add_argument("--workers", type=int, default=8, help="stream readers")
    parser.add_argument("--write", required=True, help="the JSON file of the reading (not overwritten)")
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
    chosen = entry.chosen_configuration(out, front)
    sets = {"r0": [found["r0"][episode] for episode in houses],
            "sel": entry.selection_jobs(ctx, config, front, found)[chosen],
            "sel_t1": entry.selection_t1_jobs(ctx, config, front, found, chosen)}
    for jobs in sets.values():
        stage.done_jobs(jobs)
    sources = [{"state": state, "episode": job["episode_id"], "job": job["out"]}
               for state in STATES for job in sorted(sets[state], key=lambda item: item["episode_id"])]
    common.refuse_paths([source["job"] for source in sources], reader=READER)
    seed = int(config["learned"]["t0_seed"])
    payload_paths = {"t0": entry.heads_file(out, front, "t0", chosen, seed),
                     "t1": entry.heads_file(out, front, "t1", chosen, int(config["learned"]["s_sel_t1_seed"]))}
    scorers = {name: heads.Scorer(common.load_json(path)) for name, path in payload_paths.items()}
    started = time.time()
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        read = list(pool.map(entry.table_task, sources, chunksize=1))
    print(f"[{READER}] {front}: {len(read)} streams read in {round(time.time() - started, 1)} s", flush=True)
    table: dict[str, Any] = {name: {head: {} for head in heads.HEADS} for name in HEAD_ROUNDS}
    for state in STATES:
        items = [item for item in read if item["state"] == state]
        for head in heads.HEADS:
            per_house = [item["tables"][head] for item in items]
            whole = learned.concat(per_house)
            for name in HEAD_ROUNDS:
                model, statistics = scorers[name].heads[head]
                scores = [probabilities(model, statistics, part["x"], heads) for part in per_house]
                cell = ranking(np.concatenate(scores), whole["y"], whole["group"])
                cell["house_auc"] = house_auc(scores, [part["y"] for part in per_house])
                table[name][head][state] = cell
                print(f"[{READER}] {name} {head} {state}: {cell}", flush=True)
    digest = {state: hashlib.sha256("\n".join(f"{item['episode']}:{item['stream_sha256']}" for item in read
                                              if item["state"] == state).encode("utf-8")).hexdigest() for state in STATES}
    body = {"reading": "P2-S3 CR, offline ranking of the CR heads on the rows of the selection houses (read-only)",
            "decision": config["decision"], "code": ctx["state"], "script_sha256": common.file_sha256(HERE),
            "config_sha256": common.file_sha256(entry.r0_entry.CONFIG_PATH), "written_utc": common.utc_now(),
            "front_end": front, "houses": len(houses), "configuration": chosen, "head_seed": seed,
            "payloads": {name: common.file_sha256(path) for name, path in payload_paths.items()},
            "states": {"r0": "rows of the T-CR jobs (the teacher acts)", "sel": "rows of the selection run of the t0 heads",
                       "sel_t1": "rows of the selection run of the t1 heads"},
            "streams": {state: {"jobs": len(sets[state]), "sha256": digest[state]} for state in STATES},
            "rule": reading(table), "table": table}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(body, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    print(f"[{READER}] {front}: reading {body['rule']}; wrote {target}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
