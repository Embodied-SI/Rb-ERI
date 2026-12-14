#!/usr/bin/env python3
"""P2-S3 CR: same-frame separability of record pairs on P2-dev (read-only diagnostic).

Released by the user on 2026-12-14; unit, columns, lines and outcomes are registered in docs/DECISIONS.md,
"Same-frame separability reading on SAM 2.1: released, rule fixed before the run".  Nothing runs in closed loop
and no registered head is trained; P2-dev (training split) only.

It replays the stored ``T_B1`` jobs under ``archived`` that M1 replayed into the identity ledger and, at every
repair tick before the tick's edits, takes every pair of live records that own fragments of one frame (over the
whole history).  A pair is evaluated at the first and at the last repair tick at which it exists.  A row is
positive if the pair is a piece pair there (``p2_03c_reading.piece_pairs``).  A two-layer perceptron and a
logistic regression on public columns are fitted on half the houses and scored on the other half, both ways.

Example::

  python3.12 p2_03c_s3_same_frame.py --front-end sam2 --entry-dir /root/Rb-ERI-p203c-a/ops/p2 --workers 10 \
      --write /root/autodl-tmp/p2-03c-2/s3/p2_03c_s3_same_frame_sam2.json

  {"check": {"piece_pairs": 16251, "m1_pairs": 16251, "houses_equal": 58},
   "evaluations": {"last": {"rows": 412345, "positive": 15012,
                            "mlp": {"auc": 0.93, "precision_at_reach": 0.21, "reach_at_precision": 0.34}, ...}},
   "outcome": "not separable"}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve()
READER = "p2_03c_s3_same_frame"
ARM = "T_B1-b-archived"
SEED = 7
RELATIONS = ("nested", "overlapping", "touching", "apart")
COLUMNS = ("common_frames", "common_share", "share_nested", "share_overlapping", "share_touching", "share_apart",
           "centroid_distance_m", "box_gap_m", "pixel_ratio", "offset_spread_m", "frame_cosine", "mean_cosine",
           "fragments_smaller", "fragments_larger")
LOGGED = ("common_frames", "centroid_distance_m", "box_gap_m", "offset_spread_m", "fragments_smaller", "fragments_larger")
REACH_MIN, PRECISION_MIN = 0.88, 0.5        # the CF lines of the P2-03c ruling
MERGE_COSINE_MIN = 0.6
JUMP_M = 1.0
EVALUATIONS = ("first", "last")
SCOPES = ("oo", "mo", "mm", "ox", "mx", "xx")


# --------------------------------------------------------------------------
# one house
# --------------------------------------------------------------------------

class Snapshot:
    """The live records of one repair tick, read before the tick's edits."""

    def __init__(self, tick: int, ledger: Any, pieces: set, house: "House") -> None:
        self.tick, self.pieces, self.house = tick, pieces, house
        self.keys = {rid: sorted(record.keys) for rid, record in ledger.records.items()}
        self._frames: dict[str, dict[str, list[int]]] = {}
        self._mean: dict[str, np.ndarray] = {}
        self._scope: dict[str, str] = {}
        self._jump: dict[str, float] = {}

    def frames(self, rid: str) -> dict[str, list[int]]:
        """Frame digest -> the rows (house fragment table) of the record's fragments there."""

        if rid not in self._frames:
            out: dict[str, list[int]] = {}
            for key in self.keys[rid]:
                out.setdefault(key.split("|", 1)[0], []).append(self.house.row[key])
            self._frames[rid] = out
        return self._frames[rid]

    def mean(self, rid: str) -> np.ndarray:
        if rid not in self._mean:
            rows = [self.house.row[key] for key in self.keys[rid]]
            self._mean[rid] = unit(self.house.cp[rows].mean(axis=0))
        return self._mean[rid]

    def scope(self, rid: str) -> str:
        if rid not in self._scope:
            self._scope[rid] = self.house.m1.record_scope(self.keys[rid], self.house.labels)
        return self._scope[rid]

    def jump(self, rid: str) -> float:
        """The largest distance between the centroids of two consecutive views of the record."""

        if rid not in self._jump:
            rows = sorted((self.house.tick[row], row) for row in (self.house.row[key] for key in self.keys[rid]))
            points = self.house.centroid[[row for _, row in rows]]
            self._jump[rid] = float(np.linalg.norm(np.diff(points, axis=0), axis=1).max()) if len(rows) > 1 else 0.0
        return self._jump[rid]

    def pairs(self) -> set[tuple[str, str]]:
        owners: dict[str, set[str]] = {}
        for rid, keys in self.keys.items():
            for key in keys:
                owners.setdefault(key.split("|", 1)[0], set()).add(rid)
        groups = {tuple(sorted(group)) for group in owners.values() if len(group) > 1}
        return {pair for group in groups for pair in combinations(group, 2)}


def unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector


def box_gap(low_a: np.ndarray, high_a: np.ndarray, low_b: np.ndarray, high_b: np.ndarray) -> float:
    """The distance between two axis-aligned boxes (0 when they meet)."""

    return float(np.linalg.norm(np.maximum(0.0, np.maximum(low_a - high_b, low_b - high_a))))


class House:
    """Per fragment of one episode: tick, centroid, box, pixels and crop descriptor; and the mask relations."""

    def __init__(self, keys: list[str], tick: np.ndarray, centroid: np.ndarray, low: np.ndarray, high: np.ndarray,
                 pixels: np.ndarray, cp: np.ndarray, relations: dict, labels: dict, m1: Any) -> None:
        self.row = {key: n for n, key in enumerate(keys)}
        self.fragment = [key.split("|", 1)[1] for key in keys]
        self.tick, self.centroid, self.low, self.high, self.pixels, self.cp = tick, centroid, low, high, pixels, cp
        self.relations, self.labels, self.m1 = relations, labels, m1

    def features(self, a: str, b: str, snapshot: Snapshot) -> list[float]:
        frames_a, frames_b = snapshot.frames(a), snapshot.frames(b)
        common = sorted(set(frames_a) & set(frames_b))
        shares = dict.fromkeys(RELATIONS, 0)
        distance, gap, ratio, cosine, offsets = [], [], [], [], []
        for digest in common:
            rows_a, rows_b = frames_a[digest], frames_b[digest]
            found = "apart"
            for x in rows_a:
                for y in rows_b:
                    one, two = sorted((self.fragment[x], self.fragment[y]))
                    relation = self.relations.get((digest, one, two), "apart")
                    if RELATIONS.index(relation) < RELATIONS.index(found):
                        found = relation
            shares[found] += 1
            x = max(rows_a, key=lambda row: (self.pixels[row], -row))   # each record's largest fragment of the frame
            y = max(rows_b, key=lambda row: (self.pixels[row], -row))
            offset = self.centroid[y] - self.centroid[x]
            offsets.append(offset)
            distance.append(float(np.linalg.norm(offset)))
            gap.append(box_gap(self.low[x], self.high[x], self.low[y], self.high[y]))
            ratio.append(min(self.pixels[x], self.pixels[y]) / max(self.pixels[x], self.pixels[y]))
            cosine.append(float(self.cp[x] @ self.cp[y]))
        n = len(common)
        spread = float(np.sqrt(((np.asarray(offsets) - np.mean(offsets, axis=0)) ** 2).sum(axis=1).mean())) if n > 1 else 0.0
        sizes = sorted((len(snapshot.keys[a]), len(snapshot.keys[b])))
        return [float(n), n / min(len(frames_a), len(frames_b)), *(shares[name] / n for name in RELATIONS),
                float(np.median(distance)), float(np.median(gap)), float(np.median(ratio)), spread,
                float(np.mean(cosine)), float(snapshot.mean(a) @ snapshot.mean(b)), float(sizes[0]), float(sizes[1])]


def house_task(task: dict[str, Any]) -> dict[str, Any]:
    import lean_s1_03_cache as cache_runner
    import p2_common as common
    from identity_revision import p2_03b_candidates as cands
    from identity_revision import p2_03b_revision as revision
    from identity_revision import p2_03b_side as side_files
    from identity_revision import p2_03c_reading as m1

    started = time.time()
    job, episode = Path(task["job"]), task["episode_id"]
    spec = common.load_json(job / "job_spec.json")
    history = common.load_json_gz(job / "history.json.gz")
    argv = spec["audit_argv"]
    cache = Path(argv[argv.index("--cache-root") + 1]) / episode
    common.refuse_paths([job, cache, spec["side_file"]], reader=READER)
    log = sorted(history["transaction_log"], key=lambda r: int(r["tick"]))
    side = side_files.read_side(Path(spec["side_file"]), front_end=task["front_end"], episode_id=episode)
    cp_row = {key: n for n, key in enumerate(side["keys"])}
    keys, ticks, centroid, low, high, pixels, cp = [], [], [], [], [], [], []
    relations: dict[tuple[str, str, str], str] = {}
    for record in log:
        tick, digest = int(record["tick"]), str(record["frame_digest"])
        frame = cache_runner.load_cache_frame(cache / f"{tick - 1:04d}{cache_runner.FRAME_FILE_SUFFIX}")
        if str(frame["frame_digest"]) != digest:
            raise ValueError(f"{episode}: cache frame {tick - 1} does not carry the digest of the history")
        fragments = frame["fragments"]
        if not fragments:
            continue
        masks = cache_runner.read_masks_file(cache / f"{tick - 1:04d}{cache_runner.MASK_FILE_SUFFIX}")["masks"]
        ids = [str(f["fragment_id"]) for f in fragments]
        relations.update(cands.frame_relations(digest, ids, masks))
        for fragment in fragments:
            key = f"{digest}|{fragment['fragment_id']}"
            keys.append(key)
            ticks.append(tick)
            centroid.append(fragment["centroid_m"])
            low.append(fragment["aabb_min_m"])
            high.append(fragment["aabb_max_m"])
            pixels.append(int(fragment["pixel_count"]))
            cp.append(side["CP"][cp_row[key]])
    house = House(keys, np.asarray(ticks), np.asarray(centroid, dtype=np.float64), np.asarray(low, dtype=np.float64),
                  np.asarray(high, dtype=np.float64), np.asarray(pixels), np.asarray(cp, dtype=np.float64), relations,
                  history["labels"], m1)

    repair_ticks = {int(item["tick"]) for item in common.load_json_gz(job / "decisions.json.gz")}
    recall = {int(k): v for k, v in history["recall_births"].items()}
    edits = {int(k): v for k, v in history["oracle_edits_by_tick"].items()}
    ledger = revision.CompactingLedger(history["labels"])
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    ever: set[tuple[str, str]] = set()
    previous: Snapshot | None = None
    previous_pairs: set[tuple[str, str]] = set()

    def evaluate(pair: tuple[str, str], snapshot: Snapshot) -> dict[str, Any]:
        a, b = pair
        return {"tick": snapshot.tick, "x": house.features(a, b, snapshot), "y": pair in snapshot.pieces,
                "scope": "".join(sorted((snapshot.scope(a), snapshot.scope(b)))),
                "jump": max(snapshot.jump(a), snapshot.jump(b))}

    for record in log:
        tick = int(record["tick"])
        ledger.apply_log_record(record, recall=recall.get(tick))
        if tick in repair_ticks:
            pieces = m1.piece_pairs(ledger)
            snapshot = Snapshot(tick, ledger, pieces, house)
            pairs = snapshot.pairs()
            if not pieces <= pairs:
                raise ValueError(f"{episode}: a piece pair of tick {tick} shares no frame")
            ever |= pieces
            for pair in previous_pairs - pairs:      # the pair ended: its last evaluation is the tick before
                rows[pair]["last"] = evaluate(pair, previous)
            for pair in pairs - previous_pairs:
                rows.setdefault(pair, {})
                if "first" not in rows[pair]:
                    rows[pair]["first"] = evaluate(pair, snapshot)
            previous, previous_pairs = snapshot, pairs
        for edit in edits.get(tick, ()):
            if edit["kind"] == "split":
                ledger.apply_split(tick, str(edit["closed"]), edit["successors"])
            else:
                ledger.apply_merge(tick, str(edit["canonical"]), [str(s) for s in edit["sources"]])
        ledger.close_tick(tick)
    for pair in previous_pairs:
        rows[pair]["last"] = evaluate(pair, previous)
    order = sorted(rows)
    m1_file = Path(task["m1_job"]) / "m1_job.json"
    out: dict[str, Any] = {
        "episode_id": episode, "position": task["position"], "frames": len(log), "repair_ticks": len(repair_ticks),
        "pairs": len(order), "piece_pairs": len(ever), "m1_pairs": int(common.load_json(m1_file)["reading"]["cf"]["pairs"]),
        "ever": np.asarray([pair in ever for pair in order], dtype=bool), "seconds": 0.0}
    for name in EVALUATIONS:
        out[name] = {"x": np.asarray([rows[pair][name]["x"] for pair in order], dtype=np.float32),
                     "y": np.asarray([rows[pair][name]["y"] for pair in order], dtype=bool),
                     "scope": np.asarray([SCOPES.index(rows[pair][name]["scope"]) for pair in order], dtype=np.int8),
                     "jump": np.asarray([rows[pair][name]["jump"] for pair in order], dtype=np.float32)}
    out["seconds"] = round(time.time() - started, 1)
    return out


# --------------------------------------------------------------------------
# probe and lines
# --------------------------------------------------------------------------

def transform(x: np.ndarray) -> np.ndarray:
    out = np.array(x, dtype=np.float64)
    for name in LOGGED:
        out[:, COLUMNS.index(name)] = np.log1p(out[:, COLUMNS.index(name)])
    return out


def fit_scores(x_fit: np.ndarray, y_fit: np.ndarray, x_score: np.ndarray, *, hidden: int | None, epochs: int) -> np.ndarray:
    """Scores of ``x_score`` from a probe fitted on ``x_fit``: a perceptron with two hidden layers, or a logistic
    regression when ``hidden`` is None.  Fixed seed; plain binary cross-entropy."""

    import torch

    torch.manual_seed(SEED)
    mean, deviation = x_fit.mean(axis=0), x_fit.std(axis=0) + 1e-6
    a = torch.tensor((x_fit - mean) / deviation, dtype=torch.float32)
    t = torch.tensor(y_fit, dtype=torch.float32)
    width = a.shape[1]
    model = torch.nn.Linear(width, 1) if hidden is None else torch.nn.Sequential(
        torch.nn.Linear(width, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, 1))
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss = torch.nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(SEED)
    for _ in range(epochs):
        order = torch.randperm(a.shape[0], generator=generator)
        for start in range(0, a.shape[0], 4096):
            batch = order[start:start + 4096]
            optimiser.zero_grad()
            loss(model(a[batch]).squeeze(1), t[batch]).backward()
            optimiser.step()
    with torch.no_grad():
        return model(torch.tensor((x_score - mean) / deviation, dtype=torch.float32)).squeeze(1).numpy().astype(np.float64)


def auc(scores: np.ndarray, y: np.ndarray) -> float | None:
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


def lines(scores: np.ndarray, y: np.ndarray, scope: np.ndarray, denominator: int) -> dict[str, Any]:
    """Precision and reach over every threshold of the scores.  Reach = accepted positive rows / ``denominator``."""

    order = np.argsort(-scores, kind="mergesort")
    ranked, hits = scores[order], np.cumsum(y[order])
    last = np.r_[np.flatnonzero(ranked[1:] != ranked[:-1]), len(ranked) - 1]   # the last row of each distinct score
    accepted = last + 1
    precision, reach = hits[last] / accepted, hits[last] / denominator
    out: dict[str, Any] = {"auc": auc(scores, y),
                           "average_precision": float(np.sum(np.diff(np.r_[0.0, hits[last] / max(int(y.sum()), 1)]) * precision))}
    far = np.flatnonzero(reach >= REACH_MIN)
    out["reach_reachable"] = bool(far.size)
    if far.size:
        best = far[np.argmax(precision[far])]
        taken = order[:accepted[best]]
        xx = scope[taken] == SCOPES.index("xx")
        out["at_reach"] = {"threshold": float(ranked[last[best]]), "accepted": int(accepted[best]), "precision": float(precision[best]),
                           "reach": float(reach[best]), "precision_among_xx": float(y[taken][xx].mean()) if xx.any() else None,
                           "accepted_negative_by_scope": {name: int(((scope[taken] == n) & ~y[taken]).sum())
                                                          for n, name in enumerate(SCOPES)}}
    sure = np.flatnonzero(precision >= PRECISION_MIN)
    out["reach_at_precision"] = float(reach[sure].max()) if sure.size else 0.0
    out["met"] = bool(np.any((reach >= REACH_MIN) & (precision >= PRECISION_MIN)))
    return out


def rule(mask: np.ndarray, y: np.ndarray, scope: np.ndarray, denominator: int) -> dict[str, Any]:
    accepted = int(mask.sum())
    return {"accepted": accepted, "positive": int(y[mask].sum()), "precision": float(y[mask].mean()) if accepted else None,
            "reach": float(y[mask].sum() / denominator),
            "scope": {name: int((scope[mask] == n).sum()) for n, name in enumerate(SCOPES)}}


def reading(evaluations: dict[str, Any]) -> str:
    """The outcome registered before the run."""

    last, first = evaluations["last"]["mlp"]["met"], evaluations["first"]["mlp"]["met"]
    if not last:
        return "not separable"
    return "separable" if first else "separable at the bound"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--front-end", required=True)
    parser.add_argument("--entry-dir", default=str(HERE.parent), help="the ops/p2 directory of the released checkout")
    parser.add_argument("--out", default="/root/autodl-tmp/p2_runs/p2-03b")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--houses", type=int, default=None, help="only the first N houses (trial; the rule is not read)")
    parser.add_argument("--write", required=True)
    args = parser.parse_args(argv)
    target = Path(args.write)
    if target.exists():
        print(f"[{READER}] refused: {target} exists")
        return 2
    sys.path.insert(0, args.entry_dir)
    import p2_common as common   # puts src/ and ops/vsmt/ of the released checkout on sys.path
    import p2_02_replay as replay
    import torch

    torch.set_num_threads(max(1, args.workers))
    front, out = args.front_end, Path(args.out)
    root = out / "jobs" / "revision" / front / "p2_dev"
    episodes = sorted(path.name for path in root.iterdir() if path.is_dir())
    tasks = []
    for position, episode in enumerate(episodes):
        job = root / episode / f"s{SEED}" / ARM
        m1_job = out / "jobs" / "p2_03c_m1" / front / "p2_dev" / episode / f"s{SEED}" / ARM
        for path in (job, m1_job):
            if replay.job_state(path) != "done":
                raise common.EntryRefusal(f"{path} is {replay.job_state(path)}, not done")
        tasks.append({"job": str(job), "m1_job": str(m1_job), "episode_id": episode, "position": position, "front_end": front})
    common.refuse_paths([task["job"] for task in tasks], reader=READER)
    trial = args.houses is not None
    if trial:
        tasks = tasks[:args.houses]
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        houses = []
        for house in pool.map(house_task, tasks, chunksize=1):
            houses.append(house)
            print(f"[{READER}] {house['episode_id']}: pairs {house['pairs']}, piece pairs {house['piece_pairs']} "
                  f"(M1 {house['m1_pairs']}), {house['seconds']} s [{len(houses)}/{len(tasks)}]", flush=True)
    print(f"[{READER}] {len(houses)} houses read in {time.time() - started:.1f} s on {args.workers} workers", flush=True)

    check = {"piece_pairs": sum(h["piece_pairs"] for h in houses), "m1_pairs": sum(h["m1_pairs"] for h in houses),
             "houses": len(houses), "houses_equal": sum(h["piece_pairs"] == h["m1_pairs"] for h in houses)}
    check["passed"] = check["houses_equal"] == check["houses"]
    denominator = check["piece_pairs"]
    position = np.concatenate([np.full(h["pairs"], h["position"]) for h in houses])
    evaluations: dict[str, Any] = {}
    for name in EVALUATIONS:
        x = transform(np.concatenate([h[name]["x"] for h in houses]))
        y = np.concatenate([h[name]["y"] for h in houses])
        scope = np.concatenate([h[name]["scope"] for h in houses])
        jump = np.concatenate([h[name]["jump"] for h in houses])
        cell: dict[str, Any] = {"rows": int(len(y)), "positive": int(y.sum()),
                                "scope": {s: int((scope == n).sum()) for n, s in enumerate(SCOPES)},
                                "positive_with_jump_above_1m": float((jump[y] > JUMP_M).mean()) if y.any() else None}
        raw = np.concatenate([h[name]["x"] for h in houses]).astype(np.float64)
        meeting = raw[:, COLUMNS.index("share_apart")] < 1.0
        cell["cf_rule"] = rule(meeting, y, scope, denominator)
        cell["cf_rule_with_cosine"] = rule(meeting & (raw[:, COLUMNS.index("mean_cosine")] >= MERGE_COSINE_MIN), y, scope, denominator)
        cell["every_pair"] = rule(np.ones(len(y), dtype=bool), y, scope, denominator)
        cell["columns"] = {column: auc(raw[:, n], y) for n, column in enumerate(COLUMNS)}
        if len(houses) > 1 and y.any():
            even = position % 2 == 0
            for probe, hidden, epochs in (("mlp", 32, 30), ("logistic", None, 30)):
                scores = np.empty(len(y), dtype=np.float64)
                for held in (even, ~even):
                    scores[held] = fit_scores(x[~held], y[~held], x[held], hidden=hidden, epochs=epochs)
                cell[probe] = lines(scores, y, scope, denominator)
                print(f"[{READER}] {name} {probe}: rows {len(y)} positive {int(y.sum())} auc {cell[probe]['auc']} "
                      f"reach at precision {PRECISION_MIN}: {cell[probe]['reach_at_precision']:.4f}; "
                      f"at reach: {cell[probe].get('at_reach')}", flush=True)
        evaluations[name] = cell
    called = check["passed"] and not trial and all("mlp" in evaluations[name] for name in EVALUATIONS)
    body = {"reading": "P2-S3 CR, same-frame separability of record pairs on P2-dev (read-only)",
            "code": common.code_state(Path(args.entry_dir).resolve().parents[1]), "script_sha256": common.file_sha256(HERE),
            "written_utc": common.utc_now(), "front_end": front, "arm": ARM, "seed": SEED, "trial": trial,
            "columns": list(COLUMNS), "logged": list(LOGGED), "lines": {"reach": REACH_MIN, "precision": PRECISION_MIN},
            "check": check, "denominator": denominator,
            "houses": [{k: h[k] for k in ("episode_id", "position", "frames", "repair_ticks", "pairs", "piece_pairs", "m1_pairs", "seconds")}
                       for h in houses],
            "evaluations": evaluations, "outcome": reading(evaluations) if called else None}
    target.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")
    print(f"[{READER}] check {check}; outcome {body['outcome']}; wrote {target}", flush=True)
    return 0 if called or trial else 3


if __name__ == "__main__":
    sys.exit(main())
