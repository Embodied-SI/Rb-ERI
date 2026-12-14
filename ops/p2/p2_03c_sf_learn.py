#!/usr/bin/env python3
"""P2-S3 SF-L: offline learnability of same-frame MERGE on SAM 2.1 (entry; rules in ``identity_revision.p2_03c_sf_learn``).

Registered in docs/DECISIONS.md, "Proposal: SF-L, offline learnability of same-frame MERGE on SAM 2.1" (approved
2026-12-15: Q1 precision >= 0.5 and reach >= 0.30, Q2 ``together`` rows, Q3 offline first).  Planned: reviewed by
the user before any run (D-059); the run needs a separate release.  Training houses only (P2-dev, seed 7); no
closed-loop job; every input path passes ``refuse_paths``.

Subcommands, in order (``--work`` holds every output)::

  inventory   the 58 stored ``together`` jobs of the trial: receipt succeeded, the episodes equal the P2-dev list;
              writes inventory.json (episodes, receipt digests, candidate file sizes, largest first)
  table       one table per house (``tables/<episode>.npz`` then ``tables/<episode>.json``, the json last as the
              marker): replays the ledger, reads candidates and labels one tick at a time, writes the row and
              pair columns of every labelled first-pass MERGE row; a house with a complete marker is skipped;
              ``--only`` runs named houses (the memory measurement on the largest house before the pool is sized)
  read        trains the three heads on each training half (6 units on ``--workers`` processes), applies the
              training-half threshold to the held-out half, writes reading.json; ``--export`` also writes
              results/p2_03c_sf_learn_sam2_<commit7>.json (refused on a dirty checkout)

Example::

  python3.12 -X utf8 ops/p2/p2_03c_sf_learn.py inventory --work /root/autodl-tmp/p2-03c-2/s3/sf_learn
  python3.12 -X utf8 ops/p2/p2_03c_sf_learn.py table --work ... --workers 1 --only procthor10k-0.1.2-train-07306
  python3.12 -X utf8 ops/p2/p2_03c_sf_learn.py table --work ... --workers 8
  python3.12 -X utf8 ops/p2/p2_03c_sf_learn.py read --work ... --workers 2 --export

  reading.json (abridged):
  {"check": {"houses": 58, "houses_equal": 58, "rows": 10375498, "positives": 17994, "passed": true},
   "heads": {"sf": {"thresholds": {"0": 0.41, "1": 0.38}, "auc": 0.97,
                    "operating_point": {"accepted": 21012, "positive": 10630, "precision": 0.506, "pairs": 9120,
                                        "accepted_pairs": 3010, "reach": 0.330, ...},
                    "line": "learnable", ...}, "stored": {...}, "probe": {...}},
   "outcome": "learnable"}

Exit codes: 0 done (``read``: outcome called); 2 refused; 3 ``read`` wrote a reading whose outcome is not called
(the count check failed).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)

from identity_revision import p2_03c_sf_learn as rules  # noqa: E402

READER = "p2_03c_sf_learn"
TRIAL_ROOT = "/root/autodl-tmp/p2-03c-2/s3/together_trial_58"
OUT = "/root/autodl-tmp/p2_runs/p2-03b"
JOB_FILES = ("job_spec.json", "receipt.json", "p2_job.json", "candidates.json.gz", "labels.json.gz",
             "decisions.json.gz", "history.json.gz")
ARRAYS = ("x_row", "x_pair", "y", "tick", "pair", "symptom", "near", "scope", "many")
MIN_FREE_GIB = 10.0


def job_dir(trial_root: Path, episode: str) -> Path:
    return trial_root / "jobs" / episode / rules.RULE


def p2_dev(out: Path) -> list[str]:
    root = out / "jobs" / "revision" / rules.FRONT_END / "p2_dev"
    return sorted(p.name for p in root.iterdir() if p.is_dir())


def peak_rss_mib() -> float | None:
    try:
        import resource
    except ImportError:  # not on Linux (the tests on Windows)
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def free_gib(path: Path) -> float:
    return shutil.disk_usage(path).free / common.GIB


# --------------------------------------------------------------------------
# inventory
# --------------------------------------------------------------------------

def cmd_inventory(args: argparse.Namespace) -> int:
    trial_root, work = Path(args.trial_root), Path(args.work)
    episodes = sorted(p.name for p in (trial_root / "jobs").iterdir() if (p / rules.RULE).is_dir())
    listed = p2_dev(Path(args.out))
    if episodes != listed or len(episodes) != rules.HOUSES:
        raise common.EntryRefusal(f"trial houses {len(episodes)} differ from the P2-dev list {len(listed)} "
                                  f"or from {rules.HOUSES}")
    common.refuse_paths([job_dir(trial_root, e) for e in episodes], reader=READER)
    houses = []
    for episode in episodes:
        job = job_dir(trial_root, episode)
        missing = [name for name in JOB_FILES if not (job / name).is_file()]
        if missing:
            raise common.EntryRefusal(f"{job}: missing {missing}")
        receipt = common.load_json(job / "receipt.json")
        spec = common.load_json(job / "job_spec.json")
        if receipt.get("status") != "succeeded" or (spec.get("trial") or {}).get("rule") != rules.RULE \
                or spec.get("arm") != "T_CR" or spec.get("split") != "train" or spec.get("front_end") != rules.FRONT_END \
                or int(spec.get("seed")) != rules.SEED:
            raise common.EntryRefusal(f"{job}: not a succeeded {rules.RULE} trial job of {rules.FRONT_END} seed {rules.SEED}")
        houses.append({"episode_id": episode, "receipt_sha256": common.file_sha256(job / "receipt.json"),
                       "candidates_bytes": (job / "candidates.json.gz").stat().st_size,
                       "frames": receipt.get("frames"), "peak_rss_mib_of_the_job": receipt.get("peak_rss_mib")})
    body = {"schema_version": rules.SCHEMA_VERSION, "reader": READER, "written_utc": common.utc_now(),
            "code": common.code_state(), "script_sha256": common.file_sha256(HERE),
            "rules_sha256": common.file_sha256(Path(rules.__file__)), "protocol": rules.protocol_constants(),
            "trial_root": str(trial_root), "episodes": episodes, "houses": houses,
            "largest_first": [h["episode_id"] for h in sorted(houses, key=lambda h: -h["candidates_bytes"])]}
    common.write_json(work / "inventory.json", body)
    total = sum(h["candidates_bytes"] for h in houses) / common.GIB
    print(f"[{READER}] {len(houses)} houses, candidates {total:.1f} GiB compressed; largest "
          f"{body['largest_first'][0]} ({houses[episodes.index(body['largest_first'][0])]['candidates_bytes'] / common.GIB:.2f} GiB)")
    return 0


def load_inventory(work: Path) -> dict[str, Any]:
    path = work / "inventory.json"
    if not path.is_file():
        raise common.EntryRefusal(f"{path} is missing: run inventory first")
    inventory = common.load_json(path)
    if inventory["protocol"] != rules.protocol_constants():
        raise common.EntryRefusal("inventory of another protocol")
    return inventory


# --------------------------------------------------------------------------
# table: one house
# --------------------------------------------------------------------------

def fragment_table(spec: dict[str, Any], log: list[dict[str, Any]], history: dict[str, Any], episode: str) -> Any:
    """The house fragment table of ``p2_03c_s3_same_frame.house_task`` (``d77c8e9``), built the same way: per
    fragment of every frame its tick, centroid, box, pixels and crop descriptor ``C·P``, and the mask relations."""

    import lean_s1_03_cache as cache_runner
    import p2_03c_s3_same_frame as same_frame
    from identity_revision import p2_03b_candidates as cands
    from identity_revision import p2_03b_side as side_files
    from identity_revision import p2_03c_reading as m1

    argv = spec["audit_argv"]
    cache = Path(argv[argv.index("--cache-root") + 1]) / episode
    common.refuse_paths([cache, spec["side_file"]], reader=READER)
    side = side_files.read_side(Path(spec["side_file"]), front_end=rules.FRONT_END, episode_id=episode)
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
        relations.update(cands.frame_relations(digest, [str(f["fragment_id"]) for f in fragments], masks))
        for fragment in fragments:
            key = f"{digest}|{fragment['fragment_id']}"
            keys.append(key)
            ticks.append(tick)
            centroid.append(fragment["centroid_m"])
            low.append(fragment["aabb_min_m"])
            high.append(fragment["aabb_max_m"])
            pixels.append(int(fragment["pixel_count"]))
            cp.append(side["CP"][cp_row[key]])
    return same_frame.House(keys, np.asarray(ticks), np.asarray(centroid, dtype=np.float64),
                            np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64), np.asarray(pixels),
                            np.asarray(cp, dtype=np.float64), relations, history["labels"], m1)


class PairColumns:
    """The pair columns of a record pair at a snapshot, cached across ticks while neither record's keys change."""

    def __init__(self, house: Any) -> None:
        self.house = house
        self.cache: dict[tuple[str, str], tuple[Any, Any, np.ndarray]] = {}
        self.counts = Counter()

    def __call__(self, a: str, b: str, snapshot: Any, signature: dict[str, Any]) -> np.ndarray:
        if a not in snapshot.keys or b not in snapshot.keys:
            self.counts["unavailable"] += 1
            return np.asarray(rules.pair_values(None, common=False, record_level=None), dtype=np.float32)
        for rid in (a, b):
            if rid not in signature:
                signature[rid] = (len(snapshot.keys[rid]), hash(tuple(snapshot.keys[rid])))
        pair = (a, b) if a < b else (b, a)
        hit = self.cache.get(pair)
        if hit is not None and hit[0] == signature[pair[0]] and hit[1] == signature[pair[1]]:
            self.counts["cached"] += 1
            return hit[2]
        common_frame = bool(set(snapshot.frames(a)) & set(snapshot.frames(b)))
        if common_frame:
            values = rules.pair_values(self.house.features(pair[0], pair[1], snapshot), common=True, record_level=())
        else:
            sizes = sorted((len(snapshot.keys[a]), len(snapshot.keys[b])))
            values = rules.pair_values(None, common=False,
                                       record_level=(float(snapshot.mean(a) @ snapshot.mean(b)), sizes[0], sizes[1]))
            self.counts["no_common_frame"] += 1
        out = np.asarray(values, dtype=np.float32)
        self.cache[pair] = (signature[pair[0]], signature[pair[1]], out)
        return out


def house_table(task: dict[str, Any]) -> dict[str, Any]:
    import p2_03c_s3_same_frame as same_frame
    from identity_revision import p2_03b_revision as revision

    started = time.time()
    job, episode, tables = Path(task["job"]), task["episode_id"], Path(task["tables"])
    spec = common.load_json(job / "job_spec.json")
    history = common.load_json_gz(job / "history.json.gz")
    log = sorted(history["transaction_log"], key=lambda r: int(r["tick"]))
    ticks = [int(r["tick"]) for r in log]
    if len(set(ticks)) != len(ticks):
        raise ValueError(f"{episode}: more than one log record in a tick (the replay reads one frame per tick)")
    house = fragment_table(spec, log, history, episode)
    counts_of_trial = common.load_json(job / "p2_job.json")["observer"]["summary"]["counts"]
    executed = [cid for entry in common.load_json_gz(job / "decisions.json.gz") for cid in entry["executed"]
                if cid.split("|")[1] == "merge"]
    survivors = Counter(cid.split("|")[2] for cid in executed)  # the older record, as the trial counts them
    many = {rid for rid, n in survivors.items() if n >= rules.MANY_MERGES}
    recall = {int(k): v for k, v in history["recall_births"].items()}
    edits = {int(k): v for k, v in history["oracle_edits_by_tick"].items()}
    ledger = revision.CompactingLedger(history["labels"])
    columns = PairColumns(house)
    pair_index: dict[tuple[str, str], int] = {}
    chunks: dict[str, list[np.ndarray]] = {name: [] for name in ARRAYS}
    counts = Counter()
    seen: set[int] = set()
    with gzip.open(job / "candidates.json.gz", "rt", encoding="utf-8") as cand_file, \
            gzip.open(job / "labels.json.gz", "rt", encoding="utf-8") as label_file:
        candidates, labels_of = rules.iter_json_list(cand_file), rules.iter_json_list(label_file)
        pending, pending_label = next(candidates, None), next(labels_of, None)
        for record in log:
            tick = int(record["tick"])
            ledger.apply_log_record(record, recall=recall.get(tick))
            while pending is not None and int(pending["tick"]) == tick:
                merge_rows = [row for row in pending["candidates"] if row["type"] == "merge"]
                if tick in seen:  # a second pass of the tick: its rows carry no label in labels.json.gz
                    counts["second_pass_rows"] += len(merge_rows)
                else:
                    seen.add(tick)
                    labels = None
                    if pending_label is not None and int(pending_label["tick"]) == tick:
                        labels, pending_label = pending_label["labels"], next(labels_of, None)
                    snapshot = same_frame.Snapshot(tick, ledger, set(), house)
                    signature: dict[str, Any] = {}
                    rows = {name: [] for name in ARRAYS}
                    for row in merge_rows:
                        label = None if labels is None else labels.get(row["candidate_id"])
                        if label is None:
                            counts["unlabelled_rows"] += 1
                            continue
                        older, younger = (str(r) for r in row["records"])
                        pair = (older, younger) if older < younger else (younger, older)
                        symptoms = list(row["symptoms"])
                        x_pair = columns(older, younger, snapshot, signature)
                        if rules.RULE in symptoms and x_pair[rules.PAIR_COLUMNS.index("pair_no_common_frame")] == 1.0:
                            counts["together_without_common_frame"] += 1
                        live = older in snapshot.keys and younger in snapshot.keys
                        scope = "".join(sorted((snapshot.scope(older), snapshot.scope(younger)))) if live else None
                        rows["x_row"].append(rules.row_values(row))
                        rows["x_pair"].append(x_pair)
                        rows["y"].append(bool(label["positive"]))
                        rows["tick"].append(tick)
                        rows["pair"].append(pair_index.setdefault(pair, len(pair_index)))
                        rows["symptom"].append(rules.symptom_code(symptoms))
                        rows["near"].append(rules.offered_near(symptoms, row["features"]["centroid_distance_m"]))
                        rows["scope"].append(rules.SCOPES.index(scope) if scope is not None else -1)
                        rows["many"].append(older in many or younger in many)
                    if rows["y"]:
                        for name, dtype in (("x_row", np.float32), ("x_pair", np.float32), ("y", bool), ("tick", np.int32),
                                            ("pair", np.int32), ("symptom", np.int8), ("near", bool), ("scope", np.int8),
                                            ("many", bool)):
                            chunks[name].append(np.asarray(rows[name], dtype=dtype))
                pending = next(candidates, None)
            for edit in edits.get(tick, ()):
                if edit["kind"] == "split":
                    ledger.apply_split(tick, str(edit["closed"]), edit["successors"])
                else:
                    ledger.apply_merge(tick, str(edit["canonical"]), [str(s) for s in edit["sources"]])
            ledger.close_tick(tick)
        if pending is not None or pending_label is not None:
            raise ValueError(f"{episode}: a candidate or label tick has no log record "
                             f"({None if pending is None else pending['tick']}, "
                             f"{None if pending_label is None else pending_label['tick']})")
    widths = {"x_row": len(rules.ROW_COLUMNS), "x_pair": len(rules.PAIR_COLUMNS)}
    arrays = {name: (np.concatenate(parts) if parts else
                     np.zeros((0, widths[name]) if name in widths else 0,
                              dtype=np.float32 if name in widths else np.int32))
              for name, parts in chunks.items()}
    target = tables / f"{episode}.npz"
    temporary = tables / f"{episode}.tmp{os.getpid()}.npz"
    np.savez(temporary, **arrays)
    os.replace(temporary, target)
    y = arrays["y"]
    summary = {"episode_id": episode, "position": task["position"], "rows": int(len(y)), "positives": int(y.sum()),
               "trial_rows": int(counts_of_trial.get("rows:registered:merge", 0)),
               "trial_positives": int(counts_of_trial.get("positive:registered:merge", 0)),
               "pairs": len(pair_index), "positive_pairs": int(np.unique(arrays["pair"][y]).size),
               "counts": dict(counts), "pair_columns": dict(columns.counts),
               "executed_first_pass_merges": len(executed), "survivors_with_many_merges": len(many),
               "merge_edits_replayed": sum(1 for v in edits.values() for e in v if e["kind"] != "split"),
               "npz_sha256": common.file_sha256(target), "seconds": round(time.time() - started, 1),
               "peak_rss_mib": peak_rss_mib()}
    common.write_json(tables / f"{episode}.json", summary)
    return summary


def cmd_table(args: argparse.Namespace) -> int:
    work, trial_root = Path(args.work), Path(args.trial_root)
    inventory = load_inventory(work)
    tables = work / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    if free_gib(work) < args.min_free_gib:
        raise common.EntryRefusal(f"{free_gib(work):.1f} GiB free under {work}, below {args.min_free_gib}")
    chosen = inventory["largest_first"] if not args.only else args.only
    unknown = [e for e in chosen if e not in inventory["episodes"]]
    if unknown:
        raise common.EntryRefusal(f"not in the inventory: {unknown}")
    for item in inventory["houses"]:
        if common.file_sha256(job_dir(trial_root, item["episode_id"]) / "receipt.json") != item["receipt_sha256"]:
            raise common.EntryRefusal(f"{item['episode_id']}: receipt differs from the inventory")
    todo = [e for e in chosen if not (tables / f"{e}.json").is_file()]
    tasks = [{"job": str(job_dir(trial_root, e)), "episode_id": e, "position": inventory["episodes"].index(e),
              "tables": str(tables)} for e in todo]
    info = common.resources()
    print(f"[{READER}] table: {len(tasks)} houses to build ({len(chosen) - len(todo)} done), {args.workers} workers; "
          f"vcpu {info.get('vcpu')}, memory {info.get('memory_bytes')}", flush=True)
    started, done, failed = time.time(), [], []
    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as pool:
        futures = {pool.submit(house_table, task): task["episode_id"] for task in tasks}
        for future in futures:
            episode = futures[future]
            try:
                summary = future.result()
            except Exception as exc:  # noqa: BLE001  (recorded per house; the other houses go on)
                failed.append({"episode_id": episode, "error": f"{type(exc).__name__}: {exc}"})
                print(f"[{READER}] {episode}: FAILED {type(exc).__name__}: {exc}", flush=True)
                continue
            done.append(summary)
            print(f"[{READER}] {episode}: rows {summary['rows']} (trial {summary['trial_rows']}), positives "
                  f"{summary['positives']} (trial {summary['trial_positives']}), {summary['seconds']} s, "
                  f"peak {summary['peak_rss_mib']} MiB [{len(done) + len(failed)}/{len(tasks)}]", flush=True)
    run = {"reader": READER, "written_utc": common.utc_now(), "code": common.code_state(),
           "script_sha256": common.file_sha256(HERE), "workers": {"requested": args.workers, "resources": info},
           "only": args.only, "built": [s["episode_id"] for s in done], "failed": failed,
           "wall_seconds": round(time.time() - started, 1)}
    common.write_json(work / f"table_run_{time.strftime('%Y%m%dT%H%M%S')}.json", run)
    print(f"[{READER}] built {len(done)}, failed {len(failed)} in {run['wall_seconds']} s", flush=True)
    return 0 if not failed else 1


# --------------------------------------------------------------------------
# read
# --------------------------------------------------------------------------

def load_house(tables: Path, episode: str, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    with np.load(tables / f"{episode}.npz") as data:
        return {name: data[name] for name in names}


def head_matrix(head: str, part: dict[str, np.ndarray], statistics: dict[str, Any] | None) -> np.ndarray:
    pieces = []
    if "row" in rules.HEADS[head]:
        pieces.append(part["x_row"].astype(np.float64))
    if "pair" in rules.HEADS[head]:
        transformed = rules.pair_transform(part["x_pair"])
        pieces.append(rules.standardise(transformed, statistics) if statistics is not None else transformed)
    return np.concatenate(pieces, axis=1)


def stack(tables: Path, episodes: list[str], positions: dict[str, int], names: tuple[str, ...]) -> dict[str, Any]:
    parts = [load_house(tables, e, names) for e in episodes]
    out = {name: np.concatenate([p[name] for p in parts]) for name in names}
    out["group"] = np.concatenate([positions[e] * 100_000 + p["tick"].astype(np.int64) for e, p in zip(episodes, parts)]) \
        if "tick" in names else None
    out["episodes"] = episodes
    out["rows_of"] = [len(p["y"]) for p in parts]
    return out


def train_unit(task: dict[str, Any]) -> dict[str, Any]:
    """One head on one training half: weights on ``fit``, epoch and threshold on ``select``; scores of ``select``
    and of the held-out houses (one house at a time)."""

    import torch

    from identity_revision import p2_03b_heads as heads_b
    from identity_revision import p2_03c_heads as heads_c

    started = time.time()
    head, tables, split = task["head"], Path(task["tables"]), task["split"]
    positions = task["positions"]
    names = ("x_row", "x_pair", "y", "tick")
    fit, select = (stack(tables, split[k], positions, names) for k in ("fit", "select"))
    fields = rules.head_fields(head)
    statistics = rules.standardiser(rules.pair_transform(fit["x_pair"])) if head != "probe" else None
    out: dict[str, Any] = {"head": head, "held": task["held"], "pair_statistics": statistics}
    if head == "probe":
        import p2_03c_s3_same_frame as same_frame

        torch.set_num_threads(1)
        x_fit = rules.pair_transform(fit["x_pair"])
        x_score = [rules.pair_transform(select["x_pair"])] + \
            [rules.pair_transform(load_house(tables, e, ("x_pair",))["x_pair"]) for e in split["held"]]
        sizes = [len(x) for x in x_score]
        scores = same_frame.fit_scores(x_fit, fit["y"], np.concatenate(x_score), hidden=rules.PROBE["hidden"],
                                       epochs=rules.PROBE["epochs"])
        cuts = np.cumsum(sizes)[:-1]
        select_scores, *held_scores = np.split(scores, cuts)
        out["payload"] = {"probe": dict(rules.PROBE), "fit_rows": int(len(fit["y"]))}
    else:
        def table_of(part: dict[str, Any]) -> dict[str, Any]:
            return {"fields": fields, "x": head_matrix(head, part, statistics), "y": part["y"].astype(np.float64),
                    "group": part["group"], "houses": part["episodes"]}

        payload = heads_c.train_tables(table_of(fit), table_of(select), head="merge", seed=rules.SEED,
                                       configuration=rules.CONFIGURATION, name=heads_c.seed_name("merge"))
        model = heads_b.build_head(len(fields), seed=payload["seed"], name=payload["seed_name"])
        heads_b._state_from_json(model, payload["state"])
        model.eval()
        torch.set_num_threads(1)

        def score(x: np.ndarray) -> np.ndarray:
            out_scores = np.empty(len(x), dtype=np.float64)
            with torch.no_grad():
                for start in range(0, len(x), heads_c.LOSS_CHUNK_ROWS):
                    chunk = heads_c.encoded_tensor(x[start:start + heads_c.LOSS_CHUNK_ROWS], payload["encoding"])
                    out_scores[start:start + len(chunk)] = torch.sigmoid(model(chunk).reshape(-1)).numpy()
            return out_scores

        select_scores = score(head_matrix(head, select, statistics))
        held_scores = [score(head_matrix(head, load_house(tables, e, ("x_row", "x_pair")), statistics)) for e in split["held"]]
        out["payload"] = payload
    threshold = rules.lowest_threshold(select_scores, select["y"])
    out.update({"threshold": threshold, "select_rows": int(len(select["y"])), "select_positives": int(select["y"].sum()),
                "select_operating": {"accepted": int((select_scores >= threshold).sum()) if threshold is not None else 0},
                "held_scores": {e: s for e, s in zip(split["held"], held_scores)},
                "seconds": round(time.time() - started, 1),
                "peak_rss_mib": peak_rss_mib()})
    return out


def cmd_read(args: argparse.Namespace) -> int:
    work = Path(args.work)
    inventory = load_inventory(work)
    tables = work / "tables"
    target = work / "reading.json"
    if target.exists():
        raise common.EntryRefusal(f"{target} exists: the reading is written once")
    episodes = inventory["episodes"]
    summaries = []
    for episode in episodes:
        marker = tables / f"{episode}.json"
        if not marker.is_file():
            raise common.EntryRefusal(f"{episode}: no table; run table first")
        summary = common.load_json(marker)
        if common.file_sha256(tables / f"{episode}.npz") != summary["npz_sha256"]:
            raise common.EntryRefusal(f"{episode}: table differs from its marker")
        summaries.append(summary)
    check = rules.tables_check(summaries)
    code = common.code_state()
    if args.export and code["dirty"] is not False:
        raise common.EntryRefusal("export refused: the checkout is dirty or unknown")
    export = common.ROOT / "results" / f"p2_03c_sf_learn_{rules.FRONT_END}_{str(code['commit'])[:7]}.json"
    if args.export and export.exists():
        raise common.EntryRefusal(f"{export} exists")
    positions = {e: n for n, e in enumerate(episodes)}
    split = rules.halves(episodes)
    units = [{"head": head, "held": held, "split": split[held], "positions": positions, "tables": str(tables)}
             for head in rules.HEADS for held in ("0", "1")]
    info = common.resources()
    print(f"[{READER}] read: check {check}; {len(units)} units on {args.workers} workers", flush=True)
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as pool:
        results = list(pool.map(train_unit, units))
    heads_dir = work / "heads"
    for result in results:
        common.write_json(heads_dir / f"{result['head']}_held{result['held']}.json",
                          {k: v for k, v in result.items() if k != "held_scores"})
        print(f"[{READER}] {result['head']} held {result['held']}: threshold {result['threshold']}, "
              f"{result['seconds']} s, peak {result['peak_rss_mib']} MiB", flush=True)
    data_parts = [load_house(tables, e, ("y", "pair", "scope", "symptom", "near", "many")) for e in episodes]
    data = {name: np.concatenate([p[name] for p in data_parts]) for name in ("y", "pair", "scope", "symptom", "near", "many")}
    data["house"] = np.concatenate([np.full(len(p["y"]), n, dtype=np.int64) for n, p in enumerate(data_parts)])
    data["pair"] = data["house"] * (1 << 32) + data["pair"].astype(np.int64)
    half_of_row = (data["house"] % 2).astype(np.int64)
    heads: dict[str, Any] = {}
    for head in rules.HEADS:
        scores = np.concatenate([next(r for r in results if r["head"] == head and r["held"] == str(positions[e] % 2))
                                 ["held_scores"][e] for e in episodes])
        thresholds = {str(held): next(r for r in results if r["head"] == head and r["held"] == str(held))["threshold"]
                      for held in (0, 1)}
        heads[head] = rules.evaluate(scores, thresholds, data, half_of_row, episodes)
        point = heads[head]["operating_point"]
        print(f"[{READER}] {head}: auc {heads[head]['auc']}, precision {point['precision']}, reach {point['reach']} "
              f"-> {heads[head]['line']}", flush=True)
    x_parts = [load_house(tables, e, ("x_row", "x_pair")) for e in episodes]
    columns = {}
    for name, width, names in (("x_row", len(rules.ROW_COLUMNS), rules.ROW_COLUMNS),
                               ("x_pair", len(rules.PAIR_COLUMNS), rules.PAIR_COLUMNS)):
        x = np.concatenate([p[name] for p in x_parts])
        columns.update({("pair:" if name == "x_pair" else "") + column: rules.auc(x[:, j], data["y"])
                        for j, column in enumerate(names)})
    body = {"schema_version": rules.SCHEMA_VERSION, "reading": "P2-S3 SF-L, offline learnability of same-frame MERGE "
            "on SAM 2.1 (training houses)", "code": code, "script_sha256": common.file_sha256(HERE),
            "rules_sha256": common.file_sha256(Path(rules.__file__)), "written_utc": common.utc_now(),
            "protocol": rules.protocol_constants(), "inventory_sha256": common.file_sha256(work / "inventory.json"),
            "check": check, "split": split, "workers": {"requested": args.workers, "resources": info},
            "houses": summaries, "heads": heads, "column_auc": columns,
            "units": [{k: v for k, v in r.items() if k not in ("held_scores", "payload")} for r in results],
            "wall_seconds": round(time.time() - started, 1),
            "outcome": rules.outcome(check, heads.get(rules.LINE_HEAD))}
    common.write_json(target, body)
    print(f"[{READER}] outcome {body['outcome']}; wrote {target}", flush=True)
    if args.export:
        common.write_json(export, body)
        print(f"[{READER}] exported {export}", flush=True)
    return 0 if body["outcome"] is not None else 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("inventory", "table", "read"):
        p = sub.add_parser(name)
        p.add_argument("--work", required=True)
        p.add_argument("--trial-root", default=TRIAL_ROOT)
        p.add_argument("--out", default=OUT, help="the P2-03b output tree (the P2-dev list)")
    sub.choices["table"].add_argument("--workers", type=int, required=True)
    sub.choices["table"].add_argument("--only", nargs="*", default=None)
    sub.choices["table"].add_argument("--min-free-gib", type=float, default=MIN_FREE_GIB)
    sub.choices["read"].add_argument("--workers", type=int, required=True)
    sub.choices["read"].add_argument("--export", action="store_true")
    args = parser.parse_args(argv)
    try:
        return {"inventory": cmd_inventory, "table": cmd_table, "read": cmd_read}[args.command](args)
    except common.EntryRefusal as exc:
        print(f"[{READER}] refused: {exc}", flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
