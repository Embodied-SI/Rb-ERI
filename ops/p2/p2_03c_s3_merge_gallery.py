#!/usr/bin/env python3
"""P2-S3 CR: pictures of where MERGE goes wrong on the selection houses (read-only diagnostic).

Asked for by the user on 2026-12-14.  Nothing runs in closed loop and nothing is trained; training-split houses
only.  For the selection run of the t1 heads it replays each job's stored history into the identity ledger
(``p2_02_errors.IdentityLedger``, as ``analyse_run`` does) and sorts MERGE outcomes into five kinds:

- ``never_offered_shared_frame``: at the end of the episode two records hold the same instance, no MERGE row ever
  paired the extra record with a record of its instance, and the two records have fragments in one frame;
- ``never_offered_apart``: the same, without a common frame (the pair fails the cosine or the centroid condition);
- ``offered_refused``: the same, but a MERGE row paired them at some pass and the head refused it;
- ``wrong_merge``: a MERGE the head executed whose label is not positive, counted apart as two objects (both sides
  have an in-scope strict majority and they differ) or a side out of scope (structure, or no majority);
- ``right_merge``: a MERGE the head executed whose label is positive (for contrast).

It writes ``manifest.json`` (counts over all selection houses, and the chosen examples) and, for the examples of
the houses with the most needed MERGEs, two PNG tiles each: left a frame with the fragments of record A in red,
right a frame with those of record B in blue.  For a pair with a common frame both tiles are that frame; otherwise
each tile is the frame in which the record's fragments of its own object cover the most pixels.

Example::

  python3.12 p2_03c_s3_merge_gallery.py --front-end sam2 --entry-dir /root/Rb-ERI-p203c-a/ops/p2 \
      --write-dir /root/autodl-tmp/p2-03c-2/s3/merge_gallery_sam2

  manifest.json: {"totals": {"needed": 1203, "never_offered_shared_frame": 640, ...},
                  "examples": [{"kind": "never_offered_shared_frame", "house": "...-00089", "instance": "Bed|4|0|0",
                                "a": {"record": "73fceea5", "keys": 174}, "b": {"record": "855141f4", "keys": 19},
                                "shared_frames": 12, "tiles": ["00089_nosf_0_left.png", "00089_nosf_0_right.png"]}]}
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve()
READER = "p2_03c_s3_merge_gallery"
KINDS = ("never_offered_shared_frame", "never_offered_apart", "offered_refused", "wrong_merge", "right_merge")
SHORT = {"never_offered_shared_frame": "nosf", "never_offered_apart": "noap", "offered_refused": "offr",
         "wrong_merge": "wrong", "right_merge": "right"}
RED, BLUE = (230, 40, 40), (40, 90, 235)
VIEWS_PER_RECORD = 12
SCALE = 3


def digest_of(key: str) -> str:
    return key.split("|", 1)[0]


def replay(history: dict[str, Any], errors: Any, watch: dict[int, set[str]]) -> tuple[Any, dict[int, dict[str, Any]]]:
    """The ledger at the end of the episode and, per watched tick, the keys and counts of the watched records as
    they are after the tick's transaction and before its edits."""

    ledger = errors.IdentityLedger(history["labels"])
    recall = {int(k): v for k, v in history["recall_births"].items()}
    edits = {int(k): v for k, v in history["oracle_edits_by_tick"].items()}
    seen: dict[int, dict[str, Any]] = {}
    for record in sorted(history["transaction_log"], key=lambda r: int(r["tick"])):
        tick = int(record["tick"])
        ledger.apply_log_record(record, recall=recall.get(tick))
        for position, edit in enumerate(edits.get(tick, ())):
            wanted = watch.get(tick, set())
            for rid in wanted:  # taken again before every edit: an earlier edit of the tick may have made the record
                if rid in ledger.records and (rid, position) not in seen.setdefault(tick, {}):
                    seen[tick][(rid, position)] = {"keys": sorted(ledger.records[rid].keys),
                                                   "counts": dict(ledger.records[rid].counts)}
            if edit["kind"] == "split":
                ledger.apply_split(tick, str(edit["closed"]), edit["successors"])
            else:
                ledger.apply_merge(tick, str(edit["canonical"]), [str(s) for s in edit["sources"]])
        ledger.close_tick(tick)
    return ledger, seen


def majority_text(counts: dict[str, int]) -> str:
    if not counts:
        return "no label"
    top = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:2]
    return ", ".join(f"{name[:26]} x{count}" for name, count in top)


class Frames:
    """Cached fragments, masks and RGB of one episode, by frame digest."""

    def __init__(self, cache: Path, public: Path, tick_of: dict[str, int], labels: dict[str, Any], cache_runner: Any) -> None:
        self.cache, self.public, self.tick_of, self.labels, self.runner = cache, public, tick_of, labels, cache_runner
        self._frames: dict[str, Any] = {}

    def frame(self, digest: str) -> dict[str, Any]:
        if digest not in self._frames:
            index = self.tick_of[digest] - 1
            frame = self.runner.load_cache_frame(self.cache / f"{index:04d}{self.runner.FRAME_FILE_SUFFIX}")
            if str(frame["frame_digest"]) != digest:
                raise ValueError(f"cache frame {index} does not carry the digest of the history")
            masks = self.runner.read_masks_file(self.cache / f"{index:04d}{self.runner.MASK_FILE_SUFFIX}")["masks"]
            self._frames[digest] = {"index": index, "slot": {f["fragment_id"]: n for n, f in enumerate(frame["fragments"])},
                                    "pixels": {f["fragment_id"]: int(f["pixel_count"]) for f in frame["fragments"]},
                                    "centroid": {f["fragment_id"]: f["centroid_m"] for f in frame["fragments"]},
                                    "masks": np.asarray(masks, dtype=bool)}
        return self._frames[digest]

    def pixels(self, key: str) -> int:
        digest, fragment = key.split("|", 1)
        return self.frame(digest)["pixels"].get(fragment, 0)

    def tile(self, digest: str, red: list[str], blue: list[str], path: Path | None) -> None:
        from PIL import Image

        entry = self.frame(digest)
        with Image.open(self.public / f"{entry['index']:04d}.rgb.png") as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        height, width = entry["masks"].shape[1:]
        if rgb.shape[:2] != (height, width):
            rgb = np.asarray(Image.fromarray(rgb.astype(np.uint8)).resize((width, height), Image.BILINEAR), dtype=np.float32)
        for keys, colour in ((red, RED), (blue, BLUE)):
            for key in keys:
                slot = entry["slot"].get(key.split("|", 1)[1])
                if slot is None:
                    continue
                mask = entry["masks"][slot]
                rgb[mask] = 0.5 * rgb[mask] + 0.5 * np.asarray(colour, dtype=np.float32)
                edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
                rgb[edge] = colour
        if path is not None:
            Image.fromarray(rgb.astype(np.uint8)).resize((width * SCALE, height * SCALE), Image.NEAREST).save(path)


def sample(keys: list[str], count: int = VIEWS_PER_RECORD) -> list[str]:
    if len(keys) <= count:
        return list(keys)
    return [keys[int(round(position))] for position in np.linspace(0, len(keys) - 1, count)]


def own(frames: Frames, keys: list[str], label: str | None) -> list[str]:
    """The record's fragments that carry ``label`` (all of them when none does)."""

    kept = [key for key in keys if label is not None and frames.labels.get(key) == label]
    return kept or list(keys)


def best_view(frames: Frames, keys: list[str]) -> str:
    """The digest of the sampled frame in which the given fragments cover the most pixels."""

    by_frame: Counter = Counter()
    for key in sample(sorted(keys, key=lambda k: (frames.tick_of[digest_of(k)], k))):
        by_frame[digest_of(key)] += frames.pixels(key)
    return max(by_frame, key=lambda digest: (by_frame[digest], digest))


def centroid(frames: Frames, keys: list[str]) -> np.ndarray:
    points = []
    for key in sample(sorted(keys)):
        digest, fragment = key.split("|", 1)
        value = frames.frame(digest)["centroid"].get(fragment)
        if value is not None:
            points.append(value)
    return np.mean(np.asarray(points, dtype=np.float64), axis=0) if points else np.full(3, np.nan)


def in_frame(keys: list[str], digest: str) -> list[str]:
    return [key for key in keys if digest_of(key) == digest]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--front-end", required=True)
    parser.add_argument("--entry-dir", default=str(HERE.parent), help="the ops/p2 directory of the released checkout")
    parser.add_argument("--data-root", default="/root/autodl-tmp")
    parser.add_argument("--out", default="/root/autodl-tmp/p2_runs/p2-03b")
    parser.add_argument("--picture-houses", type=int, default=3, help="houses with the most needed MERGEs to draw")
    parser.add_argument("--per-kind", type=int, default=3, help="examples per kind and drawn house")
    parser.add_argument("--write-dir", required=True, help="directory of the manifest and the tiles (must not exist)")
    args = parser.parse_args(argv)
    target = Path(args.write_dir)
    if target.exists():
        print(f"[{READER}] refused: {target} exists")
        return 2
    sys.path.insert(0, args.entry_dir)
    import p2_03c_s3_learn as entry  # the job sets of the released code
    import lean_s1_03_cache as cache_runner
    from identity_revision import p2_02_errors as errors
    from identity_revision import p2_02_oracle as oracle

    common, stage = entry.common, entry.stage
    spec = argparse.Namespace(data_root=args.data_root, out=args.out, frozen_root=None, front_end=args.front_end,
                              workers=None, allow_dirty=False)
    config = entry.load_config()
    ctx = stage.context(spec)
    front, out = args.front_end, Path(args.out)
    found = entry.setting(ctx, config, front)
    chosen = entry.chosen_configuration(out, front)
    jobs = stage.done_jobs(entry.selection_t1_jobs(ctx, config, front, found, chosen))
    common.refuse_paths([job["out"] for job in jobs], reader=READER)

    per_house: dict[str, Any] = {}
    totals: Counter = Counter()
    conditions: Counter = Counter()
    for job in sorted(jobs, key=lambda item: item["episode_id"]):
        folder, house = Path(job["out"]), job["episode_id"]
        history = common.load_json_gz(folder / "history.json.gz")
        offered: set[frozenset] = set()
        refused: dict[frozenset, dict[str, Any]] = {}
        label_of: dict[str, bool] = {}
        probability: dict[str, float] = {}
        with gzip.open(folder / "cr_rows.jsonl.gz", "rt", encoding="utf-8") as stream:
            for line in stream:
                group = json.loads(line)
                for row in group["rows"]:
                    if row["type"] != "merge":
                        continue
                    pair = frozenset(map(str, row["records"]))
                    offered.add(pair)
                    cid = row["candidate_id"]
                    label_of[cid] = bool(group["labels"][cid]["positive"])
                    probability[cid] = float((group.get("probabilities") or {}).get(cid, float("nan")))
                    if label_of[cid] and not probability[cid] >= 0.5:
                        slot = refused.setdefault(pair, {"passes": 0, "best": 0.0, "features": row["features"]})
                        slot["passes"] += 1
                        slot["best"] = max(slot["best"], probability[cid])
        for item in common.load_json_gz(folder / "labels.json.gz"):
            conditions.update(item.get("merge_misses") or {})
        merges = [item for item in history["journal"] if item["kind"] == "merge"]
        watch: dict[int, set[str]] = {}
        for item in merges:
            watch.setdefault(int(item["tick"]), set()).update([str(item["canonical"]), *map(str, item["sources"])])
        ledger, seen = replay(history, errors, watch)
        cases: dict[str, list[dict[str, Any]]] = {kind: [] for kind in KINDS}
        needed = 0
        for instance, lineages in oracle.merge_groups(ledger).items():
            canonical = lineages[0]
            for rid in lineages[1:]:
                needed += 1
                a, b = ledger.records[canonical], ledger.records[rid]
                pairs = [frozenset((rid, other)) for other in lineages if other != rid]
                shared = sorted(set(map(digest_of, a.keys)) & set(map(digest_of, b.keys)))
                case = {"instance": instance, "a": {"record": canonical, "keys": sorted(a.keys), "counts": dict(a.counts)},
                        "b": {"record": rid, "keys": sorted(b.keys), "counts": dict(b.counts)}, "shared": shared}
                if any(pair in offered for pair in pairs):
                    hit = next((refused[pair] for pair in pairs if pair in refused), None)
                    case["refused"] = None if hit is None else {"passes": hit["passes"], "best_probability": hit["best"],
                                                                "f_mean_cosine": hit["features"].get("f_mean_cosine"),
                                                                "centroid_distance_m": hit["features"].get("centroid_distance_m")}
                    cases["offered_refused"].append(case)
                else:
                    cases["never_offered_shared_frame" if shared else "never_offered_apart"].append(case)
        for item in merges:
            tick, cid = int(item["tick"]), item.get("candidate_id")
            order = history["oracle_edits_by_tick"][str(tick)] if str(tick) in history["oracle_edits_by_tick"] else \
                history["oracle_edits_by_tick"][tick]
            position = next(n for n, edit in enumerate(order) if edit["kind"] == "merge"
                            and str(edit["canonical"]) == str(item["canonical"]) and list(map(str, edit["sources"])) == list(map(str, item["sources"])))
            a = seen.get(tick, {}).get((str(item["canonical"]), position))
            b = seen.get(tick, {}).get((str(item["sources"][0]), position))
            if a is None or b is None or cid not in label_of:
                totals["merge_not_reconstructed"] += 1
                continue
            kind = "right_merge" if label_of[cid] else "wrong_merge"
            sides = [errors.strict_majority(side["counts"]) for side in (a, b)]
            if kind == "wrong_merge":  # two objects, or a side without an in-scope majority (structure, no label)
                two = all(side is not None and errors.in_scope_instance(side) for side in sides) and sides[0] != sides[1]
                totals["wrong_merge_two_objects" if two else "wrong_merge_side_out_of_scope"] += 1
            cases[kind].append({"instance": None, "tick": tick, "two_objects": kind == "wrong_merge" and two, "probability": probability.get(cid), "symptoms": item.get("symptoms"),
                                "second_pass": item.get("pass") == 2,
                                "a": {"record": str(item["canonical"]), **a}, "b": {"record": str(item["sources"][0]), **b},
                                "shared": sorted(set(map(digest_of, a["keys"])) & set(map(digest_of, b["keys"])))})
        totals["needed"] += needed
        for kind in KINDS:
            totals[kind] += len(cases[kind])
        per_house[house] = {"needed": needed, "counts": {kind: len(cases[kind]) for kind in KINDS}, "cases": cases, "job": job,
                            "labels": history["labels"],
                            "tick_of": {str(r["frame_digest"]): int(r["tick"]) for r in history["transaction_log"]}}
    drawn = sorted(per_house, key=lambda h: (-per_house[h]["needed"], h))[:args.picture_houses]
    target.mkdir(parents=True)
    examples = []
    for house in drawn:
        info = per_house[house]
        job_spec = common.load_json(Path(info["job"]["out"]) / "job_spec.json")
        argv_ = job_spec["audit_argv"]
        frames = Frames(Path(argv_[argv_.index("--cache-root") + 1]) / house,
                        Path(argv_[argv_.index("--episode-root") + 1]) / "public", info["tick_of"], info["labels"], cache_runner)
        common.refuse_paths([frames.cache, frames.public], reader=READER)
        for kind in KINDS:
            ranked = sorted(info["cases"][kind], key=lambda c: (not c.get("two_objects", False),
                                                                -min(len(c["a"]["keys"]), len(c["b"]["keys"])), c["b"]["record"]))
            for number, case in enumerate(ranked[:args.per_kind]):
                a_keys, b_keys = case["a"]["keys"], case["b"]["keys"]
                stem = f"{house.rsplit('-', 1)[-1]}_{SHORT[kind]}_{number}"
                a_own = own(frames, a_keys, case.get("instance") or errors.plurality(case["a"]["counts"]))
                b_own = own(frames, b_keys, case.get("instance") or errors.plurality(case["b"]["counts"]))
                common_frames = sorted(set(map(digest_of, a_own)) & set(map(digest_of, b_own)))
                if common_frames:
                    def both(digest: str) -> int:
                        return min(sum(frames.pixels(k) for k in in_frame(a_own, digest)),
                                   sum(frames.pixels(k) for k in in_frame(b_own, digest)))
                    da = db = max(sample(common_frames), key=lambda d: (both(d), d))
                else:
                    da, db = best_view(frames, a_own), best_view(frames, b_own)
                frames.tile(da, in_frame(a_keys, da), [], target / f"{stem}_left.png")
                frames.tile(db, [], in_frame(b_keys, db), target / f"{stem}_right.png")
                shown = [frames.tick_of[da], frames.tick_of[db]]
                ticks_a = sorted(frames.tick_of[digest_of(k)] for k in a_keys)
                ticks_b = sorted(frames.tick_of[digest_of(k)] for k in b_keys)
                examples.append({
                    "kind": kind, "house": house, "instance": case.get("instance"), "tick": case.get("tick"),
                    "probability": case.get("probability"), "symptoms": case.get("symptoms"), "second_pass": case.get("second_pass"),
                    "two_objects": case.get("two_objects"),
                    "refused": case.get("refused"), "shared_frames": len(case["shared"]), "shown_ticks": shown,
                    "same_frame_shown": da == db,
                    "centroid_distance_m": round(float(np.linalg.norm(centroid(frames, a_keys) - centroid(frames, b_keys))), 3),
                    "a": {"record": case["a"]["record"].split(":")[-1][:8], "keys": len(a_keys), "labels": majority_text(case["a"]["counts"]),
                          "first_tick": ticks_a[0], "last_tick": ticks_a[-1]},
                    "b": {"record": case["b"]["record"].split(":")[-1][:8], "keys": len(b_keys), "labels": majority_text(case["b"]["counts"]),
                          "first_tick": ticks_b[0], "last_tick": ticks_b[-1]},
                    "tiles": [f"{stem}_left.png", f"{stem}_right.png"]})
    manifest = {"reading": "P2-S3 CR, MERGE outcomes of the t1 selection run on the selection houses (read-only)",
                "decision": config["decision"], "code": ctx["state"], "script_sha256": common.file_sha256(HERE),
                "written_utc": common.utc_now(), "front_end": front, "configuration": chosen, "houses": len(per_house),
                "totals": dict(totals), "merge_miss_conditions_summed_over_passes": dict(conditions),
                "per_house": {house: {"needed": info["needed"], "counts": info["counts"]} for house, info in sorted(per_house.items())},
                "drawn_houses": drawn, "examples": examples}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"[{READER}] {front}: totals {dict(totals)}; conditions {dict(conditions)}; {len(examples)} examples; wrote {target}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
