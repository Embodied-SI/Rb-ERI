"""S3-07 diagnosis: SAM 2.1 fragments without depth support on 3RScan (read-only; DECISIONS, ruling of 2026-12-18).

The SAM 2.1 cache pass of S3-07 stopped 107 of 110 episodes at the first fragment whose valid depth fell below the
frozen requirement (at least max(32, 25% of its pixels) valid depth pixels), so nothing is known about the frames
after that one.  This entry runs the frozen SAM 2.1 generator and the frozen admission over whole episodes and
counts such fragments where the cache pass stops.  It builds no cache, descriptor or fragment record and changes no
rule; the generator, its configuration and the asset checks are those of ``lean_s1_03_cache.py``.

  stops    SUP-0  per episode: public frames and frames the S3-07 pass wrote before it stopped (no GPU)
  reached  SUP-0  statistics of the fragments in the frames that pass wrote (no GPU)
  sample   SUP-1  the registered sample: failed episodes at equal steps of the sorted ids, plus the complete ones
  run      SUP-2  count per frame, one JSON per episode, finished episodes are kept
  report   SUP-3  merge the episodes into one reading

``--stops`` is the file ``stops`` writes and the other steps read.
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
for item in (ROOT / "src", HERE.parent):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import numpy as np  # noqa: E402

FAILED_SAMPLE = 10


def read_stops(cache_root: Path, episode_roots: Path) -> list[dict[str, Any]]:
    rows = []
    for episode in sorted(path for path in cache_root.iterdir() if path.is_dir()):
        rows.append({"episode_id": episode.name, "frames": len(list((episode_roots / episode.name / "public").glob("*.frame.json"))),
                     "cached": len(list(episode.glob("*.cache.json.gz"))), "sealed": (episode / "episode_seal.json").exists()})
    return rows


def reached_statistics(cache_root: Path, episode_roots: Path, stops: list[dict[str, Any]], geometry: Any) -> dict[str, Any]:
    """Fragments of the frames the pass wrote, and the valid-depth share of the image where it stopped."""

    def image_share(episode: str, index: int) -> float:
        record = json.loads((episode_roots / episode / "public" / f"{index:04d}.frame.json").read_text(encoding="utf-8"))
        depth = np.load(episode_roots / episode / "public" / record["depth_path"])
        return float((np.isfinite(depth) & (depth >= geometry.minimum_depth_m) & (depth <= geometry.maximum_depth_m)).mean())

    ratios, per_frame, reached, stopped = [], [], [], []
    for row in stops:
        for path in sorted((cache_root / row["episode_id"]).glob("*.cache.json.gz")):
            fragments = json.loads(gzip.decompress(path.read_bytes()))["fragments"]
            per_frame.append(len(fragments))
            ratios.extend(fragment["depth_valid_ratio"] for fragment in fragments)
        reached.extend(image_share(row["episode_id"], index) for index in range(0, row["cached"], 10))
        if row["cached"] < row["frames"]:
            stopped.append(image_share(row["episode_id"], row["cached"]))
    ratio, stop_frames = np.asarray(ratios), sum(1 for row in stops if row["cached"] < row["frames"])
    frames_reached = len(per_frame) + stop_frames
    return {"frames_written": len(per_frame), "frames_reached": frames_reached, "frames_stopped_on": stop_frames,
            "stop_rate_per_frame_reached": round(stop_frames / frames_reached, 4),
            "fragments_written": int(ratio.size), "fragments_per_frame_mean": round(float(np.mean(per_frame)), 2),
            "fragment_valid_depth_ratio": {"min": round(float(ratio.min()), 3), "share_below_0.5": round(float((ratio < .5).mean()), 4),
                                           "share_equal_1": round(float((ratio >= 1).mean()), 4)},
            "image_valid_depth_share": {"frames_written_every_10th_mean": round(float(np.mean(reached)), 4),
                                        "frames_stopped_on_mean": round(float(np.mean(stopped)), 4),
                                        "frames_stopped_on_median": round(float(np.median(stopped)), 4)}}


def sample_episodes(stops: list[dict[str, Any]], failed: int = FAILED_SAMPLE) -> list[dict[str, Any]]:
    """Failed episodes at equal steps of the sorted ids, then every complete episode; no content is looked at."""

    rows = sorted(stops, key=lambda row: row["episode_id"])
    stopped = [row for row in rows if row["cached"] < row["frames"]]
    complete = [row for row in rows if row["cached"] >= row["frames"]]
    picks = sorted({round(i * (len(stopped) - 1) / (failed - 1)) for i in range(failed)})
    return [stopped[i] for i in picks] + complete


def frame_counts(masks: list[np.ndarray], depth: np.ndarray, geometry: Any) -> list[list[int]]:
    """[pixels, valid depth pixels, required valid depth pixels] of each admitted mask, by the frozen rule."""

    usable = np.isfinite(depth) & (depth >= geometry.minimum_depth_m) & (depth <= geometry.maximum_depth_m)
    rows = []
    for mask in masks:
        pixels = int(mask.sum())
        rows.append([pixels, int((mask & usable).sum()), geometry.required_valid_depth_points(pixels)])
    return rows


def episode_summary(frames: list[dict[str, Any]]) -> dict[str, Any]:
    short_frames = [f["index"] for f in frames if f["short"]]
    return {
        "frames": len(frames),
        "fragments": sum(f["admitted"] for f in frames),
        "short_fragments": sum(len(f["short"]) for f in frames),
        "frames_with_short": len(short_frames),
        "frames_left_empty": sum(1 for f in frames if f["short"] and len(f["short"]) == f["admitted"]),
        "first_short_frame": short_frames[0] if short_frames else None,
        "admission_failures": sorted({f["admission_failure"] for f in frames if f["admission_failure"]}),
        "frames_with_admission_failure": sum(1 for f in frames if f["admission_failure"]),
    }


def run_episode(task: dict[str, Any]) -> dict[str, Any]:
    import lean_s1_03_cache as cache
    from vsmt import lean_frontend_cache as fc

    out = Path(task["out"])
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    started = time.time()
    frontend = cache.frozen_frontend()
    geometry = cache.geometry_config(frontend)
    models = cache.worker_models(frontend, task["assets"], cache.descriptor_configs(frontend))
    models.reset_peak_memory()
    public = Path(task["episode_root"]) / "public"
    frames = []
    for index in range(len(list(public.glob("*.frame.json")))):
        frame = cache.read_public_frame(public, index)
        depth = frame["depth"]
        usable = np.isfinite(depth) & (depth >= geometry.minimum_depth_m) & (depth <= geometry.maximum_depth_m)
        row = {"index": index, "admitted": 0, "short": [], "admission_failure": None,
               "image_valid_depth_share": round(float(usable.mean()), 4)}
        raw = models.masks(frame["rgb"])
        try:
            admitted = fc.admit_proposals([cache.anonymous(mask, ordinal) for ordinal, mask in enumerate(raw)])
        except fc.LeanFrontendCacheError as exc:  # overflow or a duplicate mask: the frozen pass stops here too
            row["admission_failure"] = exc.reason
        else:
            counts = frame_counts([mask.as_array() for mask in admitted], depth, geometry)
            row["admitted"] = len(counts)
            row["short"] = [c for c in counts if c[1] < c[2]]
        frames.append(row)
    result = {"episode_id": task["episode_id"], "original_frames_written": task["cached"], **episode_summary(frames),
              "seconds": round(time.time() - started, 1), "gpu_peak_reserved_mib": models.peak_reserved_mib(),
              "frames_detail": frames}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result), encoding="utf-8")
    return result


def reading(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Pooled counts, the two controls and what a rule that drops short fragments would leave."""

    def pooled(rows: list[dict[str, Any]]) -> dict[str, Any]:
        total = {key: sum(row[key] for row in rows) for key in
                 ("frames", "fragments", "short_fragments", "frames_with_short", "frames_left_empty",
                  "frames_with_admission_failure")}
        short = [c for row in rows for f in row["frames_detail"] for c in f["short"]]
        return {**total, "episodes": len(rows),
                "share_of_frames_with_short": round(total["frames_with_short"] / max(total["frames"], 1), 4),
                "share_of_fragments_short": round(total["short_fragments"] / max(total["fragments"], 1), 4),
                "short_fragments_with_no_valid_depth": sum(1 for c in short if c[1] == 0),
                "short_fragment_pixels_median": float(np.median([c[0] for c in short])) if short else None,
                "short_fragment_valid_share_median": float(np.median([c[1] / c[0] for c in short])) if short else None}

    stopped = [row for row in episodes if row["original_frames_written"] < row["frames"]]
    complete = [row for row in episodes if row["original_frames_written"] >= row["frames"]]
    return {
        "stopped_episodes": pooled(stopped), "complete_episodes": pooled(complete),
        # the frozen pass stopped at the first short fragment, so the two frame indices should agree
        "control_first_short_frame_equals_original_stop": {
            "agree": sum(1 for row in stopped if row["first_short_frame"] == row["original_frames_written"]), "of": len(stopped)},
        "control_complete_episodes_have_no_short_fragment": {
            "agree": sum(1 for row in complete if row["short_fragments"] == 0), "of": len(complete)},
        "episodes_that_would_pass_if_short_fragments_were_dropped": {
            "pass": sum(1 for row in episodes if row["frames_with_admission_failure"] == 0), "of": len(episodes)},
        "per_episode": [{key: value for key, value in row.items() if key != "frames_detail"} for row in episodes],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("step", choices=("stops", "reached", "sample", "run", "report"))
    parser.add_argument("--cache-root", help="the SAM 2.1 cache directory of S3-07 (stops, reached)")
    parser.add_argument("--stops", required=True)
    parser.add_argument("--episode-roots", help="directory with one directory per episode (public/ inside)")
    parser.add_argument("--assets-json")
    parser.add_argument("--out", required=True, help="directory of the per-episode files")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker-basis", default="", help="how the worker count was chosen (recorded)")
    parser.add_argument("--frame-order", action="store_true", help="shortest episode first (trial)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N episodes of the order (trial)")
    parser.add_argument("--export", default=None)
    args = parser.parse_args()
    if args.step == "stops":
        rows = read_stops(Path(args.cache_root), Path(args.episode_roots))
        Path(args.stops).write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(len(rows), "episodes,", sum(1 for row in rows if row["cached"] < row["frames"]), "stopped early")
        return 0
    stops = json.loads(Path(args.stops).read_text(encoding="utf-8"))
    if args.step == "reached":
        import lean_s1_03_cache as cache
        result = reached_statistics(Path(args.cache_root), Path(args.episode_roots), stops, cache.geometry_config(cache.frozen_frontend()))
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "reached.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps(result, indent=1))
        return 0
    chosen = sample_episodes(stops)
    if args.step == "sample":
        for row in chosen:
            print(row["episode_id"], row["frames"], row["cached"])
        print(f"{len(chosen)} episodes, {sum(row['frames'] for row in chosen)} frames")
        return 0
    out = Path(args.out)
    if args.step == "run":
        import lean_s1_03_cache as cache
        assets = json.loads(Path(args.assets_json).read_text(encoding="utf-8"))
        cache.verify_assets(assets, json.loads(cache.CONTRACT_PATH.read_text(encoding="utf-8")))
        order = sorted(chosen, key=lambda row: row["frames"], reverse=not args.frame_order)[: args.limit]
        tasks = [{"episode_id": row["episode_id"], "cached": row["cached"], "assets": assets,
                  "episode_root": str(Path(args.episode_roots) / row["episode_id"]),
                  "out": str(out / f"{row['episode_id']}.json")} for row in order]
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for result in pool.imap_unordered(run_episode, tasks):
                print(result["episode_id"], result["frames"], "frames", result["frames_with_short"], "with short",
                      result["short_fragments"], "of", result["fragments"], "fragments", result["seconds"], "s",
                      result["gpu_peak_reserved_mib"], "MiB", flush=True)
        (out / "run.json").write_text(json.dumps({"workers": args.workers, "worker_basis": args.worker_basis,
                                                  "episodes": [t["episode_id"] for t in tasks]}, indent=1), encoding="utf-8")
        return 0
    episodes = [json.loads((out / f"{row['episode_id']}.json").read_text(encoding="utf-8")) for row in chosen]
    report = {"schema": "s3-07-depth-support-diagnosis-v1", "sample": [row["episode_id"] for row in chosen],
              "run": json.loads((out / "run.json").read_text(encoding="utf-8")),
              "frames_the_original_pass_wrote": json.loads((out / "reached.json").read_text(encoding="utf-8")), **reading(episodes)}
    text = json.dumps(report, indent=1)
    if args.export:
        Path(args.export).write_text(text + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in ("per_episode", "sample")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
