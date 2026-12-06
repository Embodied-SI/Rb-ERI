#!/usr/bin/env python3
"""P2-02h (ruling of 2026-12-07): view gallery and crop descriptor on P2-dev -- trial, run and report.

DECISIONS, section "P2-02h".  Descriptive with a registered selection rule; P2-dev only (validation and test are not
read).  The method is in ``src/identity_revision/p2_02h_gallery.py``; the crop pass reuses P2-01's reviewed pieces
(``p2_01_core.crop_window``/``crop_and_resize``/``pool_crop``, the DINOv2 ViT-B/14 loader ``p2_01_separability.Encoder``
and the frozen ReID projection ``p2_01_separability.projector_for``).

Subcommands, in order:

  trial   the first P2-dev episode with an event (manifest order) through plan, encode and score into
          <out>/trial/<episode>; timings and the predicted
          run time into <out>/trial.json.  Exit 0 when every phase succeeded and check K1 holds there, 3 when K1 fails,
          1 when a phase failed.
  run     every P2-dev episode in three resumable phases: plan (CPU pool over episodes), encode (one GPU process,
          data-loader workers = vCPU - 2), score (CPU pool over episodes).  Refuses unless trial.json records success at
          the same commit.  Exit 0 complete, 1 incomplete (a rerun resumes; --retry-failed moves failed receipts aside).
  report  merge the episodes in episode-ID order, check K1 on every event and the registered event count, the item-6
          tables and the item-7 rule; writes --export (results/p2_02h_<commit7>.json).  Exit 0 when the mechanism
          checks pass, 3 when they fail (the export then carries the checks and no rule).

Phase outputs under <out>/episodes/<episode>/:
  plan.json.gz   {"episode_id", "frames", "last_tick", "events": [{"object", "tick", "reappearance_key"}],
                  "views": [p2_02h_gallery view rows], "k1": {"<object>@<tick>": [failures]}, "unlabelled": 0, ...}
  f.npz          keys, F: the cached ``descriptor_vitb14`` of every view (float32, 768)
  c.npz          keys, C: the crop descriptor of every view whose crop window is smaller than the frame (float32, 768;
                 NaN rows where the pooling floor refused the crop)
  encode.json    crop views, frames read, floor refusals per size bin, GPU seconds
  rows.json.gz   the event rows of ``p2_02h_gallery.score_event``
  episode.json   K1 failures, crop fallbacks to F, ReID head digest, counts
  *_receipt.json status, timings, workers, output digests (a phase is reused only if every digest matches)

Check K2 runs inside the phases: plan verifies the episode's cache seal and that every cached frame digest equals the
P2-02 history's at that tick; encode recomputes the public frame digest from the RGB and depth bytes of every frame
it crops.  Readers refuse any path containing ``/test/`` or ``s3-05-run`` and any path a test-root marker covers.

Example (server; resolve the paths there, do not guess them):

  python -X utf8 ops/p2/p2_02h.py trial --p2-02-out /root/autodl-tmp/p2-02-out --out /root/autodl-tmp/p2-02h-out \
      --dinov2-repository <dinov2 repository> --dinov2-checkpoint <dinov2_vitb14_pretrain.pth>
  python -X utf8 ops/p2/p2_02h.py run    (same arguments)
  python -X utf8 ops/p2/p2_02h.py report --out /root/autodl-tmp/p2-02h-out --export results/p2_02h_<commit7>.json
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)
import p2_01_separability as p01  # noqa: E402
import p2_02_replay as replay  # noqa: E402

import numpy as np  # noqa: E402

from identity_revision import p2_01_core as core  # noqa: E402
from identity_revision import p2_01_episode as ep  # noqa: E402
from identity_revision import p2_02h_gallery as gallery  # noqa: E402

PROTOCOL_PATH = common.ROOT / "configs" / "p2" / "p2_02h_protocol.json"
READER = "p2_02h"
PHASES = ("plan", "encode", "score")
OUTPUTS = {"plan": ("plan.json.gz", "f.npz"), "encode": ("c.npz", "encode.json"),
           "score": ("rows.json.gz", "episode.json")}
#: Assumed peaks per worker (sizing guards, not measurements; every receipt records peak_rss_mib).
PLAN_WORKER_GIB = 1.5
SCORE_WORKER_GIB = 2.0
RESERVE_GIB = 8.0


def say(text: str) -> None:
    print(f"[p2-02h] {text}", flush=True)


# --------------------------------------------------------------------------
# protocol, sample and paths
# --------------------------------------------------------------------------

def load_protocol() -> dict[str, Any]:
    protocol = common.load_json(PROTOCOL_PATH)
    try:
        gallery.validate_protocol(protocol)
    except gallery.P2GalleryError as exc:
        raise common.EntryRefusal(f"{PROTOCOL_PATH.name} differs from the registered constants: {exc}") from exc
    return protocol


def sample(protocol: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    """The P2-02 protocol, its P2-dev reading and the 60 P2-dev episodes (manifest order) with their frames."""

    p02 = replay.load_protocol()
    spec = protocol["sample"]
    readings = [r for r in p02["readings"] if replay.reading_name(r) == spec["reading"]]
    if len(readings) != 1:
        raise common.EntryRefusal(f"P2-02 has no single reading {spec['reading']}")
    reading = readings[0]
    if int(spec["seed"]) not in reading["seeds"] or spec["variant"] not in reading["variants"]:
        raise common.EntryRefusal(f"P2-02 reading {spec['reading']} has no seed {spec['seed']} {spec['variant']} jobs")
    episodes = replay.reading_episodes(p02, reading)
    if len(episodes) != int(spec["episodes"]):
        raise common.EntryRefusal(f"P2-dev has {len(episodes)} episodes, the protocol registers {spec['episodes']}")
    return p02, reading, episodes


def tasks_for(protocol: dict[str, Any], args: argparse.Namespace, episodes: Iterable[str],
              frames: dict[str, int], commit: str | None) -> list[dict[str, Any]]:
    p02, reading, _ = sample(protocol)
    data = Path(args.data_root)
    restore = p02["inputs"]["restore"]["p2_dev"]
    reid = Path(args.reid_head) if args.reid_head else data / p02["inputs"]["restore"]["reid"]["instance"]
    common.refuse_paths([reid], reader=READER)
    sha = p01.descriptor_asset_sha256s()
    out = []
    for episode in episodes:
        paths = {"raw": data / restore["raw"] / episode, "cache": data / restore["cache"]["instance"] / episode,
                 "job": replay.job_dir(Path(args.p2_02_out), reading, episode, int(protocol["sample"]["seed"]),
                                       protocol["sample"]["variant"])}
        common.refuse_paths(paths.values(), reader=READER)
        out.append({"episode_id": episode, **{name: str(path) for name, path in paths.items()},
                    "expected_frames": int(frames[episode]), "out": str(Path(args.out) / "episodes" / episode),
                    "commit": commit, "descriptor_asset_sha256s": sha, "reid_head": str(reid)})
    return out


def _failed(receipt: dict[str, Any], exc: BaseException) -> None:
    receipt.update({"status": "failed", "reason": type(exc).__name__,
                    "detail": (str(exc) + " | " + traceback.format_exc()[-800:])[:1600]})


def event_id(event: dict[str, Any]) -> str:
    return f"{event['object']}@{int(event['tick'])}"


# --------------------------------------------------------------------------
# phase 1: plan (CPU) -- views, F and check K1 from the history and the sealed cache
# --------------------------------------------------------------------------

def plan_phase(task: dict[str, Any]) -> dict[str, Any]:
    import lean_s1_03_cache as cache_runner
    import lean_s2_04_evaluate_episode as s2_04
    from vsmt import lean_frontend_cache as fc

    started = time.time()
    out_dir = Path(task["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {"phase": "plan", "episode_id": task["episode_id"], "code_commit": task["commit"],
                               "started_utc": common.utc_now()}
    try:
        job = Path(task["job"])
        if replay.job_state(job) != "done":
            raise ValueError(f"released P2-02 job {job} is {replay.job_state(job)}, not done")
        history = common.load_json_gz(job / "history.json.gz")
        digests = {int(r["tick"]): str(r["frame_digest"]) for r in history["transaction_log"]}
        frames = len(digests)
        if sorted(digests) != list(range(1, frames + 1)) or frames != int(task["expected_frames"]):
            raise ValueError(f"history ticks 1..{frames} do not match the {task['expected_frames']} expected frames")
        cache = Path(task["cache"])
        seal, frame_paths = s2_04.verify_cache_episode(cache, task["descriptor_asset_sha256s"],
                                                       mask_source=fc.MASK_SOURCE_INSTANCE)
        if len(frame_paths) != frames:
            raise ValueError(f"cache has {len(frame_paths)} frames, the history {frames}")
        events = sorted(({"object": str(e["object"]), "tick": int(e["tick"]), "reappearance_key": str(e["reappearance_key"])}
                         for e in history["continuity_events"]), key=lambda e: (e["tick"], e["object"]))
        last = min(frames, max(e["tick"] for e in events) + gallery.QUERY_OFFSETS) if events else 0
        labels = history["labels"]
        views: list[dict[str, Any]] = []
        f_rows: list[Any] = []
        unlabelled = 0
        for tick in range(1, last + 1):
            path = frame_paths[tick - 1]
            if path.name != f"{tick - 1:04d}{cache_runner.FRAME_FILE_SUFFIX}":
                raise ValueError(f"cache frame {path.name} is not frame {tick - 1}")
            frame = cache_runner.load_cache_frame(path)
            if str(frame["frame_digest"]) != digests[tick]:
                raise ValueError(f"check K2: cache frame {tick - 1} digest differs from the P2-02 history at tick {tick}")
            masks = cache_runner.read_masks_file(cache / f"{tick - 1:04d}{cache_runner.MASK_FILE_SUFFIX}")
            rows, missing = gallery.frame_views(tick, digests[tick], frame["fragments"], masks["masks"],
                                                masks["mask_sha256"], labels)
            for row in rows:
                f_rows.append(frame["fragments"][row["slot"]]["descriptor_vitb14"])
            views.extend(rows)
            unlabelled += missing
        gallery.validate_views(views)
        by_key = {view["key"]: view for view in views}
        k1 = {event_id(e): gallery.check_event(e, by_key, history["pre_move_keys"]) for e in events}
        crop_views = sum(1 for view in views if gallery.needs_crop_pass(view))
        payload = {"episode_id": task["episode_id"], "frames": frames, "last_tick": last,
                   "episode_seal_sha256": seal["payload_sha256"], "events": events, "views": views, "k1": k1,
                   "unlabelled": unlabelled, "crop_views": crop_views,
                   "p2_02_job": {"path": str(job), "receipt_code_commit": common.load_json(job / replay.RECEIPT).get("code_commit")}}
        common.write_json_gz(out_dir / "plan.json.gz", payload)
        np.savez(out_dir / "f.npz", keys=np.asarray([view["key"] for view in views], dtype=str),
                 F=np.asarray(f_rows, dtype=np.float32) if f_rows else np.zeros((0, 768), np.float32))
        receipt.update({"status": "succeeded", "frames": frames, "last_tick": last, "events": len(events),
                        "views": len(views), "crop_views": crop_views, "unlabelled": unlabelled,
                        "k1_failures": sum(1 for v in k1.values() if v),
                        "outputs": {name: common.file_sha256(out_dir / name) for name in OUTPUTS["plan"]}})
    except Exception as exc:  # noqa: BLE001  (the receipt keeps the failure; nothing is retried silently)
        _failed(receipt, exc)
    receipt.update({"wall_seconds": round(time.time() - started, 1), "worker_pid": os.getpid(),
                    "peak_rss_mib": p01.peak_rss_mib()})
    common.write_json(out_dir / "plan_receipt.json", receipt)
    return receipt


# --------------------------------------------------------------------------
# phase 2: encode (one GPU process) -- crop descriptors of the crop views
# --------------------------------------------------------------------------

class CropInputs:
    """Loader items of one episode: per frame holding crop views, each crop's preprocessed input and resized mask."""

    def __init__(self, raw: str, cache: str, groups: list[tuple[int, list[dict[str, Any]]]], config: Any) -> None:
        self.raw, self.cache, self.groups, self.config = Path(raw), Path(cache), groups, config

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, position: int) -> dict[str, Any]:
        import lean_s1_03_cache as cache_runner
        import lean_s2_04_evaluate_episode as s2_04
        from PIL import Image

        from vsmt.l1_entities import preprocess_dinov2_rgb

        tick, views = self.groups[position]
        index = tick - 1
        digest = views[0]["key"].split("|", 1)[0]
        public = self.raw / "public"
        record = common.load_json(public / f"{index:04d}.frame.json")
        rgb_path, depth_path = public / record["rgb_path"], public / record["depth_path"]
        if rgb_path.parent.resolve() != public.resolve() or depth_path.parent.resolve() != public.resolve():
            raise ValueError(f"frame {index}: a path escapes the public plane")
        if str(record["frame_digest"]) != digest or \
                s2_04.recomputed_frame_digest(public, record, np.load(depth_path)) != digest:
            raise ValueError(f"check K2: public frame {index} does not reproduce the cached digest")
        with Image.open(rgb_path) as image:
            rgb = np.asarray(image, dtype=np.uint8)
        masks = cache_runner.read_masks_file(self.cache / f"{index:04d}{cache_runner.MASK_FILE_SUFFIX}")
        crops = {}
        for view in views:
            if str(masks["mask_sha256"][view["slot"]]) != view["mask_sha256"]:
                raise ValueError(f"frame {index}: mask slot {view['slot']} does not carry the planned digest")
            item = ep.crop_inputs(rgb, masks["masks"][view["slot"]], view["window"], with_ring=False)
            crops[view["key"]] = {"input": preprocess_dinov2_rgb(item["rgb"], self.config), "mask": item["mask"]}
        return {"tick": tick, "crops": crops}


def encode_crops(items: Iterable[dict[str, Any]], encode: Callable[[np.ndarray], np.ndarray], *,
                 batch_size: int) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yield ``(key, crop tokens, resized mask)`` for every crop, in input order (keys sorted within a frame); crops of
    consecutive frames share batches of at most ``batch_size`` images."""

    if int(batch_size) < 1:
        raise ValueError("batch_size must be at least 1")
    pending: list[tuple[str, np.ndarray, np.ndarray]] = []

    def flush(batch: list[tuple[str, np.ndarray, np.ndarray]]) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
        tokens = encode(np.stack([entry[1] for entry in batch]))
        if len(tokens) != len(batch):
            raise ValueError("encoder returned the wrong number of token grids")
        for (key, _, mask), grid in zip(batch, tokens):
            yield key, grid, mask

    for item in items:
        for key in sorted(item["crops"]):
            pending.append((key, item["crops"][key]["input"], item["crops"][key]["mask"]))
            if len(pending) >= batch_size:
                yield from flush(pending)
                pending = []
    if pending:
        yield from flush(pending)


def encode_phase(task: dict[str, Any], encoder: Any, *, loader_workers: int, batch_size: int) -> dict[str, Any]:
    import lean_s1_03_cache as cache_runner

    started = time.time()
    out_dir = Path(task["out"])
    receipt: dict[str, Any] = {"phase": "encode", "episode_id": task["episode_id"], "code_commit": task["commit"],
                               "started_utc": common.utc_now(), "loader_workers": loader_workers, "batch_size": batch_size}
    try:
        plan = common.load_json_gz(out_dir / "plan.json.gz")
        by_tick: dict[int, list[dict[str, Any]]] = {}
        for view in plan["views"]:
            if gallery.needs_crop_pass(view):
                by_tick.setdefault(int(view["tick"]), []).append(view)
        groups = sorted(by_tick.items())
        config = cache_runner.descriptor_configs(cache_runner.frozen_frontend())["vitb14"]
        dataset = CropInputs(task["raw"], task["cache"], groups, config)
        images_before, seconds_before = encoder.images, encoder.seconds
        crops: dict[str, np.ndarray | None] = {}
        for key, grid, mask in encode_crops(p01._loader(dataset, loader_workers), encoder, batch_size=batch_size):
            crops[key] = core.pool_crop(grid, mask, config)
        expected = sorted(view["key"] for _, views in groups for view in views)
        if sorted(crops) != expected:
            raise ValueError(f"{len(crops)} crops pooled, {len(expected)} planned")
        size_of = {view["key"]: int(view["pixels"]) for view in plan["views"]}
        refused: dict[str, int] = {}
        for key, vector in crops.items():
            if vector is None:
                name = core.size_bin(size_of[key]) or "below_32"
                refused[name] = refused.get(name, 0) + 1
        rows = [crops[key] if crops[key] is not None else np.full(768, np.nan, np.float32) for key in expected]
        np.savez(out_dir / "c.npz", keys=np.asarray(expected, dtype=str),
                 C=np.stack(rows).astype(np.float32) if rows else np.zeros((0, 768), np.float32))
        common.write_json(out_dir / "encode.json", {
            "episode_id": task["episode_id"], "crop_views": len(expected), "frames_read": len(groups),
            "floor_refusals": {"views": sum(refused.values()), "per_bin": dict(sorted(refused.items()))}})
        receipt.update({"status": "succeeded", "crop_views": len(expected), "frames_read": len(groups),
                        "images": encoder.images - images_before, "gpu_seconds": round(encoder.seconds - seconds_before, 1),
                        "peak_vram_reserved_mib": encoder.peak_reserved_mib(),
                        "outputs": {name: common.file_sha256(out_dir / name) for name in OUTPUTS["encode"]}})
    except Exception as exc:  # noqa: BLE001
        _failed(receipt, exc)
    receipt.update({"wall_seconds": round(time.time() - started, 1), "peak_rss_mib": p01.peak_rss_mib()})
    common.write_json(out_dir / "encode_receipt.json", receipt)
    return receipt


# --------------------------------------------------------------------------
# phase 3: score (CPU)
# --------------------------------------------------------------------------

def score_episode(plan: dict[str, Any], raw_f: dict[str, Any], raw_c: dict[str, Any],
                  projector: Callable[[Any], list[list[float]]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Event rows of one episode and its summary (the file-free half of the score phase).

    FP projects every view's cached descriptor; CP projects the crop table (C for crop views, F for full-frame views
    and for crops the pooling floor refused).  Events failing check K1 are not scored and are listed.
    """

    views = plan["views"]
    table_c, fallbacks = gallery.crop_table(views, raw_f, raw_c)
    fp = gallery.project_table(raw_f, projector)
    crop_keys = [view["key"] for view in views if gallery.needs_crop_pass(view)]
    cp = {**fp, **gallery.project_table({key: table_c[key] for key in crop_keys}, projector)}
    rows, skipped = [], []
    for event in plan["events"]:
        if plan["k1"].get(event_id(event)):
            skipped.append(event_id(event))
            continue
        rows.append(gallery.score_event(event, views, {"FP": fp, "CP": cp}, episode_id=plan["episode_id"]))
    summary = {"episode_id": plan["episode_id"], "events": len(plan["events"]), "scored": len(rows),
               "k1_failures": {key: value for key, value in plan["k1"].items() if value}, "not_scored": skipped,
               "crop": fallbacks, "views": len(views), "unlabelled": plan["unlabelled"]}
    return rows, summary


def score_phase(task: dict[str, Any]) -> dict[str, Any]:
    started = time.time()
    out_dir = Path(task["out"])
    receipt: dict[str, Any] = {"phase": "score", "episode_id": task["episode_id"], "code_commit": task["commit"],
                               "started_utc": common.utc_now()}
    try:
        import torch

        torch.set_num_threads(1)  # one thread per pool worker
        plan = common.load_json_gz(out_dir / "plan.json.gz")
        with np.load(out_dir / "f.npz") as stored:
            raw_f = {str(key): row for key, row in zip(stored["keys"], stored["F"])}
        with np.load(out_dir / "c.npz") as stored:
            raw_c = {str(key): (None if np.isnan(row).any() else row) for key, row in zip(stored["keys"], stored["C"])}
        projector, reid_sha = p01.projector_for(task["reid_head"])
        rows, summary = score_episode(plan, raw_f, raw_c, projector)
        summary["reid_weights_sha256"] = reid_sha
        common.write_json_gz(out_dir / "rows.json.gz", rows)
        common.write_json(out_dir / "episode.json", summary)
        receipt.update({"status": "succeeded", "rows": len(rows),
                        "outputs": {name: common.file_sha256(out_dir / name) for name in OUTPUTS["score"]}})
    except Exception as exc:  # noqa: BLE001
        _failed(receipt, exc)
    receipt.update({"wall_seconds": round(time.time() - started, 1), "worker_pid": os.getpid(),
                    "peak_rss_mib": p01.peak_rss_mib()})
    common.write_json(out_dir / "score_receipt.json", receipt)
    return receipt


# --------------------------------------------------------------------------
# subcommands
# --------------------------------------------------------------------------

def _phase_done(out: Path, phase: str) -> bool:
    return common.receipt_succeeded(out / f"{phase}_receipt.json", OUTPUTS[phase])


def _prepare(out: Path, phase: str, *, retry_failed: bool) -> bool:
    """True when the phase should run; a failed receipt blocks unless --retry-failed (then it is moved aside)."""

    if _phase_done(out, phase):
        return False
    receipt = out / f"{phase}_receipt.json"
    if receipt.is_file():
        if not retry_failed:
            return False
        common.keep_failed_receipt(receipt)
    return True


def _encoder(args: argparse.Namespace) -> Any:
    return p01.Encoder(args.dinov2_repository, args.dinov2_checkpoint, device=args.device, protocol=p01.load_protocol())


def first_with_events(protocol: dict[str, Any], args: argparse.Namespace, reading: dict[str, Any],
                      episodes: dict[str, int]) -> str:
    """The first P2-dev episode (manifest order) whose released P2-02 history has a 102-0 event, so the trial times
    a real crop workload."""

    for episode in episodes:
        job = replay.job_dir(Path(args.p2_02_out), reading, episode, int(protocol["sample"]["seed"]),
                             protocol["sample"]["variant"])
        common.refuse_paths([job], reader=READER)
        if (job / "history.json.gz").is_file() and common.load_json_gz(job / "history.json.gz")["continuity_events"]:
            return episode
    raise common.EntryRefusal("no P2-dev history with a 102-0 event under --p2-02-out")


def cmd_trial(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    state = common.code_state()
    _, reading, episodes = sample(protocol)
    episode = args.episode_id or first_with_events(protocol, args, reading, episodes)
    if episode not in episodes:
        raise common.EntryRefusal(f"{episode} is not a P2-dev episode")
    task = tasks_for(protocol, args, [episode], episodes, state["commit"])[0]
    task["out"] = str(Path(args.out) / "trial" / episode)
    info = common.resources()
    workers = common.cpu_workers(info)
    say(f"trial on {episode} ({episodes[episode]} frames), loader workers {workers}")
    receipts = {"plan": plan_phase(task)}
    if receipts["plan"]["status"] == "succeeded":
        receipts["encode"] = encode_phase(task, _encoder(args), loader_workers=workers, batch_size=args.batch_size)
        if receipts["encode"]["status"] == "succeeded":
            receipts["score"] = score_phase(task)
    failed = [name for name in PHASES if receipts.get(name, {}).get("status") != "succeeded"]
    k1 = receipts["plan"].get("k1_failures")
    scale = sum(episodes.values()) / episodes[episode]
    report = {
        "step": "P2-02h trial", "episode_id": episode, "code": state, "written_utc": common.utc_now(),
        "status": "succeeded" if not failed and k1 == 0 else "failed", "failed_phases": failed, "k1_failures": k1,
        "receipts": receipts, "workers": {"resources": info, "loader_workers": workers, "batch_size": args.batch_size},
        "prediction_for_p2_dev": None if failed else {
            "frames": sum(episodes.values()), "scale_by_frames": round(scale, 2),
            "plan_cpu_h": round(receipts["plan"]["wall_seconds"] * scale / 3600, 2),
            "encode_wall_h": round(receipts["encode"]["wall_seconds"] * scale / 3600, 2),
            "score_cpu_h": round(receipts["score"]["wall_seconds"] * scale / 3600, 2)},
    }
    common.write_json(Path(args.out) / "trial.json", report)
    if failed:
        detail = receipts[failed[0]].get("detail", "") if failed[0] in receipts else "not reached"
        say(f"trial failed in {failed[0]}: {detail[:400]}")
        return 1
    say(f"trial: {receipts['plan']['events']} events, {receipts['plan']['views']} views, "
        f"{receipts['encode']['crop_views']} crop passes in {receipts['encode']['gpu_seconds']} GPU-s; "
        f"K1 failures {k1}; predicted encode {report['prediction_for_p2_dev']['encode_wall_h']} h")
    return 0 if k1 == 0 else 3


def cmd_run(args: argparse.Namespace) -> int:
    from multiprocessing import get_context

    protocol = load_protocol()
    state = common.code_state()
    if state["dirty"] and not args.allow_dirty:
        raise common.EntryRefusal("tracked files differ from HEAD; commit first (or --allow-dirty for a dry check)")
    trial_path = Path(args.out) / "trial.json"
    trial = common.load_json(trial_path) if trial_path.is_file() else {}
    if trial.get("status") != "succeeded" or (trial.get("code") or {}).get("commit") != state["commit"]:
        raise common.EntryRefusal(f"trial.json must record success at {str(state['commit'])[:12]}; run the trial first")
    _, _, episodes = sample(protocol)
    tasks = tasks_for(protocol, args, list(episodes), episodes, state["commit"])
    info = common.resources()
    cpu = common.cpu_workers(info)
    run_log: dict[str, Any] = {"step": "P2-02h run", "code": state, "started_utc": common.utc_now(),
                               "episodes": list(episodes), "resources": info, "phases": {}}
    context = get_context("fork" if hasattr(os, "fork") else "spawn")
    order = sorted(tasks, key=lambda task: -episodes[task["episode_id"]])  # largest episode first

    def cpu_phase(phase: str, function: Callable[[dict[str, Any]], dict[str, Any]], per_worker_gib: float) -> None:
        todo = [task for task in order if all(_phase_done(Path(task["out"]), p) for p in PHASES[:PHASES.index(phase)])
                and _prepare(Path(task["out"]), phase, retry_failed=args.retry_failed)]
        memory = common.memory_workers(info, reserve_gib=RESERVE_GIB, per_worker_gib=per_worker_gib)
        workers = max(1, min(cpu, memory or cpu, len(todo) or 1))
        run_log["phases"][phase] = {"requested_workers": cpu, "memory_cap": memory, "workers": workers, "tasks": len(todo),
                                    "order": "largest episode first", "per_worker_gib_assumed": per_worker_gib}
        say(f"{phase}: {len(todo)} episodes on {workers} workers")
        if not todo:
            return
        with context.Pool(workers) as pool:
            for n, receipt in enumerate(pool.imap_unordered(function, todo), start=1):
                say(f"{phase} {receipt['episode_id']}: {receipt['status']} ({receipt['wall_seconds']} s) [{n}/{len(todo)}]")

    cpu_phase("plan", plan_phase, PLAN_WORKER_GIB)
    todo = [task for task in order if _phase_done(Path(task["out"]), "plan")
            and _prepare(Path(task["out"]), "encode", retry_failed=args.retry_failed)]
    run_log["phases"]["encode"] = {"gpu_processes": 1, "loader_workers": cpu, "batch_size": args.batch_size,
                                   "tasks": len(todo), "order": "largest episode first"}
    if todo:
        encoder = _encoder(args)
        for n, task in enumerate(todo, start=1):
            receipt = encode_phase(task, encoder, loader_workers=cpu, batch_size=args.batch_size)
            say(f"encode {task['episode_id']}: {receipt['status']} ({receipt['wall_seconds']} s) [{n}/{len(todo)}]")
    cpu_phase("score", score_phase, SCORE_WORKER_GIB)
    status = {task["episode_id"]: {phase: _phase_done(Path(task["out"]), phase) for phase in PHASES} for task in tasks}
    run_log.update({"finished_utc": common.utc_now(), "status": status,
                    "complete": all(all(v.values()) for v in status.values())})
    common.write_json(Path(args.out) / "run_receipt.json", run_log)
    say(f"complete: {run_log['complete']} ({sum(all(v.values()) for v in status.values())}/{len(tasks)} episodes)")
    return 0 if run_log["complete"] else 1


def cmd_report(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    state = common.code_state()
    _, _, episodes = sample(protocol)
    out = Path(args.out) / "episodes"
    missing = [e for e in episodes if not all(_phase_done(out / e, phase) for phase in PHASES)]
    if missing:
        raise common.EntryRefusal(f"{len(missing)} episodes incomplete (first: {missing[0]}); the report merges complete runs only")
    groups, k1_failures, commits, reid = [], {}, set(), set()
    crop = {"crop_views": 0, "fallback_to_f": 0, "fallback_per_bin": {}}
    views = unlabelled = events = 0
    for episode in sorted(episodes):  # merge order: episode ID
        groups.append(common.load_json_gz(out / episode / "rows.json.gz"))
        summary = common.load_json(out / episode / "episode.json")
        events += int(summary["events"])
        views += int(summary["views"])
        unlabelled += int(summary["unlabelled"])
        for key, value in summary["k1_failures"].items():
            k1_failures[f"{episode}|{key}"] = value
        crop["crop_views"] += int(summary["crop"]["crop_views"])
        crop["fallback_to_f"] += int(summary["crop"]["fallback_to_f"])
        for name, value in summary["crop"]["fallback_per_bin"].items():
            crop["fallback_per_bin"][name] = crop["fallback_per_bin"].get(name, 0) + int(value)
        reid.add(summary["reid_weights_sha256"])
        for phase in PHASES:
            commits.add(common.load_json(out / episode / f"{phase}_receipt.json")["code_commit"])
    if len(commits) != 1 or len(reid) != 1:
        raise common.EntryRefusal(f"episodes were produced at {len(commits)} commits / {len(reid)} ReID heads")
    rows = gallery.iter_rows(groups)
    checks = {"K1": {"passed": not k1_failures, "failures": k1_failures},
              "K2": {"passed": True, "note": "enforced inside plan and encode; a failure stops that episode's phase"},
              "K3": {"crop": {**crop, "fallback_per_bin": dict(sorted(crop["fallback_per_bin"].items()))}},
              "events": {"registered": int(protocol["sample"]["events"]), "found": events, "scored": len(rows),
                         "passed": events == int(protocol["sample"]["events"]) == len(rows)}}
    passed = checks["K1"]["passed"] and checks["events"]["passed"]
    report: dict[str, Any] = {
        "schema_version": gallery.SCHEMA_VERSION, "step": "P2-02h report", "decision_record": protocol["decision"],
        "code": state, "run_commit": sorted(commits)[0], "written_utc": common.utc_now(),
        "protocol_sha256": common.file_sha256(PROTOCOL_PATH), "reid_weights_sha256": sorted(reid)[0],
        "episodes": sorted(episodes), "frames": sum(episodes.values()), "merge_order": "episode ID",
        "views": views, "unlabelled_fragments": unlabelled, "mechanism_checks": checks, "passed": passed,
        "status": {"implemented": True, "verified_by": "unit tests on synthetic fixtures; the run itself is the reading"},
    }
    if passed:
        rule = gallery.registered_rule(rows)
        report.update({"rule": rule, "tables": gallery.summarise(rows, rule)})
        say(f"carried cells: {rule['carried'] or 'none'} (tau* {rule['tau_star']}); {len(rows)} events, "
            f"{len({row['episode_id'] for row in rows})} houses")
    else:
        say(f"mechanism checks failed: K1 {len(k1_failures)} events, event count {checks['events']}; no rule applied")
    common.write_json(args.export, report)
    say(f"wrote {args.export}")
    return 0 if passed else 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def inputs(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data-root", default="/root/autodl-tmp", help="the hf_fetch --dest of the P2-dev data")
        p.add_argument("--p2-02-out", default="/root/autodl-tmp/p2-02-out", help="the released P2-02 output root")
        p.add_argument("--out", required=True, help="P2-02h output root (outside Git)")
        p.add_argument("--reid-head", default=None, help="default: <data root>/<P2-02 restore.reid.instance>")
        p.add_argument("--dinov2-repository", required=True)
        p.add_argument("--dinov2-checkpoint", required=True)
        p.add_argument("--device", default="cuda")
        p.add_argument("--batch-size", type=int, default=64)

    p = sub.add_parser("trial", help="the first P2-dev episode, timings and the prediction")
    inputs(p)
    p.add_argument("--episode-id", default=None, help="default: the first P2-dev episode with an event")
    p.set_defaults(func=cmd_trial)
    p = sub.add_parser("run", help="every P2-dev episode, resumable")
    inputs(p)
    p.add_argument("--retry-failed", action="store_true", help="move failed receipts aside and run those phases again")
    p.add_argument("--allow-dirty", action="store_true")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("report", help="merge, check, tables and the registered rule")
    p.add_argument("--out", required=True)
    p.add_argument("--export", required=True)
    p.set_defaults(func=cmd_report)
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
