#!/usr/bin/env python3
"""P2-03b C side files (DECISIONS P2-03b-P item 4): trial, run and check, per front end and split.

The rule and the file format are in ``src/identity_revision/p2_03b_side.py``; the crop pass reuses P2-01's reviewed
pieces exactly as P2-02h does (``p2_02h.CropInputs``/``encode_crops``, ``p2_01_core.pool_crop``, the DINOv2 ViT-B/14
loader ``p2_01_separability.Encoder``), and C·P goes through the front end's frozen ReID head (instance: the S1-04 head;
SAM 2.1: ``154776d``), each checked against its pinned digest.  No label, history or private file is read.

Subcommands:

  trial  one episode (the first of the split, or --episode-id) through plan, encode and seal into
         <out>/side/<front end>/<split>/trial/<episode>; timings and the predicted run time into
         <out>/side/<front end>/<split>/trial.json.  Exit 0 on success, 1 when a phase failed.
  run    every episode of the split in three resumable phases: plan (CPU pool over episodes), encode (one GPU process,
         data-loader workers = the CPU worker count), seal (CPU pool).  Refuses unless trial.json records success at
         the same commit.  Exit 0 complete, 1 incomplete (a rerun resumes; --retry-failed moves failed receipts aside).
  check  re-read every side.npz of the split, recompute its seal and write <out>/side/<front end>/<split>/check.json
         (status counts summed).  Exit 0 when every episode has a sealed side file, 1 otherwise.

Splits: ``train`` and ``validation`` read ``episodes.<front end>.<split>`` of the S3-03 input record; ``p2_dev`` the 60
P2-dev episodes of the P2-02 protocol (train roots).  Phase outputs per episode: plan.json.gz (the views), f.npz
(cached F of every fragment), c.npz (pooled crops, NaN where the floor refused), side.npz (the sealed side file) and
one *_receipt.json per phase.  Readers refuse any path containing ``/test/`` or ``s3-05-run`` and any path a test-root
marker covers.

Example (server; resolve the paths there, do not guess them):

  python -X utf8 ops/p2/p2_03b_side.py trial --front-end instance --split p2_dev --data-root /root/autodl-tmp \
      --out /root/autodl-tmp/p2_runs/p2-03b --dinov2-repository <dinov2 repository> \
      --dinov2-checkpoint <dinov2_vitb14_pretrain.pth>
  python -X utf8 ops/p2/p2_03b_side.py run   (same arguments)
  python -X utf8 ops/p2/p2_03b_side.py check --front-end instance --split p2_dev --out /root/autodl-tmp/p2_runs/p2-03b
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)
import p2_01_separability as p01  # noqa: E402
import p2_02_replay as replay  # noqa: E402
import p2_02h  # noqa: E402

import numpy as np  # noqa: E402

from identity_revision import p2_01_core as core  # noqa: E402
from identity_revision import p2_03b_side as side  # noqa: E402

PROTOCOL_PATH = common.ROOT / "configs" / "p2" / "p2_03b_protocol.json"
READER = "p2_03b_side"
SPLITS = ("p2_dev", "train", "validation")
PHASES = ("plan", "encode", "seal")
OUTPUTS = {"plan": ("plan.json.gz", "f.npz"), "encode": ("c.npz",), "seal": ("side.npz",)}
PLAN_WORKER_GIB = 1.5
SEAL_WORKER_GIB = 2.0
RESERVE_GIB = 8.0


def say(text: str) -> None:
    print(f"[p2-03b side {time.strftime('%H:%M:%S')}] {text}", flush=True)


def load_protocol() -> dict[str, Any]:
    protocol = common.load_json(PROTOCOL_PATH)
    try:
        side.validate_protocol(protocol)
    except side.P2SideError as exc:
        raise common.EntryRefusal(f"{PROTOCOL_PATH.name} differs from the registered side constants: {exc}") from exc
    return protocol


def mask_source(front_end: str) -> str:
    from vsmt import lean_frontend_cache as fc

    return {"instance": fc.MASK_SOURCE_INSTANCE, "sam2": fc.MASK_SOURCE_SAM2}[front_end]


def episodes_of(protocol: dict[str, Any], front_end: str, split: str) -> dict[str, int]:
    """Episode -> frames, in the record's order.

    P2-dev keeps the 60 P2-02 episodes that are usable for the front end, i.e. listed in
    episodes.<front end>.train of the episodes file: all 60 for instance, 58 for SAM 2.1
    (train-05095 and train-06760 have no S3-02 SAM 2.1 cache).
    """

    record = common.load_json(common.ROOT / protocol["side"]["episodes"])
    if split == "p2_dev":
        usable = {str(row["episode_id"]) for row in record["episodes"][front_end]["train"]}
        dev = replay.reading_episodes(replay.load_protocol(), {"set": "p2_dev", "front_end": front_end})
        return {episode: frames for episode, frames in dev.items() if episode in usable}
    return {str(row["episode_id"]): int(row["frames"]) for row in record["episodes"][front_end][split]}


def split_root(out: Path, front_end: str, split: str) -> Path:
    return Path(out) / "side" / front_end / split


def tasks_for(protocol: dict[str, Any], args: argparse.Namespace, episodes: dict[str, int], commit: str | None,
              *, trial: bool = False) -> list[dict[str, Any]]:
    restore = protocol["side"]["restore"]
    roots = "train" if args.split in ("p2_dev", "train") else "validation"
    data = Path(args.data_root)
    reid = Path(args.reid_head) if args.reid_head else data / restore["reid"][args.front_end]
    common.refuse_paths([reid], reader=READER)
    sha = p01.descriptor_asset_sha256s()
    base = split_root(Path(args.out), args.front_end, args.split) / ("trial" if trial else "episodes")
    out = []
    for episode, frames in episodes.items():
        paths = {"raw": data / restore["raw"][roots] / episode, "cache": data / restore["cache"][args.front_end][roots] / episode}
        common.refuse_paths(paths.values(), reader=READER)
        out.append({"episode_id": episode, "front_end": args.front_end, "split": args.split, "frames": int(frames),
                    **{name: str(path) for name, path in paths.items()}, "out": str(base / episode), "commit": commit,
                    "descriptor_asset_sha256s": sha, "reid_head": str(reid)})
    return out


def projector_for(reid_head: str, front_end: str) -> tuple[Callable[[Any], list[list[float]]], str]:
    """The front end's frozen ReID head, checked against the digest pinned for its mask source (ruling 84-1 (b))."""

    from vsmt import lean_assignment as la
    from vsmt import lean_runner as lr

    payload = common.load_json(reid_head)
    return lr.descriptor_projector(payload, expected_sha256=la.reid_weights_sha256_for(mask_source(front_end)),
                                   device="cpu"), payload["sha256"]


# --------------------------------------------------------------------------
# phases
# --------------------------------------------------------------------------

def _finish(receipt: dict[str, Any], out_dir: Path, phase: str, started: float) -> dict[str, Any]:
    receipt.update({"wall_seconds": round(time.time() - started, 1), "worker_pid": os.getpid(),
                    "peak_rss_mib": p01.peak_rss_mib()})
    common.write_json(out_dir / f"{phase}_receipt.json", receipt)
    return receipt


def plan_phase(task: dict[str, Any]) -> dict[str, Any]:
    """Every fragment of every frame: key, slot, mask digest, crop window and planned status; the cached F."""

    import lean_s1_03_cache as cache_runner
    import lean_s2_04_evaluate_episode as s2_04

    started = time.time()
    out_dir = Path(task["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {"phase": "plan", "episode_id": task["episode_id"], "front_end": task["front_end"],
                               "code_commit": task["commit"], "started_utc": common.utc_now()}
    try:
        cache = Path(task["cache"])
        seal, frame_paths = s2_04.verify_cache_episode(cache, task["descriptor_asset_sha256s"],
                                                       mask_source=mask_source(task["front_end"]))
        if len(frame_paths) != int(task["frames"]):
            raise ValueError(f"cache has {len(frame_paths)} frames, the episode record {task['frames']}")
        views: list[dict[str, Any]] = []
        f_rows: list[Any] = []
        for index, path in enumerate(frame_paths):
            if path.name != f"{index:04d}{cache_runner.FRAME_FILE_SUFFIX}":
                raise ValueError(f"cache frame {path.name} is not frame {index}")
            frame = cache_runner.load_cache_frame(path)
            masks = cache_runner.read_masks_file(cache / f"{index:04d}{cache_runner.MASK_FILE_SUFFIX}")
            rows = side.plan_frame(index + 1, str(frame["frame_digest"]), frame["fragments"], masks["masks"],
                                   masks["mask_sha256"])
            views.extend(rows)
            f_rows.extend(frame["fragments"][row["slot"]]["descriptor_vitb14"] for row in rows)
        counts = {status: sum(1 for v in views if v["status"] == status) for status in side.STATUSES}
        common.write_json_gz(out_dir / "plan.json.gz", {"episode_id": task["episode_id"], "front_end": task["front_end"],
                                                        "frames": len(frame_paths), "episode_seal_sha256": seal["payload_sha256"],
                                                        "views": views, "counts": counts})
        np.savez(out_dir / "f.npz", keys=np.asarray([v["key"] for v in views], dtype=str),
                 F=np.asarray(f_rows, dtype=np.float32) if f_rows else np.zeros((0, side.RAW_WIDTH), np.float32))
        receipt.update({"status": "succeeded", "frames": len(frame_paths), "views": len(views), "counts": counts,
                        "outputs": {name: common.file_sha256(out_dir / name) for name in OUTPUTS["plan"]}})
    except Exception as exc:  # noqa: BLE001  (the receipt keeps the failure; nothing is retried silently)
        p2_02h._failed(receipt, exc)
    return _finish(receipt, out_dir, "plan", started)


def encode_phase(task: dict[str, Any], encoder: Any, *, loader_workers: int, batch_size: int) -> dict[str, Any]:
    """The crop pass of the crop views (P2-01 item 4); the public frame digest is recomputed for every frame read."""

    import lean_s1_03_cache as cache_runner

    started = time.time()
    out_dir = Path(task["out"])
    receipt: dict[str, Any] = {"phase": "encode", "episode_id": task["episode_id"], "front_end": task["front_end"],
                               "code_commit": task["commit"], "started_utc": common.utc_now(),
                               "loader_workers": loader_workers, "batch_size": batch_size}
    try:
        plan = common.load_json_gz(out_dir / "plan.json.gz")
        by_tick: dict[int, list[dict[str, Any]]] = {}
        for view in plan["views"]:
            if side.needs_crop_pass(view):
                by_tick.setdefault(int(view["tick"]), []).append(view)
        groups = sorted(by_tick.items())
        config = cache_runner.descriptor_configs(cache_runner.frozen_frontend())["vitb14"]
        dataset = p2_02h.CropInputs(task["raw"], task["cache"], groups, config)
        images_before, seconds_before = encoder.images, encoder.seconds
        crops: dict[str, Any] = {}
        for key, grid, mask in p2_02h.encode_crops(p01._loader(dataset, loader_workers), encoder, batch_size=batch_size):
            crops[key] = core.pool_crop(grid, mask, config)
        expected = sorted(view["key"] for _, views in groups for view in views)
        if sorted(crops) != expected:
            raise ValueError(f"{len(crops)} crops pooled, {len(expected)} planned")
        rows = [crops[key] if crops[key] is not None else np.full(side.RAW_WIDTH, np.nan, np.float32) for key in expected]
        np.savez(out_dir / "c.npz", keys=np.asarray(expected, dtype=str),
                 C=np.stack(rows).astype(np.float32) if rows else np.zeros((0, side.RAW_WIDTH), np.float32))
        receipt.update({"status": "succeeded", "crop_views": len(expected), "frames_read": len(groups),
                        "floor_refusals": sum(1 for v in crops.values() if v is None),
                        "images": encoder.images - images_before, "gpu_seconds": round(encoder.seconds - seconds_before, 1),
                        "peak_vram_reserved_mib": encoder.peak_reserved_mib(),
                        "outputs": {name: common.file_sha256(out_dir / name) for name in OUTPUTS["encode"]}})
    except Exception as exc:  # noqa: BLE001
        p2_02h._failed(receipt, exc)
    return _finish(receipt, out_dir, "encode", started)


def seal_phase(task: dict[str, Any]) -> dict[str, Any]:
    """Raw C per fragment (crop, else F), C·P through the front end's ReID head, the sealed side file."""

    started = time.time()
    out_dir = Path(task["out"])
    receipt: dict[str, Any] = {"phase": "seal", "episode_id": task["episode_id"], "front_end": task["front_end"],
                               "code_commit": task["commit"], "started_utc": common.utc_now()}
    try:
        import torch

        torch.set_num_threads(1)  # one thread per pool worker
        plan = common.load_json_gz(out_dir / "plan.json.gz")
        with np.load(out_dir / "f.npz") as stored:
            raw_f = {str(key): row for key, row in zip(stored["keys"], stored["F"])}
        with np.load(out_dir / "c.npz") as stored:
            raw_c = {str(key): (None if np.isnan(row).any() else row) for key, row in zip(stored["keys"], stored["C"])}
        projector, reid_sha = projector_for(task["reid_head"], task["front_end"])
        rows = side.side_rows(plan["views"], raw_f, raw_c, projector)
        header = side.write_side(out_dir / "side.npz", rows, episode_id=task["episode_id"], front_end=task["front_end"],
                                 reid_payload_sha256=reid_sha)
        receipt.update({"status": "succeeded", "fragments": header["fragments"], "status_counts": header["status_counts"],
                        "seal": header["seal"],
                        "outputs": {name: common.file_sha256(out_dir / name) for name in OUTPUTS["seal"]}})
    except Exception as exc:  # noqa: BLE001
        p2_02h._failed(receipt, exc)
    return _finish(receipt, out_dir, "seal", started)


def _phase_done(out: Path, phase: str) -> bool:
    return common.receipt_succeeded(out / f"{phase}_receipt.json", OUTPUTS[phase])


def _prepare(out: Path, phase: str, *, retry_failed: bool) -> bool:
    if _phase_done(out, phase):
        return False
    receipt = out / f"{phase}_receipt.json"
    if receipt.is_file():
        if not retry_failed:
            return False
        common.keep_failed_receipt(receipt)
    return True


# --------------------------------------------------------------------------
# subcommands
# --------------------------------------------------------------------------

def cmd_trial(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    state = common.code_state()
    episodes = episodes_of(protocol, args.front_end, args.split)
    episode = args.episode_id or next(iter(episodes))
    if episode not in episodes:
        raise common.EntryRefusal(f"{episode} is not a {args.split} episode of {args.front_end}")
    task = tasks_for(protocol, args, {episode: episodes[episode]}, state["commit"], trial=True)[0]
    info = common.resources()
    workers = common.cpu_workers(info)
    say(f"trial on {episode} ({episodes[episode]} frames), loader workers {workers}")
    receipts = {"plan": plan_phase(task)}
    if receipts["plan"]["status"] == "succeeded":
        receipts["encode"] = encode_phase(task, p2_02h._encoder(args), loader_workers=workers, batch_size=args.batch_size)
        if receipts["encode"]["status"] == "succeeded":
            receipts["seal"] = seal_phase(task)
    failed = [name for name in PHASES if receipts.get(name, {}).get("status") != "succeeded"]
    scale = sum(episodes.values()) / episodes[episode]
    report = {"step": "P2-03b side trial", "front_end": args.front_end, "split": args.split, "episode_id": episode,
              "code": state, "written_utc": common.utc_now(), "status": "failed" if failed else "succeeded",
              "failed_phases": failed, "receipts": receipts,
              "workers": {"resources": info, "loader_workers": workers, "batch_size": args.batch_size},
              "prediction": None if failed else {
                  "episodes": len(episodes), "frames": sum(episodes.values()), "scale_by_frames": round(scale, 2),
                  "plan_cpu_h": round(receipts["plan"]["wall_seconds"] * scale / 3600, 2),
                  "encode_wall_h": round(receipts["encode"]["wall_seconds"] * scale / 3600, 2),
                  "seal_cpu_h": round(receipts["seal"]["wall_seconds"] * scale / 3600, 2)}}
    common.write_json(split_root(Path(args.out), args.front_end, args.split) / "trial.json", report)
    if failed:
        detail = receipts[failed[0]].get("detail", "") if failed[0] in receipts else "not reached"
        say(f"trial failed in {failed[0]}: {detail[:400]}")
        return 1
    say(f"trial: {receipts['plan']['views']} fragments, {receipts['encode']['crop_views']} crop passes in "
        f"{receipts['encode']['gpu_seconds']} GPU-s; predicted encode {report['prediction']['encode_wall_h']} h")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from multiprocessing import get_context

    protocol = load_protocol()
    state = common.code_state()
    if state["dirty"] and not args.allow_dirty:
        raise common.EntryRefusal("tracked files differ from HEAD; commit first (or --allow-dirty for a dry check)")
    root = split_root(Path(args.out), args.front_end, args.split)
    trial = common.load_json(root / "trial.json") if (root / "trial.json").is_file() else {}
    if trial.get("status") != "succeeded" or (trial.get("code") or {}).get("commit") != state["commit"]:
        raise common.EntryRefusal(f"trial.json must record success at {str(state['commit'])[:12]}; run the trial first")
    episodes = episodes_of(protocol, args.front_end, args.split)
    tasks = tasks_for(protocol, args, episodes, state["commit"])
    info = common.resources()
    cpu = common.cpu_workers(info)
    run_log: dict[str, Any] = {"step": "P2-03b side run", "front_end": args.front_end, "split": args.split,
                               "code": state, "started_utc": common.utc_now(), "episodes": list(episodes),
                               "resources": info, "phases": {}}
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
        encoder = p2_02h._encoder(args)
        for n, task in enumerate(todo, start=1):
            receipt = encode_phase(task, encoder, loader_workers=cpu, batch_size=args.batch_size)
            say(f"encode {task['episode_id']}: {receipt['status']} ({receipt['wall_seconds']} s) [{n}/{len(todo)}]")
    cpu_phase("seal", seal_phase, SEAL_WORKER_GIB)
    status = {task["episode_id"]: {phase: _phase_done(Path(task["out"]), phase) for phase in PHASES} for task in tasks}
    run_log.update({"finished_utc": common.utc_now(), "status": status,
                    "complete": all(all(v.values()) for v in status.values())})
    common.write_json(root / "run_receipt.json", run_log)
    say(f"complete: {run_log['complete']} ({sum(all(v.values()) for v in status.values())}/{len(tasks)} episodes)")
    return 0 if run_log["complete"] else 1


def side_path(out: Path, front_end: str, split: str, episode: str) -> Path:
    """Where the stage reads one episode's side file."""

    return split_root(out, front_end, split) / "episodes" / episode / "side.npz"


def cmd_check(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    episodes = episodes_of(protocol, args.front_end, args.split)
    totals: dict[str, int] = {}
    missing, broken, seals = [], {}, {}
    for episode in episodes:
        path = side_path(Path(args.out), args.front_end, args.split, episode)
        if not path.is_file():
            missing.append(episode)
            continue
        try:
            header = side.read_side(path, front_end=args.front_end, episode_id=episode)["header"]
        except side.P2SideError as exc:
            broken[episode] = str(exc)
            continue
        seals[episode] = header["seal"]
        for status, count in header["status_counts"].items():
            totals[status] = totals.get(status, 0) + int(count)
    report = {"step": "P2-03b side check", "front_end": args.front_end, "split": args.split,
              "written_utc": common.utc_now(), "episodes": len(episodes), "sealed": len(seals), "missing": missing,
              "broken": broken, "status_counts": dict(sorted(totals.items())), "seals": seals,
              "passed": not missing and not broken}
    common.write_json(split_root(Path(args.out), args.front_end, args.split) / "check.json", report)
    say(f"check: {len(seals)}/{len(episodes)} sealed, {len(missing)} missing, {len(broken)} broken; {report['status_counts']}")
    return 0 if report["passed"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("trial", "run", "check"):
        command = sub.add_parser(name)
        command.add_argument("--front-end", choices=side.FRONT_ENDS, required=True)
        command.add_argument("--split", choices=SPLITS, required=True)
        command.add_argument("--out", required=True)
        if name == "check":
            continue
        command.add_argument("--data-root", required=True)
        command.add_argument("--reid-head", default=None, help="override of the registered ReID head path")
        command.add_argument("--dinov2-repository", required=True)
        command.add_argument("--dinov2-checkpoint", required=True)
        command.add_argument("--device", default="cuda")
        command.add_argument("--batch-size", type=int, default=64)
        if name == "trial":
            command.add_argument("--episode-id", default=None)
        else:
            command.add_argument("--retry-failed", action="store_true")
            command.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)
    try:
        return {"trial": cmd_trial, "run": cmd_run, "check": cmd_check}[args.command](args)
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
