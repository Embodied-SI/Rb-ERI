#!/usr/bin/env python3
"""D-224-REV part F: the ID decoder after MOTIP (``vsmt.lean_id_decoder``) against Rb-ERI's small heads, validation only.

Two cells at seed 7 (``configs/vsmt/lean_review_iddec.json``): ``IDDec-AssocOnly`` (the frozen AssocOnly path, BIND and
BIRTH) and ``IDDec-Lifecycle`` (the frozen Rb-ERI path with an existence MLP of Rb-ERI's recipe).  The decoder replaces
the association and birth heads only.  Every pass and audit is the frozen entry of the base commit (``dea8c20``) run in
a child process (``child``) that first replaces three attributes of the frozen modules in its own memory:

  ``lean_runner.run_episode``          drives ``lean_id_decoder.run_frame`` (bind, frozen run_frame, store) for a cell,
                                       or the frozen ELU-P run with the store kept beside it (round-0 harvest)
  ``lean_model.LeanScorer``            builds the cell's scorer from the heads the entry loaded: the decoder with the
                                       existence MLP of those heads (Lifecycle), the decoder alone (AssocOnly), or the
                                       heads themselves behind the IDDec path (stand-in, check C-F1)
  ``EpisodeTeacher.label_frame``       after the frozen labelling, writes the frame's decoder record (harvest), counts
                                       the open-loop agreement of the scores with the teacher (check C-F3) and the frame
                                       gap of each judged re-observation's carriers (MOTIP's 30-frame miss tolerance)

No file of the frozen worktree changes.  Step IDs and subcommands (``--front`` names one released front end):

  IDD-1  plan        every input of the front end and the frozen worktree; writes <out>/<front>/plan.json; exit 3 with
                     the problems listed
  IDD-2  trial       check C-F1 (both cells with the S3-04 seed-7 heads behind the IDDec path against the S3-03 audit of
                     the trial episode) and one untrained decoder of the registered sizes on the same episode, for the
                     cost prediction; exit 3 when C-F1 fails
  IDD-3  harvest     --round 0: ELU-P at the rollout configuration on every train episode, with teacher records and
                     decoder records; --round 1 --cell C: the cell's round-0 decoder (and round-0 existence head) at the
                     round-1 rollout configuration
  IDD-4  vocabulary  K from the largest round-0 frame and the recall budget (``decoder.vocabulary_rule``); writes
                     <out>/<front>/vocabulary.json
  IDD-5  train       --round 0: one decoder on the round-0 records (shared by both cells, as Rb-ERI's and AssocOnly's
                     round-0 association heads start from the same records); --round 1 --cell C: on round 0 plus the
                     cell's round-1 records.  GPU when present.  Resumes from its per-epoch checkpoint
  IDD-6  existence   --round 0|1: the frozen ``s3_03_train.py`` for arm VSMT-lean on the round's records (Lifecycle only)
  IDD-7  run         both cells and the Rb-ERI stand-in (seed-7 heads behind the IDDec path, for C-F3 and a second
                     C-F1 on every episode) on the 43 validation episodes, full audits
  IDD-8  report      the reading into --export (results/vsmt_lean_review_iddec_<commit>.json); refused unless every job
                     of the run succeeded
  IDD-7 and IDD-8 with --decoder-round 0 (ruling of 2026-12-22): the cells with the shared round-0 decoder and, for
                     the Lifecycle cell, the round-0 existence head, into <out>/<front>/run_r0 (--cell names one cell);
                     the report reuses the IDD-7 stand-in and adds the registered round-0 reading

Resume, the read boundary, the thread environment and the worker rule are those of ``review_diagnostics.py``: a
succeeded job is kept, a failed one is skipped unless --retry-failed, an interrupted one is set aside and run again;
nothing is deleted.  Every train source must be an S3 train episode; no validation house is trained on and no test
path is read.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import itertools
import json
import math
import os
import runpy
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
CONFIG_PATH = ROOT / "configs" / "vsmt" / "lean_review_iddec.json"
DECODER_MODULE = ROOT / "src" / "vsmt" / "lean_id_decoder.py"
SCHEMA = "lean-review-iddec-v1"
S2_04_ENTRY = "ops/vsmt/lean_s2_04_evaluate_episode.py"
TRAIN_ENTRY = "ops/vsmt/s3_03_train.py"
RECORDS_FILE = "decoder_records.jsonl.gz"
OBSERVATIONS_FILE = "observations.jsonl.gz"
SIDE_FILE = "side.json"
DECODER_FILE = "decoder.pt"
DECODER_META = "decoder.json"
STAND_IN = "Rb-ERI-standin"
RUN_STEP = {1: "run", 0: "run_r0"}
EXISTENCE_FILE = {1: "weights_grouped.json", 0: "weights.json"}


def _rd():
    for item in (ROOT / "src", HERE.parent, ROOT):
        if str(item) not in sys.path:
            sys.path.insert(0, str(item))
    import review_diagnostics

    return review_diagnostics


def _hy():
    _rd()
    import review_hybrid

    return review_hybrid


def load_configs() -> tuple[dict[str, Any], dict[str, Any]]:
    rd = _rd()
    mine = rd.load_json(CONFIG_PATH)
    if mine.get("schema_version") != SCHEMA:
        raise rd.EntryRefusal("configuration schema differs")
    return mine, rd.load_config(ROOT / mine["base"])


# --------------------------------------------------------------------------
# inside the child process: the frozen entry behind the IDDec path
# --------------------------------------------------------------------------

def load_decoder_module() -> Any:
    """``lean_id_decoder`` from this checkout, importing the ``vsmt`` modules already on sys.path (the frozen ones)."""

    spec = importlib.util.spec_from_file_location("vsmt.lean_id_decoder", DECODER_MODULE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["vsmt.lean_id_decoder"] = module
    spec.loader.exec_module(module)
    return module


def save_decoder(decoder: Any, directory: Path, *, training: Mapping[str, Any], dec: Any) -> dict[str, Any]:
    import torch

    rd = _rd()
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(decoder.state_dict(), directory / DECODER_FILE)
    meta = {"observation_width": int(decoder.observation_width), "vocabulary": int(decoder.vocabulary),
            "trajectory_length": int(dec.TRAJECTORY_LENGTH), "parameters": int(dec.parameter_count(decoder)),
            "sizes": {"layers": dec.LAYERS, "heads": dec.HEADS, "model_dim": dec.MODEL_DIM, "ffn_dim": dec.FFN_DIM,
                      "gap_buckets": dec.GAP_BUCKETS},
            "sha256": rd.file_sha256(directory / DECODER_FILE), "training": dict(training)}
    rd.write_json(directory / DECODER_META, meta)
    return meta


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_decoder(directory: Path, dec: Any, *, device: str = "cpu") -> Any:
    """Inside the child too: no helper of this checkout's ``ops`` is imported here."""

    import torch

    meta = json.loads((directory / DECODER_META).read_text(encoding="utf-8"))
    if _sha256(directory / DECODER_FILE) != meta["sha256"]:
        raise RuntimeError(f"decoder digest differs: {directory}")
    decoder = dec.make_decoder(observation_width=meta["observation_width"], vocabulary=meta["vocabulary"], seed=0)
    decoder.load_state_dict(torch.load(directory / DECODER_FILE, map_location=device, weights_only=True))
    return decoder.eval()


class FrameScorer:
    """The bind/score protocol of ``lean_id_decoder.run_frame`` around any scorer.

    The frozen node audit scores the same sealed stage A a second time for its diagnostics; that call gets the
    frame's logits again (they are kept by the stage-A seal), and any other call outside a bound frame is refused.
    """

    def __init__(self, inner: Any, *, binds: bool, length: int) -> None:
        self.inner, self.binds, self.length = inner, binds, length
        self.context: Any = None
        self.last: tuple[str, dict[str, Any]] | None = None

    def bind(self, view: Mapping[str, Any], memory: Mapping[str, Any], store: Mapping[str, Any]) -> None:
        self.context = True
        if self.binds:
            self.inner.bind(view, memory, store)

    def association_and_birth_logits(self, stage_a: Mapping[str, Any]) -> dict[str, Any]:
        seal = str(stage_a["seal_sha256"])
        if self.context is None:
            if self.last is not None and self.last[0] == seal:
                return json.loads(json.dumps(self.last[1]))
            raise RuntimeError("scored outside a bound frame")
        self.context = None
        result = self.inner.association_and_birth_logits(stage_a)
        self.last = (seal, json.loads(json.dumps(result)))
        return result

    def existence_logits(self, rows: Sequence[Mapping[str, Any]], order: Sequence[str]) -> dict[str, float]:
        return self.inner.existence_logits(rows, order)


class RecordWriter:
    """The decoder records of one harvest pass: an observation table and one compact record per frame.

    Observation ids number the frame fragments of the episode in order of first sight.  A record names the frame's
    rows by observation id, each recalled entity by its state and the ids of its last ``length`` evidence
    observations, the sealed pairs as (row, entity) indices and the teacher's target per row (an entity index,
    ``-2`` for BIRTH, ``-1`` for a row the frozen loss excludes).  The trajectories are one flat id list with each
    entity's end offset.  Entity and fragment identifiers are not kept.
    """

    def __init__(self, directory: Path, *, dec: Any, loss_statuses: Sequence[str]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.dec, self.loss_statuses = dec, tuple(loss_statuses)
        self.observations = gzip.open(directory / OBSERVATIONS_FILE, "wt", encoding="utf-8")
        self.records = gzip.open(directory / RECORDS_FILE, "wt", encoding="utf-8")
        self.ids: dict[str, int] = {}
        self.pending: dict[str, Any] | None = None
        self.frames = 0
        self.max_union = 0
        self.max_rows = 0

    def frame(self, view: Mapping[str, Any], memory_before: Mapping[str, Any], stage_a: Mapping[str, Any]) -> None:
        dec = self.dec
        digest, tick = str(view["frame_digest"]), int(view["tick"])
        for fragment in sorted(view["fragments"], key=lambda f: str(f["fragment_id"])):
            key = dec.observation_key(digest, str(fragment["fragment_id"]))
            if key in self.ids:
                continue
            self.ids[key] = len(self.ids)
            self.observations.write(json.dumps({
                "id": self.ids[key], "tick": tick, "descriptor": [float(v) for v in fragment["descriptor"]],
                "centroid_m": [float(v) for v in fragment["centroid_m"]], "aabb_min_m": [float(v) for v in fragment["aabb_min_m"]],
                "aabb_max_m": [float(v) for v in fragment["aabb_max_m"]], "pixel_count": int(fragment["pixel_count"]),
                "depth_valid_ratio": float(fragment["depth_valid_ratio"])}, separators=(",", ":")) + "\n")
        rows = [str(f) for f in stage_a["rows"]]
        entities = sorted({str(r["entity_id"]) for r in stage_a["association_rows"]})
        by_id = {str(e["entity_id"]): e for e in memory_before["entities"]}
        index = {e: j for j, e in enumerate(entities)}
        row_index = {f: i for i, f in enumerate(rows)}
        self.max_union = max(self.max_union, len(entities))
        self.max_rows = max(self.max_rows, len(rows))
        self.pending = {
            "tick": tick, "camera_position_m": [float(v) for v in view["camera_position_m"]],
            "camera_forward": [float(v) for v in view["camera_forward"]],
            "rows": [self.ids[dec.observation_key(digest, f)] for f in rows],
            "states": [dec.lm.ENTITY_STATES.index(str(by_id[e]["state"])) for e in entities],
            "trajectory_ids": [self.ids[k] for e in entities for k in dec.trajectory_keys(by_id[e])],
            "trajectory_ends": list(itertools.accumulate(len(dec.trajectory_keys(by_id[e])) for e in entities)),
            "pairs": [[row_index[str(r["fragment_id"])], index[str(r["entity_id"])]] for r in stage_a["association_rows"]],
            "_row_ids": rows, "_entity_index": index,
        }

    def targets(self, labelled: Mapping[str, Any]) -> None:
        record, self.pending = self.pending, None
        if record is None or int(labelled["tick"]) != record["tick"]:
            raise RuntimeError("decoder record and teacher label are of different frames")
        out = []
        for fragment_id in record.pop("_row_ids"):
            target = labelled["targets"][fragment_id]
            if target["status"] not in self.loss_statuses:
                out.append(-1)
            elif str(target["target"]).startswith(self.dec.la.BIRTH_COLUMN_PREFIX):
                out.append(-2)
            else:
                out.append(record["_entity_index"][str(target["target"])])
        record.pop("_entity_index")
        record["targets"] = out
        self.records.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.frames += 1

    def close(self) -> dict[str, Any]:
        self.observations.close()
        self.records.close()
        return {"frames": self.frames, "observations": len(self.ids), "max_recall_union": self.max_union, "max_rows": self.max_rows}


class SideCounters:
    """C-F3 (open-loop agreement of the scores with the teacher) and the unseen gap of each continuity event.

    The gap of an event is the number of frames between the moved object's re-observation and the last earlier frame
    in which the teacher labelled one of its fragments; it depends on the episode, not on the arm.  MOTIP deletes a
    trajectory unseen for more than ``tolerance`` frames, so an event beyond it could not be kept by MOTIP as published.
    """

    def __init__(self, *, loss_statuses: Sequence[str], tolerance: int, birth_prefix: str) -> None:
        self.loss_statuses, self.tolerance, self.birth_prefix = tuple(loss_statuses), int(tolerance), birth_prefix
        self.open_loop = {"judged_fragments": 0, "top_is_target": 0}
        self.gaps = {"events": 0, "within_tolerance": 0, "beyond_tolerance": 0, "not_seen_before": 0}
        self.last_seen: dict[str, int] = {}

    def observe(self, step: Mapping[str, Any], labelled: Mapping[str, Any], scorer: Any) -> None:
        if scorer is not None and scorer.last is not None and scorer.last[0] == step["stage_a"]["seal_sha256"]:
            logits = scorer.last[1]
            for fragment_id, target in labelled["targets"].items():
                if target["status"] not in self.loss_statuses:
                    continue
                columns = {self.birth_prefix + fragment_id: float(logits["birth_logits"][fragment_id])}
                columns.update({key.split("|", 1)[1]: float(v) for key, v in logits["association_logits"].items()
                                if key.split("|", 1)[0] == fragment_id})
                top = max(sorted(columns), key=lambda column: columns[column])
                self.open_loop["judged_fragments"] += 1
                self.open_loop["top_is_target"] += int(top == str(target["target"]))
        frame = int(labelled["frame_index"])
        reobserved = (labelled.get("identity_continuity") or {}).get("reobserved") or {}
        for key in reobserved:
            self.gaps["events"] += 1
            if str(key) not in self.last_seen:
                self.gaps["not_seen_before"] += 1
            elif frame - self.last_seen[str(key)] <= self.tolerance:
                self.gaps["within_tolerance"] += 1
            else:
                self.gaps["beyond_tolerance"] += 1
        for target in labelled["targets"].values():
            if target.get("key") is not None:
                self.last_seen[str(target["key"])] = frame


def install(*, lr: Any, lean_model: Any, ev: Any, dec: Any, mode: str, cell: str | None, decoder_dir: Path | None,
            writer: RecordWriter | None, side: SideCounters) -> dict[str, Any]:
    """Replace the three attributes of the frozen modules (see the module docstring); returns the live handles."""

    live: dict[str, Any] = {"scorer": None}
    frozen_scorer, frozen_run_frame, frozen_label = lean_model.LeanScorer, lr.run_frame, ev.EpisodeTeacher.label_frame
    if mode not in ("rollout", "stand-in", "decoder"):
        raise ValueError(f"mode {mode}")

    def scorer_factory(heads: Any, device: str = "cpu") -> Any:
        inner = frozen_scorer(heads, device=device)
        if mode == "stand-in":
            live["scorer"] = FrameScorer(inner, binds=False, length=dec.TRAJECTORY_LENGTH)
        elif mode == "decoder":
            decoder = load_decoder(decoder_dir, dec, device=device)
            existence = inner if dec.CELLS[cell] == "VSMT-lean" else None
            live["scorer"] = FrameScorer(dec.IDDecScorer(decoder, existence=existence, device=device), binds=True,
                                         length=dec.TRAJECTORY_LENGTH)
        else:
            raise RuntimeError("a rollout harvest builds no learned scorer")
        return live["scorer"]

    def run_episode(frames: Any, *, episode_id: str, arm: str, config: Mapping[str, Any], policy: Mapping[str, Any],
                    descriptor: str, projector: Any = None, scorer: Any = None) -> Iterator[dict[str, Any]]:
        if mode == "rollout":
            state, store = lr.initial_state(episode_id=episode_id, arm=arm), {}
            for frame in frames:
                memory_before = state["memory"]
                step = frozen_run_frame(state, frame, arm=arm, config=config, policy=policy, descriptor=descriptor,
                                        projector=projector, scorer=scorer)
                if writer is not None:
                    writer.frame(step["view"], memory_before, step["stage_a"])
                store = dec.prune_store(dec.store_frame(store, step["view"]), step["state"]["memory"])
                state = step["state"]
                yield step
            return
        if arm != dec.CELLS[cell] or scorer is not live["scorer"]:
            raise RuntimeError(f"the entry runs {arm} with a scorer this child did not build; cell {cell}")
        state = dec.initial_state(episode_id=episode_id, cell=cell)
        for frame in frames:
            memory_before = state["runner"]["memory"]
            step = dec.run_frame(state, frame, config=config, policy=policy, descriptor=descriptor, projector=projector,
                                 scorer=scorer)
            if writer is not None:
                writer.frame(step["view"], memory_before, step["stage_a"])
            state = step["state"]
            yield {**step, "state": state["runner"]}

    def label_frame(self: Any, step: Mapping[str, Any], **named: Any) -> dict[str, Any]:
        labelled = frozen_label(self, step, **named)
        if writer is not None:
            writer.targets(labelled)
        side.observe(step, labelled, live["scorer"])
        return labelled

    lean_model.LeanScorer, lr.run_episode, ev.EpisodeTeacher.label_frame = scorer_factory, run_episode, label_frame
    return live


def child(args: argparse.Namespace) -> int:
    """Import the frozen modules, install the IDDec path, run the frozen entry, then write the side outputs."""

    frozen = Path(args.frozen_root).resolve()
    mine = {HERE.parent, ROOT / "src", ROOT}
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() not in mine]
    sys.path[:0] = [str(frozen / "src"), str(frozen / "ops" / "vsmt")]
    from vsmt import lean_evaluation, lean_model, lean_runner

    for module in (lean_evaluation, lean_model, lean_runner):
        if frozen not in Path(module.__file__).resolve().parents:
            raise SystemExit(f"{module.__name__} was not imported from the frozen worktree {frozen}")
    dec = load_decoder_module()
    if dec.lr is not lean_runner:
        raise SystemExit("lean_id_decoder did not bind the frozen runner")
    side_dir = Path(args.side_dir)
    side_dir.mkdir(parents=True, exist_ok=True)
    writer = RecordWriter(side_dir, dec=dec, loss_statuses=lean_model.ASSOCIATION_LOSS_STATUSES) if args.records else None
    side = SideCounters(loss_statuses=lean_model.ASSOCIATION_LOSS_STATUSES, tolerance=args.miss_tolerance,
                        birth_prefix=dec.la.BIRTH_COLUMN_PREFIX)
    install(lr=lean_runner, lean_model=lean_model, ev=lean_evaluation, dec=dec, mode=args.mode, cell=args.cell,
            decoder_dir=Path(args.decoder) if args.decoder else None, writer=writer, side=side)
    script = Path(args.entry_argv[0]).resolve()
    if frozen not in script.parents:
        raise SystemExit(f"the entry {script} is outside the frozen worktree")
    sys.argv = [str(script), *args.entry_argv[1:]]
    code: Any = 0
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        code = exc.code
    code = 0 if code is None else code
    if code != 0:
        return int(code) if isinstance(code, int) else 1
    payload = {"mode": args.mode, "cell": args.cell, "decoder": args.decoder, "open_loop": side.open_loop,
               "reobservation_gaps": side.gaps, "miss_tolerance_frames": args.miss_tolerance,
               "records": writer.close() if writer is not None else None}
    (side_dir / SIDE_FILE).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return 0


# --------------------------------------------------------------------------
# job lists (main process)
# --------------------------------------------------------------------------

def front_dir(out: Path, front: str) -> Path:
    return out / front


def rollout_config(mine: Mapping[str, Any], front: str) -> dict[str, Any]:
    """ELU-P at the registered rollout configuration with the front end's S3-03 fitted values (as S3-03's round 0)."""

    rd = _rd()
    from vsmt import lean_arms as arms

    payload = rd.load_json(ROOT / mine["rollout"]["fit_values"][front])
    return {**{name: arms.ROLLOUT_CONFIG[name] for name in arms.ROLLOUT_CONFIG_PARAMETERS}, arms.ROLLOUT_CONFIG_GATE_PARAMETER: None,
            **{name: payload["values"][name] for name in arms.ELU_P_FITTED}}


def train_episodes(base: Mapping[str, Any], front: str) -> dict[str, int]:
    rd = _rd()
    rows = rd.load_json(ROOT / base["inputs"]["episodes"])["episodes"][front]["train"]
    return {str(r["episode_id"]): int(r["frames"]) for r in rows}


def s3_heads(base: Mapping[str, Any], *, data_root: Path, front: str, arm: str) -> tuple[str, Path]:
    rd = _rd()
    relative = rd.heads_relative(base, front, arm, 7)
    return relative, data_root / relative


def harvest_dir(out: Path, front: str, round_index: int, arm: str) -> Path:
    return front_dir(out, front) / "harvest" / f"round{round_index}" / arm


def pass_root(out: Path, front: str, round_index: int, arm: str) -> Path:
    """The frozen pass writes <root>/<episode>/<arm>/ (receipt and teacher records), the layout s3_03_train reads."""

    return front_dir(out, front) / "harvest" / f"round{round_index}" / f"{arm}-pass"


def decoder_dir(out: Path, front: str, round_index: int, cell: str | None) -> Path:
    return front_dir(out, front) / "training" / f"round{round_index}" / ("decoder" if round_index == 0 else cell)


def existence_dir(out: Path, front: str, round_index: int) -> Path:
    return front_dir(out, front) / "training" / f"round{round_index}" / "existence"


def child_argv(job: Mapping[str, Any]) -> list[str]:
    return [job["python"], "-X", "utf8", str(HERE), "child", "--frozen-root", job["frozen_root"], "--mode", job["mode"],
            *(["--cell", job["cell"]] if job.get("cell") else []), *(["--decoder", job["decoder"]] if job.get("decoder") else []),
            *(["--records"] if job.get("records") else []), "--side-dir", job["side_dir"],
            "--miss-tolerance", str(job["miss_tolerance"]), "--", *job["entry_argv"]]


def harvest_jobs(mine: Mapping[str, Any], base: Mapping[str, Any], *, front: str, round_index: int, cell: str | None,
                 data_root: Path, frozen_root: Path, out: Path, python: str = sys.executable) -> list[dict[str, Any]]:
    """Round 0: ELU-P at the rollout configuration; round 1: the cell with its round-0 decoder (and existence head)."""

    restore = mine["train_inputs"]["restore"]
    raw, geometry, cache = data_root / restore["raw"], data_root / restore["geometry"], data_root / restore["cache"][front]
    reid = data_root / base["inputs"]["restore"]["reid"][front]
    if round_index == 0:
        arm, config, mode, heads, decoder = mine["rollout"]["arm"], rollout_config(mine, front), "rollout", None, None
    else:
        spec = mine["cells"][cell]
        arm, config, mode = spec["runner_arm"], dict(spec["round1_config"]), "decoder"
        decoder = str(decoder_dir(out, front, 0, None))
        heads = (str(existence_dir(out, front, 0) / "weights.json") if spec["placeholder_heads_arm"] is None
                 else str(s3_heads(base, data_root=data_root, front=front, arm=spec["placeholder_heads_arm"])[1]))
    name = arm if round_index == 0 else cell
    jobs = []
    for episode, frames in train_episodes(base, front).items():
        job_out = harvest_dir(out, front, round_index, name) / episode
        entry = [str(frozen_root / S2_04_ENTRY), "--cache-root", str(cache), "--episode-root", str(raw / episode),
                 "--geometry-root", str(geometry), "--episode-id", episode, "--arm", arm, "--config", json.dumps(config),
                 "--descriptor", base["frozen"]["descriptor"], "--weights", str(reid),
                 "--mask-source", base["fronts"][front]["mask_source"], "--output-root", str(pass_root(out, front, round_index, name)),
                 "--device", "cpu", "--manifest-split", "train", *(["--heads", heads] if heads else [])]
        jobs.append({"job_id": f"{front}/harvest/r{round_index}/{name}/{episode}", "kind": "harvest", "front_end": front,
                     "arm": name, "seed": None, "episode_id": episode, "frames": frames, "out": str(job_out),
                     "python": python, "frozen_root": str(frozen_root), "mode": mode, "cell": cell, "decoder": decoder,
                     "records": True, "side_dir": str(job_out / "side"), "miss_tolerance": mine["reading"]["motip_miss_tolerance_frames"],
                     "entry_argv": entry, "pass_dir": str(pass_root(out, front, round_index, name) / episode / arm),
                     "read_paths": [str(raw / episode), str(geometry), str(cache / episode), str(reid), *([heads] if heads else [])]})
    return jobs


def audit_jobs(mine: Mapping[str, Any], base: Mapping[str, Any], *, front: str, runs: Sequence[str], episodes: Mapping[str, int],
               data_root: Path, t2_dest: Path, frozen_root: Path, out: Path, step: str, decoders: Mapping[str, str | None],
               existence_round: int = 1, python: str = sys.executable) -> list[dict[str, Any]]:
    """Full node audits of the validation episodes for the named runs: a cell (decoder), the C-F1 stand-in of a cell
    (``check:<cell>``) or the Rb-ERI stand-in.  The Lifecycle cell's existence head is that of ``existence_round``."""

    rd = _rd()
    restore = base["inputs"]["restore"]
    cache, raw, geometry = data_root / restore["cache"][front], data_root / restore["raw"], data_root / restore["geometry"]
    reid = data_root / restore["reid"][front]
    jobs = []
    for run in runs:
        if run == STAND_IN or run.startswith("check:"):
            cell = "IDDec-Lifecycle" if run == STAND_IN else run.split(":", 1)[1]
            arm = mine["cells"][cell]["runner_arm"]
            heads = str(s3_heads(base, data_root=data_root, front=front, arm=arm)[1])
            mode, decoder = "stand-in", None
        else:
            cell, arm, mode, decoder = run, mine["cells"][run]["runner_arm"], "decoder", decoders[run]
            spec = mine["cells"][run]
            heads = (str(existence_dir(out, front, existence_round) / EXISTENCE_FILE[existence_round])
                     if spec["placeholder_heads_arm"] is None
                     else str(s3_heads(base, data_root=data_root, front=front, arm=spec["placeholder_heads_arm"])[1]))
        chosen = base["paths"]["arms"][arm]["configs"][front]
        config, index = dict(chosen["config"]), int(chosen["index"])
        for episode, frames in episodes.items():
            job_out = front_dir(out, front) / step / run.replace(":", "-") / episode
            entry = [str(frozen_root / base["frozen"]["node_audit"]), "run", "--cache-root", str(cache),
                     "--episode-root", str(raw / episode), "--geometry-root", str(geometry), "--episode-id", episode,
                     "--arm", arm, "--descriptor", base["frozen"]["descriptor"], "--weights", str(reid),
                     "--mask-source", base["fronts"][front]["mask_source"], "--device", "cpu", "--manifest-split", "validation",
                     "--configs", json.dumps([{"config": config, "output_root": str(job_out / "audit")}]), "--heads", heads]
            jobs.append({"job_id": f"{front}/{step}/{run}/{episode}", "kind": "audit", "front_end": front, "arm": run,
                         "runner_arm": arm, "seed": 7, "episode_id": episode, "frames": frames, "out": str(job_out),
                         "python": python, "frozen_root": str(frozen_root), "mode": mode, "cell": cell, "decoder": decoder,
                         "records": False, "side_dir": str(job_out / "side"),
                         "miss_tolerance": mine["reading"]["motip_miss_tolerance_frames"], "entry_argv": entry,
                         "audit_file": str(job_out / "audit" / episode / arm / rd.AUDIT_FILE),
                         "reference": str(t2_dest / rd.reference_relative(base, front, arm, index, 7, episode)),
                         "read_paths": [str(raw / episode), str(geometry), str(cache / episode), str(reid), heads]})
    return jobs


def run_job(job: dict[str, Any], base: Mapping[str, Any]) -> dict[str, Any]:
    """One child run; an audit job is then compared with its S3-03 reference and reduced to the reading's extract."""

    rd = _rd()
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **base["thread_env"]}
    receipt: dict[str, Any] = {"schema_version": SCHEMA, "job_id": job["job_id"], "started_utc": rd.utc_now(),
                               "frames": job["frames"], "code": rd.code_state(), "frozen_root": job["frozen_root"],
                               "mode": job["mode"], "cell": job.get("cell"), "decoder": job.get("decoder")}
    process = rd.run_child(child_argv(job), cwd=Path(job["frozen_root"]), env=env, log=out / "child.log")
    receipt["child"] = process
    side = Path(job["side_dir"]) / SIDE_FILE
    status, outputs = "failed", {}
    if process["returncode"] == 0 and side.is_file():
        names = [str(Path("side") / SIDE_FILE)]
        if job["kind"] == "harvest":
            names += [str(Path("side") / RECORDS_FILE), str(Path("side") / OBSERVATIONS_FILE)]
            status = "succeeded" if (Path(job["pass_dir"]) / "receipt.json").is_file() else "failed"
        elif Path(job["audit_file"]).is_file():
            compare = rd.run_child([job["python"], "-X", "utf8", job["entry_argv"][0], "compare", "--full", job["audit_file"],
                                    "--metrics-only", job["reference"], "--out", str(out / rd.COMPARE_FILE)],
                                   cwd=Path(job["frozen_root"]), env=env, log=out / "compare.log")
            receipt["compare"] = compare
            if compare["returncode"] in (0, 3) and (out / rd.COMPARE_FILE).is_file():
                receipt["differing_fields"] = list(rd.load_json(out / rd.COMPARE_FILE)["differing_fields"])
                payload = rd.load_json(job["audit_file"])
                rd.write_json(out / rd.PATHS_FILE, {**rd.extract_paths(payload, job), "report": payload["report"],
                                                    "side": rd.load_json(side)})
                names += [rd.COMPARE_FILE, rd.PATHS_FILE]
                status = "succeeded"
        outputs = {name: rd.file_sha256(out / name) for name in names}
    receipt.update({"status": status, "outputs": outputs, "finished_utc": rd.utc_now()})
    rd.write_json(out / rd.RECEIPT_FILE, receipt)
    return receipt


# --------------------------------------------------------------------------
# decoder records -> decoder inputs (main process)
# --------------------------------------------------------------------------

OBS_WIDTH_FIXED = 3 + 3 + 3 + 1 + 1  # centroid, AABB min, AABB max, pixel count, depth-valid ratio


def load_episode(side_dir: Path) -> dict[str, Any]:
    """One harvest episode: the observation table as float arrays, the records as small integer arrays."""

    ticks, rows = [], []
    with gzip.open(side_dir / OBSERVATIONS_FILE, "rt", encoding="utf-8") as handle:
        for n, line in enumerate(handle):
            o = json.loads(line)
            assert o["id"] == n, "observation ids out of order"
            ticks.append(o["tick"])
            rows.append([*o["descriptor"], *o["centroid_m"], *o["aabb_min_m"], *o["aabb_max_m"], o["pixel_count"], o["depth_valid_ratio"]])
    table = np.asarray(rows, dtype=np.float32)
    records = []
    with gzip.open(side_dir / RECORDS_FILE, "rt", encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            records.append({"tick": int(r["tick"]), "camera_position_m": r["camera_position_m"], "camera_forward": r["camera_forward"],
                            "rows": np.asarray(r["rows"], dtype=np.int32), "states": np.asarray(r["states"], dtype=np.int8),
                            "trajectory_ids": np.asarray(r["trajectory_ids"], dtype=np.int32),
                            "trajectory_ends": np.asarray(r["trajectory_ends"], dtype=np.int32),
                            "pairs": np.asarray(r["pairs"], dtype=np.int32).reshape(-1, 2), "targets": np.asarray(r["targets"], dtype=np.int32)})
    return {"table": table, "ticks": np.asarray(ticks, dtype=np.int64), "records": records}


def _fragment(table: np.ndarray, ticks: np.ndarray, index: int) -> dict[str, Any]:
    row = table[index]
    width = row.shape[0] - OBS_WIDTH_FIXED
    return {"fragment_id": f"o{index:07d}", "descriptor": row[:width].tolist(), "centroid_m": row[width:width + 3].tolist(),
            "aabb_min_m": row[width + 3:width + 6].tolist(), "aabb_max_m": row[width + 6:width + 9].tolist(),
            "pixel_count": int(row[width + 9]), "depth_valid_ratio": float(row[width + 10])}


def rebuild_inputs(episode: Mapping[str, Any], record: Mapping[str, Any], dec: Any, *, vocabulary: int,
                   labels: Sequence[int] | None = None) -> tuple[dict[str, Any], list[str | None]]:
    """``frame_inputs`` of one recorded frame, built through the same function the scorer uses, and its targets.

    Observation ids stand in for frame digests and fragment ids (``o<id>``), entity indices for entity ids
    (``e<index>``, which keeps their sorted order); the decoder reads none of these names.
    """

    table, ticks = episode["table"], episode["ticks"]
    digest = "0" * 64
    rows = [f"o{int(i):07d}" for i in record["rows"]]
    entities = [f"e{j:05d}" for j in range(len(record["states"]))]
    view = {"frame_digest": digest, "tick": record["tick"], "camera_position_m": record["camera_position_m"],
            "camera_forward": record["camera_forward"], "fragments": [_fragment(table, ticks, int(i)) for i in record["rows"]]}
    store, memory_entities = {}, []
    starts = [0, *record["trajectory_ends"][:-1].tolist()]
    for j, (start, end) in enumerate(zip(starts, record["trajectory_ends"].tolist())):
        evidence = []
        for i in record["trajectory_ids"][start:end]:
            fragment = _fragment(table, ticks, int(i))
            store[dec.observation_key(digest, fragment["fragment_id"])] = dec.observation(fragment, tick=int(ticks[int(i)]))
            evidence.append({"frame_digest": digest, "fragment_id": fragment["fragment_id"], "tick": int(ticks[int(i)])})
        memory_entities.append({"entity_id": entities[j], "state": dec.lm.ENTITY_STATES[int(record["states"][j])], "evidence": evidence})
    stage_a = {"tick": record["tick"], "frame_digest": digest, "rows": rows,
               "association_rows": [{"fragment_id": rows[int(i)], "entity_id": entities[int(j)]} for i, j in record["pairs"]]}
    inputs = dec.frame_inputs(view, {"entities": memory_entities}, stage_a, store, vocabulary=vocabulary, labels=labels)
    targets: list[str | None] = []
    for i, t in enumerate(record["targets"]):
        targets.append(None if t == -1 else (dec.la.BIRTH_COLUMN_PREFIX + rows[i]) if t == -2 else entities[int(t)])
    return inputs, targets


# --------------------------------------------------------------------------
# training (main process)
# --------------------------------------------------------------------------

def cosine_rate(step: int, total: int, *, high: float, low: float) -> float:
    return low + 0.5 * (high - low) * (1.0 + math.cos(math.pi * min(step, total) / max(1, total)))


class FrameData:
    """Map-style dataset over (frame, epoch) keys: random labels and the augmentations with a per-key generator."""

    def __init__(self, episodes: Sequence[Mapping[str, Any]], frames: Sequence[tuple[int, int]], *, dec: Any, vocabulary: int,
                 seed: int, settings: Mapping[str, Any], augment: bool) -> None:
        self.episodes, self.frames, self.dec, self.vocabulary = episodes, list(frames), dec, vocabulary
        self.seed, self.settings, self.augment = seed, settings, augment

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, key: tuple[int, int]) -> tuple[dict[str, Any], list[str | None]]:
        position, epoch = key
        e, r = self.frames[position]
        episode, record = self.episodes[e], self.episodes[e]["records"][r]
        if not self.augment:
            return rebuild_inputs(episode, record, self.dec, vocabulary=self.vocabulary)
        rng = np.random.default_rng([self.seed, epoch, position])
        labels = rng.permutation(self.vocabulary)[:len(record["states"])].tolist()
        inputs, targets = rebuild_inputs(episode, record, self.dec, vocabulary=self.vocabulary, labels=labels)
        return self.dec.augment(inputs, rng, occlusion=float(self.settings["occlusion_probability"]),
                                switch=float(self.settings["switch_probability"])), targets


def _as_list(items: Any) -> Any:
    return items


def _keys(order: Sequence[int], epoch: int) -> list[tuple[int, int]]:
    return [(int(i), epoch) for i in order]


def _loader(data: FrameData, keys: Sequence[tuple[int, int]], *, batch: int, workers: int) -> Any:
    import torch

    return torch.utils.data.DataLoader(data, batch_size=batch, sampler=list(keys), num_workers=workers,
                                       collate_fn=_as_list, persistent_workers=False)


def mean_loss(decoder: Any, data: FrameData, keys: Sequence[tuple[int, int]], *, dec: Any, batch: int, workers: int,
              device: str) -> float:
    """Mean per-fragment association loss without updates (terms weighted by their count in each batch)."""

    import torch

    decoder.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for items in _loader(data, keys, batch=batch, workers=workers):
            frames, targets = zip(*items)
            n = sum(1 for t in targets for v in t if v is not None)
            total += float(dec.frame_loss(decoder, frames, targets, device=device)) * n
            count += n
    return total / count


def patience_exhausted(curve: Sequence[Mapping[str, Any]], patience: int | None) -> bool:
    """True once ``patience`` epochs have passed since the lowest held-out association loss (ties to the earlier epoch)."""

    if not patience or not curve:
        return False
    best = min(curve, key=lambda row: (row["held_out_association"], row["epoch"]))["epoch"]
    return curve[-1]["epoch"] - best >= int(patience)


def train_decoder(episodes: Sequence[Mapping[str, Any]], split: Mapping[str, Sequence[tuple[int, int]]], *, dec: Any,
                  vocabulary: int, observation_width: int, seed: int, settings: Mapping[str, Any], out_dir: Path,
                  device: str, workers: int) -> dict[str, Any]:
    """The registered recipe; one checkpoint per epoch (``checkpoint.pt``) so the same command continues after a stop.

    With ``early_stop_patience`` the loop ends once that many epochs pass without a new lowest held-out association
    loss. The cosine schedule still spans ``epochs``, so the epochs that run equal those of the full run and the
    early stop only truncates it."""

    import torch

    rd = _rd()
    out_dir.mkdir(parents=True, exist_ok=True)
    batch, epochs = int(settings["batch_frames"]), int(settings["epochs"])
    patience = settings.get("early_stop_patience")
    if patience and settings["selection"] != "held_out_association":
        raise rd.EntryRefusal("early stopping needs the held-out selection")
    train = FrameData(episodes, split["train"], dec=dec, vocabulary=vocabulary, seed=seed, settings=settings, augment=True)
    held = FrameData(episodes, split["held_out"], dec=dec, vocabulary=vocabulary, seed=seed, settings=settings, augment=False)
    decoder = dec.make_decoder(observation_width=observation_width, vocabulary=vocabulary, seed=seed).to(device)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=float(settings["learning_rate"]), weight_decay=float(settings["weight_decay"]))
    steps_per_epoch = math.ceil(len(train) / batch)
    total_steps = steps_per_epoch * epochs
    curve, start, step = [], 0, 0
    checkpoint = out_dir / "checkpoint.pt"
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        decoder.load_state_dict(state["decoder"])
        optimizer.load_state_dict(state["optimizer"])
        curve, start, step = state["curve"], state["epoch"] + 1, state["step"]
    started = time.time()
    for epoch in range(start, epochs):
        if patience_exhausted(curve, patience):
            break
        decoder.train()
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed * 1000 + epoch)).tolist()
        total, count = 0.0, 0
        for items in _loader(train, _keys(order, epoch), batch=batch, workers=workers):
            frames, targets = zip(*items)
            for group in optimizer.param_groups:
                group["lr"] = cosine_rate(step, total_steps, high=float(settings["learning_rate"]), low=float(settings["min_learning_rate"]))
            loss = dec.frame_loss(decoder, frames, targets, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), float(settings["gradient_clip_norm"]))
            optimizer.step()
            n, value = sum(1 for t in targets for v in t if v is not None), float(loss.detach())
            total, count, step = total + value * n, count + n, step + 1
            if not math.isfinite(value):
                raise rd.EntryRefusal(f"training diverged at epoch {epoch}, step {step}")
        held_out = mean_loss(decoder, held, _keys(range(len(held)), epoch), dec=dec, batch=batch, workers=workers, device=device)
        curve.append({"epoch": epoch, "train_association_augmented": total / count, "held_out_association": held_out,
                      "wall_seconds": round(time.time() - started, 1)})
        torch.save({k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()}, out_dir / f"epoch_{epoch:02d}.pt")
        torch.save({"decoder": decoder.state_dict(), "optimizer": optimizer.state_dict(), "curve": curve, "epoch": epoch,
                    "step": step}, checkpoint)
        rd.say(f"epoch {epoch}: train {total / count:.4f} (augmented), held-out {held_out:.4f}")
    stopped_early = curve[-1]["epoch"] < epochs - 1
    if stopped_early:
        rd.say(f"early stop after epoch {curve[-1]['epoch']}: {patience} epochs without a lower held-out loss")
    if settings["selection"] == "held_out_association":
        chosen = min(curve, key=lambda row: (row["held_out_association"], row["epoch"]))["epoch"]
    elif settings["selection"] == "last":
        chosen = epochs - 1
    else:
        raise rd.EntryRefusal(f"selection rule {settings['selection']}")
    decoder.load_state_dict(torch.load(out_dir / f"epoch_{chosen:02d}.pt", map_location=device, weights_only=True))
    plain = FrameData(episodes, split["train"], dec=dec, vocabulary=vocabulary, seed=seed, settings=settings, augment=False)
    train_plain = mean_loss(decoder, plain, _keys(range(len(plain)), 0), dec=dec, batch=batch, workers=workers, device=device)
    training = {"seed": seed, "settings": dict(settings), "curve": curve, "chosen_epoch": chosen, "stopped_early": stopped_early,
                "train_association_at_chosen_epoch": train_plain, "steps": step, "frames": {k: len(v) for k, v in split.items()},
                "device": device, "loader_workers": workers}
    meta = save_decoder(decoder.cpu(), out_dir, training=training, dec=dec)
    return {**training, "parameters": meta["parameters"], "decoder_sha256": meta["sha256"]}


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------

def within(interval: Sequence[float] | None, margin: float) -> bool:
    return interval is not None and -margin <= interval[0] and interval[1] <= margin


def model_size_reading(contrast: Mapping[str, Mapping[str, Any]], margins: Mapping[str, float], c_f2: bool | None) -> dict[str, Any]:
    """IDDec-Lifecycle minus Rb-ERI by house: the registered statements about the small heads."""

    f1, idc, mrr = (contrast[m]["interval"] for m in ("node_f1", "identity_continuity", "missing_residual_rate"))
    against = bool((f1 and f1[0] > 0) or (idc and idc[0] > 0) or (mrr and mrr[1] < 0))
    comparable = within(f1, margins["node_f1"]) and within(idc, margins["identity_continuity"])
    statement = ("not drawn: the decoder is not fitted (C-F2)" if c_f2 is False else
                 "against the small heads: the decoder is the stronger learned association" if against else
                 "comparable within the registered margins" if comparable else "no difference shown")
    return {"against_small_heads": against, "comparable_within_margins": comparable, "c_f2_passed": c_f2, "statement": statement}


def lifecycle_reading(contrast: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """IDDec-Lifecycle minus IDDec-AssocOnly by house: the retraction benefit with the decoder."""

    mrr, idc = contrast["missing_residual_rate"]["interval"], contrast["identity_continuity"]["interval"]
    shown = bool(mrr and idc and mrr[1] < 0 and idc[0] > 0)
    return {"residue_lower": bool(mrr and mrr[1] < 0), "identity_higher": bool(idc and idc[0] > 0), "benefit_shown": shown}


def reading(rows: Sequence[Mapping[str, Any]], mine: Mapping[str, Any], *, c_f2: bool | None) -> dict[str, Any]:
    """``rows`` are the run extracts (arm = cell or the stand-in) with report, records and side counters."""

    hy = _hy()
    spec = mine["reading"]
    by_arm: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_arm.setdefault(row["arm"], []).append(row)
    reports = {arm: {r["episode_id"]: r["report"] for r in items} for arm, items in by_arm.items()}

    def contrast(a: str, b: str) -> dict[str, Any]:
        return {m: hy.house_contrast([[(1, reports[a]), (-1, reports[b])]], m, spec["bootstrap"])
                for m in ("node_f1", "missing_residual_rate", "identity_continuity")}

    def side_total(arm: str, block: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in by_arm[arm]:
            for k, v in r["side"][block].items():
                out[k] = out.get(k, 0) + int(v)
        return out

    size = contrast("IDDec-Lifecycle", STAND_IN)
    out = {
        "summaries": {arm: hy.arm_summary(items) for arm, items in sorted(by_arm.items())},
        "model_size": {"contrast": size, **model_size_reading(size, spec["margins"], c_f2),
                       "events": hy.paired_events(by_arm["IDDec-Lifecycle"], by_arm[STAND_IN])},
        "c_f3_open_loop": {arm: side_total(arm, "open_loop") for arm in sorted(by_arm)},
        "reobservation_gaps": {arm: side_total(arm, "reobservation_gaps") for arm in sorted(by_arm)},
        "motip_miss_tolerance_frames": spec["motip_miss_tolerance_frames"],
    }
    if "IDDec-AssocOnly" in by_arm:  # the round-0 run may name the Lifecycle cell only
        lifecycle = contrast("IDDec-Lifecycle", "IDDec-AssocOnly")
        out["lifecycle"] = {"contrast": lifecycle, **lifecycle_reading(lifecycle),
                            "events": hy.paired_events(by_arm["IDDec-Lifecycle"], by_arm["IDDec-AssocOnly"])}
    return out


def round0_reading(c_f2_passed: bool, node_f1_interval: Sequence[float] | None, margin: float) -> str:
    """Ruling of 2026-12-22: the round-0 decoder ``fits`` when its C-F2 holds and the house interval of its node-F1
    difference from the Rb-ERI stand-in lies within the node-F1 margin; ``round 0 also fails`` when C-F2 fails or
    the whole interval lies below minus the margin; otherwise ``inconclusive``."""

    if c_f2_passed and within(node_f1_interval, margin):
        return "fits"
    if not c_f2_passed or (node_f1_interval is not None and node_f1_interval[1] < -margin):
        return "round 0 also fails"
    return "inconclusive"


# --------------------------------------------------------------------------
# subcommands
# --------------------------------------------------------------------------

def _roots(args: argparse.Namespace) -> dict[str, Path]:
    return {"data_root": Path(args.data_root), "frozen_root": Path(args.frozen_root), "out": Path(args.out)}


def _front(args: argparse.Namespace, mine: Mapping[str, Any]) -> str:
    rd = _rd()
    if args.front not in mine["fronts_released"]:
        raise rd.EntryRefusal(f"front end {args.front} is not released (ruling of 2026-12-20: instance first)")
    return args.front


def _trial_episode(mine: Mapping[str, Any], base: Mapping[str, Any], front: str) -> dict[str, int]:
    rd = _rd()
    episode = mine["trial"]["episode"]
    return {episode: rd.episodes(base, front)[episode]}


def cmd_plan(args: argparse.Namespace, mine: Mapping[str, Any], base: Mapping[str, Any]) -> int:
    rd = _rd()
    front, roots = _front(args, mine), _roots(args)
    t2_dest = Path(args.t2_dest)
    problems = list(rd.check_selection(base))
    state = rd.code_state(roots["frozen_root"])
    if state.get("commit") != base["frozen"]["commit"] or state.get("dirty"):
        problems.append(f"frozen_worktree:{roots['frozen_root']}:{state}")
    harvest = harvest_jobs(mine, base, front=front, round_index=0, cell=None, **roots)
    checks = audit_jobs(mine, base, front=front, runs=[f"check:{c}" for c in mine["cells"]], episodes=_trial_episode(mine, base, front),
                        t2_dest=t2_dest, step="trial", decoders={}, **roots)
    validation = audit_jobs(mine, base, front=front, runs=[STAND_IN], episodes=rd.episodes(base, front), t2_dest=t2_dest,
                            step="run", decoders={}, **roots)
    frozen = rd.load_json(rd.FREEZE_RECEIPT)["frozen_bytes"]["heads"]
    for arm in ("VSMT-lean", "AssocOnly"):
        relative, path = s3_heads(base, data_root=roots["data_root"], front=front, arm=arm)
        expected = frozen.get(f"{rd.SERVER_ROOT}/{relative}")
        if expected is None or not path.is_file() or rd.file_sha256(path) != expected:
            problems.append(f"heads:{path}")
    reid = roots["data_root"] / base["inputs"]["restore"]["reid"][front]
    reads = sorted({p for j in [*harvest, *checks, *validation] for p in j["read_paths"]} | {j["reference"] for j in [*checks, *validation]})
    problems += [f"input_missing:{p}" for p in reads if not Path(p).exists()]
    from vsmt import lean_s3_03 as s3

    manifest = rd.load_json(ROOT / "configs" / "vsmt" / "lean_s3_01_manifests.json")
    outside = sorted(set(train_episodes(base, front)) - set(s3.manifest_houses(manifest, "train")))
    problems += [f"not_an_s3_train_episode:{e}" for e in outside]
    try:
        rd.refuse_paths(reads + [str(reid)], base, reader="review-iddec")
    except rd.EntryRefusal as exc:
        problems.append(f"read_boundary:{exc}")
    plan = {"schema_version": SCHEMA, "step": "IDD-1", "front_end": front, "written_utc": rd.utc_now(), "code": rd.code_state(),
            "config_sha256": rd.file_sha256(CONFIG_PATH), "base_config_sha256": rd.file_sha256(ROOT / mine["base"]),
            "train_episodes": len(harvest), "train_frames": sum(j["frames"] for j in harvest),
            "validation_episodes": len(validation), "validation_frames": sum(j["frames"] for j in validation),
            "rollout_config": rollout_config(mine, front), "resources": rd.resources(), "frozen_worktree": state,
            "problems": sorted(set(problems)), "problem_count": len(set(problems))}
    path = rd.write_json(front_dir(roots["out"], front) / "plan.json", plan)
    rd.say(f"plan: {len(harvest)} train episodes ({plan['train_frames']} frames), {len(validation)} validation episodes, "
           f"{plan['problem_count']} problems -> {path}")
    for problem in plan["problems"][:20]:
        rd.say(f"  {problem}")
    return 0 if not plan["problems"] else 3


def _require(path: Path, what: str, *, key: str | None = None) -> dict[str, Any]:
    rd = _rd()
    if not path.is_file():
        raise rd.EntryRefusal(f"{what} missing: {path}")
    payload = rd.load_json(path)
    if key is not None and not payload.get(key):
        raise rd.EntryRefusal(f"{what} did not pass: {path}")
    return payload


def _require_plan(args: argparse.Namespace, mine: Mapping[str, Any], front: str) -> dict[str, Any]:
    rd = _rd()
    plan = _require(front_dir(Path(args.out), front) / "plan.json", "plan.json")
    if plan["problems"]:
        raise rd.EntryRefusal("plan.json lists problems; run plan again")
    if (plan["config_sha256"], plan["base_config_sha256"]) != (rd.file_sha256(CONFIG_PATH), rd.file_sha256(ROOT / mine["base"])):
        raise rd.EntryRefusal("a configuration changed after plan; run plan again")
    return plan


def cmd_trial(args: argparse.Namespace, mine: Mapping[str, Any], base: Mapping[str, Any]) -> int:
    rd = _rd()
    front, roots = _front(args, mine), _roots(args)
    plan = _require_plan(args, mine, front)
    out = front_dir(roots["out"], front)
    timing_dir = out / "trial" / "untrained-decoder"
    if not (timing_dir / DECODER_META).is_file():
        sys.path.insert(0, str(ROOT / "src"))
        from vsmt import lean_assignment as la, lean_id_decoder as dec

        decoder = dec.make_decoder(observation_width=la.REID_OUTPUT_DIMENSION + dec.GEOMETRY_WIDTH,
                                   vocabulary=int(mine["trial"]["timing_vocabulary"]), seed=int(mine["seed"]))
        save_decoder(decoder, timing_dir, training={"untrained": True, "use": "cost prediction of the trial only"}, dec=dec)
    episodes = _trial_episode(mine, base, front)
    jobs = audit_jobs(mine, base, front=front, runs=[f"check:{c}" for c in mine["cells"]], episodes=episodes,
                      t2_dest=Path(args.t2_dest), step="trial", decoders={}, **roots)
    timing = audit_jobs(mine, base, front=front, runs=["IDDec-AssocOnly"], episodes=episodes, t2_dest=Path(args.t2_dest),
                        step="trial", decoders={"IDDec-AssocOnly": str(timing_dir)}, **roots)
    pool = rd.run_pool([*jobs, *timing], base, workers=3, retry_failed=args.retry_failed, min_free_gib=args.min_free_gib,
                       out=out, runner=run_job)
    rows, timing_ids = [], {j["job_id"] for j in timing}
    for job in [*jobs, *timing]:
        receipt = rd.load_json(Path(job["out"]) / rd.RECEIPT_FILE)
        child_run = receipt.get("child") or {}
        differing = receipt.get("differing_fields")
        rows.append({"job_id": job["job_id"], "status": receipt.get("status"), "differing_fields": differing,
                     "c_f1_passed": None if job["job_id"] in timing_ids else (receipt.get("status") == "succeeded" and differing == []),
                     "cpu_seconds": child_run.get("cpu_seconds"), "peak_rss_mib": child_run.get("peak_rss_mib"),
                     "cpu_seconds_per_frame": None if not child_run.get("cpu_seconds") else child_run["cpu_seconds"] / job["frames"]})
    per_frame = {"stand_in": max(r["cpu_seconds_per_frame"] or 0.0 for r in rows[:len(jobs)]),
                 "decoder": rows[-1]["cpu_seconds_per_frame"] or 0.0}
    predicted = {"harvest_round0": per_frame["stand_in"] * plan["train_frames"] / 3600,
                 "harvest_round1_both_cells": 2 * per_frame["decoder"] * plan["train_frames"] / 3600,
                 "run": (2 * per_frame["decoder"] + per_frame["stand_in"]) * plan["validation_frames"] / 3600}
    peak = max(float(r["peak_rss_mib"] or 0.0) for r in rows)
    sizing = rd.worker_count(rd.resources(), base, per_worker_gib=peak / 1024.0, jobs=plan["train_episodes"])
    passed = all(r["c_f1_passed"] in (None, True) for r in rows) and all(r["status"] == "succeeded" for r in rows)
    rd.write_json(out / "trial.json", {"schema_version": SCHEMA, "step": "IDD-2", "written_utc": rd.utc_now(), "code": rd.code_state(),
                                       "jobs": rows, "pool": pool, "cpu_seconds_per_frame": per_frame,
                                       "predicted_cpu_hours": predicted, "sizing": sizing, "passed": passed})
    rd.say(f"trial: {'passed' if passed else 'FAILED'}; predicted CPU-h {json.dumps({k: round(v, 1) for k, v in predicted.items()})}; "
           f"{sizing['workers']} workers")
    return 0 if passed else 3


def _pool(args: argparse.Namespace, base: Mapping[str, Any], jobs: list[dict[str, Any]], out: Path) -> dict[str, Any]:
    rd = _rd()
    trial = _require(out / "trial.json", "trial.json", key="passed")
    workers = int(args.workers) if args.workers else int(trial["sizing"]["workers"])
    return rd.run_pool(jobs, base, workers=workers, retry_failed=args.retry_failed, min_free_gib=args.min_free_gib,
                       out=out, runner=run_job)


def cmd_harvest(args: argparse.Namespace, mine: Mapping[str, Any], base: Mapping[str, Any]) -> int:
    rd = _rd()
    front, roots = _front(args, mine), _roots(args)
    _require_plan(args, mine, front)
    out = front_dir(roots["out"], front)
    if args.round == 1:
        if args.cell not in mine["cells"]:
            raise rd.EntryRefusal("round 1 needs --cell")
        _require(decoder_dir(roots["out"], front, 0, None) / DECODER_META, "round-0 decoder")
        if mine["cells"][args.cell]["placeholder_heads_arm"] is None:
            _require(existence_dir(roots["out"], front, 0) / "weights.json", "round-0 existence head")
    jobs = harvest_jobs(mine, base, front=front, round_index=args.round, cell=args.cell if args.round == 1 else None, **roots)
    pool = _pool(args, base, jobs, out)
    name = "ELU-P" if args.round == 0 else args.cell
    rd.write_json(out / f"harvest_r{args.round}_{name}.json", {"schema_version": SCHEMA, "step": "IDD-3", "written_utc": rd.utc_now(),
                                                              "code": rd.code_state(), "pool": pool})
    failed = [r for r in pool["results"] if r["status"] != "succeeded"] + pool["blocked"]
    rd.say(f"harvest round {args.round} {name}: {len(pool['results'])} run, {len(failed)} not succeeded")
    return 0 if not failed else 3


def _harvest_sides(mine: Mapping[str, Any], base: Mapping[str, Any], roots: Mapping[str, Path], front: str, round_index: int,
                   cell: str | None) -> list[tuple[str, Path]]:
    rd = _rd()
    jobs = harvest_jobs(mine, base, front=front, round_index=round_index, cell=cell, **roots)
    states = {j["job_id"]: rd.job_state(Path(j["out"])) for j in jobs}
    missing = [k for k, v in states.items() if v != "succeeded"]
    if missing:
        raise rd.EntryRefusal(f"{len(missing)} harvest jobs of round {round_index} have not succeeded")
    return [(j["episode_id"], Path(j["side_dir"])) for j in jobs]


def vocabulary_size(rows: int, recall_per_fragment: int) -> int:
    """The smallest power of two that holds the recall union of any frame with ``rows`` fragments."""

    return 1 << max(0, (rows * recall_per_fragment - 1).bit_length())


def cmd_vocabulary(args: argparse.Namespace, mine: Mapping[str, Any], base: Mapping[str, Any]) -> int:
    rd = _rd()
    from vsmt import lean_assignment as la

    front, roots = _front(args, mine), _roots(args)
    summaries = [rd.load_json(side / SIDE_FILE)["records"] for _, side in _harvest_sides(mine, base, roots, front, 0, None)]
    rows, union = max(int(r["max_rows"]) for r in summaries), max(int(r["max_recall_union"]) for r in summaries)
    vocabulary = vocabulary_size(rows, la.RECALL_LOCAL_COUNT + la.RECALL_GLOBAL_COUNT)
    path = rd.write_json(front_dir(roots["out"], front) / "vocabulary.json", {
        "schema_version": SCHEMA, "step": "IDD-4", "written_utc": rd.utc_now(), "largest_rows": rows,
        "largest_recall_union": union, "vocabulary": vocabulary, "rule": mine["decoder"]["vocabulary_rule"]})
    rd.say(f"vocabulary: at most {rows} rows per frame (largest recall union {union}), K = {vocabulary} -> {path}")
    return 0


def cmd_train(args: argparse.Namespace, mine: Mapping[str, Any], base: Mapping[str, Any]) -> int:
    import torch

    rd = _rd()
    sys.path.insert(0, str(ROOT / "src"))
    from vsmt import lean_assignment as la, lean_id_decoder as dec, lean_s3_03 as s3

    front, roots = _front(args, mine), _roots(args)
    vocabulary = int(_require(front_dir(roots["out"], front) / "vocabulary.json", "vocabulary.json")["vocabulary"])
    sources = _harvest_sides(mine, base, roots, front, 0, None)
    if args.round == 1:
        if args.cell not in mine["cells"]:
            raise rd.EntryRefusal("round 1 needs --cell")
        sources += _harvest_sides(mine, base, roots, front, 1, args.cell)
    manifest = rd.load_json(ROOT / "configs" / "vsmt" / "lean_s3_01_manifests.json")
    split = s3.checkpoint_split(s3.manifest_houses(manifest, "train"))
    training, selection = set(split["training_houses"]), set(split["selection_houses"])
    outside = sorted({e for e, _ in sources} - training - selection)
    if outside:
        raise rd.EntryRefusal(f"{len(outside)} sources are not S3 train episodes: {outside[:3]}")
    episodes, frames = [], {"train": [], "held_out": []}
    for episode_id, side in sources:
        episode = load_episode(side)
        e = len(episodes)
        episodes.append(episode)
        group = "train" if episode_id in training else "held_out"
        frames[group] += [(e, r) for r, record in enumerate(episode["records"]) if (record["targets"] != -1).any()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = decoder_dir(roots["out"], front, args.round, args.cell if args.round == 1 else None)
    result = train_decoder(episodes, frames, dec=dec, vocabulary=vocabulary,
                           observation_width=la.REID_OUTPUT_DIMENSION + dec.GEOMETRY_WIDTH, seed=int(mine["seed"]),
                           settings=mine["training"], out_dir=out_dir, device=device, workers=int(args.loader_workers))
    rd.write_json(out_dir / "training_receipt.json", {"schema_version": SCHEMA, "step": "IDD-5", "written_utc": rd.utc_now(),
                                                      "code": rd.code_state(), "front_end": front, "round": args.round,
                                                      "cell": args.cell, "vocabulary": vocabulary,
                                                      "sources": [str(s) for _, s in sources], **result})
    rd.say(f"trained: {result['parameters']} parameters, chosen epoch {result['chosen_epoch']}, train association "
           f"{result['train_association_at_chosen_epoch']:.4f} -> {out_dir}")
    return 0


def cmd_existence(args: argparse.Namespace, mine: Mapping[str, Any], base: Mapping[str, Any]) -> int:
    rd = _rd()
    front, roots = _front(args, mine), _roots(args)
    _harvest_sides(mine, base, roots, front, 0, None)
    sources = [f"{pass_root(roots['out'], front, 0, 'ELU-P')}:ELU-P:teacher"]
    if args.round == 1:
        _harvest_sides(mine, base, roots, front, 1, "IDDec-Lifecycle")
        sources.append(f"{pass_root(roots['out'], front, 1, 'IDDec-Lifecycle')}:VSMT-lean:teacher")
    out_dir = existence_dir(roots["out"], front, args.round)
    argv = [sys.executable, "-X", "utf8", str(roots["frozen_root"] / TRAIN_ENTRY), "train"]
    for source in sources:
        argv += ["--source", source]
    argv += ["--arm", "VSMT-lean", "--round", str(args.round), "--seed", str(mine["seed"]), "--out-dir", str(out_dir),
             "--threads", str(args.threads), "--checkpoint", "--foreach"]
    result = rd.run_child(argv, cwd=roots["frozen_root"], env={**os.environ, **base["thread_env"]}, log=out_dir.parent / "existence.log")
    rd.say(f"existence round {args.round}: exit {result['returncode']}, {result['wall_seconds']} s -> {out_dir}")
    return int(result["returncode"])


def cmd_run(args: argparse.Namespace, mine: Mapping[str, Any], base: Mapping[str, Any]) -> int:
    rd = _rd()
    front, roots = _front(args, mine), _roots(args)
    _require_plan(args, mine, front)
    out = front_dir(roots["out"], front)
    r = args.decoder_round
    cells = _run_cells(args, mine)
    decoders = {cell: str(decoder_dir(roots["out"], front, r, cell)) for cell in cells}
    for cell, path in decoders.items():
        _require(Path(path) / DECODER_META, f"round-{r} decoder of {cell}")
    _require(existence_dir(roots["out"], front, r) / EXISTENCE_FILE[r], f"round-{r} existence head")
    jobs = audit_jobs(mine, base, front=front, runs=[*cells, STAND_IN] if r == 1 else cells, episodes=rd.episodes(base, front),
                      t2_dest=Path(args.t2_dest), step=RUN_STEP[r], decoders=decoders, existence_round=r, **roots)
    pool = _pool(args, base, jobs, out)
    rd.write_json(out / f"{RUN_STEP[r]}.json", {"schema_version": SCHEMA, "step": "IDD-7", "decoder_round": r,
                                                "written_utc": rd.utc_now(), "code": rd.code_state(), "pool": pool})
    failed = [r for r in pool["results"] if r["status"] != "succeeded"] + pool["blocked"]
    rd.say(f"run: {len(pool['results'])} run, {len(failed)} not succeeded")
    return 0 if not failed else 3


def _run_cells(args: argparse.Namespace, mine: Mapping[str, Any]) -> list[str]:
    """Every cell, or with --decoder-round 0 the one --cell names."""

    rd = _rd()
    if args.cell is None:
        return list(mine["cells"])
    if args.decoder_round != 0 or args.cell not in mine["cells"]:
        raise rd.EntryRefusal("--cell names one cell of a --decoder-round 0 run")
    return [args.cell]


def cmd_report(args: argparse.Namespace, mine: Mapping[str, Any], base: Mapping[str, Any]) -> int:
    rd = _rd()
    front, roots = _front(args, mine), _roots(args)
    out = front_dir(roots["out"], front)
    r = args.decoder_round
    cells = _run_cells(args, mine)
    decoders = {cell: str(decoder_dir(roots["out"], front, r, cell)) for cell in cells}
    jobs = audit_jobs(mine, base, front=front, runs=cells, episodes=rd.episodes(base, front), t2_dest=Path(args.t2_dest),
                      step=RUN_STEP[r], decoders=decoders, existence_round=r, **roots)
    jobs += audit_jobs(mine, base, front=front, runs=[STAND_IN], episodes=rd.episodes(base, front),
                       t2_dest=Path(args.t2_dest), step="run", decoders={}, **roots)
    states = [rd.job_state(Path(j["out"])) for j in jobs]
    if any(s != "succeeded" for s in states):
        raise rd.EntryRefusal(f"{sum(1 for s in states if s != 'succeeded')} run jobs have not succeeded")
    rows, stand_in_differs = [], []
    for job in jobs:
        extract = rd.load_json(Path(job["out"]) / rd.PATHS_FILE)
        rows.append({**extract, "arm": job["arm"]})
        if job["arm"] == STAND_IN and rd.load_json(Path(job["out"]) / rd.RECEIPT_FILE).get("differing_fields"):
            stand_in_differs.append(job["episode_id"])
    trainings = rd.load_json(ROOT / f"results/vsmt_lean_s3_03_trainings_{front}_10f7013.json")
    rb_eri = trainings["training/round1/VSMT-lean/s7/training_receipt.json"]["train_curve_terms"][-1]["association"]
    c_f2 = {}
    for cell in cells:
        receipt = rd.load_json(Path(decoders[cell]) / "training_receipt.json")
        c_f2[cell] = {"decoder": receipt["train_association_at_chosen_epoch"], "rb_eri_seed7_last_epoch": rb_eri,
                      "passed": receipt["train_association_at_chosen_epoch"] <= rb_eri, "parameters": receipt["parameters"],
                      "chosen_epoch": receipt["chosen_epoch"], "vocabulary": receipt["vocabulary"]}
    read = reading(rows, mine, c_f2=c_f2["IDDec-Lifecycle"]["passed"])
    if r == 0:
        read["round0"] = round0_reading(c_f2["IDDec-Lifecycle"]["passed"], read["model_size"]["contrast"]["node_f1"]["interval"],
                                        mine["reading"]["margins"]["node_f1"])
    export = {"schema_version": SCHEMA, "step": "IDD-8", "decoder_round": r, "decision": mine["decision"], "written_utc": rd.utc_now(),
              "code": rd.code_state(), "config_sha256": rd.file_sha256(CONFIG_PATH), "frozen_commit": base["frozen"]["commit"],
              "front_end": front, "trial": rd.load_json(out / "trial.json")["jobs"],
              "c_f1_stand_in_on_every_episode": {"episodes": len(rd.episodes(base, front)), "differing": stand_in_differs},
              "c_f2": c_f2,
              "audit_cpu_hours": sum(float((rd.load_json(Path(j["out"]) / rd.RECEIPT_FILE).get("child") or {}).get("cpu_seconds") or 0.0)
                                     for j in jobs if r == 1 or j["arm"] != STAND_IN) / 3600,
              "reading": read,
              "note": "validation only, seed 7, post hoc to the test run of S3-05; the decoder sees the frozen descriptor and "
                      "geometry, not the hand-made pair features; tau_r is Rb-ERI's; an unofficial adaptation of MOTIP"}
    path = rd.write_json(args.export, export)
    rd.say(f"report -> {path} sha256 {rd.file_sha256(path)}")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("child", help="internal: the frozen entry behind the IDDec path")
    c.add_argument("--frozen-root", required=True)
    c.add_argument("--mode", choices=("rollout", "stand-in", "decoder"), required=True)
    c.add_argument("--cell")
    c.add_argument("--decoder")
    c.add_argument("--records", action="store_true")
    c.add_argument("--side-dir", required=True)
    c.add_argument("--miss-tolerance", type=int, required=True)
    c.add_argument("entry_argv", nargs=argparse.REMAINDER)
    for name in ("plan", "trial", "harvest", "vocabulary", "train", "existence", "run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--front", required=True)
        p.add_argument("--data-root", default="/root/autodl-tmp")
        p.add_argument("--t2-dest", default="/root/autodl-tmp/t2")
        p.add_argument("--frozen-root", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--workers", type=int)
        p.add_argument("--retry-failed", action="store_true")
        p.add_argument("--min-free-gib", type=float, default=20.0)
        p.add_argument("--round", type=int, choices=(0, 1), default=0)
        p.add_argument("--cell")
        p.add_argument("--loader-workers", type=int, default=8)
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--export")
        p.add_argument("--decoder-round", type=int, choices=(0, 1), default=1)
    args = parser.parse_args(argv)
    if args.command == "child" and args.entry_argv and args.entry_argv[0] == "--":
        args.entry_argv = args.entry_argv[1:]
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "child":
        return child(args)
    rd = _rd()
    mine, base = load_configs()
    commands = {"plan": cmd_plan, "trial": cmd_trial, "harvest": cmd_harvest, "vocabulary": cmd_vocabulary, "train": cmd_train,
                "existence": cmd_existence, "run": cmd_run, "report": cmd_report}
    try:
        return commands[args.command](args, mine, base)
    except rd.EntryRefusal as exc:
        rd.say(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
