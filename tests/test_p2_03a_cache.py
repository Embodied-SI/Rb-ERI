"""P2-03a cache phases end to end on a synthetic three-frame episode (no model, CPU, a few seconds).

The fixture writes an S1-02-shaped raw episode (public RGB/depth/records with the generator's frame digest, private
instance images) and a frozen instance cache built with the frozen primitives the S1-03 builder uses (instance-label
masks, ``admit_proposals``, ``build_fragment``, ``build_frame``, ``write_masks_file``, ``seal_episode``).  The phases
then run as on the server, except that the DINOv2 encoder is a fake that returns seeded tokens: plan, encode, write
(MS and MS-F), check (M1 and M3 through the frozen reader ``verify_cache_episode``), strip (M2 input).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "ops" / "p2", PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "vsmt"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_03_cache as cache  # noqa: E402

EPISODE = "procthor10k-0.1.2-train-99999"
LABELS = {"Sofa|1": 11, "Wall|2": 12, "Mug|3": 13, "Pen|4": 14, "Crumb|5": 15}
INTRINSICS = {"fx": 112.0, "fy": 112.0, "cx": 112.0, "cy": 112.0}


def label_image(frame: int) -> np.ndarray:
    image = np.zeros((224, 224), dtype=np.uint8)
    image[10:60, 10:60] = LABELS["Sofa|1"]                     # 2,500 px (frozen)
    image[100:156, 100 + frame:156 + frame] = LABELS["Wall|2"]  # 3,136 px (frozen)
    image[180:190, 20:30] = LABELS["Mug|3"]                     # 100 px (small)
    if frame != 1:
        image[30:39, 150:159] = LABELS["Pen|4"]                 # 81 px (small, absent in frame 1)
    image[200:205, 200:205] = LABELS["Crumb|5"]                 # 25 px (below the floor)
    return image


def unit(rng: np.random.Generator, dim: int) -> list[float]:
    vector = rng.normal(size=dim)
    return [float(v) for v in vector / np.linalg.norm(vector)]


def write_episode(root: Path, frames: int = 3) -> dict:
    """Raw episode and frozen cache under ``root``; returns the task paths."""

    from PIL import Image

    f = cache.frozen()
    policy = f.pose_policy
    commit = policy["applies_to_s1_02_code_commits"][0]
    raw = root / "raw" / EPISODE
    public, private = raw / "public", raw / "private"
    public.mkdir(parents=True)
    private.mkdir(parents=True)
    (raw / "receipt.json").write_text(json.dumps({"code_commit": commit, "status": "succeeded"}), encoding="utf-8")
    frozen_cache = root / "frozen" / EPISODE
    frozen_cache.mkdir(parents=True)
    rng = np.random.default_rng(3)
    seal_inputs = []
    for index in range(frames):
        rgb = rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
        depth = np.full((224, 224), 2.0, dtype=np.float32)
        record = {"observation_index": index,
                  "relative_pose": {"position_m": [0.1 * index, 0.0, 0.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                                    "origin": "observation_0_camera"},
                  "action_summary": {"action": "MoveAhead", "success": True},
                  "rgb_path": f"{index:04d}.rgb.png", "depth_path": f"{index:04d}.depth.npy", "intrinsics": INTRINSICS}
        Image.fromarray(rgb).save(public / record["rgb_path"], format="PNG")
        np.save(public / record["depth_path"], depth)
        from cpmt.hashing import canonical_json
        payload = {"rgb": hashlib.sha256(rgb.tobytes()).hexdigest(), "depth": hashlib.sha256(depth.tobytes()).hexdigest(),
                   **{key: record[key] for key in ("observation_index", "relative_pose", "action_summary")}}
        record["frame_digest"] = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
        (public / f"{index:04d}.frame.json").write_text(json.dumps(record), encoding="utf-8")
        labels = label_image(index)
        Image.fromarray(labels).save(private / f"{index:04d}.instance.png", format="PNG")
        (private / f"{index:04d}.frame.json").write_text(json.dumps({
            "observation_index": index, "frame_digest": record["frame_digest"], "instance_mask_path": f"{index:04d}.instance.png",
            "object_id_to_entity_id": LABELS, "object_visibility": {k: int((labels == v).sum()) for k, v in LABELS.items()}}),
            encoding="utf-8")
        # the frozen S1-03 builder's instance mode, with seeded descriptors in place of DINOv2
        pose = f.cache_runner.causal_pose(record, code_commit=commit, policy=policy)
        masks = f.fc.instance_label_masks(labels, list(LABELS.values()))
        admitted = f.fc.admit_proposals([f.cache_runner.anonymous(mask, n) for n, mask in enumerate(masks)])
        rows = [f.fc.build_fragment(ordinal=n, mask=mask, depth_m=depth, calibration=INTRINSICS, pose=pose,
                                    geometry_config=f.geometry,
                                    descriptors={name: unit(rng, dim) for name, dim in f.fc.DESCRIPTOR_DIMENSIONS.items()})
                for n, mask in enumerate(admitted)]
        built = f.fc.build_frame(tick=index + 1, frame_digest=record["frame_digest"], camera_position_m=pose["position_m"],
                                 camera_forward=f.cache_runner.camera_forward(pose["quaternion_xyzw"]), fragments=rows,
                                 surfaces=[], free_space=[], visibility=[], frontend_config_sha256=f.fc.D223_FRONTEND_CONFIG_SHA256,
                                 descriptor_asset_sha256s=f.assets)
        (frozen_cache / f"{index:04d}{f.cache_runner.FRAME_FILE_SUFFIX}").write_bytes(
            gzip.compress(json.dumps(built).encode("utf-8"), compresslevel=6))
        f.cache_runner.write_masks_file(frozen_cache / f"{index:04d}{f.cache_runner.MASK_FILE_SUFFIX}",
                                        [m.as_array() for m in admitted], [m.mask_sha256 for m in admitted], shape=(224, 224))
        seal_inputs.append({"tick": built["tick"], "frame_seal": built["frame_seal"]})
    sealed = f.fc.seal_episode(seal_inputs, frontend_config_sha256=f.fc.D223_FRONTEND_CONFIG_SHA256,
                               mask_source=f.fc.MASK_SOURCE_INSTANCE)
    (frozen_cache / "episode_seal.json").write_text(json.dumps(sealed, indent=1))
    (frozen_cache / "receipt.json").write_text(json.dumps({"status": "succeeded", "mask_source": f.fc.MASK_SOURCE_INSTANCE}))
    return {"split": "train", "episode_id": EPISODE, "frames": frames, "raw": str(raw), "frozen_cache": str(frozen_cache),
            "caches": {"MS": str(root / "ms" / EPISODE), "MS-F": str(root / "msf" / EPISODE)},
            "stripped": str(root / "stripped" / EPISODE), "work": str(root / "work" / EPISODE), "commit": "c" * 40,
            "frozen_commit": "d" * 40, "frozen_root": str(PROJECT_ROOT), "min_free_gib": 0.0}


class FakeEncoder:
    """``DualEncoder``'s interface with seeded tokens: [B, 16, 16, 384 + 768]."""

    def __init__(self) -> None:
        self.slices = {"vits14": slice(0, 384), "vitb14": slice(384, 1152)}
        self.images, self.seconds = 0, 0.0
        self.checkpoint = {"repository_commit": "fake"}

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        self.images += int(batch.shape[0])
        out = []
        for image in batch:
            seed = int(hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()[:8], 16)
            out.append(np.random.default_rng(seed).normal(size=(16, 16, 1152)).astype(np.float32))
        return np.stack(out)

    def peak_reserved_mib(self) -> None:
        return None


class Phases(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cache.job.frozen_paths(PROJECT_ROOT)
        cls.tmp = tempfile.mkdtemp(prefix="p2_03a_cache_")
        cls.task = write_episode(Path(cls.tmp))
        work = Path(cls.task["work"])
        cls.plan = cache._run_task("plan", cache.plan_episode, cls.task, work / cache.receipt_name("plan"))
        encoder = FakeEncoder()
        cls.encode = cache._run_task("encode", lambda t: cache.encode_episode(t, encoder, loader_workers=0, batch_size=4, guard=-1.0),
                                     cls.task, work / cache.receipt_name("encode"))
        cls.written = {v: cache._run_task("write", cache.write_episode, {**cls.task, "variant": v}, work / cache.receipt_name("write", v))
                       for v in ("MS", "MS-F")}
        cls.checked = {v: cache._run_task("check", cache.check_episode, {**cls.task, "variant": v}, work / cache.receipt_name("check", v))
                       for v in ("MS", "MS-F")}
        cls.stripped = cache._run_task("strip", cache.strip_episode, cls.task, work / cache.receipt_name("strip"))

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_every_phase_succeeds(self):
        for name, receipt in [("plan", self.plan), ("encode", self.encode), *[(f"write {v}", r) for v, r in self.written.items()],
                              *[(f"check {v}", r) for v, r in self.checked.items()], ("strip", self.stripped)]:
            self.assertEqual(receipt["status"], "succeeded", f"{name}: {receipt.get('detail')}")

    def test_plan_counts(self):
        counts = self.plan["counts"]
        self.assertEqual(counts["fragments_frozen"], 6)  # sofa and wall in each of 3 frames
        self.assertEqual(counts["small_regions"], 5)     # mug x3, pen x2
        self.assertEqual(counts["below_floor"], 3)       # crumb x3
        self.assertEqual(counts["depth_dropped"], 0)

    def test_ms_cache_holds_the_small_fragments_and_the_frozen_reader_accepts_it(self):
        f = cache.frozen()
        ms = Path(self.task["caches"]["MS"])
        seal, paths = f.s2_04.verify_cache_episode(ms, f.assets, mask_source=f.fc.MASK_SOURCE_INSTANCE)
        self.assertEqual(len(paths), 3)
        sizes = [sorted(row["pixel_count"] for row in f.cache_runner.load_cache_frame(p)["fragments"]) for p in paths]
        self.assertEqual(sizes, [[81, 100, 2500, 3136], [100, 2500, 3136], [81, 100, 2500, 3136]])
        self.assertEqual(self.written["MS"]["counts"]["small_admitted"], 5)

    def test_ms_and_ms_f_differ_only_in_small_descriptors(self):
        f = cache.frozen()
        a = f.cache_runner.load_cache_frame(Path(self.task["caches"]["MS"]) / "0000.cache.json.gz")
        b = f.cache_runner.load_cache_frame(Path(self.task["caches"]["MS-F"]) / "0000.cache.json.gz")
        for x, y in zip(a["fragments"], b["fragments"]):
            same = {k: v for k, v in x.items() if not k.startswith("descriptor_")} == {k: v for k, v in y.items() if not k.startswith("descriptor_")}
            self.assertTrue(same)
            self.assertEqual(x["descriptor_vitb14"] == y["descriptor_vitb14"], x["pixel_count"] >= 196)

    def test_checks_pass_on_every_frame(self):
        for variant in ("MS", "MS-F"):
            report = json.loads((Path(self.task["work"]) / cache.check_name(variant)).read_text(encoding="utf-8"))
            self.assertTrue(report["passed"], report)
            self.assertEqual((report["m1"]["identical"], report["m3"]["pure"]), (3, 3))
            self.assertEqual(report["m1"]["small_fragments"], 5)

    def test_the_stripped_cache_is_the_frozen_cache(self):
        stripped, frozen_cache = Path(self.task["stripped"]), Path(self.task["frozen_cache"])
        self.assertEqual(json.loads((stripped / "episode_seal.json").read_text())["payload_sha256"],
                         json.loads((frozen_cache / "episode_seal.json").read_text())["payload_sha256"])
        for index in range(3):
            name = f"{index:04d}.cache.json.gz"
            self.assertEqual(gzip.decompress((stripped / name).read_bytes()), gzip.decompress((frozen_cache / name).read_bytes()))

    def test_ms_seal_names_the_admission_and_both_episode_seals(self):
        f = cache.frozen()
        ms = Path(self.task["caches"]["MS"])
        seal = json.loads((ms / f.adm.MS_SEAL_FILE).read_text(encoding="utf-8"))
        self.assertEqual(seal["admission_sha256"], f.adm.ADMISSION_SHA256)
        self.assertEqual(seal["frozen_episode_seal_sha256"],
                         json.loads((Path(self.task["frozen_cache"]) / "episode_seal.json").read_text())["payload_sha256"])
        with self.assertRaises(f.adm.P2AdmissionError):
            f.adm.verify_ms_seal(seal, variant="MS-F", episode_seal=json.loads((ms / "episode_seal.json").read_text()))

    def test_a_second_write_is_refused_while_the_cache_exists(self):
        work = Path(self.task["work"])
        receipt = cache._run_task("write", cache.write_episode, {**self.task, "variant": "MS"}, work / "rewrite_receipt.json")
        self.assertEqual(receipt["status"], "failed")
        self.assertIn("exists", receipt["detail"])

    def test_check_fails_when_a_frozen_fragment_changes(self):
        f = cache.frozen()
        work = Path(self.task["work"])
        copy = Path(self.tmp) / "tampered" / EPISODE
        shutil.copytree(self.task["caches"]["MS"], copy)
        path = copy / "0002.cache.json.gz"
        frame = f.cache_runner.load_cache_frame(path)
        big = next(row for row in frame["fragments"] if row["pixel_count"] >= 196)
        big["centroid_m"][0] += 0.01
        resealed = f.adm._frame_from(frame, frame["fragments"], descriptor_asset_sha256s=f.assets)
        path.write_bytes(gzip.compress(json.dumps(resealed).encode("utf-8"), compresslevel=6))
        seals = [{"tick": f.cache_runner.load_cache_frame(copy / f"{i:04d}.cache.json.gz")["tick"],
                  "frame_seal": f.cache_runner.load_cache_frame(copy / f"{i:04d}.cache.json.gz")["frame_seal"]} for i in range(3)]
        sealed = f.fc.seal_episode(seals, frontend_config_sha256=f.fc.D223_FRONTEND_CONFIG_SHA256, mask_source=f.fc.MASK_SOURCE_INSTANCE)
        (copy / "episode_seal.json").write_text(json.dumps(sealed, indent=1))
        ms_seal = json.loads((copy / f.adm.MS_SEAL_FILE).read_text(encoding="utf-8"))
        body = {k: v for k, v in ms_seal.items() if k != "payload_sha256"}
        body["episode_seal_sha256"] = sealed["payload_sha256"]
        f.common.write_json(copy / f.adm.MS_SEAL_FILE, {**body, "payload_sha256": f.adm.canonical_sha256(body)})
        task = {**self.task, "variant": "MS", "caches": {"MS": str(copy)}, "work": str(work / "tampered")}
        receipt = cache._run_task("check", cache.check_episode, task, work / "tampered" / "check_receipt.json")
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["reason"], "mechanism_check_failed")
        report = json.loads((work / "tampered" / cache.check_name("MS")).read_text(encoding="utf-8"))
        self.assertEqual(report["m1"]["identical"], 2)
        self.assertEqual(report["m3"]["pure"], 3)


if __name__ == "__main__":
    unittest.main()
