"""P2-01 entry point (D-225-P P2-01; PLAN section 10 steps P2-01a to P2-01d) on small synthetic fixtures.

Covers the read boundary and the P2-dev list (on the committed manifest and raw report: 60 episodes, 69,613 frames),
the protocol file, region rows from one synthetic frame (admission by recomputed mask digest, bins, border, depth
rule, counts), crop inputs, the pooling half of the encoder, batched frame groups, the columnar tables (equal to
``p2_01_core.summarise_rows``), the score phase on a synthetic episode directory and the resume rules.  CPU only.
"""
from __future__ import annotations

import io
import json
import random
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_01_separability as sep  # noqa: E402
import p2_common as common  # noqa: E402
from identity_revision import boundary  # noqa: E402
from identity_revision import p2_01_columns as cols  # noqa: E402
from identity_revision import p2_01_core as core  # noqa: E402
from identity_revision import p2_01_episode as ep  # noqa: E402
from vsmt import lean_frontend_cache as fc  # noqa: E402
from vsmt.l1_entities import DINORegionConfig  # noqa: E402

CONFIG = DINORegionConfig(image_height=224, image_width=224, patch_size_pixels=14, patch_token_dimension=8,
                          minimum_total_patch_weight=1.0, unit_norm_validation_tolerance=1e-5)


def tokens(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(16, 16, 8)).astype(np.float32)


class Boundary(unittest.TestCase):
    def test_forbidden_paths_are_refused_by_name(self):
        for path in ("/root/autodl-tmp/vsmt_outputs/s3-02-3f6ef1d/test/procthor", "C:\\data\\test\\x",
                     "/root/autodl-tmp/vsmt_private/s3-05-run/instance", "/root/data/test"):
            with self.assertRaises(boundary.P2BoundaryError):
                boundary.refuse_forbidden_path(path)
        for path in ("/root/autodl-tmp/vsmt_outputs/s3-02-3f6ef1d/validation/x", "/root/autodl-tmp/vsmt_private/s3-03-run",
                     "/root/testing/x", "/root/latest/x"):
            self.assertEqual(boundary.refuse_forbidden_path(path), path)

    def test_entry_refusal_wraps_the_boundary(self):
        with self.assertRaises(common.EntryRefusal):
            common.refuse_paths(["/root/autodl-tmp/vsmt_outputs/s3-02-3f6ef1d/test/a"], reader="t")

    def test_p2_dev_is_the_first_sixty_succeeded_train_episodes(self):
        manifest = common.load_json(PROJECT_ROOT / "configs/vsmt/lean_s3_01_manifests.json")["train"]
        raw = common.load_json(PROJECT_ROOT / "results/vsmt_lean_s3_02_raw_train_3f6ef1d.json")["houses"]
        episodes = boundary.p2_dev_episodes(manifest, raw)
        self.assertEqual(len(episodes), 60)
        self.assertEqual(sum(boundary.expected_frames(raw, episodes).values()), 69613)
        self.assertEqual((episodes[0], manifest.index(episodes[-1])), ("procthor10k-0.1.2-train-06630", 70))
        extended = boundary.p2_dev_episodes(manifest, raw, extended=True)
        self.assertEqual((len(extended), extended[:60]), (120, episodes))

    def test_raw_report_must_cover_the_manifest(self):
        with self.assertRaises(boundary.P2BoundaryError):
            boundary.succeeded_in_manifest_order(["a", "b"], [{"house_id": "a", "status": "succeeded"}])

    def test_fetch_selects(self):
        self.assertEqual(boundary.fetch_selects(["e1", "e2"], split="train", kinds=["raw", "geometry"]),
                         ["train/raw/e1.tar", "train/raw/e2.tar", "train/geometry/e1.tar", "train/geometry/e2.tar"])
        with self.assertRaises(boundary.P2BoundaryError):
            boundary.fetch_selects(["e1"], split="test", kinds=["raw"])


class Protocol(unittest.TestCase):
    def test_committed_protocol_restates_the_registered_constants(self):
        protocol = sep.load_protocol()
        self.assertEqual(protocol["inputs"]["sample"]["expected_frames"], 69613)
        changed = json.loads(json.dumps(protocol))
        changed["pairs"]["minimum_frame_gap"] = 5
        with self.assertRaises(core.P2SeparabilityError):
            core.validate_protocol(changed)

    def test_registered_exclusions_need_an_e1_running_failure(self):
        excluded = sep.load_protocol()["excluded_episodes"]
        self.assertEqual([row["episode_id"] for row in excluded], ["procthor10k-0.1.2-train-06346"])

        def episode(out: Path, name: str, encode: dict | None) -> None:
            folder = out / name
            folder.mkdir(parents=True)
            (folder / "regions.json.gz").write_bytes(b"r")
            common.write_json(folder / "regions_receipt.json", {"status": "succeeded", "code_commit": "abc",
                                                                "outputs": {"regions.json.gz": common.file_sha256(folder / "regions.json.gz")}})
            if encode is not None:
                common.write_json(folder / "encode_receipt.json", {"code_commit": "abc", **encode})

        e1_failure = {"status": "failed", "detail": "E1 running check failed: minimum cosine 0.998606 at 0027:3 | Traceback"}
        protocol = {"excluded_episodes": [{"episode_id": "h2", "check": "E1"}, {"episode_id": "h9", "check": "E1"}]}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            episode(out, "h1", {"status": "succeeded"})
            episode(out, "h2", e1_failure)
            rows = sep.registered_exclusions(protocol, ["h1", "h2"], out)  # h9 is not sampled here: ignored
            self.assertEqual([row["episode_id"] for row in rows], ["h2"])
            self.assertEqual(rows[0]["encode_receipt"]["detail"], "E1 running check failed: minimum cosine 0.998606 at 0027:3")
            with self.assertRaises(common.EntryRefusal):  # a complete (or otherwise failed) episode cannot be excluded
                sep.registered_exclusions({"excluded_episodes": [{"episode_id": "h1"}]}, ["h1", "h2"], out)
            episode(out, "h3", {"status": "failed", "detail": "ValueError: frames: cache 808"})
            with self.assertRaises(common.EntryRefusal):
                sep.registered_exclusions({"excluded_episodes": [{"episode_id": "h3"}]}, ["h3"], out)
            self.assertEqual(sep.registered_exclusions({}, ["h1", "h2"], out), [])

    def test_fetch_list_prints_three_kinds_for_sixty_episodes(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            self.assertEqual(sep.main(["fetch-list", "--data-root", "/data"]), 0)
        lines = buffer.getvalue().splitlines()
        fetch = next(line for line in lines if line.startswith("python ops/vsmt/hf_fetch.py"))
        self.assertIn("--revision d0396685929460b65496883b6007df5f6f23c0c9", fetch)
        self.assertEqual(fetch.count(".tar"), 180)
        self.assertNotIn("/test/", fetch)
        self.assertTrue(any(line.startswith("python reproduce/fetch_extras.py --dest /data --only reid") for line in lines))


def synthetic_frame():
    """A 224 x 224 label image: 1 Mug 10 x 10 (100 px, S1), 2 Bowl 20 x 15 at the border (300 px, R1, admitted),
    3 wall strip (structural, 224 x 4), 4 Cup 4 x 5 (20 px, counted only), 5 Plate two 8 x 8 pieces (128 px, S2)."""

    image = np.zeros((224, 224), dtype=np.uint16)
    image[100:110, 50:60] = 1
    image[0:20, 200:215] = 2
    image[:, 220:224] = 3
    image[150:154, 150:155] = 4
    image[30:38, 30:38] = 5
    image[60:68, 30:38] = 5
    objects = {1: "Mug|1|0|0", 2: "Bowl|2|0|0", 3: "wall|3|0", 4: "Cup|4|0|0", 5: "Plate|5|0|0"}
    return image, objects


class Regions(unittest.TestCase):
    def test_admitted_labels_by_recomputed_digest(self):
        image, _ = synthetic_frame()
        bowl, wall = image == 2, image == 3
        stack = np.stack([bowl, wall])
        digests = [fc.mask_sha256_of(bowl), fc.mask_sha256_of(wall)]
        self.assertEqual(ep.admitted_labels(image, stack, digests, fc.mask_sha256_of), [2, 3])
        with self.assertRaises(ep.P2EpisodeError):  # a digest the pixels do not reproduce
            ep.admitted_labels(image, stack, digests[::-1], fc.mask_sha256_of)
        half = bowl.copy()
        half[:10] = False
        with self.assertRaises(ep.P2EpisodeError):  # a cached mask that is not one whole label region
            ep.admitted_labels(image, half[None], [fc.mask_sha256_of(half)], fc.mask_sha256_of)
        empty = ep.admitted_labels(image, np.zeros((0, 224, 224), dtype=bool), [], fc.mask_sha256_of)
        self.assertEqual(empty, [])

    def test_frame_region_rows(self):
        image, objects = synthetic_frame()
        truth = {"Mug|1|0|0": {"present": True, "centroid_m": [1.0, 0.5, 2.0]}, "Bowl|2|0|0": {"present": True, "centroid_m": [3.0, 0.5, 2.0]}}
        rows, counts, windows = ep.frame_region_rows(
            12, image, objects, [2, 3], depth_ok=lambda mask: int(mask.sum()) >= 120, truth=truth,
            asset_of={"Mug|1|0|0": "Mug_7", "Bowl|2|0|0": "Bowl_1", "Plate|5|0|0": "Plate_2"})
        by_object = {row["object"]: row for row in rows}
        self.assertEqual(sorted(by_object), ["Bowl|2|0|0", "Mug|1|0|0", "Plate|5|0|0", "wall|3|0"])
        mug = by_object["Mug|1|0|0"]
        self.assertEqual(mug, {"ref": "0012:1", "frame": 12, "object": "Mug|1|0|0", "pixels": 100, "bin": "S1", "border": False,
                               "depth_ok": False, "admitted": False, "asset_id": "Mug_7", "centroid_m": [1.0, 0.5, 2.0]})
        self.assertEqual((by_object["Bowl|2|0|0"]["bin"], by_object["Bowl|2|0|0"]["border"], by_object["Bowl|2|0|0"]["admitted"]),
                         ("R1", True, True))
        self.assertEqual((by_object["Plate|5|0|0"]["bin"], by_object["Plate|5|0|0"]["centroid_m"]), ("S2", None))
        self.assertEqual(counts["masks_per_bin"], {"S1": 1, "R1": 1, "R3": 1, "S2": 1, "below_32": 1})
        self.assertEqual(counts["components_per_bin"]["S2"], {"2": 1})
        self.assertEqual(counts["below_32_largest"], {"Cup|4|0|0": 20})
        self.assertEqual(windows["0012:1"], core.crop_window(image == 1))
        core.validate_regions(rows)
        merged = ep.merge_counts([counts, counts])
        self.assertEqual((merged["regions"], merged["masks_per_bin"]["S1"], merged["below_32_largest"]), (10, 2, {"Cup|4|0|0": 20}))

    def test_moved_after_and_pose_difference(self):
        executed = [{"object_id": "Mug|1", "kind": "move"}, {"object_id": "Bowl|2", "kind": "remove"},
                    {"object_id": "Cup|3", "kind": "move", "executed": False}]
        self.assertEqual(ep.moved_after(executed, [100, 130]), {"Mug|1": 130})
        with self.assertRaises(ep.P2EpisodeError):
            ep.moved_after(executed, None)
        a = {"position_m": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]}
        b = {"position_m": [3, 4, 0], "quaternion_xyzw": [0, np.sin(np.pi / 4), 0, np.cos(np.pi / 4)]}
        difference = ep.pose_difference(a, b)
        self.assertAlmostEqual(difference["translation_m"], 5.0)
        self.assertAlmostEqual(difference["rotation_deg"], 90.0, places=6)


class Encoding(unittest.TestCase):
    def setUp(self):
        self.image, _ = synthetic_frame()
        self.rgb = np.random.default_rng(4).integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
        self.masks = {"0012:1": self.image == 1, "0012:2": self.image == 2}
        self.windows = {ref: core.crop_window(mask) for ref, mask in self.masks.items()}

    def test_crop_inputs_match_the_core_crop(self):
        crop = ep.crop_inputs(self.rgb, self.masks["0012:1"], self.windows["0012:1"], with_ring=True)
        rgb, mask = core.crop_and_resize(self.rgb, self.masks["0012:1"], self.windows["0012:1"])
        self.assertTrue(np.array_equal(crop["rgb"], rgb) and np.array_equal(crop["mask"], mask))
        _, ring = core.crop_and_resize(self.rgb, core.ring_mask(self.masks["0012:1"]), self.windows["0012:1"])
        self.assertTrue(np.array_equal(crop["ring"], ring))
        self.assertIsNone(ep.crop_inputs(self.rgb, self.masks["0012:1"], self.windows["0012:1"], with_ring=False)["ring"])

    def test_encode_plan(self):
        regions = {"0012:1": {"frame": 12}, "0012:2": {"frame": 12}, "0013:2": {"frame": 13}}
        windows = {**self.windows, "0013:2": {"top": 0, "left": 0, "side": 224, "longer_side": 80}}
        plan = ep.encode_plan({"descriptor": {"0012:1", "0012:2"}, "ring": {"0012:1"}}, regions, windows=windows,
                              extra_full_frame=["0013:2"])
        self.assertEqual(plan, {12: {"full": ["0012:1", "0012:2"], "crop": ["0012:1", "0012:2"], "ring": ["0012:1"]},
                                13: {"full": ["0013:2"], "crop": [], "ring": []}})

    def test_pooled_descriptors(self):
        full, crop_tokens = tokens(1), {"0012:1": tokens(2)}
        crop = ep.crop_inputs(self.rgb, self.masks["0012:1"], self.windows["0012:1"], with_ring=True)
        plan = {"full": ["0012:1", "0012:2"], "crop": ["0012:1"], "ring": ["0012:1"]}
        whole = {"0012:2": {"top": 0, "left": 0, "side": 224, "longer_side": 80}}
        out = ep.pooled_descriptors(full, crop_tokens, masks=self.masks, crops={"0012:1": crop},
                                    windows={**self.windows, **whole}, plan=plan, c_refs={"0012:1", "0012:2"}, config=CONFIG)
        self.assertTrue(np.allclose(out["F"]["0012:1"], core.pool_floor_free(full, self.masks["0012:1"], CONFIG)))
        self.assertTrue(np.allclose(out["C"]["0012:1"], core.pool_crop(crop_tokens["0012:1"], crop["mask"], CONFIG)))
        self.assertTrue(np.allclose(out["C"]["0012:2"], core.pool_crop(full, self.masks["0012:2"], CONFIG)))  # whole frame: C from F's pass
        self.assertTrue(np.allclose(out["ring_F"]["0012:1"], core.pool_floor_free(full, core.ring_mask(self.masks["0012:1"]), CONFIG)))
        self.assertTrue(np.allclose(out["ring_C"]["0012:1"], core.pool_floor_free(crop_tokens["0012:1"], crop["ring"], CONFIG)))

    def test_encode_frame_groups_keeps_each_frame_its_tokens(self):
        calls = []

        def encode(batch):
            calls.append(batch.shape[0])
            return batch[:, :1, :1, :1].repeat(16, axis=1).repeat(16, axis=2).repeat(4, axis=3)

        def item(frame, crops):
            return {"frame": frame, "full": np.full((3, 224, 224), frame, np.float32),
                    "crops": {ref: {"input": np.full((3, 224, 224), value, np.float32)} for ref, value in crops.items()}}

        items = [item(1, {"0001:5": 101.0}), item(2, {}), item(3, {"0003:1": 301.0, "0003:2": 302.0})]
        out = list(ep.encode_frame_groups(iter(items), encode, batch_size=2))
        self.assertEqual([entry[0]["frame"] for entry in out], [1, 2, 3])
        self.assertTrue(all(size <= 2 for size in calls))
        self.assertEqual(float(out[0][1][0, 0, 0]), 1.0)
        self.assertEqual(float(out[0][2]["0001:5"][0, 0, 0]), 101.0)
        self.assertEqual({ref: float(t[0, 0, 0]) for ref, t in out[2][2].items()}, {"0003:1": 301.0, "0003:2": 302.0})


def synthetic_episode(house: str, seed: int, *, frames: int = 40):
    """Regions of one episode: Mug small (S1) in frames 0-9 then admitted; Bowl, Cup, Spoon (twin of Cup) admitted."""

    rng = random.Random(seed)
    objects = {1: ("Mug|1|0|0", "Mug_7"), 2: ("Bowl|2|0|0", "Bowl_1"), 3: ("Cup|3|0|0", "Cup_1"), 4: ("Cup|4|0|0", "Cup_1")}
    regions = []
    for frame in range(frames):
        for label, (key, asset) in objects.items():
            pixels = rng.randint(70, 120) if (label == 1 and frame < 10) else rng.randint(200, 900)
            regions.append({"ref": ep.region_ref(frame, label), "frame": frame, "object": key, "pixels": pixels,
                            "bin": core.size_bin(pixels), "border": False, "depth_ok": True, "admitted": pixels >= 196,
                            "asset_id": asset, "centroid_m": [float(label), 0.0, 0.2 * label]})
    return regions


def descriptors_for(regions, seed: int, *, drop_c=()):
    rng = np.random.default_rng(seed)
    base = {key: rng.normal(size=8) for key in {row["object"] for row in regions}}
    out = {"F": {}, "C": {}}
    for row in regions:
        out["F"][row["ref"]] = base[row["object"]] + 0.8 * rng.normal(size=8)
        out["C"][row["ref"]] = None if row["ref"] in drop_c else base[row["object"]] + 0.5 * rng.normal(size=8)
    return out


def projector(rows):
    matrix = np.random.default_rng(99).normal(size=(8, 4))
    return [list(np.asarray(row) @ matrix) for row in rows]


def scored_rows(house, seed, *, drop_c=()):
    regions = synthetic_episode(house, seed)
    sampled = ep.sample_episode(regions, episode_id=house, moved={"Mug|1|0|0": 19})
    vectors = core.scheme_vectors(descriptors_for(regions, seed, drop_c=drop_c), projector)
    rows = []
    for stratum in ep.STRATA_SAMPLED:
        rows.extend(core.score_pairs(sampled[stratum]["pairs"], vectors, house=house)["rows"])
    return regions, sampled, rows


class Columns(unittest.TestCase):
    def test_summarise_columns_equals_summarise_rows(self):
        houses = {f"house{n}": scored_rows(f"house{n}", n) for n in range(3)}
        rows = [row for _, _, house_rows in houses.values() for row in house_rows]
        self.assertTrue({row["stratum"] for row in rows} >= {"primary", "moved"})
        expected = core.summarise_rows(rows, iterations=300, seed=5)
        columns = {house: cols.rows_to_columns(house_rows)[0] for house, (_, _, house_rows) in houses.items()}
        got = cols.summarise_columns(columns, iterations=300, seed=5)
        self.assertEqual(json.dumps(got, sort_keys=True), json.dumps(expected, sort_keys=True))
        single = cols.summarise_columns({"house0": columns["house0"]}, iterations=300, seed=5)
        self.assertEqual(json.dumps(single, sort_keys=True),
                         json.dumps(core.summarise_rows(houses["house0"][2], iterations=300, seed=5), sort_keys=True))

    def test_columns_round_trip_and_anchor_groups(self):
        _, _, rows = scored_rows("house0", 0)
        columns, anchors = cols.rows_to_columns(rows)
        self.assertEqual(cols.validate_columns(columns), len(rows))
        self.assertEqual(anchors[int(columns["anchor"][0])], rows[0]["anchor"])
        groups = cols.anchor_groups({"house0": columns}, {"house0": anchors})
        self.assertEqual(len(groups), len({(r["stratum"], r["population"], r["bin"], r["anchor"]) for r in rows}))
        leakage = {f"house0|{g['anchor']}": {"F": 0.5, "C": 0.25} for g in groups}
        summary = ep.leakage_summary(groups, leakage)
        some = next(iter(next(iter(summary["primary"].values())).values()))
        self.assertEqual(some["median_ring_cosine"], {"F": 0.5, "C": 0.25})


class ScorePhaseAndResume(unittest.TestCase):
    def test_score_phase_on_a_synthetic_episode_directory(self):
        regions = synthetic_episode("h1", 1)
        sampled = ep.sample_episode(regions, episode_id="h1", moved={"Mug|1|0|0": 19})
        needed = core.needed_fragments([p for s in ep.STRATA_SAMPLED for p in sampled[s]["pairs"]])
        dropped = sorted(needed["descriptor"])[:1]
        descriptors = descriptors_for(regions, 1, drop_c=dropped)
        refs = sorted(needed["descriptor"])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            counts = {"masks_per_bin": {"S1": 10, "R1": 150}, "components_per_bin": {}, "regions": 160, "below_32_largest": {"Fork|9|0|0": 12}}
            common.write_json_gz(out / "regions.json.gz", {"regions": regions, "counts": counts,
                                                           "poses": {str(f): {"position_m": [0.1 * f, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]} for f in range(40)}})
            common.write_json_gz(out / "pairs.json.gz", sampled)
            common.write_json(out / "encode.json", {"crop_support_insufficient": {"regions": 1, "per_bin": {}}, "e1": None,
                                                    "leakage": {}, "sampling_counts": {}})
            np.savez(out / "descriptors.npz", refs=np.asarray(refs),
                     F=np.stack([descriptors["F"][r] for r in refs]).astype(np.float32),
                     C=np.stack([descriptors["C"][r] if descriptors["C"][r] is not None else np.full(8, np.nan) for r in refs]).astype(np.float32))
            original = sep.projector_for
            sep.projector_for = lambda path, device="cpu": (projector, "fake")
            try:
                receipt = sep.score_phase({"episode_id": "h1", "out": str(out), "commit": "abc", "reid_head": "unused"})
            finally:
                sep.projector_for = original
            self.assertEqual(receipt["status"], "succeeded", receipt.get("detail"))
            self.assertTrue(common.receipt_succeeded(out / "score_receipt.json", sep.OUTPUTS["score"]))
            with np.load(out / "scores.npz") as stored:
                columns = {name: stored[name] for name in cols.column_names()}
            self.assertEqual(cols.validate_columns(columns), receipt["rows"])
            self.assertGreater(float(np.nanmax(columns["translation_m"])), 0.9)
            summary = common.load_json(out / "episode.json")
            self.assertEqual(summary["descriptive"]["in_scope_objects"], 5)  # Mug, Bowl, two Cups and the Fork seen below 32 px
            self.assertEqual(summary["descriptive"]["in_scope_objects_never_admitted"], 1)
            self.assertGreaterEqual(sum(summary["dropped_missing_descriptor"].values()), 1)
            # resume: a digest change makes the phase not done; a failed receipt is kept aside, never overwritten
            (out / "episode.json").write_text("{}", encoding="utf-8")
            self.assertFalse(sep._phase_done(out, "score"))
            common.write_json(out / "score_receipt.json", {"status": "failed"})
            self.assertFalse(sep._prepare(out, "score", retry_failed=False))
            self.assertTrue(sep._prepare(out, "score", retry_failed=True))
            self.assertTrue((out / "score_receipt.failed-1.json").is_file())
            self.assertFalse((out / "score_receipt.json").exists())

    def test_worker_sizing(self):
        info = {"vcpu": 16, "memory_bytes": 64 * 2 ** 30}
        self.assertEqual(common.cpu_workers(info), 14)
        self.assertEqual(common.memory_workers(info, reserve_gib=8, per_worker_gib=2.5), 22)
        self.assertIsNone(common.memory_workers({"vcpu": 4, "memory_bytes": None}, reserve_gib=8, per_worker_gib=2.5))


if __name__ == "__main__":
    unittest.main()
