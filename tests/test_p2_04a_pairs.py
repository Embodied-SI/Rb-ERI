"""P2-04-1 pair evidence: contact rows of a frame and their sums per record pair, on hand-made frames.  No file is read."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_03b_candidates as cands  # noqa: E402
from identity_revision import p2_04a_pairs as pairs  # noqa: E402

SHAPE = (12, 12)


def mask(r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    out = np.zeros(SHAPE, dtype=bool)
    out[r0:r1, c0:c1] = True
    return out


def fragment(lower: list[float], upper: list[float], pixels: int, descriptor: list[float] | None = None) -> dict:
    return {"aabb_min_m": lower, "aabb_max_m": upper, "pixel_count": pixels, "descriptor": descriptor or [1.0, 0.0]}


def evidence() -> pairs.PairEvidence:
    return pairs.PairEvidence(vertical_axis=1, contact_max_gap_m=0.25, on_below_tolerance_m=0.25)


# image rows grow downwards: the mug mask sits on the upper edge of the table-top mask
MUG_MASK, TABLE_MASK, WALL_MASK = mask(2, 5, 4, 7), mask(5, 8, 1, 11), mask(0, 2, 0, 12)
MUG = fragment([0.40, 0.80, 0.40], [0.50, 0.92, 0.50], 9, [1.0, 0.0])
TABLE = fragment([0.00, 0.76, 0.00], [1.20, 0.78, 0.80], 30, [0.0, 1.0])
WALL = fragment([0.00, 0.00, 3.00], [2.00, 2.50, 3.05], 24, [1.0, 1.0])
FRAGMENTS = {"fragment:mug": MUG, "fragment:table": TABLE, "fragment:wall": WALL}
IDS = ["fragment:mug", "fragment:table", "fragment:wall"]


def add(ev: pairs.PairEvidence, tick: int, *, digest: str | None = None, ids: list[str] | None = None,
        masks: list[np.ndarray] | None = None, points: dict | None = None) -> dict:
    return ev.add_frame(tick=tick, frame_digest=digest or f"d{tick}", fragment_ids=ids or IDS, fragments=FRAGMENTS,
                        masks=np.stack(masks or [MUG_MASK, TABLE_MASK, WALL_MASK]), surface_points=points or {})


def key(tick: int, name: str) -> str:
    return f"d{tick}|fragment:{name}"


class Frame(unittest.TestCase):
    def test_mask_contacts_agree_with_the_frozen_relation(self) -> None:
        rng = np.random.default_rng(5)
        for _ in range(20):
            boxes = rng.integers(0, 9, size=(5, 2))
            stack = np.stack([mask(int(r), int(r) + int(rng.integers(1, 4)), int(c), int(c) + int(rng.integers(1, 4)))
                              for r, c in boxes])
            ids = [f"fragment:{n}" for n in range(5)]
            frozen = cands.frame_relations("d", ids, stack)
            mine = {("d", ids[i], ids[j]): relation for i, j, relation, _, _ in pairs.mask_contacts(stack)}
            self.assertEqual(mine, frozen)

    def test_contact_length_and_overlap(self) -> None:
        found = pairs.mask_contacts(np.stack([MUG_MASK, TABLE_MASK, WALL_MASK]))
        self.assertEqual(found, [(0, 1, "touching", 3, 0), (0, 2, "touching", 3, 0)])
        nested = pairs.mask_contacts(np.stack([mask(2, 6, 2, 6), mask(3, 5, 3, 5)]))
        self.assertEqual([(row[2], row[4]) for row in nested], [("nested", 4)])

    def test_boxes(self) -> None:
        lo, hi = np.asarray([[0.0, 0.0, 0.0]]), np.asarray([[1.0, 1.0, 1.0]])
        self.assertEqual(float(pairs.box_gap(lo[0], hi[0], np.asarray([1.5, 0.2, 0.2]), np.asarray([2.0, 0.4, 0.4]))), 0.5)
        self.assertEqual(float(pairs.box_gap(lo[0], hi[0], np.asarray([0.5, 0.2, 0.2]), np.asarray([2.0, 0.4, 0.4]))), 0.0)
        half = pairs.inside_share(np.asarray([[0.5, 0.0, 0.0]]), np.asarray([[1.5, 1.0, 1.0]]), lo, hi, (0, 1, 2))
        self.assertAlmostEqual(float(half[0]), 0.5)
        flat = pairs.inside_share(np.asarray([[0.2, 0.5, 0.2]]), np.asarray([[0.4, 0.5, 0.4]]), lo, hi, (0, 1, 2))
        self.assertEqual(float(flat[0]), 1.0)  # no volume: the centre decides

    def test_planes(self) -> None:
        grid = [[x, 0.0, z] for x in (0.0, 1.0, 2.0) for z in (0.0, 1.0)]
        floor, shelf = pairs.fit_plane(grid), pairs.fit_plane([[x, 0.3, z] for x, _, z in grid])
        wall = pairs.fit_plane([[x, z, 5.0] for x, _, z in grid])
        angle, offset = pairs.plane_relation(floor, shelf)
        self.assertAlmostEqual(angle, 0.0, places=5)
        self.assertAlmostEqual(offset, 0.3)
        self.assertAlmostEqual(pairs.plane_relation(floor, wall)[0], 90.0, places=5)
        self.assertIsNone(pairs.fit_plane(grid[:2]))
        self.assertEqual(pairs.plane_relation(floor, None), (None, None))

    def test_a_contact_across_a_depth_edge_is_dropped(self) -> None:
        ev = evidence()
        self.assertEqual(add(ev, 1), {"fragments": 3, "mask_contacts": 2, "contact_rows": 1})  # mug | wall: 2.5 m apart
        self.assertEqual(ev.counts["dropped_far_in_3d"], 1)
        with self.assertRaisesRegex(pairs.P2PairsError, "pair_frame_tick_not_increasing"):
            add(ev, 1, digest="again")


class Table(unittest.TestCase):
    def setUp(self) -> None:
        self.ev = evidence()
        for tick in (1, 2, 4):
            add(self.ev, tick)
        self.owner = {key(t, name): f"entity:{name}" for t in (1, 2, 4) for name in ("mug", "table", "wall")}

    def test_sums_of_an_ordered_pair(self) -> None:
        table = self.ev.table(self.owner, since=2)
        self.assertEqual(table.pairs(), [("entity:mug", "entity:table"), ("entity:table", "entity:mug")])
        up = table.row("entity:mug", "entity:table")
        self.assertEqual(set(up), set(pairs.STATISTICS))
        self.assertEqual((up["rows"], up["frames_contact"], up["frames_touching"], up["frames_nested"]), (3.0, 3.0, 3.0, 0.0))
        self.assertEqual((up["frames_on"], up["frames_on_since"], up["first_tick"], up["last_tick"]), (3.0, 1.0, 1.0, 4.0))
        self.assertEqual(table.on_ticks_since("entity:mug", "entity:table"), [4])
        self.assertEqual(self.ev.table(self.owner, since=0).on_ticks_since("entity:mug", "entity:table"), [1, 2, 4])
        self.assertEqual(table.on_ticks_since("entity:mug", "entity:wall"), [])
        self.assertAlmostEqual(up["gap_mean_m"], 0.02)       # mug bottom 0.80 - table top 0.78
        self.assertAlmostEqual(up["rise_mean_m"], 0.04)
        self.assertAlmostEqual(up["footprint_mean"], 1.0)
        self.assertAlmostEqual(up["size_ratio_mean"], 0.3)
        self.assertEqual((up["contact_px_mean"], up["cosine_mean"], up["plane_rows"]), (3.0, 0.0, 0.0))
        down = table.row("entity:table", "entity:mug")
        self.assertAlmostEqual(down["gap_mean_m"], 0.76 - 0.92)
        self.assertAlmostEqual(down["rise_mean_m"], -0.04)
        self.assertEqual(down["frames_on"], 3.0)             # within the tolerance: the features carry the direction
        self.assertLess(down["footprint_mean"], 0.02)
        self.assertIsNone(table.row("entity:mug", "entity:wall"))

    def test_a_child_below_its_partner_is_no_on_observation(self) -> None:
        ev = pairs.PairEvidence(vertical_axis=1, contact_max_gap_m=0.25, on_below_tolerance_m=0.01)
        add(ev, 1)
        table = ev.table({key(1, name): f"entity:{name}" for name in ("mug", "table")}, since=0)
        self.assertEqual(table.row("entity:mug", "entity:table")["frames_on"], 1.0)
        self.assertEqual(table.row("entity:table", "entity:mug")["frames_on"], 0.0)

    def test_evidence_follows_the_owner_of_the_fragments(self) -> None:
        folded = {k: ("entity:top" if v == "entity:table" and k.startswith("d4") else v) for k, v in self.owner.items()}
        table = self.ev.table(folded, since=0)
        self.assertEqual(table.row("entity:mug", "entity:table")["frames_contact"], 2.0)
        self.assertEqual(table.row("entity:mug", "entity:top")["frames_contact"], 1.0)
        merged = {k: ("entity:table" if v == "entity:mug" else v) for k, v in self.owner.items()}
        self.assertEqual(self.ev.table(merged, since=0).pairs(), [])   # both fragments in one record: no pair
        partial = {k: v for k, v in self.owner.items() if not k.startswith("d2")}
        self.assertEqual(self.ev.table(partial, since=0).row("entity:mug", "entity:table")["rows"], 2.0)

    def test_two_fragments_of_one_record_in_a_frame_count_one_frame(self) -> None:
        ev = evidence()
        fragments = {**FRAGMENTS, "fragment:leg": fragment([0.45, 0.70, 0.45], [0.55, 0.90, 0.55], 6)}
        ev.add_frame(tick=1, frame_digest="d1", fragment_ids=[*IDS, "fragment:leg"], fragments=fragments,
                     masks=np.stack([MUG_MASK, TABLE_MASK, WALL_MASK, mask(8, 10, 4, 7)]), surface_points={})
        owner = {"d1|fragment:mug": "entity:mug", "d1|fragment:table": "entity:table", "d1|fragment:leg": "entity:mug"}
        row = ev.table(owner, since=0).row("entity:mug", "entity:table")
        self.assertEqual((row["rows"], row["frames_contact"]), (2.0, 1.0))

    def test_plane_features_average_the_rows_that_have_them(self) -> None:
        ev = evidence()
        grid = [[x, 0.78, z] for x in (0.0, 0.6, 1.2) for z in (0.0, 0.8)]
        lifted = [[x, 0.80, z] for x, _, z in grid]
        add(ev, 1, points={"fragment:mug": lifted, "fragment:table": grid})
        add(ev, 2)
        row = ev.table({key(t, n): f"entity:{n}" for t in (1, 2) for n in ("mug", "table")}, since=0).row("entity:mug", "entity:table")
        self.assertEqual(row["plane_rows"], 1.0)
        self.assertAlmostEqual(row["plane_angle_mean_deg"], 0.0, places=4)
        self.assertAlmostEqual(row["plane_offset_mean_m"], 0.02)

    def test_sightings_covisibility_and_missed_ticks(self) -> None:
        add(self.ev, 5, ids=["fragment:table"], masks=[TABLE_MASK])
        owner = {**self.owner, key(5, "table"): "entity:table"}
        table = self.ev.table(owner, since=2)
        self.assertEqual(table.tick[table.sightings("entity:mug")].tolist(), [4])
        self.assertEqual(table.tick[table.sightings("entity:table")].tolist(), [4, 5])
        self.assertEqual(table.tick[table.sightings("entity:mug", since=0)].tolist(), [1, 2, 4])
        self.assertEqual(table.sightings("entity:absent").size, 0)
        self.assertEqual(table.covisible_frames("entity:mug", "entity:table"), 3)
        self.ev.add_log_record({"tick": 5, "operations": [{"atom": "NOOP", "entity_id": "entity:mug"},
                                                          {"atom": "BIND", "entity_id": "entity:table", "fragment_id": "f"}]})
        self.assertEqual(self.ev.missed_since("entity:mug", 2), [5])
        self.assertEqual(self.ev.missed_since("entity:mug", 5), [])
        self.assertEqual(self.ev.missed_since("entity:table", 0), [])


if __name__ == "__main__":
    unittest.main()
