"""P2-03a scope switch and per-scope diagnostics (D-225-P3 items 5 and 6).  CPU only, under a second.

The scope test drives the frozen ``TruthTableBuilder`` itself: a mug seen with at most 100 px is out of the frozen
node scope and in the expanded one, and the frozen module constant is 196 again after every call.
"""
from __future__ import annotations

import doctest
import sys
import types
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_03_scope as scope  # noqa: E402
from vsmt import lean_runner as lr  # noqa: E402

BOX = {"aabb_min_m": [0.0, 0.0, 0.0], "aabb_max_m": [0.1, 0.1, 0.1], "centroid_m": [0.05, 0.05, 0.05]}
TRUTH = {"Mug|1": {"present": True, **BOX}, "Sofa|2": {"present": True, **BOX}}


class FrozenTeacherStandIn:
    """The two members of ``lean_evaluation.EpisodeTeacher`` the scope switch touches."""

    def __init__(self) -> None:
        self.builder = lr.TruthTableBuilder()
        self.frames = 0

    def label_frame(self, step, **kwargs):
        self.frames += 1
        return {"step": step}


def table(teacher, pixels: int) -> dict:
    return teacher.builder.update({"object_visibility": {"Mug|1": pixels, "Sofa|2": 900}}, TRUTH)


class ScopeSwitch(unittest.TestCase):
    def test_frozen_scope_is_the_frozen_class(self):
        self.assertIs(scope.scoped_teacher_class(FrozenTeacherStandIn, scope="frozen", runner_module=lr), FrozenTeacherStandIn)

    def test_a_100_px_mug_is_in_scope_only_when_expanded(self):
        frozen = scope.scoped_teacher_class(FrozenTeacherStandIn, scope="frozen", runner_module=lr)()
        expanded = scope.scoped_teacher_class(FrozenTeacherStandIn, scope="expanded", runner_module=lr)()
        self.assertFalse(table(frozen, 100)["Mug|1"]["in_scope"])
        self.assertTrue(table(expanded, 100)["Mug|1"]["in_scope"])
        self.assertEqual(lr.OBSERVABLE_MIN_PIXELS, 196)
        self.assertTrue(table(frozen, 900)["Sofa|2"]["in_scope"])
        self.assertFalse(scope.scoped_teacher_class(FrozenTeacherStandIn, scope="expanded", runner_module=lr)().builder
                         .update({"object_visibility": {"Mug|1": 63}}, TRUTH)["Mug|1"]["in_scope"])

    def test_floor_restored_after_an_error(self):
        with self.assertRaises(RuntimeError):
            with scope.observable_floor(lr, 64):
                self.assertEqual(lr.OBSERVABLE_MIN_PIXELS, 64)
                raise RuntimeError("boom")
        self.assertEqual(lr.OBSERVABLE_MIN_PIXELS, 196)

    def test_refuses_a_runner_whose_floor_is_not_frozen(self):
        moved = types.SimpleNamespace(OBSERVABLE_MIN_PIXELS=64)
        with self.assertRaisesRegex(scope.P2ScopeError, "scope_floor_not_frozen"):
            scope.scoped_teacher_class(FrozenTeacherStandIn, scope="expanded", runner_module=moved)
        with self.assertRaisesRegex(scope.P2ScopeError, "scope_unknown"):
            scope.scoped_teacher_class(FrozenTeacherStandIn, scope="tiny", runner_module=lr)


class Recorder(unittest.TestCase):
    def frame(self, digest, pixels):
        return {"frame_digest": digest,
                "fragments": [{"fragment_id": f"fragment:{n:04d}", "pixel_count": p} for n, p in enumerate(pixels)]}

    def test_largest_view_and_small_keys(self):
        recorder = scope.RunRecorder()
        recorder.observe(self.frame("d1", [400, 120]), {"object_visibility": {"Mug|1": 120, "Sofa|2": 400}})
        recorder.observe(self.frame("d2", [90]), {"object_visibility": {"Mug|1": 90, "Pen|3": 70, "Dust|4": 20}})
        self.assertEqual(recorder.max_visibility, {"Mug|1": 120, "Sofa|2": 400, "Pen|3": 70, "Dust|4": 20})
        self.assertEqual(recorder.small_keys, {"d1|fragment:0001", "d2|fragment:0000"})
        self.assertEqual(recorder.scope_instances("frozen"), {"Sofa|2"})
        self.assertEqual(recorder.scope_instances("expanded"), {"Sofa|2", "Mug|1", "Pen|3"})
        self.assertEqual((recorder.frames, recorder.fragments), (2, 3))

    def test_recorded_teacher_hands_each_frame_over(self):
        seen = []

        class Spy(scope.RunRecorder):
            def observe(self, cache_frame, private_record):
                seen.append((cache_frame["frame_digest"], private_record["tick"]))

        cls = scope.recorded_teacher_class(FrozenTeacherStandIn, lambda teacher: Spy())
        teacher = cls()
        self.assertEqual(teacher.label_frame(3, cache_frame={"frame_digest": "d3"}, private_record={"tick": 3}), {"step": 3})
        self.assertEqual(seen, [("d3", 3)])


class SmallOnly(unittest.TestCase):
    def test_counts_by_state(self):
        memory = {"entities": [
            {"state": "active", "evidence": [{"frame_digest": "d1", "fragment_id": "fragment:0001"}]},
            {"state": "active", "evidence": [{"frame_digest": "d1", "fragment_id": "fragment:0000"},
                                             {"frame_digest": "d2", "fragment_id": "fragment:0000"}]},
            {"state": "retracted", "evidence": [{"frame_digest": "d2", "fragment_id": "fragment:0000"}]},
            {"state": "active", "evidence": [{"frame_digest": "d1", "fragment_id": "fragment:0000"}]},
        ]}
        out = scope.small_only_entities(memory, {"d1|fragment:0001", "d2|fragment:0000"})
        self.assertEqual(out["small_only"], {"active": 1, "retracted": 1})
        self.assertEqual(out["with_small_evidence"], {"active": 2, "retracted": 1})
        self.assertEqual(out["entities"], {"active": 3, "retracted": 1})
        self.assertEqual(out["small_only_total"], 2)

    def test_empty_run_per_scope(self):
        observer = types.SimpleNamespace(labels={}, totals={}, recall_births={}, events=[], pre_move_keys={},
                                         max_pre_move_pixels={})
        out = scope.scoped_diagnostics(observer, scope.RunRecorder(), [], final_memory=None)
        self.assertEqual(set(out), {"frozen", "expanded", "small_only_entities", "fragments_seen"})
        self.assertEqual((out["frozen"]["floor_px"], out["expanded"]["floor_px"]), (196, 64))
        self.assertIsNone(out["small_only_entities"])


def load_tests(loader, tests, ignore):
    tests.addTests(doctest.DocTestSuite(scope))
    return tests


if __name__ == "__main__":
    unittest.main()
