"""F-R bonus: the raised rows, the logits with the bonus, the hook around the runner's logit function and its summary
(docs/reviews/2026-12-19_p2_sam2_fr_registration.md).  The last class runs the runner of this checkout on hand-built
frames (torch on CPU for the projection); nothing here reads a cache or a private file."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from identity_revision import p2_fr_bonus as bonus  # noqa: E402
from vsmt import lean_assignment as la  # noqa: E402
from vsmt import lean_runner as lr  # noqa: E402

import test_vsmt_lean_runner as runner_fixture  # noqa: E402

ORDER = list(la.ASSOCIATION_FEATURES)
STATE_AT, DISTANCE_AT = ORDER.index(bonus.STATE_FEATURE), ORDER.index(bonus.DISTANCE_FEATURE)
F_R = bonus.ARMS["F-R"]


def row(fragment: str, entity: str, *, retracted: bool, distance: float) -> dict[str, Any]:
    features = [0.0] * len(ORDER)
    features[STATE_AT] = 1.0 if retracted else 0.0
    features[ORDER.index("state_is_active")] = 0.0 if retracted else 1.0
    features[DISTANCE_AT] = distance
    return {"fragment_id": fragment, "entity_id": entity, "features": features}


def stage(tick: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"tick": tick, "frame_digest": f"{tick:064x}", "association_feature_order": list(ORDER),
            "association_rows": rows, "rows": sorted({r["fragment_id"] for r in rows})}


def logits_of(stage_a: Mapping[str, Any], value: float = -1.5, birth: float = -0.25) -> dict[str, dict[str, float]]:
    return {"association_logits": {f"{r['fragment_id']}|{r['entity_id']}": value for r in stage_a["association_rows"]},
            "birth_logits": {f: birth for f in stage_a["rows"]}}


def log_record(tick: int, operations: list[dict[str, Any]]) -> dict[str, Any]:
    return {"tick": tick, "frame_digest": f"{tick:064x}", "operations": operations}


FRAME = stage(1, [row("f:1", "e:far_retracted", retracted=True, distance=7.25),
                  row("f:1", "e:near_retracted", retracted=True, distance=0.5),
                  row("f:1", "e:far_active", retracted=False, distance=7.25),
                  row("f:2", "e:edge_retracted", retracted=True, distance=3.0)])


class Setting(unittest.TestCase):
    def test_the_registered_arms_and_the_frozen_names_they_read(self):
        self.assertEqual(bonus.ARMS, {"F-R": {"bonus": 2.0, "min_distance_m": 3.0},
                                      "F-R0": {"bonus": 0.0, "min_distance_m": 3.0}})
        self.assertEqual(F_R["min_distance_m"], la.RECALL_LOCAL_RADIUS_M)
        self.assertIn(bonus.STATE_FEATURE, la.ASSOCIATION_FEATURES)
        self.assertIn(bonus.DISTANCE_FEATURE, la.ASSOCIATION_FEATURES)

    def test_a_setting_is_two_finite_non_negative_numbers(self):
        self.assertEqual(bonus.checked_setting({"arm": "F-R", **F_R}), F_R)
        with self.assertRaisesRegex(bonus.P2FrBonusError, "setting_fields_missing"):
            bonus.checked_setting({"bonus": 2.0})
        for bad in ({"bonus": -1.0, "min_distance_m": 3.0}, {"bonus": float("nan"), "min_distance_m": 3.0}):
            with self.assertRaisesRegex(bonus.P2FrBonusError, "setting_not_finite_non_negative"):
                bonus.checked_setting(bad)


class Rows(unittest.TestCase):
    def test_only_retracted_rows_beyond_the_distance_are_raised(self):
        found = bonus.raised_rows(FRAME, min_distance_m=3.0)
        self.assertEqual([r["pair"] for r in found], ["f:1|e:far_retracted"])  # 3.0 m itself is not beyond 3.0 m
        self.assertEqual(found[0], {"pair": "f:1|e:far_retracted", "fragment_id": "f:1", "entity_id": "e:far_retracted",
                                    "distance_m": 7.25})

    def test_rows_that_do_not_fit_the_feature_order_are_refused(self):
        short = stage(1, [{"fragment_id": "f:1", "entity_id": "e:1", "features": [0.0]}])
        with self.assertRaisesRegex(bonus.P2FrBonusError, "feature_arity"):
            bonus.raised_rows(short, min_distance_m=3.0)
        half = stage(1, [row("f:1", "e:1", retracted=True, distance=5.0)])
        half["association_rows"][0]["features"][STATE_AT] = 0.5
        with self.assertRaisesRegex(bonus.P2FrBonusError, "state_flag_not_binary"):
            bonus.raised_rows(half, min_distance_m=3.0)
        with self.assertRaisesRegex(bonus.P2FrBonusError, "feature_order_lacks_state_or_distance"):
            bonus.raised_rows({**FRAME, "association_feature_order": ["cosine_to_descriptor_mean"]}, min_distance_m=3.0)

    def test_the_bonus_changes_the_raised_logit_and_nothing_else(self):
        before = logits_of(FRAME)
        after, rows = bonus.with_bonus(FRAME, before, **F_R)
        self.assertEqual(after["association_logits"]["f:1|e:far_retracted"], 0.5)
        changed = {k for k in before["association_logits"] if after["association_logits"][k] != before["association_logits"][k]}
        self.assertEqual(changed, {"f:1|e:far_retracted"})
        self.assertEqual(after["birth_logits"], before["birth_logits"])
        self.assertEqual(before["association_logits"]["f:1|e:far_retracted"], -1.5)  # the input is not changed in place
        self.assertEqual((rows[0]["logit"], rows[0]["birth_logit"]), (-1.5, -0.25))

    def test_a_bonus_of_zero_returns_equal_logits(self):
        before = logits_of(FRAME)
        after, rows = bonus.with_bonus(FRAME, before, **bonus.ARMS["F-R0"])
        self.assertEqual(after, before)
        self.assertEqual(len(rows), 1)

    def test_malformed_logits_are_refused(self):
        with self.assertRaisesRegex(bonus.P2FrBonusError, "logits_malformed"):
            bonus.with_bonus(FRAME, {"association_logits": {}}, **F_R)
        with self.assertRaisesRegex(bonus.P2FrBonusError, "raised_row_without_logit"):
            bonus.with_bonus(FRAME, {"association_logits": {}, "birth_logits": {}}, **F_R)


class HookTests(unittest.TestCase):
    def setUp(self):
        self.hook = bonus.Hook(F_R, arm="VSMT-lean")
        self.wrapped = self.hook.wrap(lambda arm, config, stage_a, scorer: logits_of(stage_a))

    def test_the_hook_adds_the_bonus_and_keeps_a_frame_once(self):
        first = self.wrapped("VSMT-lean", {}, FRAME, None)
        second = self.wrapped("VSMT-lean", {}, FRAME, None)  # the node audit asks again for the same frame
        self.assertEqual(first, second)
        self.assertEqual(first["association_logits"]["f:1|e:far_retracted"], 0.5)
        self.assertEqual((self.hook.calls, len(self.hook.frames), len(self.hook.raised[1])), (2, 1, 1))

    def test_another_arm_or_a_second_frame_at_one_tick_is_refused(self):
        with self.assertRaisesRegex(bonus.P2FrBonusError, "hook_called_for_another_arm:TAF"):
            self.wrapped("TAF", {}, FRAME, None)
        self.wrapped("VSMT-lean", {}, FRAME, None)
        with self.assertRaisesRegex(bonus.P2FrBonusError, "tick_seen_with_two_frames:1"):
            self.wrapped("VSMT-lean", {}, {**FRAME, "frame_digest": "f" * 64}, None)

    def test_the_summary_counts_the_binds_on_raised_rows(self):
        other = stage(2, [row("f:3", "e:far_retracted", retracted=True, distance=4.0)])
        quiet = stage(3, [row("f:4", "e:far_active", retracted=False, distance=9.0)])
        for frame in (FRAME, other, quiet):
            self.wrapped("VSMT-lean", {}, frame, None)
        log = [log_record(1, [{"atom": "REACTIVATE", "entity_id": "e:far_retracted", "fragment_id": "f:1"},
                              {"atom": "BIRTH", "entity_id": "e:new", "fragment_id": "f:2"},
                              {"atom": "RETRACT", "entity_id": "e:far_active"}]),
               log_record(2, [{"atom": "BIRTH", "entity_id": "e:new2", "fragment_id": "f:3"}]),
               log_record(3, [{"atom": "BIND", "entity_id": "e:far_active", "fragment_id": "f:4"}])]
        found = self.hook.summary(log)
        self.assertEqual({name: found[name] for name in ("calls", "frames_seen", "frames_with_raised_rows", "rows_raised",
                                                         "min_distance_raised_m", "binds_on_raised_rows", "binds_below_birth",
                                                         "binds_by_atom")},
                         {"calls": 3, "frames_seen": 3, "frames_with_raised_rows": 2, "rows_raised": 2,
                          "min_distance_raised_m": 4.0, "binds_on_raised_rows": 1, "binds_below_birth": 1,
                          "binds_by_atom": {"REACTIVATE": 1}})
        self.assertEqual(found["binds"], [{"tick": 1, "atom": "REACTIVATE", "pair": "f:1|e:far_retracted", "fragment_id": "f:1",
                                           "entity_id": "e:far_retracted", "distance_m": 7.25, "logit": -1.5,
                                           "birth_logit": -0.25}])
        self.assertEqual((found["arm"], found["setting"]), ("VSMT-lean", F_R))

    def test_a_log_of_another_run_is_refused(self):
        self.wrapped("VSMT-lean", {}, FRAME, None)
        with self.assertRaisesRegex(bonus.P2FrBonusError, "hook_saw_a_tick_outside_the_log"):
            self.hook.summary([])
        with self.assertRaisesRegex(bonus.P2FrBonusError, "log_frame_differs_from_the_hook:1"):
            self.hook.summary([{"tick": 1, "frame_digest": "0" * 64, "operations": []}])

    def test_install_replaces_the_module_function(self):
        module = types.SimpleNamespace(_association_logits=lambda arm, config, stage_a, scorer: logits_of(stage_a))
        hook = bonus.install(module, F_R, arm="VSMT-lean")
        self.assertEqual(module._association_logits("VSMT-lean", {}, FRAME, None)["association_logits"]["f:1|e:far_retracted"], 0.5)
        self.assertEqual(hook.calls, 1)
        with self.assertRaisesRegex(bonus.P2FrBonusError, "runner_has_no_association_logits"):
            bonus.install(types.SimpleNamespace(), F_R, arm="VSMT-lean")


class FarHead:
    """A stand-in for the frozen heads that refuses far rows: cosine as the association logit, minus 2.0 for a row
    beyond 3 m or of another descriptor (cosine below 0.95; the synthetic projection leaves A and B at 0.88)."""

    def __init__(self) -> None:
        self.inner = runner_fixture.CosineScorer()

    def association_and_birth_logits(self, stage_a: Mapping[str, Any]) -> dict[str, Any]:
        out = self.inner.association_and_birth_logits(stage_a)
        order = list(stage_a["association_feature_order"])
        distance_at, cosine_at = order.index(bonus.DISTANCE_FEATURE), order.index("cosine_to_descriptor_mean")
        for r in stage_a["association_rows"]:
            if float(r["features"][distance_at]) > 3.0 or float(r["features"][cosine_at]) < 0.95:
                out["association_logits"][f"{r['fragment_id']}|{r['entity_id']}"] -= 2.0
        return out

    def existence_logits(self, rows, order) -> dict[str, float]:
        return self.inner.existence_logits(rows, order)


def moved_scenario() -> list[dict[str, Any]]:
    """A and B seen twice; A vanishes for two frames while its place is visible and free; A returns 3.4 m away."""

    fx = runner_fixture
    old, new = [-1.5, 0.0, 2.0], [1.9, 0.0, 2.0]
    free = [fx.box_block([-2.0, -0.5, 1.5], [-1.0, 0.5, 2.5], ordinal=0, kind="free-space")]
    a = fx.fragment_row("region:a", descriptor=fx.A_DESC, centroid=old)
    b = fx.fragment_row("region:b", descriptor=fx.B_DESC, centroid=fx.B_AT)
    back = fx.fragment_row("region:a", descriptor=fx.A_DESC, centroid=new)
    return [fx.cache_frame(1, [a, b], visibility=fx.SEES_ALL, free_space=[]),
            fx.cache_frame(2, [a, b], visibility=fx.SEES_ALL, free_space=[]),
            fx.cache_frame(3, [b], visibility=fx.SEES_ALL, free_space=free),
            fx.cache_frame(4, [b], visibility=fx.SEES_ALL, free_space=free),
            fx.cache_frame(5, [back, b], visibility=fx.SEES_ALL, free_space=[])]


class OnTheRunner(unittest.TestCase):
    """The hook around ``lean_runner._association_logits`` of this checkout, on five hand-built frames."""

    @classmethod
    def setUpClass(cls):
        _, projector = runner_fixture.synthetic_projector()
        cls.projector = staticmethod(projector)  # a plain function on the class would bind the test as its argument

    def run_arm(self, setting: Mapping[str, float] | None):
        original = lr._association_logits
        hook = None
        try:
            if setting is not None:
                hook = bonus.install(lr, setting, arm="VSMT-lean")
            steps, _ = runner_fixture.run_all("VSMT-lean", descriptor=la.SELECTED_DESCRIPTOR, projector=self.projector,
                                              scorer=FarHead(), frames=moved_scenario())
        finally:
            lr._association_logits = original
        return steps, hook

    def test_the_head_alone_opens_a_new_record_for_the_moved_object(self):
        steps, _ = self.run_arm(None)
        self.assertEqual([runner_fixture.atoms_of(s) for s in steps][2:],
                         [{"BIND": 1, "RETRACT": 1}, {"BIND": 1}, {"BIND": 1, "BIRTH": 1}])

    def test_a_bonus_of_zero_ends_in_the_same_memory(self):
        plain, _ = self.run_arm(None)
        hooked, hook = self.run_arm(bonus.ARMS["F-R0"])
        self.assertEqual([s["receipt"] for s in hooked], [s["receipt"] for s in plain])
        self.assertEqual(hooked[-1]["state"]["memory"]["memory_digest"], plain[-1]["state"]["memory"]["memory_digest"])
        found = hook.summary(hooked[-1]["state"]["memory"]["transaction_log"])
        self.assertEqual((found["frames_seen"], found["rows_raised"], found["binds_on_raised_rows"]), (5, 1, 0))

    def test_the_bonus_reactivates_the_far_retracted_record(self):
        steps, hook = self.run_arm(F_R)
        self.assertEqual([runner_fixture.atoms_of(s) for s in steps][2:],
                         [{"BIND": 1, "RETRACT": 1}, {"BIND": 1}, {"BIND": 1, "REACTIVATE": 1}])
        found = hook.summary(steps[-1]["state"]["memory"]["transaction_log"])
        self.assertEqual((found["frames_seen"], found["rows_raised"], found["binds_on_raised_rows"], found["binds_below_birth"],
                          found["binds_by_atom"]), (5, 1, 1, 1, {"REACTIVATE": 1}))
        bind = found["binds"][0]
        self.assertEqual((bind["tick"], bind["fragment_id"]), (5, "region:a"))
        self.assertGreater(bind["distance_m"], 3.0)
        self.assertLess(bind["logit"], bind["birth_logit"])
        self.assertIs(lr._association_logits.__module__, lr.__name__)  # the module function is restored


if __name__ == "__main__":
    unittest.main()
