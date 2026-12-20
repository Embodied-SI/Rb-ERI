"""F-RL gate: the scope rows and their inputs, the hook with and without a gate, the labels, the logistic fit, the
cross-fit, tau and checks G1 to G3 (docs/reviews/2026-12-20_p2_sam2_frl_registration.md).  Hand-built frames and
synthetic rows only; nothing reads a cache or a private file."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from identity_revision import p2_fr_bonus as bonus  # noqa: E402
from identity_revision import p2_frl_gate as g  # noqa: E402
from vsmt import lean_assignment as la  # noqa: E402

from test_p2_02_errors import BOWL, MUG, digest, key, op, record  # noqa: E402

ORDER = list(la.ASSOCIATION_FEATURES)


def arow(fragment: str, entity: str, *, retracted: bool, distance: float, cosine: float = 0.5) -> dict[str, Any]:
    features = [0.0] * len(ORDER)
    features[ORDER.index("state_is_retracted")] = 1.0 if retracted else 0.0
    features[ORDER.index("state_is_active")] = 0.0 if retracted else 1.0
    features[ORDER.index("centroid_distance_m")] = distance
    features[ORDER.index("cosine_to_descriptor_mean")] = cosine
    return {"fragment_id": fragment, "entity_id": entity, "features": features}


def frame(tick: int, rows: list[dict[str, Any]], *, digest_of: str | None = None) -> dict[str, Any]:
    fragments = sorted({r["fragment_id"] for r in rows})
    return {"tick": tick, "frame_digest": digest_of or digest(f"f{tick}"), "association_feature_order": list(ORDER),
            "birth_feature_order": list(la.BIRTH_FEATURES), "association_rows": rows,
            "birth_rows": [{"fragment_id": f, "features": [0.3, 1.0, 4000.0 + n, 0.9]} for n, f in enumerate(fragments)],
            "rows": fragments}


def logits_of(stage_a: dict[str, Any], value: float = -1.5, birth: float = -0.25) -> dict[str, dict[str, float]]:
    return {"association_logits": {f"{r['fragment_id']}|{r['entity_id']}": value for r in stage_a["association_rows"]},
            "birth_logits": {f: birth for f in stage_a["rows"]}}


def payload(tau: float = 0.5) -> dict[str, Any]:
    """A gate that reads only the cosine: p = sigmoid(10 cosine - 5)."""

    weights = [0.0] * len(g.INPUTS)
    weights[g.INPUTS.index("cosine_to_descriptor_mean")] = 10.0
    return {"schema_version": g.SCHEMA_VERSION, "inputs": list(g.INPUTS), "tau": tau, "passed": True,
            "model": {"mean": [0.0] * len(g.INPUTS), "scale": [1.0] * len(g.INPUTS), "weights": weights,
                      "intercept": -5.0}}


FRAME = frame(2, [arow("c", "e:far_same", retracted=True, distance=7.25, cosine=0.9),
                  arow("c", "e:far_look_alike", retracted=True, distance=5.0, cosine=0.2),
                  arow("c", "e:near", retracted=True, distance=1.0, cosine=0.95),
                  arow("d", "e:far_active", retracted=False, distance=6.0, cosine=0.9)])


class Registered(unittest.TestCase):
    def test_the_inputs_are_the_frozen_orders_and_the_scope_is_f_rs(self):
        self.assertEqual(g.INPUTS, tuple(la.ASSOCIATION_FEATURES) + tuple(la.BIRTH_FEATURES))
        self.assertEqual(len(g.INPUTS), 18)
        self.assertEqual(g.SCOPE, bonus.ARMS["F-R"])
        self.assertEqual(g.ARMS, {"F-RL": {"bonus": 2.0, "min_distance_m": 3.0},
                                  "F-RL0": {"bonus": 0.0, "min_distance_m": 3.0}})
        self.assertEqual((g.FIT["C"], g.FIT["folds"], g.FIT["seed"], g.FIT["keep_positive_share"]), (1.0, 5, 20261205, 0.5))
        self.assertEqual(g.CHECKS, {"positive_rows_at_least": 100, "positive_objects_at_least": 20, "auc_at_least": 0.80,
                                    "precision_over_base_rate_at_least": 3.0})


class Scope(unittest.TestCase):
    def test_only_far_retracted_rows_with_the_masks_birth_inputs(self):
        rows = g.scope_rows(FRAME, min_distance_m=3.0)
        self.assertEqual([r["pair"] for r in rows], ["c|e:far_same", "c|e:far_look_alike"])
        self.assertEqual(rows[0]["x"][:14], FRAME["association_rows"][0]["features"])
        self.assertEqual(rows[0]["x"][14:], [0.3, 1.0, 4000.0, 0.9])

    def test_another_feature_order_is_refused(self):
        with self.assertRaisesRegex(g.P2FrlGateError, "birth_feature_order_not_frozen"):
            g.scope_rows({**FRAME, "birth_feature_order": list(reversed(la.BIRTH_FEATURES))}, min_distance_m=3.0)
        with self.assertRaisesRegex(g.P2FrlGateError, "scope_row_without_birth_features"):
            g.scope_rows({**FRAME, "birth_rows": []}, min_distance_m=3.0)


class Hooks(unittest.TestCase):
    def test_the_recording_hook_changes_nothing_and_keeps_every_scope_row(self):
        hook = g.Hook({"bonus": 0.0, "min_distance_m": 3.0}, arm="VSMT-lean", gate=None)
        out = hook.wrap(lambda arm, config, stage_a, scorer: logits_of(stage_a))("VSMT-lean", {}, FRAME, None)
        self.assertEqual(out, logits_of(FRAME))
        table = hook.table()
        self.assertEqual([(r["tick"], r["pair"], r["p"], r["raised"]) for r in table],
                         [(2, "c|e:far_look_alike", None, False), (2, "c|e:far_same", None, False)])
        self.assertEqual((table[0]["logit"], table[0]["birth_logit"], table[0]["frame_digest"]), (-1.5, -0.25, digest("f2")))
        with self.assertRaisesRegex(g.P2FrlGateError, "a_bonus_needs_a_gate"):
            g.Hook({"bonus": 2.0, "min_distance_m": 3.0}, arm="VSMT-lean", gate=None)
        with self.assertRaisesRegex(g.P2FrlGateError, "scope_not_registered"):
            g.Hook({"bonus": 0.0, "min_distance_m": 2.0}, arm="VSMT-lean", gate=None)

    def test_the_gate_raises_only_rows_at_or_above_tau(self):
        gate = g.Gate(payload())
        hook = g.Hook(g.ARMS["F-RL"], arm="VSMT-lean", gate=gate)
        out = hook.apply(FRAME, logits_of(FRAME))
        self.assertEqual(out["association_logits"]["c|e:far_same"], 0.5)
        for pair in ("c|e:far_look_alike", "c|e:near", "d|e:far_active"):
            self.assertEqual(out["association_logits"][pair], -1.5)
        self.assertEqual(out["birth_logits"], logits_of(FRAME)["birth_logits"])
        same = next(r for r in hook.table() if r["pair"] == "c|e:far_same")
        self.assertAlmostEqual(same["p"], 1.0 / (1.0 + math.exp(-4.0)))
        self.assertTrue(same["raised"])

    def test_the_neutral_arm_marks_the_same_rows_and_adds_nothing(self):
        hook = g.Hook(g.ARMS["F-RL0"], arm="VSMT-lean", gate=g.Gate(payload()))
        self.assertEqual(hook.apply(FRAME, logits_of(FRAME)), logits_of(FRAME))
        self.assertEqual([r["pair"] for r in hook.table() if r["raised"]], ["c|e:far_same"])

    def test_a_frame_asked_twice_is_kept_once_and_a_second_frame_at_a_tick_is_refused(self):
        hook = g.Hook(g.ARMS["F-RL"], arm="VSMT-lean", gate=g.Gate(payload()))
        hook.apply(FRAME, logits_of(FRAME))
        hook.apply(FRAME, logits_of(FRAME))
        self.assertEqual((hook.calls, len(hook.table())), (2, 2))
        with self.assertRaisesRegex(g.P2FrlGateError, "tick_seen_with_two_frames:2"):
            hook.apply(frame(2, FRAME["association_rows"], digest_of="0" * 64), logits_of(FRAME))
        with self.assertRaisesRegex(g.P2FrlGateError, "hook_called_for_another_arm"):
            hook.wrap(lambda *a: logits_of(FRAME))("TAF", {}, FRAME, None)

    def test_the_summary_counts_binds_on_raised_rows_only(self):
        hook = g.Hook(g.ARMS["F-RL"], arm="VSMT-lean", gate=g.Gate(payload()))
        hook.apply(FRAME, logits_of(FRAME))
        log = [record(1, []), record(2, [op("REACTIVATE", "e:far_same", "c"), op("REACTIVATE", "e:far_look_alike", "x")])]
        found = hook.summary(log)
        self.assertEqual((found["scope_rows"], found["rows_raised"], found["binds_on_raised_rows"], found["binds_below_birth"]),
                         (2, 1, 1, 1))
        self.assertEqual((found["binds"][0]["pair"], found["binds"][0]["atom"]), ("c|e:far_same", "REACTIVATE"))
        self.assertEqual((found["min_distance_scope_m"], found["tau"]), (5.0, 0.5))
        self.assertGreaterEqual(found["min_p_raised"], 0.5)
        self.assertLess(found["max_p_not_raised"], 0.5)
        with self.assertRaisesRegex(g.P2FrlGateError, "log_frame_differs_from_the_hook"):
            hook.summary([record(1, []), {**record(2, []), "frame_digest": "0" * 64}])

    def test_a_payload_that_is_not_the_registered_gate_is_refused(self):
        with self.assertRaisesRegex(g.P2FrlGateError, "gate_inputs_not_registered"):
            g.Gate({**payload(), "inputs": list(reversed(g.INPUTS))})
        with self.assertRaisesRegex(g.P2FrlGateError, "gate_values"):
            g.Gate(payload(tau=1.0))


class Labels(unittest.TestCase):
    def test_a_row_is_positive_when_its_record_carries_the_masks_object(self):
        history = {"labels": {key("f1", "a"): MUG, key("f1", "b"): BOWL, key("f2", "c"): MUG, key("f2", "w"): None},
                   "transaction_log": [record(1, [op("BIRTH", "e1", "a"), op("BIRTH", "e2", "b")]), record(2, [])],
                   "recall_births": {}, "oracle_edits_by_tick": {}}
        rows = [{"tick": 2, "pair": f"{f}|{e}", "fragment_id": f, "entity_id": e, "logit": -1.0, "birth_logit": 0.0}
                for f, e in (("c", "e1"), ("c", "e2"), ("w", "e1"))]
        found = g.labels(history, rows)
        self.assertEqual([(r["pair"], r["class"], r["positive"]) for r in found],
                         [("c|e1", "same_object", True), ("c|e2", "other_object", False),
                          ("w|e1", "mask_not_an_object", False)])
        self.assertEqual((found[0]["mask_object"], found[0]["record_object"]), (MUG, MUG))


def synthetic(n_houses: int = 30, per_house: int = 40, seed: int = 3) -> list[dict[str, Any]]:
    """Rows whose cosine and birth best-cosine separate positives, with house-level noise."""

    rng = np.random.default_rng(seed)
    out = []
    for h in range(n_houses):
        for i in range(per_house):
            positive = i % 8 == 0
            x = rng.normal(0.0, 1.0, len(g.INPUTS))
            x[g.INPUTS.index("state_is_retracted")] = 1.0
            x[g.INPUTS.index("state_is_active")] = 0.0
            x[g.INPUTS.index("state_is_dormant")] = 0.0
            x[0] += 2.5 if positive else 0.0
            x[14] += 1.5 if positive else 0.0
            out.append({"house": f"h{h:02d}", "x": x.tolist(), "positive": positive, "mask_object": f"obj{i}"})
    return out


class Fit(unittest.TestCase):
    def test_the_fit_is_the_optimum_of_the_registered_objective(self):
        rows = synthetic()
        x = np.asarray([r["x"] for r in rows])
        y = np.asarray([1.0 if r["positive"] else 0.0 for r in rows])
        model = g.fit_logistic(x, y)
        mean, scale = g.standardization(x)
        z = np.hstack([(x - mean) / scale, np.ones((len(y), 1))])
        beta = np.asarray(model["weights"] + [model["intercept"]])
        p = 1.0 / (1.0 + np.exp(-(z @ beta)))
        weight = np.where(y == 1.0, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))
        gradient = z.T @ (weight * (p - y)) + np.r_[beta[:-1] / g.FIT["C"], 0.0]
        self.assertLess(float(np.max(np.abs(gradient))), 1e-8)
        constant = [g.INPUTS.index(n) for n in ("state_is_active", "state_is_dormant", "state_is_retracted")]
        self.assertTrue(all(abs(model["weights"][i]) < 1e-12 and model["scale"][i] == 1.0 for i in constant))
        self.assertTrue(np.allclose(g.predict(model, x), p))

    def test_auc_counts_ties_one_half(self):
        self.assertAlmostEqual(g.auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])), 0.75)
        self.assertAlmostEqual(g.auc(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])), 0.5)
        self.assertAlmostEqual(g.auc(np.array([0, 1]), np.array([0.2, 0.9])), 1.0)

    def test_tau_keeps_half_of_the_positive_rows(self):
        self.assertEqual(g.tau_keeping(np.array([0.5, 0.9, 0.6, 0.8, 0.7])), 0.7)  # 3 of 5
        self.assertEqual(g.tau_keeping(np.array([0.2, 0.9, 0.4, 0.8])), 0.8)  # 2 of 4

    def test_folds_are_by_house_and_fixed_by_the_seed(self):
        houses = [f"h{n}" for n in range(12)]
        folds = g.folds_of(houses + houses[:3])
        self.assertEqual(set(folds), set(houses))
        self.assertEqual(set(folds.values()), set(range(5)))
        self.assertEqual(folds, g.folds_of(list(reversed(houses))))

    def test_the_gate_passes_on_separable_rows_and_loads(self):
        found = g.fit_gate(synthetic())
        self.assertTrue(found["passed"], found["checks"])
        self.assertEqual(found["checks"]["G1_positives"]["positive_rows"], 150)
        crossed = found["cross_fit"]
        self.assertGreaterEqual(crossed["kept_positive_rows"], 75)
        self.assertAlmostEqual(found["checks"]["G3_selectivity"]["ratio"], crossed["precision_at_tau"] / crossed["base_rate"])
        gate = g.Gate(found)
        x = np.asarray(synthetic()[0]["x"])
        self.assertAlmostEqual(gate.probability(x), float(g.predict(found["model"], x[None, :])[0]))
        self.assertEqual(found["tau"], crossed["tau"])

    def test_too_few_positives_stop_before_any_fit(self):
        rows = synthetic(n_houses=5, per_house=16)  # 10 positives
        found = g.fit_gate(rows)
        self.assertFalse(found["passed"])
        self.assertIsNone(found["model"])
        self.assertEqual(found["checks"]["G2_separation"], {"passed": False, "not_evaluated": "G1 failed"})

    def test_rows_that_do_not_separate_fail_g2(self):
        rows = synthetic()
        rng = np.random.default_rng(9)
        for r in rows:
            r["x"] = rng.normal(0.0, 1.0, len(g.INPUTS)).tolist()
        found = g.fit_gate(rows)
        self.assertTrue(found["checks"]["G1_positives"]["passed"])
        self.assertFalse(found["checks"]["G2_separation"]["passed"])
        self.assertFalse(found["passed"])


class OnTheRunner(unittest.TestCase):
    """The hook around ``lean_runner._association_logits`` of this checkout, on the five frames of the F-R test (A
    leaves, is retracted and returns 3.4 m away)."""

    @classmethod
    def setUpClass(cls):
        import test_p2_fr_bonus as fr_test

        cls.fr_test = fr_test
        _, projector = fr_test.runner_fixture.synthetic_projector()
        cls.projector = staticmethod(projector)

    def run_arm(self, setting: dict[str, float] | None, gate: g.Gate | None):
        from vsmt import lean_runner as lr

        original = lr._association_logits
        hook = None
        try:
            if setting is not None:
                hook = g.install(lr, setting, arm="VSMT-lean", gate=gate)
            steps, _ = self.fr_test.runner_fixture.run_all("VSMT-lean", descriptor=la.SELECTED_DESCRIPTOR,
                                                           projector=self.projector, scorer=self.fr_test.FarHead(),
                                                           frames=self.fr_test.moved_scenario())
        finally:
            lr._association_logits = original
        return steps, hook

    def test_the_recording_hook_reads_real_frames_and_ends_in_the_same_memory(self):
        plain, _ = self.run_arm(None, None)
        hooked, hook = self.run_arm({"bonus": 0.0, "min_distance_m": 3.0}, None)
        self.assertEqual(hooked[-1]["state"]["memory"]["memory_digest"], plain[-1]["state"]["memory"]["memory_digest"])
        table = hook.table()
        self.assertEqual([(r["tick"], r["fragment_id"]) for r in table], [(5, "region:a")])
        self.assertEqual(len(table[0]["x"]), 18)
        self.assertGreater(table[0]["x"][g.INPUTS.index("pixel_count")], 0.0)

    def test_the_gate_decides_whether_the_far_record_comes_back(self):
        x = self.run_arm({"bonus": 0.0, "min_distance_m": 3.0}, None)[1].table()[0]["x"]
        cosine = x[g.INPUTS.index("cosine_to_descriptor_mean")]
        opened = payload(tau=0.5)
        opened["model"]["intercept"] = 1.0 - 10.0 * cosine  # z = +1 at the returning row, p > 0.5
        closed = payload(tau=0.5)
        closed["model"]["intercept"] = -1.0 - 10.0 * cosine  # z = -1, p < 0.5
        steps, hook = self.run_arm(g.ARMS["F-RL"], g.Gate(opened))
        self.assertEqual(self.fr_test.runner_fixture.atoms_of(steps[-1]), {"BIND": 1, "REACTIVATE": 1})
        self.assertEqual(hook.summary(steps[-1]["state"]["memory"]["transaction_log"])["binds_below_birth"], 1)
        steps, hook = self.run_arm(g.ARMS["F-RL"], g.Gate(closed))
        self.assertEqual(self.fr_test.runner_fixture.atoms_of(steps[-1]), {"BIND": 1, "BIRTH": 1})
        self.assertEqual(hook.summary(steps[-1]["state"]["memory"]["transaction_log"])["rows_raised"], 0)


if __name__ == "__main__":
    unittest.main()
