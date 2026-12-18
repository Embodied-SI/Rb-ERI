"""D-224-REV part D: the cost-source swap, the registered cells, the job lists and the reading."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for item in (ROOT / "src", ROOT / "ops" / "vsmt"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import review_hybrid as rh  # noqa: E402
from vsmt import lean_arms, lean_runner  # noqa: E402

STAGE_A = {"association_feature_order": ["cosine_to_descriptor_mean"],
           "association_rows": [{"fragment_id": "f0", "entity_id": "e0", "features": [0.42]}], "rows": {"f0": {}}}
ELIGIBLE = [{"entity_id": "e0", "features": [0.95]}, {"entity_id": "e1", "features": [0.10]}]
ORDER = ["free_space_coverage_ratio"]


def report(node, residual, kept, events):
    matched, predicted, truth = node
    return {"node_prf1": {"node_f1": 2 * matched / (predicted + truth), "matched": matched, "predicted": predicted, "truth": truth},
            "missing_residual_rate": {"missing_residual_rate": residual / 4, "residual": residual, "judged": 4},
            "false_retract_rate": {"false_retract_rate": 0.5, "false_retracts": 1, "judged_retracts": 2},
            "false_retract_rate_in_scope": {"false_retract_rate": 0.5, "false_retracts": 1, "judged_retracts": 2},
            "identity_continuity": {"identity_continuity": kept / events, "kept": kept, "events": events, "no_prior_carrier": 0},
            "retrieval_success": {"retrieval_success": 1.0, "successes": 1, "events": 1},
            "contamination_auc": {"contamination_auc": 0.5, "frames": 10},
            "size_and_cost": {"active_entity_count": 7.0, "lifecycle_version_count": 9.0}}


class SwapTest(unittest.TestCase):
    def setUp(self):
        self.frozen = (lean_runner._association_logits, lean_runner._existence)
        self.observe = lean_runner._observe_matches
        self.names = (lean_runner.lm.apply_program, lean_runner.compile_frame_program)

    def tearDown(self):
        lean_runner._association_logits, lean_runner._existence = self.frozen
        lean_runner._observe_matches = self.observe
        lean_runner.lm.apply_program, lean_runner.compile_frame_program = self.names

    def test_association_swap_answers_with_the_hand_scores_for_the_method_arm_only(self):
        rh.install_swaps(lean_runner, lean_arms, arm="VSMT-lean", association="hand", existence="learned", theta_b=0.6, rho_h=None)
        got = lean_runner._association_logits("VSMT-lean", {"tau_r": 0.25}, STAGE_A, None)
        self.assertEqual(got, lean_arms.hand_cost_association_logits(STAGE_A, theta_b=0.6))
        self.assertEqual(got, {"association_logits": {"f0|e0": 0.42}, "birth_logits": {"f0": 0.6}})
        self.assertIs(lean_runner._existence, self.frozen[1])  # the learned existence head stays in place
        with self.assertRaises(Exception):  # another learned arm still goes to its scorer, absent here
            lean_runner._association_logits("AssocOnly", {}, STAGE_A, None)

    def test_existence_swap_answers_with_the_coverage_rule(self):
        rh.install_swaps(lean_runner, lean_arms, arm="VSMT-lean", association="learned", existence="hand", theta_b=None, rho_h=0.9)
        decisions, state = lean_runner._existence("VSMT-lean", {"tau_r": 0.8}, ELIGIBLE, ORDER, {"k": 1}, None)
        self.assertEqual(decisions, {"e0": "RETRACT", "e1": "NOOP"})
        self.assertEqual(state, {"k": 1})
        self.assertIs(lean_runner._association_logits, self.frozen[0])

    def test_no_swap_leaves_the_frozen_dispatch(self):
        rh.install_swaps(lean_runner, lean_arms, arm="VSMT-lean", association="learned", existence="learned", theta_b=None, rho_h=None)
        self.assertEqual((lean_runner._association_logits, lean_runner._existence), self.frozen)
        self.assertEqual((lean_runner.lm.apply_program, lean_runner.compile_frame_program), self.names)
        self.assertIs(lean_runner._observe_matches, self.observe)

    def test_rule_existence_keeps_the_rule_arm_state_through_both_calls(self):
        elu_p = {"theta_a": 0.7, "d_a": 1.0, "free_space_weight": 2.0, "retract_threshold": 0.0, "initial_log_odds": 1.0,
                 "persistence_log_decay_per_tick": 0.0, "match_gain": 0.5}
        rh.install_swaps(lean_runner, lean_arms, arm="VSMT-lean", association="learned", existence="ELU-P", theta_b=None,
                         rho_h=None, rule_config=elu_p)
        decisions, state = lean_runner._existence("VSMT-lean", {"tau_r": 0.8}, ELIGIBLE, ORDER, {}, None)
        self.assertEqual(decisions, {"e0": "RETRACT", "e1": "NOOP"})  # 1.0 - 2.0 * 0.95 < 0 <= 1.0 - 2.0 * 0.10
        self.assertEqual((decisions, state), self.frozen[1]("ELU-P", elu_p, ELIGIBLE, ORDER, {}, None))
        state = lean_runner._observe_matches("VSMT-lean", {"tau_r": 0.8}, state, ["e1"])
        self.assertAlmostEqual(state["log_odds"]["e1"], 1.0 - 0.2 + 0.5)  # a match adds ELU-P's gain
        self.assertEqual(lean_runner._observe_matches("TAF", {}, {"k": 1}, ["e0"]), {"k": 1})
        self.assertIs(lean_runner._association_logits, self.frozen[0])  # the learned association stays in place

    def test_rac_existence_counts_negative_renders_across_frames(self):
        rac = {"theta_a": 0.7, "d_a": 1.0, "rho_rac": 0.7, "n_rac": 2}
        rh.install_swaps(lean_runner, lean_arms, arm="VSMT-lean", association="learned", existence="RAC", theta_b=None,
                         rho_h=None, rule_config=rac)
        first, state = lean_runner._existence("VSMT-lean", {"tau_r": 0.8}, ELIGIBLE, ORDER, {}, None)
        second, state = lean_runner._existence("VSMT-lean", {"tau_r": 0.8}, ELIGIBLE, ORDER, state, None)
        self.assertEqual((first["e0"], second["e0"], second["e1"]), ("NOOP", "RETRACT", "NOOP"))
        state = lean_runner._observe_matches("VSMT-lean", {"tau_r": 0.8}, {"negative_renders": {"e0": 1}}, ["e0"])
        self.assertEqual(state, {"negative_renders": {"e0": 0}})  # a match clears the run

    def test_rule_association_goes_to_the_frozen_dispatch_of_the_rule_arm(self):
        lean_runner._association_logits = lambda name, config, stage_a, scorer: (name, config)
        rac = {"theta_a": 0.7, "d_a": 1.0, "rho_rac": 0.7, "n_rac": 2}
        rh.install_swaps(lean_runner, lean_arms, arm="VSMT-lean", association="RAC", existence="RAC", theta_b=None, rho_h=None,
                         written_arm="RAC", rule_config=rac)
        self.assertEqual(lean_runner._association_logits("VSMT-lean", {"tau_r": 0.8}, STAGE_A, None), ("RAC", rac))
        self.assertEqual(lean_runner._association_logits("TAF", {"x": 1}, STAGE_A, None), ("TAF", {"x": 1}))

    def test_written_arm_reaches_the_executor_and_the_decision_basis_for_the_method_arm_only(self):
        seen = []
        lean_runner.lm.apply_program = lambda memory, program, **named: seen.append(named["method_id"])
        rh.install_swaps(lean_runner, lean_arms, arm="VSMT-lean", association="hand", existence="hand", theta_b=0.6, rho_h=0.8,
                         written_arm="HandCost")
        for name in ("VSMT-lean", "TAF"):
            lean_runner.lm.apply_program({}, {}, method_id=name, dormancy_missed_opportunity_limit=3)
        self.assertEqual(seen, ["HandCost", "TAF"])
        operations = [{"atom": "RETRACT", "entity_id": "e0"}]
        geometry = {"e0": {"should_be_visible_ratio": 1.0, "free_space_coverage_ratio": 0.9}}
        for name, written in (("VSMT-lean", "HandCost"), ("TAF", "TAF")):
            program = lean_runner.compile_frame_program(operations, {"frame_digest": "d", "fragments": []}, association_logits={},
                                                        birth_logits={}, geometry=geometry, arm=name)
            self.assertEqual(program["operations"][0]["decision_basis"]["arm"], written)


class RegistrationTest(unittest.TestCase):
    def setUp(self):
        self.hybrid, self.base = rh.load_configs()

    def test_cells_cover_the_two_by_two_and_values_come_from_the_selected_configurations(self):
        cells = {(c["association"], c["existence"]) for c in self.hybrid["cells"].values()}
        self.assertEqual({c for c in cells if not set(c) & set(rh.RULE_SOURCES)},
                         {(a, e) for a in ("learned", "hand") for e in ("learned", "hand")})
        self.assertEqual({c for c in cells if set(c) & set(rh.RULE_SOURCES)},
                         {("ELU-P", "ELU-P"), ("RAC", "RAC"), ("learned", "ELU-P"), ("learned", "RAC")})
        self.assertEqual(rh.cell_values(self.hybrid, self.base, "instance"), {"tau_r": 0.8, "theta_b": 0.7, "rho_h": 0.9})
        self.assertEqual(rh.cell_values(self.hybrid, self.base, "sam2"), {"tau_r": 0.25, "theta_b": 0.6, "rho_h": 0.8})
        self.assertEqual(self.hybrid["pilot"]["cells"], ["CosAssoc-LearnedExist", "LearnedAssoc-HandExist"])
        self.assertEqual(self.hybrid["pilot"]["seeds"], [7])
        self.assertEqual({name: c["written_arm"] for name, c in self.hybrid["cells"].items() if c["written_arm"]},
                         {"check-both": "HandCost", "check-elup": "ELU-P", "check-rac": "RAC"})

    def test_rule_arm_configurations_are_the_selected_ones(self):
        rd = rh._rd()
        self.assertEqual(rd.check_selection({**self.base, "paths": {"arms": self.hybrid["rule_arms"]}}), [])
        self.assertEqual(sorted(self.hybrid["rule_arms"]["ELU-P"]["configs"]["sam2"]["config"]),
                         sorted([*lean_arms.GRID_PARAMETERS["ELU-P"], *lean_arms.ELU_P_FITTED]))

    def test_trial_checks(self):
        self.assertTrue(rh.trial_check("check-none", [], self.hybrid))
        self.assertFalse(rh.trial_check("check-none", ["arm"], self.hybrid))
        self.assertTrue(rh.trial_check("check-both", ["arm", "config"], self.hybrid))
        # the fields the run of 2026-12-18 under the name VSMT-lean differed in
        self.assertFalse(rh.trial_check("check-both", ["arm", "config", "final_memory_digest", "report"], self.hybrid))
        self.assertFalse(rh.trial_check("check-both", None, self.hybrid))  # the compare did not run
        self.assertIsNone(rh.trial_check("CosAssoc-LearnedExist", None, self.hybrid))
        self.assertTrue(rh.trial_check("check-elup", ["arm", "config"], self.hybrid))
        self.assertFalse(rh.trial_check("check-rac", ["arm", "config", "trajectory_sha256"], self.hybrid))
        self.assertIsNone(rh.trial_check("LearnedAssoc-RACExist", None, self.hybrid))

    def test_job_lists(self):
        roots = dict(data_root=Path("/d"), t2_dest=Path("/t2"), frozen_root=Path("/frozen"), part_a_out=Path("/a"), out=Path("/o"))
        pilot = rh.hybrid_jobs(self.hybrid, self.base, cells=self.hybrid["pilot"]["cells"], seeds=[7],
                               fronts=("instance", "sam2"), episode=None, **roots)
        self.assertEqual(len(pilot), 2 * 86)  # the two open cells at one seed
        self.assertEqual({(j["cell"], j["association"], j["existence"]) for j in pilot},
                         {("CosAssoc-LearnedExist", "hand", "learned"), ("LearnedAssoc-HandExist", "learned", "hand")})
        self.assertTrue(all(j["reference"] is None for j in pilot))
        self.assertTrue(all(j["written_arm"] is None for j in pilot))  # the pilot cell runs under the name VSMT-lean
        job = pilot[0]
        argv = job["audit_argv"]
        self.assertEqual(argv[argv.index("--arm") + 1], "VSMT-lean")
        self.assertEqual(argv[argv.index("--manifest-split") + 1], "validation")
        self.assertIn("weights_grouped.json", argv[argv.index("--heads") + 1])
        self.assertIn("VSMT-lean-c08-s7", job["part_a_receipt"].replace("\\", "/"))
        trial = self.hybrid["trial"]
        three = rh.hybrid_jobs(self.hybrid, self.base, cells=trial["cells"], seeds=[trial["seed"]],
                               fronts=[trial["front_end"]], episode=trial["episode"], **roots)
        self.assertEqual([j["cell"] for j in three], trial["cells"])
        self.assertEqual([j["written_arm"] for j in three], [None, "HandCost", None])
        references = {j["cell"]: (j["reference"] or "").replace("\\", "/") for j in three}
        self.assertIn("VSMT-lean", references["check-none"])
        self.assertIn("HandCost", references["check-both"])
        self.assertEqual(references["CosAssoc-LearnedExist"], "")
        rows = rh.reference_rows(self.hybrid, self.base, arms=list(self.hybrid["reading"]["reference_arms"]), seeds=[7],
                                 t2_dest=Path("/t2"), part_a_out=Path("/a"))
        self.assertEqual(len(rows), 86 * (5 + 1))
        self.assertEqual(sum(1 for r in rows if r["paired"]), 86 * 2)

    def test_rules_scope_job_lists(self):
        roots = dict(data_root=Path("/d"), t2_dest=Path("/t2"), frozen_root=Path("/frozen"), part_a_out=Path("/a"), out=Path("/o"))
        scope, trial = self.hybrid["rules"], self.hybrid["trial"]
        jobs = rh.hybrid_jobs(self.hybrid, self.base, cells=scope["cells"], seeds=scope["seeds"], fronts=("instance", "sam2"),
                              episode=None, **roots)
        self.assertEqual(len(jobs), 2 * 86)
        self.assertTrue(all(j["association"] == "learned" and j["written_arm"] is None and j["reference"] is None for j in jobs))
        rac = next(j for j in jobs if j["cell"] == "LearnedAssoc-RACExist" and j["front_end"] == "sam2")
        self.assertEqual(rac["rule_config"], {"theta_a": 0.7, "d_a": 1.0, "rho_rac": 0.7, "n_rac": 2})
        self.assertEqual(rac["audit_argv"][rac["audit_argv"].index("--arm") + 1], "VSMT-lean")  # Rb-ERI's heads and name
        four = rh.hybrid_jobs(self.hybrid, self.base, cells=scope["trial_cells"], seeds=[trial["seed"]],
                              fronts=[trial["front_end"]], episode=trial["episode"], **roots)
        self.assertEqual([j["written_arm"] for j in four], ["ELU-P", "RAC", None, None])
        self.assertIn("ELU-P-c10/", four[0]["reference"].replace("\\", "/"))
        self.assertIn("RAC-c06/", four[1]["reference"].replace("\\", "/"))
        rows = rh.reference_rows(self.hybrid, self.base, arms=scope["reference_arms"], seeds=scope["seeds"],
                                 t2_dest=Path("/t2"), part_a_out=Path("/a"))
        self.assertEqual(len(rows), 86 * (5 + 1 + 1))
        # part A wrote path records for Rb-ERI; the rule arms are compared by their reports alone
        self.assertEqual({r["arm"] for r in rows if r["paths"]}, {"VSMT-lean"})


class ReadingTest(unittest.TestCase):
    def test_pairs_houses_and_events(self):
        hybrid, _ = rh.load_configs()
        kept, lost = {"judged": True, "category": "kept"}, {"judged": True, "category": "chose_birth"}
        mine = [{"front_end": "sam2", "arm": "CosAssoc-LearnedExist", "seed": 7, "episode_id": "h1",
                 "report": report((8, 10, 10), 1, 2, 2), "records": [{**kept, "ordinal": 0}, {**kept, "ordinal": 1}]},
                {"front_end": "sam2", "arm": "CosAssoc-LearnedExist", "seed": 7, "episode_id": "h2",
                 "report": report((6, 10, 10), 2, 0, 1), "records": [{**lost, "ordinal": 0}]}]
        refs = []
        for seed, node in ((7, 6), (19, 4)):
            for house, records in (("h1", [{**kept, "ordinal": 0}, {**lost, "ordinal": 1}]), ("h2", [{**kept, "ordinal": 0}])):
                refs.append({"front_end": "sam2", "arm": "VSMT-lean", "seed": seed, "episode_id": house, "paired": seed == 7,
                             "report": report((node, 10, 10), 2, 1, 2), "records": records if seed == 7 else None})
        refs.append({"front_end": "sam2", "arm": "HandCost", "seed": None, "episode_id": "h1", "paired": True,
                     "report": report((5, 10, 10), 0, 1, 2), "records": [{**kept, "ordinal": 0}]})
        block = rh.hybrid_reading(mine, refs, hybrid, ["sam2"])["sam2"]
        cell = block["cells"]["CosAssoc-LearnedExist"]
        self.assertAlmostEqual(cell["summary"]["node_f1_pooled"], 0.7)
        self.assertEqual(cell["summary"]["identity_continuity_counts"]["kept"], 2)
        events = cell["against"]["VSMT-lean"]["events"]
        self.assertEqual((events["both_kept"], events["mine_only_kept"], events["other_only_kept"]), (1, 1, 1))
        self.assertTrue(cell["falsifier"]["hypothesis_not_supported"])  # one each way is no gain
        houses = cell["against"]["VSMT-lean"]["houses"]["node_f1"]
        self.assertEqual(houses["houses"], 2)
        self.assertAlmostEqual(houses["mean_difference"], 0.1)
        self.assertLessEqual(houses["interval"][0], houses["interval"][1])
        self.assertEqual(sorted(block["node_f1_house_mean_by_seed"]["VSMT-lean"]), [7, 19])
        self.assertFalse(cell["falsifier"]["node_f1_below_lowest_method_seed"])
        self.assertEqual(cell["against"]["HandCost"]["events"]["events_in_one_run_only"], 2)
        self.assertEqual(cell["falsifier"]["against"], "VSMT-lean")  # the run that shares the learned existence head
        self.assertEqual((cell["falsifier"]["cosine_only_kept"], cell["falsifier"]["learned_only_kept"]), (1, 1))
        self.assertEqual(sorted(cell["against"]["VSMT-lean"]["events_by_seed"]), [7])
        self.assertNotIn("two_by_two", block)  # one open cell only

    def test_five_seed_form_pairs_by_seed_and_contrasts_the_four_cells(self):
        hybrid, _ = rh.load_configs()
        kept, lost = {"judged": True, "category": "kept", "ordinal": 0}, {"judged": True, "category": "chose_birth", "ordinal": 0}

        def rows(arm, seed, h1, h2, paired=None):
            out = []
            for house, (node, record) in (("h1", h1), ("h2", h2)):
                row = {"front_end": "sam2", "arm": arm, "seed": seed, "episode_id": house,
                       "report": report((node, 10, 10), 1, 1, 1), "records": [record]}
                out.append(row if paired is None else {**row, "paired": paired})
            return out

        mine = (rows("CosAssoc-LearnedExist", 7, (4, kept), (4, kept)) + rows("CosAssoc-LearnedExist", 19, (2, kept), (4, lost))
                + rows("LearnedAssoc-HandExist", 7, (6, lost), (6, kept)) + rows("LearnedAssoc-HandExist", 19, (6, kept), (4, lost)))
        refs = (rows("VSMT-lean", 7, (8, lost), (6, kept), True) + rows("VSMT-lean", 19, (6, lost), (6, lost), True)
                + rows("HandCost", None, (4, kept), (2, kept), True))
        block = rh.hybrid_reading(mine, refs, hybrid, ["sam2"])["sam2"]
        cosine, learned = block["cells"]["CosAssoc-LearnedExist"], block["cells"]["LearnedAssoc-HandExist"]
        # seed 7 with seed 7 and seed 19 with seed 19: the hybrid alone keeps h1 in both seeds
        events = cosine["against"]["VSMT-lean"]
        self.assertEqual(events["events_by_seed"][7]["mine_only_kept"], 1)
        self.assertEqual((events["events"]["mine_only_kept"], events["events"]["both_kept"], events["events"]["neither_kept"]), (2, 1, 1))
        self.assertEqual(cosine["falsifier"], {"against": "VSMT-lean", "cosine_only_kept": 2, "learned_only_kept": 0,
                                               "hypothesis_not_supported": False, "seeds_with_cosine_ahead": 2, "seeds": 2,
                                               "node_f1_below_lowest_method_seed": True, "seeds_below_lowest_method_seed": 2})
        # the cell with the coverage rule is read against HandCost, whose one run pairs with every seed
        self.assertEqual(learned["falsifier"]["against"], "HandCost")
        self.assertEqual((learned["falsifier"]["cosine_only_kept"], learned["falsifier"]["learned_only_kept"]), (2, 0))
        self.assertEqual(learned["falsifier"]["seeds_below_lowest_method_seed"], 1)
        houses = learned["against"]["HandCost"]["houses"]["node_f1"]
        self.assertAlmostEqual(houses["mean_difference"], 0.25)  # h1 (0.2 + 0.2) / 2, h2 (0.4 + 0.2) / 2
        self.assertEqual([round(v, 6) for v in houses["mean_difference_by_seed"]], [0.3, 0.2])
        table = block["two_by_two"]
        self.assertEqual(table["seeds"], [7, 19])
        got = {name: round(value["node_f1"]["mean_difference"], 6) for name, value in table["contrasts"].items()}
        self.assertEqual(got, {"association_at_learned_existence": 0.3, "association_at_hand_existence": 0.25,
                               "existence_at_learned_association": 0.1, "existence_at_cosine_association": 0.05,
                               "interaction": 0.05})
        self.assertEqual(table["contrasts"]["interaction"]["node_f1"]["houses"], 2)

    def test_rule_cell_is_read_against_the_run_that_shares_its_association(self):
        hybrid, _ = rh.load_configs()
        kept, lost = {"judged": True, "category": "kept", "ordinal": 0}, {"judged": True, "category": "chose_birth", "ordinal": 0}

        def rows(arm, seed, node, residual, records):
            return [{"front_end": "sam2", "arm": arm, "seed": seed, "episode_id": house, "paired": True,
                     "report": report((node, 10, 10), residual, 1, 1), "records": None if records is None else [records[i]]}
                    for i, house in enumerate(("h1", "h2"))]

        mine = rows("LearnedAssoc-ELUPExist", 7, 6, 1, [kept, lost])
        refs = rows("VSMT-lean", 7, 8, 1, [lost, lost]) + rows("ELU-P", None, 4, 0, None)
        block = rh.hybrid_reading(mine, refs, hybrid, ["sam2"], ["VSMT-lean", "ELU-P"])["sam2"]
        cell = block["cells"]["LearnedAssoc-ELUPExist"]
        self.assertNotIn("falsifier", cell)
        self.assertEqual(cell["rule_against_learned_head"], {
            "residue_not_above": True, "node_f1_not_below": False, "identities_not_fewer": True,
            "false_retract_rate_not_higher": True, "rule_only_kept": 1, "learned_head_only_kept": 0,
            "learned_head_not_shown_to_add": False})  # node F1 0.6 against 0.8 in both houses
        self.assertIsNone(cell["against"]["ELU-P"]["events"])  # no path records for the rule arm
        self.assertAlmostEqual(cell["against"]["ELU-P"]["houses"]["node_f1"]["mean_difference"], 0.2)
        self.assertNotIn("two_by_two", block)


if __name__ == "__main__":
    unittest.main()
