"""D-224-REV part F tests for the driver ``ops/vsmt/review_iddec.py``.

Pinned here: a frame rebuilt from the harvest records gives the decoder the same inputs as the live scorer saw
(rows, sealed pairs, queries, trajectory tokens, gaps and states), so training and inference read one function;
the installed run_episode reproduces the frozen runner's receipts in rollout and stand-in modes, writes one record
per frame and counts the open-loop agreement and the unseen gaps; the frame scorer answers the node audit's repeated
call from its cache and refuses any other unbound call; training writes one checkpoint per epoch, picks the epoch of
lowest held-out loss, resumes without retraining and saves a decoder that loads under its digest; the job lists name
the registered arms, configurations and heads; the two readings follow the registered rules.  Torch on CPU,
hand-built frames only.
"""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT / "src", PROJECT_ROOT / "tests", PROJECT_ROOT / "ops" / "vsmt"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from vsmt import lean_assignment as la  # noqa: E402
from vsmt import lean_id_decoder as dec  # noqa: E402
from vsmt import lean_runner as lr  # noqa: E402
import review_iddec as iddec  # noqa: E402
import test_vsmt_lean_runner as fixtures  # noqa: E402
import test_vsmt_lean_id_decoder as decoder_tests  # noqa: E402

LOSS = ("labelled", "birth")
VOCABULARY = 8


def synthetic_labels(view, stage_a):
    """Teacher stand-in: each row's first sealed entity, BIRTH for a row without one, one excluded row per frame."""

    targets = {}
    for n, fragment_id in enumerate(str(f) for f in stage_a["rows"]):
        entities = sorted(str(r["entity_id"]) for r in stage_a["association_rows"] if str(r["fragment_id"]) == fragment_id)
        if n == 1:
            targets[fragment_id] = {"status": "unlabelled", "target": None, "key": None}
        elif entities:
            targets[fragment_id] = {"status": "labelled", "target": entities[0], "key": f"obj-{fragment_id}"}
        else:
            targets[fragment_id] = {"status": "birth", "target": la.BIRTH_COLUMN_PREFIX + fragment_id, "key": f"obj-{fragment_id}"}
    return {"tick": int(view["tick"]), "frame_index": int(view["tick"]) - 1, "targets": targets, "identity_continuity": None}


def harvest(directory: Path):
    """The Lifecycle cell on the fixture episode, its bound frames, and the records written from them."""

    seen = decoder_tests.bound_frames("IDDec-Lifecycle")
    writer = iddec.RecordWriter(directory, dec=dec, loss_statuses=LOSS)
    labels = []
    for frame in seen:
        writer.frame(frame["view"], frame["memory"], frame["stage_a"])
        labels.append(synthetic_labels(frame["view"], frame["stage_a"]))
        writer.targets(labels[-1])
    return seen, labels, writer.close()


class RecordRoundTripTests(unittest.TestCase):
    def test_rebuilt_frames_give_the_decoder_the_live_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            seen, labels, summary = harvest(Path(tmp))
            episode = iddec.load_episode(Path(tmp))
        self.assertEqual(summary["frames"], len(seen))
        self.assertEqual(len(episode["records"]), len(seen))
        for frame, record, labelled in zip(seen, episode["records"], labels):
            live = dec.frame_inputs(frame["view"], frame["memory"], frame["stage_a"], frame["store"], vocabulary=VOCABULARY)
            rebuilt, targets = iddec.rebuild_inputs(episode, record, dec, vocabulary=VOCABULARY)
            self.assertEqual(len(rebuilt["rows"]), len(live["rows"]))
            self.assertEqual(len(rebuilt["entities"]), len(live["entities"]))
            np.testing.assert_array_equal(rebuilt["allowed"], live["allowed"])
            for name in ("token_entity", "token_gap", "token_latest", "token_tick", "entity_state"):
                np.testing.assert_array_equal(rebuilt[name], live[name], err_msg=name)
            for name in ("queries", "tokens"):
                np.testing.assert_allclose(rebuilt[name], live[name], rtol=1e-6, atol=1e-6, err_msg=name)
            # targets map back to the live ids by position
            column = dict(zip(rebuilt["entities"], live["entities"]))
            for i, fragment_id in enumerate(live["rows"]):
                wanted = labelled["targets"][fragment_id]
                got = targets[i]
                if wanted["status"] not in LOSS:
                    self.assertIsNone(got)
                elif wanted["status"] == "birth":
                    self.assertTrue(got.startswith(la.BIRTH_COLUMN_PREFIX))
                else:
                    self.assertEqual(column[got], wanted["target"])
        self.assertGreater(sum(len(r["trajectory_ids"]) for r in episode["records"]), 0)


class InstalledRunnerTests(unittest.TestCase):
    def _modules(self, scorer_class):
        runner = types.SimpleNamespace(run_frame=lr.run_frame, initial_state=lr.initial_state, run_episode=lr.run_episode)
        model = types.SimpleNamespace(LeanScorer=scorer_class)
        teacher_class = type("Teacher", (), {"label_frame": lambda self, step, **named: synthetic_labels(step["view"], step["stage_a"])})
        return runner, model, types.SimpleNamespace(EpisodeTeacher=teacher_class)

    def _install(self, mode, cell, directory, scorer_class=None):
        runner, model, ev = self._modules(scorer_class or (lambda heads, device="cpu": fixtures.CosineScorer()))
        writer = iddec.RecordWriter(directory, dec=dec, loss_statuses=LOSS)
        side = iddec.SideCounters(loss_statuses=LOSS, tolerance=30, birth_prefix=la.BIRTH_COLUMN_PREFIX)
        iddec.install(lr=runner, lean_model=model, ev=ev, dec=dec, mode=mode, cell=cell, decoder_dir=None, writer=writer, side=side)
        return runner, model, ev, writer, side

    def test_rollout_mode_is_the_frozen_elu_p_run_with_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner, _, ev, writer, _ = self._install("rollout", None, Path(tmp))
            teacher = ev.EpisodeTeacher()
            mine = []
            for step in runner.run_episode(fixtures.scenario(), episode_id="ep-0001", arm="ELU-P", config=fixtures.CONFIGS["ELU-P"],
                                           policy=fixtures.POLICY, descriptor=la.FROZEN_DESCRIPTOR_BASELINE):
                teacher.label_frame(step)
                mine.append(step["receipt"])
            frozen, _ = fixtures.run_all("ELU-P")
            self.assertEqual(json.dumps(mine, sort_keys=True), json.dumps([s["receipt"] for s in frozen], sort_keys=True))
            self.assertEqual(writer.close()["frames"], len(frozen))

    def test_stand_in_mode_reproduces_the_frozen_learned_run_and_counts_agreement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner, model, ev, writer, side = self._install("stand-in", "IDDec-Lifecycle", Path(tmp))
            scorer = model.LeanScorer(None)
            teacher = ev.EpisodeTeacher()
            mine = []
            for step in runner.run_episode(fixtures.scenario(), episode_id="ep-0001", arm="VSMT-lean",
                                           config=fixtures.CONFIGS["VSMT-lean"], policy=fixtures.POLICY,
                                           descriptor=la.FROZEN_DESCRIPTOR_BASELINE, scorer=scorer):
                teacher.label_frame(step)
                mine.append(step["receipt"])
                # the node audit scores the same sealed stage A again after the step
                again = lr._association_logits("VSMT-lean", fixtures.CONFIGS["VSMT-lean"], step["stage_a"], scorer)
                self.assertEqual(again, lr._association_logits("VSMT-lean", fixtures.CONFIGS["VSMT-lean"], step["stage_a"],
                                                               fixtures.CosineScorer()))
            frozen, _ = fixtures.run_all("VSMT-lean", scorer=fixtures.CosineScorer())
            self.assertEqual(json.dumps(mine, sort_keys=True), json.dumps([s["receipt"] for s in frozen], sort_keys=True))
            self.assertGreater(side.open_loop["judged_fragments"], 0)
            self.assertLessEqual(side.open_loop["top_is_target"], side.open_loop["judged_fragments"])
            writer.close()

    def test_a_cell_refuses_a_scorer_it_did_not_build_or_another_arm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner, model, _, writer, _ = self._install("stand-in", "IDDec-Lifecycle", Path(tmp))
            model.LeanScorer(None)
            with self.assertRaises(RuntimeError):
                next(runner.run_episode(fixtures.scenario(), episode_id="ep-0001", arm="VSMT-lean", config=fixtures.CONFIGS["VSMT-lean"],
                                        policy=fixtures.POLICY, descriptor=la.FROZEN_DESCRIPTOR_BASELINE, scorer=fixtures.CosineScorer()))
            with self.assertRaises(RuntimeError):
                next(runner.run_episode(fixtures.scenario(), episode_id="ep-0001", arm="AssocOnly", config={},
                                        policy=fixtures.POLICY, descriptor=la.FROZEN_DESCRIPTOR_BASELINE, scorer=model.LeanScorer(None)))
            writer.close()

    def test_frame_scorer_answers_only_a_repeat_of_the_last_frame_when_unbound(self) -> None:
        seen = decoder_tests.bound_frames("IDDec-Lifecycle")
        scorer = iddec.FrameScorer(fixtures.CosineScorer(), binds=False, length=dec.TRAJECTORY_LENGTH)
        with self.assertRaises(RuntimeError):
            scorer.association_and_birth_logits(seen[0]["stage_a"])
        scorer.bind(seen[0]["view"], seen[0]["memory"], seen[0]["store"])
        first = scorer.association_and_birth_logits(seen[0]["stage_a"])
        self.assertIsNone(scorer.context)
        self.assertEqual(scorer.association_and_birth_logits(seen[0]["stage_a"]), first)
        with self.assertRaises(RuntimeError):
            scorer.association_and_birth_logits(seen[1]["stage_a"])

    def test_gaps_count_frames_since_the_object_was_last_labelled(self) -> None:
        side = iddec.SideCounters(loss_statuses=LOSS, tolerance=30, birth_prefix=la.BIRTH_COLUMN_PREFIX)
        step = {"stage_a": {"seal_sha256": "x"}}

        def frame(index, keys, reobserved=None):
            targets = {f"f{n}": {"status": "labelled", "target": "e", "key": k} for n, k in enumerate(keys)}
            side.observe(step, {"frame_index": index, "targets": targets,
                                "identity_continuity": None if reobserved is None else {"reobserved": reobserved}}, None)

        frame(0, ["a", "b"])
        frame(10, ["a"])
        frame(40, ["a"], {"a": "f0"})   # 30 frames unseen: within MOTIP's tolerance
        frame(41, ["b"], {"b": "f0"})   # 41 frames unseen: beyond it
        frame(42, ["c"], {"c": "f0"})   # never labelled before
        self.assertEqual(side.gaps, {"events": 3, "within_tolerance": 1, "beyond_tolerance": 1, "not_seen_before": 1})

    def test_child_arguments_keep_the_entry_argv_whole(self) -> None:
        args = iddec.parse_args(["child", "--frozen-root", "/f", "--mode", "rollout", "--side-dir", "/s", "--miss-tolerance", "30",
                                 "--", "/f/ops/vsmt/lean_s2_04_evaluate_episode.py", "--arm", "ELU-P", "--config", "{}"])
        self.assertEqual(args.entry_argv, ["/f/ops/vsmt/lean_s2_04_evaluate_episode.py", "--arm", "ELU-P", "--config", "{}"])
        self.assertEqual(iddec.child_argv({"python": "py", "frozen_root": "/f", "mode": "decoder", "cell": "IDDec-AssocOnly",
                                           "decoder": "/d", "records": True, "side_dir": "/s", "miss_tolerance": 30,
                                           "entry_argv": ["e", "--x"]})[-3:], ["--", "e", "--x"])


class TrainingTests(unittest.TestCase):
    def test_training_selects_by_held_out_loss_resumes_and_saves_a_loadable_decoder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harvest(Path(tmp) / "records")
            episode = iddec.load_episode(Path(tmp) / "records")
            frames = [(0, r) for r, record in enumerate(episode["records"]) if (record["targets"] != -1).any()]
            split = {"train": frames, "held_out": frames[:2]}
            settings = {"epochs": 2, "learning_rate": 1e-4, "min_learning_rate": 1e-6, "weight_decay": 1e-4,
                        "gradient_clip_norm": 1.0, "batch_frames": 2, "occlusion_probability": 0.5, "switch_probability": 0.5,
                        "selection": "held_out_association"}
            width = fixtures.DIM + dec.GEOMETRY_WIDTH
            out = Path(tmp) / "decoder"
            first = iddec.train_decoder([episode], split, dec=dec, vocabulary=VOCABULARY, observation_width=width, seed=7,
                                        settings=settings, out_dir=out, device="cpu", workers=0)
            self.assertEqual([row["epoch"] for row in first["curve"]], [0, 1])
            self.assertEqual(first["chosen_epoch"], min(first["curve"], key=lambda r: (r["held_out_association"], r["epoch"]))["epoch"])
            self.assertTrue(all(np.isfinite(r["held_out_association"]) for r in first["curve"]))
            again = iddec.train_decoder([episode], split, dec=dec, vocabulary=VOCABULARY, observation_width=width, seed=7,
                                        settings=settings, out_dir=out, device="cpu", workers=0)
            self.assertEqual(again["curve"], first["curve"])
            self.assertEqual(again["decoder_sha256"], first["decoder_sha256"])
            loaded = iddec.load_decoder(out, dec)
            self.assertEqual((loaded.vocabulary, loaded.observation_width), (VOCABULARY, width))
            (out / iddec.DECODER_FILE).write_bytes(b"changed")
            with self.assertRaises(RuntimeError):
                iddec.load_decoder(out, dec)

    def test_early_stop_truncates_after_the_patience_and_keeps_the_held_out_choice(self) -> None:
        curve = [{"epoch": e, "held_out_association": v} for e, v in enumerate([0.94, 0.85, 0.85, 0.89, 0.97])]
        self.assertFalse(iddec.patience_exhausted(curve[:4], 3))
        self.assertTrue(iddec.patience_exhausted(curve, 3))  # ties go to epoch 1
        self.assertFalse(iddec.patience_exhausted(curve, None))
        with tempfile.TemporaryDirectory() as tmp:
            harvest(Path(tmp) / "records")
            episode = iddec.load_episode(Path(tmp) / "records")
            frames = [(0, r) for r, record in enumerate(episode["records"]) if (record["targets"] != -1).any()]
            split = {"train": frames, "held_out": frames[:2]}
            settings = {"epochs": 5, "early_stop_patience": 2, "learning_rate": 1e-4, "min_learning_rate": 1e-6,
                        "weight_decay": 1e-4, "gradient_clip_norm": 1.0, "batch_frames": 2, "occlusion_probability": 0.5,
                        "switch_probability": 0.5, "selection": "held_out_association"}
            losses = iter([1.0, 0.5, 0.6, 0.7, 0.9, 0.9])  # held-out per epoch, then the plain training loss
            width = fixtures.DIM + dec.GEOMETRY_WIDTH
            with mock.patch.object(iddec, "mean_loss", lambda *a, **k: next(losses)):
                result = iddec.train_decoder([episode], split, dec=dec, vocabulary=VOCABULARY, observation_width=width,
                                             seed=7, settings=settings, out_dir=Path(tmp) / "decoder", device="cpu", workers=0)
            self.assertEqual([row["epoch"] for row in result["curve"]], [0, 1, 2, 3])
            self.assertEqual((result["chosen_epoch"], result["stopped_early"]), (1, True))
            with self.assertRaises(iddec._rd().EntryRefusal):
                iddec.train_decoder([episode], split, dec=dec, vocabulary=VOCABULARY, observation_width=width, seed=7,
                                    settings={**settings, "selection": "last"}, out_dir=Path(tmp) / "other", device="cpu",
                                    workers=0)

    def test_vocabulary_holds_the_recall_union_of_the_largest_frame(self) -> None:
        self.assertEqual(iddec.vocabulary_size(16, 8), 128)
        self.assertEqual(iddec.vocabulary_size(17, 8), 256)
        self.assertEqual(iddec.vocabulary_size(1, 8), 8)

    def test_cosine_rate_runs_from_the_high_to_the_low_rate(self) -> None:
        self.assertAlmostEqual(iddec.cosine_rate(0, 10, high=1e-4, low=1e-6), 1e-4)
        self.assertAlmostEqual(iddec.cosine_rate(10, 10, high=1e-4, low=1e-6), 1e-6)
        self.assertAlmostEqual(iddec.cosine_rate(5, 10, high=1e-4, low=1e-6), (1e-4 + 1e-6) / 2)


class JobListTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mine, self.base = iddec.load_configs()
        self.roots = {"data_root": Path("/data"), "frozen_root": Path("/frozen"), "out": Path("/out")}

    @staticmethod
    def argv_value(argv, flag):
        return argv[argv.index(flag) + 1] if flag in argv else None

    def test_harvest_runs_elu_p_at_the_rollout_configuration_then_each_cell_from_round_zero(self) -> None:
        import s3_03_manifest

        values = json.loads((PROJECT_ROOT / self.mine["rollout"]["fit_values"]["instance"]).read_text(encoding="utf-8"))["values"]
        zero = iddec.harvest_jobs(self.mine, self.base, front="instance", round_index=0, cell=None, **self.roots)
        self.assertEqual(len(zero), 252)
        argv = zero[0]["entry_argv"]
        self.assertEqual(self.argv_value(argv, "--arm"), "ELU-P")
        self.assertEqual(json.loads(self.argv_value(argv, "--config")), s3_03_manifest.rollout_config(values))
        self.assertIsNone(self.argv_value(argv, "--heads"))
        self.assertEqual(self.argv_value(argv, "--manifest-split"), "train")
        life = iddec.harvest_jobs(self.mine, self.base, front="instance", round_index=1, cell="IDDec-Lifecycle", **self.roots)[0]
        self.assertEqual(self.argv_value(life["entry_argv"], "--arm"), "VSMT-lean")
        self.assertEqual(json.loads(self.argv_value(life["entry_argv"], "--config")), s3_03_manifest.round1_config("VSMT-lean"))
        self.assertEqual(Path(self.argv_value(life["entry_argv"], "--heads")),
                         Path("/out/instance/training/round0/existence/weights.json"))
        self.assertEqual(Path(life["decoder"]), Path("/out/instance/training/round0/decoder"))
        assoc = iddec.harvest_jobs(self.mine, self.base, front="instance", round_index=1, cell="IDDec-AssocOnly", **self.roots)[0]
        self.assertEqual((self.argv_value(assoc["entry_argv"], "--arm"), json.loads(self.argv_value(assoc["entry_argv"], "--config"))),
                         ("AssocOnly", {}))
        self.assertIn("s3-03-run/instance/training/round1/AssocOnly/s7/weights.json",
                      Path(self.argv_value(assoc["entry_argv"], "--heads")).as_posix())

    def test_validation_audits_use_the_selected_configurations_and_the_right_heads(self) -> None:
        jobs = iddec.audit_jobs(self.mine, self.base, front="instance", runs=["IDDec-Lifecycle", "IDDec-AssocOnly", iddec.STAND_IN],
                                episodes={"ep": 10}, t2_dest=Path("/t2"), step="run",
                                decoders={"IDDec-Lifecycle": "/d/l", "IDDec-AssocOnly": "/d/a"}, **self.roots)
        by_run = {j["arm"]: j for j in jobs}
        configs = {run: json.loads(self.argv_value(j["entry_argv"], "--configs"))[0]["config"] for run, j in by_run.items()}
        self.assertEqual(configs, {"IDDec-Lifecycle": {"tau_r": 0.8}, "IDDec-AssocOnly": {}, iddec.STAND_IN: {"tau_r": 0.8}})
        heads = {run: Path(self.argv_value(j["entry_argv"], "--heads")).as_posix() for run, j in by_run.items()}
        self.assertTrue(heads["IDDec-Lifecycle"].endswith("/out/instance/training/round1/existence/weights_grouped.json"))
        self.assertTrue(heads[iddec.STAND_IN].endswith("training/round1/VSMT-lean/s7/weights_grouped.json"))
        self.assertTrue(heads["IDDec-AssocOnly"].endswith("training/round1/AssocOnly/s7/weights.json"))
        self.assertEqual({j["mode"] for j in jobs}, {"decoder", "stand-in"})
        self.assertIn("VSMT-lean-c08-s7", by_run[iddec.STAND_IN]["reference"])
        self.assertEqual(self.argv_value(by_run["IDDec-Lifecycle"]["entry_argv"], "--manifest-split"), "validation")

    def test_round_zero_audits_take_the_shared_decoder_and_the_round_zero_existence_head(self) -> None:
        jobs = iddec.audit_jobs(self.mine, self.base, front="instance", runs=["IDDec-Lifecycle"], episodes={"ep": 10},
                                t2_dest=Path("/t2"), step=iddec.RUN_STEP[0], existence_round=0,
                                decoders={"IDDec-Lifecycle": str(iddec.decoder_dir(Path("/out"), "instance", 0, "IDDec-Lifecycle"))},
                                **self.roots)
        (job,) = jobs
        self.assertTrue(Path(self.argv_value(job["entry_argv"], "--heads")).as_posix()
                        .endswith("/out/instance/training/round0/existence/weights.json"))
        self.assertEqual(Path(job["decoder"]).as_posix(), "/out/instance/training/round0/decoder")
        self.assertIn("/instance/run_r0/IDDec-Lifecycle/ep", Path(job["out"]).as_posix())

    def test_a_named_cell_is_refused_outside_the_round_zero_run(self) -> None:
        args = iddec.parse_args(["run", "--front", "instance", "--frozen-root", "/f", "--out", "/o", "--cell", "IDDec-Lifecycle"])
        with self.assertRaises(iddec._rd().EntryRefusal):
            iddec._run_cells(args, self.mine)
        args.decoder_round = 0
        self.assertEqual(iddec._run_cells(args, self.mine), ["IDDec-Lifecycle"])


class ReadingTests(unittest.TestCase):
    @staticmethod
    def contrast(f1, idc, mrr):
        return {"node_f1": {"interval": f1}, "identity_continuity": {"interval": idc}, "missing_residual_rate": {"interval": mrr}}

    def test_model_size_statements(self) -> None:
        margins = {"node_f1": 0.02, "identity_continuity": 0.05}
        read = iddec.model_size_reading
        self.assertTrue(read(self.contrast([0.01, 0.04], [-0.1, 0.1], [-0.1, 0.1]), margins, True)["against_small_heads"])
        self.assertTrue(read(self.contrast([-0.1, 0.1], [-0.1, 0.1], [-0.2, -0.01]), margins, True)["against_small_heads"])
        comparable = read(self.contrast([-0.015, 0.019], [-0.04, 0.03], [-0.1, 0.1]), margins, True)
        self.assertEqual((comparable["against_small_heads"], comparable["comparable_within_margins"]), (False, True))
        self.assertFalse(read(self.contrast([-0.03, 0.01], [-0.04, 0.03], [-0.1, 0.1]), margins, True)["comparable_within_margins"])
        self.assertIn("not drawn", read(self.contrast([0.01, 0.04], [0, 0], [0, 0]), margins, False)["statement"])

    def test_lifecycle_benefit_needs_both_intervals_on_the_side(self) -> None:
        self.assertTrue(iddec.lifecycle_reading(self.contrast(None, [0.01, 0.2], [-0.2, -0.01]))["benefit_shown"])
        self.assertFalse(iddec.lifecycle_reading(self.contrast(None, [-0.01, 0.2], [-0.2, -0.01]))["benefit_shown"])

    def test_round_zero_reading(self) -> None:
        read = iddec.round0_reading
        self.assertEqual(read(True, [-0.015, 0.01], 0.02), "fits")
        self.assertEqual(read(True, [-0.05, -0.03], 0.02), "round 0 also fails")
        self.assertEqual(read(False, [-0.01, 0.01], 0.02), "round 0 also fails")
        self.assertEqual(read(True, [-0.03, 0.01], 0.02), "inconclusive")


if __name__ == "__main__":
    unittest.main()
