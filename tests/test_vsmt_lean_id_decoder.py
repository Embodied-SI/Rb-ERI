"""D-224-REV part F tests for the ID decoder after MOTIP (``vsmt.lean_id_decoder``).

Pinned here: the registered sizes give about 18 M parameters; the yaw frame and the gap buckets; check C-F1 in
plumbing form (with a stand-in that answers with the frozen stand-in logits, both cells reproduce the frozen
runner's receipts and memory byte for byte on the hand-built episode); the store holds exactly the observations
the memory's last evidence items name; the decoder scores exactly the sealed rows and its per-fragment choices
form one distribution; a frame scored alone or padded into a batch gives the same logits; the loss reaches every
parameter group and refuses targets outside the sealed rows; the augmentations keep each entity's latest token.
Torch on CPU, hand-built frames only.
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT / "src", PROJECT_ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from vsmt import lean_assignment as la  # noqa: E402
from vsmt import lean_id_decoder as dec  # noqa: E402
import test_vsmt_lean_runner as fixtures  # noqa: E402

VOCABULARY = 8


class StandIn:
    """Check C-F1: the IDDec path with the frozen stand-in logits; records what each frame was bound with."""

    def __init__(self, inner, *, length: int = dec.TRAJECTORY_LENGTH) -> None:
        self.inner, self.length, self.context, self.seen = inner, length, None, []

    def bind(self, view, memory, store) -> None:
        self.context = {"view": view, "memory": memory, "store": store}

    def association_and_birth_logits(self, stage_a):
        self.seen.append({**self.context, "stage_a": stage_a})
        self.context = None
        return self.inner.association_and_birth_logits(stage_a)

    def existence_logits(self, rows, order):
        return self.inner.existence_logits(rows, order)


def run_cell(cell: str, scorer, frames=None):
    return list(dec.run_episode(frames or fixtures.scenario(), episode_id="ep-0001", cell=cell,
                                config=fixtures.CONFIGS[dec.CELLS[cell]], policy=fixtures.POLICY,
                                descriptor=la.FROZEN_DESCRIPTOR_BASELINE, scorer=scorer))


def bound_frames(cell: str = "IDDec-Lifecycle"):
    stand_in = StandIn(fixtures.CosineScorer())
    run_cell(cell, stand_in)
    return stand_in.seen


class SizeAndGeometryTests(unittest.TestCase):
    def test_registered_sizes_give_about_eighteen_million_parameters(self) -> None:
        decoder = dec.make_decoder(observation_width=la.REID_OUTPUT_DIMENSION + dec.GEOMETRY_WIDTH, vocabulary=64, seed=7)
        count = dec.parameter_count(decoder)
        self.assertGreater(count, 17_000_000)
        self.assertLess(count, 20_000_000)
        self.assertEqual((dec.LAYERS, dec.HEADS, dec.MODEL_DIM, dec.FFN_DIM), (6, 16, 512, 1024))
        self.assertEqual(sum(layer.self_attention is not None for layer in decoder.layers), dec.LAYERS - 1)

    def test_yaw_frame_turns_with_the_heading_and_ignores_pitch(self) -> None:
        point = np.asarray([[1.0, 0.5, 2.0]])
        np.testing.assert_allclose(dec.yaw_frame(point, [0, 0, 0], [0, 0, 1]), [[1.0, 0.5, 2.0]])
        np.testing.assert_allclose(dec.yaw_frame(point, [0, 0, 0], [0, -0.6, 0.8]), [[1.0, 0.5, 2.0]])
        np.testing.assert_allclose(dec.yaw_frame(point, [1, 0, 0], [1, 0, 0]), [[-2.0, 0.5, 0.0]], atol=1e-12)
        with self.assertRaises(dec.IDDecoderError):
            dec.yaw_frame(point, [0, 0, 0], [0, 1, 0])

    def test_gap_buckets_are_log2_and_capped(self) -> None:
        self.assertEqual([dec.gap_bucket(g) for g in (1, 2, 3, 4, 7, 8, 10**9)], [0, 1, 1, 2, 2, 3, dec.GAP_BUCKETS - 1])
        with self.assertRaises(dec.IDDecoderError):
            dec.gap_bucket(0)


class PlumbingTests(unittest.TestCase):
    def test_check_c_f1_both_cells_reproduce_the_frozen_runner(self) -> None:
        for cell, arm in dec.CELLS.items():
            frozen, _ = fixtures.run_all(arm, scorer=fixtures.CosineScorer())
            ours = run_cell(cell, StandIn(fixtures.CosineScorer()))
            self.assertEqual(len(frozen), len(ours))
            for a, b in zip(frozen, ours):
                self.assertEqual(json.dumps(a["receipt"], sort_keys=True), json.dumps(b["receipt"], sort_keys=True))
                self.assertEqual(a["state"]["memory"]["memory_digest"], b["state"]["runner"]["memory"]["memory_digest"])

    def test_the_lifecycle_path_retracts_and_reactivates_and_assoc_only_never_retracts(self) -> None:
        atoms = lambda steps, atom: sum(s["receipt"]["program"]["atom_counts"][atom] for s in steps)  # noqa: E731
        lifecycle = run_cell("IDDec-Lifecycle", StandIn(fixtures.CosineScorer()))
        assoc_only = run_cell("IDDec-AssocOnly", StandIn(fixtures.CosineScorer()))
        self.assertGreater(atoms(lifecycle, "RETRACT"), 0)
        self.assertGreater(atoms(lifecycle, "REACTIVATE"), 0)
        self.assertEqual(atoms(assoc_only, "RETRACT") + atoms(assoc_only, "REACTIVATE"), 0)

    def test_the_store_holds_exactly_what_the_last_evidence_names(self) -> None:
        for length in (1, 2, dec.TRAJECTORY_LENGTH):
            steps = run_cell("IDDec-Lifecycle", StandIn(fixtures.CosineScorer(), length=length))
            for step in steps:
                memory = step["state"]["runner"]["memory"]
                named = {k for e in memory["entities"] for k in dec.trajectory_keys(e, length=length)}
                self.assertEqual(set(step["state"]["store"]), named)
        with self.assertRaises(dec.IDDecoderError):
            dec.prune_store({}, steps[-1]["state"]["runner"]["memory"])

    def test_an_unbound_scorer_is_refused(self) -> None:
        decoder = dec.make_decoder(observation_width=fixtures.DIM + dec.GEOMETRY_WIDTH, vocabulary=VOCABULARY, seed=7)
        with self.assertRaises(dec.IDDecoderError):
            dec.IDDecScorer(decoder).association_and_birth_logits(bound_frames()[0]["stage_a"])


class DecoderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.decoder = dec.make_decoder(observation_width=fixtures.DIM + dec.GEOMETRY_WIDTH, vocabulary=VOCABULARY, seed=7)
        self.frames = bound_frames()

    def inputs(self, index: int, labels=None):
        f = self.frames[index]
        return dec.frame_inputs(f["view"], f["memory"], f["stage_a"], f["store"], vocabulary=VOCABULARY, labels=labels)

    def test_frame_inputs_follow_the_sealed_rows(self) -> None:
        for index, f in enumerate(self.frames):
            x = self.inputs(index)
            self.assertEqual(x["rows"], list(f["stage_a"]["rows"]))
            pairs = {(x["rows"][i], x["entities"][j]) for i, j in zip(*np.nonzero(x["allowed"]))}
            self.assertEqual(pairs, {(r["fragment_id"], r["entity_id"]) for r in f["stage_a"]["association_rows"]})
            self.assertTrue(set(x["token_entity"].tolist()) <= set(range(len(x["entities"]))))
            if x["entities"]:
                self.assertEqual(int(x["token_latest"].sum()), len(x["entities"]))

    def test_both_cells_run_end_to_end_and_each_fragment_gets_one_distribution(self) -> None:
        for cell in dec.CELLS:
            scorer = dec.IDDecScorer(self.decoder, existence=fixtures.CosineScorer())
            steps = run_cell(cell, scorer)
            self.assertEqual(len(steps), 5)
            last = steps[-1]["stage_a"]
            scorer.bind(steps[-1]["view"], steps[-2]["state"]["runner"]["memory"], steps[-2]["state"]["store"])
            out = scorer.association_and_birth_logits(last)
            for fragment_id in last["rows"]:
                total = math.exp(out["birth_logits"][fragment_id]) + sum(
                    math.exp(v) for k, v in out["association_logits"].items() if k.split("|")[0] == fragment_id)
                self.assertAlmostEqual(total, 1.0, places=5)

    def test_padding_into_a_batch_changes_no_logit(self) -> None:
        import torch

        small, large = self.inputs(1), self.inputs(4)
        with torch.no_grad():
            alone = self.decoder(dec.collate([small]))[0, :len(small["rows"])]
            batched = self.decoder(dec.collate([small, large]))[0, :len(small["rows"])]
        torch.testing.assert_close(alone, batched, rtol=1e-5, atol=1e-5)

    def test_the_loss_reaches_every_parameter_group_and_refuses_foreign_targets(self) -> None:
        count = len(self.inputs(4)["entities"])
        self.assertGreater(count, 0)
        x = self.inputs(4, labels=np.random.default_rng(1).permutation(VOCABULARY)[:count].tolist())
        targets = [x["entities"][int(np.flatnonzero(x["allowed"][i])[0])] for i in range(len(x["rows"]))]
        loss = dec.frame_loss(self.decoder, [x], [targets])
        loss.backward()
        for name in ("embed.1.weight", "state_words.weight", "id_words.weight", "null_key", "classifier.weight",
                     "layers.0.cross_attention.in_proj_weight", "layers.5.self_attention.in_proj_weight", "layers.3.gap_bias"):
            grad = dict(self.decoder.named_parameters())[name].grad
            self.assertIsNotNone(grad, name)
            self.assertGreater(float(grad.abs().sum()), 0.0, name)
        with self.assertRaises(dec.IDDecoderError):
            dec.frame_loss(self.decoder, [x], [["entity:not-recalled"] * len(x["rows"])])
        with self.assertRaises(dec.IDDecoderError):
            dec.frame_loss(self.decoder, [x], [[la.BIRTH_COLUMN_PREFIX + "region:other"] * len(x["rows"])])

    def test_augmentation_keeps_each_latest_token_and_switches_only_between_entities(self) -> None:
        x = self.inputs(4)
        rng = np.random.default_rng(0)
        dropped = dec.augment(x, rng, occlusion=1.0, switch=0.0)
        np.testing.assert_array_equal(dropped["token_keep"], x["token_latest"])
        kept = dec.augment(x, rng, occlusion=0.0, switch=0.0)
        self.assertTrue(kept["token_keep"].all())
        np.testing.assert_array_equal(kept["token_label_entity"], x["token_entity"])
        switched = dec.augment(x, rng, occlusion=0.0, switch=1.0)
        moved = switched["token_label_entity"] != x["token_entity"]
        for tick in np.unique(x["token_tick"]):
            at = x["token_tick"] == tick
            self.assertEqual(int(moved[at].sum()), 2 if len(np.unique(x["token_entity"][at])) >= 2 else 0)


if __name__ == "__main__":
    unittest.main()
