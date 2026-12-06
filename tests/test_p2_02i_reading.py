"""P2-02i memory-level reading (DECISIONS P2-03b-P item 13): the hook, event rows, the decisions.  CPU only."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "tests"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

from identity_revision import p2_02h_gallery as gallery  # noqa: E402
from identity_revision import p2_02i_reading as reading  # noqa: E402
from identity_revision import p2_03b_candidates as cands  # noqa: E402
from test_p2_03b_candidates import BOWL, MUG, X, Run, frag  # noqa: E402


def observer(run: Run, cp: dict | None = None, relations: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(labels=run.labels, fragments=run.fragments, cp=cands.CpTable(cp), relations=relations or {},
                           closed=set())


def hc_memory() -> tuple[Run, str, str, str]:
    """A Mug retracted at tick 2, a Bowl retracted at tick 4, a young Mug record born at tick 30."""

    run = Run()
    (a,) = run.commit("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG)])
    run.commit("f2", [("RETRACT", a)])
    (b,) = run.commit("f3", [("BIRTH", frag("fragment:0003", [0.6, 0.8, 0.0], 3.0), BOWL)])
    run.commit("f4", [("RETRACT", b)])
    for n in range(5, 30):
        run.commit(f"f{n}", [])
    (y,) = run.commit("f30", [("BIRTH", frag("fragment:0030", [0.8, 0.6, 0.0], 5.0), MUG)])
    return run, a, b, y


class Hook(unittest.TestCase):
    def test_top_partner_per_cell_and_event_row(self) -> None:
        run, a, b, y = hc_memory()
        key = run.key("f30", "fragment:0030")
        hook = reading.Reading()
        hook.repair_tick(observer(run, cp={key: [0.99, 0.141, 0.0]}), memory=run.memory, tick=30, rows=[])
        tops = hook.ticks[0]["young"][y]["top"]
        self.assertEqual(set(hook.ticks[0]["young"]), {y})
        self.assertEqual(tops["FP-R0"]["partner"], b)  # FP: Bowl 0.96 above Mug 0.8
        self.assertEqual(tops["FP-R0"]["majority"], BOWL)
        self.assertEqual(tops["CP-R1"]["partner"], a)  # CP: Mug 0.99
        rows = reading.event_rows([{"object": MUG, "tick": 30, "reappearance_key": key}], hook.ticks, episode_id="ep")
        row = rows[0]
        self.assertEqual(row["status"], "young_holder")
        self.assertEqual(row["cells"]["FP-R0"]["x"][10], reading.NO_SCORE)
        self.assertAlmostEqual(row["cells"]["FP-R0"]["max"]["other_type"][10], 0.96)
        self.assertAlmostEqual(row["cells"]["CP-R1"]["x"][10], 0.99, places=2)
        self.assertIsNone(row["cells"]["CP-R1"]["max"]["other_type"][10])
        fp = gallery.flags(row, "FP-R0", 0.6)
        cp = gallery.flags(row, "CP-R1", 0.6)
        self.assertEqual((fp["recall"], fp["fa_cross"]), (False, True))
        self.assertEqual((cp["recall"], cp["fa_cross"]), (True, False))

    def test_window_and_holder_status(self) -> None:
        run, _, _, _ = hc_memory()
        key = run.key("f30", "fragment:0030")
        hook = reading.Reading()
        hook.repair_tick(observer(run), memory=run.memory, tick=30, rows=[])
        late = reading.event_rows([{"object": MUG, "tick": 10, "reappearance_key": key}], hook.ticks, episode_id="ep")
        self.assertEqual(late[0]["status"], "no_repair_tick")  # tick 30 is outside [10, 20]
        other = reading.event_rows([{"object": MUG, "tick": 25, "reappearance_key": run.key("f1", "fragment:0001")}],
                                   hook.ticks, episode_id="ep")
        self.assertEqual(other[0]["status"], "no_young_holder")
        self.assertEqual(other[0]["cells"]["CP-R1"]["x"][10], reading.NO_SCORE)

    def test_hook_reads_no_label_to_choose(self) -> None:
        run, _, b, y = hc_memory()
        plain = reading.Reading()
        plain.repair_tick(observer(run), memory=run.memory, tick=30, rows=[])
        blind = Run()
        blind.memory, blind.fragments = run.memory, run.fragments
        blind.labels = {k: None for k in run.labels}
        hidden = reading.Reading()
        hidden.repair_tick(observer(blind), memory=run.memory, tick=30, rows=[])
        for cell in gallery.CELLS:
            self.assertEqual(plain.ticks[0]["young"][y]["top"][cell]["partner"],
                             hidden.ticks[0]["young"][y]["top"][cell]["partner"])
        self.assertIsNone(hidden.ticks[0]["young"][y]["top"]["FP-R0"]["majority"])


class Pairs(unittest.TestCase):
    def test_frame_pairs_by_relation_and_label(self) -> None:
        labels = {"d|a": MUG, "d|b": MUG, "d|c": BOWL, "d|e": None}
        hook = reading.Reading()
        hook.frame(SimpleNamespace(labels=labels), tick=1, frame_digest="d", fragment_ids=["a", "b", "c", "e"],
                   relations={("d", "a", "b"): "nested", ("d", "a", "c"): "touching"})
        pairs = hook.frame_pairs
        self.assertEqual(pairs["nested"]["same_instance"], 1)
        self.assertEqual(pairs["touching"]["different_instances"], 1)
        self.assertEqual(pairs["apart"], {"same_instance": 0, "different_instances": 1, "ambiguous": 3})

    def test_record_pairs_are_counted_once(self) -> None:
        run = Run()
        (e,) = run.commit("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG)])
        run.commit("f1b", [("BIND", frag("fragment:0002", X, 0.0), BOWL, e)])
        # two views of one record in one frame: a second fragment of frame f1b's digest bound to e
        key_a, key_b = run.key("f1b", "fragment:0002"), run.key("f1b", "fragment:0009")
        run.fragments[key_b] = {"tick": 2, "fragment": frag("fragment:0009", X, 0.0)}
        run.labels[key_b] = BOWL
        memory = {**run.memory, "entities": [
            {**entity, "evidence": [*entity["evidence"], {**entity["evidence"][-1], "fragment_id": "fragment:0009"}]}
            for entity in run.memory["entities"]]}
        hook = reading.Reading()
        for tick in (10, 20):
            hook.repair_tick(observer(run), memory=memory, tick=tick, rows=[])
        self.assertEqual(hook.record_pairs["apart"]["same_instance"], 1)
        self.assertEqual(sum(sum(row.values()) for row in hook.record_pairs.values()), 1)
        self.assertIn(key_a, {k for t in hook.ticks for block in t["young"].values() for k in block["keys"]})

    def test_s1_decision(self) -> None:
        table = reading.merge_pairs([{"nested": {"same_instance": 6, "different_instances": 1, "ambiguous": 0},
                                      "apart": {"same_instance": 4, "different_instances": 9, "ambiguous": 2}}])
        decision = reading.s1_decision(table)
        self.assertEqual((decision["excluded_same_share"], decision["kept_different_share"]), (0.6, 0.9))
        self.assertEqual(decision["s1_mode"], "apart_only")
        table["apart"]["same_instance"] = 7
        self.assertEqual(reading.s1_decision(table)["s1_mode"], "off")


class Decision(unittest.TestCase):
    @staticmethod
    def rule(gains: dict) -> dict:
        return {"carried": list(gains), "tau_star": {cell: 0.7 for cell in gains},
                "cells": {cell: {"recall_gain": {"point": gain}} for cell, gain in gains.items()}}

    def test_instance_needs_cp_r1_with_the_largest_gain(self) -> None:
        self.assertEqual(reading.hc_decision(self.rule({"CP-R1": 0.2, "FP-R2": 0.1}), front_end="instance")["decision"],
                         "proceed")
        self.assertEqual(reading.hc_decision(self.rule({"CP-R1": 0.2, "CP-R2": 0.3}), front_end="instance")["decision"],
                         "ruling")
        self.assertEqual(reading.hc_decision(self.rule({"FP-R1": 0.2}), front_end="instance")["decision"], "ruling")

    def test_sam2_takes_the_largest_gain_with_rule_order_ties(self) -> None:
        chosen = reading.hc_decision(self.rule({"CP-R2": 0.2, "FP-R1": 0.2, "CP-R0": 0.1}), front_end="sam2")
        self.assertEqual((chosen["cell"], chosen["tau_star"]), ("FP-R1", 0.7))
        self.assertEqual(reading.hc_decision(self.rule({}), front_end="sam2")["decision"], "no_hc_arm")

    def test_reading_runs_the_p2_02h_rule(self) -> None:
        rows = []
        for house in range(6):
            for n in range(4):
                cells = {}
                for cell in gallery.CELLS:
                    good = cell.startswith("CP") and n < 3
                    cells[cell] = {"x": [0.8 if good else reading.NO_SCORE] * 11,
                                   "max": {name: [None] * 11 for name in gallery.CLASSES}, "unlabelled": None}
                rows.append({"episode_id": f"h{house}", "object": f"Mug|{n}", "tick": 10 * n, "status": "young_holder",
                             "cells": cells})
        out = reading.hc_reading(rows, iterations=200)
        self.assertEqual(out["events"], 24)
        self.assertIn("CP-R1", out["rule"]["carried"])
        # the three CP cells carry equal gains: none is larger than CP-R1's, so the instance HC arms proceed
        self.assertEqual(reading.hc_decision(out["rule"], front_end="instance")["decision"], "proceed")


class Protocol(unittest.TestCase):
    def test_protocol_states_the_constants(self) -> None:
        import json

        protocol = json.loads((PROJECT_ROOT / "configs" / "p2" / "p2_03b_protocol.json").read_text(encoding="utf-8"))
        reading.validate_protocol(protocol)


if __name__ == "__main__":
    unittest.main()
