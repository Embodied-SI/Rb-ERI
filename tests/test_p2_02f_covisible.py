"""P2-02f on P2-dev: co-visible duplicate record pairs (``identity_revision.p2_02f_covisible``) on synthetic logs.

Covers the replayed record states (atoms, dormancy, deduplication folds and the logged dedup cosine), the two pair
populations, the shape of a pair, the cosine at the first repair tick and the 0.6 gate, ``reborn`` before the first
shared tick (and its impossibility after it), the fates and the summary.  CPU only, no file is read.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_02_errors as errors  # noqa: E402
from identity_revision import p2_02f_covisible as cov  # noqa: E402
from identity_revision import p2_02f_pieces as pieces  # noqa: E402

MUG = "Mug|3|4"
APPLE = "Apple|3|6"
D = ["d" + str(n) * 63 for n in range(1, 7)]


def box(top: int, left: int, bottom: int, right: int) -> np.ndarray:
    mask = np.zeros((20, 20), dtype=bool)
    mask[top:bottom, left:right] = True
    return mask


def key(tick: int, fragment: str) -> str:
    return errors.evidence_key(D[tick - 1], fragment)


def op(atom: str, entity: str, fragment: str | None = None) -> dict:
    return {"atom": atom, "entity_id": entity, "fragment_id": fragment}


def record(tick: int, operations: list[dict], *, dormancy: tuple[str, ...] = (),
           dedup: tuple[tuple[str, str, float | None], ...] = ()) -> dict:
    return {"tick": tick, "frame_digest": D[tick - 1], "operations": operations,
            "post_maintenance": {"dormancy": [{"entity_id": e, "missed_opportunity_count": 3} for e in dormancy],
                                 "dedup": [{"canonical_entity_id": c, "folded_entity_id": f, "descriptor_cosine": v}
                                           for c, f, v in dedup]}}


MUG_BIG, MUG_SMALL = [1.0, 0.0, 0.0], [0.75, 0.66, 0.0]  # cosine 0.7507
APPLE_A, APPLE_B = [0.0, 1.0, 0.0], [0.0, 0.9, 0.1]
#: fragment -> (label, mask, descriptor), per tick
FRAMES = {
    1: {"m0": (MUG, box(0, 0, 10, 10), MUG_BIG), "m1": (MUG, box(2, 2, 4, 4), MUG_SMALL),
        "a0": (APPLE, box(12, 12, 16, 16), APPLE_A)},
    2: {"m0": (MUG, box(0, 0, 10, 10), MUG_BIG), "m1": (MUG, box(2, 2, 4, 4), MUG_SMALL)},
    3: {"a0": (APPLE, box(12, 12, 16, 16), APPLE_B)},
    4: {"a0": (APPLE, box(12, 12, 16, 16), APPLE_A), "a1": (APPLE, box(0, 0, 3, 3), APPLE_B)},
    5: {"m0": (MUG, box(0, 0, 10, 10), MUG_BIG)},
}


def history(dedup_cosine: float | None = None) -> dict:
    """Tick 1: mug pieces born as e1 and e2 (nested), an apple born as e3.  Tick 2: the two mug pieces bind into e1 and
    e2, which both carry the mug; e3 is retracted.  Tick 3: another apple record e4 is born (after e3 was last seen).
    Tick 4: e3 is reactivated with one apple piece while e4 binds the other (apart).  Tick 5: e1 binds the mug, e2 goes
    dormant, and the deduplication folds e2 into e1."""

    labels = {key(t, f): row[0] for t, frame in FRAMES.items() for f, row in frame.items()}
    log = [record(1, [op("BIRTH", "e1", "m0"), op("BIRTH", "e2", "m1"), op("BIRTH", "e3", "a0")]),
           record(2, [op("BIND", "e1", "m0"), op("BIND", "e2", "m1"), op("RETRACT", "e3")]),
           record(3, [op("BIRTH", "e4", "a0"), op("NOOP", "e1"), op("NOOP", "e2")]),
           record(4, [op("REACTIVATE", "e3", "a0"), op("BIND", "e4", "a1")]),
           record(5, [op("BIND", "e1", "m0"), op("NOOP", "e2")], dormancy=("e2",),
                  dedup=(("e1", "e2", dedup_cosine),))]
    return {"transaction_log": log, "labels": labels, "totals": {MUG: 5, APPLE: 4}, "recall_births": {"3": {"a0": []}},
            "oracle_edits_by_tick": {}}


def descriptors() -> dict:
    return {key(t, f): row[2] for t, frame in FRAMES.items() for f, row in frame.items()}


def groups() -> list:
    out = []
    for tick, frame in FRAMES.items():
        ids = list(frame)
        out.extend(pieces.frame_groups(tick=tick, frame_digest=D[tick - 1], fragment_ids=ids,
                                       masks=np.stack([frame[f][1] for f in ids]), labels={f: frame[f][0] for f in ids},
                                       object_pixels={f: float(frame[f][1].sum()) for f in ids},
                                       pixel_counts={f: int(frame[f][1].sum()) for f in ids}))
    return out


def true_dedup_cosine() -> float:
    """The cosine the frozen dedup logs at tick 5: e1 holds m0 of ticks 1, 2 and 5 (the atoms precede the folds),
    e2 holds m1 of ticks 1 and 2."""

    return cov.cosine(np.mean([MUG_BIG] * 3, axis=0), np.mean([MUG_SMALL] * 2, axis=0))


def read(period: int = 1, dedup_cosine: float | None = "true") -> dict:
    value = true_dedup_cosine() if dedup_cosine == "true" else dedup_cosine
    run = history(value)
    table = pieces.pair_table(groups())
    replay = pieces.replay_run(run, groups=groups(), table=table)
    return cov.read_run(run, outcomes=replay["outcomes"], groups=groups(), descriptors=descriptors(), period=period)


def by(rows: list, population: str, records: list) -> dict:
    return next(r for r in rows if r["population"] == population and r["records"] == records)


class States(unittest.TestCase):
    def test_replayed_states_and_means(self) -> None:
        states = cov.MemoryStates(descriptors())
        run = history(true_dedup_cosine())
        for rec in run["transaction_log"][:4]:
            states.apply(rec)
        self.assertEqual({e: r["state"] for e, r in states.records.items()},
                         {"e1": "active", "e2": "active", "e3": "active", "e4": "active"})
        self.assertEqual((states.records["e3"]["last_seen_tick"], states.records["e4"]["birth_tick"]), (4, 3))
        np.testing.assert_allclose(states.mean("e3"), np.mean([APPLE_A, APPLE_A], axis=0))
        folds = states.apply(run["transaction_log"][4])
        self.assertEqual(folds, [(5, "e1", "e2")])
        self.assertEqual((sorted(states.records), states.records["e1"]["state"], states.records["e1"]["count"]),
                         (["e1", "e3", "e4"], "active", 5))
        self.assertEqual(states.checks["dedup_cosines_checked"], 1)
        self.assertTrue(cov.checks_passed(states.checks))

    def test_checks(self) -> None:
        states = cov.MemoryStates({})
        states.apply(record(1, [op("BIRTH", "e1", "m0"), op("BIRTH", "e2", "m1")]))
        self.assertEqual(states.checks["missing_descriptors"], 2)
        states = cov.MemoryStates(descriptors())
        states.apply(record(1, [op("BIRTH", "e1", "m0"), op("BIRTH", "e2", "m1")]))
        # a retracted record taken by dormancy, then bound while dormant; a dedup cosine the means do not give
        states.apply(record(2, [op("RETRACT", "e1"), op("BIND", "e2", "m1")], dormancy=("e1",)))
        states.apply(record(3, [op("BIND", "e1", "a0")], dedup=(("e2", "e1", 0.123),)))
        self.assertEqual({k: states.checks[k] for k in cov.CHECK_COUNTERS if states.checks[k]},
                         {"illegal_atoms": 1, "dormancy_not_active": 1, "dedup_cosine_mismatch": 1})
        states = cov.MemoryStates(descriptors())
        states.apply(record(1, [op("BIRTH", "e1", "m0")]))
        states.apply(record(2, [op("BIRTH", "e2", "m0"), op("RETRACT", "e1")]))
        states.apply(record(3, [op("NOOP", "e2")], dedup=(("e2", "e1", None),)))  # a retracted, earlier-born record
        self.assertEqual((states.checks["dedup_not_eligible"], states.checks["dedup_canonical_born_later"]), (1, 1))
        with self.assertRaises(cov.P2CovisibleError):
            states.apply(record(4, [op("BIND", "e9", "m0")]))


class Pairs(unittest.TestCase):
    def test_populations_shapes_and_first_ticks(self) -> None:
        rows = read()["pairs"]
        self.assertEqual([(r["population"], r["records"], r["first_tick"], r["covisible_ticks"]) for r in rows],
                         [("carrier", ["e1", "e2"], 2, 1), ("carrier", ["e3", "e4"], 4, 1),
                          ("any", ["e1", "e2"], 1, 2), ("any", ["e3", "e4"], 4, 1)])
        mug = by(rows, "any", ["e1", "e2"])
        self.assertEqual((mug["scope"], mug["type"], mug["relation"], mug["shape"], mug["size_ratio"]),
                         ("object", "Mug", "nested", "<0.05", 0.04))
        self.assertEqual(by(rows, "carrier", ["e3", "e4"])["shape"], "apart")

    def test_cosine_reborn_and_fate(self) -> None:
        result = read()
        self.assertTrue(cov.checks_passed(result["checks"]), result["checks"])
        rows = result["pairs"]
        apple = by(rows, "carrier", ["e3", "e4"])
        # e3 retracted at tick 2 (last seen 1), e4 born at tick 3: reborn at the repair tick 3, before the first tick 4
        self.assertEqual((apple["reborn_state"], apple["reborn_could_fire"], apple["first_reborn_tick"]), (True, True, 3))
        self.assertEqual((apple["cosine_tick"], apple["gate"], apple["fate"]), (4, "pass", "alive_at_end"))
        mug = by(rows, "carrier", ["e1", "e2"])
        self.assertEqual((mug["reborn_could_fire"], mug["fate"], mug["end_tick"], mug["cosine_tick"]),
                         (False, "folded_together", 5, 2))
        self.assertAlmostEqual(mug["cosine_first_repair"], 0.75 / np.hypot(0.75, 0.66), places=6)
        self.assertEqual(mug["cosine_bin"], "0.6-0.8")

    def test_period_moves_the_repair_ticks(self) -> None:
        rows = read(period=2)["pairs"]
        apple = by(rows, "carrier", ["e3", "e4"])
        # repair ticks 2 and 4: at 2 e4 does not exist yet, at 4 both were seen: reborn never fires
        self.assertEqual((apple["reborn_could_fire"], apple["cosine_tick"]), (False, 4))
        self.assertEqual(by(rows, "any", ["e1", "e2"])["cosine_tick"], 2)

    def test_dedup_cosine_mismatch_fails_the_check(self) -> None:
        result = read(dedup_cosine=0.5)
        self.assertEqual(result["checks"]["dedup_cosine_mismatch"], 1)
        self.assertFalse(cov.checks_passed(result["checks"]))
        self.assertTrue(cov.checks_passed(read(dedup_cosine=None)["checks"]))

    def test_refuses_oracle_edits(self) -> None:
        run = {**history(), "oracle_edits_by_tick": {"2": [{"kind": "merge"}]}}
        with self.assertRaisesRegex(cov.P2CovisibleError, "oracle_edits"):
            cov.read_run(run, outcomes=[], groups=[], descriptors={}, period=1)

    def test_summary(self) -> None:
        summary = cov.summarise(read())
        self.assertEqual(summary["pairs"], {"any:object": 2, "carrier:object": 2})
        self.assertEqual(summary["pairs_by_fate_gate"], {"any:object:alive_at_end:pass": 1,
                                                         "any:object:folded_together:pass": 1,
                                                         "carrier:object:alive_at_end:pass": 1,
                                                         "carrier:object:folded_together:pass": 1})
        self.assertEqual(summary["reborn_could_fire"], {"any:object:False": 1, "any:object:True": 1,
                                                        "carrier:object:False": 1, "carrier:object:True": 1})
        self.assertEqual(summary["covisible_ticks"], {"any:object": 3, "carrier:object": 2})
        self.assertEqual(summary["pairs_by_type"], {"any:object:Apple": 1, "any:object:Mug": 1,
                                                    "carrier:object:Apple": 1, "carrier:object:Mug": 1})


if __name__ == "__main__":
    unittest.main()
