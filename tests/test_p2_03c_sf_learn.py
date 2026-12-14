"""SF-L, offline learnability of same-frame MERGE on SAM 2.1: the rules (``identity_revision.p2_03c_sf_learn``) and
the entry (``ops/p2/p2_03c_sf_learn.py``) on hand-made tables in a temporary directory.

No trial job, cache or side file is read; the ``table`` step's replay is not exercised here (it needs the stored
jobs; its count check against the trial runs on the host).  CPU only.
"""
from __future__ import annotations

import gzip
import io
import json
import sys
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2", PROJECT_ROOT / "tests"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_03c_s3_same_frame as same_frame  # noqa: E402
import p2_03c_sf_learn as entry  # noqa: E402
from identity_revision import p2_03c_sf_learn as rules  # noqa: E402


class InlinePool:
    """``ProcessPoolExecutor`` run in this process (the entry's units are plain functions)."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def map(self, function, items, **kwargs):
        return [function(item) for item in items]

    def submit(self, function, *args):
        future = Future()
        try:
            future.set_result(function(*args))
        except Exception as exc:  # noqa: BLE001
            future.set_exception(exc)
        return future


class ColumnsTest(unittest.TestCase):
    def test_columns_restate_the_same_frame_reading(self):
        self.assertEqual(rules.SAME_FRAME_COLUMNS, same_frame.COLUMNS)
        self.assertEqual(rules.SAME_FRAME_LOGGED, same_frame.LOGGED)
        self.assertEqual(len(rules.ROW_COLUMNS), 22)
        self.assertNotIn("sym_never_together", rules.ROW_COLUMNS)
        self.assertEqual(len(rules.PAIR_COLUMNS), 16)

    def test_head_fields_are_distinct_and_prefixed(self):
        fields = rules.head_fields("sf")
        self.assertEqual(len(fields), 38)
        self.assertEqual(len(set(fields)), 38)
        self.assertIn("centroid_distance_m", fields)
        self.assertIn("pair:centroid_distance_m", fields)
        self.assertEqual(rules.head_fields("stored"), rules.ROW_COLUMNS)
        self.assertTrue(all(name.startswith("pair:") for name in rules.head_fields("probe")))

    def test_pair_values(self):
        same = list(range(1, 15))
        self.assertEqual(rules.pair_values(same, common=True, record_level=()), [float(v) for v in same] + [0.0, 0.0])
        alone = rules.pair_values(None, common=False, record_level=(0.7, 3, 9))
        self.assertEqual(alone[-2:], [1.0, 0.0])
        self.assertEqual(alone[rules.SAME_FRAME_COLUMNS.index("mean_cosine")], 0.7)
        self.assertEqual(alone[rules.SAME_FRAME_COLUMNS.index("fragments_larger")], 9.0)
        self.assertEqual(alone[rules.SAME_FRAME_COLUMNS.index("common_frames")], 0.0)
        self.assertEqual(rules.pair_values(None, common=False, record_level=None), [0.0] * 14 + [0.0, 1.0])

    def test_symptoms(self):
        self.assertEqual(rules.SYMPTOM_CODES[rules.symptom_code(["together"])], "together")
        self.assertEqual(rules.SYMPTOM_CODES[rules.symptom_code(["reborn"])], "registered")
        self.assertEqual(rules.SYMPTOM_CODES[rules.symptom_code(["together", "never_together"])], "both")
        with self.assertRaises(rules.P2SameFrameLearnError):
            rules.symptom_code([])
        self.assertTrue(rules.offered_near(["together"], 1.0))
        self.assertFalse(rules.offered_near(["together"], 1.01))
        self.assertTrue(rules.offered_near(["reborn"], 5.0))


class JsonListTest(unittest.TestCase):
    VALUE = [{"tick": 10, "candidates": [{"id": "a,b]", "x": [1, 2, {"y": "}"}]}]}, {"tick": 20, "candidates": []},
             [1, "[", 2.5e-3], {"tick": 30, "s": "é\\\"q"}]

    def test_small_chunks_give_the_list(self):
        for text in (json.dumps(self.VALUE), json.dumps(self.VALUE, indent=2)):
            for chunk in (1, 3, 7, 64, 1 << 20):
                self.assertEqual(list(rules.iter_json_list(io.StringIO(text), chunk=chunk)), self.VALUE)

    def test_gzip_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json.gz"
            with gzip.open(path, "wb") as handle:
                handle.write(json.dumps(self.VALUE).encode("utf-8"))
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                self.assertEqual(list(rules.iter_json_list(handle, chunk=5)), self.VALUE)

    def test_refusals(self):
        self.assertEqual(list(rules.iter_json_list(io.StringIO(" [ ] "))), [])
        for text, code in (('[{"a": 1}', "json_list_truncated"), ('[{"a": 1', "json_list_truncated"),
                           ('{"a": 1}', "json_not_a_list"), ("[1, 2]", "json_list_element_not_an_object"),
                           ('[{"a": 1}] {"b": 2}', "json_text_after_the_list"), ("", "json_list_truncated")):
            with self.assertRaises(rules.P2SameFrameLearnError) as caught:
                list(rules.iter_json_list(io.StringIO(text), chunk=2))
            self.assertEqual(str(caught.exception), code, text)


class RulesTest(unittest.TestCase):
    def test_halves(self):
        episodes = [f"e{n}" for n in range(8)]
        split = rules.halves(episodes)
        self.assertEqual(split["0"], {"held": ["e0", "e2", "e4", "e6"], "fit": ["e1", "e5"], "select": ["e3", "e7"]})
        self.assertEqual(split["1"], {"held": ["e1", "e3", "e5", "e7"], "fit": ["e0", "e4"], "select": ["e2", "e6"]})
        with self.assertRaises(rules.P2SameFrameLearnError):
            rules.halves(["b", "a"])

    def test_lowest_threshold(self):
        self.assertEqual(rules.lowest_threshold(np.array([0.9, 0.8, 0.7, 0.6]), np.array([True, False, True, False])), 0.6)
        self.assertEqual(rules.lowest_threshold(np.array([0.9, 0.8, 0.7, 0.6]), np.array([True, False, False, False])), 0.8)
        self.assertIsNone(rules.lowest_threshold(np.array([0.9, 0.8]), np.array([False, True]), 0.6))
        # ties: a threshold takes every row of its score
        self.assertEqual(rules.lowest_threshold(np.array([0.9, 0.5, 0.5, 0.5]), np.array([True, False, False, False])), 0.9)
        self.assertEqual(rules.lowest_threshold(np.array([0.9, 0.5, 0.5, 0.5]), np.array([True, False, False, True])), 0.5)
        self.assertIsNone(rules.lowest_threshold(np.array([]), np.array([], dtype=bool)))

    def test_reach_counts_distinct_positive_pairs_at_positive_rows(self):
        y = np.array([True, True, False, True, False])
        pair = np.array([1, 1, 2, 3, 3])
        accepted = np.array([True, False, True, False, True])
        out = rules.reach(accepted, y, pair)
        self.assertEqual((out["pairs"], out["accepted_pairs"]), (2, 1))  # pair 3 is accepted only at a negative row
        self.assertEqual(out["reach"], 0.5)

    def test_line(self):
        self.assertEqual(rules.line(0.5, 0.30), "learnable")
        self.assertEqual(rules.line(0.4999, 0.9), "not learnable")
        self.assertEqual(rules.line(0.9, 0.2999), "not learnable")
        self.assertEqual(rules.line(None, 0.5), "not learnable")

    def test_auc_equals_the_same_frame_reading(self):
        rng = np.random.default_rng(3)
        scores = np.round(rng.random(500), 2)
        y = rng.random(500) < 0.2
        self.assertAlmostEqual(rules.auc(scores, y), same_frame.auc(scores, y), places=12)
        self.assertIsNone(rules.auc(scores, np.zeros(500, dtype=bool)))
        self.assertEqual(rules.average_precision(np.array([0.9, 0.1]), np.array([True, False])), 1.0)

    def test_curve(self):
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
        y = np.array([True, True, False, True, False])
        pair = np.array([1, 1, 2, 3, 4])
        out = rules.curve(scores, y, pair, points=10)
        self.assertEqual(out["pairs"], 2)
        reaches = [p["reach"] for p in out["points"]]
        self.assertEqual(reaches, sorted(reaches))
        self.assertEqual(out["held_out_chosen_at_precision"]["reach"], 1.0)
        self.assertAlmostEqual(out["held_out_chosen_at_precision"]["precision"], 0.6)  # the lowest passing threshold

    def test_tables_check(self):
        house = {"episode_id": "e", "rows": rules.TRIAL_ROWS, "positives": rules.TRIAL_POSITIVES,
                 "trial_rows": rules.TRIAL_ROWS, "trial_positives": rules.TRIAL_POSITIVES}
        self.assertFalse(rules.tables_check([house])["passed"])  # one house, not 58
        with mock.patch.object(rules, "HOUSES", 1):
            self.assertTrue(rules.tables_check([house])["passed"])
            self.assertFalse(rules.tables_check([{**house, "positives": house["positives"] - 1}])["passed"])

    def test_evaluate_uses_each_halfs_threshold(self):
        scores = np.array([0.9, 0.2, 0.6, 0.6])
        data = {"y": np.array([True, False, True, False]), "pair": np.array([1, 2, 3, 4]), "scope": np.array([5, 0, -1, 5]),
                "symptom": np.array([0, 1, 0, 2]), "near": np.array([True, True, False, False]),
                "many": np.array([False, False, True, False]), "house": np.array([0, 0, 1, 1])}
        out = rules.evaluate(scores, {"0": 0.5, "1": 0.7}, data, np.array([0, 0, 1, 1]), ["e0", "e1"])
        point = out["operating_point"]
        self.assertEqual((point["accepted"], point["positive"], point["precision"]), (1, 1, 1.0))
        self.assertEqual((point["pairs"], point["accepted_pairs"]), (2, 1))
        self.assertEqual(out["line"], "learnable")
        self.assertEqual(out["per_house"]["e1"]["accepted"], 0)
        self.assertEqual(out["survivor_with_many_merges"]["pairs_with"]["accepted_pairs"], 0)
        self.assertIsNone(rules.outcome({"passed": False}, out))
        self.assertEqual(rules.outcome({"passed": True}, out), "learnable")


class PairColumnsTest(unittest.TestCase):
    def test_cache_follows_the_keys(self):
        calls = []

        class House:
            def features(self, a, b, snapshot):
                calls.append((a, b))
                return list(range(14))

        class Snapshot:
            def __init__(self, keys):
                self.keys = keys

            def frames(self, rid):
                return {key.split("|")[0]: [0] for key in self.keys[rid]}

            def mean(self, rid):
                return np.array([1.0, 0.0])

        columns = entry.PairColumns(House())
        first = Snapshot({"a": ["f1|1"], "b": ["f1|2"]})
        self.assertEqual(columns("b", "a", first, {})[-2:].tolist(), [0.0, 0.0])
        columns("a", "b", Snapshot({"a": ["f1|1"], "b": ["f1|2"]}), {})
        self.assertEqual(calls, [("a", "b")])  # the second tick hits the cache
        columns("a", "b", Snapshot({"a": ["f1|1", "f2|1"], "b": ["f1|2"]}), {})
        self.assertEqual(len(calls), 2)  # a's keys changed
        apart = columns("a", "c", Snapshot({"a": ["f1|1"], "c": ["f3|1"]}), {})
        self.assertEqual(apart[-2:].tolist(), [1.0, 0.0])
        missing = columns("a", "z", Snapshot({"a": ["f1|1"]}), {})
        self.assertEqual(missing[-2:].tolist(), [0.0, 1.0])
        self.assertEqual(columns.counts["unavailable"], 1)


class FakeRecord:
    def __init__(self) -> None:
        self.keys: set[str] = set()


class FakeLedger:
    """One log record per tick; records own the keys it binds; a MERGE moves the sources' keys to the canonical."""

    def __init__(self, labels) -> None:
        self.records: dict[str, FakeRecord] = {}
        self.closed: list[int] = []

    def apply_log_record(self, record, recall=None) -> None:
        for entity, keys in record["binds"].items():
            self.records.setdefault(entity, FakeRecord()).keys.update(keys)

    def apply_merge(self, tick, canonical, sources) -> None:
        for source in sources:
            self.records[canonical].keys |= self.records.pop(source).keys

    def apply_split(self, tick, closed, successors) -> None:
        raise AssertionError("no split in the fixture")

    def close_tick(self, tick) -> None:
        self.closed.append(tick)


class FakeSnapshot:
    def __init__(self, tick, ledger, pieces, house) -> None:
        self.tick, self.keys = tick, {rid: sorted(r.keys) for rid, r in ledger.records.items()}

    def frames(self, rid):
        return {key.split("|")[0]: [0] for key in self.keys[rid]}

    def mean(self, rid):
        return np.array([1.0, 0.0])

    def scope(self, rid):
        return "x"


class FakeHouse:
    def features(self, a, b, snapshot):
        return [float(snapshot.tick)] + [0.0] * 13


def merge_row(tick: int, older: str, younger: str, symptoms: list[str], distance: float = 0.5) -> dict:
    features = {name: 1.0 for name in rules.ROW_COLUMNS}
    features.update({"sym_never_together": 0.0, "sym_reborn": 0.0, "centroid_distance_m": distance})
    return {"candidate_id": f"{tick}|merge|{older}|{younger}", "type": "merge", "records": [older, younger],
            "symptoms": symptoms, "features": features}


class HouseTableTest(unittest.TestCase):
    """``house_table`` on a hand-made job: ticks 10 and 20; tick 10 has a second pass; one row has no label; one
    row names a record that is not live; B folds into A by the MERGE executed at tick 10."""

    def write_job(self, job: Path, *, trial_rows: int) -> None:
        job.mkdir(parents=True)
        entry.common.write_json(job / "job_spec.json", {"arm": "T_CR"})
        log = [{"tick": 10, "binds": {"A": ["f1|1"], "B": ["f1|2"], "C": ["f2|1"]}},
               {"tick": 20, "binds": {"A": ["f3|1"], "C": ["f3|2"]}}]
        entry.common.write_json_gz(job / "history.json.gz", {
            "transaction_log": log, "recall_births": {}, "labels": {},
            "oracle_edits_by_tick": {"10": [{"kind": "merge", "canonical": "A", "sources": ["B"]}]}})
        candidates = [
            {"tick": 10, "candidates": [merge_row(10, "A", "B", ["together"]), merge_row(10, "A", "C", ["reborn"]),
                                        {"candidate_id": "10|split|A|s1", "type": "split", "records": ["A"]}]},
            {"tick": 10, "candidates": [merge_row(10, "A", "C", ["together"])]},  # second pass
            {"tick": 20, "candidates": [merge_row(20, "A", "C", ["together", "never_together"], 2.0),
                                        merge_row(20, "C", "Z", ["together"], 2.0), merge_row(20, "A", "D", ["reborn"])]}]
        labels = [{"tick": 10, "labels": {"10|merge|A|B": {"positive": True}, "10|merge|A|C": {"positive": False},
                                          "10|split|A|s1": {"positive": False}}},
                  {"tick": 20, "labels": {"20|merge|A|C": {"positive": True}, "20|merge|C|Z": {"positive": False}}}]
        entry.common.write_json_gz(job / "candidates.json.gz", candidates)
        entry.common.write_json_gz(job / "labels.json.gz", labels)
        entry.common.write_json_gz(job / "decisions.json.gz", [{"tick": 10, "executed": ["10|merge|A|B", "10|split|A|s1"]}])
        entry.common.write_json(job / "p2_job.json", {"observer": {"summary": {"counts": {
            "rows:registered:merge": trial_rows, "positive:registered:merge": 2}}}})

    def test_house_table(self):
        import p2_03c_s3_same_frame as same_frame_module
        from identity_revision import p2_03b_revision as revision

        with tempfile.TemporaryDirectory() as tmp:
            job, tables = Path(tmp) / "job", Path(tmp) / "tables"
            self.write_job(job, trial_rows=4)
            tables.mkdir()
            with mock.patch.object(entry, "fragment_table", return_value=FakeHouse()), \
                    mock.patch.object(same_frame_module, "Snapshot", FakeSnapshot), \
                    mock.patch.object(revision, "CompactingLedger", FakeLedger), \
                    mock.patch.object(rules, "MANY_MERGES", 1):
                summary = entry.house_table({"job": str(job), "episode_id": "e0", "position": 0, "tables": str(tables)})
            self.assertEqual((summary["rows"], summary["positives"]), (4, 2))
            self.assertEqual((summary["trial_rows"], summary["trial_positives"]), (4, 2))
            self.assertEqual(summary["counts"], {"second_pass_rows": 1, "unlabelled_rows": 1})
            self.assertEqual(summary["pair_columns"]["unavailable"], 1)
            self.assertEqual(summary["executed_first_pass_merges"], 1)
            self.assertEqual(summary["merge_edits_replayed"], 1)
            self.assertEqual(summary["positive_pairs"], 2)
            with np.load(tables / "e0.npz") as data:
                self.assertEqual(data["tick"].tolist(), [10, 10, 20, 20])
                self.assertEqual(data["y"].tolist(), [True, False, True, False])
                self.assertEqual([rules.SYMPTOM_CODES[c] for c in data["symptom"]], ["together", "registered", "both", "together"])
                self.assertEqual(data["near"].tolist(), [True, True, True, False])
                self.assertEqual(data["scope"].tolist(), [5, 5, 5, -1])
                self.assertEqual(data["many"].tolist(), [True, True, True, False])  # A survived one MERGE (line 1 here)
                # A-C at tick 10 share no frame; at tick 20 they share f3 (the fake same-frame columns carry the tick)
                self.assertEqual(data["x_pair"][1, -2:].tolist(), [1.0, 0.0])
                self.assertEqual(data["x_pair"][2, 0], 20.0)
                self.assertEqual(data["x_pair"][3, -2:].tolist(), [0.0, 1.0])
                self.assertEqual(data["pair"].tolist(), [0, 1, 1, 2])
            self.assertEqual(entry.common.load_json(tables / "e0.json")["npz_sha256"],
                             entry.common.file_sha256(tables / "e0.npz"))

    def test_a_label_tick_without_rows_fails_the_house(self):
        import p2_03c_s3_same_frame as same_frame_module
        from identity_revision import p2_03b_revision as revision

        with tempfile.TemporaryDirectory() as tmp:
            job, tables = Path(tmp) / "job", Path(tmp) / "tables"
            self.write_job(job, trial_rows=4)
            tables.mkdir()
            labels = entry.common.load_json_gz(job / "labels.json.gz") + [{"tick": 30, "labels": {}}]
            entry.common.write_json_gz(job / "labels.json.gz", labels)
            with mock.patch.object(entry, "fragment_table", return_value=FakeHouse()), \
                    mock.patch.object(same_frame_module, "Snapshot", FakeSnapshot), \
                    mock.patch.object(revision, "CompactingLedger", FakeLedger), \
                    self.assertRaises(ValueError):
                entry.house_table({"job": str(job), "episode_id": "e0", "position": 0, "tables": str(tables)})
            self.assertFalse((tables / "e0.json").exists())


class InventoryTest(unittest.TestCase):
    def build(self, root: Path, episodes: list[str], *, rule: str = "together") -> tuple[Path, Path]:
        trial, out = root / "trial", root / "out"
        for n, episode in enumerate(episodes):
            (out / "jobs" / "revision" / "sam2" / "p2_dev" / episode).mkdir(parents=True)
            job = trial / "jobs" / episode / "together"
            job.mkdir(parents=True)
            for name in entry.JOB_FILES:
                (job / name).write_text("{}", encoding="utf-8")
            entry.common.write_json(job / "receipt.json", {"status": "succeeded", "frames": 100, "peak_rss_mib": 900})
            entry.common.write_json(job / "job_spec.json", {"trial": {"rule": rule}, "arm": "T_CR", "split": "train",
                                                            "front_end": "sam2", "seed": 7})
            (job / "candidates.json.gz").write_bytes(b"x" * (10 + n))
        return trial, out

    def test_inventory(self):
        episodes = ["procthor10k-0.1.2-train-00001", "procthor10k-0.1.2-train-00002"]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(rules, "HOUSES", 2):
            trial, out = self.build(Path(tmp), episodes)
            work = Path(tmp) / "work"
            argv = ["inventory", "--work", str(work), "--trial-root", str(trial), "--out", str(out)]
            self.assertEqual(entry.main(argv), 0)
            inventory = entry.common.load_json(work / "inventory.json")
            self.assertEqual(inventory["episodes"], episodes)
            self.assertEqual(inventory["largest_first"], episodes[::-1])
            with mock.patch.object(rules, "HOUSES", 3):
                self.assertEqual(entry.main(argv), 2)  # not the registered number of houses
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(rules, "HOUSES", 2):
            trial, out = self.build(Path(tmp), episodes, rule="together_near")
            argv = ["inventory", "--work", str(Path(tmp) / "work"), "--trial-root", str(trial), "--out", str(out)]
            self.assertEqual(entry.main(argv), 2)  # not a job of the together rule


def write_tables(work: Path, episodes: list[str], seed: int = 0) -> None:
    """Hand-made house tables: a positive row's pair columns carry the signal (``common_frames`` high)."""

    rng = np.random.default_rng(seed)
    tables = work / "tables"
    tables.mkdir(parents=True)
    for position, episode in enumerate(episodes):
        n = 400
        y = rng.random(n) < 0.15
        x_row = rng.normal(size=(n, len(rules.ROW_COLUMNS))).astype(np.float32)
        x_pair = np.abs(rng.normal(size=(n, len(rules.PAIR_COLUMNS)))).astype(np.float32)
        x_pair[:, 0] += 4.0 * y
        x_pair[:, -2:] = 0.0
        arrays = {"x_row": x_row, "x_pair": x_pair, "y": y, "tick": (np.arange(n) // 50 * 10 + 10).astype(np.int32),
                  "pair": (np.arange(n) // 2).astype(np.int32), "symptom": np.zeros(n, np.int8),
                  "near": np.ones(n, bool), "scope": np.full(n, 5, np.int8), "many": np.zeros(n, bool)}
        np.savez(tables / f"{episode}.npz", **arrays)
        entry.common.write_json(tables / f"{episode}.json", {
            "episode_id": episode, "position": position, "rows": n, "positives": int(y.sum()), "trial_rows": n,
            "trial_positives": int(y.sum()), "npz_sha256": entry.common.file_sha256(tables / f"{episode}.npz")})
    entry.common.write_json(work / "inventory.json", {"protocol": rules.protocol_constants(), "episodes": episodes})


class ReadTest(unittest.TestCase):
    EPISODES = [f"procthor10k-0.1.2-train-{n:05d}" for n in range(8)]

    def setUp(self) -> None:
        for patch in (mock.patch.object(rules, "PROBE", {"hidden": 8, "epochs": 2}),
                      mock.patch.object(entry, "ProcessPoolExecutor", InlinePool),
                      mock.patch.object(entry.common, "resources", return_value={"vcpu": 1})):
            patch.start()
            self.addCleanup(patch.stop)

    def run_read(self, work: Path, *extra: str) -> int:
        return entry.main(["read", "--work", str(work), "--workers", "1", *extra])

    def test_read_on_hand_made_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            write_tables(work, self.EPISODES)
            positives = sum(entry.common.load_json(work / "tables" / f"{e}.json")["positives"] for e in self.EPISODES)
            with mock.patch.object(rules, "HOUSES", 8), mock.patch.object(rules, "TRIAL_ROWS", 3200), \
                    mock.patch.object(rules, "TRIAL_POSITIVES", positives):
                entry.common.write_json(work / "inventory.json",
                                        {"protocol": rules.protocol_constants(), "episodes": self.EPISODES})
                self.assertEqual(self.run_read(work), 0)
                reading = entry.common.load_json(work / "reading.json")
                self.assertTrue(reading["check"]["passed"])
                self.assertEqual(set(reading["heads"]), set(rules.HEADS))
                sf = reading["heads"]["sf"]
                self.assertGreater(sf["auc"], 0.9)  # the signal sits in a pair column
                self.assertEqual(reading["outcome"], sf["line"])
                self.assertEqual(sorted(p.name for p in (work / "heads").iterdir()),
                                 sorted(f"{h}_held{k}.json" for h in rules.HEADS for k in "01"))
                self.assertEqual(self.run_read(work), 2)  # read once

    def test_check_failure_is_not_called(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            write_tables(work, self.EPISODES)  # 8 houses, not 58
            self.assertEqual(self.run_read(work), 3)
            self.assertIsNone(entry.common.load_json(work / "reading.json")["outcome"])

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            self.assertEqual(self.run_read(work), 2)  # no inventory
            write_tables(work, self.EPISODES)
            (work / "tables" / f"{self.EPISODES[3]}.npz").write_bytes(b"changed")
            self.assertEqual(self.run_read(work), 2)  # table differs from its marker
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            write_tables(work, self.EPISODES)
            with mock.patch.object(entry.common, "code_state", return_value={"commit": "abc", "dirty": True}):
                self.assertEqual(self.run_read(work, "--export"), 2)
            self.assertFalse((work / "reading.json").exists())


if __name__ == "__main__":
    unittest.main()
