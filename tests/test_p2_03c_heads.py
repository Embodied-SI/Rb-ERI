"""Head set CR of P2-S3 (``identity_revision.p2_03c_heads``): the fold of an entry, the columns, the two loss
configurations, coverage, the configuration rule and S-sel.

The memory fixtures are small enough to state every column by hand.  CPU only; the trainings take seconds.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "tests"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import test_p2_03b_arms as base  # noqa: E402  (digest, frag)
import test_p2_03b_heads as base_heads  # noqa: E402  (row, group, separable_groups)
from test_p2_03c_candidates import key, log_record  # noqa: E402
from identity_revision import p2_03b_candidates as cands  # noqa: E402
from identity_revision import p2_03b_heads as heads_b  # noqa: E402
from identity_revision import p2_03c_candidates as rows_c  # noqa: E402
from identity_revision import p2_03c_heads as heads  # noqa: E402
from identity_revision.p2_03c_constraints import FoldLines, Links  # noqa: E402

X = base.X
A1, B1, C1, A2 = key("f1", "a1"), key("f1", "b1"), key("f1", "c1"), key("f2", "a2")
SPLIT_A = {"kind": "split", "closed": "a", "successors": {"s1": [A1, A2, B1], "s2": [C1]}}


def folded(cls=heads.FoldFacts):
    """The module example: a binds a1, a2; b binds b1; c binds c1; tick 4 folds c into b, then b into a."""

    folds = cls()
    folds.apply_log_record(log_record(1, "f1", [("BIRTH", "a1", "a"), ("BIRTH", "b1", "b"), ("BIRTH", "c1", "c")]))
    folds.apply_log_record(log_record(2, "f2", [("BIND", "a2", "a")]))
    folds.apply_log_record(log_record(4, "f4", [], folds=[("b", "c"), ("a", "b")]))
    return folds


class FoldOfAnEntry(unittest.TestCase):
    def test_each_entry_names_its_fold(self) -> None:
        folds = folded()
        inner, outer = folds.fold_of(frozenset({C1})), folds.fold_of(frozenset({B1, C1}))
        self.assertEqual((inner["tick"], inner["kind"], inner["successor"], inner["keys"]), (4, "dedup", False, frozenset({C1})))
        self.assertEqual(outer["keys"], frozenset({B1, C1}))

    def test_a_cut_entry_keeps_the_fold_it_was_cut_from(self) -> None:
        folds = folded()
        folds.apply_edits(4, [SPLIT_A])
        self.assertEqual(folds.entries, {"s1": [frozenset({B1})]})         # {b1, c1} cut to s1; {c1} covers s2 whole
        self.assertEqual(folds.fold_of(frozenset({B1}))["keys"], frozenset({B1, C1}))
        self.assertEqual(folds.successors, {"s1", "s2"})

    def test_a_merge_of_a_successor_is_the_later_fold_of_equal_size(self) -> None:
        folds = folded()
        folds.apply_edits(4, [SPLIT_A])
        folds.apply_log_record(log_record(7, "f7", []))
        folds.apply_edits(7, [{"kind": "merge", "canonical": "s1", "sources": ["s2"]}])
        fold = folds.fold_of(frozenset({C1}))      # c into b (tick 4) and s2 into s1 (tick 7) both brought {c1}
        self.assertEqual((fold["tick"], fold["kind"], fold["successor"]), (7, "merge", True))

    def test_the_fold_lines_are_those_of_the_registered_class(self) -> None:
        plain, facts = folded(FoldLines), folded()
        for both in (plain, facts):
            both.apply_edits(4, [SPLIT_A])
        self.assertEqual((plain.keys, plain.entries, plain.owner, plain.folds), (facts.keys, facts.entries, facts.owner, facts.folds))

    def test_an_entry_no_fold_brought_is_refused(self) -> None:
        with self.assertRaisesRegex(heads.P2ConstrainedHeadsError, "fold_entry_without_a_fold"):
            folded().fold_of(frozenset({A1}))


def entity(entity_id: str, views: list[tuple[int, str, str]], *, last_seen: int) -> dict:
    return {"entity_id": entity_id, "descriptor_mean": X, "state": "active", "last_seen_tick": last_seen,
            "missed_opportunity_count": 0, "centroid_m": [0.0, 0.0, 0.0],
            "versions": [{"opened_at": views[0][0], "opened_by": "birth"}],
            "evidence": [{"tick": tick, "frame_digest": base.digest(seed), "fragment_id": fid} for tick, seed, fid in views]}


class Columns(unittest.TestCase):
    """Record r holds a mug at x = 0.0, 0.1, 0.0 and a bowl at x = 2.2, 2.1, interleaved; the bowl views came with
    record q, which the deduplication folded into r at tick 5."""

    def setUp(self) -> None:
        xs = [0.0, 2.2, 0.1, 2.1, 0.0]
        self.views = [(n + 1, f"g{n + 1}", f"fragment:{n + 1:04d}") for n in range(5)]
        self.keys = [key(seed, fid) for _, seed, fid in self.views]
        self.fragments = {k: {"tick": tick, "fragment": base.frag(fid, X, x)}
                          for k, (tick, _, fid), x in zip(self.keys, self.views, xs)}
        self.folds = heads.FoldFacts()
        owners = ["r", "q", "r", "q", "r"]
        for (tick, seed, fid), owner in zip(self.views, owners):
            atom = "BIRTH" if tick <= 2 else "BIND"
            self.folds.apply_log_record(log_record(tick, seed, [(atom, fid, owner)],
                                                   folds=[("r", "q")] if tick == 5 else []))
        self.memory = {"tick": 9, "entities": [entity("r", self.views, last_seen=5)]}
        self.entities = {"r": self.memory["entities"][0]}
        self.links = Links()
        self.cp = cands.CpTable()

    def rows(self) -> list[dict]:
        registered = cands.generate(self.memory, self.fragments, cp=self.cp, relations={}, s1_mode="off", types=("split",))
        fold_rows = [row for row in rows_c.fold_line_rows(9, self.entities, self.folds) if row["family"] == "F"]
        taken = {rows_c.partition_of(row["parts"]) for row in registered}
        record = cands.Record(self.entities["r"], self.fragments, self.cp)
        position = rows_c.position_rows(9, record, self.fragments, {}, s1_mode="off", taken=taken)
        return [*registered, *fold_rows, *position]

    def attach(self, rows: list[dict], **kwargs) -> list[dict]:
        return heads.attach(rows, tick=9, entities=self.entities, fragments=self.fragments, cp=self.cp, relations={},
                            folds=self.folds, links=self.links, **kwargs)

    def test_the_three_families_and_their_columns(self) -> None:
        rows = self.rows()
        self.assertEqual([row["candidate_id"] for row in rows], ["9|split|r|s2", "9|split|r|s4|0", "9|split|r|g:s2"])
        self.links.split("old", ["r", "t"])                          # r carries one cannot-link
        registered, fold, position = self.attach(rows)
        self.assertEqual(registered["cr"], {
            "sym_s4": 0.0, "is_position": 0.0, "fold_age_ticks": 0.0, "fold_by_dedup": 0.0, "fold_by_merge": 0.0,
            "fold_of_successor": 0.0, "fold_entry_count": 1.0,
            "part_centroid_distance_m": 1.1,                         # {0.0} against the mean of {2.2, 0.1, 2.1, 0.0}
            "link_count": 1.0})
        self.assertEqual(fold["cr"], {
            "sym_s4": 1.0, "is_position": 0.0, "fold_age_ticks": 4.0, "fold_by_dedup": 1.0, "fold_by_merge": 0.0,
            "fold_of_successor": 0.0, "fold_entry_count": 1.0,
            "part_centroid_distance_m": 2.116667,                    # bowl 2.15 against mug 0.0333
            "link_count": 1.0})
        self.assertEqual((position["cr"]["sym_s4"], position["cr"]["is_position"], position["cr"]["fold_age_ticks"]), (0.0, 1.0, 0.0))
        self.assertEqual(position["cr"]["part_centroid_distance_m"], 2.116667)   # 2-means finds the fold's partition
        self.assertEqual(set(position["cr"]), set(heads.SPLIT_EXTRA))

    def test_fold_and_position_rows_get_the_registered_features_of_their_partition(self) -> None:
        rows = self.rows()
        registered, fold, position = self.attach(rows)
        self.assertEqual(registered["features"], rows[0]["features"])            # a registered row keeps its own
        record = cands.Record(self.entities["r"], self.fragments, self.cp)
        recomputed = heads.registered_features(rows[0], record, tick=9, fragments=self.fragments, relations={})
        self.assertEqual(recomputed, rows[0]["features"])                        # the registered function, same values
        self.assertEqual(set(fold["features"]), set(cands.FEATURES["split"]))
        self.assertEqual((fold["features"]["part_small"], fold["features"]["part_large"]), (2.0, 3.0))
        self.assertEqual((fold["features"]["sym_s1"], fold["features"]["sym_s2"], fold["features"]["sym_s3"]), (0.0, 0.0, 0.0))
        self.assertEqual(fold["features"]["interleaving"], 1.0)                  # mug, bowl, mug, bowl, mug
        self.assertEqual(position["features"]["sym_s2"], 1.0)                    # seeded by s2
        self.assertEqual(len(heads.row_values(fold, heads.COLUMNS["split"])), 29)
        self.assertNotIn("features", rows[1])                                    # the input rows are not changed
        self.assertNotIn("cr", rows[0])

    def test_merge_columns(self) -> None:
        row = base_heads.row("9|merge|r|t", "merge", signal=0.8)
        row["records"] = ["r", "t"]
        self.links.split("old", ["r", "t"])
        self.links.split("other", ["t", "u"])
        (first,) = self.attach([row])
        (second,) = self.attach([row], second_pass=True)
        self.assertEqual(first["cr"], {"pair_linked": 1.0, "older_link_count": 1.0, "younger_link_count": 2.0, "second_pass": 0.0})
        self.assertEqual(second["cr"]["second_pass"], 1.0)
        self.assertEqual(len(heads.row_values(first, heads.COLUMNS["merge"])), 22)

    def test_refusals(self) -> None:
        rows = self.rows()
        with self.assertRaisesRegex(heads.P2ConstrainedHeadsError, "split_row_in_the_second_pass"):
            self.attach(rows, second_pass=True)
        with self.assertRaisesRegex(heads.P2ConstrainedHeadsError, "row_already_has_columns"):
            self.attach(self.attach(rows))
        with self.assertRaisesRegex(heads.P2ConstrainedHeadsError, "row_type_outside_head_set"):
            self.attach([{**rows[0], "type": "hc_s"}])
        stray = {**rows[1], "parts": [rows[1]["parts"][0][:1], rows[1]["parts"][1] + rows[1]["parts"][0][1:]]}
        with self.assertRaisesRegex(heads.P2ConstrainedHeadsError, "fold_row_without_its_entry"):
            self.attach([stray])


def with_columns(groups: list, *, family_of=lambda row: None, **extra: float) -> list:
    """The groups of ``test_p2_03b_heads`` with the extra columns (zero unless given) and an optional family."""

    out = []
    for group in groups:
        rows = []
        for row in group["rows"]:
            new = {**row, "cr": {name: float(extra.get(name, 0.0)) for name in heads.EXTRA[row["type"]]}}
            if family_of(row):
                new["family"] = family_of(row)
            rows.append(new)
        out.append({**group, "rows": rows})
    return out


class Training(unittest.TestCase):
    def setUp(self) -> None:
        self.plain_train = base_heads.separable_groups(["h1", "h2", "h3"])
        self.plain_select = base_heads.separable_groups(["h4"])
        self.train, self.select = with_columns(self.plain_train), with_columns(self.plain_select)

    def test_w_on_the_b1_columns_is_the_registered_training(self) -> None:
        for head in heads.HEADS:
            registered = heads_b.train_head(self.plain_train, self.plain_select, head_set="B1", head=head, seed=7, epochs=4)
            ours = heads.train_head(self.train, self.select, head=head, seed=7, configuration="W", epochs=4,
                                    names=heads.BASE_COLUMNS[head], name=registered["seed_name"])
            for field in ("state", "epochs", "best_epoch", "encoding", "pos_weight", "rows", "fields"):
                self.assertEqual(ours[field], registered[field], f"{head}:{field}")

    def test_deterministic_and_all_columns(self) -> None:
        one = heads.train_head_set(self.train, self.select, seed=7, configuration="U", epochs=3)
        two = heads.train_head_set(self.train, self.select, seed=7, configuration="U", epochs=3)
        self.assertEqual(one, two)
        self.assertEqual(one["heads"]["split"]["fields"], list(heads.COLUMNS["split"]))
        self.assertEqual(one["heads"]["split"]["seed_name"], "p2_03c:CR:split")
        self.assertIsNone(one["heads"]["merge"]["pos_weight"])
        self.assertEqual(one["heads"]["merge"]["encoding"]["kinds"][-4:],
                         ["identity", "log1p_standardize", "log1p_standardize", "identity"])
        other = heads.train_head_set(self.train, self.select, seed=19, configuration="U", epochs=3)
        self.assertNotEqual(one["heads"]["split"]["state"], other["heads"]["split"]["state"])

    def test_batches_are_one_per_group_in_group_order(self) -> None:
        group = np.array([3, 3, 0, 7, 0, 3, 7, 9])
        self.assertEqual([batch.tolist() for batch in heads.group_batches(group)], [[2, 4], [0, 1, 5], [3, 6], [7]])
        self.assertEqual(heads.group_batches(np.zeros(0, dtype=np.int64)), [])

    def test_the_chunked_loss_is_the_loss(self) -> None:
        import torch

        table = heads.table(self.train, "split")
        model = heads_b.build_head(len(table["fields"]), seed=7, name="t")
        x = torch.tensor(heads.encode(table["x"], heads.encoding_statistics(table["x"], table["fields"])), dtype=torch.float32)
        y = torch.tensor(table["y"], dtype=torch.float32)
        whole = heads.mean_loss(model, x, y, torch.tensor([3.0]))
        with mock.patch.object(heads, "LOSS_CHUNK_ROWS", 5):
            self.assertAlmostEqual(heads.mean_loss(model, x, y, torch.tensor([3.0])), whole, places=6)

    def test_the_chunked_encoding_is_the_encoding(self) -> None:
        import torch

        table = heads.table(self.train, "merge")
        statistics = heads.encoding_statistics(table["x"], table["fields"])
        whole = torch.tensor(heads.encode(table["x"], statistics), dtype=torch.float32)
        with mock.patch.object(heads, "LOSS_CHUNK_ROWS", 7):
            self.assertTrue(torch.equal(heads.encoded_tensor(table["x"], statistics), whole))
        names = heads.BASE_COLUMNS["merge"]                                 # per column: the registered statistics
        base_x = heads.table(self.train, "merge", names=names)["x"]
        self.assertEqual(heads.encoding_statistics(base_x, names), heads_b.encoding_statistics(base_x, names))
        self.assertEqual(heads.encoding_statistics(np.zeros((0, 2)), ("evidence_count", "age_ticks"))["rows"], 0)

    def test_tables_of_other_columns_are_refused(self) -> None:
        train, held = heads.table(self.train, "split"), heads.table(self.select, "split", names=heads.BASE_COLUMNS["split"])
        with self.assertRaisesRegex(heads.P2ConstrainedHeadsError, "tables_of_other_columns"):
            heads.train_tables(train, held, head="split", seed=7, configuration="W", epochs=1)

    def test_the_weight_moves_uninformative_rows_from_the_base_rate_to_one_half(self) -> None:
        """Six rows per tick with equal columns, one positive: U answers the base rate 1/6, W about 1/2."""

        def groups(houses: list) -> list:
            out = []
            for house in houses:
                for tick in range(8):
                    rows = [base_heads.row(f"{tick}|split|{house}|{n}", "split", signal=0.5) for n in range(6)]
                    out.append(base_heads.group(house, tick, rows, {rows[tick % 6]["candidate_id"]}))
            return with_columns(out)

        train, select = groups(["h1", "h2", "h3"]), groups(["h4"])
        mean = {}
        for configuration in heads.CONFIGURATIONS:
            payload = {"schema_version": heads.SCHEMA_VERSION, "head_set": "CR", "seed": 7, "configuration": configuration,
                       "heads": {"split": heads.train_head(train, select, head="split", seed=7, configuration=configuration),
                                 "merge": heads.train_head(self.train, self.select, head="merge", seed=7,
                                                           configuration=configuration, epochs=1)}}
            scores = heads.Scorer(payload)(select[0]["rows"])
            mean[configuration] = float(np.mean(list(scores.values())))
        self.assertAlmostEqual(mean["U"], 1 / 6, delta=0.05)
        self.assertAlmostEqual(mean["W"], 1 / 2, delta=0.05)

    def test_scorer_separates_and_checks_its_payload(self) -> None:
        payload = heads.train_head_set(self.train, self.select, seed=7, configuration="W")
        rows = self.select[0]["rows"]
        scores = heads.Scorer(payload)(rows)
        self.assertEqual(set(scores), {row["candidate_id"] for row in rows})
        labels = self.select[0]["labels"]
        self.assertTrue(all((scores[cid] >= 0.5) == labels[cid]["positive"] for cid in scores))
        broken = json.loads(json.dumps(payload))
        broken["heads"]["split"]["fields"] = broken["heads"]["split"]["fields"][:-1]
        with self.assertRaisesRegex(heads.P2ConstrainedHeadsError, "payload_fields_differ:split"):
            heads.Scorer(broken)

    def test_refusals(self) -> None:
        with self.assertRaisesRegex(heads.P2ConstrainedHeadsError, "configuration_unknown"):
            heads.train_head(self.train, self.select, head="split", seed=7, configuration="V")
        with self.assertRaisesRegex(heads.P2ConstrainedHeadsError, "no_selection_rows:split"):
            heads.train_head(self.train, [], head="split", seed=7, configuration="W")
        one_class = [{**g, "labels": {cid: {"positive": False} for cid in g["labels"]}} for g in self.train]
        with self.assertRaisesRegex(heads.P2ConstrainedHeadsError, "single_class:merge"):
            heads.train_head(one_class, self.select, head="merge", seed=7, configuration="U")
        no_columns = [{**g, "rows": [{k: v for k, v in row.items() if k != "cr"} for row in g["rows"]]} for g in self.train]
        with self.assertRaises(KeyError):
            heads.table(no_columns, "split")


class Checks(unittest.TestCase):
    def test_coverage_per_head_and_family(self) -> None:
        houses = [f"h{n:02d}" for n in range(16)]
        groups = []
        for house in houses:                       # per house: 15 positive F rows, 1 positive G row, 16 positive merges
            rows, positive = [], set()
            for n in range(16):
                rows.append(base_heads.row(f"0|split|{house}|{n}", "split", signal=0.9))
                rows.append(base_heads.row(f"0|merge|{house}|{n}", "merge", signal=0.9))
                positive.update(row["candidate_id"] for row in rows[-2:])
            rows.append(base_heads.row(f"0|split|{house}|r", "split", signal=0.1))   # a registered row, negative
            groups.append(base_heads.group(house, 0, rows, positive))
        family = lambda row: None if row["candidate_id"].endswith("|r") else ("G" if row["candidate_id"].endswith("|15") else "F")
        found = heads.coverage(with_columns(groups, family_of=lambda row: family(row) if row["type"] == "split" else None))
        self.assertEqual(found["heads"]["split"], {"rows": 272, "positives": 256, "houses": 16, "passed": True})
        self.assertEqual(found["heads"]["merge"]["positives"], 256)
        self.assertEqual(found["split_families"]["F"], {"rows": 240, "positives": 240, "houses": 16, "passed": True})
        self.assertEqual(found["split_families"]["G"], {"rows": 16, "positives": 16, "houses": 16, "passed": False})
        self.assertEqual(found["split_families"]["registered"], {"rows": 16, "positives": 0, "houses": 0, "passed": False})
        self.assertEqual(found["failing"], ["family:G", "family:registered"])
        self.assertFalse(found["passed"])

    def test_the_configuration_rule_keeps_u_below_the_margin(self) -> None:
        # item S3 as revised on 2026-12-13: W replaces U only when it is higher by the margin of 0.005
        self.assertEqual(heads.choose_configuration({"W": 0.704, "U": 0.700})["chosen"], "U")
        self.assertEqual(heads.choose_configuration({"W": 0.706, "U": 0.700})["chosen"], "W")
        self.assertEqual(heads.choose_configuration({"W": 0.700, "U": 0.710})["chosen"], "U")
        found = heads.choose_configuration({"W": 0.9445, "U": 0.9430})          # the instance reading of 2213ccc
        self.assertEqual((found["chosen"], round(found["u_minus_w"], 4), found["margin"]), ("U", -0.0015, 0.005))
        self.assertEqual((heads.REGISTERED_CONFIGURATION, heads.INTEGRITY_CONFIGURATION), ("U", "W"))
        with self.assertRaisesRegex(heads.P2ConstrainedHeadsError, "configurations_differ"):
            heads.choose_configuration({"W": 0.7})

    def test_s_sel(self) -> None:
        self.assertTrue(heads.s_sel(learned_minus_frozen=0.05, ceiling_minus_frozen=0.10)["passed"])
        self.assertFalse(heads.s_sel(learned_minus_frozen=0.049, ceiling_minus_frozen=0.10)["passed"])
        self.assertFalse(heads.s_sel(learned_minus_frozen=0.0, ceiling_minus_frozen=0.0)["passed"])   # no ceiling gain


class Protocol(unittest.TestCase):
    def test_the_config_states_the_constants(self) -> None:
        config = json.loads((PROJECT_ROOT / "configs" / "p2" / "p2_03c_heads.json").read_text(encoding="utf-8"))
        heads.validate_protocol(config)
        self.assertEqual(set(config["column_definitions"]) - {"fold_of_an_entry"}, {*heads.SPLIT_EXTRA, *heads.MERGE_EXTRA})
        self.assertEqual((len(config["columns"]["split"]), len(config["columns"]["merge"])), (29, 22))
        with self.assertRaisesRegex(heads.P2ConstrainedHeadsError, "p2_03c_heads_config_differs:selection_margin"):
            heads.validate_protocol({**config, "selection_margin": 0.01})
        registered = json.loads((PROJECT_ROOT / "configs" / "p2" / "p2_03b_protocol.json").read_text(encoding="utf-8"))
        heads_b.validate_protocol(registered)        # the recipe the config points to is the registered one


if __name__ == "__main__":
    unittest.main()
