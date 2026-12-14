"""P2-04-1 edge store: atoms, atomic programs, propagation and invariants on hand-made nodes.  No file is read."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_04a_store as store_module  # noqa: E402
from identity_revision.p2_04a_store import EdgeStore  # noqa: E402

MUG, SHELF, DESK, UNIT, PEN = "entity:mug", "entity:shelf", "entity:desk", "entity:unit", "entity:pen"


def nodes(**states: str) -> dict[str, str]:
    out = {name: "active" for name in (MUG, SHELF, DESK, UNIT, PEN)}
    out.update({f"entity:{name}": state for name, state in states.items()})
    return out


def link(kind: str, child: str, parent: str) -> dict:
    return {"atom": "LINK", "type": kind, "child": child, "parent": parent}


def run(store: EdgeStore, program: list[dict], tick: int, states: dict[str, str] | None = None) -> dict:
    return store.execute(program, tick=tick, transaction=f"transaction:t{tick}", nodes=states or nodes())


def spread(store: EdgeStore, events: list[dict], tick: int, states: dict[str, str] | None = None) -> dict:
    return store.propagate(events, tick=tick, transaction=f"transaction:p{tick}", nodes=states or nodes())


class Atoms(unittest.TestCase):
    def test_link_opens_an_edge_with_its_interval_and_transaction(self) -> None:
        store = EdgeStore()
        receipt = run(store, [link("on", MUG, SHELF), {"atom": "NOOP"}], 40)
        self.assertTrue(receipt["committed"])
        (edge,) = store.open_edges("on")
        self.assertEqual(receipt["opened"], [edge["edge_id"]])
        self.assertEqual({k: edge[k] for k in ("type", "subtype", "child", "parent", "opened_at", "opening_transaction",
                                               "closed_at", "closing_transaction", "closing_reason")},
                         {"type": "on", "subtype": "support", "child": MUG, "parent": SHELF, "opened_at": 40,
                          "opening_transaction": "transaction:t40", "closed_at": None, "closing_transaction": None,
                          "closing_reason": None})
        self.assertEqual(store.violations(nodes()), [])

    def test_link_refusals(self) -> None:
        store = EdgeStore()
        run(store, [link("on", MUG, SHELF), link("on", SHELF, UNIT)], 1)
        cases = [(link("on", MUG, DESK), None, "child_has_a_parent"), (link("on", UNIT, MUG), None, "cycle"),
                 (link("on", PEN, PEN), None, "edge_to_itself"), (link("on", PEN, "entity:absent"), None, "node_not_open"),
                 (link("on", PEN, DESK), nodes(desk="retracted"), "node_not_open"),
                 (link("near", PEN, DESK), None, "edge_type_unknown")]
        for atom, states, code in cases:
            receipt = run(store, [atom], 2, states)
            self.assertEqual((receipt["committed"], receipt["code"]), (False, f"link_refused:{code}"), atom)
        self.assertEqual(len(store.edges), 2)

    def test_a_program_commits_whole_or_not_at_all(self) -> None:
        store = EdgeStore()
        before = store.digest()
        receipt = run(store, [link("on", MUG, SHELF), link("on", MUG, DESK)], 5)
        self.assertEqual((receipt["committed"], receipt["failed_atom"], receipt["opened"]), (False, 1, []))
        self.assertEqual(store.digest(), before)

    def test_relink_is_unlink_then_link(self) -> None:
        store = EdgeStore()
        first = run(store, [link("on", MUG, SHELF)], 40)["opened"][0]
        receipt = run(store, [{"atom": "UNLINK", "edge_id": first, "reason": "relink"}, link("on", MUG, DESK)], 70)
        self.assertEqual(receipt["closed"], [first])
        self.assertEqual(store.edges[first]["closing_reason"], "relink")
        self.assertEqual((store.edges[first]["closed_at"], store.edges[first]["closing_transaction"]), (70, "transaction:t70"))
        self.assertEqual([(e["child"], e["parent"]) for e in store.open_edges("on")], [(MUG, DESK)])
        again = run(store, [{"atom": "UNLINK", "edge_id": first, "reason": "relink"}], 71)
        self.assertEqual(again["code"], "unlink_refused:edge_not_open")
        self.assertEqual(run(store, [{"atom": "UNLINK", "edge_id": receipt["opened"][0], "reason": "why"}], 72)["code"],
                         "unlink_reason_unknown:why")

    def test_types_are_independent(self) -> None:
        store = EdgeStore()
        self.assertTrue(run(store, [link("on", MUG, SHELF), link("part_of", SHELF, UNIT), link("on", UNIT, DESK)], 3)["committed"])
        self.assertEqual(store.root("on", MUG), SHELF)
        self.assertEqual(store.root("part_of", SHELF), UNIT)


class Composites(unittest.TestCase):
    def test_group_opens_a_composite_and_its_member_edges(self) -> None:
        store = EdgeStore()
        receipt = run(store, [{"atom": "GROUP", "kind": "object", "members": [SHELF, UNIT]}], 10)
        (composite,) = receipt["composites_opened"]
        self.assertTrue(store_module.is_composite(composite))
        self.assertEqual(store.members(composite), [SHELF, UNIT])
        self.assertEqual(len(receipt["opened"]), 2)
        self.assertEqual(store.export(12)["composites"], [{"composite_id": composite, "kind": "object", "members": [SHELF, UNIT]}])
        self.assertTrue(run(store, [link("on", MUG, composite)], 11)["committed"])
        self.assertEqual(store.violations(nodes()), [])

    def test_group_refusals(self) -> None:
        store = EdgeStore()
        run(store, [link("part_of", SHELF, UNIT)], 1)
        self.assertEqual(run(store, [{"atom": "GROUP", "kind": "object", "members": [SHELF, DESK]}], 2)["code"],
                         "group_refused:child_has_a_parent")
        self.assertEqual(run(store, [{"atom": "GROUP", "kind": "object", "members": [DESK]}], 2)["code"],
                         "group_refused:fewer_than_two_members")
        self.assertEqual(run(store, [{"atom": "GROUP", "kind": "room", "members": [DESK, PEN]}], 2)["code"],
                         "composite_kind_unknown:room")
        self.assertEqual(store.composites, {})

    def test_part_of_depth_is_at_most_two(self) -> None:
        store = EdgeStore()
        composite = run(store, [{"atom": "GROUP", "kind": "object", "members": [UNIT, DESK]}], 1)["composites_opened"][0]
        self.assertTrue(run(store, [link("part_of", SHELF, UNIT)], 2)["committed"])      # shelf -> unit -> composite
        self.assertEqual(run(store, [link("part_of", MUG, SHELF)], 3)["code"], "link_refused:part_of_too_deep")
        self.assertEqual(run(store, [link("part_of", composite, PEN)], 3)["code"], "link_refused:part_of_too_deep")

    def test_a_composite_with_one_member_left_closes(self) -> None:
        store = EdgeStore()
        opened = run(store, [{"atom": "GROUP", "kind": "object", "members": [SHELF, UNIT]}], 10)
        composite = opened["composites_opened"][0]
        on_edge = run(store, [link("on", MUG, composite)], 11)["opened"][0]
        shelf_edge = store.parent_edge("part_of", SHELF)["edge_id"]
        receipt = run(store, [{"atom": "UNLINK", "edge_id": shelf_edge, "reason": "contradicted"}], 20)
        self.assertEqual(receipt["composites_closed"], [composite])
        self.assertEqual(store.composites[composite]["closed_at"], 20)
        self.assertEqual(store.open_edges(), [])
        self.assertEqual(store.edges[on_edge]["closing_reason"], "composite_closed")
        self.assertEqual(store.violations(nodes()), [])


class Propagation(unittest.TestCase):
    def test_retract_closes_on_and_keeps_part_of(self) -> None:
        store = EdgeStore()
        run(store, [link("on", MUG, SHELF), link("part_of", SHELF, UNIT)], 40)
        out = spread(store, [], 55, nodes(shelf="retracted"))
        self.assertEqual(list(out["closed"]), ["endpoint_retracted"])
        self.assertEqual([(e["type"], e["child"]) for e in store.open_edges()], [("part_of", SHELF)])
        (closed,) = store.closed_edges("on")
        self.assertEqual((closed["closed_at"], closed["closing_transaction"]), (55, "transaction:p55"))
        self.assertEqual(store.violations(nodes(shelf="retracted")), [])

    def test_split_closes_every_edge_of_the_record(self) -> None:
        store = EdgeStore()
        run(store, [link("on", MUG, SHELF), link("part_of", SHELF, UNIT), link("on", PEN, DESK)], 4)
        states = {k: v for k, v in nodes().items() if k != SHELF}  # an archived split-closed record leaves the memory
        out = spread(store, [{"kind": "split", "closed": SHELF}], 10, states)
        self.assertEqual(len(out["closed"]["endpoint_split"]), 2)
        self.assertEqual([(e["child"], e["parent"]) for e in store.open_edges()], [(PEN, DESK)])

    def test_fold_moves_edges_to_the_canonical_record(self) -> None:
        store = EdgeStore()
        run(store, [link("on", MUG, SHELF), link("on", PEN, DESK)], 4)
        states = {k: v for k, v in nodes().items() if k != SHELF}
        spread(store, [{"kind": "fold", "folded": SHELF, "canonical": UNIT}], 10, states)
        self.assertEqual(sorted((e["child"], e["parent"]) for e in store.open_edges()), [(MUG, UNIT), (PEN, DESK)])
        self.assertEqual(store.resolve(SHELF), UNIT)
        self.assertEqual(store.violations(states), [])

    def test_fold_duplicates_collapse_into_the_earlier_edge(self) -> None:
        store = EdgeStore()
        early = run(store, [link("on", MUG, DESK)], 4)["opened"][0]
        late = run(store, [link("on", PEN, DESK)], 8)["opened"][0]
        store.confirm(5, [("on", MUG, DESK)])
        store.confirm(9, [("on", PEN, DESK)])
        states = {k: v for k, v in nodes().items() if k != PEN}
        out = spread(store, [{"kind": "fold", "folded": PEN, "canonical": MUG}], 10, states)
        self.assertEqual(out["closed"], {"fold_duplicate": [late]})
        self.assertEqual(store.edges[early]["observed"], [5, 9])
        self.assertEqual(store.edges[early]["last_confirmed_at"], 9)
        self.assertEqual([e["edge_id"] for e in store.open_edges()], [early])

    def test_fold_conflicts_keep_the_earlier_edge(self) -> None:
        store = EdgeStore()
        early = run(store, [link("on", MUG, SHELF)], 4)["opened"][0]
        late = run(store, [link("on", PEN, DESK)], 8)["opened"][0]
        states = {k: v for k, v in nodes().items() if k != PEN}
        out = spread(store, [{"kind": "fold", "folded": PEN, "canonical": MUG}], 10, states)  # the mug on two parents
        self.assertEqual(out["closed"], {"fold_conflict": [late]})
        self.assertEqual([e["edge_id"] for e in store.open_edges()], [early])

    def test_an_edge_between_folded_records_closes(self) -> None:
        store = EdgeStore()
        edge = run(store, [link("part_of", SHELF, UNIT)], 4)["opened"][0]
        states = {k: v for k, v in nodes().items() if k != SHELF}
        out = spread(store, [{"kind": "fold", "folded": SHELF, "canonical": UNIT}], 10, states)
        self.assertEqual(out["closed"], {"endpoints_folded": [edge]})
        self.assertEqual((store.edges[edge]["child"], store.edges[edge]["parent"]), (UNIT, UNIT))  # kept as history
        self.assertEqual(store.violations(states), [])  # the P2-04-2 trials of 2f5196f flagged this row every frame
        store.edges[edge].update({"closed_at": None, "closing_transaction": None, "closing_reason": None})
        self.assertIn(f"edge_to_itself:{edge}", store.violations(states))  # an open one is still a violation

    def test_a_fold_that_would_close_a_cycle_keeps_the_earlier_edge(self) -> None:
        store = EdgeStore()
        run(store, [link("on", MUG, SHELF)], 4)
        late = run(store, [link("on", UNIT, MUG)], 8)["opened"][0]
        states = {k: v for k, v in nodes().items() if k != UNIT}
        out = spread(store, [{"kind": "fold", "folded": UNIT, "canonical": SHELF}], 10, states)  # shelf -> mug -> shelf
        self.assertEqual(out["closed"], {"fold_conflict": [late]})
        self.assertEqual(store.violations(states), [])

    def test_a_fold_of_two_members_closes_their_composite(self) -> None:
        store = EdgeStore()
        composite = run(store, [{"atom": "GROUP", "kind": "object", "members": [SHELF, UNIT]}], 4)["composites_opened"][0]
        states = {k: v for k, v in nodes().items() if k != SHELF}
        out = spread(store, [{"kind": "fold", "folded": SHELF, "canonical": UNIT}], 10, states)
        self.assertEqual(out["composites_closed"], [composite])
        self.assertEqual(sorted(out["closed"]), ["composite_closed", "fold_duplicate"])
        self.assertEqual(store.open_edges(), [])

    def test_an_unexplained_missing_record_is_an_error(self) -> None:
        store = EdgeStore()
        run(store, [link("on", MUG, SHELF)], 4)
        states = {k: v for k, v in nodes().items() if k != SHELF}
        with self.assertRaisesRegex(store_module.P2StoreError, "edge_endpoint_not_in_memory"):
            spread(store, [], 5, states)

    def test_node_events_follow_the_order_of_the_tick(self) -> None:
        log_record = {"post_maintenance": {"dedup": [{"canonical_entity_id": "a", "folded_entity_id": "b"}]}}
        edits = [{"kind": "split", "closed": "c", "successors": {"c1": [], "c2": []}},
                 {"kind": "merge", "canonical": "a", "sources": ["d", "e"]}]
        self.assertEqual(store_module.node_events(log_record, edits),
                         [{"kind": "fold", "folded": "b", "canonical": "a"}, {"kind": "split", "closed": "c"},
                          {"kind": "fold", "folded": "d", "canonical": "a"}, {"kind": "fold", "folded": "e", "canonical": "a"}])
        with self.assertRaisesRegex(store_module.P2StoreError, "node_edit_kind_unknown"):
            store_module.node_events(log_record, [{"kind": "archive"}])
        memory = {"entities": [{"entity_id": "a", "state": "dormant"}]}
        self.assertEqual(store_module.node_states(memory), {"a": "dormant"})


class Bookkeeping(unittest.TestCase):
    def test_confirm_marks_open_edges_only(self) -> None:
        store = EdgeStore()
        edge = run(store, [link("on", MUG, SHELF)], 40)["opened"][0]
        self.assertEqual(store.confirm(41, [("on", MUG, SHELF), ("on", PEN, DESK), ("part_of", MUG, SHELF)]), 1)
        store.confirm(41, [("on", MUG, SHELF)])
        store.confirm(43, [("on", MUG, SHELF)])
        self.assertEqual((store.edges[edge]["observed"], store.edges[edge]["last_confirmed_at"]), ([41, 43], 43))

    def test_round_trip_digest_and_export(self) -> None:
        store = EdgeStore()
        run(store, [link("on", MUG, SHELF), {"atom": "GROUP", "kind": "surface", "members": [DESK, UNIT]}], 40)
        spread(store, [], 41, nodes(mug="retracted"))
        again = EdgeStore.from_json(store.to_json())
        self.assertEqual(again.digest(), store.digest())
        self.assertEqual(again.export(50), store.export(50))
        self.assertEqual([row["age"] for row in store.export(50)["edges"]], [10, 10])
        self.assertTrue(run(again, [link("on", PEN, DESK)], 60)["committed"])
        size = store.size()
        self.assertEqual((size["edges_open"], size["edges_closed"], size["composites_open"]), (2, 1, 1))
        self.assertGreater(size["bytes_per_edge"], 0)

    def test_without_history_closed_edges_are_deleted(self) -> None:
        store = EdgeStore(keep_history=False)
        edge = run(store, [link("on", MUG, SHELF)], 40)["opened"][0]
        run(store, [{"atom": "UNLINK", "edge_id": edge, "reason": "seen_away"}, link("on", MUG, DESK)], 50)
        spread(store, [], 55, nodes(desk="retracted"))
        self.assertEqual((store.edges, store.dropped["edges"]), ({}, 2))

    def test_violations_name_a_broken_store(self) -> None:
        store = EdgeStore()
        edge = run(store, [link("on", MUG, SHELF)], 40)["opened"][0]
        store.edges[edge]["closing_reason"] = "seen_away"
        self.assertEqual(store.violations(nodes(shelf="retracted")),
                         [f"on_edge_at_retracted_record:{edge}", f"open_edge_with_closing_fields:{edge}"])

    def test_the_store_tick_does_not_go_back(self) -> None:
        store = EdgeStore()
        run(store, [], 40)
        with self.assertRaisesRegex(store_module.P2StoreError, "store_tick_went_back"):
            run(store, [], 39)
        self.assertEqual(store_module.transaction_id("transaction:n", arm="rule", stage="decide"),
                         store_module.transaction_id("transaction:n", arm="rule", stage="decide"))
        self.assertNotEqual(store_module.transaction_id("transaction:n", arm="rule", stage="decide"),
                            store_module.transaction_id("transaction:n", arm="rule", stage="propagate"))


if __name__ == "__main__":
    unittest.main()
