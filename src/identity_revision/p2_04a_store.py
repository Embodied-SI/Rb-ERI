"""P2-04-1, Stage A (P2-04-P Section 5 items 1 to 6): the edge store, its atoms and the deterministic propagation.

Planned: reviewed by the user before any run (D-059).  A pure core: no file, model or label is read here, and no
byte of the node memory is written.  The edge store lives beside the node memory (an overlay).  It is told what the
node memory did in a tick (``node_events``, ``node_states``) and answers with edge transactions of its own.

Nodes.  A node is a record of the node memory (its entity ID) or a composite: an entry of this store with an ID, a
kind (``object``, ``surface``), a version interval and no evidence.  A composite's ID starts with ``composite:``.

Edge record (Section 5 item 3)::

    {"edge_id": "edge:3f2a..", "type": "on", "subtype": "support", "child": "entity:0a..", "parent": "entity:9c..",
     "opened_at": 40, "opening_transaction": "transaction:71..", "closed_at": null, "closing_transaction": null,
     "closing_reason": null, "observed": [38, 39, 40], "last_confirmed_at": 40}

``observed`` are the ticks at which the pair evidence showed the relation while the edge was open (``confirm``).
A closed edge is kept as history unless the store was built with ``keep_history=False`` (the NoVersion ablation).

Atoms (Section 5 item 4).  A program is a list of atoms; ``execute`` runs it on a clone and commits all of it or
nothing::

    {"atom": "LINK", "type": "on", "subtype": "support", "child": c, "parent": p}
    {"atom": "UNLINK", "edge_id": e, "reason": "seen_away"}
    {"atom": "GROUP", "kind": "object", "members": [a, b]}
    {"atom": "NOOP"}

- LINK needs both nodes open and not retracted, no open edge of this type on the child, no cycle and, for
  ``part_of``, a tree depth of at most 2 edges after the link.
- UNLINK needs the edge to be open.
- GROUP needs at least two distinct members that could each be linked to a new composite; it opens the composite and
  one ``part_of`` edge per member.
- RELINK is the program ``[UNLINK, LINK]``.

Propagation (Section 5 item 5; ``propagate``, every tick, shared by every arm).  In the order the node memory worked:

1. fold of record b into record a (the frozen deduplication, or a MERGE of the base memory): the open edges of b
   move to a.  The open edges of each touched type are then admitted again in the order of their opening (ties to
   the smaller edge ID).  An edge that can no longer be admitted is closed: ``endpoints_folded`` when its two ends
   are now one node, ``fold_duplicate`` when an admitted edge joins the same child and parent (its ``observed`` ticks
   go to that edge), ``fold_conflict`` when the child already has a parent, or the edge would close a cycle or
   exceed the depth.  Implementer's reading of "duplicates collapse and keep the earlier opening", extended to the
   cases the protocol does not name.
2. SPLIT of a record: its open edges close with ``endpoint_split`` (Q4).
3. a record whose state is ``retracted``: its open ``on`` edges close with ``endpoint_retracted``; ``part_of`` edges
   stay open.
4. a composite with fewer than two open member edges closes, and every open edge at it closes with
   ``composite_closed``; repeated until nothing changes.

An open edge at a record that is no longer in the node memory, with no fold or split naming that record, is an
error (``edge_endpoint_not_in_memory``): the node memory did something this module was not told.

Invariants (Section 1 item 3; ``violations`` lists them, a run must have none): every open edge joins two
different open nodes (a closed edge keeps the ends it had when it closed, so one closed with ``endpoints_folded``
names the surviving record twice); an ``on`` edge has no retracted end; a node has at most one open parent per type; ``part_of`` is a forest of
depth at most 2; ``on`` has no cycle; every edge has its interval and transactions; an open composite has at least
two open member edges.

Example.  Tick 40: ``execute([LINK on mug -> shelf])`` opens e1.  Tick 55: the node memory retracts the mug record;
``propagate`` closes e1 with ``endpoint_retracted``.  Tick 61: the mug is born again as record m2 near the desk;
tick 70: ``execute([LINK on m2 -> desk])`` opens e2.  The store now holds the history e1 [40, 55) and the open e2.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

from vsmt.lean_geometry import opaque_id

SCHEMA_VERSION = "p2-04a-store-v1"
EDGE_TYPES = ("on", "part_of")
SUBTYPES = {"on": ("support", "overlay"), "part_of": ("part",)}
COMPOSITE_KINDS = ("object", "surface")
COMPOSITE_PREFIX = "composite:"
ATOMS = ("NOOP", "LINK", "UNLINK", "GROUP")
PART_OF_MAX_DEPTH = 2
RETRACTED = "retracted"
NODE_STATES = ("active", "dormant", RETRACTED)
#: Reasons an UNLINK atom may give (a decision); the others are written by ``propagate`` only.
DECISION_REASONS = ("seen_away", "parent_without_child", "relink", "persistence", "contradicted")
PROPAGATION_REASONS = ("endpoints_folded", "fold_duplicate", "fold_conflict", "endpoint_split", "endpoint_retracted",
                       "composite_closed")
EVENT_KINDS = ("fold", "split")


class P2StoreError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2StoreError(code)


def is_composite(node: str) -> bool:
    return str(node).startswith(COMPOSITE_PREFIX)


# --------------------------------------------------------------------------
# what the node memory did in a tick (public: the transaction log and the base memory's executed edits)
# --------------------------------------------------------------------------

def node_states(memory: Mapping[str, Any]) -> dict[str, str]:
    """Record -> state, for every entity of the committed node memory."""

    return {str(e["entity_id"]): str(e["state"]) for e in memory["entities"]}


def node_events(log_record: Mapping[str, Any], edits: Sequence[Mapping[str, Any]] = ()) -> list[dict[str, Any]]:
    """The tick's folds and splits in the order they were executed: the frozen deduplication folds of the log
    record, then the base memory's own edits (``{"kind": "split", "closed"}``, ``{"kind": "merge", "canonical",
    "sources"}``, the ``p2_02_errors.analyse_run`` format)."""

    events: list[dict[str, Any]] = []
    for fold in log_record["post_maintenance"]["dedup"]:
        events.append({"kind": "fold", "folded": str(fold["folded_entity_id"]), "canonical": str(fold["canonical_entity_id"])})
    for edit in edits:
        if edit["kind"] == "split":
            events.append({"kind": "split", "closed": str(edit["closed"])})
        elif edit["kind"] == "merge":
            events.extend({"kind": "fold", "folded": str(source), "canonical": str(edit["canonical"])}
                          for source in edit["sources"])
        else:
            raise P2StoreError(f"node_edit_kind_unknown:{edit['kind']}")
    return events


def transaction_id(node_transaction: str, *, arm: str, stage: str) -> str:
    """The edge transaction of one stage (``propagate``, ``decide``) of a tick, derived from the node memory's
    transaction of that tick."""

    return opaque_id(node_transaction, "p2_04", arm, stage, prefix="transaction")


# --------------------------------------------------------------------------
# the store
# --------------------------------------------------------------------------

class EdgeStore:
    """See the module docstring.  Mutated only by ``execute``, ``propagate`` and ``confirm``."""

    def __init__(self, *, keep_history: bool = True) -> None:
        self.keep_history = bool(keep_history)
        self.tick = 0
        self.edges: dict[str, dict[str, Any]] = {}
        self.composites: dict[str, dict[str, Any]] = {}
        self.alias: dict[str, str] = {}          # folded record -> the record it was folded into
        self.dropped = {"edges": 0, "composites": 0}   # closed entries deleted (keep_history False)
        self._parent: dict[tuple[str, str], str] = {}  # (type, child) -> its open edge; an index of ``edges``

    def copy(self) -> "EdgeStore":
        other = EdgeStore(keep_history=self.keep_history)
        other.tick = self.tick
        other.edges = copy.deepcopy(self.edges)
        other.composites = copy.deepcopy(self.composites)
        other.alias = dict(self.alias)
        other.dropped = dict(self.dropped)
        other._parent = dict(self._parent)
        return other

    # -- reading ---------------------------------------------------------------------------------------------

    def open_edges(self, kind: str | None = None) -> list[dict[str, Any]]:
        """Open edges (of one type), by (opened_at, edge ID)."""

        found = [self.edges[eid] for (edge_kind, _), eid in self._parent.items() if kind is None or edge_kind == kind]
        return sorted(found, key=lambda e: (e["opened_at"], e["edge_id"]))

    def closed_edges(self, kind: str | None = None) -> list[dict[str, Any]]:
        found = [e for e in self.edges.values() if e["closed_at"] is not None and (kind is None or e["type"] == kind)]
        return sorted(found, key=lambda e: (e["opened_at"], e["edge_id"]))

    def parent_edge(self, kind: str, child: str) -> dict[str, Any] | None:
        edge_id = self._parent.get((kind, child))
        return None if edge_id is None else self.edges[edge_id]

    def _children(self, kind: str, parent: str) -> list[str]:
        return sorted(child for (edge_kind, child), eid in self._parent.items()
                      if edge_kind == kind and self.edges[eid]["parent"] == parent)

    def members(self, composite: str) -> list[str]:
        """The children of the open ``part_of`` edges at ``composite``, sorted."""

        return self._children("part_of", composite)

    def open_composites(self) -> list[str]:
        return sorted(cid for cid, c in self.composites.items() if c["closed_at"] is None)

    def resolve(self, node: str) -> str:
        """A record ID followed through the folds this store was told of (for reading closed edges)."""

        node = str(node)
        while node in self.alias:
            node = self.alias[node]
        return node

    def root(self, kind: str, node: str) -> str:
        """The end of the open parent chain of ``node`` in one type."""

        seen = {node}
        while (edge := self.parent_edge(kind, node)) is not None:
            node = edge["parent"]
            _require(node not in seen, f"cycle_in_store:{kind}")
            seen.add(node)
        return node

    # -- preconditions ---------------------------------------------------------------------------------------

    def _usable(self, node: str, nodes: Mapping[str, str]) -> bool:
        """Open and not retracted (the LINK precondition)."""

        if is_composite(node):
            return node in self.composites and self.composites[node]["closed_at"] is None
        return node in nodes and nodes[node] != RETRACTED

    def _depth_above(self, kind: str, node: str) -> int | None:
        """Edges from ``node`` up to its root; None on a cycle."""

        depth, seen = 0, {node}
        while (edge := self.parent_edge(kind, node)) is not None:
            node = edge["parent"]
            if node in seen:
                return None
            seen.add(node)
            depth += 1
        return depth

    def _height_below(self, kind: str, node: str) -> int:
        children = self._children(kind, node)
        return 0 if not children else 1 + max(self._height_below(kind, child) for child in children)

    def link_refusal(self, kind: str, child: str, parent: str, nodes: Mapping[str, str]) -> str | None:
        """Why LINK(kind, child, parent) cannot execute now; None when it can."""

        if kind not in EDGE_TYPES:
            return "edge_type_unknown"
        if child == parent:
            return "edge_to_itself"
        if not self._usable(child, nodes) or not self._usable(parent, nodes):
            return "node_not_open"
        return self._shape_refusal(kind, child, parent)

    def _shape_refusal(self, kind: str, child: str, parent: str) -> str | None:
        if self.parent_edge(kind, child) is not None:
            return "child_has_a_parent"
        above = self._depth_above(kind, parent)
        if above is None or self.root(kind, parent) == child:
            return "cycle"
        if kind == "part_of" and above + 1 + self._height_below(kind, child) > PART_OF_MAX_DEPTH:
            return "part_of_too_deep"
        return None

    # -- writing ---------------------------------------------------------------------------------------------

    def _open(self, kind: str, subtype: str, child: str, parent: str, *, tick: int, transaction: str) -> str:
        edge_id = opaque_id(transaction, "p2_04_edge", kind, child, parent, prefix="edge")
        _require(edge_id not in self.edges, f"edge_id_taken:{edge_id}")
        self.edges[edge_id] = {
            "edge_id": edge_id, "type": kind, "subtype": subtype, "child": child, "parent": parent,
            "opened_at": int(tick), "opening_transaction": transaction, "closed_at": None, "closing_transaction": None,
            "closing_reason": None, "observed": [], "last_confirmed_at": None}
        self._parent[(kind, child)] = edge_id
        return edge_id

    def _close(self, edge_id: str, *, tick: int, transaction: str, reason: str) -> None:
        edge = self.edges[edge_id]
        _require(edge["closed_at"] is None, f"edge_not_open:{edge_id}")
        edge.update({"closed_at": int(tick), "closing_transaction": transaction, "closing_reason": reason})
        if self._parent.get((edge["type"], edge["child"])) == edge_id:
            del self._parent[(edge["type"], edge["child"])]

    def _close_starved_composites(self, *, tick: int, transaction: str) -> tuple[list[str], list[str]]:
        """Step 4 of the propagation; returns (closed composites, closed edges)."""

        closed_composites: list[str] = []
        closed_edges: list[str] = []
        while True:
            starved = [cid for cid in self.open_composites() if len(self.members(cid)) < 2]
            if not starved:
                return closed_composites, closed_edges
            for cid in starved:
                self.composites[cid].update({"closed_at": int(tick), "closing_transaction": transaction})
                closed_composites.append(cid)
                for edge in self.open_edges():
                    if cid in (edge["child"], edge["parent"]):
                        self._close(edge["edge_id"], tick=tick, transaction=transaction, reason="composite_closed")
                        closed_edges.append(edge["edge_id"])

    def _forget_closed(self) -> None:
        if self.keep_history:
            return
        for edge_id in [eid for eid, e in self.edges.items() if e["closed_at"] is not None]:
            del self.edges[edge_id]
            self.dropped["edges"] += 1
        for cid in [cid for cid, c in self.composites.items() if c["closed_at"] is not None]:
            del self.composites[cid]
            self.dropped["composites"] += 1

    def _apply(self, atom: Mapping[str, Any], *, tick: int, transaction: str, nodes: Mapping[str, str],
               receipt: dict[str, Any]) -> None:
        name = atom.get("atom")
        _require(name in ATOMS, f"atom_unknown:{name}")
        if name == "NOOP":
            return
        if name == "LINK":
            kind, child, parent = str(atom["type"]), str(atom["child"]), str(atom["parent"])
            subtype = str(atom.get("subtype") or SUBTYPES.get(kind, (None,))[0])
            refusal = self.link_refusal(kind, child, parent, nodes)
            _require(refusal is None, f"link_refused:{refusal}")
            _require(subtype in SUBTYPES[kind], f"subtype_unknown:{subtype}")
            receipt["opened"].append(self._open(kind, subtype, child, parent, tick=tick, transaction=transaction))
        elif name == "UNLINK":
            edge_id, reason = str(atom["edge_id"]), str(atom["reason"])
            _require(reason in DECISION_REASONS, f"unlink_reason_unknown:{reason}")
            _require(edge_id in self.edges and self.edges[edge_id]["closed_at"] is None, "unlink_refused:edge_not_open")
            self._close(edge_id, tick=tick, transaction=transaction, reason=reason)
            receipt["closed"].append(edge_id)
        else:
            kind = str(atom["kind"])
            members = sorted(str(m) for m in atom["members"])
            _require(kind in COMPOSITE_KINDS, f"composite_kind_unknown:{kind}")
            _require(len(members) >= 2 and len(set(members)) == len(members), "group_refused:fewer_than_two_members")
            composite = opaque_id(transaction, "p2_04_composite", kind, *members, prefix="composite")
            _require(composite not in self.composites, f"composite_id_taken:{composite}")
            self.composites[composite] = {"composite_id": composite, "kind": kind, "opened_at": int(tick),
                                          "opening_transaction": transaction, "closed_at": None, "closing_transaction": None}
            receipt["composites_opened"].append(composite)
            for member in members:
                refusal = self.link_refusal("part_of", member, composite, nodes)
                _require(refusal is None, f"group_refused:{refusal}")
                receipt["opened"].append(self._open("part_of", "part", member, composite, tick=tick, transaction=transaction))

    def execute(self, program: Sequence[Mapping[str, Any]], *, tick: int, transaction: str,
                nodes: Mapping[str, str]) -> dict[str, Any]:
        """Run ``program`` atomically at ``tick``.  ``nodes``: ``node_states`` of the committed node memory.

        Returns the receipt.  When an atom is refused nothing is written, ``committed`` is False and the receipt
        names the atom and the refusal code.
        """

        _require(int(tick) >= self.tick, "store_tick_went_back")
        receipt: dict[str, Any] = {"tick": int(tick), "transaction_id": transaction, "atoms": len(program), "committed": True,
                                   "failed_atom": None, "code": None, "opened": [], "closed": [], "composites_opened": [],
                                   "composites_closed": []}
        trial = self.copy()
        for index, atom in enumerate(program):
            try:
                trial._apply(atom, tick=int(tick), transaction=transaction, nodes=nodes, receipt=receipt)
            except P2StoreError as error:
                receipt.update({"committed": False, "failed_atom": index, "code": str(error), "opened": [], "closed": [],
                                "composites_opened": []})
                return receipt
        composites, edges = trial._close_starved_composites(tick=int(tick), transaction=transaction)
        receipt["composites_closed"] = composites
        receipt["closed"].extend(edges)
        trial._forget_closed()
        trial.tick = int(tick)
        self.__dict__.update(trial.__dict__)
        return receipt

    def _readmit(self, kind: str, *, tick: int, transaction: str, closed: dict[str, list[str]]) -> None:
        """Step 1 of the propagation for one type: admit the open edges again in the order of their opening."""

        pending = sorted((e for e in self.edges.values() if e["closed_at"] is None and e["type"] == kind),
                         key=lambda e: (e["opened_at"], e["edge_id"]))
        self._parent = {key: eid for key, eid in self._parent.items() if key[0] != kind}  # admitted one by one below
        admitted: dict[tuple[str, str], dict[str, Any]] = {}
        for edge in pending:
            child, parent = edge["child"], edge["parent"]
            if child == parent:
                reason = "endpoints_folded"
            elif (child, parent) in admitted:
                reason = "fold_duplicate"
                kept = admitted[(child, parent)]
                kept["observed"] = sorted({*kept["observed"], *edge["observed"]})
                confirmed = [t for t in (kept["last_confirmed_at"], edge["last_confirmed_at"]) if t is not None]
                kept["last_confirmed_at"] = max(confirmed) if confirmed else None
            elif self._shape_refusal(kind, child, parent) is not None:
                reason = "fold_conflict"
            else:
                self._parent[(kind, child)] = edge["edge_id"]
                admitted[(child, parent)] = edge
                continue
            self._close(edge["edge_id"], tick=tick, transaction=transaction, reason=reason)
            closed[reason].append(edge["edge_id"])

    def propagate(self, events: Sequence[Mapping[str, Any]], *, tick: int, transaction: str,
                  nodes: Mapping[str, str]) -> dict[str, Any]:
        """The deterministic consequences of the node memory's tick (module docstring, "Propagation").

        ``events``: ``node_events`` of the tick; ``nodes``: ``node_states`` of the node memory after the tick.
        Returns the edge IDs closed, by reason, and the composites closed.
        """

        _require(int(tick) >= self.tick, "store_tick_went_back")
        closed: dict[str, list[str]] = {reason: [] for reason in PROPAGATION_REASONS}
        explained: set[str] = set()
        for event in events:
            _require(event.get("kind") in EVENT_KINDS, f"node_event_unknown:{event.get('kind')}")
            if event["kind"] == "fold":
                folded, canonical = str(event["folded"]), str(event["canonical"])
                _require(folded != canonical and not is_composite(folded), f"fold_invalid:{folded}")
                self.alias[folded] = canonical
                explained.add(folded)
                touched = set()
                for edge in self.edges.values():  # not through the index: its keys name the child
                    if edge["closed_at"] is None and folded in (edge["child"], edge["parent"]):
                        edge["child"] = canonical if edge["child"] == folded else edge["child"]
                        edge["parent"] = canonical if edge["parent"] == folded else edge["parent"]
                        touched.add(edge["type"])
                for kind in sorted(touched):
                    self._readmit(kind, tick=int(tick), transaction=transaction, closed=closed)
            else:
                record = str(event["closed"])
                explained.add(record)
                for edge in self.open_edges():
                    if record in (edge["child"], edge["parent"]):
                        self._close(edge["edge_id"], tick=int(tick), transaction=transaction, reason="endpoint_split")
                        closed["endpoint_split"].append(edge["edge_id"])
        for edge in self.open_edges():
            ends = [end for end in (edge["child"], edge["parent"]) if not is_composite(end)]
            missing = [end for end in ends if end not in nodes]
            _require(not missing, f"edge_endpoint_not_in_memory:{missing[0] if missing else ''}")
            if edge["type"] == "on" and any(nodes[end] == RETRACTED for end in ends):
                self._close(edge["edge_id"], tick=int(tick), transaction=transaction, reason="endpoint_retracted")
                closed["endpoint_retracted"].append(edge["edge_id"])
        composites, edges = self._close_starved_composites(tick=int(tick), transaction=transaction)
        closed["composite_closed"].extend(edges)
        self._forget_closed()
        self.tick = int(tick)
        return {"tick": int(tick), "transaction_id": transaction, "closed": {k: v for k, v in closed.items() if v},
                "composites_closed": composites}

    def confirm(self, tick: int, observed: Iterable[tuple[str, str, str]]) -> int:
        """Note that the pair evidence showed (type, child, parent) at ``tick`` on the open edges that join them."""

        hits = 0
        wanted = {(str(k), str(c), str(p)) for k, c, p in observed}
        for edge in self.open_edges():
            if (edge["type"], edge["child"], edge["parent"]) in wanted:
                if not edge["observed"] or edge["observed"][-1] != int(tick):
                    edge["observed"].append(int(tick))
                edge["last_confirmed_at"] = int(tick)
                hits += 1
        return hits

    # -- invariants, export, digest ----------------------------------------------------------------------------

    def violations(self, nodes: Mapping[str, str]) -> list[str]:
        """Broken invariants as short codes; a well-formed store returns an empty list."""

        found: list[str] = []
        for edge in self.edges.values():
            eid = edge["edge_id"]
            if edge["type"] not in EDGE_TYPES or edge["subtype"] not in SUBTYPES.get(edge["type"], ()):
                found.append(f"edge_type_invalid:{eid}")
            if not edge["opening_transaction"] or int(edge["opened_at"]) < 0:
                found.append(f"edge_opening_invalid:{eid}")
            if edge["closed_at"] is None:
                if edge["child"] == edge["parent"]:  # a closed edge keeps its ends: endpoints_folded names one twice
                    found.append(f"edge_to_itself:{eid}")
                if edge["closing_transaction"] is not None or edge["closing_reason"] is not None:
                    found.append(f"open_edge_with_closing_fields:{eid}")
                for end in (edge["child"], edge["parent"]):
                    if is_composite(end):
                        if end not in self.composites or self.composites[end]["closed_at"] is not None:
                            found.append(f"open_edge_at_closed_composite:{eid}")
                    elif end not in nodes:
                        found.append(f"open_edge_at_missing_record:{eid}")
                    elif edge["type"] == "on" and nodes[end] == RETRACTED:
                        found.append(f"on_edge_at_retracted_record:{eid}")
            elif not edge["closing_transaction"] or not edge["closing_reason"] or edge["closed_at"] < edge["opened_at"]:
                found.append(f"closed_edge_fields_invalid:{eid}")
        scan = [e for e in self.edges.values() if e["closed_at"] is None]
        if sorted(e["edge_id"] for e in scan) != sorted(self._parent.values()):
            found.append("open_edge_index_differs")  # also the case of two open parents of one type
        for kind in EDGE_TYPES:
            parents = Counter(e["child"] for e in scan if e["type"] == kind)
            found.extend(f"two_open_parents:{kind}:{child}" for child, count in sorted(parents.items()) if count > 1)
            if any(count > 1 for count in parents.values()):
                continue  # the chain walks below assume one parent per child
            for child in sorted(parents):
                depth = self._depth_above(kind, child)
                if depth is None:
                    found.append(f"cycle:{kind}:{child}")
                elif kind == "part_of" and depth > PART_OF_MAX_DEPTH:
                    found.append(f"part_of_too_deep:{child}")
        for cid, composite in self.composites.items():
            members = len(self.members(cid))
            if composite["closed_at"] is None and members < 2:
                found.append(f"open_composite_with_fewer_than_two_members:{cid}")
            if composite["closed_at"] is not None and members:
                found.append(f"closed_composite_with_members:{cid}")
        return sorted(found)

    def export(self, tick: int) -> dict[str, Any]:
        """The per-frame graph rows a reader gets beside the entity tokens (Section 5 item 6)."""

        return {"tick": int(tick),
                "edges": [{"child": e["child"], "parent": e["parent"], "type": e["type"], "subtype": e["subtype"],
                           "age": int(tick) - int(e["opened_at"])} for e in self.open_edges()],
                "composites": [{"composite_id": cid, "kind": self.composites[cid]["kind"], "members": self.members(cid)}
                               for cid in self.open_composites()]}

    def to_json(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "keep_history": self.keep_history, "tick": self.tick,
                "edges": [self.edges[eid] for eid in sorted(self.edges)],
                "composites": [self.composites[cid] for cid in sorted(self.composites)],
                "alias": dict(sorted(self.alias.items())), "dropped": dict(self.dropped)}

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "EdgeStore":
        _require(payload.get("schema_version") == SCHEMA_VERSION, "store_schema_differs")
        store = cls(keep_history=bool(payload["keep_history"]))
        store.tick = int(payload["tick"])
        store.edges = {str(e["edge_id"]): copy.deepcopy(dict(e)) for e in payload["edges"]}
        store.composites = {str(c["composite_id"]): copy.deepcopy(dict(c)) for c in payload["composites"]}
        store.alias = {str(k): str(v) for k, v in payload["alias"].items()}
        store.dropped = {name: int(payload["dropped"][name]) for name in ("edges", "composites")}
        for edge in store.edges.values():
            if edge["closed_at"] is None:
                _require((edge["type"], edge["child"]) not in store._parent, f"two_open_parents:{edge['child']}")
                store._parent[(edge["type"], edge["child"])] = edge["edge_id"]
        return store

    def digest(self) -> str:
        """SHA-256 of the store in canonical JSON (sorted keys, no spaces)."""

        return hashlib.sha256(json.dumps(self.to_json(), sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def size(self) -> dict[str, Any]:
        """Edges, composites and bytes (canonical JSON), reported per run (Section 6 item 4)."""

        encoded = [len(json.dumps(e, sort_keys=True, separators=(",", ":")).encode("utf-8")) for e in self.edges.values()]
        return {"edges_open": len(self.open_edges()), "edges_closed": len(self.closed_edges()),
                "composites_open": len(self.open_composites()),
                "composites_closed": len(self.composites) - len(self.open_composites()),
                "edge_bytes": sum(encoded), "bytes_per_edge": sum(encoded) / len(encoded) if encoded else None,
                "dropped": dict(self.dropped)}


__all__ = [
    "ATOMS", "COMPOSITE_KINDS", "COMPOSITE_PREFIX", "DECISION_REASONS", "EDGE_TYPES", "EVENT_KINDS", "EdgeStore",
    "NODE_STATES", "P2StoreError", "PART_OF_MAX_DEPTH", "PROPAGATION_REASONS", "SCHEMA_VERSION", "SUBTYPES", "is_composite",
    "node_events", "node_states", "transaction_id",
]
