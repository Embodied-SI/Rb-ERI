"""P2-04-0 (P2-04-P Section 7 item 3, second bullet): the fold and compose oracles of the SAM 2.1 front end.

Two closed-loop replays of the frozen memory, both reading private labels, compared with the frozen replay.  They
bound what composition can add before anything is trained (Section 1 item 7): under instance truth, collapsing
same-instance pieces and folding them give the same object view unless keeping them apart changes what the runner
does next.

Piece pair.  Two records with the same strict-majority in-scope instance X that each hold a fragment labelled X from
one common frame.  (Two same-majority records that never share a frame are views of X at different times: an identity
error, P2-03b's MERGE, and no piece pair.)  Pieces of X: a connected component of piece pairs.

- **fold.**  At every deduplication tick, after the frozen deduplication, each component is merged into its earliest
  record with the P2-02 oracle MERGE (``p2_02_oracle.merge_fields``, the frozen deduplication's field rules), and the
  runner continues from the repaired memory.  This is P2-02's variant OM restricted to pieces.
- **compose.**  The same records are kept apart.  A pair is exempt from the frozen deduplication when it is a piece
  pair or already belongs to one composite; nothing else in the runner changes.  The exemption is a filter around
  ``lean_memory._dedup_pair_candidates`` installed by the job, as the P2 observer is installed around the teacher:
  no frozen byte changes, and every pair that survives the filter is decided by the frozen tests.
  - The deduplication of tick t runs inside the runner step, before the teacher labels frame t.  ``ahead`` gives the
    filter the labels of that frame's fragments (the job computes them with the frozen functions).
  - Bridge rule.  The frozen deduplication folds pairs in cosine order, so a third record c that passes its tests
    with two members of one composite would merge them through c.  Such a c keeps none of its pairs with that
    composite.  A fold that still joins two members (through a longer chain) is counted, ``bridged_folds``.
  - A record that absorbs a member by a fold becomes a member.
- **Object view of compose.**  For scoring only, each composite is collapsed into its earliest record with the same
  ``merge_fields``, so compose and fold differ in what the runner did, not in how a merged record's fields are built.
  The node memory is not touched.  (Section 5 item 2 gives a composite the union of its members' geometry; that is
  the Stage A schema, and it would add a second difference here.)

Example.  At tick 7 a television yields a screen mask bound to e1 and a stand mask born as e2; both are labelled
``Television|2|1``.  Frozen: at tick 10 the deduplication folds e2 into e1 if their descriptors and boxes pass; from
then on one record takes one of the two masks per frame and the other mask births again.  fold: e2 is merged into e1
at tick 10 whatever the tests say.  compose: e1 and e2 are never folded, each keeps binding its own mask, and the
object view scores them as one node.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from identity_revision import p2_02_errors as errors
from identity_revision import p2_02_oracle as oracle
from vsmt import lean_memory as lm

SCHEMA_VERSION = "p2-04-compose-v1"
VARIANTS = ("frozen", "fold", "compose")
FOLD_TRANSACTION = "p2_04_fold"
VIEW_TRANSACTION = "p2_04_object_view"

IndexPair = tuple[int, int]


class P2ComposeError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2ComposeError(code)


# --------------------------------------------------------------------------
# pieces on the ledger, and fold
# --------------------------------------------------------------------------

def piece_components(ledger: errors.IdentityLedger) -> dict[str, list[list[str]]]:
    """In-scope instance -> its components of piece pairs (two or more records, earliest evidence first)."""

    out: dict[str, list[list[str]]] = {}
    for instance in sorted(k for k in ledger.carriers if errors.in_scope_instance(k)):
        lineages = sorted(ledger.carriers_of(instance), key=lambda rid: oracle.lineage_start(ledger, rid))
        if len(lineages) < 2:
            continue
        frames = {rid: {digest for digest, labels in ledger.records[rid].frames.items() if instance in labels}
                  for rid in lineages}
        pairs = [(a, b) for n, a in enumerate(lineages) for b in lineages[n + 1:] if frames[a] & frames[b]]
        components = oracle._components(lineages, pairs)
        if components:
            out[instance] = components
    return out


def fold_repair(memory: Mapping[str, Any], ledger: errors.IdentityLedger) -> dict[str, Any]:
    """Merge every piece component at the current tick (the ledger must have applied this tick's log record).

    Returns ``{"memory", "edits", "journal"}`` in the shape of ``p2_02_oracle.repair``: the repaired, sealed memory
    (the input object when nothing changed), the ledger edits (already applied; ``analyse_run`` replays them) and the
    journal.
    """

    tick = int(memory["tick"])
    _require(ledger.last_tick == tick, "ledger_not_at_memory_tick")
    components = piece_components(ledger)
    if not components:
        return {"memory": memory, "edits": [], "journal": []}
    transaction_id = oracle.oracle_transaction_id(memory, variant=FOLD_TRANSACTION)
    entities = {str(e["entity_id"]): e for e in memory["entities"]}
    changed: dict[str, dict[str, Any]] = {}
    removed: set[str] = set()
    edits: list[dict[str, Any]] = []
    journal: list[dict[str, Any]] = []
    for instance, groups in components.items():
        for members in groups:
            _require(all(m in entities for m in members), f"piece_record_not_in_memory:{instance}")
            canonical_id, sources = members[0], members[1:]
            survivor = lm._entity_for_write(entities[canonical_id])
            rank = oracle.STATE_RANK[str(survivor["state"])]
            for source_id in sources:
                source = entities[source_id]
                rank = min(rank, oracle.STATE_RANK[str(source["state"])])
                oracle.merge_fields(survivor, source, tick=tick, transaction_id=transaction_id, state=lm.ENTITY_STATES[rank])
                removed.add(source_id)
            changed[canonical_id] = survivor
            ledger.apply_merge(tick, canonical_id, sources)
            edits.append({"kind": "merge", "canonical": canonical_id, "sources": list(sources)})
            journal.append({"tick": tick, "kind": "merge", "instance": instance, "canonical": canonical_id,
                            "sources": list(sources), "symptoms": []})
    merged = {**entities, **changed}
    return {"memory": oracle._sealed_like(memory, [merged[i] for i in sorted(merged) if i not in removed]),
            "edits": edits, "journal": journal}


# --------------------------------------------------------------------------
# compose: composites and the deduplication exemption
# --------------------------------------------------------------------------

class Composites:
    """Which records belong to one composite: a union-find whose root is the smallest record ID."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def copy(self) -> "Composites":
        other = Composites()
        other.parent = dict(self.parent)
        return other

    def find(self, record: str) -> str:
        record = str(record)
        if record not in self.parent:
            return record
        root = record
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[record] != root:
            self.parent[record], record = root, self.parent[record]
        return root

    def union(self, a: str, b: str) -> None:
        a, b = str(a), str(b)
        self.parent.setdefault(a, a)
        self.parent.setdefault(b, b)
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def group_of(self, record: str) -> str | None:
        """The composite's root, or None for a record in no composite."""

        return self.find(record) if str(record) in self.parent else None

    def same(self, a: str, b: str) -> bool:
        return str(a) in self.parent and str(b) in self.parent and self.find(a) == self.find(b)

    def live_groups(self, live_ids: Sequence[str]) -> dict[str, list[str]]:
        """Root -> the members among ``live_ids`` (sorted), for composites with two or more of them."""

        groups: dict[str, list[str]] = {}
        for record in sorted(str(i) for i in live_ids):
            if record in self.parent:
                groups.setdefault(self.find(record), []).append(record)
        return {root: members for root, members in sorted(groups.items()) if len(members) >= 2}


def entity_view(entity: Mapping[str, Any], labels: Mapping[str, str | None],
                ahead: Callable[[str], str | None] | None = None) -> tuple[str | None, frozenset[str]]:
    """(strict-majority label, frames in which the entity holds a fragment of that label), from its own evidence.

    ``labels`` is the teacher's evidence map; a key it does not hold yet (the frame being committed) is asked from
    ``ahead``.
    """

    counts: dict[str, int] = {}
    by_frame: dict[str, set[str]] = {}
    for item in entity["evidence"]:
        digest = str(item["frame_digest"])
        key = errors.evidence_key(digest, str(item["fragment_id"]))
        if key in labels:
            label = labels[key]
        else:
            _require(ahead is not None, f"label_missing:{key}")
            label = ahead(key)
        if label is not None:
            counts[label] = counts.get(label, 0) + 1
            by_frame.setdefault(label, set()).add(digest)
    majority = errors.strict_majority(counts)
    return majority, frozenset(by_frame.get(majority, ()) if majority is not None else ())


def filter_pairs(entities: Sequence[Mapping[str, Any]], pairs: Sequence[IndexPair], *, composites: Composites,
                 labels: Mapping[str, str | None], ahead: Callable[[str], str | None] | None = None) -> dict[str, Any]:
    """The frozen prefilter's index pairs without the exempt ones (module docstring, compose).

    Piece pairs found here are joined in ``composites``.  Returns ``{"kept", "exempt", "bridge"}``: the index pairs
    left to the frozen tests, and the entity-ID pairs dropped as members of one composite or by the bridge rule.
    """

    ids = [str(e["entity_id"]) for e in entities]
    views: dict[int, tuple[str | None, frozenset[str]]] = {}

    def view(index: int) -> tuple[str | None, frozenset[str]]:
        if index not in views:
            views[index] = entity_view(entities[index], labels, ahead)
        return views[index]

    exempt: list[tuple[str, str]] = []
    rest: list[IndexPair] = []
    for i, j in pairs:
        a, b = ids[i], ids[j]
        if not composites.same(a, b):
            (major_a, frames_a), (major_b, frames_b) = view(i), view(j)
            if major_a is not None and major_a == major_b and errors.in_scope_instance(major_a) and frames_a & frames_b:
                composites.union(a, b)
        if composites.same(a, b):
            exempt.append((a, b))
        else:
            rest.append((i, j))
    touched: dict[tuple[str, str], set[str]] = {}
    for i, j in rest:
        for record, other in ((ids[i], ids[j]), (ids[j], ids[i])):
            group = composites.group_of(other)
            if group is not None:
                touched.setdefault((record, group), set()).add(other)
    kept: list[IndexPair] = []
    bridge: list[tuple[str, str]] = []
    for i, j in rest:
        a, b = ids[i], ids[j]
        group_a, group_b = composites.group_of(a), composites.group_of(b)
        bridges = (group_b is not None and len(touched[(a, group_b)]) >= 2) \
            or (group_a is not None and len(touched[(b, group_a)]) >= 2)
        if bridges:
            bridge.append((a, b))
        else:
            kept.append((i, j))
    return {"kept": kept, "exempt": exempt, "bridge": bridge}


def install_dedup_filter(memory_module: Any, decide: Callable[[Sequence[Mapping[str, Any]], list[IndexPair]], list[IndexPair]]
                         ) -> Callable[[], None]:
    """Wrap ``memory_module._dedup_pair_candidates`` (looked up as a module global by ``_apply_dedup``) so that
    ``decide(entities, pairs)`` chooses which of the frozen prefilter's pairs reach the frozen tests.  Returns a
    function that restores the original."""

    original = memory_module._dedup_pair_candidates
    _require(getattr(original, "p2_04_filter", None) is None, "dedup_filter_already_installed")

    def filtered(entities: Sequence[Mapping[str, Any]], policy: Mapping[str, Any]) -> list[IndexPair]:
        return decide(entities, original(entities, policy))

    filtered.p2_04_filter = True  # type: ignore[attr-defined]
    memory_module._dedup_pair_candidates = filtered

    def restore() -> None:
        memory_module._dedup_pair_candidates = original

    return restore


def frame_unions(composites: Composites, log_record: Mapping[str, Any], ledger: errors.IdentityLedger) -> dict[str, int]:
    """After the ledger applied a tick: pass membership through the tick's folds, then join the tick's piece records.

    ``bridged_folds``: folds whose two records were already members of one composite.
    """

    digest = str(log_record["frame_digest"])
    counts = {"bridged_folds": 0, "members_by_fold": 0, "piece_unions": 0}
    for fold in log_record["post_maintenance"]["dedup"]:
        canonical, folded = str(fold["canonical_entity_id"]), str(fold["folded_entity_id"])
        if composites.same(canonical, folded):
            counts["bridged_folds"] += 1
        elif composites.group_of(folded) is not None:
            composites.union(canonical, folded)
            counts["members_by_fold"] += 1
    owners: dict[str, set[str]] = {}
    for op in log_record["operations"]:
        if op["atom"] not in errors.FRAGMENT_ATOMS:
            continue
        key = errors.evidence_key(digest, str(op["fragment_id"]))
        label = ledger.labels.get(key)
        owner = ledger.owner(key)
        if errors.in_scope_instance(label) and owner is not None and ledger.majority_of(owner) == label:
            owners.setdefault(label, set()).add(owner)
    for label, records in sorted(owners.items()):
        members = sorted(records)
        for other in members[1:]:
            if not composites.same(members[0], other):
                composites.union(members[0], other)
                counts["piece_unions"] += 1
    return counts


# --------------------------------------------------------------------------
# the object view of compose
# --------------------------------------------------------------------------

def _first_opened(entity: Mapping[str, Any]) -> tuple[int, str]:
    return (int(entity["versions"][0]["opened_at"]), str(entity["entity_id"]))


def object_view(memory: Mapping[str, Any], composites: Composites) -> tuple[Mapping[str, Any], dict[str, str]]:
    """The memory with every composite collapsed into its earliest record, and member -> that record.

    Returns the input memory itself when no composite has two live members.  Canonical: the member whose first
    version opened first (ties to the smaller ID), the frozen deduplication's rule.
    """

    entities = {str(e["entity_id"]): e for e in memory["entities"]}
    groups = composites.live_groups(list(entities))
    if not groups:
        return memory, {}
    tick = int(memory["tick"])
    transaction_id = oracle.oracle_transaction_id(memory, variant=VIEW_TRANSACTION)
    changed: dict[str, dict[str, Any]] = {}
    node_of: dict[str, str] = {}
    removed: set[str] = set()
    for members in groups.values():
        ordered = sorted((entities[m] for m in members), key=_first_opened)
        survivor = lm._entity_for_write(ordered[0])
        canonical_id = str(survivor["entity_id"])
        rank = oracle.STATE_RANK[str(survivor["state"])]
        for source in ordered[1:]:
            rank = min(rank, oracle.STATE_RANK[str(source["state"])])
            oracle.merge_fields(survivor, source, tick=tick, transaction_id=transaction_id, state=lm.ENTITY_STATES[rank])
            removed.add(str(source["entity_id"]))
        changed[canonical_id] = survivor
        for member in members:
            node_of[member] = canonical_id
    merged = {**entities, **changed}
    return oracle._sealed_like(memory, [merged[i] for i in sorted(merged) if i not in removed]), node_of


def object_contingency(ledger: errors.IdentityLedger, composites: Composites) -> dict[str, dict[str, int]]:
    """``ledger.contingency()`` with the rows of one composite summed (the object view's record-instance table)."""

    out: dict[str, dict[str, int]] = {}
    for record, counts in ledger.contingency().items():
        row = out.setdefault(composites.find(record), {})
        for label, count in counts.items():
            row[label] = row.get(label, 0) + int(count)
    return dict(sorted(out.items()))


__all__ = [
    "Composites", "FOLD_TRANSACTION", "P2ComposeError", "SCHEMA_VERSION", "VARIANTS", "VIEW_TRANSACTION", "entity_view",
    "filter_pairs", "fold_repair", "frame_unions", "install_dedup_filter", "object_contingency", "object_view",
    "piece_components",
]
