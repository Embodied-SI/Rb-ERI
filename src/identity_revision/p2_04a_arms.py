"""P2-04-1, Stage A (P2-04-P Section 5 item 7 and Section 6 item 5): the decisions of each arm on the sealed ``on``
rows, the edge program they select, and the persistence filter of the ``persist`` arm.

Planned: reviewed by the user before any run (D-059).  Pure functions: no file is read, nothing is executed here.
``decide`` reads sealed rows and, by arm, a scorer's probabilities or the teacher's labels; ``select`` turns the
accepted rows into one program for ``EdgeStore.execute``.

Arms that store edges (``none``, ``derived`` and ``O-E`` store nothing and are computed by the evaluation):

=========  =========  ===========  =======  =====================================================================
arm        LINK       UNLINK       history  role (Section 6 item 5)
=========  =========  ===========  =======  =====================================================================
observe    none       none         kept     integrity: every candidate refused, the store stays empty
rule       rule       rule         kept     rule control; the rollout of the harvest round r0 (proposed)
LinkOnly   learned    none         kept     counterfactual of the edge lifecycle: edges close only by propagation
persist    rule       persistence  kept     mechanism adapter of PredictiveGraphs (unofficial, mechanism only)
learned    learned    learned      kept     method
NoVersion  learned    learned      dropped  ablation: closed edges are deleted
T-E        teacher    teacher      kept     public ceiling: the teacher's labels on the public candidates
=========  =========  ===========  =======  =====================================================================

Acceptance and order.

- LINK ``rule``: rows whose ``scores.top_test`` holds (the approved ``derived`` variant ``on.top``), for
  ``part_of_link`` rows ``scores.box_test`` (``part_of.box``); one parent per child and type, the smallest parent box
  volume first, ties to the smaller candidate ID (ruling R1).
- LINK ``learned``: probability >= 0.5; the highest probability first.
- LINK ``teacher``: positive labels; the smallest ``scores.rank`` first.
- UNLINK ``rule``: every unlink row.  ``learned``: probability >= 0.5.  ``teacher``: positive labels.
- Row types without a trained head (``rule_types``; check 5 leaves an edge type to the rule when T-E has no room over
  ``rule`` on it): a ``learned`` decision takes the ``rule`` decision for those rows, LINK and UNLINK alike, and the
  scorer is not asked about them.
- UNLINK ``persistence``: ``persistence_step`` below; it closes any open ``on`` edge whose log-odds fall below 0,
  with or without an unlink row (the adapter's own mechanism, not a decision on candidates).  It follows ``on`` edges
  only, so the ``persist`` arm closes no ``part_of`` edge (a static relation; implementer's reading).

Selection (``select``).  All accepted UNLINKs come first.  Accepted LINK rows are then taken in order, each on a
working copy of the store: a row that ``replaces`` an edge is skipped unless that edge is closed in this program; a
row is skipped when its child was linked earlier in the program by an edge of the same type or the store would
refuse it (a cycle).  A closing whose child is linked again in the same program by an edge of the same type gets the
reason ``relink``; otherwise the first reason of its row (``persistence`` in the ``persist`` arm).  Edge types do not
interact: the store refuses per type, and a child may take one edge of each type in one program.

Persistence filter (``persist``).  Each open ``on`` edge carries log-odds L, starting at ``initial_log_odds``.  At a
repair tick, with d frames since the previous tick (or since the opening), n ticks with an ``on`` observation of
the pair and m contradicting frames of its unlink row (``frames_away`` + ``frames_parent_without_child``)::

    L <- L - decay_per_frame * d + confirmation_gain * n - contradiction_weight * m;   close when L < 0.

The four parameters are fitted on the training houses only (``fit_persistence``), with the first paper's ELU-P fit
functions, from counts taken while the ``rule`` arm rolls out (``PersistenceCounter``):

- ``initial_log_odds``: logit of the share of opened edges that were true at their opening;
- ``decay_per_frame``: -log(1 - h), h = true edges that became false per frame an open edge was true;
- ``confirmation_gain``: log of (confirming ticks per frame while true) / (the same while false);
- ``contradiction_weight``: log of (contradicting frames per frame while false) / (the same while true).

Degenerate counts are refused, not clamped.  This is a mechanism adapter in the manner of the first paper's ELU-P
arm: a per-edge survival belief with a time decay and evidence updates.  It copies no code, constant or text of
PredictiveGraphs and is not a reproduction of it.

Example.  Rows of tick 60: unlink of e1 (mug -> table, reason ``seen_away``), link mug -> desk (``replaces`` e1,
``top_test`` true), link pen -> desk (``top_test`` false).  ``rule``: the program is
``[UNLINK e1 (relink), LINK on mug -> desk]``.  ``LinkOnly`` with a scorer that likes both link rows: UNLINK is not
in its vocabulary, so mug -> desk is skipped (``replaced_edge_open``) and the program is ``[LINK on pen -> desk]``.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from identity_revision import p2_04a_candidates as cand
from identity_revision import p2_04a_store as stores
from vsmt import lean_controls

SCHEMA_VERSION = "p2-04a-arms-v1"
ARMS: dict[str, dict[str, Any]] = {
    "observe": {"link": "none", "unlink": "none", "keep_history": True},
    "rule": {"link": "rule", "unlink": "rule", "keep_history": True},
    "LinkOnly": {"link": "learned", "unlink": "none", "keep_history": True},
    "persist": {"link": "rule", "unlink": "persistence", "keep_history": True},
    "learned": {"link": "learned", "unlink": "learned", "keep_history": True},
    "NoVersion": {"link": "learned", "unlink": "learned", "keep_history": False},
    "T-E": {"link": "teacher", "unlink": "teacher", "keep_history": True},
}
EVALUATED_ONLY = ("none", "derived", "O-E")
ACCEPT_PROBABILITY = 0.5
PERSISTENCE_CLOSE_BELOW = 0.0
PERSISTENCE_PARAMETERS = ("initial_log_odds", "decay_per_frame", "confirmation_gain", "contradiction_weight")
PERSISTENCE_COUNTS = ("opened", "opened_true", "true_frames", "true_to_false", "false_frames", "confirm_true",
                      "confirm_false", "contradict_true", "contradict_false")
ON_SUBTYPE = "support"
#: Link row type -> the edge it opens (type, subtype) and the ``scores`` key of the ``rule`` arm's test.
LINK_OF = {"on_link": {"type": "on", "subtype": ON_SUBTYPE, "rule_test": "top_test"},
           "part_of_link": {"type": "part_of", "subtype": "part", "rule_test": "box_test"}}

Scorer = Callable[[Sequence[Mapping[str, Any]]], Mapping[str, float]]


class P2EdgeArmsError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2EdgeArmsError(code)


def needs(arm: str) -> dict[str, bool]:
    """What the arm reads beside the sealed rows."""

    _require(arm in ARMS, f"arm_unknown:{arm}")
    modes = (ARMS[arm]["link"], ARMS[arm]["unlink"])
    return {"scorer": "learned" in modes, "labels": "teacher" in modes, "persistence": "persistence" in modes}


def contradictions(row: Mapping[str, Any]) -> int:
    """The contradicting frames an unlink row carries."""

    return int(row["scores"]["frames_away"]) + int(row["scores"]["frames_parent_without_child"])


# --------------------------------------------------------------------------
# the persistence filter
# --------------------------------------------------------------------------

def persistence_step(state: Mapping[str, float], open_edges: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]],
                     confirmed: Mapping[str, int], *, tick: int, previous_tick: int, parameters: Mapping[str, float]
                     ) -> dict[str, Any]:
    """One repair tick of the filter.  ``confirmed``: edge ID -> ticks with an ``on`` observation since
    ``previous_tick``.  Returns the log-odds of the edges that stay open and the IDs of those to close."""

    _require(set(parameters) == set(PERSISTENCE_PARAMETERS), "persistence_parameters_differ")
    _require(all(float(parameters[name]) >= 0.0 for name in PERSISTENCE_PARAMETERS[1:]), "persistence_parameter_negative")
    against = {row["edge_id"]: contradictions(row) for row in rows if row["type"] in cand.UNLINK_TYPES}
    kept: dict[str, float] = {}
    close: list[str] = []
    for edge in open_edges:
        edge_id = edge["edge_id"]
        frames = int(tick) - max(int(previous_tick), int(edge["opened_at"]))
        value = (float(state.get(edge_id, parameters["initial_log_odds"])) - float(parameters["decay_per_frame"]) * frames
                 + float(parameters["confirmation_gain"]) * int(confirmed.get(edge_id, 0))
                 - float(parameters["contradiction_weight"]) * against.get(edge_id, 0))
        if value < PERSISTENCE_CLOSE_BELOW:
            close.append(edge_id)
        else:
            kept[edge_id] = value
    return {"state": kept, "close": sorted(close)}


class PersistenceCounter:
    """The counts ``fit_persistence`` needs, taken at each repair tick of a labelled rollout, before the decisions."""

    def __init__(self) -> None:
        self.counts = {name: 0 for name in PERSISTENCE_COUNTS}
        self.was_true: dict[str, bool] = {}

    def opened(self, edge_id: str, true: bool) -> None:
        self.counts["opened"] += 1
        self.counts["opened_true"] += int(true)
        self.was_true[edge_id] = bool(true)

    def tick(self, open_edges: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]], confirmed: Mapping[str, int],
             true_now: Mapping[str, bool], *, tick: int, previous_tick: int) -> None:
        """``true_now``: edge ID -> whether the edge metric would call the open edge true at this tick.  The period
        is counted under the edge's status at its start."""

        against = {row["edge_id"]: contradictions(row) for row in rows if row["type"] in cand.UNLINK_TYPES}
        for edge in open_edges:
            edge_id = edge["edge_id"]
            _require(edge_id in self.was_true and edge_id in true_now, f"persistence_edge_not_followed:{edge_id}")
            frames = int(tick) - max(int(previous_tick), int(edge["opened_at"]))
            side = "true" if self.was_true[edge_id] else "false"
            self.counts[f"{side}_frames"] += frames
            self.counts[f"confirm_{side}"] += int(confirmed.get(edge_id, 0))
            self.counts[f"contradict_{side}"] += against.get(edge_id, 0)
            self.counts["true_to_false"] += int(self.was_true[edge_id] and not true_now[edge_id])
            self.was_true[edge_id] = bool(true_now[edge_id])


def add_persistence_counts(total: dict[str, int], counts: Mapping[str, int]) -> dict[str, int]:
    _require(set(counts) == set(PERSISTENCE_COUNTS), "persistence_counts_differ")
    for name in PERSISTENCE_COUNTS:
        total[name] = int(total.get(name, 0)) + int(counts[name])
    return total


def fit_persistence(counts: Mapping[str, int], *, split: str) -> dict[str, Any]:
    """The four parameters from counts summed over the training houses (see the module docstring)."""

    _require(split == "train", f"persistence_fit_split_not_train:{split}")
    _require(set(counts) == set(PERSISTENCE_COUNTS), "persistence_counts_differ")
    fits = {
        "initial_log_odds": lean_controls.fit_initial_log_odds(in_place_object_frames=counts["opened_true"],
                                                               object_frames=counts["opened"]),
        "decay_per_frame": lean_controls.fit_persistence_log_decay(intervention_events=counts["true_to_false"],
                                                                   object_ticks=counts["true_frames"]),
        "confirmation_gain": lean_controls.fit_match_gain(hit_frames=counts["confirm_true"], hit_total=counts["true_frames"],
                                                          false_frames=counts["confirm_false"], false_total=counts["false_frames"]),
        "contradiction_weight": lean_controls.fit_match_gain(hit_frames=counts["contradict_false"], hit_total=counts["false_frames"],
                                                             false_frames=counts["contradict_true"], false_total=counts["true_frames"]),
    }
    return {"schema_version": SCHEMA_VERSION, "split": split, "counts": {name: int(counts[name]) for name in PERSISTENCE_COUNTS},
            "fits": fits, "parameters": {name: float(fits[name]["value"]) for name in PERSISTENCE_PARAMETERS},
            "close_below": PERSISTENCE_CLOSE_BELOW}


# --------------------------------------------------------------------------
# decisions and the program
# --------------------------------------------------------------------------

def _accept(mode: str, rows: Sequence[Mapping[str, Any]], *, probabilities: Mapping[str, float] | None,
            labels: Mapping[str, Mapping[str, Any]] | None, link: bool) -> dict[str, tuple]:
    """Candidate ID -> sort key (smaller first) of the accepted rows."""

    out: dict[str, tuple] = {}
    for row in rows:
        cid = row["candidate_id"]
        if mode == "rule":
            if not link or row["scores"][LINK_OF[row["type"]]["rule_test"]]:
                out[cid] = (float(row["scores"]["parent_volume_m3"]),) if link else (0.0,)
        elif mode == "learned":
            _require(probabilities is not None and cid in probabilities, f"probability_missing:{cid}")
            if float(probabilities[cid]) >= ACCEPT_PROBABILITY:
                out[cid] = (-float(probabilities[cid]),)
        elif mode == "teacher":
            _require(labels is not None and cid in labels, f"label_missing:{cid}")
            if labels[cid]["positive"]:
                out[cid] = (float(row["scores"]["rank"]),) if link else (0.0,)
        else:
            _require(mode in ("none", "persistence"), f"decision_unknown:{mode}")
    return out


def decide(arm: str, rows: Sequence[Mapping[str, Any]], *, scorer: Scorer | None = None,
           labels: Mapping[str, Mapping[str, Any]] | None = None, close: Sequence[str] | None = None,
           rule_types: Sequence[str] = ()) -> dict[str, Any]:
    """The arm's accepted rows.  ``close``: the edge IDs ``persistence_step`` closes (the ``persist`` arm only);
    ``rule_types``: row types a ``learned`` decision leaves to the rule (module docstring).

    Returns ``{"link": {candidate_id: key}, "unlink": {edge_id: reason or None}, "probabilities": {...}}``; a reason
    of None means the row's own first reason.
    """

    required = needs(arm)
    _require(not required["scorer"] or scorer is not None, "learned_arm_needs_a_scorer")
    _require(not required["labels"] or labels is not None, "teacher_arm_needs_labels")
    _require(required["persistence"] == (close is not None), "persistence_closings_only_for_persist")
    _require(set(rule_types) <= set(cand.TYPES), "rule_types_unknown")
    spec = ARMS[arm]
    scored = [row for row in rows if row["type"] not in rule_types]
    probabilities = {str(k): float(v) for k, v in scorer(scored).items()} if required["scorer"] and scored else {}

    def accept(mode: str, chosen: Sequence[Mapping[str, Any]], link: bool) -> dict[str, tuple]:
        if mode != "learned":
            return _accept(mode, chosen, probabilities=probabilities, labels=labels, link=link)
        return {**_accept("learned", [row for row in chosen if row["type"] not in rule_types], probabilities=probabilities,
                          labels=labels, link=link),
                **_accept("rule", [row for row in chosen if row["type"] in rule_types], probabilities=None, labels=None,
                          link=link)}

    accepted = accept(spec["link"], [row for row in rows if row["type"] in cand.LINK_TYPES], True)
    if spec["unlink"] == "persistence":
        closing: dict[str, str | None] = {edge_id: "persistence" for edge_id in close or ()}
    else:
        unlinks = [row for row in rows if row["type"] in cand.UNLINK_TYPES]
        by_id = {row["candidate_id"]: row["edge_id"] for row in unlinks}
        closing = {by_id[cid]: None for cid in accept(spec["unlink"], unlinks, False)}
    return {"link": accepted, "unlink": closing, "probabilities": probabilities}


def select(rows: Sequence[Mapping[str, Any]], decision: Mapping[str, Any], store: stores.EdgeStore,
           nodes: Mapping[str, str], *, tick: int) -> dict[str, Any]:
    """The tick's program from the accepted rows (module docstring, "Selection").

    Returns ``{"program": [atoms], "linked": [candidate IDs], "unlinked": [edge IDs], "skipped": {candidate_id: why}}``.
    The program commits on ``store`` as it stands; ``store`` is not changed here.
    """

    open_now = {edge["edge_id"]: edge for edge in store.open_edges()}
    closing = {edge_id: reason for edge_id, reason in decision["unlink"].items()}
    _require(set(closing) <= set(open_now), "unlink_of_an_edge_not_open")
    first_reason = {row["edge_id"]: row["reasons"][0] for row in rows if row["type"] in cand.UNLINK_TYPES}
    trial = store.copy()
    if closing:
        atoms = [{"atom": "UNLINK", "edge_id": edge_id, "reason": "relink"} for edge_id in sorted(closing)]
        _require(trial.execute(atoms, tick=tick, transaction="trial", nodes=nodes)["committed"], "trial_unlink_refused")
    by_id = {row["candidate_id"]: row for row in rows}
    links: list[dict[str, Any]] = []
    linked: list[str] = []
    skipped: dict[str, str] = {}
    taken: set[tuple[str, str]] = set()   # (edge type, child)
    for cid in sorted(decision["link"], key=lambda c: (decision["link"][c], c)):
        row = by_id[cid]
        kind = LINK_OF[row["type"]]["type"]
        atom = {"atom": "LINK", "type": kind, "subtype": LINK_OF[row["type"]]["subtype"], "child": row["child"],
                "parent": row["parent"]}
        if row.get("replaces") is not None and row["replaces"] not in closing:
            skipped[cid] = "replaced_edge_open"
        elif (kind, row["child"]) in taken:
            skipped[cid] = "child_linked_in_this_program"
        else:
            refusal = trial.link_refusal(kind, row["child"], row["parent"], nodes)
            if refusal is not None:
                skipped[cid] = f"refused:{refusal}"
                continue
            _require(trial.execute([atom], tick=tick, transaction="trial", nodes=nodes)["committed"], "trial_link_refused")
            taken.add((kind, row["child"]))
            links.append(atom)
            linked.append(cid)
    program = []
    for edge_id in sorted(closing):
        relinked = (open_now[edge_id]["type"], open_now[edge_id]["child"]) in taken
        reason = "relink" if relinked else (closing[edge_id] or first_reason.get(edge_id))
        _require(reason is not None, f"unlink_without_a_reason:{edge_id}")
        program.append({"atom": "UNLINK", "edge_id": edge_id, "reason": reason})
    program.extend(links)
    return {"program": program, "linked": linked, "unlinked": sorted(closing), "skipped": skipped}


__all__ = ["ACCEPT_PROBABILITY", "ARMS", "EVALUATED_ONLY", "LINK_OF", "ON_SUBTYPE", "P2EdgeArmsError", "PERSISTENCE_CLOSE_BELOW",
           "PERSISTENCE_COUNTS", "PERSISTENCE_PARAMETERS", "PersistenceCounter", "SCHEMA_VERSION", "add_persistence_counts",
           "contradictions", "decide", "fit_persistence", "needs", "persistence_step", "select"]
