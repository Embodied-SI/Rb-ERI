# P2-04-P: composition layer of the scene memory (protocol approved 2026-12-07; not yet in DECISIONS or PLAN)

Status: **protocol approved by the user on 2026-12-07; nothing is implemented or run.** Drafted under the approval
「批准现在另起对话起草 P2-04 设计」 (documents only).

- **Approval (2026-12-07).** The user: 「全按推荐批准」, in reply to the question whether Q1 to Q10 are approved as
  recommended. Q1 to Q10 take the recommended options; the thresholds of Section 7 are frozen as written; step
  P2-04-0 comes first and nothing else is prepared until its checks are read. The approval covers the protocol only:
  code is reviewed before any run (D-059), and every run needs its own go.
- **Not yet recorded on `main`.** This file sits on branch `claude/cool-clarke-06cfd5`. It does not change
  `docs/DECISIONS.md`, `docs/PLAN.md`, `docs/METHOD.md` or `docs/DATA.md`; the approved text is to be entered into
  DECISIONS as section P2-04-P and the stage rows into PLAN Section 10 by the session that owns `main`.
- **Q11, approved separately (2026-12-07).** The truth of `on` needs a read of the provenance surface (found after
  the first approval, Section 2 item 1). The user: 「按推荐批准 Q11」. The P2-04 truth builder may read
  `provenance/object_table.json` of an episode, and no other provenance file, after the candidate seal.
- **Changes after the approval** (facts only; no option, threshold or rule changed): the breakdown reading of LOG-325
  is entered in Section 3 item 4; the location of the object table is entered in Section 2 item 1.

Sources read for this draft: PLAN Sections 10.0 and 10.1; DATA Sections 3, 5 and 11; DECISIONS D-224, D-225, D-225-P,
D-225-P3, P2-03b-P, the pilot ruling of 2026-12-07, the small-only breakdown, the P2-02f review; EXECUTE LOG-320 to
LOG-324; `results/p2_02_error_budget_5d5da89.json`, `results/p2_03a_pilot_e6a1bea.json`; the frozen cache schema
(`src/vsmt/lean_frontend_cache.py`) and the intervention selector (`src/vsmt/lean_interventions.py`).

**Readings.** `results/p2_03p_breakdown_49bcc44.json` (LOG-325) landed on `main` at `2fb9ca7` after the draft and is
entered below. `results/p2_02f_<commit>.json` was not on `main` at `a837cd7` (checked 2026-12-07); every part that
depends on it is marked **[pending reading]** and lists what the reading can change.

Abbreviations: KB, knowledge base; SAM 2.1, Segment Anything Model 2.1 (frozen Hiera Small, per-frame automatic mask
generator); ReID, re-identification; HC, history continuity (P2-03b-P); IDF1, identity F1 (D-225-P item 7); B³, B-cubed
precision and recall; O and OG, the oracle and symptom-gated oracle bounds of P2-02; GNN, graph neural network; LLM,
large language model; VLM, vision-language model; F, the full-frame pooled descriptor; C, the crop descriptor
(P2-01); P2-dev, the first 60 succeeded T3 train episodes.

## 1. Question, claim, and what it adds

1. **Question.** Given the node memory of the first paper (flat records with a lifecycle) and the identity repairs of
   P2-03b, can the memory also hold the relations between its nodes as versioned records that are opened and closed by
   transactions, so that at every frame the memory is a well-formed graph, and are those relations correct after the
   scene changes?
2. **Three answers per pair of records.** The frozen memory and P2-03b know two outcomes for a pair of records: the
   same thing (MERGE, deduplication fold) or unrelated things. P2-04 adds a third: **different nodes that stand in a
   relation**. The user's three relations (PLAN 10.1) map to two edge types and one node kind (Section 5):

   | Relation | Edge | Meaning | Changes when |
   |---|---|---|---|
   | R1 surface grouping | `part_of` to a composite of kind `surface` | pieces of one extended surface (floor, wall) | never in the current data |
   | R2 layering | `on` | the child rests on or lies over the parent (support; coplanar overlay as a subtype) | the child is moved, removed or added |
   | R3 part composition | `part_of` to a record or to a composite of kind `object` | the child is a part of the parent | a wrong edge is contradicted |

3. **Well-formed graph (the user's goal, made checkable).** At every frame: every open edge joins two open nodes;
   a node has at most one open parent per edge type; `part_of` is a forest of depth at most 2; `on` has no cycle; every
   edge has a version interval, an opening transaction and, if closed, a closing transaction with a reason. These are
   executor invariants, checked on every job, not metrics.
4. **Not a GNN.** The graph is a data structure written by transactions. No message passing is part of the memory. A
   GNN, a planner or a navigation stack may read the per-frame export (Section 5 item 6); that use is not evaluated in
   P2-04 beyond the reported probes of Section 6.
5. **What it adds.**
   - Over the first paper: D-224 ruling B removed relation edges, RELINK and surface nodes. `supported_by` stayed a
     per-fragment field that is null in every released cache. P2-04 is the first stage in which an edge is a stored,
     versioned record.
   - Over P2-03b: P2-03b decides identity (SPLIT, MERGE, the HC repair). It has no outcome for two records that are
     distinct and related, so same-object pieces are either folded or left as unrelated records, and the support
     relation that a move intervention changes is not represented at all.
6. **Candidate claims (hypotheses; see Section 6 for what the literature already has).**
   - H-E (edge lifecycle): under moves, removals and additions in unobserved windows, edges with LINK and UNLINK
     decisions are more often correct than (a) edges derived from the stored node geometry at query time and (b) the
     same LINK decisions without UNLINK. This is the edge-level counterpart of the first paper's Rb-ERI against
     AssocOnly.
   - H-C (composition): on the SAM 2.1 front end, part of the gap to the instance front end (validation node F1 0.523
     against 0.858, IDF1 0.724 against 0.890, LOG-320) is a composition error, and an object view that collapses
     `part_of` recovers it.
   - Neither is claimed as new in kind. Hierarchies, part nodes, support edges and incremental edge updates all exist
     in published systems (Section 6). What can be tested here is the decision mechanism and its causal controls on
     simulator truth, as in the first paper.
7. **A limit that follows from the truth (important for H-C).** ProcTHOR truth is the simulator instance. Collapsing
   two same-instance pieces by `part_of` and folding them by MERGE give the same object view. In an open-loop
   reading, composition therefore cannot beat a correct MERGE on any instance-level metric. A difference can appear
   only (a) in closed loop, where separate part records each bind their own piece instead of competing for one record
   (Section 3 item 5), or (b) against truth below the instance (`___k` parts, external part annotations). The bound of
   Section 7 item 3 is designed to decide whether (a) exists before anything is trained.

## 2. Truth definitions

All truth is private and is read only by the teacher and the evaluator, after the candidate seal.

1. **R2 support, `on` (truth available, changes over time).** Truth edge X → Y at frame t if Y is the
   `parent_receptacle` of X at t: the first non-`Floor` entry of AI2-THOR's `parentReceptacles` (ruling 52,
   `parent_receptacle_of`), taken from the object table at the start of the episode and updated by the intervention
   log (a `move` or `add` sets the destination; a `remove` ends the edge).
   - Scored edges: X and Y both in scope (the evaluator's scope rule). Y may be a `___k` part (a drawer, a shelf
     level); the edge then points to the part.
   - Objects whose only parent is `Floor` have a truth edge to their room's floor. The structural types are not scored
     (PLAN 10.1), so these edges are **reported**, not gated (item 3).
   - Known residual: physical settling after `PlaceObjectAtPoint` is not recorded (DATA Section 3). The truth build
     (Section 7 item 1) checks every destination against the object's recorded position.
   - Location (code read 2026-12-07, after the approval): the episode runner writes the object table, with
     `parent_receptacle` and the full `parentReceptacles` list per object, to `provenance/object_table.json`
     (`ops/vsmt/lean_s1_02a_pilot.py`, ruling 52). The provenance surface is audit only (DATA Section 3); the
     intervention log is on the private surface. The truth build therefore needs a **new read entry: that one
     provenance file, read by the truth builder only, after the candidate seal** (approved as Q11 on 2026-12-07). Whether the
     released `raw/<episode>.tar` items of T1 and T3 contain the provenance directory is not visible in the release
     manifests and is checked on the host in P2-04-0. Without this read, the initial `on` truth is unavailable and
     only edges created by `move` and `add` interventions have truth.
2. **R3 part composition, `part_of`.** Two levels, with different truth:
   - **R3-b, above the instance (both front ends).** Truth edge `Type|a|b___k` → `Type|a|b` (the `___k` suffix:
     drawer fronts, shelf levels, sink basins, each its own instance). Static. Scored if both instances are in scope
     and the base instance has pixels of its own; the inventory (Section 8 step P2-04-0) counts how many bases do.
   - **R3-a, below the instance (SAM 2.1 only).** Two records whose majority instance is the same in-scope instance X
     and whose evidence comes from different regions of X are pieces of X. Truth: they belong to one object. The
     instance front end has no such pair, because instance labels are disjoint per pixel. ProcTHOR gives no truth for
     which piece is which part (a television is one instance), so R3-a is scored only through the object view
     (Section 6 item 3) and by membership, never by part names.
3. **R1 surface grouping, `part_of` to a surface composite.** Truth group: records whose majority label is the same
   structural instance (`room|N` for a floor, a `wall|…`, `Ceiling_room`). Reported only: group purity and
   completeness (B³ over structural fragments) and the number of surface nodes per room at the end of the run (target
   1). No node metric changes, because structural types stay outside the scored scope. **[pending reading: P2-02f
   floor bins and per-room holders decide whether R1 is a SAM 2.1 problem only or also a cross-view problem.]** The
   instance front end is not covered by P2-02f; step P2-04-0 counts its structural records per room.
4. **R2 overlay (rug on floor, photo on rug).** No ProcTHOR truth: train-06630 has no rug, and AI2-THOR's object
   types are not known to include one (to verify over the T3 object tables in P2-04-0). Overlay can be evaluated only
   on external data (Section 4), and is **exploratory** in this proposal: it has a subtype in the schema and no gate.
5. **Ambiguity rules (to be ruled, Q3).** (a) An object inside a closed receptacle (a mug in a cabinet) has a truth
   `on` edge that is never observable; it leaves the recall denominator while unobservable (item 6). (b) A piece of a
   SAM 2.1 mask without a majority instance (share below 0.5) has no label and no truth edge, as in P2-02. (c) A
   record that is conflated (two in-scope instances) is scored by its strict majority, and edge metrics are also
   reported on records that are pure.
6. **Observability.** A truth edge is observable at t if both instances have been visible at 196 px or more at least
   once up to t, and, for `on`, in at least one common frame since the edge began. Recall is reported against
   observable truth edges (primary) and all truth edges (secondary).

## 3. Front end

1. **Facts.** The instance front end never nests. The released SAM 2.1 cache comes from the automatic mask generator
   with 32 points per side, predicted-IoU threshold 0.8, stability 0.95, box non-maximum suppression at 0.7, no crop
   layers, admission at 196 px and at most 64 masks per frame. Masks that survive suppression can nest (a part and a
   whole with different boxes), but the cache does not record which of SAM's three outputs per point a mask came
   from, and a whole whose box is close to a part's is suppressed. On validation (seed 7, 43 episodes) the frozen SAM
   2.1 memory made 6,286 deduplication folds of same-frame pieces of one instance and holds 1,385 conflated records;
   1,764 of 2,556 instances are fragmented (P2-02 export). **[pending reading: P2-02f gives these by geometry
   (nested, overlapping, touching, apart), by object type, and for floors.]**
2. **F0, the existing caches (proposed for the first round).** Relations between same-frame masks are computed from
   the cached masks with the frozen `pair_relation` of P2-03b (nested at containment 0.9 of the smaller mask, touching
   by 4-neighbour contact). No GPU, no new seal, both front ends. Limits: no level index; suppressed wholes are
   missing; nothing below 196 px.
3. **F1, a multi-level SAM 2.1 cache (optional, its own step and ruling).** The same frozen model and point grid, all
   three outputs per point kept with their output index, suppression within one output index only, the frame cap
   raised or applied per index, the 196 px admission unchanged. New seal, new cache root; the released cache and its
   seals are untouched. It is proposed only if step P2-04-0 shows that F0 lacks the wholes: for instances with two or
   more admitted pieces, the share that also has an admitted mask covering at least 0.9 of the instance's visible
   pixels. A composite node (Section 5) can stand in for a missing whole, so F1 is not a precondition of R3-a.
4. **F2, masks below 196 px as part evidence without BIRTH (optional, not in the first round).** The pilot ruling
   keeps the 196 px memory and names "admitting small fragments differently (for example without BIRTH)" as a new
   proposal. Under F2 a small mask nested in an admitted fragment could attach to that fragment's record as a part
   and never open a record. F2 is needed for handles and knobs on real scans (Section 4 item 5); it is listed as Q2.
   - **Breakdown reading (LOG-325; instance front end, 20 houses, seed 7, counts without intervals).** Of the pilot's
     524 small-only entities, 172 (33 %) duplicate another record of their object (158 `duplicate_of_large`, mostly
     Dresser, Chair, Painting, DiningTable, Bed; 14 `duplicate_of_small`), 143 (27 %) are objects that never reach
     196 px (`sole_below_floor`: remote controls, phones, cards), 134 (26 %) hold structural labels only, 66 (13 %) are
     the only record of an object that does reach 196 px, and 9 are mixed. Small fragments are intruders in 8.9 % of
     their bindings against 6.7 % for large ones.
   - **What it means for F2.** The instance front end has no nested masks, so none of these entities is a nested part
     in the sense of F2. The 172 duplicates are small views of objects that already have a record; the remedy they
     point to is binding a small fragment to an existing record without BIRTH, which is an admission rule of the node
     memory (identity), not a composition edge. The 143 small objects stay outside any variant that forbids BIRTH.
     The 134 structural entities are R1 material. The export gives types by label prefix, so a `___k` part and its
     base share a type (Dresser, ShelvingUnit, TVStand) and cannot be separated in it. F2 as defined here (nested
     SAM 2.1 masks) therefore still has no reading; **[pending reading: P2-02f nested pairs by size ratio]**. A
     "bind without BIRTH" admission would be a separate proposal under the pilot ruling and is not part of P2-04-P.
5. **Why composition could matter in closed loop (hypothesis, not measured).** A record receives at most one fragment
   per frame. When one object yields two masks, one takes the record and the other goes to BIRTH or to another record
   (labelled `duplicate_of_labelled`: 7,006 of 93,001 decisions in `train-00269`, validation, SAM 2.1), and the
   deduplication may fold it later. Separate part records under one composite would let each piece bind its own
   record. Stage B (Section 5 item 8) tests this; Stage A does not.

## 4. Knowledge source for R3, leakage, external and real-scan data

1. **What needs knowledge.** R1 and R2 use geometry and appearance only. R3-b pairs (a drawer front and its dresser)
   and R3-a pairs (a screen and its stand) can differ in appearance, so descriptor similarity fails; the decision
   needs either a learned same-object relation or retrieval of the union against known objects.
2. **Three sources, in the proposed order.**
   - **K0, no knowledge.** Geometry and co-observation only (contact, enclosure, 3D box containment, a stable relative
     offset over views). Rule arm and feature set of every other arm.
   - **K1, in-domain labels.** A head trained on ProcTHOR train labels (the `___k` suffix; for SAM 2.1 the dominant
     instance), reading scalar relation features only. First round.
   - **K2, an external KB.** Retrieval of the union crop (descriptor C of the union region, the frozen DINOv2 encoder)
     against a gallery built only from external part-annotated images; candidates in DATA Section 11 (ADE20K and PACO
     for 2D; PartNet and PartNet-Mobility are 3D shapes and would need rendering). The head reads retrieval scores,
     not the gallery. A text-vocabulary baseline (CLIP or SigLIP) needs a new frozen encoder. Second round, its own
     ruling; content, size and licence of each source are still unchecked (DATA Section 11 is from memory).
3. **Leakage controls (registered with K1 and K2).**
   - ProcTHOR assets repeat across houses, and the object table carries `asset_id`. Every R3 result is reported in
     two strata of evaluation edges: **seen asset** (the child's or parent's `asset_id` occurs in a training or
     selection house) and **unseen asset**. The R3 rule reads the unseen stratum if it is large enough (Section 7
     item 8); otherwise R3 is reported, not gated.
   - Head inputs are scalar relation features (cosines, geometric quantities, retrieval scores, counts). No raw
     descriptor vector, asset, type or label enters a head.
   - The K2 gallery manifest lists source, licence and digest per item and contains no AI2-THOR or ProcTHOR render;
     the KB and its vocabulary are frozen before any evaluation reads them.
   - Private-perturbation invariance as in the first paper: relabelling private IDs leaves candidates and features
     byte-identical.
4. **External evaluation on real rescans: 3RScan with 3DSSG (proposed first).** The S3-07 converter and the instance
   column exist (108 episodes; DATA Section 10). 3DSSG adds relation annotations on 3RScan: its README states 41
   relationship types in the full set and a 27-type training subset, and shows "standing on" and "attached to";
   whether "part of" and "supported by" are among them was **not confirmed** (the supplement could not be fetched),
   and 3DSSG's terms are unchecked. Rescans contain moved objects, so R2 edge changes can be read on real data, and
   floors, walls and rugs are instances, so R1 and the overlay subtype have truth there. Limits: the instance column
   only (S3-07 amendment 3: the SAM 2.1 column is not computable on mesh-rendered depth), so R3-a cannot be read on
   3RScan.
5. **ARKitScenes.** SceneFun3D (CVPR 2024) annotates functional interactive elements (handles, knobs, buttons) on
   ARKitScenes: more than 14.8k annotations in 710 scenes, licence inherited from ARKitScenes (non-commercial), test
   annotations withheld. Later works add object-level and hierarchical annotations to it (Section 6). At
   224 px most such elements are below 196 px (D-225: 111 of 389 dropped masks on scan 47333462 were parts), so
   ARKitScenes can score R3 only under F2. Without F2 it stays an illustration, as in D-225.
6. **Status of all external data.** Nothing is fetched, signed or registered. Each source needs the licence check and
   a registration ruling of its own before download (as S3-07 did for 3RScan).

## 5. Memory form and transactions

1. **Overlay.** Edges live in an edge store beside the node memory. In Stage A no edge transaction changes any byte of
   the node memory: the frozen runner (worktree `dea8c20`, through the P2 observer) or the P2-03b arm runs unchanged,
   and its final memory digest must equal the base job's (integrity check, Section 7 item 10). P2-04 therefore cannot
   change a P2-03b result, and it can run on any base memory (frozen, B1, B1+HC).
2. **Node kinds.** A node is a record of the node memory, or a **composite**: an entry of the edge store with an ID, a
   kind (`object` or `surface`), a version interval and no evidence of its own. A composite's geometry is the union of
   its members' geometry; it has no descriptor. A composite closes when fewer than two member edges are open
   (deterministic).
3. **Edge record.** `edge_id`, `type` (`on`, `part_of`), `subtype` (`on`: support, overlay), `child`, `parent`,
   `opened_at`, `closed_at` or null, `opening_transaction`, `closing_transaction` and `closing_reason`, the frames in
   which the relation was observed, and `last_confirmed_at`. Node IDs are followed through aliases (`canonical_of`)
   and SPLIT successors. Closed edges are kept (history); bytes per edge and store growth are reported.
4. **Atoms.**

   | Atom | Effect | Preconditions |
   |---|---|---|
   | LINK(type, child, parent) | opens an edge version | both nodes open and not retracted; the child has no open edge of this type; no cycle; `part_of` depth at most 2 |
   | UNLINK(edge, reason) | closes the edge version | the edge is open |
   | GROUP(kind, members) | creates a composite and LINKs each member to it | at least two members; none has an open `part_of` edge |
   | NOOP | nothing | none |

   RELINK (a move) is the composite program UNLINK + LINK, as REPLACE is RETRACT + BIRTH in the first paper. A frame's
   edge program executes on a clone of the edge store and rolls back as a whole if any atom fails.
5. **Deterministic propagation from node transactions (shared by every arm, not learned).**
   - MERGE or deduplication fold: edges of the folded record move to the canonical record; duplicates collapse and
     keep the earlier opening.
   - SPLIT: edges of the closed record are closed with reason `endpoint_split`; the successors earn edges from their
     own evidence (alternative in Q4).
   - RETRACT of a node: its `on` edges close (as child and as parent) with reason `endpoint_retracted`, because a
     retracted record is no longer at its place. Its `part_of` edges stay open, so a part keeps its whole across a
     move and a REACTIVATE.
   - BIRTH and REACTIVATE open no edge by themselves.
6. **Export.** Per frame, beside the entity token of D-224-G: one row per open edge (child, parent, type, subtype,
   age) and one row per composite. This is the graph a downstream GNN or planner would read.
7. **Decisions (Stage A).** As in P2-03b, at each repair tick (every 10 frames, after the deduplication and after the
   base memory's own repairs).
   - Evidence: per frame, for pairs of fragments bound to different records, public pair features from the cached
     masks and depth: 2D relation (nested, overlapping, touching, apart), contact length, containment, size ratio, the
     vertical gap between the child's lowest points and the parent's upper surface, horizontal overlap, 3D box
     containment, the angle and offset between fitted depth planes, descriptor cosine. They accumulate per record pair
     (counts, means, extremes, the first and last frame).
   - Candidates, public and sealed before any label is read: `on` for pairs observed in contact with the child above
     the parent, at most 3 parents per child by vertical gap; `part_of` for pairs nested or in contact in at least 2
     frames with the child's 3D box inside or flush with the parent's; surface GROUP and joins for adjacent pieces
     with agreeing plane parameters; UNLINK for every open edge whose child was seen away from its parent, or whose
     parent's surface was seen without the child, since the last tick. Constants are frozen in the protocol; where a
     first-paper constant exists (1.0 m, 0.6 cosine, containment 0.9) it is reused.
   - Teacher: labels existing candidates only, from the truth of Section 2. A truth edge with no candidate is a
     `recall_miss`.
   - Heads: one per edge type, plus one for UNLINK, each of the frozen architecture (field-wise encoding, two hidden
     layers of 128, one logit), binary cross-entropy, the training recipe of ruling 99-1 as adapted in P2-03b-P
     item 9 (rounds r0 and r1, 5 seeds), decision at 0.5, greedy with one parent per child and type.
   - A head is trained only where the rule leaves room (Section 7 item 5). If the geometric rule already reaches the
     teacher's ceiling, the rule is the arm and no learning is claimed for that edge type.
8. **Stage B, closed loop (planned, conditional, its own protocol).** Composition feeds back into the node memory
   through the observer: a pair joined by `part_of` is exempt from the deduplication fold, and a piece may bind the
   part record instead of competing for the whole's. Stage B is proposed only if the bound of Section 7 item 3 shows
   that keeping pieces apart beats folding them. It changes node decisions, so it needs the non-inferiority guards of
   P2-03b (node F1, IDF1, B³ precision).

## 6. Metrics, controls, baselines, related work

1. **Edge metrics (per edge type; summed over frames like the node primary column).** A predicted open edge (c, p) at
   frame t is correct if the strict-majority instances of c and p are X and Y and the truth edge X → Y of that type
   holds at t; a composite's instance is the truth whole (R3) or structural instance (R1) its members agree on.
   Edge precision, recall (against observable truth edges, Section 2 item 6) and F1.
2. **Edge change metrics (`on`; per intervention whose truth edge changes).** Stale-edge residual rate: the old edge
   is still open k frames after the change became observable (the edge counterpart of the Missing residual rate).
   New-edge recall at 10 frames and at the end of the episode. False-UNLINK rate: closed edges whose truth still held
   (the counterpart of the false-retract rate). History accuracy: for a moved object, whether the closed edge names
   the true earlier receptacle.
3. **Object view (ties P2-04 to the main question of the second paper).** Collapse every `part_of` tree into its
   root; the root's evidence and geometry are the union. Node P/R/F1 (the primary column's definition), IDF1 and B³ of
   the object view against instance truth, for SAM 2.1 directly comparable with the frozen and P2-03b columns. For
   the instance front end a secondary **base-object scope** relabels `___k` parts to their base.
4. **Reported, not gating.** Invariant violations (must be 0); edges per node, tree depth, composites, bytes per edge;
   surface nodes per room; container retrieval (for an object query, whether the memory names its true receptacle at
   the query frame), which is the first paper's retrieval success moved to the edge; `recall_miss`, teacher error and
   amortization error per edge type.
5. **Arms.**

   | Arm | Edges come from | Role |
   |---|---|---|
   | none | no edges | the base memory; fixes the node columns |
   | derived | computed from the stored node geometry at each evaluation frame by the fixed geometric rule; nothing stored | control: is a stored edge worth more than the node boxes |
   | rule | stored; LINK and UNLINK by the fixed rule on the candidates | rule control |
   | LinkOnly | stored; learned LINK, no UNLINK (edges close only by propagation) | the causal counterfactual of the edge lifecycle, reported beside the method |
   | persist | stored; LINK by rule, closing by a per-edge persistence filter | mechanism adapter of PredictiveGraphs, in the manner of the first paper's ELU-P arm (unofficial, mechanism only) |
   | learned | stored; learned LINK and UNLINK | method |
   | NoVersion | as learned; closed edges deleted | ablation: history accuracy only |
   | T-E | teacher on the public candidates | public ceiling, reported |
   | O-E | truth edges on every observable pair | bound, reported |
   | KB (round 2) | as learned, plus K2 retrieval features on `part_of` | R3 with external knowledge |

   An `LLM-edge` arm (a VLM or LLM names the relation of each candidate pair, as ConceptGraphs and DSG do) is listed
   as optional, validation only, in the manner of `LLM-op` (Q6).
6. **Related work (checked 2026-12-07 unless marked "from memory"; abstract and HTML pages, not full reads; some
   answers are tool summaries. Every entry is to be read in full before any wording enters a paper).**

   | Work | What it has | What it lacks for this question |
   |---|---|---|
   | 3D Scene Graph (ICCV 2019), 3D Dynamic Scene Graphs and Hydra (RSS 2020, 2022); from memory | layered hierarchy (objects, places, rooms, building), built online | object nodes are static; no part level; edges are not revised by decisions |
   | 3DSSG (CVPR 2020), SceneGraphFusion (CVPR 2021); from memory | learned relation prediction with a GNN on 3RScan, incremental | one static scan at a time; class-labelled triplet recall |
   | ConceptGraphs (ICRA 2024), HOV-SG (RSS 2024), Clio (RA-L 2024); from memory | LLM or VLM edges; floor-room-object hierarchy; task-driven granularity | no edge lifecycle under change |
   | GARField, OmniSeg3D (CVPR 2024), Search3D (arXiv 2409.18431) | multi-granularity grouping from SAM masks; object and part levels | static scenes; no relations over time |
   | FunGraph (IROS 2025, arXiv 2503.07909) | object nodes, functional elements, `has-part` edges; incremental merging | scene change not addressed; intermediate parts (drawers) left to future work |
   | Hierarchical functional scene graphs (arXiv 2605.15753) | objects, functional carriers, interactive units with directed edges; SceneFun3D and FunGraph3D | scene change not addressed |
   | PhysGraph (arXiv 2606.08655) | object graph plus per-object part graphs, built incrementally | scene change not addressed |
   | ReLaGS (CVPR 2026, arXiv 2603.17605) | sub-part, part and object levels with inter- and intra-object relations; 3DSSG subset | states that it targets static scenes |
   | DSG with Dyn-THOR (arXiv 2609.00619, preprint) | LLM-inferred spatial relations between object nodes, **evaluated on Dyn-THOR**; change detection by fixed thresholds | no parts; nothing learned; how edges are revised after a move is not stated |
   | DynamicGSG (IROS 2025) | Gaussian scene graph with rendering-based updates | dynamic updates shown qualitatively (project note of 2026-09-29) |
   | DovSG (arXiv 2410.11989), MM-3DSGU (arXiv 2411.02938), OGScene3D (arXiv 2603.16301), REACT (arXiv 2503.03412) | local graph updates after changes; a move as remove plus add with support relations kept; incremental re-evaluation of edges | search snippets only; update policies appear rule- or LLM-based |
   | PredictiveGraphs (RA-L 11(12), 2026, arXiv 2605.00121) | object-to-receptacle edges, each with a persistence filter; edge history; ProcTHOR and a real lab | receptacles are fixed and annotated by hand; no part level; **the closest work to H-E** |
   | Bogenberger et al., "Where Did I Leave My Glasses?" (RA-L 11(3), 2026) | open-vocabulary exploration in semi-static environments; the project's closest work for the first paper's mechanism | edges and parts not verified in this check |
   | Support inference from RGB-D (ECCV 2012), graph-based segmentation (IJCV 2004); from memory | support relations from one RGB-D image; bottom-up region merging (the basis of R1) | single image, no memory |

7. **Reading of the literature for the claims.** Not available as claims: a hierarchy, part nodes, support edges,
   incremental edge updates, or edges with a persistence estimate. Still open as testable statements, pending full
   reads: (a) learned LINK and UNLINK decisions on public, sealed candidates with a LinkOnly counterfactual, scored
   against simulator truth after unobserved changes; (b) identity and composition in one versioned transaction log,
   so that `part_of` survives a move while `on` is revised; (c) edges between anonymous nodes, without class labels
   or a language model. PredictiveGraphs covers much of the ground of (a) for support edges; the `persist` arm exists
   for that reason, and if it matches the learned arm, H-E is not supported.

## 7. Mechanism checks (ruling 88)

Thresholds below are **proposed** and are frozen by the approval, before any run. A failed check stops for a ruling.
The checks read P2-dev and the training and selection houses, never validation, with one stated exception in item 8
(a count of truth edges, no prediction).

1. **Truth build.** The truth edge tables are rebuilt twice with identical digests; every `move` and `add`
   destination is consistent with the object's recorded position (within the receptacle's box expanded by 0.25 m) in
   at least 99 % of interventions; at least 99 % of `___k` instances have their base in the object table. Below
   either, the affected relation has no truth and stops.
2. **Critical-event budget (observable truth on P2-dev, base memory frozen, seed 7).** `on`: at least 2,000 scored
   observable edges in at least 40 houses, and at least 60 support-changing interventions with the old or the new
   edge observable, in at least 25 houses (P2-dev has 91 ruling 102-0 events in 39 houses). R3-b: at least 300
   observable `___k` edges in at least 20 houses. R3-a (SAM 2.1): at least 500 instances with two or more piece
   records in at least 30 houses **[pending reading: P2-02f group counts on validation indicate the order of
   magnitude; the threshold is set on P2-dev]**. A relation below its budget is reported, not gated.
3. **Decision upper bound.**
   - `on` and R3-b: O-E against `derived` on P2-dev, edge F1 at least +0.10 with a house-bootstrap lower bound above
     0. If the derived edges are already within 0.10 of the oracle, a stored edge has nothing to add on this data and
     the edge track stops for that type.
   - Composition on SAM 2.1: two oracle replays of the frozen P2-dev memory, closed loop. "Fold": the oracle MERGE of
     P2-02 restricted to same-instance pieces. "Compose": the same pairs kept as separate records under a composite,
     exempt from the deduplication. Object-view IDF1 and node F1 of each minus frozen. H-C proceeds if compose minus
     frozen is at least +0.05 IDF1 or +0.02 node F1 with a lower bound above 0 (the sizes of G1 and G2). Stage B is
     proposed only if compose minus fold is at least +0.01 node F1 with a lower bound above 0; otherwise P2-03b's
     MERGE already covers R3-a on this truth (Section 1 item 7).
4. **Candidate recall (the counterpart of check K).** At least 0.80 of observable truth edges of each type appear as
   candidates at some tick. Below, the candidate rule needs a redesign ruling.
5. **Ceiling and room for learning.** T-E edge F1 at least 0.70 per type. A head is trained for a type only if T-E
   minus `rule` is at least +0.05 with a lower bound above 0; otherwise the rule is the arm.
6. **Label consistency.** A candidate pair keeps its label across ticks unless the truth edge changed: at least 0.99.
7. **Imitation sufficiency.** A head fitted to the rule arm's decisions reaches class-balanced agreement of at least
   0.99 on the training houses (0.95 to 0.99 partial; below 0.95 a ruling), as P2-03b-P item 11.
8. **Coverage.** In r0 at least 200 positive rows per head over at least 15 training houses; UNLINK at least 100
   positives. Unseen-asset stratum: at least 100 truth `part_of` edges in at least 10 validation houses; below, R3 is
   reported by stratum and not gated. This count reads the validation object tables and truth edges once, at the
   freeze, and no prediction (as P2-03b took the size of C-B1 from a validation bound).
9. **Open- and closed-loop gap.** r1 minus r0 held-out loss on the selection houses per head, reported; the edge
   store is closed loop on itself (an open edge removes its child's candidates), the node memory is not.
10. **Integrity.** Final node-memory digest equal to the base job's in every job; candidate rows sealed before labels;
    private-perturbation invariance; zero invariant violations; the `rule` arm with every candidate refused yields an
    empty edge store; a replayed job reproduces its receipt.
11. **Leakage (R3).** Head input schema checked to hold no vector field; KB manifest checked; seen-asset minus
    unseen-asset edge F1 reported, and above 0.10 the R3 statement is limited to seen assets.

**Proposed rules of the formal run (validation; two-level house × seed bootstrap with 82-1, 10,000 draws, one-sided
95 %, fixed sequence; to be frozen with the protocol).**

- R-E (`on`, instance, 5 seeds): learned minus `derived`, edge F1 lower bound above 0 and point at least +0.05; learned
  minus LinkOnly, stale-edge residual rate lower bound above 0 (lower is better); false-UNLINK rate reported with the
  first paper's guard form. If item 5 leaves only the rule arm, the same rule is read on `rule`.
- R-P (R3-b, instance): `part_of` edge F1 on the unseen-asset stratum, learned minus `rule`, lower bound above 0.
- R-C (object view, SAM 2.1; needs 5 seeds of the SAM 2.1 base memory): method minus base, object-view IDF1 lower
  bound above 0 and point at least half of the compose bound; object-view node F1 lower bound above −0.02.
- R1 and overlay: reported only.

## 8. Data, compute, hosts

1. **Data.** No new simulator data for Stage A. T3 train (P2-dev and the training and selection houses of ruling
   104-1) and T1 validation, with their private surfaces; the released instance and SAM 2.1 caches; the base-memory
   job trees of P2-02 and, when they exist, P2-03b. Nothing under T1 `test/*` or T2 `s3-05-run/*` is read. A test of
   P2-04 needs test houses of its own or the second-paper test set (Section 10).
2. **Steps (planned; each needs its protocol approved and its code reviewed before it runs, D-059).**

   | Step | Content | Output | Compute (estimate, a trial replaces it) |
   |---|---|---|---|
   | P2-04-0 | inventory and truth build on P2-dev: truth edge tables; observable counts (check 2); structural records per room on the instance front end; rug-like types in the object tables; whole-coverage of the SAM 2.1 cache (F1 trigger); O-E and `derived` (check 3); the fold and compose oracles on SAM 2.1 | `results/p2_04_inventory_<commit>.json`; checks 1 to 3 evaluated | CPU only: open-loop passes about 30 CPU-h instance and 20 SAM 2.1 (69,613 frames at 1.47 and about 1 CPU-s per frame, LOG-320 and the westc host check), the two oracle replays about 40 CPU-h; about 90 to 120 CPU-h |
   | P2-04-1 | Stage A code: edge store and executor, pair features, candidates and seal, teacher, heads, arms, report | reviewed commits; new files under `src/identity_revision/`, `ops/p2/`, `configs/p2/`, `tests/test_p2_*.py` | none |
   | P2-04-2 | ceilings and checks 4 to 6 on P2-dev | checks evaluated | about 60 CPU-h |
   | P2-04-3 | harvest r0, t0, r1, t1 on the training and selection houses, per front end | checks 7 to 9; training receipts with per-epoch loss terms | about 250 to 350 CPU-h |
   | P2-04-4 | validation arms (instance 5 seeds; SAM 2.1 5 seeds if R-C is kept, else seed 7) | job receipts | about 250 to 400 CPU-h |
   | P2-04-5 | report | `results/p2_04_<commit>.json`; R-E, R-P, R-C evaluated | minutes |
   | P2-04-F1 (optional) | multi-level SAM 2.1 cache for P2-dev and validation | new sealed cache root | GPU: about 110,000 frames; about one GPU-day on an RTX 5090-class card, scaled from the S3-07 plan (about 13 hours for about 56,000 frames; a plan figure, not a measured rate); disk about 2 to 3 times the released cache for the same episodes (P2-dev 14 GiB released) |
   | P2-04-K (round 2) | external KB: licence checks, registration, gallery encoding, KB arm | KB manifest and seal | one GPU for encoding (hours); downloads to be sized after the licence check |
   | P2-04-X (round 2) | 3RScan with 3DSSG on the S3-07 instance column | external table | CPU; the S3-07 audits were planned at 4 to 5 hours on B1 |

   Stage A in all: about 650 to 950 CPU-h, about 1 to 1.5 days on the 32-core host; disk on the order of 50 GiB for
   per-pair feature rows (to be measured in the trial).
3. **Hosts.** westc (32 cores, 60 GiB, 450 GB, no GPU) runs every CPU step; all arms of one comparison run on one
   host (the E2 identity rule of LOG-320: one BLAS thread, identical replays). westb (RTX 4080 SUPER, off) is needed
   only for P2-04-F1 and the KB encoding. Worker counts are derived from the cgroup limits at launch, as in P2-02.
   P2-04 CPU steps queue behind P2-S2 and P2-S3 of P2-03b on westc and do not run beside them unless a trial shows
   the memory headroom.

## 9. Dependencies on P2-03b

1. **Base memory.** Stage A is an overlay, so P2-04-0 can run on the frozen memory now. The formal runs use the
   memory the second paper ends with:

   | P2-03b outcome | Base memory of P2-04 | Effect on P2-04 |
   |---|---|---|
   | R-B1 and R-HC pass | B1+HC | cleanest: fewer conflated endpoints; a moved object keeps its record, so `part_of` and the edge history follow it |
   | R-B1 passes, R-HC fails | B1 | edges are scored as planned; after a move the object is usually a new record (frozen HC@10 0.21), so the old `on` edge closes by RETRACT propagation and the new one opens on another node: edge-change metrics, which are scored by instance, stay valid, but history accuracy and `part_of` across moves are limited by node identity and are reported as such |
   | R-B1 fails | frozen | conflated records (3,397 on validation over 5 seeds, 3,110 of them by wrong BIND or REACTIVATE) carry edges of two objects; edge precision has a lower ceiling; O-E and T-E are re-measured on the frozen memory and the results are also reported on pure records. H-C then carries the composition claim alone, and item 3 below applies |
   | C-B1 or C-HC fails in P2-S2 | frozen | as the row above; P2-04-0 results stand |

2. **Re-runs.** If the base memory changes after P2-04-0, checks 2 to 5 are repeated on the new base before any
   training (the rule P2-03b-P item 11 applies to its ceilings).
3. **Overlap with B1 on SAM 2.1.** P2-03b labels a MERGE of two records with the same majority instance as positive,
   so a successful B1 folds same-instance pieces. On a B1 base, R3-a then has little left to compose and the object
   view is close to the node view. This is the reason check 3 compares "compose" with "fold" before any R3-a work,
   and the reason the first round rests on `on` and R3-b, which no P2-03b outcome removes.
4. **Constants.** P2-04 reuses the τ*, cell and s1 decisions of the P2-S2 freeze record only as inputs of the base
   memory. It takes no threshold from P2-02f or the breakdown (ruling of 2026-12-07).
5. **Order.** No P2-04 run starts before the P2-S2 freeze record; P2-04-0 may run after it while P2-S3 runs, host
   permitting. Formal P2-04 runs wait for the P2-03b report.

## 10. Paper scope

| Option | Content of paper two | Timeline (estimate) | Claims |
|---|---|---|---|
| (a) third paper | paper two ends with P2-03b and its test set; P2-04 is paper three (Stage A, then the KB round and real rescans) | paper two is not delayed; paper three about 2 to 3 months after P2-03b for Stage A, more for KB and external data | paper two: identity revision only, as D-225; paper three: edge lifecycle and composition with its own test |
| (b) inside paper two | identity revision and composition in one paper | paper two waits for at least P2-04-0 to P2-04-5 (about 1.5 to 2 months of design, review and runs) and the test set is frozen later | one broader claim ("identity and composition of a versioned scene memory"); two gates that can each fail; the D-225 scope is widened, which needs a ruling |
| (c) split | paper two takes Stage A `on` on the instance front end as one section; R1, R3, KB and real data go to paper three | about 3 to 5 weeks on paper two | paper two gains the edge-lifecycle result; paper three keeps composition; risk that the `on` section reads as a rule-level result if check 5 leaves only the rule arm |

Recommendation: (a), reviewed once P2-04-0 and the P2-03b report exist. D-225 scopes paper two to identity revision;
its test set is opened once and should not wait for an unapproved track; and the literature check shows that a
composition claim needs real-scan evidence and a control against PredictiveGraphs, which is more than a section.
Whatever the option, the second-paper test houses carry the private truth P2-04 needs, so the choice does not change
their generation.

## Items Q1 to Q10 (each approved as recommended on 2026-12-07; alternatives kept for the record)

- **Q1 First-round scope.** Recommended: Stage A overlay with `on` and R3-b on both front ends, the object view on
  SAM 2.1, R1 reported; step P2-04-0 first, and nothing else until its checks are read. Alternatives: (i) R3 with
  the KB first, as in the user's conception (months before a first reading; truth and leakage unsettled); (ii) all
  three relations at once (three gates in one run, weaker attribution). Effect: the recommendation gives a truth-backed
  first result in the least time and defers the KB.
- **Q2 Front end.** Recommended: F0 (existing caches) in the first round; F1 only if P2-04-0 shows missing wholes; F2
  (sub-196 px masks as parts without BIRTH) deferred until the breakdown reading is in. Alternatives: F1 now (about
  one GPU-day with seals and review, before knowing whether it is needed); F2 now (reopens small fragments after the
  pilot ruling). Effect: without F2, handles and knobs stay out, on ProcTHOR and on ARKitScenes.
- **Q3 Truth of `on`.** Recommended: `parent_receptacle` as defined by ruling 52, edges to `Floor` reported and not
  gated, unobservable edges out of the recall denominator. Alternative: score floor edges too (needs scored surface
  nodes, which changes the scope rule of the evaluator). Effect: the recommendation leaves every first-paper scope
  rule unchanged.
- **Q4 Edges at SPLIT.** Recommended: close the edges of the split record. Alternative: hand each edge to the
  successor that holds its evidence frames (keeps more edges; needs evidence bookkeeping per edge and can attach an
  edge to the wrong successor).
- **Q5 Learned or rule.** Recommended: check 5 decides per edge type; a rule arm that reaches the ceiling is reported
  as the method for that type, with no learning claim. Alternative: train heads regardless (a learned arm in every
  row, at the cost of about 250 to 350 CPU-h that may show nothing).
- **Q6 Published-method arms.** Recommended: `persist` (mechanism adapter of PredictiveGraphs) in the main table and
  `LLM-edge` as an optional validation-only appendix arm. Alternatives: no adapter (weaker against the closest
  work); an official-code reproduction of one system (a separate route with licence, commit and adaptation, D-122
  rules).
- **Q7 SAM 2.1 status in P2-04.** Recommended: the instance front end stays the gated column for R-E and R-P; SAM 2.1
  becomes gated only for R-C, with 5 seeds of its base memory (about 60 CPU-h more for frozen replays). Alternative:
  SAM 2.1 reported only, as in P2-03b (then H-C has no gate and is descriptive). Effect on the goal: a graph from
  real images rests on a SAM-class front end, so R-C is the reading closest to the user's aim.
- **Q8 Knowledge source and leakage.** Recommended: K0 and K1 with the asset-disjoint strata in round one; K2 from
  ADE20K and PACO in round two after licence checks. Alternatives: K2 first; a text-vocabulary encoder (CLIP or
  SigLIP) as the KB (a new frozen model, vocabulary fixed before evaluation).
- **Q9 External data.** Recommended: 3RScan with 3DSSG first (converter exists; `on` changes, floors and rugs on real
  rescans), ARKitScenes with SceneFun3D only if F2 is approved. Alternative: ARKitScenes first (closer to the demo
  the user saw; no rescans, so no edge change, and parts mostly below the floor). Each source needs its licence
  check and registration ruling before download.
- **Q10 Paper scope.** Recommended: option (a) of Section 10, reviewed after P2-04-0 and the P2-03b report.
  Alternatives: (b) and (c) as tabled.

Approved on 2026-12-07 (「全按推荐批准」): Q1 to Q10 as recommended. The approval covers the protocol only; code
review (D-059) and every run still need their own go.

## After the approval

- **Q11 Read entry for the `on` truth (new, Section 2 item 1; approved as recommended on 2026-12-07, 「按推荐批准
  Q11」).** Recommended: the P2-04 truth builder may read
  `provenance/object_table.json` of an episode, and no other provenance file, after the candidate seal; the read is
  logged per episode with the file digest, and no candidate, feature or model reader gains access. Alternatives:
  (i) no provenance read: `on` truth exists only for edges created by `move` and `add` interventions (the
  intervention log is private), which leaves a small and biased edge set and no truth for unmoved objects;
  (ii) rebuild the table by reloading each house in the simulator (as the ruling-45 geometry supplement did): no
  provenance read, but a simulator pass over every episode and a dependence on the reload matching the generation.
  Effect: the recommendation costs no compute and widens the evaluator's read boundary by one file per episode.
  To enter with the record: DATA Section 3 states the provenance surface as audit only, so the DECISIONS entry of
  P2-04-P names this read as an exception limited to the P2-04 truth builder, and the builder's tests check that it
  opens no other provenance file. If the released `raw/<episode>.tar` items lack the provenance directory, the read
  has no file to open and the question returns to the user with alternative (ii).
- **Recording.** The approved text has to be entered into DECISIONS (section P2-04-P) and PLAN Section 10 on `main`
  by the session that owns `main`; this branch changes neither file.
