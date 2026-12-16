# Paper two on SAM 2.1: verified record, shared root of the P2-03 and P2-04 stops, and a rescue proposal

Date: 2026-12-16. Branch `claude/sam2-rescue-7661b8`. Status: **proposed, not approved; nothing run, no code
written.** Every option below needs the user's ruling, and code that runs needs the review of D-059.

Scope: everything specific to the SAM 2.1 front end in paper two (D-225, stage P2-S2). The instance front end
(simulator instance masks) is read as a ceiling only.

The user, 2026-12-16:

- 「我看P203和P204都救不了SAM2.1了，但是一个说P204的问题一个说P203的问题给我看懵了，INSTANCE只应该作为理论上限来看，
  但是第二篇论文就是要解决第一篇论文里面物体分不开的头疼的点，就是要专攻如何处理视觉并提取出物体的这一层，那么SAM其实更重要。」
- 「一开始INSTANCE的跑得快所以算法都是为了INSTANCE考虑的，然后无论是让同帧MERGE还是其他的，其实都有点再已经偏好INSTANCE的
  识别算法上面打补丁，现在专攻SAM2.1的分歧，直接从最开始的地方看起，…找出来分不开的点，分不开的图然后拆开来看是什么思路导致没分开的，
  但是不要只考虑负案例，通过失败的案例总结出可以改善失败案例的分辨方法之后，综合一下正案例看一下，会不会这个改善的方法反倒会失去
  正案例的判断，看看TRADE-OFF」

Abbreviations: IDF1 (identity F1 of the record-to-instance partition); B³ (B-cubed precision and recall of that
partition); HC (history continuity); OG (oracle SPLIT/MERGE behind the registered public symptoms); T-B1, T-CR
(teacher ceilings: private truth decides public candidates); CR (constrained repair, P2-03c); CF (co-visible fold
candidates); SF-L (offline learnability trial of same-frame MERGE); AMG (SAM 2.1 automatic mask generator); a
*carrier* of an object is a record that is not retracted and whose strict majority of fragments is that object.

## 1. Verified record on SAM 2.1, with the instance ceiling

Each number was checked against the record named in the last column and, for the P2-03c and P2-04-2 rows, against
the export itself. P2-dev is 60 training-split episodes (58 usable with SAM 2.1); all P2-dev readings are seed 7.

| Step | SAM 2.1 | Instance (ceiling) | Source |
|---|---|---|---|
| P2-01 crop descriptor by fragment size | not read | rank-1 0.651 to 0.881 at 64 to 128 px; 0.762 to 0.911 at 128 to 196 px | LOG-319 |
| P2-02 frozen memory, validation | IDF1 0.724, node F1 0.523, HC@10 0.090 | 0.890, 0.858, 0.210 | LOG-320 |
| P2-02 oracle bound O / OG, IDF1 | +0.263 / +0.176 | +0.108 / +0.100 | LOG-320 |
| OG on P2-dev (archived rule), IDF1 / node F1 | +0.178 / +0.111 | +0.098 / +0.067 | LOG-335 |
| P2-02h crop ReID on truth-labelled views | not read | recall 62 of 91 events against 42 | LOG-323 |
| P2-02i HC at the memory level, best cell | +0.024 (line +0.10); dropped | +0.077; no HC arm | LOG-328 |
| P2-03a-P admission at 64 px (pilot) | not read | node F1 +0.046 expanded scope, −0.024 frozen scope; not run in full | LOG-324 |
| B1 registered, T-B1 − frozen IDF1 | +0.020 (line +0.088) | +0.018 (line +0.05) | LOG-327, LOG-332 |
| B1 revision R1 | +0.062 (line +0.088): negative | +0.047 (line +0.05): negative | LOG-335 |
| P2-03c C-CR on P2-dev2, T-CR − frozen IDF1 | +0.100, lower bound +0.086 (line +0.088): passed | +0.105 (line +0.05): passed | `p2_03c_2_gate_*_23f1f11` |
| P2-03c learned heads, S-sel-t1 (47 selection houses) | +0.018 of +0.037 needed: not met; no validation arm | +0.053 of +0.042 needed: met; validation running | `p2_03c_s3_s_sel_t1_*_0c6977a` |
| Offline reading of the SPLIT head | `columns`: recall 0.030 at precision 0.8 | not read | D-B1 branch DECISIONS, 2026-12-14 |
| CF family in M1 (record pairs with meeting masks) | precision 0.054 (line 0.5), `b_pair` 0.624 (line 0.88): not built | no same-frame pieces | `p2_03c_m1_sam2_13458b1` |
| Same-frame separability, whole history | `not separable`: reach 0.374 at precision 0.5 (line 0.88); AUC 0.954 | not applicable | `p2_03c_s3_same_frame_sam2_0c6977a` |
| `together` teacher, 58 houses, IDF1 frozen / T-CR / `together` | 0.741 / 0.824 / 0.941; node F1 0.515 / 0.575 / 0.638 | not applicable | `p2_03c_s3_together_trial_58_sam2_0c6977a` |
| SF-L, head on row and pair columns | precision 0.448 (line 0.5), reach 0.582 (line 0.30), AUC 0.994: `not learnable` | not applicable | `p2_03c_sf_learn_sam2_0b36aa5` |
| P2-04-0 fold oracle − frozen | +0.035 IDF1, +0.045 node F1; compose − fold −0.032 IDF1 | not applicable | LOG-333, LOG-336 |
| P2-04-0 `on` oracle edge decisions (O-E), recall of observable edge-frames | 0.515 | 0.824 | LOG-336 |
| P2-04-2 `on` check 4 recall / check 5 teacher F1 | 0.627 / 0.547 (lines 0.80 / 0.70): stopped | 0.895 / 0.886: continues | P2-04 branch DECISIONS, 2026-12-15 |
| P2-04-2 `no_carrier` share of observable `on` edge-frames | 48.7 % (66,807 of 137,252) | 17.7 % (25,781 of 145,588) | `p2-04-2-checks-*-60e06fa.json` |
| First paper, moved-object events without a carrier before the move (validation) | 22.2 of 49 per run (45 %) | 3.0 of 50 (6 %) | LOG-337 |

Three readings of this table that the later sections use:

1. With private truth deciding, the existing SAM 2.1 masks support IDF1 0.941 on P2-dev, above the frozen instance
   memory's 0.890 on validation (different sets; a scale, not a comparison). Node F1 stays at 0.638 under the same
   teacher. The identity partition is repairable in principle on these masks; the node column is not.
2. No learned head reaches its line on SAM 2.1: SPLIT (`columns`), same-frame MERGE (`not separable`, SF-L).
3. A teacher MERGE of same-frame pieces does not hold: births for an instance that already has a record rise from
   6,502 (T-CR) to 12,682 (`together`), and 2,395 of 15,327 executed MERGEs fall on a survivor that takes at least
   10. The front end emits the same pieces at the next frame.

## 2. Why the P2-03 and P2-04 sessions pointed at each other

Checked in the records: the hand-offs are circular.

- P2-03 to P2-04: the ruling of 2026-12-07 on co-visible duplicate records (option (a)) sends same-frame pieces to
  the P2-04 grouping; the SF-L consequence repeats it ("the class stays with P2-04").
- P2-04 to P2-03: P2-04-0 does not propose Stage B because the fold belongs to the repair layer (amended on
  2026-12-08 to "owned by candidate family CF" of P2-03c, which was then not built); P2-04-2 stops the SAM 2.1 `on`
  track "as a node-layer limit".

Both name the same layer: a SAM 2.1 record is not one object. They look at two different defects of that layer.

| Defect | Measured as | Seen by | Repair tried |
|---|---|---|---|
| A. One object, several records (pieces and duplicate masks) | 2.57 records per instance; B³ recall 0.776 | P2-03 MERGE side; P2-04 fold | CF, same-frame separability, SF-L: no public rule or head reaches its line; the teacher's MERGE is undone by the next frame |
| B. An object without a record of its own (absorbed, mixed, or never masked) | B³ precision 0.760; `no_carrier` 48.7 % of `on` edge-frames | P2-03 SPLIT side; P2-04 `on` | learned SPLIT: `columns`; the teacher's SPLIT (T-CR) lifts B³ precision to 0.954 |

A repair of A does not repair B: merging two carriers of one object leaves its carrier count at one or more, and a
wrong merge removes a carrier. So the same-frame MERGE line cannot move the P2-04 `on` stop. Not measured: whether
`no_carrier` falls on the T-CR or `together` memory (P2-04-2 ran on the frozen memory), and which share of
`no_carrier` is born at the mask.

## 3. The pipeline was fixed on instance masks: where the assumption enters

The frozen pipeline per frame, with the step at which "one object gives one mask" is assumed. Sources: METHOD
Section 2, PLAN Section 10.1, D-215 with ruling 43, the ruling of 2026-12-07 on co-visible duplicates.

| Stage | Frozen choice | Holds on instance masks | On SAM 2.1 |
|---|---|---|---|
| Render | 224 x 224, field of view 90° | same | SAM 2.1 sees a 224 px frame; a 0.1 m object at 2 m is about 6 px wide |
| Mask | SAM 2.1 Hiera Small AMG per frame: 32 x 32 points, `pred_iou_thresh` 0.8, `stability_score_thresh` 0.95, box NMS 0.7, three masks per point; no video propagation, no SAM 2.1 memory | one disjoint mask per object | nested and near-duplicate masks; the cache does not record which of the three per-point outputs a mask came from, and a whole whose box is close to a part's is suppressed (P2-04-P Section 3) |
| Admission | at least 196 px, at most 64 per frame | 18.9 % of in-scope objects never admitted | same floor; small objects on a support may have no mask of their own |
| Descriptor | DINOv2 patch mean over the mask on the 224 px frame | context-heavy below 196 px | same; a part mask describes the part |
| Assignment | one-to-one Hungarian: one fragment per record and frame | one fragment per object, so nothing is lost | a second piece of an object cannot bind to the record its sibling took: it is born again or binds another record |
| Training label (ruling X1) | of several same-frame fragments of one object, only the largest is labelled | never triggers | the other pieces are outside the loss; their scores were never trained |
| Deduplication and MERGE symptoms | cosine at least 0.6 and `never_together` or `reborn` | two records of one object never share a frame | pieces share frames, so the pair is never offered (966 of 1,290 needed MERGEs) |
| SPLIT symptom s1 | two same-frame fragments in one record mark a conflation | true | false for pieces; s1 is `off` on SAM 2.1 |

Reading: B1, CR, CF and SF-L all repair records after this pipeline has run. None changes the stage that
generates the error. The existing figures (`docs/reviews/figures/p2_s3_merge_gallery_sam2/` on the D-B1 branch;
`outputs/data-source-review/p2_02_hc_merge_examples/sam_pieces_01541.png`, not versioned) show that the pieces are
stable: a sofa's cushions, a bed's rails and mattress, the side and the screen of a television are each held by one
record over hundreds of frames. The memory tracks parts consistently; what differs from the truth is the level at
which an object is cut.

## 4. Options

Each option states (1) the problem, (2) why the mechanism addresses it, (3) its assumptions, (4) what would
falsify it. Compute figures are estimates from earlier receipts, not measurements.

### ST. Stage trace and case atlas of SAM 2.1 object-frames (read-only; the user's request of 2026-12-16)

Subsumes recommendation R1 of the D-B1 session (the three-way split of `no_carrier`).

Run on 2026-12-16 after the user's release; the reading is `docs/reviews/2026-12-16_p2_sam2_st_reading.md`.

1. *Problem.* It is not known at which stage an object stops being one record: mask, admission, assignment,
   record drift. Every repair so far was designed without that split, and only failures were inspected.
2. *Mechanism.* For every in-scope object X visible with at least 196 px in the private instance map of a frame
   (58 SAM 2.1 P2-dev houses, seed 7, the stored frozen `observe` jobs), classify three stages:
   - **Mask.** `own` (one admitted mask with majority X covering at least half of X's visible pixels); `pieces`
     (two or more admitted masks with majority X; sub-kinds near-duplicate: nested at containment 0.9 with pixel
     ratio at least 0.5; part in whole: nested, ratio below 0.5; disjoint parts); `partial` (one mask, coverage
     below half); `absorbed` (no mask with majority X, and at least half of X lies in an admitted mask of another
     majority, split by that majority: X's support, a neighbour, structure); `below floor` (masks of X exist only
     under 196 px, if the cache keeps them); `none`.
   - **Assignment.** Per fragment of X: BIND or REACTIVATE to X's carrier, to a second carrier of X, to a record
     of another majority, to a record without a majority; BIRTH while a carrier exists; first BIRTH.
   - **Record.** X has one carrier, several, or none; if none: never had one, lost by majority drift, by a fold,
     by RETRACT.
   Outputs: (a) the count table of the three stages and their transitions, with the `on` edge-frames of P2-04-2
   as a stratum (check: the `no_carrier` count equals 66,807 if the P2-04 truth reader is used); (b) an atlas of
   cards, each with the frame, the instance outline, every SAM mask with its admission, the atom and target of
   each fragment and the record's majority: per failure class a fixed number of cases drawn at random with a fixed
   seed, and for each a **matched correct case** (same type, same size bin, same house where one exists); (c) a
   **rule ledger**: for each candidate discrimination rule over same-frame mask pairs, the same-object pairs it
   joins (fixed) and the different-object pairs it joins (broken), by relation and by type pair, with the objects
   that would lose their only mask. Rules are written from the cards of the houses at even list positions and
   counted on the odd ones. Candidates fixed now: containment at 0.9; containment with pixel ratio at least 0.5;
   containment with a crop-cosine floor; the SF-L head's held-out score. Rules written from the cards are added
   before the odd houses are counted.
3. *Assumptions.* The majority label of a mask stands for its object; the frozen `observe` jobs and caches of
   P2-dev are on westc as P2-02i left them. The cache holds nothing under 196 px and no per-point output index
   (P2-04-P Section 3), so the class `below floor` is not separable from `none` on this cache and is reported with
   it. Structural instances (floor, wall, door, window, ceiling) are traced as a separate stratum for R1
   (Section 8).
4. *Falsifier.* If the count table puts most failures in one stage, the options of the other stages are
   closed. If no rule in the ledger joins same-object pairs without joining a comparable number of
   different-object pairs on the odd houses, front-end grouping by a public rule is closed, as CF and the
   same-frame separability reading already suggest at the record level (among record pairs with two in-scope
   majorities, nested pairs are one instance in 54 %).

Cost: CPU only, one pass over 65,634 frames plus a ledger replay; P2-02f read the 45,826 validation frames in
about 1.5 CPU-h (LOG-326). Estimate under 10 CPU-h, not measured. Main-question decision it changes: which of GR, MK, RS, VP below is proposed, and
whether paper two's SAM 2.1 contribution sits at the mask, the assignment or the record.

### GR. Grouping before association, measured in closed loop on the frozen memory

Registered and run on 2026-12-16: `docs/reviews/2026-12-16_p2_sam2_gr_registration.md` (Full run). O-G +0.142
IDF1 and +0.115 node F1 over frozen, so GR does not close; R-G +0.067 / +0.062, 46.8 % of the ceiling, `short`.
The learned grouping L-G (user ruling of 2026-12-16) is registered, not run:
`docs/reviews/2026-12-16_p2_sam2_lg_registration.md`.

1. *Problem.* Defect A is regenerated at every frame, so a record-level MERGE does not hold (Section 1, reading 3).
2. *Mechanism.* Join same-object masks of one frame into one fragment before the assignment, so that the
   one-to-one assumption holds again. Two arms on the 58 P2-dev houses, frozen SAM 2.1 memory, no retraining:
   **O-G**, pieces joined by private truth (the ceiling of front-end grouping), and **R-G**, pieces joined by the
   best rule of ST's ledger. A nested piece is dropped; disjoint pieces are joined with a pixel-weighted
   descriptor mean, a stated approximation. Read: IDF1, node F1, B³, records per instance, births for an instance
   with a record, `no_carrier`.
3. *Assumptions.* The frozen heads, trained on ungrouped fragments, accept grouped ones; the approximation of the
   joined descriptor is close enough. Both bias O-G downward as a ceiling.
4. *Falsifier.* O-G minus frozen below +0.035 IDF1 (the fold oracle of P2-04-0) or node F1 not above frozen:
   grouping at the front end is worth no more than folding after the fact and the track closes. R-G far below
   O-G with `no_carrier` rising: the rule costs the small objects it absorbs.

Cost: about 14 CPU-h per arm (the frozen jobs of 47 selection houses took 11.4 job-hours). Needs a ruling, a
registered line and reviewed code. Runs only after ST.

### PO. A persistent `part_of` edge against the `together` MERGE (item 3 (a) of the ruling of 2026-12-15)

Handed to this session by the coordinating session on 2026-12-16 (Section 8). Approved by the user on 2026-12-15
as a reported reading inside P2-04-2; it has not run and needs its own go and a reviewed compose job.

1. *Problem.* The same as GR: a MERGE of pieces is undone by the next frame.
2. *Mechanism.* Leave the piece records in place and store one `part_of` edge between them; the object is read
   through the object view. An edge is decided once and is not undone when the front end emits the pieces again.
   Reading: check 3 of P2-04-P on the SAM 2.1 T-CR base, compose against the `together` MERGE, whose 58 jobs are
   stored.
3. *Assumptions.* Piece records are stable (the existing figures suggest so); the T-CR base, a teacher memory, is
   an acceptable base for a bound.
4. *Falsifier.* Compose below `together` on IDF1 and node F1 by more than the intervals, as compose was below fold
   on the frozen base (−0.032 IDF1, LOG-333): then keeping pieces as parts is worth less than joining them, and
   the grouping belongs before the association (GR) or at the mask (MK).

Cost: not estimated here; the plan gave about 60 CPU-h for the P2-04-2 ceilings. GR and PO are the two ways to
make a grouping persist, and ST's count of how stable the pieces are says which to run first.

### MK. Mask selection at the generator (GPU pilot)

1. *Problem.* The pipeline keeps every AMG mask that passes NMS as if it were an instance mask and discards the
   hierarchy SAM 2.1 itself produces (three masks per point: whole, part, subpart).
2. *Mechanism.* Re-run the AMG on about 10 P2-dev houses under variants fixed in advance (largest passing mask
   per point; containment suppression; denser points) and read only ST's mask-stage table per variant. This is
   option (b) of ruling 102-7 (item 84-6), deferred in paper one because its second table asked whether the
   conclusion holds under SAM 2.1, not how to make SAM 2.1 best.
3. *Assumptions.* The whole-object mask exists among the per-point outputs at 224 px; a GPU host is switched on.
   P2-04-0 already counts the wholes in the existing cache (`whole_coverage` of
   `results/p2_04_inventory_cd4c21e.json`, P2-dev): of 40,946 same-frame piece groups, 22,215 (54 %) also hold an
   admitted mask covering at least 0.9 of the instance's visible pixels; of 2,345 instances with pieces, 2,066
   (88 %) have such a mask in some group (read from the export's field names; the counting code was not
   re-read). For about half of the groups a containment rule on the existing cache
   could keep the whole without a GPU run (a GR arm); MK is for the other half. This step is P2-04-F1 of P2-04-P
   (all three outputs kept with their index), which is registered as optional with its own ruling.
4. *Falsifier.* No variant raises `own` without raising `absorbed` (whole-first selection swallows objects on
   their support).

Cost: about 4 GPU-h per variant (1.24 s per frame on an RTX 4080 SUPER, LOG-240). A change of the mask layer
needs the user to lift ruling 102-7 and the ruling R1 of 2026-12-08 for paper two, and a full adoption rebuilds
the SAM 2.1 cache and the heads trained on it.

### RS. Render size above 224 px (GPU pilot)

1. *Problem.* SAM 2.1 works on a 1,024 px input; at 224 px a small object is a few pixels and may share a mask
   with its support.
2. *Mechanism.* Re-render about 5 P2-dev houses at 448 px along the stored trajectories and read ST's mask-stage
   table at both sizes.
3. *Assumptions.* The stored actions reproduce the episode at another size (not verified); the floor of 196 px is
   scaled with the frame.
4. *Falsifier.* `absorbed` and `pieces` do not fall at 448 px.

Cost: about 4 to 6 GPU-h for the pilot. Full adoption regenerates the data, both caches and the base memory, so
it is a new base for paper two rather than a repair; proposed only if ST puts the failures at the mask.

### VP. SAM 2.1 video propagation (probe)

1. *Problem.* The pipeline calls SAM 2.1 frame by frame and does not use its memory, so the cut of an object can
   change between frames.
2. *Mechanism.* Prompt on key frames and propagate masklets, so that a mask keeps its level and its track within
   a visit.
3. *Assumptions.* Propagation survives steps of 0.25 m and the rotation steps at 224 px (not known); association
   by the front end does not empty the first paper's association claim.
4. *Falsifier.* ST shows pieces that are already stable across frames (the existing figures suggest so), in which
   case consistency over time is not the missing property.

Cost: new front-end code and a GPU run; not estimated. Ranked last.

### SF. The open SF-L ruling

- **A (recommended): accept `not learnable` as registered.** The line was frozen before the run and missed on
  precision in both halves (0.446, 0.451). Reading 3 of Section 1 holds whatever the head's precision: a
  record-level MERGE is undone by the next frame. The pair columns that doubled average precision (0.22 to 0.49)
  enter ST's ledger as one candidate rule, at the stage where a decision persists.
- **B: re-test on P2-dev2 with a margin rule frozen first.** Needs the `together` teacher on the 59 P2-dev2 houses
  (about 20 CPU-h by the trial's `cpu_seconds`, up to 23.6 GiB per job) and a decision naming those houses (cap of
  the P2-03c ruling). A pass leads to a closed-loop pilot that still meets reading 3.
- Not measured under either option: whether the 7,308 false acceptances that join two records without in-scope
  evidence (`oo`) harm node F1. ST reads the evaluator's treatment of such records first, at no compute cost.

## 5. Ranking by information per compute

| Rank | Option | Cost (estimate) | Decision it settles |
|---|---|---|---|
| 1 | ST | under 10 CPU-h | the stage of failure; which later option exists; the trade-off of each grouping rule |
| 2 | GR | about 28 CPU-h | whether grouping before association beats folding after, and what a public rule keeps of it |
| 3 | PO | not estimated (order of the P2-04-2 ceilings, about 60 CPU-h) | whether a stored edge holds where a MERGE is undone |
| 4 | MK | about 4 GPU-h per variant | whether the generator holds the whole-object mask for the groups that lack one |
| 5 | SF option B | about 20 CPU-h, memory-bound | only the threshold transfer of one head |
| 6 | RS | 4 to 6 GPU-h, then a new base | whether 224 px is the limit |
| 7 | VP | not estimated | consistency over time |

## 6. Decisions for the user

1. **ST: run form.** Recommended: an exploratory read-only script on westc, with the classes, thresholds, sampling
   seed and the even and odd house split of Section 4 fixed by this document; no claim rests on it, as for the
   attribution reading and the MERGE gallery of 2026-12-14; the slot is agreed with the coordinating session.
   Alternative (b): reviewed code under D-059 before the run, about a day later, citable. Alternative (c): only
   the three-way split of `no_carrier`, without masks, cards or ledger.
   Approval sentence: 「ST 按推荐：探索性只读脚本，按文档第 4 节的定义在 westc 上跑 58 栋，出计数表、正负案例图册和规则账本」
2. **SF-L.** Recommended: option A. Approval sentence: 「SF-L 接受阴性（A），对列交给 ST 的规则账本」.
   Alternative: 「SF-L 走 B，在 P2-dev2 上重测，先冻结带余量的阈值规则」.
3. **GR, PO, MK, RS, VP.** No ruling now; each is proposed with its own line after ST is read. PO is already
   approved as a reported reading (2026-12-15) and still needs its go.

## 7. Not verified

- Whether the SAM 2.1 cache keeps the AMG scores (it keeps no mask under 196 px and no per-point index).
- Whether the compose job of item 3 (a) and the R3-a code are written on branch `claude/p2-04-exec-a48e27`
  (batches 1 to 3 cover `on` and R3-b).
- Whether stored trajectories re-render identically at another size.
- Whether the frozen `observe` jobs and P2-dev caches are still complete on westc.
- The "blurred PNG" conversation the user refers to was not available to this session; the atlas follows the
  format of the MERGE gallery of 2026-12-14.
- The share of `no_carrier` born at the mask. LOG-337 gives a prior on validation events: of 111 moved-object
  events without a carrier, 25 never produced a fragment before the move and 86 had fragments but no record with
  the object as majority.

## 8. Scope added by the coordinating session (2026-12-16)

A message of the coordinating session, not typed by the user: it moves ownership and approves no run. The P2-04
execution session keeps the instance work.

| Item | What it is (P2-04-P) | Where it sits in this proposal |
|---|---|---|
| R3-a | grouping of SAM 2.1 same-frame pieces below the instance; scored only through the object view; defined for SAM 2.1 only | defect A; options GR and PO. The edge store, pair features, seal and teacher of `src/identity_revision/p2_04a_*.py` are front-end agnostic by the P2-04 session's account and can be reused (not checked here) |
| Item 3 (a) | compose against the `together` MERGE on the SAM 2.1 T-CR base; reported only (ruling of 2026-12-15) | option PO; it is the R3-a bound |
| R1 | surface grouping, reported only | a stratum of ST. Evidence on P2-dev (`structural_records` of `results/p2_04_inventory_cd4c21e.json`): SAM 2.1 holds 713 records for 242 floors (2.9 per room; 2.8 on validation, LOG-326), 3,564 for 774 walls, 998 for 214 doors, 842 for 181 windows; instance holds 304 for 250 floors |

Also recorded: R3-b `part_of` on SAM 2.1 keeps its own checks under P2-04-P, and a SAM 2.1 R3-b line is agreed
with this session and the coordinating session before it enters a go sheet. The SF-L work directories on westc
(`/root/Rb-ERI-sfl`, `/root/autodl-tmp/p2-03c-2/s3/sf_learn`, 1.6 GB of tables) are kept. LOG-338 and LOG-339 are
taken; a LOG number is asked of the coordinating session.
