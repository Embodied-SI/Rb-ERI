# ST reading: stage trace, case atlas and rule ledger of SAM 2.1 object-frames (P2-dev)

Date: 2026-12-16. Branch `claude/sam2-rescue-7661b8`. Option ST of
`docs/reviews/2026-12-16_p2_sam2_rescue_proposal.md` (Section 4), released by the user on 2026-12-16 in the
exploratory form.

Status: **run, exploratory**. The code was not reviewed before it ran, so every count below is a diagnostic and
supports no paper claim. Nothing here changes a metric, a label, a threshold of the pipeline, a split or a budget.
No test file and no S3-05 run file was read.

## 1. What ran

- Input: the stored P2-03b `p2_02i` observe jobs (SAM 2.1, seed 7, frozen memory of `dea8c20`, no repair) of the
  58 P2-dev houses, 65,634 frames, with their caches and private instance images. Read-only.
- Code: `src/identity_revision/p2_st_trace.py` (definitions), `ops/p2/p2_st_job.py` (one house),
  `ops/p2/p2_st.py` (`run`, `report`), `ops/p2/p2_st_atlas.py` (cards), `tests/test_p2_st_trace.py` (9 tests).
  Trace jobs ran at `0f0d90c` (private level) and `c9722b2` (base level); the exports were written at `0794627`.
- Host: westc, 8 workers at nice 19 beside another session's 20 jobs. Private level 6.4 CPU-h of job time, base
  level 3.7 CPU-h, peak 653 and 666 MiB per worker.
- Checks, all 58 jobs of both levels: mask digests equal to the cache (0 mismatches); at the private level the
  recomputed label of every mask equals the label stored by the observe job (0 mismatches) and the ledger rebuilt
  by the trace reproduces the released conflation and fragmentation analysis of every job.
- Exports: `results/p2_st_trace_sam2_private_0794627.json` (sha256 `39a6821d…`),
  `results/p2_st_trace_sam2_base_0794627.json` (sha256 `9af88904…`). Cards:
  `docs/reviews/figures/p2_st/` (four of 22 sheets, with `atlas.json` naming all 88 failure cases and their
  matched correct cases; seed 20261216, 8 cases per class, even houses, private level).

Units. An **object-frame** is an in-scope private instance with at least 196 px in the private instance image
of a frame. The **mask stage** classes are `own` (one mask labelled with the object covers at least half of it),
`pieces` (two or more masks labelled with it), `partial` (one mask, under half), `absorbed` (no mask of it, and
one mask of another label holds at least half of it), `none`. The **record stage** counts the object's carriers
that are not retracted after the frame: `one`, `several`, or none with the reason. Structural instances and
floors are traced as separate strata and are not discussed here (they are in the exports).

Two levels. The private map gives every drawer and door of a piece of furniture its own instance
(`Dresser|4|1___2` beside `Dresser|4|1`). The **private level** is the evaluator's truth. The **base level**
merges those part instances into their base, recomputes the mask labels with the frozen dominance rule and runs
the same ledger on them. The base level was added after the cards of the trial house showed the effect; it is a
second reading and changes no metric.

## 2. Count table

Object scope, all 58 houses.

| Mask stage | Private level | | Base level | |
|---|---:|---:|---:|---:|
| object-frames | 249,905 | | 217,432 | |
| `own` | 118,198 | 47.3 % | 123,084 | 56.6 % |
| `pieces` | 40,918 | 16.4 % | 43,567 | 20.0 % |
| `partial` | 9,118 | 3.6 % | 8,776 | 4.0 % |
| `absorbed` | 34,036 | 13.6 % | 1,571 | 0.7 % |
| `none` | 47,635 | 19.1 % | 40,434 | 18.6 % |

| Record stage (after the frame) | Private level | | Base level | |
|---|---:|---:|---:|---:|
| `one` carrier | 95,748 | 38.3 % | 92,483 | 42.5 % |
| `several` carriers | 91,133 | 36.5 % | 98,643 | 45.4 % |
| none, never held and no own mask yet | 25,960 | 10.4 % | 4,097 | 1.9 % |
| none, lost by majority drift | 13,484 | 5.4 % | 8,161 | 3.8 % |
| none, lost by a fold | 12,876 | 5.2 % | 9,580 | 4.4 % |
| none, masks seen but never a majority | 10,136 | 4.1 % | 3,939 | 1.8 % |
| none, retracted | 568 | 0.2 % | 529 | 0.2 % |

Readings.

1. **Absorption is the part granularity of the truth.** At the private level 37,931 object-frames (15.2 %) are
   part instances; 71.3 % of them are `absorbed` and 19.1 % `none`. A SAM 2.1 mask of the whole dresser has no
   dominant private instance and stays unlabelled (25,742 of the 34,036 absorbers are unlabelled masks). At the
   base level `absorbed` falls from 13.6 % to 0.7 %, and 11,273 masks gain a label. What is left is 1,571
   object-frames, led by a television stand inside a mask labelled with its television (479).
2. **The fully correct chain is a quarter of the object-frames.** `own`, bound to the object's first carrier, one
   carrier: 59,643 (27.4 %) at the base level, 57,445 (23.0 %) at the private level.
3. **A clean mask does not give a clean record.** Of the 123,084 `own` object-frames (base level), 54.7 % have one
   carrier, 36.3 % several and 9.0 % none. The frame itself is fine in these cases; the record state is inherited.
4. **`none` is no mask at all, on thin or small objects.** 39,307 of the 40,434 `none` object-frames have under
   5 % of their pixels inside any admitted mask. By type: Cart 85.8 %, HousePlant 70.9 %, Chair 43.6 %,
   DiningTable 41.9 %, TVStand 33.1 %, Sink 32.4 %. By visible size: 31.2 % at 196 to 399 px, 16.6 % at 400 to
   1,599 px, 11.2 % at 1,600 to 6,399 px, 7.3 % above. In 70 % of the `none` object-frames the memory already
   holds one or several carriers of the object, so the frame adds no evidence and removes none.
5. **`pieces` grows with size:** 3.3 %, 14.7 %, 38.4 % and 57.7 % in the four size bins (base level). Kinds:
   near-duplicate 36.6 %, part in whole 29.2 %, touching 18.6 %, apart 8.0 %, overlapping 7.5 %. A mask covering
   at least 0.9 of the object is among the admitted masks in 54.9 % of the `pieces` object-frames (P2-04-0 counted
   54 % with its own reader): 72.5 % of the near-duplicates and 91.1 % of part in whole, against 5.0 % of
   touching, 9.2 % of overlapping and 2.3 % of apart pieces.

## 3. Where the duplicate records are born

Record transitions per object-frame (before the frame to after it), object scope.

| | Private level | Base level |
|---|---:|---:|
| entries into `several` | 5,176 | 5,261 |
| of them on a `pieces` frame | 4,232 (81.8 %) | 4,453 (84.6 %) |
| of them on an `own` frame | 761 | 667 |
| exits from `several` | 1,991 | 2,004 |
| BIRTH of a mask of an object without a carrier | 4,879 | 4,586 |
| BIRTH of a mask of an object that has a live carrier | 8,045 | 8,739 |

- More than four of five duplicate carriers appear in a frame in which the front end cut the object into several
  masks. The one-to-one assignment gives the first carrier to one mask; the other mask is bound to a second
  carrier, to another record, or is born.
- `several` is entered about 2.6 times as often as it is left. Once the object has two carriers, later frames
  with a single clean mask keep both alive (Section 2, reading 3). Of the `pieces` object-frames, 78.7 % end with
  several carriers.
- Births of a mask of an object that already has a live carrier outnumber first births (1.9 to 1 at the base
  level).

**The cut is not stable from frame to frame.** For objects that are object-frames in two consecutive frames
(170,560 steps, base level): an `own` object is `own` again in 80.5 % and `pieces` in 11.9 %; a `pieces` object
is `pieces` again in 60.5 % and `own` in 30.0 %; of the 21,615 `pieces` to `pieces` steps, 40.2 % change the
number of masks. A step is one action of the agent, so part of this is the change of view.

## 4. Cards

Each card shows the frame with the instance outline, the masks touching the instance, the atom and target of
each mask and the record class; under each failure case is a correct case (`own`, bound to the first carrier,
one carrier) of the same type and size bin, from the same house where one exists. I read 32 of the 88 cards of
the even houses and 12 of the trial house. The statements below are hypotheses from those cards; the counts in
Sections 2, 3 and 5 are the test.

- `figures/p2_st/pieces_part_in_whole_1.jpg`. GarbageCan in train-02151: one mask at tick 385 (correct case),
  two at tick 386 (the whole bin and its lid); the lid is born while the carrier exists and the object has two
  carriers from then on. The other cards on the sheet show a second small mask (a part of a teddy bear, the
  basin of a sink, the top of a dresser) inside a whole mask.
- `figures/p2_st/pieces_separate_1.jpg`. Touching pieces: the inner faces of an open box (three masks), a bed
  cut at its blanket, a television and a painting cut at the image border. No mask of the whole exists in
  these frames.
- `figures/p2_st/none_2.jpg`. No mask on a dresser filling a corner of the image (2,454 and 3,674 px), on a
  distant dining table, on a painting at the image border. The matched cases show the same object types with
  one clean mask from another view.
- `figures/p2_st/absorbed_object_1.jpg`. All four failure cases are drawers (`___k`) inside the mask of their
  dresser or television stand: the effect of Section 2, reading 1.

Sheets of the classes `own_several_carriers` and `own_no_carrier` (not committed, named in `atlas.json`) show
single clean masks: the first class carries a duplicate born earlier; in the second the mask is bound to the
record of another instance of the same type (two paintings) or to a record without a majority.

## 5. Rule ledger

A rule joins two masks of one frame, which here means dropping the smaller. `fixed`: joined pairs of one object.
`broken`: joined pairs of two different objects, or of an object and a structure. `lost only mask`: broken pairs
whose smaller mask is the only mask of its object in the frame. Reach: fixed over all same-object pairs of the
half, apart ones included. Rules were written from the even houses (29 houses) and counted on the odd ones: the
containment rules were fixed before the run; the cosine rules per relation were added from the even-house counts
and cards and committed (`eb98a57`) before any odd house was counted; each floor is chosen on the even houses by
one rule (the lowest of 0.0 to 0.9 that reaches precision 0.9, else the floor of highest precision).

Odd houses, private level (39,376 same-object pairs: nested 41.8 %, touching 23.6 %, overlapping 7.7 %, apart
26.8 %):

| Rule | Fixed | Broken | Lost only mask | Precision | Reach |
|---|---:|---:|---:|---:|---:|
| nested, pixel ratio ≥ 0.5 (near-duplicate) | 8,104 | 3 | 1 | 1.000 | 0.206 |
| nested, pixel ratio < 0.5 | 8,372 | 2,041 | 1,630 | 0.804 | 0.213 |
| nested (containment ≥ 0.9) | 16,476 | 2,044 | 1,631 | 0.890 | 0.418 |
| nested, cosine ≥ 0.4 (floor from the even houses) | 16,470 | 1,895 | 1,524 | 0.897 | 0.418 |
| overlapping, cosine ≥ 0.8 | 1,448 | 305 | 163 | 0.826 | 0.037 |
| touching, cosine ≥ 0.8 | 3,443 | 1,145 | 652 | 0.750 | 0.087 |
| the three cosine rules together | 21,361 | 3,345 | 2,339 | 0.865 | 0.542 |

The even houses give the same picture (nested 0.895, near-duplicate 0.999, touching 0.808, together 0.878), and
so does the base level on the odd houses (near-duplicate 8,386 fixed against 3 broken; nested 17,668 against
2,080; touching 3,785 against 889; together 21,894 against 3,030, precision 0.878, reach 0.498).

Trade-off, by rule.

- **Near-duplicates can be dropped at no cost**: 8,104 fixed against 3 broken on the odd houses. This removes
  a fifth of the same-object pairs.
- **Dropping every nested mask costs real objects.** The 2,044 broken pairs are small objects on their support:
  Pillow in Bed (240), Painting in wall (142), Book in DiningTable (124), Laptop in DiningTable (81), Television
  in TVStand (64); 1,631 of them lose their only mask in that frame. The floor chosen by the registered floor rule
  (0.4) barely separates them.
- **A higher cosine floor separates most of them.** The curve of the nested relation on the odd houses, read
  after the rule was fixed and therefore not a registered rule: at cosine ≥ 0.8, 15,214 fixed against 436 broken
  (precision 0.972; even houses 16,909 against 424, 0.976); at ≥ 0.9, 12,186 against 113 (0.991). A part of an
  object looks like the object; a pillow does not look like the bed.
- **Adjacency does not work.** Without a floor a touching rule joins 9,290 same-object pairs and 126,638 broken
  ones. At the best floor it reaches 0.75 precision with a third of the touching pairs, and the broken pairs are
  two pillows, a pillow on a bed, a bed against a wall.
- **Not reachable by any rule over pairs of one frame:** the apart pieces (26.8 % of the same-object pairs) and
  every `none` object-frame.

The same counts answer the question for the correct cases: a rule is free when `broken` and `lost only mask`
stay near zero, which holds for the near-duplicate rule and, on the curve, for nested pairs at a cosine of 0.8
or more.

## 6. Reading against the falsifiers of ST and the open options

- *Falsifier 1 (one stage holds most failures).* Not met as stated: at the base level 43.4 % of the
  object-frames lack a clean mask, and 45.3 % of the clean ones lack a clean record. The two are one chain,
  however: the record-stage duplicates are born on `pieces` frames (Section 3) and persist. The source is the
  mask stage; the record stage keeps the damage.
- *Falsifier 2 (no rule separates).* Not met for nested pairs, which are 42 % of the same-object pairs. Met for
  touching, overlapping and apart pieces with the features tried here (containment, pixel ratio, descriptor
  cosine).
- **GR** (grouping before association, closed loop). Supported in a narrower form: the ledger gives a public rule
  for nested pieces, and the duplicates are born at the frames that rule acts on. What ST cannot give is the
  closed-loop effect: fewer births of duplicates, against the nested small objects dropped. The private-truth arm
  O-G remains the ceiling to measure first.
- **MK** (mask selection at the generator). ST gives it two targets: touching pieces, for which the cache holds a
  whole mask in 5 % of the cases, and `none` (18.6 %). The cache cannot say whether the generator proposed masks
  there and the admission dropped them (floor of 196 px, cap of 64 masks, quality thresholds) or proposed none.
- **RS** (render size). `none` falls with visible size (31.2 % to 7.3 %), `pieces` rises with it (3.3 % to
  57.7 %). A larger render would plausibly trade one for the other; ST does not measure it.
- **PO** (persistent `part_of` edge). Its assumption that pieces are stable holds only in part: a `pieces` object
  is `pieces` again in the next frame in 60.5 %, with the same number of masks in 36 %.
- **VP** (video propagation). Its falsifier (pieces already stable across frames) is not met, so VP stays open.
- **Part instances.** Which level paper two scores SAM 2.1 on is a ruling for the user (Section 8). ST reports
  both.

## 7. Deviations and limits

- The westc slot was taken at night without the coordinating session's answer (it was waiting on the user): one
  worker for the trial, then 8 workers at nice 19. Recorded in the shared note.
- The SF-L head's score is defined on record pairs and was not recounted on mask pairs. Its own export stands
  (precision 0.448 at reach 0.582).
- The stratum of the `on` edge-frames of P2-04-2 and the check against its 66,807 `no_carrier` count were not
  implemented.
- The base level, the cosine rules for touching and overlapping pairs, and the frame-to-frame table were added
  during the run (commits `c9722b2`, `eb98a57`, `0794627`); the first two precede the count of the odd houses,
  the third has no rule.
- The ledger counts mask pairs of one frame. It does not run the memory, so the effect of a rule on IDF1, node
  F1 or the number of records is not known.
- The cosine is the cosine of the projected ReID descriptors of the two masks as the observe job used them.
- `none` and masks under 196 px are not separable on this cache.
- 32 of 88 cards of the even houses were read. Card statements are hypotheses.
- No EXECUTE.md or DECISIONS.md entry was written: LOG numbers are assigned by the coordinating session.
- D-059: the ST code is unreviewed. A registered experiment that reuses these definitions needs the review first.

## 8. Decisions for the user

Ruled on 2026-12-16: item 1 (c), both levels reported ("真值口径按 (c)，两口径并报"); item 2 GR ("登记 GR", registered
in `docs/reviews/2026-12-16_p2_sam2_gr_registration.md`); item 3 A, the SF-L negative is accepted ("SF-L 接受阴性（A）").
The text below is the question as it was put.

1. **Level of the truth for SAM 2.1 (part instances).** Options: (a) keep the private level only; (b) score SAM
   2.1 at the base level, with drawers and doors merged into their furniture; (c) report both and decide the
   metric together with R3-b (`part_of`). Effect: at the private level 13.6 % of the object-frames are
   `absorbed` and 10.4 % never get a record, and no front end that masks a dresser as one object can change
   that; at the base level the same figures are 0.7 % and 1.9 %. Option (b) changes the labels of 11,273 masks
   and every identity metric of paper two on SAM 2.1; it does not touch paper one. Recommended: (c).
2. **Next option.** Recommended: **GR**, two closed-loop arms on the 58 P2-dev houses with the frozen memory, no
   retraining: O-G (pieces joined by private truth, the ceiling) and R-G (a mask nested in a larger one at
   containment ≥ 0.9 is dropped when the pixel ratio is at least 0.5 or the cosine at least 0.8). About 14 CPU-h
   per arm; needs a registered line with thresholds frozen first, and reviewed code. Alternatives: **MK** first
   (GPU pilot, about 4 GPU-h per variant, answers `none` and the touching pieces, needs rulings 102-7 and R1
   lifted for paper two); **PO** first (about 60 CPU-h, its stability assumption holds in part); stop SAM 2.1
   work here.
3. **SF-L** (open since the proposal). Recommended: A, accept the negative.
