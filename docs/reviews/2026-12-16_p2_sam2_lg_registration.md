# L-G: learned grouping before association on the frozen SAM 2.1 memory (registration)

Date: 2026-12-16. Paper two (D-225), stage P2-S2, branch `claude/sam2-rescue-7661b8`.
Status: **registered, implemented, not run.** The user ruled on 2026-12-16 "登记学习式分组" after the GR full
run (`docs/reviews/2026-12-16_p2_sam2_gr_registration.md`, full-run section). The code below has not been
reviewed by the user and has run only on hand-made data. No run starts before the user's code review (D-059),
the user's release and a slot on westc from the coordinating session.

## 1. Question

GR showed on the 58 SAM 2.1 P2-dev houses that grouping a frame's masks by the private label before the
assignment (O-G) raises IDF1 by +0.142 and node F1 by +0.115 over the frozen memory, and that the public rule
R-G reaches 46.8 % of that IDF1 gain (`short`). The rule joins only nested masks; O-G also joins touching,
overlapping and apart pieces of one object, and R-G moves about one correctly separated object-frame into
`absorbed` for every twelve it repairs.

L-G asks whether a head trained on public pair fields to imitate O-G's grouping closes more of the gap than the
rule, in closed loop, without making node F1 worse. The question it decides for the main line: whether a learned
front-end grouping is a component of paper two, or whether the grouping track stops at the rule.

## 2. Arms

All arms use the frozen `dea8c20` memory, heads, configuration and evaluator, SAM 2.1 front end, memory seed 7.

| Arm | Frame given to the memory | Source |
|---|---|---|
| `frozen` (control) | the released cache | released P2-03b `p2_02i` observe jobs |
| `R-G` | GR's rule | GR full run, `results/p2_gr_sam2_40a5866.json` |
| `O-G` (ceiling) | GR's private-label grouping | GR full run |
| `L-G` | masks grouped by the pair head of seed 7, each group through O-G's plan | new |

L-G per frame with two or more masks:

1. every unordered mask pair gets the public fields of Section 4 (`p2_lg_pairs.frame_pairs`);
2. the head gives each pair a probability that O-G would group it;
3. average linkage over the frame's masks joins two clusters while the mean probability across them is at least
   0.5 (`p2_lg_pairs.average_linkage`); single linkage would chain a group through one confident pair;
4. each group of two or more masks goes through O-G's own plan (`p2_gr_grouping.group_plan`): a mask nested in a
   larger member is removed, the rest are joined into their union with the frozen builder's geometry, and a join
   the depth does not support is refused (C3 of GR).

L-G reads no label at grouping time. Steps 4 and the cache writer are GR's code; only the source of the groups
differs from O-G.

## 3. Data and read boundary

Houses (`ops/p2/p2_lg.py`, `house_lists`), all from the S3 train manifest and the SAM 2.1 cache
`s3-02-sam2-3f6ef1d/train`:

| Set | Rule | Houses | Frames |
|---|---|---|---|
| L-G training | ruling 104-1 training houses (first 240 of the manifest) with a SAM 2.1 cache, without P2-dev and P2-dev2 | 85 | 88,041 |
| L-G selection | ruling 104-1 selection houses (last 60) with a SAM 2.1 cache | 47 | 49,433 |
| P2-dev (read) | the first 60 of `boundary.p2_dev_episodes(..., extended=True)`; 58 with SAM 2.1 | 58 | |
| P2-dev2 (kept out) | the next 60; 59 with SAM 2.1 | | |

- P2-dev and P2-dev2 lie inside the 104-1 training houses. Both are removed from the training and selection
  lists; the pair job refuses a house of either list. P2-dev2 is kept unread for a later confirmation reading.
- The pair tables read, per sampled frame, the sealed cache frame and masks, the public record and depth (the
  frame digest recomputed), the frozen ReID projection, and the private record and instance image for the
  target. The labels are recomputed with ST's functions and the frozen dominance rule at 0.5 share, the same
  labels O-G read through the observe history (ST: zero mismatches over 58 houses).
- The L-G cache reads, on P2-dev, the cache frame, its masks, the frozen ReID projection, the public depth and
  the head. It reads no private file.
- Every path passes the D-225-P boundary; no path names the validation set. T1 `test/*` and T2 `s3-05-run/*` are
  not read.

## 4. Pair fields and target

Pair rows: every unordered mask pair of a frame; `small` is the mask with fewer pixels (ties by fragment ID).
Relations as `p2_03b_candidates.pair_relation` (nested at containment 0.9 or more, overlapping, touching within
one pixel, apart).

| Field | Meaning | Encoding |
|---|---|---|
| `rel_nested`, `rel_overlapping`, `rel_touching`, `rel_apart` | one-hot relation | identity |
| `containment` | share of the small mask inside the large one | identity |
| `iou`, `ratio` | mask IoU; small over large pixels | identity |
| `pixels_small`, `pixels_large` | mask sizes | log1p, standardized |
| `cosine_reid`, `cosine_vitb14` | cosine of the frozen ReID projections; of the raw DINOv2 ViT-B/14 descriptors | standardized |
| `centroid_distance_m`, `aabb_gap_m`, `aabb_iou` | 3-D centroid distance, axis-aligned box gap and IoU of the fragments' geometry | log1p, standardized (first two); identity |
| `median_depth_gap_m` | gap of the masks' median valid depths | log1p, standardized |
| `contact_pixels`, `contact_depth_step_m` | pixels of the small mask that border the large one; median depth step across that border (0 without contact) | log1p, standardized |
| `union_box_fill` | union pixels over the area of the union's image box | identity |
| `box_gap_px` | gap between the masks' image boxes | log1p, standardized |
| `depth_valid_min` | the lower valid-depth ratio of the two fragments | identity |

Standardization uses the training rows' mean and population std (a std below 1e-8 is taken as 1).

Target: 1 when both masks carry the same in-scope private label (`errors.in_scope_instance`), else 0. A pair of
masks of one structural object (wall, floor) and a pair with an unlabelled mask are 0. This is O-G's grouping
expressed per pair.

## 5. Head recipe

The P2-03b head recipe (`p2_03b_heads`, from ruling 99-1) on the L-G fields:

- MLP Linear(20, 128), GELU, Linear(128, 128), GELU, Linear(128, 1); weights drawn from
  `lean_model.head_seed(seed, "p2_lg:pair")`;
- binary cross-entropy with `pos_weight` = negatives / positives of the training rows;
- AdamW, weight decay 1e-4, cosine learning rate 1e-3 to 1e-5 over 20 epochs, gradient norm clipped to 1.0, one
  thread per process;
- one batch per sampled frame, frame order shuffled per epoch by a seeded generator;
- the weights of the epoch with the lowest selection-house loss are kept; per-epoch training and selection
  losses are kept in each payload;
- head seeds 7, 19, 31, 43, 59. The closed loop uses seed 7; the other seeds are read open loop only, as the
  head's training variation.
- Tables sample every fifth frame of each house (stride 5).

Nothing is tuned: no field, threshold, epoch count or seed is chosen from a result.

## 6. Steps and entry points

| Step | Command | Job | Output |
|---|---|---|---|
| pairs | `ops/p2/p2_lg.py pairs` | `p2_lg_pairs_job.py`, one per house | `pairs/<train\|select>/<house>/pairs.npz` |
| train | `ops/p2/p2_lg.py train` | five forked processes | `heads/s<seed>.json`, `coverage.json` |
| check | `ops/p2/p2_lg.py check` | | `check.json`; exit 3 on failure |
| cache | `ops/p2/p2_gr.py cache --arm L-G --head <lg out>/heads/s7.json` | `p2_gr_cache_job.py` | grouped caches |
| run | `ops/p2/p2_gr.py run --arm L-G` | `p2_03b_job.py`, arm `observe` | closed-loop runs |
| trace | `ops/p2/p2_gr.py trace --arm L-G --level private\|base` | `p2_st_job.py` | ST classes, both truth levels |
| report | `ops/p2/p2_lg.py report --export ...` | | checks, reads, export |

Method: `src/identity_revision/p2_lg_pairs.py` (pair fields, target, linkage, grouped-pair counts),
`p2_lg_head.py` (recipe, scorer, coverage and imitation checks), `p2_lg_report.py` (reads, falsifier, checks);
`p2_gr_grouping.group_plan` (O-G's plan for named groups; `truth_plan` now calls it and is unchanged). Tests:
`tests/test_p2_lg_pairs.py`, `test_p2_lg_head.py`, `test_p2_lg_entry.py` (27 tests, CPU, about 15 s). Each step
refuses to start until the step before it is done; the cache step refuses without a head and pins its sha256
in every job spec. GR's own report keeps reading O-G and R-G only.

## 7. Mechanism checks (ruling 88), limits fixed before any run

Before any cache (step `check`; when one fails, no cache is built and the result is reported):

| Check | What it shows | Pass |
|---|---|---|
| coverage | the training tables hold enough of what O-G joins | at least 2,000 positive pairs from at least 30 houses, and at least 200 positives in each relation |
| imitation | the head of seed 7 reproduces O-G's grouping on held-out houses, open loop | grouped-pair precision at least 0.90 on the selection houses (pairs put in one group that O-G groups too, over pairs put in one group) |

Recall, the per-relation rates and the four other seeds are reported and decide nothing. Precision gates
because a wrong join merges two objects in one frame, which the memory cannot undo, while a missed join leaves
the frozen behaviour.

At the report (the reads of Section 8 are evaluated only when all pass):

| Check | Pass |
|---|---|
| `pre_run` | `check.json` passed |
| `same_head` | every L-G cache job read the head that passed |
| `cache_checks` | 58 of 58 L-G cache jobs passed GR's C1 checks |
| `joins_failed_share` | L-G joins refused for depth support at most 1 % of planned joins |
| `runs_complete` | 58 succeeded runs in each of frozen, R-G, O-G and L-G |

Label consistency is inherited: the pair targets use the functions ST checked against the observe history.
GR's C2 (control replay) holds for the same entry point and is not repeated.

## 8. Reads, falsifier and the reading

The reads, statistics and exclusions are GR's (`p2_gr_report`): per-house metrics from `p2_job.json`, arm
minus control per house, mean over houses, paired house bootstrap (10,000 draws, seed 20261205, one-sided 95 %)
for the lower bound. Comparisons: L-G against frozen, R-G and O-G. Traces: ST's mask and record classes of the
L-G runs at both truth levels, read against GR's for the trade-off (`pieces` repaired against `own` moved to
`absorbed`).

**Falsifier** (fixed before any run). Learned grouping closes when the mean of L-G minus R-G on IDF1 is not
above 0 (the head adds nothing to the rule), or when the mean of L-G minus frozen on node F1 is not above 0. The
estimates decide; the bounds are reported.

**Reading** (decides nothing by itself). L-G is `usable` when its IDF1 gain over frozen is at least half of
O-G's and its node F1 is not below R-G's; `short` otherwise.

What follows each outcome needs a ruling and is not started by this stage: a failed pre-run check, a report of
the failure and the choice between a revised registration and stopping; learned grouping closes, the grouping
track stops at R-G; `usable` or `short` without closing, a confirmation reading on P2-dev2 (59 houses, unread)
or on the 43 validation houses.

## 9. Cost

Estimates from GR's full run (8 workers, one thread per process):

| Step | Estimate |
|---|---|
| pairs (132 houses, about 27,500 sampled frames) | 4 to 5 CPU-h |
| train (5 seeds in parallel) | about 10 min per seed |
| check | minutes |
| L-G cache (58 houses; depth and pair fields for every frame) | about 16 job-h |
| run | about 11 job-h |
| trace, both levels | about 5 job-h |
| total | about 37 CPU-h, about 5 h at 8 workers |

Disk: at most 14.9 GiB for the L-G cache, under 1 GiB for the tables; westc had 61 GiB free after GR. The entry
points stop starting jobs below 30 GiB free.

Order: a trial first (pair jobs of the largest training and selection houses), reported with time and peak
memory; then all pair jobs, train and check, and a stop for the report. The cache, run and trace steps follow
only when the checks pass and the user releases them.

## 10. Limits

1. L-G is read on P2-dev, the houses on which R-G's thresholds were chosen and GR was read. The head never sees
   them, but the decision to register L-G came from them. A confirmation reading on unread houses is needed
   before a claim.
2. One memory seed and one closed-loop head seed. The other head seeds are read open loop only.
3. The target is O-G at the private truth level: a drawer stays separate from its dresser. The base level is read
   only through the traces, as in GR.
4. The frozen ReID head that gives `cosine_reid` was trained on houses that include the L-G training houses; it
   is part of the frozen front end for every arm.
5. O-G's limits carry over: the joined descriptor is approximate, the frozen heads saw ungrouped fragments, and
   objects without a mask are out of reach.
6. Grouped-pair precision is pair-level; one wrong join of two large clusters costs many pairs, one wrong join of
   two masks costs one. The closed loop is the decision; the open loop is a gate against a head that does not
   imitate.

## 11. Choices fixed here for review

1. The target: same in-scope private label, structural and unlabelled pairs negative.
2. The 20 public fields and their encodings (Section 4).
3. Average linkage at mean probability 0.5, groups through O-G's plan.
4. The house split: 104-1 training and selection houses with SAM 2.1, without P2-dev and P2-dev2.
5. Stride 5 for the tables.
6. The P2-03b recipe with selection-loss epoch choice; five head seeds, seed 7 in the closed loop.
7. Pre-run limits: coverage 2,000 / 30 / 200, imitation precision 0.90; report limit 1 % refused joins.
8. The falsifier against R-G on IDF1 and frozen on node F1, decided on the means; `usable` at half of O-G's gain.

No EXECUTE.md or docs/DECISIONS.md entry is written by this registration; LOG-340 (reserved for GR) is written
with the next ruling.

## 12. Pre-run check result and the user's ruling (2026-12-16)

Run on westc at `da7af87`, one thread per process, nice 19, no OOM kill:

| Step | Wall | Exit | Peak memory | Output |
|---|---|---|---|---|
| pairs (10 workers) | 24 min | 0 | 551 MiB RSS per job, about 2.4 GiB anon | 132 of 132 jobs; 1,659,228 pairs, 40,085 positive |
| train (5 seeds) | 8 min | 0 | 8 GiB anon | best epochs 0 to 6 of 20; seed 7 at epoch 0, selection loss 0.613 |
| check | 117 s | 3 | | coverage passed, imitation failed |

- Coverage passed: 25,713 training positives in 85 houses; the smallest relation (overlapping) has 1,840.
- Imitation failed: seed 7 grouped-pair precision 0.357 and recall 0.763 against the limit 0.90. The other
  seeds give precision 0.33 to 0.41 and recall 0.76 to 0.81.

Read-only diagnosis on 20 of the houses (12 training, 8 selection; a sample, not the registered population):

- The head ranks pairs well: selection AUC 0.98 for seed 7, against 0.97 for a logistic regression and 0.984
  for gradient-boosted trees on the same encoded fields. The failure is not a training defect.
- Positives are about 2 % of pairs. Pair precision of seed 7 is 0.71 at probability 0.99; the boosted trees
  reach 0.89 only at 15 % recall. High-probability false pairs match true pairs on every public field
  (nested, near, descriptor cosine about 0.9). Hypothesis, not checked against private labels: they are
  fragments of one structural surface (labelled 0 by Section 4) or neighbouring look-alike objects.
- R-G's rule (nested, ratio ≥ 0.5 or ReID cosine ≥ 0.8) has pair precision 0.22 and recall 0.45 on the same
  sample; the head at the same number of flagged pairs has 0.38 and 0.79. The limit 0.90 was not calibrated
  against the rule it must beat.

Ruling (user, 2026-12-16, 「闭环当诊断跑」): the failed check stays on record and the registered reads stay
withheld. The cache, run and trace steps of Section 6 run anyway on the 58 P2-dev houses with the seed 7 head.
`p2_lg.py report --diagnostic` then exports the same comparisons, falsifier and reading under
`diagnostic_effects`, labelled as not a registered read. This happens only when `pre_run` is the only failed
check. The report still exits 3. A favourable diagnostic is not evidence of a pass; a claim would need
confirmation on houses outside P2-dev under limits fixed before that run.

## 13. L-G-c: grouping at the calibrated threshold (registered 2026-12-17)

Status: **registered, implemented, not run.** The user ruled on 2026-12-17 「登记校准门槛 L-G」 after the
read-only analysis of the objects L-G absorbs (below). The code has not been reviewed by the user; it has run on
hand-made data and, for the pre-run check only, on the selection tables copied from westc. No run starts before
the user's code review (D-059), the user's release and a slot on westc from the coordinating session.

### 13.1 What the analysis found (read-only, P2-dev and selection houses)

Inputs: the L-G and frozen base-level traces, the L-G grouping rows of the 58 P2-dev houses, and the selection
pair tables. Nothing was rerun.

- L-G absorbs 13,194 object-frames that frozen did not absorb; 11,996 of them had one mask of their own under
  frozen. It repairs 34,646 (pieces to own). 90 % of the absorbed are under 1,000 px.
- Joins cause most absorptions: 10,313 by joins alone (apart 5,431, touching 3,662, overlapping 1,618); nested
  drops alone cause 2,085. Per decision, nested drops are wrong 5.5 % of the time, joins 34 %.
- The main patterns: two objects of one type joined across a gap (Chair with Chair 880, Painting with Painting
  730); an object joined to its support (Pillow and Bed, Television and TVStand, items on a DiningTable); a
  picture joined to its wall (structure absorbs 2,529).
- Public fields do not draw a rule line: by pixel ratio and ReID cosine, join error rates stay 20 to 60 % in
  every cell.
- The cause found is the threshold. The head is trained with positive weight w = negatives / positives = 40.73
  (Section 5). Binary cross-entropy with that weight is minimised by sigma(logit) = w q / (w q + 1 - q), where q is
  the probability that the pair is one object. A score of 0.5 therefore means q of about 0.024, and q = 0.5 is the
  score w / (1 + w) = 0.9760. On the 586,277 selection pairs, scores in [0.5, 0.7) are 9 % positive, scores in
  [0.976, 0.99) 49 %, scores of 0.999 and above 91 %. Section 11 item 3 fixed 0.5 without this correction; the
  mistake is the registration's.

### 13.2 The arm

L-G-c is L-G with one change: `average_linkage` groups at `p2_lg_pairs.calibrated_threshold(w)` = w / (1 + w),
with w the `pos_weight` stored in the head payload. The head (seed 7, sha256 `2ce915f2...`, the one L-G read), the
pair fields, `group_plan`, the frozen memory, the 58 P2-dev houses and memory seed 7 are unchanged. The threshold
is computed from the training class ratio; it is not tuned on P2-dev or on the selection houses.

| Step | Command | Output |
|---|---|---|
| check-c | `ops/p2/p2_lg.py check-c --out <lg out>` | `check_c.json`; exit 3 on failure |
| cache | `ops/p2/p2_gr.py cache --arm L-G-c --head <lg out>/heads/s7.json` | `<gr out>/cache/L-G-c/...` |
| run | `ops/p2/p2_gr.py run --arm L-G-c` | `<gr out>/jobs/L-G-c/<house>/s7/run` |
| trace | `ops/p2/p2_gr.py trace --arm L-G-c --level private\|base` | ST classes, both truth levels |
| report-c | `ops/p2/p2_lg.py report-c --export ...` | checks, reads, export |

Code: `p2_lg_pairs.calibrated_threshold`; `p2_lg_head.open_loop(..., threshold=)` and `calibration`;
`p2_gr_grouping.LEARNED_ARMS` and the cache job's threshold per arm (L-G keeps 0.5 and its outputs); the new
`src/identity_revision/p2_lgc_report.py`; `p2_lg.py check-c` and `report-c`, with `report` and `report-c` sharing
one row collector. Tests: `tests/test_p2_lgc.py` (9 tests); the L-G and GR suites still pass (37 and 31 tests).

### 13.3 Checks, limits fixed before any run

| Check | Limit |
|---|---|
| `pre_run` (`check-c`) | on the 47 selection houses, grouped-pair precision of the seed 7 head at the calibrated threshold at least 0.5 and above its precision at 0.5 |
| `threshold` | every L-G-c cache job grouped at w / (1 + w) of the head the check read (tolerance 1e-9) |
| `same_head` | every L-G-c cache job read that head (sha256) |
| `cache_checks` | 58 L-G-c cache jobs, each passing its own checks |
| `joins_failed_share` | at most 1 % of planned joins refused for depth support |
| `runs_complete` | frozen, R-G, O-G, L-G and L-G-c each with 58 succeeded runs |

The pre-run value is already known: computed on 2026-12-17 from the selection tables copied from westc (the
precision at 0.5 reproduces `check.json`, 0.357), the calibrated threshold gives grouped-pair precision 0.640
and recall 0.419; at 0.5 they are 0.357 and 0.763. The check therefore guards the server run against a different
head or table; it is not evidence. The 0.90 imitation limit of Section 7 is not applied to L-G-c, for the reason
recorded in Section 12.

### 13.4 Reads, decision and falsifier, fixed before any run

The reads are means over the 58 houses with the one-sided bootstrap of GR (`p2_gr_report.comparison`).

- Decision: L-G-c replaces L-G as the arm carried to the confirmation on P2-dev2 when L-G-c minus L-G is above 0
  on node F1 and at least -0.01 on IDF1; otherwise L-G is carried.
- Falsifier of the over-grouping hypothesis (wrong joins cost node F1): it closes when L-G-c minus L-G on node F1
  is not above 0.
- Reported beside them: L-G-c minus frozen, R-G and O-G on every metric of GR, and the base-level absorbed and
  pieces object-frames of L-G and L-G-c from the traces.

Expected before the run: fewer absorbed object-frames, more pieces than L-G, and IDF1 between R-G and L-G. On the
selection tables, grouped-pair recall falls from 0.763 to 0.419, so part of L-G's IDF1 gain may be given back.

### 13.5 Cost and limits

Cost, from the L-G closed loop (8 workers, one thread each, about 4 h wall): cache about 80 min (the pair fields
of every frame dominate; the threshold does not change them), run about 75 min, traces about 50 min; peak anon
memory 6.2 GiB; under 15 GiB of disk for the cache. `check-c` takes minutes on one process.

1. P2-dev is a development set; L-G's results on it were known when L-G-c was registered, and the analysis that
   found the threshold read it. The threshold itself comes from the training class ratio. The decision only
   chooses the arm for the confirmation.
2. One head seed and one memory seed, as for L-G.
3. The tolerance of -0.01 IDF1 (7 % of O-G's gain of 0.142) is a choice fixed here for review.
4. The calibration argument holds for the pair score; `average_linkage` thresholds the mean score of two groups,
   so the group-level meaning of w / (1 + w) is approximate.
