# GR: grouping before association on the frozen SAM 2.1 memory (registration)

Date: 2026-12-16. Paper two (D-225), stage P2-S2, branch `claude/sam2-rescue-7661b8`.
Status: **registered, implemented, not run.** The user released the registration on 2026-12-16 ("登记 GR",
confirmed "继续登记 GR"). The code below has not been reviewed by the user and has run only on hand-made
frames. No run starts before the user's code review (D-059) and a slot on westc from the coordinating session.
Source: option GR of `docs/reviews/2026-12-16_p2_sam2_rescue_proposal.md` (Section 4); evidence from
`docs/reviews/2026-12-16_p2_sam2_st_reading.md` (ST, exploratory).

## 1. Question

The frozen memory makes one rectangular assignment per frame, so a record takes at most one mask of a frame.
ST counted, on the 58 SAM 2.1 P2-dev houses, that 84.6 % of the entries into the record class `several` (an
object held by more than one record) happen on a frame where the object has more than one mask (base level;
81.8 % at the private level). GR asks whether removing that multiplicity before the assignment improves the
memory in closed loop, and how much of the improvement a public rule reaches.

The question GR decides for the main line: whether front-end grouping is worth a learned or rule-based
component in paper two, or whether the track closes.

## 2. Arms

All arms use the frozen `dea8c20` memory, heads, configuration and evaluator, SAM 2.1 front end, memory seed 7
(the only SAM 2.1 seed on P2-dev). Nothing is trained or tuned.

| Arm | Frame given to the memory | Reads private data to build the frame |
|---|---|---|
| `frozen` (control) | the released cache | no |
| `R-G` | the released cache with the masks the rule removes taken out | no |
| `O-G` (ceiling) | the released cache with same-object masks removed or joined by the private label | yes |

**R-G rule**, frozen here. A pair of masks of one frame is *nested* when at least 0.9 of the smaller mask's
pixels lie in the larger (`p2_03b_candidates.frame_relations`, the relation ST counted). The smaller mask of a
nested pair is removed when (a) its pixel count is at least 0.5 of the larger mask's, or (b) the cosine of the
two masks' descriptors is at least 0.8. The descriptors are the ones the runner gives the memory (the frozen
ReID projection of the ViT-B/14 descriptor). Nothing is joined. The largest mask of a frame always stays.

**O-G procedure**, frozen here. For every in-scope object label with two or more masks in a frame, the masks
are taken from the largest to the smallest. A mask nested (0.9) in a larger mask of the label that stays is
removed. If two or more stay, they are joined into one mask, their union. The label is the evaluator's private
label at the private level (part instances `___k` are objects of their own, as the frozen evaluator scores
them). Masks with a structural label or no label are untouched.

**Joined fragment.** Geometry (centroid, box, depth-valid ratio) is the frozen builder's on the union mask and
the public depth. The two descriptors are the pixel-weighted mean of the members' descriptors, renormalised.
This is an approximation of the descriptor the front end would give the union; westc has no GPU to compute it.
A union the frozen builder refuses for lack of depth support is not joined and is counted.

**Control.** The released P2-03b `p2-02i` observe jobs of the 58 houses (frozen memory, no repair). They are
not re-run. One control replay through the GR entry point must reproduce a released final memory (check C2).

## 3. Data and read boundary

- 58 usable SAM 2.1 P2-dev houses (train positions; `p2_03b` protocol), the released SAM 2.1 cache
  `s3-02-sam2-3f6ef1d/train`, the public episodes, the private geometry tables and the heads the observe jobs
  read. Every path passes the D-225-P boundary; no path names the validation set. T1 `test/*` and T2
  `s3-05-run/*` are not read.
- R-G builds its frames from the cache frame, its masks and the frozen ReID head. O-G also reads each mask's
  private label from the observe job's history log (ST recomputed these labels from the instance images in all
  58 houses with zero mismatches) and, for joins, the public depth, intrinsics and causal pose.
- The R-G thresholds were chosen on these 58 houses (Section 8, limit 1).

## 4. Steps and entry points

| Step | Command | Job | Output |
|---|---|---|---|
| cache | `ops/p2/p2_gr.py cache --arm O-G --arm R-G` | `p2_gr_cache_job.py` | grouped caches in the frozen format |
| control | `ops/p2/p2_gr.py run --arm control --episode <trial>` | `p2_03b_job.py` | control replay (C2) |
| run | `ops/p2/p2_gr.py run --arm O-G --arm R-G` | `p2_03b_job.py`, arm `observe` | closed-loop runs |
| trace | `ops/p2/p2_gr.py trace --arm O-G --arm R-G --level private\|base` | `p2_st_job.py` | ST classes on the grouped runs, both truth levels |
| report | `ops/p2/p2_gr.py report --export ...` | | checks, reads, export |

Method: `src/identity_revision/p2_gr_grouping.py` (plans, grouped frame), `p2_gr_report.py` (reads, checks,
falsifier). Tests: `tests/test_p2_gr_grouping.py`, `test_p2_gr_report.py`, `test_p2_gr_entry.py` (39 tests with
the ST tests, CPU, seconds). Each step refuses to start until the step before it is done. The run spec of a
house is its released observe spec with the cache root, output directory and phase changed and the P2-02i
reading hook off; the hook does not act on the memory.

## 5. Mechanism checks (ruling 88), limits fixed before any run

The report evaluates the reads of Section 6 only when all five pass.

| Check | What it shows | Pass |
|---|---|---|
| C1 `cache_checks` | the writer reproduces the frozen builder: a frame the plan leaves unchanged comes back equal to the source frame; for every join, the largest member rebuilt from the join's geometry inputs equals its stored record; every written cache passes the frozen loader's seal verification | 58 of 58 cache jobs per arm, zero differing |
| C2 `control_reproduced` | the GR entry point runs the released memory: the control replay of the trial house ends in the released final memory digest | identical |
| C3 `joins_failed_share` | O-G joins refused for depth support | at most 1 % of planned joins |
| C4 `residual_pairs_share` | O-G removes the multiplicity: same-object mask pairs of a frame left in the O-G runs, by the evaluator's labels of those runs, over the frozen runs' | at most 1 % |
| C5 `runs_complete` | no house is missing | 58 succeeded runs per arm |

Reported with the checks and not gating: the counts of the cache jobs (masks removed by condition, joins,
masks joined, frames changed, fragments before and after) and R-G's residual pairs.

## 6. Reads, falsifier and the reading of the rule

Per house and arm, from `p2_job.json`: IDF1, node F1 (primary column), B³ precision and recall, identity
continuity, HC@10, HC at the end, missing-residual rate, false-retract rate, retrieval success, records per
instance, minority-evidence share. Summed over houses: births by subtype (F1 and F2 are births for an instance
that had a record; F3 had none), extra records, conflated records. From the traces: ST's mask classes and
record classes of every object-frame, with part instances also on their own, for `frozen` (ST's stored jobs),
O-G and R-G.

Statistics: arm minus control per house; the mean over houses is the estimate; the paired house bootstrap of
the first paper (10,000 draws, seed 20261205, one-sided 95 %) gives the lower bound. A house where a metric is
undefined in any arm is excluded for that metric in every comparison.

**Falsifier** (from the proposal, fixed before any run). GR closes when the mean of O-G minus frozen is below
+0.035 IDF1 (the fold oracle of P2-04-0), or when the mean of O-G minus frozen on node F1 is not above 0. The
estimates decide; the bounds are reported.

**Reading of the rule** (decides nothing by itself). R-G is called `usable` when it reaches at least half of
O-G's IDF1 gain with a node F1 not below frozen, and `short` otherwise. The trade-off of the rule is read from
the traces: object-frames that move from `pieces` to `own` against object-frames that lose their mask (`own` to
`absorbed` or `none`), and the record classes `several` against `none_*`.

What follows each outcome needs a ruling and is not started by this stage: O-G closes, the grouping track ends;
O-G passes and R-G is `usable`, a validation reading of R-G; O-G passes and R-G is `short`, the gain lies in
pieces the rule cannot join (touching, overlapping, apart) and a learned grouping would have to be registered.

## 7. Cost

Estimates from ST and the released observe jobs (58 houses): cache about 4 CPU-h per arm, run about 14 CPU-h per
arm, trace about 6.4 CPU-h per arm; about 49 CPU-h in all, 6 h at 8 workers. Peak memory about 0.7 GiB per
job. Disk: at most 14.9 GiB per grouped cache (the source cache is 14.9 GiB), about 30 GiB for both; westc had
63 GiB free on 2026-12-16, and the entry points stop starting jobs below 30 GiB free. The arms can run one
after the other if the disk is short. One process per job, one thread per process; the worker count is the
granted slot capped by the P2-02 memory rule; largest house first.

Order: a trial first (cache jobs of the largest house `train-09801` for both arms, and the control replay of
`train-00086`), reported with peak memory and time; then the 58 houses.

### Trial (2026-12-16, 02:13 to 02:40 CST, westc, code `c09350f`)

Released by the user ("放行 GR 试跑"); slot of 3 job processes granted by the coordinating session; one thread
per process, nice 19. Every job exited 0; `oom_kill` stayed 0, anon memory peaked at 1.02 GiB.

| Job | Frames | Wall | Peak RSS | Result |
|---|---|---|---|---|
| cache O-G, `train-09801` | 3,299 | 1,604 s | 143 MiB | checks passed: 0 unchanged frames differ, 1,037 of 1,037 join geometries rebuilt, seal verified |
| cache R-G, `train-09801` | 3,299 | 1,559 s | 598 MiB | checks passed: 0 unchanged frames differ, seal verified |
| control replay, `train-00086` | 896 | 329 s | 710 MiB | final memory identical to the released observe job (C2 passed) |

Counts of `train-09801` (30,530 masks): O-G removed 1,547 nested masks and joined 2,429 masks into 1,037
(27,591 masks left, 1,695 frames changed, no join refused); R-G removed 5,299 masks, 3,023 by the ratio
condition and 2,276 by the cosine condition (25,231 left, 2,507 frames changed). R-G removes more masks than
O-G because O-G leaves structural and unlabelled masks alone; whether its extra removals cost objects is read
from the runs, not from these counts.

Size and time for the 58 houses (65,634 frames; source cache 14,890 MiB), scaled from the trial house: grouped
caches 0.955 (O-G) and 0.921 (R-G) of the source, about 13.9 and 13.4 GiB, 27.3 GiB for both; cache about
0.48 s per frame, 8.8 CPU-h per arm; run about 0.37 s per frame without the P2-02i hook, 6.7 CPU-h per arm;
trace 6.4 (private) and 3.7 (base) CPU-h per arm as in ST. About 51 CPU-h for both arms, 6.5 h at 8 workers.
With 62 GiB free after the trial, both arms leave about 36 GiB free, 6 GiB above the 30 GiB stop. Running the
arms one after the other does not lower that peak, since the run step needs each arm's cache in place.

### Full run (2026-12-16, 04:18 to 10:58 CST, westc, code `40a5866`)

Released by the user ("放行 GR 全量"); the coordinating session granted the slot with its conditions (both arms
at once, at most 10 workers, a pause below 32 GiB free). 8 workers, one thread per process, nice 19. Every job
and every step exited 0; `oom_kill` stayed 0; anon memory peaked at about 4.4 GiB (run step); free space never
fell below 61 GiB (other sessions freed space during the run). Export
`results/p2_gr_sam2_40a5866.json` (sha256 `148a7efd07a30fa4...`).

| Step | Jobs | Wall | Job-hours (O-G / R-G) | Peak RSS per job |
|---|---|---|---|---|
| cache | 116 (114 new, the trial's 2 kept) | 2 h 32 min | 10.9 / 10.3 | 168 / 623 MiB |
| run | 116 | 2 h 42 min | 11.0 / 10.6 | 1,077 / 1,035 MiB |
| trace, private level | 116 | 41 min | | |
| trace, base level | 116 | 41 min | | |

The cache step took about 1.2 times and the run step about 1.6 times the CPU time scaled from the trial.

**Mechanism checks.** All five passed: C1 zero differing frames or join geometries in 116 cache jobs, every
seal verified; C2 the control replay identical; C3 0 of 17,829 O-G joins refused; C4 0 same-object mask pairs
left in the O-G runs (84,458 in frozen; R-G, not gating, 37,036); C5 58 runs per arm.

**Cache counts** (65,634 frames, 705,118 masks). O-G removed 33,049 nested masks and joined 41,950 masks into
17,829 (647,948 left, 31,232 frames changed). R-G removed 141,488 masks, 71,248 by the ratio condition and
70,240 by the cosine condition (563,630 left, 52,035 frames changed).

**Reads** (58 houses, arm minus frozen, paired house bootstrap lower bound; for the rates and the record counts
a positive advantage means lower, that is better):

| Metric | frozen | O-G | O-G − frozen (bound) | R-G | R-G − frozen (bound) |
|---|---|---|---|---|---|
| IDF1 | 0.741 | 0.883 | +0.142 (+0.128) | 0.808 | +0.067 (+0.056) |
| node F1 | 0.515 | 0.630 | +0.115 (+0.104) | 0.577 | +0.062 (+0.054) |
| B³ precision | 0.760 | 0.869 | +0.109 (+0.095) | 0.856 | +0.096 (+0.084) |
| B³ recall | 0.775 | 0.927 | +0.152 (+0.136) | 0.807 | +0.032 (+0.023) |
| records per instance | 2.57 | 1.61 | +0.95 (+0.88) | 2.10 | +0.46 (+0.42) |
| minority-evidence share | 0.181 | 0.101 | +0.080 (+0.069) | 0.108 | +0.074 (+0.063) |
| false-retract rate (53 houses) | 0.630 | 0.668 | −0.037 (−0.064) | 0.670 | −0.040 (−0.070) |
| missing-residual rate (44) | 0.073 | 0.108 | −0.034 (−0.069) | 0.114 | −0.041 (−0.096) |
| identity continuity (37) | 0.099 | 0.118 | +0.019 (−0.053) | 0.127 | +0.028 (−0.049) |
| retrieval success (37) | 0.160 | 0.134 | −0.026 (−0.086) | 0.206 | +0.046 (−0.013) |

Births summed over houses (F1 / F2 / F3): frozen 292 / 7,824 / 5,164; O-G 178 / 667 / 3,633; R-G 173 / 3,280 /
3,614. Extra records: 6,004 / 2,513 / 4,179.

**Falsifier.** O-G − frozen is +0.142 IDF1 (limit +0.035) and +0.115 node F1 (limit above 0): GR does not
close. **Reading of the rule.** R-G reaches 46.8 % of O-G's IDF1 gain with node F1 above frozen: `short` (the
registered line is 50 %). Per house, 30 of 58 lie at or above half of their own O-G gain; R-G is below frozen
on IDF1 in 5 houses (at most −0.026), among them `train-07383` (10 objects), where O-G gains +0.460.

**Traces** (object-frames; private level 249,905, base level 217,432). Mask classes, private level:

| Class | frozen | R-G | O-G |
|---|---|---|---|
| own | 118,198 (47.3 %) | 137,244 (54.9 %) | 155,804 (62.3 %) |
| pieces | 40,918 (16.4 %) | 19,778 (7.9 %) | 0 |
| partial | 9,118 | 9,427 | 12,430 |
| absorbed | 34,036 | 35,813 | 34,040 |
| none | 47,635 | 47,643 | 47,631 |

At the base level the same order holds: `pieces` 43,567 / 20,993 / 3,381 (O-G joins at the private level, so a
part's mask and its base's mask stay apart), `own` 56.6 / 66.4 / 73.6 %, `absorbed` 1,571 / 2,220 / 1,573.
Record classes after the frame, private level: `several` 36.5 / 33.4 / 10.7 %, `one` 38.3 / 43.6 / 65.1 %, all
`none_*` 25.2 / 23.0 / 24.2 %; base level `several` 45.4 / 41.5 / 16.1 %.

**Trade-off of the rule.** R-G turns 21,140 `pieces` object-frames into 19,046 `own` (private level) at the cost
of 1,777 object-frames that move to `absorbed`, about one object-frame lost per twelve repaired (base level:
22,574 fewer `pieces`, 21,364 more `own`, 649 more `absorbed`). The `pieces` R-G leaves (19,778) are pieces that are not nested: touching,
overlapping or apart, which removal cannot repair. With one mask per object, the records do not follow:
`several` falls only from 36.5 % to 33.4 %, and the `own` object-frames that still have several records rise
from 39,805 to 45,788; records split by the pieces of earlier frames stay split. O-G's `several` (10.7 %) is
what remains when no object has two masks in any frame: births of F3 type (the object had no record in memory)
and history. F2 births, the ones the one-mask-per-record assignment forces, fall by 91 % under O-G and by 58 %
under R-G.

Not read here: the base-level score of the closed loop (Section 8, limit 4); why both arms raise the
false-retract and missing-residual rates (the one-sided bounds test only for an improvement, so these means are
not tested for a worsening); a second seed.

Under Section 6, O-G passing with R-G `short` means the gain lies in pieces the rule cannot join, and a learned
grouping would have to be registered. That step needs the user's ruling and is not started.

## 8. Limits

1. The R-G thresholds were chosen on the 58 houses the runs read, and the cosine 0.8 was read from ST's curve
   on both halves (odd houses: nested pairs at cosine 0.8 or above, 15,214 same-object against 436 others;
   nested pairs at ratio 0.5 or above, 8,104 against 3). The R-G result is a development reading. ST did not
   count the two conditions together.
2. One memory seed. Training variation of the heads (ruling 82) is not covered.
3. The joined descriptor is an approximation and the frozen heads were trained on ungrouped fragments. Both
   bias O-G downward as a ceiling. The report separates fragments that stayed from fragments that were joined
   only through the traces' classes; it has no direct measure of the approximation error.
4. O-G joins at the private truth level. A drawer is a separate object there, so O-G does not join a drawer's
   mask into its dresser. Under the user's ruling of 2026-12-16 on the truth level (both levels reported), the
   trace step is read at both levels (`p2_gr.py trace --level private|base`); the closed-loop metrics of Section 6
   are the frozen evaluator's, at the private level only. A base-level score of the closed loop is not part of
   this stage (planned).
5. GR does not act on objects without a mask (18.6 % of object-frames in ST at the base level).
6. ST's code is exploratory and unreviewed; the trace step inherits that.

## 9. Choices fixed here that the proposal left open

1. The R-G rule and its two thresholds (Section 2).
2. O-G at the private truth level, in-scope objects only.
3. The falsifier decided on the mean estimates.
4. The `usable` / `short` reading at half of the ceiling.
5. The limits of C3 and C4 (1 %).
6. The proposal's `no_carrier` read is replaced by ST's record classes of the grouped runs: `no_carrier` is a
   P2-04 `on` edge-frame count whose reader is not part of this stage.
7. The control is the released observe jobs, with one control replay.

No EXECUTE.md or docs/DECISIONS.md entry is written by this registration; the LOG number is assigned by the
coordinating session.
