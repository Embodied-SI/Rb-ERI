# L-G on the validation set: the one read of the learned grouping (registration)

Date: 2026-12-21. Paper two (D-225), branch `claude/sam2-rescue-7661b8`.
Status: **steps 0 to 6 ran on 2026-12-21: `validated`, `no node cost` (EXECUTE LOG-353, export
`results/p2_lg_validation_sam2_f3ec01b.json`); step 7 has not started (disk), step 8 is not released.** The
text below is the registration as approved; code `74c19e2`, reviewed by the user. The user released the drafting
("身份连续性记为局限，放开 L-G 验证起草") and then registered the protocol with every choice of Section 12 as
recommended ("登记 L-G 验证协议，八项按推荐"). The code needs the user's review (D-059) before any run; the trial,
steps 2 to 7 and step 8 each need their own release and a slot from the coordinating session. No validation
result has been read for this registration, and T1 `test/*` and T2 `s3-05-run/*` stay closed.

## 1. Question

On two development sets the learned grouping L-G, placed before association on the SAM 2.1 front end, raised IDF1
and node F1 of the frozen memory: P2-dev (58 houses, a diagnostic, LOG-341) and P2-dev2 (59 houses, registered,
`confirmed` and `stable` over five head seeds, LOG-345 and LOG-347). Both sets come from the training split.

This read asks whether the same L-G, with nothing changed, shows the same effects on the 43 validation episodes.
It decides whether paper two may state learned grouping as a component of its method on SAM 2.1, or whether L-G
stays a development finding.

## 2. What is fixed

Everything of L-G is as in `docs/reviews/2026-12-16_p2_sam2_lg_registration.md` and Section 2 of
`docs/reviews/2026-12-17_p2_sam2_lg_confirmation.md`:

- the pair head of seed 7, sha256 `2ce915f2d8e162e4e9a0d1007878b6aa56d39052c96b5996d978b5cd0c46523e`, trained on
  85 training houses and selected on 47 selection houses;
- average linkage at mean probability 0.5, each group through O-G's plan;
- the frozen `dea8c20` memory, heads, configuration and evaluator; SAM 2.1 front end; memory seed 7;
- R-G's rule (nested, pixel ratio at least 0.5 or ReID cosine at least 0.8) and O-G as in GR.

No threshold, head, rule or line of the grouping code is chosen or changed with validation in view.

| Arm | Frame given to the memory | Role |
|---|---|---|
| `frozen` | the released SAM 2.1 cache | control; the frozen run P2-02 released for each house (Section 3) |
| `R-G` | GR's rule | rule control |
| `L-G` | masks grouped by the head of seed 7 at 0.5 | the method |
| `O-G` | grouping by the private label | ceiling, reported; target of `half_of_ceiling` |

## 3. Data and read boundary

The set is the 43 validation episodes with a SAM 2.1 cache (`results/vsmt_lean_s3_03_inputs_10f7013.json`,
`episodes.sam2.validation`; T1 `validation/sam2_cache/`): 45,826 frames, 0.64 of P2-dev2's 71,477. The largest is
`procthor10k-0.1.2-train-00269` (3,872 frames). The statistical unit is the house.

What has read validation before, as far as this branch records it:

- Paper one: configuration selection of every arm (the frozen memory's SAM 2.1 configuration 2 was selected on
  this set), S3-04, and the descriptive D-224-REV readings (LOG-337, LOG-342, LOG-346, LOG-348, LOG-349).
- Paper two, P2-S1: the frozen memory and the oracle bounds O and OG (LOG-320: SAM 2.1 frozen IDF1 0.724, node F1
  0.523, HC@10 0.090; OG +0.176 IDF1), P2-02f (same-frame pieces, 45,826 frames), P2-02g and P2-02h.
- Paper two, P2-03c: the validation arms of the CR heads (branch `claude/p2-d-b1-revision-options-1e9164`).

Consequences. The frozen arm's validation metrics are known. No R-G, O-G or L-G result on validation exists, and
no choice of L-G read validation: the head was trained and selected on training-split houses, the threshold was
fixed by registration, R-G's thresholds were chosen on P2-dev, and ST, GR, L-G, L-G-c and the P2-dev2
confirmation name no validation path. The motivation of grouping does draw on validation readings (P2-02f, LOG-320,
LOG-337), so validation tests L-G's parameters on unread houses; it is not an untouched test of the idea.

Read by the steps: the sealed cache frames and masks, the public record and depth, the frozen ReID projection and
the pair head (R-G and L-G caches; no private file); the private labels of the released history log (O-G cache);
the private record and instance image (traces and the evaluator). Every path passes the D-225-P boundary. T1
`test/*` and T2 `s3-05-run/*` are not read.

**The control.** The cache and run jobs take their frame list and audit arguments from a released frozen run of
the same house: the P2-02 frozen job `/root/autodl-tmp/p2-02-out/jobs/validation/sam2/<episode>/s7/frozen`
(LOG-320). A listing of names and counts on westc (port 22957, 2026-12-20 22:25 CST, announced to the coordinating
session; no result file opened) found all 43 episodes there, each with `job_spec.json`, `p2_job.json`,
`receipt.json`, `history.json.gz` and its `audit` directory, beside the `O` and `OG` jobs of P2-02; only memory
seed 7 exists. The sealed cache directory `vsmt_caches/s3-02-sam2-3f6ef1d/validation`, the five pair heads, the
frozen checkout `/root/p2-frozen-dea8c20` and the L-G P2-dev2 cache are on the same host. The receipts' states are
verified by `runs_complete` (Section 5), not by this listing.

**Amendment of 2026-12-21 (step 0; approved by the user, "批准第 0 步修订").** A second listing
(key names of one job spec per kind, no result opened) showed that the P2-02 frozen job is in the P2-02 job format
(arm `VSMT-lean`, no phase or split), while the cache, run and trace jobs of this entry point replay a P2-03b
observe spec, as on P2-dev (P2-02i) and P2-dev2 (P2-03c-2). The P2-03c validation phase on the host holds the
instance front end only. Step 0 therefore replays the frozen memory through the P2-03b observe arm
(`p2_03b.arm_job`, split `validation`, no reading hook, no edit) on each of the 43 houses with the P2-02 frozen job
as its reference; an observe job counts only when it ends in the released final memory. The observe jobs are then
the control of every later step, as the P2-03c-2 observe jobs were on P2-dev2. This adds no arm and no choice: it
puts the control in the job format the grouped runs need and turns the control check from one house into all 43.

## 4. Steps and entry points (implemented in `74c19e2`, not reviewed)

One output root of its own (`/root/autodl-tmp/p2-sam2-lgval`). Each step refuses to start until the one before it
is done.

| Step | Content | Output |
|---|---|---|
| 0 observe (amendment) | the frozen memory through the P2-03b observe arm, 43 houses, reference the P2-02 frozen job | `jobs/p2_lgval_observe/sam2/validation/<episode>/s7/observe`; `final_memory_identical` for each |
| 1 trial | step 0 for the largest house; caches of R-G, O-G and L-G for that house; no grouped run | the control result; time, peak memory and bytes |
| 2 labels | private-level and base-level traces of the released frozen runs | ST classes of the frozen runs; the label check |
| 3 cache | caches of R-G, O-G and L-G, 43 houses | `cache/<arm>/<episode>` |
| 4 run | the memory on each cache | `jobs/<arm>/<episode>/s7/run` |
| 5 trace | both truth levels, three arms | ST classes of the grouped runs |
| 6 report | checks, gate, readings | one export, `results/p2_lg_validation_sam2_<commit>.json` |
| 7 head seeds | arms `L-G-s19`, `L-G-s31`, `L-G-s43`, `L-G-s59`: cache and run, no trace | the head-seed read of Section 8 |
| 8 memory seeds (own release) | frozen, R-G, L-G and O-G under the S3-03 memory heads of seeds 19, 31, 43 and 59: run only | the memory-seed read of Section 8 |

Step 1 stops for a report. Step 0 for the other 42 houses and steps 2 to 7 are one release; step 7 runs only if
every mechanism check of step 6 passes. Step 8 runs only on its own release. No result of a grouped arm is exported or inspected before step 6:
the report refuses, writing nothing, while any job it reads has not ended (done or failed), and the trial runs
no grouped arm. Each read writes its own export once and refuses an existing file: step 6
`p2_lg_validation_sam2_<commit>.json`, step 7 the same name with `_head_seeds`, step 8 with `_memory_seeds`.
Steps 7 and 8 recompute the step-6 gate from the same rows (deterministic) and add their own reading.

Code (written in `74c19e2`; it awaits the user's review, D-059): the observe jobs of step 0
(`p2_gr.py observe --set validation`, with the s1 candidate mode of every earlier SAM 2.1 observe job, which only
proposes); a set `validation` in `ops/p2/p2_gr.py` naming
them; the
memory seed as a parameter of the run step for step 8; the D-225-P guard of `p2_02f_job.py` admits validation paths for this set only; a `report-validate` command
in `ops/p2/p2_lg.py` that reuses `p2_lg_confirm` (gate, node reading, seed reading) with the checks of Section 5;
tests on a fabricated tree of 43 houses. No change to the grouping, the cache job's arithmetic, the memory or the
evaluator.

## 5. Mechanism checks (ruling 88), limits fixed before any run

The gate is not evaluated when one fails; the failure is reported.

| Check | Pass |
|---|---|
| `houses` | the rows cover exactly the 43 validation episodes; none is a P2-dev, P2-dev2, L-G training or selection house |
| `control_reproduced` | each of the 43 observe jobs of step 0 ends in the final memory of its P2-02 frozen job, and the frozen rows give the house means of LOG-320 (IDF1 0.724, node F1 0.523, to three decimals) |
| `labels_consistent` | the private-level trace of the released frozen run is done for all 43 houses |
| `head` | every L-G cache job read the head of Section 2 and grouped at 0.5 |
| `cache_checks` | 43 cache jobs in each of R-G, O-G and L-G, each passing GR's C1 checks |
| `joins_failed_share` | joins refused for depth support at most 1 % of planned joins, for O-G and for L-G |
| `runs_complete` | 43 succeeded runs in each of frozen, R-G, O-G and L-G |

## 6. Gate, readings and what follows

Statistics as on P2-dev2 (`p2_gr_report.comparison`): per-house differences, mean over houses, paired house
bootstrap with 10,000 draws and seed 20261205, one-sided 95 % lower bound. A house where the metric is undefined
in any of the four arms is left out of that metric.

**Gate**, unchanged from the P2-dev2 confirmation. L-G is `validated` when all three hold; the lower bound decides
each. It is decided on head seed 7 and memory seed 7, the pair every development read used.

| Condition | Statistic | Holds when | P2-dev (mean, bound) | P2-dev2 (mean, bound) |
|---|---|---|---|---|
| `idf1_above_rule` | L-G minus R-G, IDF1 | bound above 0 | +0.058, +0.048 | +0.056, +0.046 |
| `node_f1_above_frozen` | L-G minus frozen, node F1 | bound above 0 | +0.070, +0.059 | +0.062, +0.054 |
| `half_of_ceiling` | per house, (L-G minus frozen) minus half of (O-G minus frozen), IDF1 | bound above 0 | +0.053, +0.043 | +0.050, +0.041 |

**Node reading**, outside the gate: `no node cost` when the lower bound of L-G minus R-G on node F1 is at least
-0.01, else `node cost` (P2-dev2: +0.015, bound +0.006). With `node cost`, a validated L-G is stated as a trade of
node F1 for IDF1 against the rule.

**Reported, deciding nothing:** every metric of `p2_gr_report.METRICS` for L-G against frozen, R-G and O-G, and
O-G and R-G against frozen; the share of O-G's IDF1 gain that L-G keeps; L-G minus frozen on IDF1 beside the
P2-03b SAM 2.1 line of +0.088; the cost column (base-level `absorbed`, `pieces` and `own` object-frames, record
class `several`) for the four arms; both truth levels in the traces (ruling of 2026-12-16).

**Identity continuity** (ruling 102-0) is reported for the four arms and is not gated. By the user's ruling of
2026-12-21 it is a stated limit of paper two: grouping does not move it (P2-dev2: frozen 0.070, L-G 0.047, O-G
0.102), a hand-set acceptance of far retracted records keeps 17 of 158 events against 10 at IDF1 -0.004 (LOG-350),
and its learned gate failed its pre-run check (LOG-352).

**What follows.** Each outcome needs a ruling; nothing is started by this read.

- `validated`: paper two may state learned grouping before association as a method component on SAM 2.1, with
  the validation numbers. The test set of P2-S4 is not opened by this.
- `not validated`: reported with the failing condition. No threshold, head or rule is revised on validation and
  the set is not read again for L-G; L-G stays a development finding.
- a failed mechanism check: reported; no gate value is read. A repair that changes no number of the grouped arms
  (Section 9) may be followed by the missing steps; anything else is a new ruling.

## 7. Power of the gate at 43 houses

Estimated by resampling 43 houses from the 59 P2-dev2 per-house values (2,000 resamples, the gate's bootstrap
with 2,000 draws inside each), with L-G's advantage over frozen scaled and the other arms as measured.

| L-G advantage kept | `idf1_above_rule` | `node_f1_above_frozen` | `half_of_ceiling` | all three | node reading `no node cost` |
|---|---|---|---|---|---|
| 100 % | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| 80 % | 1.00 | 1.00 | 1.00 | 0.99 | 0.76 |
| 70 % | 0.85 | 1.00 | 0.82 | 0.70 | 0.34 |
| 60 % | 0.22 | 1.00 | 0.05 | 0.02 | 0.04 |

The gate holds at 80 % of the P2-dev2 effect, in 70 % of resamples at 70 % of it, and fails at 60 %. On 59
houses the confirmation's table held to about 70 % (from P2-dev values). `half_of_ceiling` and
`idf1_above_rule` are the binding conditions; `node_f1_above_frozen` holds even at half the effect. The table
assumes validation houses vary as P2-dev2 houses do; validation episodes are shorter on average (1,066 frames
against 1,211).

## 8. Variation read over head seeds (step 7)

As Section 8 of the confirmation: the gate and the node reading of each of the five head seeds against the same
frozen, R-G and O-G rows; `stable` when the gate holds for all five, else `seed-dependent`. It does not change
`validated`. On P2-dev2 the read was `stable` and seed 7 was the weakest head on IDF1 (LOG-347). The heads are
pinned by the digests recorded in `results/p2_lg_confirm_seeds_sam2_3e4d8da.json`.

**Memory seeds (step 8, released separately).** Every paper-two run on SAM 2.1 so far uses memory seed 7. For
each of the S3-03 memory seeds 19, 31, 43 and 59 the frozen memory runs on the released cache and on the R-G, L-G
(head seed 7) and O-G caches of step 3; the frozen run of each seed is new, since P2-02 released seed 7 only. Read:
the gate and the node reading per memory seed; `stable over memory seeds` when the gate holds for all five (seed 7
from step 6), else `memory-seed-dependent`. It does not change `validated`. Precondition, to be shown at the code
review: the caches do not depend on the memory seed (they read the ReID projection pinned per mask source, not the
cost heads). If they do, step 8 is not run as written and the user rules.

## 9. The one read

1. The gate is evaluated once, from one export. The export is written once all runs of steps 3 to 5 have
   succeeded.
2. A job that exits non-zero for an engineering reason (out of memory, disk, a host fault) is resumed from its
   receipts under the same code and commit. The failure and the resume are reported.
3. A code fix after the first cache job has started needs the user's review before any relaunch; it may touch
   only start-up, scheduling or reporting, and step 1's control replay is repeated under the fixed commit.
4. A fix that would change a grouped frame, a join, a memory step or a metric ends the read: the partial outputs
   are kept, nothing is exported, and the next step is a ruling.
5. After the export no further L-G, R-G or O-G run on validation is made without a new registration.

## 10. Cost and disk

Scaled by frames (0.64) from the P2-dev2 receipts; CPU only, one process and one thread per job, at most 1.2 GiB
per job on P2-dev2 (the largest validation house is 9 % longer than P2-dev2's; step 1 measures it).

| Step | CPU-h | Disk |
|---|---|---|
| step 0, 43 observe replays | about 10 (0.77 CPU-h for 3,557 frames on P2-dev2) | job outputs below 1 GiB |
| steps 1 to 6 | 75 to 90: about 5 h at 16 workers | three caches about 29 GiB; job outputs below 1 GiB |
| step 7, four head seeds | 60 to 125 (the upper figure is P2-dev2's on a shared host) | about 9 GiB per seed cache |
| step 8, four memory seeds | 110 to 160 (16 arm runs of 43 houses) | job outputs only; needs the three caches of step 3 |

Host, worker count and stop lines are the slot of the coordinating session at release. The entry points stop
starting jobs below 30 GiB free. Measured on westc at the listing: 49 GiB free of 450. Step 3 therefore cannot
start as things stand: it needs about 59 GiB (29 GiB of caches above the 30 GiB line). Plan, each removal on the
user's word only: the L-G P2-dev2 cache (15 GiB, `p2-sam2-lgconf/cache/L-G`) before step 3; the R-G and O-G
validation caches after the report of step 6 is accepted and step 8 has run or is declined; each seed cache after
its 43 run receipts verify. Free disk is measured again at each release.

## 11. Limits

1. Validation is paper one's selection set and has been read by the stages of Section 3. The frozen arm was
   selected on it, which favours the control.
2. Paper two has no test set yet (P2-S4 is not authorized). A `validated` L-G is a validation result.
3. The gate reads one head seed and one memory seed. Steps 7 and 8 vary each of them alone, not jointly.
4. R-G's thresholds were chosen on P2-dev, so `idf1_above_rule` partly measures the rule's fit to P2-dev. R-G
   minus frozen is reported for this.
5. The head's open-loop grouped-pair precision on the selection houses is 0.357 and stays on record as a failed
   check of the L-G registration; the closed-loop gate is the test, as on P2-dev2.
6. O-G's limits carry over: the joined descriptor is approximate, the frozen heads saw ungrouped fragments, and
   objects without a mask are out of reach. The ST trace code is exploratory and unreviewed.
7. Identity continuity is not improved by L-G (Section 6).

## 12. Choices fixed by the user's ruling of 2026-12-21

The user took the recommended form of each ("登记 L-G 验证协议，八项按推荐"); the other forms are kept for the
record.

1. **Gate.** Recommended: the three conditions and the node reading of P2-dev2, unchanged, decided on head seed 7.
   Other: decide on the mean over the five head seeds (five caches before any gate value; seed 7 was the weakest
   head on P2-dev2, so the recommended form is the stricter one there).
2. **Head seeds.** Recommended: step 7 inside the same release, reported as `stable` or `seed-dependent`. Other:
   seed 7 only (saves 60 to 125 CPU-h; the paper then reports one head on validation).
3. **Memory seeds.** Recommended: registered now as a separately released variation read over the four other
   S3-03 memory seeds (about 110 to 160 CPU-h, four frozen runs to add, more code to review), because SAM 2.1 is
   the primary front end of paper two and validation should be read under one protocol. Other: seed 7 only,
   stated as limit 3.
4. **O-G on validation.** Recommended: run, as the ceiling and the target of `half_of_ceiling` (the oracle bounds
   of P2-02 were read on validation the same way). Other: drop O-G and `half_of_ceiling`; the gate then has two
   conditions.
5. **Trial.** Recommended: control replay and three caches of the largest house, no grouped run.
6. **The one read** as in Section 9.
7. **Control.** A listing of names and counts on the host, announced to the coordinating session; done, with the
   result in Section 3.
8. **Disk plan** of Section 10.

No EXECUTE.md entry is written by this registration; the LOG entry is written with the result.
