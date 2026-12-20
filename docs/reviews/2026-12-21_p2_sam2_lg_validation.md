# L-G on the validation set: the one read of the learned grouping (draft protocol)

Date: 2026-12-21. Paper two (D-225), branch `claude/sam2-rescue-7661b8`.
Status: **draft, not registered. Nothing is implemented and nothing has run.** The user released the drafting on
2026-12-21 ("身份连续性记为局限，放开 L-G 验证起草"). The draft becomes a registration only on the user's approval
of Section 12; the code then needs the user's review (D-059), and the trial and the run their own releases. This
draft reads no validation result and opens neither T1 `test/*` nor T2 `s3-05-run/*`.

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
| `frozen` | the released SAM 2.1 cache | control; the released frozen run (Section 3, open item O1) |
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

**Open item O1, the control.** The cache and run jobs take their frame list and audit arguments from a released
frozen run of the same house. Candidates: the P2-02 frozen jobs (`p2-02-out/jobs/validation/sam2/<episode>/s7/frozen`,
LOG-320) or the frozen jobs of the P2-03c validation phase. Which of them is on the host, and whether all 43 are
there, is settled by a listing of names and counts before registration (no result file is opened). If neither is
on the host, the frozen arm is run anew and must reproduce the LOG-320 house means before any grouped arm starts.

## 4. Steps and entry points (planned)

One output root of its own (`/root/autodl-tmp/p2-sam2-lgval`). Each step refuses to start until the one before it
is done.

| Step | Content | Output |
|---|---|---|
| 1 trial | control replay of the largest house; caches of R-G, O-G and L-G for that house; no grouped run | the control result; time, peak memory and bytes |
| 2 labels | private-level and base-level traces of the released frozen runs | ST classes of the frozen runs; the label check |
| 3 cache | caches of R-G, O-G and L-G, 43 houses | `cache/<arm>/<episode>` |
| 4 run | the memory on each cache | `jobs/<arm>/<episode>/s7/run` |
| 5 trace | both truth levels, three arms | ST classes of the grouped runs |
| 6 report | checks, gate, readings | one export, `results/p2_lg_validation_sam2_<commit>.json` |
| 7 head seeds | arms `L-G-s19`, `L-G-s31`, `L-G-s43`, `L-G-s59`: cache and run, no trace | the variation read of Section 8 |

Step 1 stops for a report. Steps 2 to 7 are one release; step 7 runs only if every mechanism check of step 6
passes. No result of a grouped arm is exported or inspected before step 6: the report refuses to run until
`runs_complete` holds, and the trial runs no grouped arm.

Code to write, then to review (D-059): a set `validation` in `ops/p2/p2_gr.py` naming the released frozen job of
O1; the D-225-P guard of `p2_02f_job.py` admits validation paths for this set only; a `report-validate` command
in `ops/p2/p2_lg.py` that reuses `p2_lg_confirm` (gate, node reading, seed reading) with the checks of Section 5;
tests on a fabricated tree of 43 houses. No change to the grouping, the cache job's arithmetic, the memory or the
evaluator.

## 5. Mechanism checks (ruling 88), limits fixed before any run

The gate is not evaluated when one fails; the failure is reported.

| Check | Pass |
|---|---|
| `houses` | the rows cover exactly the 43 validation episodes; none is a P2-dev, P2-dev2, L-G training or selection house |
| `control_reproduced` | the control replay of the trial house ends in the released final memory, and the frozen rows give the house means of LOG-320 (IDF1 0.724, node F1 0.523, to three decimals) |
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

Memory seeds. Every paper-two run on SAM 2.1 uses memory seed 7. A read over the other four memory seeds of S3-03
(frozen, R-G, L-G and O-G runs per seed; the caches do not depend on the memory seed, to be confirmed in the code)
is not part of this draft; Section 12, choice 3.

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
| steps 1 to 6 | 75 to 90: about 5 h at 16 workers | three caches about 29 GiB; job outputs below 1 GiB |
| step 7, four head seeds | 60 to 125 (the upper figure is P2-dev2's on a shared host) | about 9 GiB per seed cache |

Host, worker count and stop lines are the slot of the coordinating session at release. Free disk is measured at
release; the entry points stop starting jobs below 30 GiB free. Plan, each removal on the user's word only: the
R-G and O-G validation caches after the report of step 6 is accepted; each seed cache after its 43 run receipts
verify; the L-G P2-dev2 cache (15 GiB, `p2-sam2-lgconf/cache/L-G`) if the space is needed before step 3.

## 11. Limits

1. Validation is paper one's selection set and has been read by the stages of Section 3. The frozen arm was
   selected on it, which favours the control.
2. Paper two has no test set yet (P2-S4 is not authorized). A `validated` L-G is a validation result.
3. One memory seed. Step 7 varies the head seed only.
4. R-G's thresholds were chosen on P2-dev, so `idf1_above_rule` partly measures the rule's fit to P2-dev. R-G
   minus frozen is reported for this.
5. The head's open-loop grouped-pair precision on the selection houses is 0.357 and stays on record as a failed
   check of the L-G registration; the closed-loop gate is the test, as on P2-dev2.
6. O-G's limits carry over: the joined descriptor is approximate, the frozen heads saw ungrouped fragments, and
   objects without a mask are out of reach. The ST trace code is exploratory and unreviewed.
7. Identity continuity is not improved by L-G (Section 6).

## 12. Choices for the user's review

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
7. **Control (O1).** A listing of names and counts on the host, announced to the coordinating session, before
   registration.
8. **Disk plan** of Section 10.

No EXECUTE.md entry is written by this draft; the LOG entry is written with the result.
