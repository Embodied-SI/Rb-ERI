# L-G on P2-dev2: confirmation of the learned grouping on houses outside P2-dev (registration)

Date: 2026-12-17. Paper two (D-225), stage P2-S2, branch `claude/sam2-rescue-7661b8`.
Status: **all steps run. Steps 1 to 6 on 2026-12-18: all mechanism checks passed, L-G is `confirmed`, node
reading `no node cost` (Section 13, LOG-345). Step 7 on 2026-12-18 and 2026-12-19: the gate holds for all five
head seeds, `stable` (Section 14, LOG-347).** The user ruled on 2026-12-17 "登记 P2-dev2 确认" after the L-G-c
result (LOG-343), passed the code review of `8e7b4b8` (D-059) on 2026-12-18, released the trial, then steps 2
to 6 ("放行 P2-dev2 全量") and then step 7 ("放行第 7 步"). This registration opens neither the validation set
nor test; each next step needs the user's ruling.

## 1. Question

On the 58 SAM 2.1 P2-dev houses the learned grouping L-G raised IDF1 by +0.124 and node F1 by +0.070 over the
frozen memory and IDF1 by +0.058 over the rule R-G (LOG-341). That reading is a diagnostic: its pre-run check
failed, and P2-dev is the set on which R-G's thresholds were chosen, GR was read and the choice between L-G and
L-G-c was made (LOG-343).

This reading asks whether the same L-G, with nothing changed, shows the same effects on houses that no grouping
decision has read. It decides whether learned grouping before association is carried forward as a candidate
component of paper two, or whether the P2-dev result stays a development reading.

## 2. What is fixed

Everything of L-G is as in `docs/reviews/2026-12-16_p2_sam2_lg_registration.md` (Sections 2, 4, 5):

- the pair head of seed 7, sha256 `2ce915f2d8e162e4e9a0d1007878b6aa56d39052c96b5996d978b5cd0c46523e`
  (`p2-sam2-lg/heads/s7.json`), trained on 85 houses and selected on 47, none of them in P2-dev or P2-dev2;
- average linkage at mean probability 0.5, each group through O-G's plan (`p2_gr_grouping.group_plan`);
- the frozen `dea8c20` memory, heads, configuration and evaluator; SAM 2.1 front end; memory seed 7;
- R-G's rule (nested, pixel ratio at least 0.5 or ReID cosine at least 0.8) and O-G as in GR.

Not carried over: the 0.90 open-loop imitation limit of the L-G registration (Section 7). The head's grouped-pair
precision on the selection houses is 0.357 and stays on record as a failed check. Section 12 of that registration
shows the limit was not calibrated against the rule, and LOG-343 shows that open-loop precision ranks the two
thresholds against the closed loop. The gate of Section 6 is the test here.

| Arm | Frame given to the memory | Source |
|---|---|---|
| `frozen` (control) | the released SAM 2.1 cache | the observe job P2-03c-2 released for each house |
| `R-G` | GR's rule | new, `p2_gr.py --set p2_dev2` |
| `O-G` (ceiling) | grouping by the private label | new |
| `L-G` | masks grouped by the head of seed 7 at 0.5 | new |

## 3. Data and read boundary

P2-dev2 is the registered extension of P2-dev (`boundary.p2_dev_episodes(..., extended=True)`, positions 61 to 120
of the succeeded S3 train episodes); 59 of its 60 houses have a SAM 2.1 cache (`p2_lg.house_lists()["p2_dev2"]`),
71,477 frames against 65,634 on P2-dev. The largest house is `procthor10k-0.1.2-train-08490` (3,557 frames).

What has read these houses before:

- P2-03c-2 (2026-12-09 and 12-10, code `23f1f11`) ran the frozen memory and the teachers T-P, T-B1, T-CR and the
  archived OG on them for the C-CR gate (T-CR minus frozen +0.100 IDF1). The frozen arm's metrics on P2-dev2 are
  therefore known. All 59 observe jobs succeeded and are the control of this reading.
- No grouping run. The L-G pair tables refuse a P2-dev2 house; R-G's thresholds were chosen on P2-dev; ST, GR,
  L-G and L-G-c read P2-dev only. The absorbed-object analysis read P2-dev and the selection houses.

The released observe specs differ from P2-dev's in `s1_mode` (`off` against `apart_only`), `reading` and
`side_file`. These select candidate logging and the P2-02i hook; the observe arm executes no edit. The control
replay (Section 5) checks that this entry point ends in the released final memory.

Read by the steps: the sealed cache frames and masks, the public record and depth, the frozen ReID projection and
the pair head (R-G and L-G caches; no private file); the private labels of the released history log (O-G cache);
the private record and instance image (traces and the evaluator, as on P2-dev). Every path passes the D-225-P
boundary. T1 `test/*` and T2 `s3-05-run/*` are not read; no path names the validation set.

## 4. Steps and entry points

All steps use `ops/p2/p2_gr.py --set p2_dev2` under an output root of their own
(`/root/autodl-tmp/p2-sam2-lgconf`); the P2-dev outputs under `p2-sam2-gr` are not touched. Each step refuses to
start until the one before it is done.

| Step | Command | Output |
|---|---|---|
| 1 trial | `run --arm control --episode procthor10k-0.1.2-train-08490`; `cache --arm R-G --arm O-G --arm L-G --head <lg out>/heads/s7.json --episode` the same house | control replay; three caches of the largest house: time, peak memory, bytes |
| 2 labels | `trace --arm frozen --level private`, then `--level base` | ST classes of the released frozen runs; the label check |
| 3 cache | `cache --arm R-G --arm O-G --arm L-G --head <lg out>/heads/s7.json` | `cache/<arm>/<episode>` |
| 4 run | `run --arm R-G --arm O-G --arm L-G` | `jobs/<arm>/<episode>/s7/run` |
| 5 trace | `trace --arm R-G --arm O-G --arm L-G --level private`, then `--level base` | ST classes of the grouped runs |
| 6 report | `ops/p2/p2_lg.py report-confirm --gr-out <out> --export ...` | checks, gate, readings, one export |
| 7 seeds (own release) | Section 8 | the variation read |

Step 1 stops for a report (the control result, and the disk and time the largest house implies). Step 6 stops
for a report. Step 7 runs only on its own release.

Code: `ops/p2/p2_gr.py` (`--set`, `base_jobs`, the `frozen` trace arm, the arms `L-G-s<seed>`);
`ops/p2/p2_02f_job.py` (`observe_of`: a job spec may name the phase and split of the observe job it reads; the
P2-dev specs are unchanged); `ops/p2/p2_gr_cache_job.py` (the head's seed is checked against the arm);
`ops/p2/p2_lg.py` (`house_lists` returns the two sets, `report-confirm`); the new
`src/identity_revision/p2_lg_confirm.py` (gate, readings, checks). Tests: `tests/test_p2_lg_confirm.py`
(19 tests, including the report on a fabricated tree of 59 houses) and one test in `tests/test_p2_02f_dev.py`;
the GR, L-G, L-G-c, ST and P2-02f suites pass unchanged apart from one assertion on the list of learned arms.

## 5. Mechanism checks (ruling 88), limits fixed before any run

The gate is not evaluated when one fails; the failure is reported.

| Check | Pass |
|---|---|
| `houses` | the rows cover exactly the 59 P2-dev2 houses; none is a P2-dev, L-G training or selection house |
| `control_reproduced` | the control replay of the trial house ends in the released final memory |
| `labels_consistent` | the private-level trace of the released frozen run is done for all 59 houses (a trace job fails on a label that differs from the instance image, or when its ledger does not reproduce the released analysis) |
| `head` | every L-G cache job read the head of Section 2 and grouped at 0.5 |
| `cache_checks` | 59 cache jobs in each of R-G, O-G and L-G, each passing GR's C1 checks |
| `joins_failed_share` | joins refused for depth support at most 1 % of planned joins, for O-G and for L-G |
| `runs_complete` | 59 succeeded runs in each of frozen, R-G, O-G and L-G |

`labels_consistent` stands in for ST's label check on P2-dev (zero mismatches over 58 houses): O-G groups by the
labels of the released history log, and step 2 runs before the caches.

## 6. Gate, readings and what follows

Statistics as in GR (`p2_gr_report.comparison`): per-house differences, mean over houses, paired house bootstrap
with 10,000 draws and seed 20261205, one-sided 95 % lower bound. A house where the metric is undefined in any of
the four arms is left out of that metric.

**Gate** (`p2_lg_confirm.gate`). L-G is `confirmed` when all three hold. The lower bound decides each.

| Condition | Statistic | Holds when | P2-dev (mean, bound) |
|---|---|---|---|
| `idf1_above_rule` | L-G minus R-G, IDF1 | bound above 0 | +0.058, +0.048 |
| `node_f1_above_frozen` | L-G minus frozen, node F1 | bound above 0 | +0.070, +0.059 |
| `half_of_ceiling` | per house, (L-G minus frozen) minus half of (O-G minus frozen), IDF1 | bound above 0 | +0.053, +0.043 |

These are the falsifier of the L-G registration (Section 8) and the first half of its `usable` reading, with the
bound in place of the estimate. All three must hold, so no multiplicity correction is applied.

**Node reading** (`node_reading`); it words the claim and is not part of the gate. `no node cost` when the lower
bound of L-G minus R-G on node F1 is at least -0.01, else `node cost`. On P2-dev the two arms tie (+0.008, bound
-0.001) while L-G absorbs 14,765 object-frames against R-G's 2,220. With `node cost`, a confirmed L-G is stated
as a trade of node F1 for IDF1 against the rule.

**Reported, deciding nothing:**

- every metric of `p2_gr_report.METRICS` for L-G against frozen, R-G and O-G, and O-G and R-G against frozen;
- L-G minus frozen on IDF1 beside the P2-03b SAM 2.1 line of +0.088 and T-CR's +0.100 on the same houses;
- the share of O-G's IDF1 gain that L-G keeps (87.3 % on P2-dev);
- the cost column: base-level `absorbed`, `pieces` and `own` object-frames and the record class `several`, for
  the four arms, from the traces.

**What follows.** Each outcome needs a ruling; nothing is started by this stage.

- `confirmed`: learned grouping is a candidate component. The next step is a protocol for the validation set,
  which this registration does not open.
- `not confirmed` on `idf1_above_rule`: the head adds nothing to the rule on unread houses; the grouping track
  stops at R-G.
- `not confirmed` on `node_f1_above_frozen` or `half_of_ceiling`: reported with the failing condition; the choice
  between stopping and a revised design is the user's.
- a failed mechanism check: reported; no gate value is read.

## 7. Power of the gate

Estimated by resampling 59 houses from the P2-dev per-house values (2,000 resamples, the gate's own bootstrap
inside each), with L-G's advantage over frozen scaled and the other arms as on P2-dev.

| L-G advantage kept | `idf1_above_rule` | `node_f1_above_frozen` | `half_of_ceiling` | all three | node reading `no node cost` |
|---|---|---|---|---|---|
| 100 % | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 |
| 80 % | 1.00 | 1.00 | 1.00 | 1.00 | 0.21 |
| 70 % | 1.00 | 1.00 | 0.97 | 0.97 | 0.01 |
| 60 % | 0.55 | 1.00 | 0.28 | about 0.25 | 0.00 |

The gate holds down to about 70 % of the P2-dev effect. The node reading is the sensitive one: a tenth less node
gain turns it to `node cost` in about a third of resamples. This is why it words the claim and does not gate it.
The table assumes P2-dev2 houses vary as P2-dev houses do; T-CR minus frozen was +0.083 on P2-dev and +0.100 on
P2-dev2.

## 8. Variation read over head seeds (step 7, released separately)

One training run can flip the order of two arms (ruling 82). The four other heads of the L-G recipe already
exist (`heads/s19.json`, `s31`, `s43`, `s59`; best epochs 0 to 6) and have been read open loop only.

- Arms `L-G-s19`, `L-G-s31`, `L-G-s43`, `L-G-s59`: L-G with that head, same threshold, plan, memory and houses.
  Steps: `cache --arm L-G-s<seed> --head <lg out>/heads/s<seed>.json`, `run`; no trace. The cache step refuses a
  head whose seed is not the arm's.
- Read (`p2_lg_confirm.seed_reading`, `report-confirm --seeds`): the gate and the node reading of each of the five
  head seeds against the same frozen, R-G and O-G rows. `stable` when the gate holds for all five, else
  `seed-dependent`.
- It does not change `confirmed`, which is decided on seed 7 alone. It limits what a pass may be called: with
  `stable`, a property of the recipe; with `seed-dependent`, a property of this head, and the validation protocol
  must then plan for seed variance.

## 9. Cost and disk

Estimates from the P2-dev receipts, scaled by frames (1.09):

| Step | CPU-h |
|---|---|
| trial (control replay and three caches of the largest house) | about 3 |
| frozen traces, both levels | 11 |
| caches, three arms | 35 |
| runs, three arms | 34 |
| traces, three arms, both levels | 33 |
| steps 1 to 6 | about 116: 14.5 h at 8 workers, 7.5 h at 16 |
| step 7, four seeds (cache and run) | 90: 11 h at 8 workers, 5.6 h at 16 |

westc has 32 cores and a 60 GiB memory cap; 8 workers peaked at 13.3 GiB anon. Another session held 16 workers on
2026-12-17, and the L-G-c steps took about twice their unloaded time. The worker count is the slot granted at
release.

Disk. The entry points stop starting jobs below 30 GiB free on `/root/autodl-tmp`. The three P2-dev2 caches need
about 44 GiB (P2-dev: R-G 13.1, O-G 13.9, L-G 13.0 GiB), each seed cache about 14 GiB more. At registration 46.8
GiB were free (after the L-G-c cache was deleted on the user's word), so the steps could not start. The plan,
each deletion needing the user's explicit word:

1. before step 3: remove the three P2-dev arm caches `p2-sam2-gr/cache/{R-G,O-G,L-G}`. **Done 2026-12-17** on the
   user's word ("删除三个 P2-dev 缓存"): 41,004 MiB of frame caches, resolved read-only first; the runs, traces,
   grouping plans and exports of all four P2-dev arms are intact (58 houses each). 87 GiB are free; about 43 GiB
   will remain after step 3. A P2-dev cache is rebuilt in 1.5 to 3 h if needed.
2. before step 7: remove the P2-dev2 caches of R-G and O-G once the report of step 6 is accepted; each seed's
   cache is removed after its 59 run receipts verify. Not decided.

## 10. Limits

1. P2-dev2 is a development set from the training split. A pass supports carrying L-G forward; a claim in the
   paper needs the validation set under its own protocol.
2. The frozen arm's results on P2-dev2 were known before this registration (Section 3). No L-G, R-G or O-G result
   on it exists.
3. The gate reads one head seed and one memory seed. Step 7 varies the head seed only; the frozen memory has one
   released seed on these houses.
4. R-G's thresholds were chosen on P2-dev by a rule ledger, so R-G may lose more than L-G on new houses. A pass
   on `idf1_above_rule` then partly measures the rule's fit to P2-dev. R-G minus frozen is reported for this.
5. The node margin of -0.01 (9 % of O-G's node F1 gain on P2-dev) is a choice fixed here.
6. O-G's limits carry over: the joined descriptor is approximate, the frozen heads saw ungrouped fragments, and
   objects without a mask are out of reach. The ST trace code is exploratory and unreviewed.

## 11. Choices fixed here for review

1. L-G unchanged, seed 7 head pinned by its digest; the 0.90 imitation limit not carried over.
2. The control: the observe jobs P2-03c-2 released, with one control replay on the largest house.
3. The gate: three conditions, each decided by the one-sided 95 % lower bound.
4. Node F1 against R-G as a reading with a margin of -0.01, outside the gate.
5. The +0.088 line of P2-03b reported and not applied.
6. `labels_consistent` by the frozen private-level traces, run before the caches.
7. The variation read: four more head seeds, cache and run only, `stable` when all five pass the gate; released
   separately.
8. The disk plan of Section 9.

No EXECUTE.md entry is written by this registration; the LOG entry is written with the result.

## 12. Trial (step 1), run 2026-12-18

Released by the user on 2026-12-18 ("放行 P2-dev2 试跑"); slot granted by the coordinating session (serial, at
most 3 workers, one thread each, nice 19, stop above 12 GiB anon). westc, code `3e4d8da` (clean), frozen
worktree `dea8c20` (clean), house `procthor10k-0.1.2-train-08490` (3,557 frames, 38,008 fragments).

| Command | CST | Exit | Wall | CPU | Peak RSS per job |
|---|---|---|---|---|---|
| `run --arm control`, 1 worker | 07:27:56 to 08:14:00 | 0 | 46.1 min | 0.77 CPU-h | 1.20 GiB |
| `cache --arm R-G --arm O-G --arm L-G`, 3 workers | 08:14:00 to 08:45:49 | 0 | 31.8 min | 1.55 CPU-h | 0.63, 0.19, 0.66 GiB |

Host: anon peak 1.46 GiB (0.45 GiB before the start), `oom_kill` 0, free disk 113 to 111 GiB.

- **`control_reproduced`: passed.** The replay through this entry point ends in the final memory P2-03c-2
  released (`integrity_identical` true), so the spec differences of Section 3 do not change the frozen run.
- **`head`**: the L-G cache job read sha256 `2ce915f2...46523e`, seed 7, and grouped at 0.5.
- **C1 checks**: passed for the three caches (no frame digest, unchanged-frame or geometry difference; 901 and
  2,809 joined masks checked for O-G and L-G). Joins refused for depth support: 0 of 901 (O-G), 0 of 2,809 (L-G).

| Cache | Bytes | Fragments after (of 38,008) | Joins | Dropped as nested |
|---|---|---|---|---|
| R-G | 742.0 MB | 30,037 | 0 | 7,971 |
| O-G | 796.1 MB | 34,915 | 901 | 1,849 |
| L-G | 745.5 MB | 30,320 | 2,809 (243,736 pairs scored, 5,341 groups) | 3,948 |

L-G joins three times as many masks as the label grouping on this house. This is the over-grouping seen on
P2-dev (LOG-341, LOG-343); what it costs here is read only from the traces of step 5. No grouped run exists and
no metric of any grouped arm on P2-dev2 has been read.

Scaled by frames (71,477 / 3,557 = 20.1):

| Quantity | Section 9 estimate | From the trial |
|---|---|---|
| three caches, disk | about 44 GiB | 42.7 GiB |
| three caches, CPU | 35 CPU-h | 31 CPU-h |
| one run arm, CPU | 11.3 CPU-h | at most 15.4 CPU-h |
| steps 1 to 6 | about 116 CPU-h | 112 to 124 CPU-h |
| memory per job | about 1.1 GiB | at most 1.2 GiB: about 10 GiB at 8 workers, 20 GiB at 16 |

The run figure is an upper bound: the largest house holds the most records, and the frozen memory's time per
frame grows with them (0.78 s per frame here against 0.60 s on average over P2-dev). The estimates of Section 9
stand. Free disk after step 3 would be about 70 GiB.

## 13. Result (steps 2 to 6), run 2026-12-18

Released by the user on 2026-12-18 ("放行 P2-dev2 全量"); slot granted by the coordinating session (16 workers, one
thread each, nice 19, steps serial, stop above 32 GiB anon or below 30 GiB free). westc, code `3e4d8da` (clean),
09:42:02 to 17:56:34 CST, every step exit 0, 131.2 CPU-h, anon peak 11.2 GiB, `oom_kill` 0, free disk 111 to 69
GiB. The full record is LOG-345 in EXECUTE.md; the export is `results/p2_lg_confirm_sam2_3e4d8da.json`.

Mechanism checks: all seven passed (59 houses; control reproduced; 59 frozen private-level traces; one head
digest and one threshold; 59 cache jobs per arm; joins refused 0 of 21,716 for O-G and 0 of 67,949 for L-G; 59
runs per arm).

| Condition | Mean | Bound | Holds |
|---|---|---|---|
| `idf1_above_rule` | +0.056 | +0.046 | yes |
| `node_f1_above_frozen` | +0.062 | +0.054 | yes |
| `half_of_ceiling` (share of the ceiling 0.828) | +0.050 | +0.041 | yes |

**`confirmed`.** Node reading: L-G minus R-G on node F1 is +0.015 (bound +0.006): **`no node cost`**. Context: L-G
minus frozen on IDF1 is +0.126 (bound +0.113) beside +0.088 and +0.100.

Cost column, base level, of 241,542 object-frames (frozen, R-G, L-G, O-G): `absorbed` 1,789, 2,839, 17,873, 1,789;
`pieces` 50,769, 24,946, 6,393, 3,966; `own` 132,936, 157,043, 158,222, 175,948; record class `several` 111,102,
102,804, 58,561, 42,932. L-G holds 3,749 instances in memory against 4,075 in frozen.

Against Section 9: steps 1 to 6 used 133.5 CPU-h (estimate about 116; from the trial 112 to 124); the caches take
45.1 GiB (estimate 44). What follows is the `confirmed` line of Section 6: each next step needs a ruling, and this
result opens neither the validation set nor test. Step 7 and the deletions it needs (Section 9) are not decided.

## 14. Result (step 7, head seeds), run 2026-12-18 and 2026-12-19

Released by the user on 2026-12-18 ("放行第 7 步"); two batches of two seeds in slots granted by the coordinating
session (16 and 20 workers, one thread each, nice 19, stop above 40 GiB anon or below 30 GiB free). westc, code
`3e4d8da` (clean), 2026-12-18 20:47:42 to 2026-12-19 08:58:15 CST, every step exit 0, 192.5 CPU-h (estimate 90;
the host was shared with paper one's jobs), anon peak 23.8 GiB, `oom_kill` 0, free disk 69 to 40 GiB. The full
record is LOG-347 in EXECUTE.md; the export is `results/p2_lg_confirm_seeds_sam2_3e4d8da.json`.

Disk, item 2 of Section 9: the user ruled "删第一批两个种子的缓存". The frame caches of `L-G-s19` and `L-G-s31`
were removed between the batches after their 59 run receipts, 59 cache receipts and 59 grouping summaries
verified; the job directories are kept. After the report the user ruled "删第二批两个种子的缓存", and the caches
of `L-G-s43` and `L-G-s59` were removed the same way on 2026-12-19. On "删 R-G 和 O-G 的 P2-dev2 缓存" the
caches of R-G and O-G were removed the same day; their runs, traces and grouping summaries are kept. The cache
of L-G is kept.

Each seed arm has 59 cache jobs with `checks_passed`, one head digest with the arm's seed, no refused join and 59
runs.

| Head seed | `idf1_above_rule` | `node_f1_above_frozen` | `half_of_ceiling` (share) | Gate | node F1 − R-G |
|---|---|---|---|---|---|
| 7 | +0.056 (+0.046) | +0.062 (+0.054) | +0.050 (+0.041), 0.828 | holds | +0.015 (+0.006) |
| 19 | +0.068 (+0.057) | +0.065 (+0.056) | +0.062 (+0.053), 0.909 | holds | +0.017 (+0.010) |
| 31 | +0.073 (+0.062) | +0.072 (+0.064) | +0.067 (+0.058), 0.940 | holds | +0.024 (+0.016) |
| 43 | +0.075 (+0.064) | +0.058 (+0.049) | +0.069 (+0.061), 0.954 | holds | +0.010 (+0.001) |
| 59 | +0.070 (+0.059) | +0.063 (+0.054) | +0.064 (+0.055), 0.922 | holds | +0.016 (+0.007) |

**`stable`**: the gate holds for all five heads, and the node reading is `no node cost` for all five. By Section 8
a pass may be called a property of the recipe, within one memory seed and one development set. `confirmed` stays
as decided on seed 7. No trace was taken for the seed arms, so the cost column of Section 13 is known for seed 7
only.
