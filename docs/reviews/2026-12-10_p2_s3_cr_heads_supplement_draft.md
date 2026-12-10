# P2-S3 supplement after C-CR: learned heads for constrained repair (registration draft, 2026-12-10)

Status: ruled. The user approved items Q1 to Q8 as proposed on 2026-12-10 (「按推荐登记」); the registered
text is the ruling of 2026-12-10 in `docs/DECISIONS.md`, which governs where this draft differs. Nothing in it is
implemented or run. It reads no validation,
`test/*` or `s3-05-run/*` file. Requested by the user on 2026-12-10 (「按推荐 A：先交原因表读取器评审，同时起草
P2-S3 补充提案」). It follows the item "After a pass" of the ruling of 2026-12-08 on P2-03c (constrained repair,
CR): "head features for the new rows, harvests, training and the validation rule come as a P2-S3 supplement".

Abbreviations: OG, the oracle that repairs on truth-gated candidates; T-B1, T-P, T-CR, the teacher deciding the
public candidates of B1, of B1 with cannot-links, and of CR (links, fold-line rows F, position rows G); C-CR, the
ceiling gate of CR; IDF1, identity F1; B³, B-cubed precision and recall; R-B1, the registered validation rule of
the learned B1 arm (P2-03b-P item 12); r0, r1, t0, t1, the harvest and training rounds of P2-03b-P item 9.

## 1. Facts this draft rests on

### 1.1 Registered readings (P2-dev2, seed 7; `results/p2_03c_2_gate_<front_end>_23f1f11.json`, commit `1cfa56a`)

| IDF1, arm minus frozen (one-sided 95 % lower bound) | instance, 60 houses | SAM 2.1, 59 houses |
|---|---|---|
| T-B1 | +0.0579 (+0.0493) | +0.0664 (+0.0547) |
| T-P | +0.0777 (+0.0671) | +0.0652 (+0.0526) |
| T-CR (gate C-CR; line +0.05, +0.088) | +0.1053 (+0.0924), passed | +0.1001 (+0.0857), passed |
| OG under `archived` | +0.1243 (+0.1095) | +0.2034 (+0.1822) |
| T-CR as a share of OG | 0.85 | 0.49 |

- B³ recall, T-CR minus frozen: +0.027 (lower bound +0.020) on instance, −0.037 (−0.049) on SAM 2.1. B³
  precision: +0.131 and +0.217.
- Teacher-positive rows of T-CR per 100,000 rows: instance, registered SPLIT 252, F 361, G 281, MERGE 108;
  SAM 2.1, registered SPLIT 517, F 144, G 425, MERGE 41. Positive rows in 60 and 59 houses: instance 1,377 +
  1,293 + 980 SPLIT and 294 MERGE; SAM 2.1 4,920 + 3,624 + 2,414 SPLIT and 2,273 MERGE (first pass).
- Under the mapping of the ruling of 2026-12-08, SAM 2.1 is the primary front end and instance the comparison
  column.
- No P2-03b harvest or training has run (no `run_harvest_*` step exists under the P2-03b output root on westc):
  the amortization error of a learned SPLIT or MERGE head is unmeasured in this project.
- Measured cost on westc (job receipts, one thread per job): T-CR 0.47 CPU-h per house on instance and 0.54 on
  SAM 2.1; frozen and OG 0.27 and 0.39. Peak resident memory of a T-CR job: median 0.9 GiB, 90th percentile
  5.3 GiB, maximum 6.5 GiB on instance; 1.4, 13.3 and 20.4 GiB on SAM 2.1.

### 1.2 Cause table and strata (P2-dev2, seed 7; `results/p2_03c_2_causes_<front_end>_44c8712.json`, commit `1d95af5`)

Added on 2026-12-10 after the user's code review of the reader (「通过并读取」). The reader replayed the stored
`history.json.gz` of the 300 and 295 jobs; every replay gives its job's IDF1 counts. Reported beside C-CR, not
gating. Definitions are in the export (`definitions`). Shares are of the in-scope fragments at the episode end
(281,561 on instance, 258,560 on SAM 2.1).

| Share of in-scope fragments | frozen | T-B1 | T-P | T-CR | OG |
|---|---|---|---|---|---|
| instance, misplaced | 19.0 % | 9.5 % | 5.5 % | 2.0 % | 0.5 % |
| instance, fragmented | 0.7 % | 0.6 % | 1.4 % | 1.2 % | 0.6 % |
| SAM 2.1, misplaced | 34.4 % | 19.6 % | 10.3 % | 4.1 % | 0.3 % |
| SAM 2.1, fragmented | 5.9 % | 6.7 % | 13.8 % | 15.6 % | 6.6 % |

| Misplaced fragments by cause | instance T-B1 | T-P | T-CR | SAM 2.1 T-B1 | T-P | T-CR |
|---|---|---|---|---|---|---|
| `split_residual` | 11,661 | 6,517 | 1,595 | 15,417 | 8,320 | 4,742 |
| `fold_other` | 7,936 | 2,230 | 34 | 23,000 | 7,986 | 714 |
| `refold` | 2,515 | 0 | 0 | 3,220 | 35 | 0 |
| `wrong_bind` | 1,828 | 4,076 | 3,065 | 3,809 | 5,975 | 3,651 |
| `merge_joined` and `merge_carried` | 976 | 933 | 114 | 1,399 | 1,252 | 527 |
| `other` | 1,765 | 1,634 | 790 | 3,704 | 3,193 | 1,022 |
| all | 26,681 | 15,390 | 5,598 | 50,549 | 26,761 | 10,656 |

- The two hypotheses of the P2-03c draft are not refuted: `refold` falls to zero under links and `veto` (H-P), and
  `fold_other` falls from 2,230 to 34 and from 7,986 to 714 when the F rows are added (H-F).
- What T-CR leaves misplaced is mostly `wrong_bind` on instance (55 %) and `split_residual` on SAM 2.1 (45 %,
  with `wrong_bind` 34 %). Strata of the T-CR residual: instance 52 % same object, 23 % same type, 10 % other type,
  15 % no majority; SAM 2.1 19 %, 23 %, 32 %, 26 %. The `wrong_bind` counts are not comparable between arms: the
  trajectories differ, and a key moved by a later SPLIT or MERGE loses the mark.
- On SAM 2.1 the fragmented share more than doubles between T-B1 and T-P, where only links and `veto` are added,
  and rises again under T-CR; it rises in 57 of 59 houses from frozen to T-CR. OG, with three times the SPLITs
  of T-CR, stays at 6.6 %. On instance the rise is 0.5 points.
- The reader assigns a cause to misplaced fragments only. It does not say why a fragment is fragmented.

### 1.3 What follows from 1.1 (reasoning, not readings)

1. **The registered R-B1 line and the SAM 2.1 ceiling.** R-B1 asks for a point estimate of at least half of OG
   minus frozen on the same memory, with OG re-measured under the gate variant (item D3 of the ruling of
   2026-12-07). On P2-dev2 half of the `archived` OG gain is +0.062 on instance and +0.102 on SAM 2.1. T-CR is
   at +0.105 and +0.100. If validation resembles P2-dev2, a learned arm may lose 41 % of its ceiling on instance
   and still meet the line, and on SAM 2.1 the teacher itself is at the line. The C-CR line of SAM 2.1 (+0.088)
   was half of the validation OG bound of LOG-320, measured with closed records kept. This is a planning value
   from development houses and not a validation reading.
2. **The registered loss and a persistent SPLIT.** The frozen recipe weights positives by negatives over
   positives and accepts at sigmoid 0.5 (P2-03b-P items 7 and 9). With weight w the optimum logit is
   log(w p / (1 − p)), so the arm accepts a row when its probability of being positive exceeds about the base
   rate, 0.04 % to 0.5 % here. Under B1 a wrong SPLIT was folded back by the next deduplication. Under `veto` it
   stays until a decided MERGE removes it (Limits of the P2-03c ruling). The expected cost of the registered
   decision rule is therefore higher under CR than under the design it was registered for. This is a hypothesis;
   Section 3.3 tests it on the selection houses before any validation run.
3. **Where the distance to OG sits on SAM 2.1.** T-CR leaves 4.1 % of the fragments misplaced against 0.3 % under
   OG, and 15.6 % fragmented against 6.6 % (1.2). The B³ recall loss of T-CR (1.1) is therefore a loss by
   fragmentation, and it appears with links and `veto`, before the F and G rows. Hypothesis H-V: a SPLIT whose
   public partition cuts one instance leaves two linked successors, and `veto` then keeps apart the fold that the
   frozen deduplication would have made. Competing explanation: the extra records come from binds that the
   archived record no longer absorbs, and no MERGE row offers them. The stored jobs can separate the two (count
   the fragmented fragments whose record is linked to the largest record of their instance); that reading needs
   its own reviewed code and is not part of this draft. Either way this recall is lost in the ceiling, so no head
   trained on these candidates recovers it. On the P2-dev2 planning values R-B1 on SAM 2.1 is then out of reach
   without a change of links or `veto`, which is a revision of CR and outside this supplement.
4. **States.** r0 of P2-03b-P harvests rows from replays in which nothing is executed. Split successors, links
   and the fold entries that follow a SPLIT exist only when repairs run, so an observe-only r0 holds none of
   those states.

## 2. Hypotheses and what would refute them

| ID | Hypothesis | Test | Refuted if |
|---|---|---|---|
| H-A | A head of the frozen architecture keeps at least half of the public ceiling's IDF1 gain in closed loop | Check S-sel (3.4), then rule R-A (3.5) | CR minus frozen is below half of T-CR minus frozen |
| H-W | Under `veto` the positive-weighted loss accepts enough wrong SPLITs to lose B³ recall against the unweighted loss | The two-configuration selection (3.3) | The weighted configuration has the higher selection IDF1 and no lower B³ recall |
| H-V | On SAM 2.1 the fragmentation of T-CR comes from linked successors that `veto` keeps apart | A reading of the stored P2-dev2 jobs (1.3 item 3), by reviewed code; not planned in this draft | Fewer than half of the added fragmented fragments sit in a record linked to their instance's largest record |
| H-S | Rows harvested on the teacher's trajectory cover the learner's states | r1 against r0 row counts per family and lineage, and the selection loss of t0 on r1 rows (reported) | The held-out loss on r1 rows exceeds the r0 loss by more than the spread between head seeds |

Competing explanations kept in view: a pass of R-A may come from the registered rows alone, so the arm is also run
with F and G rows refused (reported, 3.5); the teacher labels of a SPLIT depend on fragments the head cannot see
as labels, so a low agreement may be a feature limit and not a training fault.

## 3. Design (proposed)

Base, unchanged: the candidates, links, `veto` filter, executor (`archived`, second MERGE pass, MERGE one to one),
teacher rules and successor initialisation (b) of P2-03c as run at `23f1f11`; the head architecture, optimiser,
schedule, epochs, seeds and checkpoint rule of P2-03b-P items 7 and 9; the houses of ruling 104-1 1a (instance
205 training and 47 selection houses, SAM 2.1 202 and 47); validation (43 episodes). CF is not built (M1).

### 3.1 Head set CR and features

- Two heads per front end: SPLIT (registered, F and G rows) and MERGE (first and second pass), trained separately
  per front end.
- SPLIT features: the B1 columns of `p2_03b_candidates` computed on every row, plus `sym_s4`, `is_position`,
  fold age in ticks, fold kind (deduplication, executed MERGE), whether the folded part is a split successor, the
  record's fold-entry count, the distance between the two parts' centroid means, and the record's link count.
  MERGE features: the B1 columns plus `pair_linked`, each record's link count and `second_pass`.
- Encoding as registered (log1p on counts, standardised on the training houses). All new columns are public:
  they come from the transaction log, the executed edits and the fragment store.
- Alternative: one SPLIT head per family (three small heads). Not proposed: fewer positives per head, and one
  SPLIT is executed per record and tick across families, so their scores must be comparable.

### 3.2 Harvests

- r0: the T-CR job (teacher acting) on the training and selection houses, seed 7, with a feature writer attached.
  On the 60 and 59 P2-dev2 houses the r0 job must reproduce the stored T-CR job (decisions and final memory
  digest); this is the integrity check of the writer.
- r1: the chosen t0 heads acting (3.3), on the training houses; the selection houses are covered by 3.3.
- t1 trains on the r0 and r1 rows, as P2-03b-P.
- Alternative: r0 from observe-only replays, as registered for B1 (cheaper by about 0.2 CPU-h per house; no
  successor, link or post-SPLIT fold state in r0).

### 3.3 Decision configuration, chosen on the selection houses

Two configurations, fixed here, no third:

- W: the registered loss (positives weighted by negatives over positives), accept at 0.5;
- U: the same loss without the weight, accept at 0.5.

Both are trained once at t0 (seed 7) on the r0 rows of the training houses. Each runs in closed loop on the 47
selection houses (seed 7). The configuration with the higher mean IDF1 on the selection houses is used for r1, t1
and validation; a difference below 0.005 keeps W, the registered one. Reported for both: accepted rows, the share
of them that is teacher-positive, B³ precision and recall, splits per lineage. Selection houses are not
validation houses and enter no rule.

### 3.4 Mechanism checks (ruling 88; lines fixed here)

- Decision ceiling: C-CR, passed (1.1).
- Integrity: rows sealed before labels; r0 reproduces the stored P2-dev2 T-CR jobs; a learned job with every row
  refused ends in the frozen job's final memory.
- Coverage (r0, training houses): at least 200 positive rows per head and at least 200 per SPLIT family, each
  from at least 15 houses. Below, the family is dropped from the head set by a ruling.
- S-sel, open-loop to closed-loop gap, before r1: the chosen configuration's CR minus frozen IDF1 on the
  selection houses is at least half of T-CR minus frozen on the same houses (T-CR there is part of r0). Below,
  the stage stops for a ruling before r1, t1 and validation.
- Imitation sufficiency: not applicable (the rule arm accepts every row), as for the B1 heads.
- Reported: `recall_miss` and amortization error per family; r1 minus r0 on the selection houses.

### 3.5 Validation rules (two-level house and seed bootstrap with 82-1 through `gate_metric`, 10,000 draws, seed 20261205, one-sided 95 %)

Arms, both front ends, memory seeds 7, 19, 31, 43, 59, head seed s with memory seed s: frozen; CR (learned); CR
with F and G rows refused (reported); T-CR (public ceiling, run after the t1 heads are frozen); OG under
`archived` with initialisation (b). SAM 2.1 runs five seeds because it is the primary front end (Limits of the
ruling of 2026-12-08 on the primary front end; claims review J2).

Fixed sequence, per front end:

1. **R-A, amortization.** CR minus frozen IDF1: lower bound above 0 and point at least half of T-CR minus frozen.
   Guards: node F1, CR minus frozen, lower bound above −0.02; B³ recall, CR minus T-CR, lower bound above −0.02.
2. **R-B1, unchanged.** CR minus frozen IDF1: lower bound above 0 and point at least half of OG minus frozen;
   node F1 lower bound above −0.02. Read only if R-A passes.

| R-A | R-B1 | Claim the paper may make for that front end |
|---|---|---|
| pass | pass | Learned SPLIT and MERGE recover at least half of the oracle bound |
| pass | fail | The heads keep at least half of what the public candidates allow; the measured share of the oracle bound is reported, and the half-of-oracle line is reported as not met |
| fail | not read | Negative result for the learned arm; the ceilings T-CR and OG are reported |

The B³ recall guard is taken against T-CR because the ceiling itself lowers B³ recall on SAM 2.1 (1.1) by
fragmentation that starts with links and `veto` (1.2): a guard against frozen would there be decided by the
candidates and not by the head.

Reported, not gating: the quantities of P2-03b-P item 12; the cause table, the strata and the fragmented share
per arm; splits per lineage; vetoed pairs; rows, positives and executions per family.

### 3.6 Cap

One head set, the two configurations of 3.3, one training recipe. No threshold, feature or house list changes
after r0 is read. Validation is read once per front end. A front end that fails R-A is reported as a negative
result of the learned arm; no further learned SPLIT or MERGE design is run on the frozen memory in the second
paper without a new decision.

## 4. Compute (estimates from the P2-dev2 receipts; a trial replaces them)

| Step | instance, CPU-h | SAM 2.1, CPU-h |
|---|---|---|
| r0, 252 and 249 houses | 118 | 134 |
| Frozen on the 47 selection houses (for S-sel) | 13 | 18 |
| Selection runs, 2 configurations, 47 houses | 47 | 50 |
| r1, training houses | 100 | 110 |
| Trainings (t0 twice, t1 five seeds) | under 5 | under 5 |
| Validation: CR and CR without F and G, 5 seeds | 215 | 232 |
| Validation: T-CR, 5 seeds | 101 | 116 |
| Validation: OG `archived`, 5 seeds | 58 | 84 |
| Validation: frozen, seeds 19, 31, 43, 59 | reused | 67 |
| Total | about 660 | about 820 |

About 1,480 CPU-h in all, CPU only. Validation episode lengths are assumed equal to the training houses'. The
SAM 2.1 T-CR jobs set the worker count: at the measured 90th percentile of 13.3 GiB, westc (60 GiB) holds about
four of them at once, which stretches the SAM 2.1 steps to several days. Either the job's memory is reduced
(an engineering change, reviewed, with a replay check that no reading changes) or a host with more memory is
rented for the SAM 2.1 steps.

Preconditions to verify by a file-presence inventory, not asserted here: the SAM 2.1 cost heads and ReID head for
the five seeds; the SAM 2.1 validation cache and side files; the train side files of all training and selection
houses (252 and 249 were present on westc on 2026-12-09).

## 5. Limits

- Sections 1.3 and 3.5 use P2-dev2 values as planning values. P2-dev2 houses are training houses; no validation
  value is known.
- R-A is a new rule, proposed after the P2-dev2 ceilings were read and before any validation file is read by a CR
  arm. R-B1 stays registered and is read after it; the paper states both.
- One teacher ceiling per front end and one seed stand behind every planning value. The amortization error of
  these heads is unknown.
- The `veto` cost of a wrong learned SPLIT is first measured in 3.3, on 47 houses and one seed.
- Selecting between W and U on the selection houses is model selection on houses that also give the checkpoint
  rule; it is disclosed and capped at two configurations.

## 6. Items for the user's ruling

- **Q1 Validation rule.** Proposed: R-A then R-B1 in a fixed sequence with the claim table of 3.5. Alternatives:
  (b) R-B1 only, as registered: no new rule; on the P2-dev2 planning values the SAM 2.1 teacher is at the line, so
  the primary front end is expected to fail whatever the head does. (c) R-A only, replacing R-B1: the registered
  line is dropped; the paper can then claim amortization only.
- **Q2 Decision configuration.** Proposed: W and U compared on the selection houses (3.3; about 97 CPU-h).
  Alternatives: (b) W only, as registered: no selection, and the hypothesis H-W stays untested until validation;
  (c) U only: changes the recipe without a measurement.
- **Q3 r0 trajectory.** Proposed: teacher acting (3.2). Alternative: observe-only r0, as registered for B1 (about
  100 CPU-h less over both front ends; r0 holds no post-SPLIT state).
- **Q4 Head layout.** Proposed: one SPLIT head with family columns and one MERGE head (3.1). Alternative: one
  SPLIT head per family.
- **Q5 SAM 2.1 seeds.** Proposed: five seeds with the two-level bootstrap, as instance. Alternative: seed 7 with a
  house bootstrap (about 410 CPU-h less); a single-seed column does not meet claims review J2 for a primary front
  end, so the mapping of 2026-12-08 would need its own ruling.
- **Q6 B³ recall guard.** Proposed: CR minus T-CR, lower bound above −0.02. Alternatives: (b) CR minus frozen,
  lower bound above −0.02 (on P2-dev2 the SAM 2.1 ceiling is at −0.037); (c) no recall guard, B³ recall reported.
- **Q7 SAM 2.1 memory.** Proposed: reduce the T-CR job's memory by a reviewed engineering change before r0.
  Alternative: rent a host with at least 256 GiB for the SAM 2.1 steps.
- **Q8 Fragmentation on SAM 2.1 (added after 1.2).** Proposed: keep CR as run, carry the fragmented share as a
  reported quantity and as the stated reason for the R-A, R-B1 sequence; read H-V on the stored jobs only if the
  user wants the mechanism in the paper. Alternative: revise links or `veto` before any harvest. That is a new
  revision of CR after its ceiling was read, needs houses other than P2-dev2 for its gate, and delays P2-S3 by a
  round of about 250 CPU-h.

After a ruling the items go into `docs/DECISIONS.md` as a supplement of P2-03b-P, and the code (feature writer,
head set CR, learned CR arm, rules R-A and R-B1 in the report) is delivered for review before any run (D-059).
