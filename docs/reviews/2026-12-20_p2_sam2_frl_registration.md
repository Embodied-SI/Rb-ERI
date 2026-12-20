# F-RL: a learned gate for accepting far retracted records on the frozen SAM 2.1 memory (registration)

Date: 2026-12-20. Paper two (D-225), stage P2-S2, branch `claude/idc-reid-diagnosis-57ef49`.
Status: **registered; approved by the user as recommended ("Approve as recommended", 2026-12-20; ruling entry in
`docs/DECISIONS.md`). Code of steps 1 to 4 (`9abdc17`, `a3381f3`, `73d01eb`) passed the user's review on
2026-12-20 ("Code review passed"). Step 1 ran on 2026-12-20; step 2 failed G2 (cross-fitted AUC 0.772 against 0.80) and the user closed F-RL on that failure ("按 G2 失败关闭 F-RL，追加记录 LOG-352", 2026-12-21; LOG-352). Steps 3 to 5 are not run.** After F-R read `holds` (LOG-350) the user
chose to draft the learned form of the acceptance ("Draft retrained head", 2026-12-20), then approved all five
choices of Section 10 as recommended. Each step still needs the user's release and a westc slot.

## 1. Question

F-R added a hand-set +2.0 to the association logit of every recalled record that is retracted and farther than
3.0 m from the mask. On the 72 P2-dev and P2-dev2 houses with an identity-continuity event (ruling 102-0) it kept
17 of 158 events against 10 (7 gained, 0 lost) at node F1 −0.0012 and IDF1 −0.0043 (LOG-350). The bonus does not
choose: of the 173 binds it made, 12 went to the mask's own object, 90 to another object, 21 to a record without
a majority and 50 to a structure mask.

F-RL asks whether a learned function of the public row can make that choice: **with the same bonus and scope as
F-R, applied only where a classifier trained on other houses judges the pair to be the same object, are the
gained events kept while the wrong binds fall?** A yes makes the far-retracted path a candidate learned component
of paper two; a no says the 14 association features do not carry the separation in closed loop, and the path
needs other evidence (Section 2, R3).

Evidence the question rests on (open loop, the 72 houses, exploratory, session notes): among far retracted
candidates the mask's own record is 25 of 315 sampled rows; a class-balanced logistic on the 14 features, fitted
on one house set and scored on the other, separates them at AUC 0.862 and keeps half of the own records for 28
look-alikes, against AUC 0.688 for the frozen logit over all far rows. 25 positives make this a hint, not a
measurement.

## 2. Alternatives considered

| | Mechanism | For | Against |
|---|---|---|---|
| **R2, gate (proposed)** | the frozen heads unchanged; a logistic gate on far retracted rows decides where F-R's +2.0 applies | the only change is selectivity, so F-RL against F-R on the same houses reads exactly that; trained from on-policy rows on CPU | a hand-set bonus remains; a gate cannot help a pair the frozen logit puts far below birth |
| R1, retrain the association head | the frozen recipe (ruling 99-1, two DAgger rounds) with a loss weight on fragments whose target is a far retracted record | one learned cost, no added part | every association decision changes, so node F1 and IDF1 move for reasons unrelated to the far path; needs the S3-03 training records of SAM 2.1 (on B1, off) or a new DAgger run; GPU-class budget |
| R3, deferred merge | a record born while a far retracted record is recalled is merged into it after k frames of agreeing views | multi-frame evidence instead of one frame; it is the identity revision paper two is about | identity continuity is scored at the first reappearance, which a later merge cannot change (hc10 and hc_end can); new MERGE code and its own checks |

R2 is the decisive test of the premise behind R1: if a gate on the same features cannot separate the rows, a
reweighted head on the same features cannot either. R3 is the route if R2 fails on the features.

## 3. Arm

`F-RL`: frozen memory `dea8c20`, arm `VSMT-lean`, memory seed 7, released SAM 2.1 masks, the F-R hook. For a row
whose record is retracted and farther than 3.0 m (F-R's scope, unchanged), the hook computes the gate
probability p(x) and adds +2.0 when p(x) ≥ τ, else nothing. Every other row is untouched. The hook wraps
`lean_runner._association_logits` in the job process as F-R does; frozen bytes are not changed.

Gate: logistic regression, class-balanced, L2 with C = 1.0, on 18 standardized public inputs: the 14
association features of the row and the 4 birth features of the mask (best cosine to any record, active records
within 1 m, pixel count, depth-valid ratio). The birth features are added because 50 of F-R's wrong binds were
structure masks, which differ from objects in size and depth support. No private field enters x.

Label of a row: positive when the record's strict-majority object (evaluator rule) equals the mask's dominant
object at 0.5 share (teacher rule); negative otherwise, including masks without a dominant object. Rows are
sealed before labels are read (candidate before teacher).

τ: the probability at which the cross-fitted gate keeps half of the positive rows of the training houses
(five folds by house, seed 20261205). Fixed before any F-RL run.

## 4. Data and read boundary

| Set | Rule | Houses | Use |
|---|---|---|---|
| gate training | ruling 104-1 training houses with a SAM 2.1 cache, without P2-dev and P2-dev2 (`p2_lg.house_lists()["train"]`) | 85 (88,041 frames) | on-policy replay of the frozen memory, far retracted rows and labels, gate fit and τ |
| development reading | the 72 F-R houses | 72 (101,571 frames) | F-RL against F-R and frozen |
| confirmation (step 5, released apart) | ruling 104-1 selection houses with a SAM 2.1 cache (`p2_lg.house_lists()["select"]`) | 47 (49,433 frames) | frozen and F-RL |

- The gate never sees a P2-dev, P2-dev2 or selection house. The 72 houses were read by the diagnosis and the F-R
  scope was set on them, so the development reading tests the gate, not the scope.
- The selection houses were read by L-G's pair-head check and by S3-03 checkpoint selection, never for
  association or identity continuity.
- Every path passes the D-225-P boundary. T1 `test/*`, T2 `s3-05-run/*` and the validation set are not read.

## 5. Steps

1. **Rows.** Replay the frozen memory (F-R's control arm, no bonus) on the 85 gate-training houses; per frame
   write the far retracted rows (18 inputs, frozen logit, birth logit, distance) and afterwards their labels.
2. **Gate.** Fit, cross-fit, τ; checks G1 to G3 (Section 6). Stop for a report if a check fails.
3. **Trial.** F-RL on the two F-R trial houses (`train-02969`, `train-03157`), with C1 to C7 of F-R.
4. **Development run.** F-RL on the other 70 houses; report against F-R and frozen.
5. **Confirmation** (only on its own release after step 4): control replay and F-RL on the 47 selection houses.

Each step starts only on the user's release and in a slot granted by the coordinating session.

## 6. Mechanism checks, fixed before any run

| Check | What | Limit |
|---|---|---|
| G1 `positives` | positive rows and distinct positive objects in step 1 | at least 100 rows of at least 20 objects; fewer stops before the gate is fit |
| G2 `separation` | cross-fitted AUC of the gate on the training houses | at least 0.80 |
| G3 `selectivity` | at τ, cross-fitted precision against the base rate of positives | at least three times the base rate |
| C1 to C7 | F-R's checks, F-RL in place of F-R (C5: at least one bind made by the bonus) | as registered for F-R |

## 7. Reading of step 4 (estimates decide; bounds reported)

Against frozen and F-R on the 72 houses, paired house bootstrap (10,000 draws, seed 20261205, one-sided 95 %):

- `selective`: kept events at least frozen + 4, wrong binds made by the bonus (another object plus structure)
  at most half of F-R's 140, and node F1 and IDF1 against frozen not below −0.005.
- `not selective`: kept events at least frozen + 4 and wrong binds above 70.
- `no gain`: kept events below frozen + 4.
- `gain with cost`: otherwise.

Reported, deciding nothing: F-RL − F-R on every metric of LOG-350, binds by class, events gained and lost
against F-R, the gate's precision on the 173 F-R bonus binds (how many of the 90 wrong ones it would have
refused).

What each outcome puts to the user: `selective`, the confirmation of step 5 and then the L-G base; `not
selective` or `no gain`, closing the gate and choosing between R3 and recording the far path as a limit;
`gain with cost`, the trade-off.

## 8. Cost

CPU only, westc, one thread per job, nice 19. Rates from F-R (0.15 job-hours per 1,000 frames).

| Step | Jobs | Frames | Job-hours | Wall at 24 workers |
|---|---|---|---|---|
| 1, rows | 85 | 88,041 | about 13 | about 40 min |
| 2, gate | 1 | | minutes | |
| 3, trial | 2 | 2,243 | 0.3 | 16 min |
| 4, run | 70 | 99,328 | about 15 | about 45 min |
| 5, confirmation | 94 | 98,866 | about 15 | about 45 min |

Disk: rows of the far retracted scope only (F-R raised 4,335 rows on 101,571 frames; expected well under
100 MiB), and a few MiB per run under a new root `/root/autodl-tmp/p2-sam2-frl`.

## 9. Limits

1. Bonus (+2.0), distance (3.0 m) and the retracted-only scope were read on the 72 houses; the development
   reading tests the gate under that scope.
2. Positives are few (Section 1). G1 states the floor below which the gate is not fit.
3. At P2-dev and P2-dev2's rate (158 events on 117 houses, 45 of them without one) the confirmation set holds
   about 63 events; F-R's rate (+7 of 158) would give about +3 there, so step 5 can show the direction, not a
   small effect.
4. One memory seed, one arm, SAM 2.1, the frozen base. The L-G recipe is the base paper two carries; F-RL on it
   is a later registration.
5. The gate cannot help events without an own record (49), whose old record the recall misses (58), or whose
   old record is not retracted (68).

## 10. Choices for the user

1. **Mechanism: R2, the gate** (recommended). R1 or R3 instead would need a new draft.
2. **Base: the frozen memory on the released masks** (recommended; the same states as F-R, so F-RL − F-R reads
   only selectivity). Alternative: the L-G recipe now, which needs L-G caches on the 85 training, the P2-dev and
   the 47 selection houses (about 30 GiB, about 40 CPU-hours more) and loses the paired comparison with F-R.
3. **Gate form and inputs:** logistic, 18 inputs, τ at half the positive rows (recommended). Alternative: the 14
   association features only (no structure-mask cue).
4. **Check limits G1 to G3 and the reading of Section 7** as written.
5. **Confirmation on the 47 selection houses released separately after step 4** (recommended). Alternative:
   development reading only.
