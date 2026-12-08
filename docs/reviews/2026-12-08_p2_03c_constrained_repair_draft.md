# P2-03c after B1: constrained repair (registration draft, 2026-12-08)

Status: ruled. The user approved items Q1 to Q8 as recommended on 2026-12-08 (「全按推荐批准」). The binding text
is `docs/DECISIONS.md`, "Ruling on 2026-12-08: P2-03c, constrained repair after B1"; where the two differ, that
entry holds. This file stays as the draft the ruling was made on: its evidence section, hypotheses and option
table are not repeated there. Nothing is run before the user's code review (D-059).

Name. The discussion called the design "B2". D-225-P3 already defines a branch B2 of P2-03b (check K fails), so
this draft uses P2-03c and the name constrained repair (CR). It is a separately registered design and has its own
development split, checks, gate and cap. It is not a second revision round of B1.

Read for this draft: `AGENTS.md`; `docs/PLAN.md` Section 10 pointer; DECISIONS D-225, D-225-P, D-225-P3, P2-03b-P,
amendment R1, the primary-front-end ruling, the ruling on co-visible duplicate records, P2-04-P Sections 1, 4, 7 and
its amendment R3; EXECUTE LOG-326, LOG-328, LOG-329, LOG-333, LOG-335;
`src/identity_revision/p2_03b_{candidates,arms,revision,teacher}.py`, `p2_02_oracle.py`,
`src/vsmt/lean_memory.py::_apply_dedup`. Nothing under T1 `test/*` or T2 `s3-05-run/*` was read.

Abbreviations: B1, learned SPLIT and MERGE heads on public candidates at the repair tick (every 10 frames, after
the shared deduplication); T-B1, the teacher deciding B1's candidates (public ceiling); OG, the oracle gated by
public symptoms; O, the full oracle; C-B1, the ceiling gate (T-B1 minus frozen IDF1 at least +0.05 on instance and
+0.088 on SAM 2.1, one-sided 95 % house-bootstrap lower bound above 0); IDF1, identity F1; B³, the B-cubed clustering
metric; CR, constrained repair; T-CR and C-CR, its ceiling and gate.

## 1. Evidence

### 1.1 Registered (LOG-335, P2-dev, seed 7, `archived`)

| Reading | instance (60 houses) | SAM 2.1 (58 houses) |
|---|---|---|
| T-B1 − frozen, IDF1 (lower bound); line | +0.047 (+0.040); +0.050 | +0.062 (+0.052); +0.088 |
| OG − frozen, IDF1 | +0.098 | +0.178 |
| T-B1 − OG, IDF1 | −0.051 | −0.116 |
| Share of the T-B1-to-OG gap the line still needs | 0.003 / 0.051 = 0.06 | 0.026 / 0.116 = 0.22 |
| Class (2) partition miss, record-ticks; median best share | 42,674; 0.77 | 114,026; 0.83 |
| MERGE record-ticks needed and offered | 30,958 and 157 | 190,175 and 846 |
| Splits per lineage, maximum | 265 | 82 |
| T-B1 − frozen, identity continuity (lower bound) | −0.034 (−0.086) | −0.005 (−0.059) |

Other registered readings used below: fold oracle minus frozen on SAM 2.1, IDF1 +0.035 (lower bound +0.020;
LOG-333); same-frame pieces of one object are nested in 65 % of the object groups, touching in 19 %, overlapping in
8 % and apart in 8 %, and 98,116 of the 227,476 object fragments lie in such a group (P2-dev export of LOG-329); of
10,214 co-visible duplicate record pairs, the shared deduplication folds 42 % together and 1,333 are alive at the
end, 1,078 of them at cosine at least 0.6 (LOG-329); the mask relation `apart` holds for 39 % of same-instance and
57 % of different-instance same-frame pairs inside one record (LOG-328).

### 1.2 Exploratory (not registered, not reviewed)

A read-only replay of the `T_B1-b-archived` and `OG-b-archived` jobs of the revision round on an identity ledger
(scripts in the session scratchpad; westc, niced; P2-dev seed 7). It reproduces the registered differences (T-B1 −
frozen +0.0466 and +0.0620; OG − frozen +0.0975 and +0.1778). Everything in this subsection is a hypothesis on one
seed and one trajectory, read on houses that B1 has already been read on three times. Fragment counts are not IDF1
shares. Class anatomy covers the 58 and 57 episodes whose candidate files fit the memory cap.

1. **The T-B1-to-OG gap is conflation.** In-scope fragments at the episode end that lie in a record whose strict
   majority is another instance (misplaced), and fragments of an instance outside its largest record (fragmented):

   | | instance | SAM 2.1 |
   |---|---|---|
   | frozen: misplaced, fragmented | 15.1 %, 0.6 % | 28.7 %, 5.9 % |
   | T-B1 | 6.9 %, 0.7 % | 16.1 %, 6.4 % |
   | OG | 0.5 %, 0.5 % | 0.4 %, 6.4 % |

   The MERGE coverage of LOG-335 is therefore outside this gap. It belongs to the distance from OG to O, which on
   instance is 0.7 % of the fragments.
2. **The repeated splits are a split and refold cycle.** The shared deduplication folds the two successors of a
   SPLIT at its next tick, because they still pass its three tests, and the repair splits them again. Instance:
   6,994 of T-B1's 10,340 folds join successors of one lineage (6,798 within 10 ticks of the split); 4,522 of its
   8,539 splits repeat a split that a fold had undone. OG is in the same cycle (6,785 of 8,214 splits) and loses
   nothing, because it finds the truth partition every time. The lineage with 265 splits is one adjacent plate and
   bowl. SAM 2.1: 1,561 of 23,471 folds for T-B1 and 14,865 of 37,077 for OG. New successor identifiers every 10
   frames are a candidate cause, not checked, of the identity-continuity reading in Section 1.1.
3. **Where T-B1's misplaced fragments come from** (episode end; instance, SAM 2.1): left on the wrong side of a
   partial split 45 %, 30 %; arrived when the deduplication folded another record in 25 %, 44 %; wrong at BIND or
   REACTIVATE 10 %, 8 %; successors folded back 8 %, 7 %; a wrong B1 MERGE 4 %, 3 %; other 9 %, 8 %. 15 % of
   T-B1's splits on instance and 37 % on SAM 2.1 are complete (class (4) of LOG-335); 53 % and 49 % of the split
   records hold three or more instances, and every proposal is a bipartition.
4. **Class (2).** Instance: in 56 % of the record-ticks the second instance is another part of the same simulator
   object (`Type|a|b___k`), in 25 % another object of the same type, in 19 % another type; its fragments
   interleave with the majority's in more than four runs in 41 %; a cut into "before" and "after" at any position
   is positive in 41 %. In 75 % the proposed part that holds the second instance holds more of the majority. SAM
   2.1: other type 58 %, same type 30 %, same object 11 %; in 62 % of the record-ticks the record has received a
   fold since its last split.
5. **Scope.** With `___k` parts relabelled to their base object, the misplaced fragments at the episode end fall
   from 39,445 to 20,997 (frozen) and from 18,160 to 6,638 (T-B1) on instance, and from 65,199 to 61,361 and from
   36,716 to 33,171 on SAM 2.1. On instance 47 % of the frozen conflation and 63 % of what T-B1 leaves is between
   parts of one object; on SAM 2.1 6 % and 10 %. The relabelled IDF1 is not a usable score, because parts kept
   apart then count as fragmentation.
6. **Open-loop reach of a partition along deduplication folds** (the record's evidence grouped by the record that
   held it before the folds; teacher rule unchanged): positive in 63 % (instance) and 44 % (SAM 2.1) of the class
   (2) record-ticks with two or more groups. Over classes (0) and (2) it places 0.25 (instance) and 0.23 (SAM 2.1)
   of the misplaced fragment-ticks.

### 1.3 What follows

- T-B1 executes every positive candidate. The remaining gap is set by which partitions the generator can propose and
  by the deduplication undoing executed splits. A different head does not reach either.
- By item D4 of the ruling of 2026-12-07, a residual in classes (0), (2) and (5) argues for a new proposer by a
  protocol supplement, and repeated splits of one lineage are a base-memory question. Finding 2 puts the repeated
  splits in the interaction of the repair with the shared deduplication. Section 9 item Q2 asks the user to rule on
  that reading.

## 2. Hypotheses and what would refute them

| ID | Hypothesis | Intervention | Refuted if |
|---|---|---|---|
| H-P | A SPLIT that the deduplication cannot undo raises the ceiling or identity continuity | Cannot-link (Section 3.1) | In M2, T-P − T-B1 has a lower bound at or below 0 on both IDF1 and identity continuity |
| H-F | Conflation that entered by a fold separates along that fold | Fold-line candidates (3.2) | M1: reach below the line of Section 4; M2: the "folded in" share of the misplaced fragments does not fall |
| H-G | Look-alike objects that interleave in a record separate by fragment position | Position partitions for s1 and s2 (3.3) | M1: the position partitions add less than 0.05 reach on both front ends |
| H-CF | Same-frame pieces of one object can be proposed from public mask relations without proposing mostly different objects | Co-visible fold candidates (3.4) | M1: recall or precision below the lines of Section 4 |

Competing explanations kept in view: fragment centroids of partial views may be too noisy for H-G; the records
that folds joined may themselves be mixed, so a fold line separates little (H-F); LOG-328 shows the mask relation
separates same-instance from different-instance pairs only weakly (H-CF); LOG-333 has the composite below the fold,
which the account "a record takes one fragment per frame, so pieces re-fragment" does not predict.

## 3. Design

Base: the B1 candidates, teacher, successor initialisation (b) and the `archived` executor with the second MERGE
pass, as amendment R1. No symptom constant, teacher rule or threshold changes. No head is trained under this
registration.

### 3.1 P: cannot-link

- An executed SPLIT writes a cannot-link between the parts it separates. The repair layer keeps the links as
  unordered pairs of live records. A record that the deduplication or a MERGE folds passes its links to the
  survivor; the successors of a later SPLIT inherit the links of the record they came from. An executed MERGE of two
  linked records removes that link.
- Gate variant `veto`: the shared deduplication skips a pair that carries a link. Implemented in the P2 job as a
  filter on the pair list of `lean_memory._dedup_pair_candidates` (present at `dea8c20`), installed at run time as
  `p2_02_observer.install_instance_capture` installs its wrapper; no file of the frozen worktree changes. Unlike
  that wrapper, the filter changes the frozen function's result when a link exists. With no link it returns the
  frozen list, so the integrity check "the arm with every candidate refused reproduces the frozen job" still
  holds.
- Alternative `undo` (Section 9 item Q2): the deduplication is untouched; at the repair tick a fold of two linked
  records is split again along the fold, deterministically and without a label. It keeps the deduplication's
  behaviour unchanged, repeats the edit every 10 frames, changes the successor identifiers each time and lets a
  refold take a record out of that tick's other folds.
- Cost to state in the paper: under `veto` the deduplication no longer treats all records alike in an arm that
  splits. Arms without a SPLIT are unaffected. A wrong SPLIT of a learned head no longer heals at the next
  deduplication tick; only a decided MERGE removes it. A teacher ceiling does not show this cost.

### 3.2 F: fold-line candidates

- The repair layer keeps, per record, the folds it received: for each entry the evidence keys that the folded record
  brought. Entries move with their keys at a SPLIT; an entry that covers a whole record or none of it is dropped.
- At every repair tick, each entry is one SPLIT candidate with symptom `s4`: the entry's keys against the rest of
  the record. It needs no s1 to s3 symptom, so it also reaches class (0). The teacher rule for SPLIT applies
  unchanged. One SPLIT per record and tick, as now.
- A k-way partition into all groups at once is measured in M1 beside it and is not used: each executed `s4` then
  states one public fact, which is what the link of Section 3.1 records.

### 3.3 G: position partitions (enter only by the rule of Section 4)

For a record on which s1 or s2 fires, a second partition by 2-means on the fragments' 3D centroids
(`FragmentStore.centroid_m`), seeded as the registered partition of that symptom (s1: the counting same-frame pair;
s2: the two fragments around the largest jump). No new symptom and no new constant. s1 keeps the front end's mode
(SAM 2.1: `off`).

### 3.4 CF: co-visible fold candidates, SAM 2.1 only (enter only by the rule of Section 4)

- Candidate: two records that are not closed and each hold a fragment of one frame since the previous repair tick,
  the two masks being nested, overlapping or touching (`pair_relation`). No cosine condition: LOG-329 has 10.6 % of
  the surviving pairs at cosine 0.6 or more. M1 reads the three relations separately and with the cosine condition.
- Teacher: the MERGE rule (same in-scope strict majority). Decision per tick; a folded pair is not remembered, so
  pieces that the next frames split off again are new candidates.
- Execution: accepted MERGE-type pairs of the tick are joined by score in descending order into connected
  components; a pair that would put two linked records into one component is skipped. This replaces "one to one"
  for the CR arms only.
- **Open; the user rules (Section 9 item Q4).** Where this class belongs is not settled by this draft. It is
  option (b) of the ruling on co-visible duplicate records, which the user set aside for P2-04 on 2026-12-07.
  P2-04-0 then found the composite below the fold (LOG-333), so Stage B is not proposed, and P2-04-P Section 7
  item 3 assigns the fold to "P2-03b's MERGE", whose symptom `never_together` excludes these pairs. As the
  protocols stand, the fold bound (+0.035 IDF1, +0.045 node F1 on SAM 2.1, P2-dev) has no owner in either paper.
  The options are: a fold candidate in P2-03c, decided at the repair tick with the fold oracle as its bound (this
  subsection; Q4 also asks whether it is committed now or built only after M1); an amendment of P2-04-P that
  reopens R3-a as a fold step in the third paper; or no owner, with the fold bound reported as a limit.

### 3.5 Not in the design

Wrong BIND and REACTIVATE decisions (about a tenth of T-B1's misplaced fragments and most of OG's) are association
errors of the base memory. Parts of one object are scored by the registered instance truth; a base-object reading
is reported as a stratum (Section 5) and changes no gate. Floor and other structural pieces stay with P2-04 R1.

## 4. P2-03c-1: mechanism check M1 on P2-dev (open loop)

- **Purpose.** Decide which candidate families enter the gate design and whether a front end proceeds, before any
  closed-loop run of CR. P2-dev is used as a design set; no reading on it is confirmatory.
- **Run.** A replay of the `T_B1-b-archived` jobs (seed 7, both front ends) with a reading attached to the observer
  that generates the F, G and CF rows at every repair tick, seals them, labels them and executes none. The replay
  must reproduce each job's receipt. About one ceiling set per front end (estimate 30 to 50 CPU-h each, from the
  revision round).
- **Quantities.**
  - `a`, conflation reach: over the record-ticks of classes (0), (1c) and (2), the misplaced in-scope
    fragment-ticks that the best teacher-positive row of the included families would place, over all misplaced
    in-scope fragment-ticks of those classes. Reported per family and for unions.
  - `b`, CF recall (SAM 2.1): over the co-visible duplicate `carrier` object pairs of `p2_02f_covisible` alive at a
    repair tick, the share with a CF row at that tick. CF precision: the share of CF rows whose records have the
    same in-scope strict majority.
- **Inclusion.** F is included. G is included on a front end if it raises `a` by at least 0.05 over F alone. CF is
  read under its own line below.
- **Proceed rule, per front end.** `0.57 × a × g ≥ s`, with `g` the registered T-B1-to-OG gap (0.051; 0.116) and `s`
  the registered shortfall (0.003; 0.026): `a ≥ 0.10` on instance and `a ≥ 0.39` on SAM 2.1. The factor 0.57 is the
  lower of the two ratios of realised to estimated reach in the one earlier case (amendment R1: estimated 0.47,
  realised 0.36 on instance and 0.27 on SAM 2.1). A front end below its line does not run M2 and is reported with
  this reading.
- **CF line.** `0.57 × b × 0.035 ≥ 0.0175`, i.e. `b ≥ 0.88`, and precision at least 0.5. Below either, CF is not
  built.
- **Exploratory values already seen** (Section 1.2 item 6; k-way partition, not the registered quantity): `a` 0.25
  on instance and 0.23 on SAM 2.1 for F alone. On these values instance proceeds and SAM 2.1 proceeds only if G
  adds about 0.17.

## 5. P2-03c-2: ceiling gate C-CR on a fresh split

- **Split P2-dev2.** The next 60 succeeded episodes of the frozen S3-01 train list in manifest order after the
  P2-dev subset (train-block positions from 171 on), one per house, chosen by order only; SAM 2.1 uses those with a
  usable cache. Fixed by the ruling, before any file of these episodes is opened by a P2 reader. Like P2-dev, these
  are training houses of a later head (the selection houses are the S3 train episodes from 241 on, P2-03a-P item
  2); a teacher ceiling trains nothing.
- **Arms (seed 7, both front ends that proceed).** frozen; T-B1 under `archived` (reference: does LOG-335 hold on
  unread houses); T-P (B1 candidates with the cannot-link); T-CR (P, F, and G if included); OG under the archived
  rule. On SAM 2.1, if CF is built: T-CR+CF.
- **Gate C-CR.** T-CR − frozen IDF1 at least +0.05 on instance and +0.088 on SAM 2.1, one-sided 95 % house-bootstrap
  lower bound above 0 (10,000 draws, seed 20261205). The lines of C-B1, unmoved. The primary-front-end mapping of
  the ruling of 2026-12-08 applies with C-CR in place of C-B1.
- **CF check, SAM 2.1.** (T-CR+CF) − T-CR IDF1 at least +0.0175 (half of the fold bound of LOG-333) with lower bound
  above 0, and node F1 and B³ precision each with lower bound above −0.02. CF does not count towards C-CR
  (Section 9 item Q5).
- **Reported, not gating.** T-P − T-B1 and T-CR − T-P; node F1, B³ precision and recall, identity continuity,
  retrieval success, false retract rate; splits per lineage and edits per house; the cause table of Section 1.2
  item 3 recomputed by reviewed code; misplaced fragments by the stratum same object, same type, other type; rows
  and positives per candidate type; T-CR − OG.
- **Cap.** P2-dev2 is read once. A front end that fails C-CR is a negative result of CR beside B1's, and no further
  ceiling design for learned SPLIT and MERGE is run on the frozen memory in the second paper without a new
  decision that names the houses it reads.
- **After a pass (not registered here).** Head features for the new rows, harvests, training and the validation
  rule (the form of R-B1, with guards for a persistent wrong SPLIT and a wrong fold) come as a P2-S3 supplement.

## 6. Data and compute (estimates; trials replace them)

- P2-dev2 inputs per front end as P2-dev's: T3 train raw, front-end cache and geometry of the 60 episodes (the
  P2-dev figures were 16.7 GiB raw, 14.6 GiB instance cache, about 14 GiB SAM 2.1 cache). Which of them already lie
  on westc is not known; a file-presence inventory precedes the split ruling's implementation and reads no content.
- Frozen replays about 11 CPU-h (instance) and 20 (SAM 2.1). Ceilings: three sets per front end at 30 to 50 CPU-h
  each; OG about 9 and 20 to 25. M1 about 60 to 100 CPU-h. In all about 300 to 450 CPU-h on westc, CPU only.

## 7. Integrity and limits

- The design rests on an unregistered, unreviewed anatomy of P2-dev seed 7. M1 recomputes what it uses with reviewed
  code, and the gate is read on houses no P2 reader has opened.
- The lines 0.10, 0.39, 0.88 and the factor 0.57 are proposed here and fixed by the ruling before M1 runs. They
  come from one earlier case and from fragment proxies; they are stop rules, not predictions.
- The fold bound +0.035 was measured on the frozen memory, not on a memory that CR has repaired.
- C-CR keeps a line derived from OG while F also acts outside OG's symptom gate (class (0)). T-CR − OG is reported
  so the reader sees it.
- B1's registered and revised ceilings stay in the paper unchanged, with LOG-335 as the reason for CR.
- One seed; a teacher ceiling; no claim about a learned head.

## 8. Code (planned; new files only; reviewed before any run, D-059)

`src/identity_revision/p2_03c_constraints.py` (links, fold entries, the deduplication filter),
`p2_03c_candidates.py` (`s4`, position partitions, CF rows; the registered generator is called unchanged),
`p2_03c_arms.py` (observer for T-P and T-CR on `RevisedArmObserver`, component execution), `p2_03c_reading.py` (M1),
`ops/p2/p2_03c.py` (`m1`, `ceilings`, `og`, `gate`), `configs/p2/p2_03c_protocol.json`, tests. `src/vsmt`,
`ops/vsmt`, `configs/vsmt` and the P2-03b files stay unchanged.

## 9. Decisions for the user

| Item | Recommended | Other options | Effect |
|---|---|---|---|
| Q1 track | Register P2-03c as drafted, M1 first | Stop at B1's negative result; a learned affinity proposer (option S2 or G of the analysis of 2026-12-07) without M1; a base-memory track | Recommended: one code review, M1 at 60 to 100 CPU-h, M2 only for a front end that passes M1. Stopping leaves the second paper with oracle bounds, a negative learned result and P2-04 |
| Q2 persistence | `veto` (the deduplication skips linked pairs, by a filter in the P2 job) | `undo` (re-split at the repair tick; deduplication untouched); no persistence | `veto` changes what the shared deduplication does in an arm that splits, and needs the reading that item D4's "base-memory question" is answered inside the repair layer. `undo` keeps D-225's premise in the strict sense and keeps the identifier churn |
| Q3 M1 lines | `a ≥ 0.10` (instance), `a ≥ 0.39` (SAM 2.1), G at +0.05, factor 0.57 | No stop rule (every front end runs M2); another factor | A stricter factor stops SAM 2.1 earlier; none spends about 130 to 200 CPU-h per front end when M1 is low |
| Q4 co-visible pieces (open) | In P2-03c, as a fold candidate measured in M1 and built only above `b ≥ 0.88` and precision 0.5; P2-04-P Section 7 item 3 amended to say that P2-03b's MERGE does not reach these pairs | (a') In P2-03c, committed as a component now, without the M1 line; (b) amend P2-04-P and reopen R3-a as a fold step in the third paper; (c) no owner, the fold bound reported as a limit | (a') builds an unmeasured candidate rule. (b) keeps the second paper off the fragmentation side and needs a P2-04-P amendment and review. (c) gives up a measured +0.035 IDF1 on SAM 2.1 |
| Q5 what CF counts for | Its own check at half of its own bound; not counted in C-CR | Counted in C-CR at the unmoved +0.088; C-CR raised to half of the summed bounds (+0.106) | Counting it at +0.088 widens the method without raising the bar that was "half the bound of what the method addresses" |
| Q6 split | P2-dev2 as defined; P2-dev for M1 only | Gate on P2-dev again | A fourth gate reading of P2-dev seed 7 is not independent of this design |
| Q7 reference arms | T-B1 and T-P on P2-dev2 | T-CR and OG only | About 60 to 100 CPU-h per front end; without them the gain cannot be split into "fresh houses", persistence and candidates |
| Q8 M1 code | A reviewed `ops/p2` entry | An exploratory script (the precedent of the R-a reading) | M1 decides whether M2 runs, so its numbers should come from reviewed code |
