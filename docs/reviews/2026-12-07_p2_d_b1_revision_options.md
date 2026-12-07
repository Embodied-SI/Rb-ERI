# P2-03b after D-B1: revision options for B1 (option analysis, 2026-12-07)

Status: proposal. Nothing here is approved, implemented or run. It is an input to the ruling that follows D-B1
(DECISIONS, "Ruling on 2026-12-07: C-B1 fails on instance", item 5). It changes no protocol, threshold or result.

Sections 5 and 6 are provisional (the user's instruction of 2026-12-07, relayed by the session that drives the
P2-S2 chain): the B1 revision is decided together with the SAM 2.1 reading. The recommendation and the approval
sentence are final only after the SAM 2.1 C-B1 gate (T-B1 − frozen on P2-dev against +0.088) and the SAM 2.1 D-B1
class reading have been added to Sections 1 and 4. Sections 1 to 4 were written before either reading was seen.

Read for this analysis: `AGENTS.md`; `docs/PLAN.md` Section 10; `docs/DECISIONS.md` D-021, D-225, P2-03b-P and the
rulings of 2026-12-07; `EXECUTE.md` LOG-330 and LOG-331; `results/p2_03b_d_b1_instance_55ba8ec.json`; the code of
`src/identity_revision/p2_03b_{candidates,arms,d_b1}.py`, `p2_02_{oracle,errors}.py` and
`src/vsmt/lean_assignment.py::recall_for_fragment`. No server job was started. Nothing under T1 `test/*` or T2
`s3-05-run/*` was read. No SAM 2.1 B1 reading (the C-B1 gate of +0.088 or the D-B1 `read --front-end sam2`) was
seen when this was written.

Abbreviations: B1, the branch of P2-03b in which learned heads decide public SPLIT and MERGE candidates; OG, the
oracle repair gated by public symptoms; T-B1, the teacher deciding B1's public candidates (the public ceiling);
C-B1, the ceiling check T-B1 − frozen IDF1 ≥ +0.05 on P2-dev (instance) and ≥ +0.088 (SAM 2.1); R-B1, the
validation gate; IDF1, identity F1; MLP, multilayer perceptron; GRU and LSTM, gated recurrent unit and long
short-term memory; MOT, multi-object tracking; VOS, video object segmentation.

## 1. What D-B1 shows, read against the code

### 1.1 Numbers (P2-dev, instance, seed 7, 60 houses; LOG-330)

| Reading | Value |
|---|---|
| OG − frozen, IDF1 | +0.098 (lower bound +0.087) |
| T-B1 − frozen, IDF1 | +0.018 (lower bound +0.014) |
| Share of the gap T-B1 must recover to reach +0.05 | (0.050 − 0.018) / (0.098 − 0.018) = 0.40 |
| Splits and merges executed, OG | 8,471 and 1,222 (95 % of the merges involve a split successor) |
| Splits and merges executed, T-B1 | 630 and 125 (36 %) |

Misplaced in-scope fragments of conflated records on T-B1's own trajectory (computed from the export):

| Class | At the episode end | Share | Fragment-ticks | Share | Records at the end | Fragments per record |
|---|---|---|---|---|---|---|
| (1b) split-closed record, revived | 20,838 | 65.0 % | 1,316,297 | 56.9 % | 246 | 85 |
| (1a) excluded for a shared key | 9,156 | 28.6 % | 781,925 | 33.8 % | 284 | 32 |
| (0) no public symptom | 1,295 | 4.0 % | 135,791 | 5.9 % | 260 | 5 |
| (2) partition miss | 773 | 2.4 % | 69,424 | 3.0 % | 109 | 7 |

Class 1b is present in 52 of 60 houses; the ten largest houses hold 45 % of it. 296 of the 630 records closed by a
T-B1 SPLIT (47 %) were revived and became conflated again. These are counts of conflation on one trajectory. They
are not IDF1 shares: IDF1 also falls with fragmentation, and LOG-330 does not attribute IDF1 per class.

### 1.2 Mechanism (from the code, not from a new run)

1. **A split-closed record stays a full recall candidate.** `p2_03b_arms.execute` closes the record, reopens it as
   `retracted` and keeps it in `memory["entities"]` with its evidence, descriptor mean, centroid and box (D-021
   rule 1 as implemented by D-225-P item 6). `recall_for_fragment` is state-independent and its global channel has
   no distance limit, so the closed record competes for every later fragment with a descriptor mean that still
   mixes the instances the SPLIT separated. The frozen runner can REACTIVATE it and BIND to it. In Rb-ERI
   `retracted` is a revivable state by design; D-021 meant a closed version. The two were mapped onto each other.
2. **B1 never looks at a revived record again; OG does.** `generate(closed=...)` drops every split-closed ID from
   SPLIT and from MERGE candidates. OG loops over `ledger.conflated`, in which a revived record is a new lineage
   with its post-revival evidence, so OG splits it again and merges it when it is pure. This is the main reason for
   8,471 OG splits against 630. Class 1b is this difference.
3. **Every successor shares keys with its closed record.** `shared_ids` counts holders of an evidence key over all
   entities of the memory, the closed record included. A successor therefore never gets another SPLIT candidate.
   A partial split stays partial (291 of 630 executed splits are partial, median 0.52 of the placed keys retained)
   and a complete successor that later absorbs a wrong fragment cannot be repaired. OG has no such exclusion.
   Class 1a is this difference. Split-closed records are the only source of shared keys visible in the code,
   because MERGE sources leave the entity list.
4. **MERGE.** The pair symptoms are OG's. The needed count of D-B1 (26,278 record-ticks, 127 offered) uses the
   lineage definition of the full oracle, which is wider than OG's symptom gate, and D-B1 does not record which
   condition failed (cosine below 0.6, a shared frame, distance above 1.0 m without the `reborn` case). Two causes
   are visible in the code: revived closed records are excluded from MERGE (item 2), and successors wait one repair
   period (10 frames) because `select` skips records split in the tick. A third is a hypothesis: T-B1 has 1,260
   successors against OG's 19,000, so most of the missing merges are downstream of the missing splits (D-B1's
   cascade count: 2,032 record-instance pairs wait behind an unsplit conflated record).

### 1.3 The bound that follows

T-B1 executes every positive the teacher labels (class 3 is empty). T-B1 is therefore the ceiling of any decision
rule on the present candidates and executor. Replacing the two MLP heads by a recurrent or attention model changes
neither the candidate rows nor the executor, so its ceiling is +0.018. Classes 1a and 1b (93.6 % of the conflation
left at the episode end) are bookkeeping of the executor and of candidate eligibility. No learned decider reaches
them. Section 3 states where learned state propagation can act instead.

## 2. Group E: execution and candidate revisions

No option changes a symptom constant, a teacher rule or a threshold. Share figures are the reach of an option on
T-B1's trajectory. The realised gain is lower and unknown, because the trajectory changes after the first edit.

| ID | Change | Class reached | Reach (end-of-episode share) | What limits the realised gain |
|---|---|---|---|---|
| E1 | A split-closed record becomes terminal: it leaves the runner's live entity list and is kept, with versions and evidence, in a P2 archive (as MERGE sources already leave the list) | 1b, and 1a as a consequence | 65.0 % + 28.6 % | Fragments the closed record would have absorbed go to the right successor (gain), to a new BIRTH (a duplicate that MERGE must find) or to another wrong record. No reading separates the three. OG keeps closed records, so OG is not a bound for E1 |
| E2 | The closed record stays revivable, as in OG; once revived it re-enters SPLIT and MERGE candidates with its post-revival evidence only | 1b | 65.0 % | Each re-split needs a symptom and a positive public partition on little evidence. Of the 1,219 records first gated in a reachable class, 35 % were split at once and 52 % ever (630); 52 % showed no symptom when first gated. The head must repeat the decision at every revival |
| E3 | Key sharing counts ownership only: evidence retained by a split-closed record is provenance and does not exclude its successors | 1a | 28.6 % | Same symptom and partition rates as E2. Needed with E2; implied by E1 |
| E4a | Revived closed records are MERGE candidates | MERGE side | not measured | Part of E2. Not needed with E1 |
| E4b | Second pass in the tick: after the accepted SPLITs are executed, MERGE candidates are generated again on the edited memory, sealed, then labelled and decided, so a successor can merge in the tick of its SPLIT | MERGE side, cascade | not measured (2,032 record-instances in the cascade) | Pair symptoms unchanged; a successor of a partial split may fail the cosine or the shared-frame condition |
| E5 | Partitions with more than two parts, or recursion inside the tick | 5 (partial splits) | 291 of 630 splits | With E1 or E3 a successor is split again at the next repair tick, so recursion over ticks already exists. Not proposed for the first round |
| E6 | Move the evidence to the successors and leave the closed record without evidence | 1a only | 28.6 % | Does not stop the revival: the closed record keeps its descriptor mean and geometry. Changes `IdentityLedger.check_against`. Dominated by E1 or E3 |

Classes 0 and 2 (6.4 % at the episode end) are outside group E. Class 0 is also outside OG.

**Rough size.** C-B1 needs 40 % of the OG gap. Classes 1a and 1b hold 93.6 % of the remaining conflation, and about
half of the reachable records are ever split by the present symptoms and partitions. The product is near the line.
This is an order of magnitude from a fragment proxy on one seed, and it justifies a rerun of the ceiling. It does
not predict the result.

**E1 against E2 + E3.** E2 + E3 + E4a reproduces OG's bookkeeping, so the registered R-B1 target (half of OG −
frozen) stays measured under the same executor rule. Its cost is that the mixed descriptor stays in recall and
absorbs fragments between repair ticks, which must be repaired again each time. E1 removes the absorber and makes
1a impossible, with one edit per conflated record instead of repeated ones. Its cost is a registered reading of
D-021 rule 1 (the record is archived with its versions and evidence, not deleted, and not offered to the runner)
and an OG bound that was measured under another rule. P2-03b-P item 8 gives the precedent: under successor
initialisation (b) OG is re-measured with (b).

**Implementation notes (planned).** New code only in the P2-03b files, reviewed before any run (D-059).
`p2_02_errors.IdentityLedger.check_against` expects split-closed entities in the memory; E1 needs a wrapper in new
files so that the P2-02 bytes stay unchanged. The integrity check "the rule arm with every candidate refused
reproduces the frozen job" still holds, because no edit is executed. The second pass of E4b seals its rows before
its labels are read; the candidates of the second pass depend on the first-pass decisions, as the candidates of
every later tick already do in closed loop. In the learned arm those decisions use public inputs only.

**Rules that apply.** A registered revision is enough: the C-B1 ruling names "a registered revision of the B1
candidates or teacher (a protocol amendment, then the ceilings and C-B1 again on P2-dev, thresholds unchanged)".
The amendment touches P2-03b-P items 5 (eligibility, second pass), 7 (order in the tick), 8 and 10 (executor) and
the D-021 reading of D-225-P item 6 for the B1 executor. No new protocol is needed.

## 3. Group S: learned temporal state propagation

| ID | Mechanism | What it replaces | Information-safety contract | Data and compute | Claims | D-B1 classes reached |
|---|---|---|---|---|---|---|
| S1 | Attention or a GRU over a record's evidence history as the encoder of the SPLIT and MERGE heads (Set Transformer style) | The hand-made feature vector of the two MLP heads (P2-03b-P item 7). Front end, cost heads, Hungarian assignment, executor and candidates stay | Kept: same sealed rows, same teacher | r0 harvest rows. P2-dev has 679 SPLIT and 127 MERGE positives in 60 houses, so about 2,300 and 430 in the 205 training houses: small for a sequence model. CPU hours | Method detail only | None. Ceiling is T-B1. It can only reduce amortization error (B1 against T-B1), which is not measured yet |
| S2 | Learned partition proposer: pairwise same-identity affinity between a record's evidence items (attention over descriptor, centroid, tick), then a deterministic clustering | The symptom gate and the 2-means partitions of item 5 | Kept in letter: trained on private labels, public inputs at run time, partition sealed before the label is read. It makes candidate generation learned, which D-225 step 3 ("candidates from entity histories by rule") does not cover | Dense supervision (every evidence pair of every record). One more harvest with per-fragment features (about 115 CPU-h on instance, P2-03b-P item 14) and CPU training | Method and claim change: "learned partition", and OG stops being the natural target because class 0 lies outside OG; the bound becomes O | 0, 2 and 5: 6.4 % at the episode end today, larger once E unlocks successors |
| S3 | Learned record state in association: a per-record GRU or LSTM in place of the running descriptor mean, or attention over a per-record gallery as a cost feature (DeepSORT gallery; MeMOT, MeMOTR) | The record's descriptor blend and the inputs of the three cost heads. The heads are retrained and recall changes | Can be kept (public inputs, teacher labels on sealed recall) | The scale of S3-03 (cost heads, 5 seeds, both front ends) plus new bounds, because every P2-02 bound is measured on the frozen memory | A new base memory. It leaves "on the frozen released memory" (D-225) and reopens the first paper's method | None directly. It aims at preventing conflation. LOG-331: record-mean cosine separates wrong absent-owner decisions at AUC 0.71 overall, best view 0.61 |
| S4 | Track queries (TrackFormer, MOTR, MOTRv2) | The identity role of the front end, the cost heads, the Hungarian step and the lifecycle atoms. A track is one embedding carried through a Transformer decoder | Not expressible: there is no evidence list to partition, no candidate set to seal and no versioned record to audit | End-to-end video training with identity labels on GPUs for days. MOTRv2 attributes the weakness of MOTR and TrackFormer to the conflict between detection and association and adds a pretrained detector | A different paper | None |
| S5 | Memory banks of VOS (SAM 2 memory attention, XMem; SAM2Long keeps several memory hypotheses and prunes them; the distractor-aware memory restricts which frames enter the memory) | (i) evidence admission: doubtful BINDs do not update a record's descriptor; (ii) branching: SPLIT and no-SPLIT memories kept side by side | (i) can be kept. (ii) breaks one committed memory per tick and multiplies replays | (i) is a base-memory change, as S3 | (i) belongs with the R-a base-memory question (ruling on class D), not with B1 | None directly. (i) is the same failure as 1b seen from the other side: contaminated memory keeps attracting wrong matches |

**Reading of the literature.** Recurrent trackers (Milan et al., 2017; Sadeghian et al., 2017) were followed by
trackers that keep a simple track state with strong appearance features: a gallery of past embeddings (Wojke et
al., 2017), an exponential moving average (Du et al., 2023) or motion alone (Zhang et al., 2022). The gains of
MeMOT and MeMOTR come from attention over a short per-track memory inside end-to-end query trackers on benchmarks
with short gaps. None of these works is evaluated on revisits after long unobserved windows with interventions, so
they give no estimate for this task. For SPLIT and MERGE the closest works are offline refinements: ReMOT splits
imperfect tracklets and then merges the pieces with other tracklets (Yang et al., 2021), and graph formulations
classify same-identity edges between detections or tracklets with message passing, in a hierarchy over time
(Brasó and Leal-Taixé, 2020; Cetintas et al., 2023).

**Option G (the form that fits this memory best).** At a repair tick, build one graph over the evidence of all
records in a neighbourhood, score same-identity edges with a small attention or message-passing network, and
cluster deterministically. One decision then covers SPLIT, MERGE and the successor-to-carrier cascade. It is S2
extended across records. It needs a new protocol supplement (candidate definition, sealing of the proposed
partition, mechanism checks for proposal recall), changes the claim to learned re-partition, and takes O as its
bound. It keeps the frozen front end, the cost heads, the Hungarian step and the deterministic executor.

## 4. Comparison

| Option | Expected reach on the D-B1 classes | Risk | Compute (estimates) | Rules |
|---|---|---|---|---|
| E1 + E4b | 1a and 1b at the source (93.6 % of end conflation); MERGE through the second pass | Low to medium: an unmeasured rerouting of fragments; a D-021 reading | Ceilings on P2-dev 25 to 45 CPU-h per front end; OG under E1 on P2-dev about 8.5 CPU-h; D-B1 read under 1 CPU-h | Registered revision |
| E2 + E3 + E4a + E4b | The same classes, limited by symptoms and partitions on small evidence | Low: OG's own bookkeeping | Ceilings as above; OG unchanged | Registered revision |
| S1 | None; amortization only | Low | CPU hours | Amendment of item 7 |
| S2 or G | 0, 2, 5 and the cascade; size known only after the revised reading | Medium to high: few positives per record, same frozen descriptors | A harvest of about 115 CPU-h on instance, training on CPU or one GPU | New protocol supplement; claim changes |
| S3, S5 (i) | None of the D-B1 classes; prevention | High | The scale of S3-03, plus new bounds | New decision; leaves D-225's premise |
| S4 | None | High | GPU days | A different project |

## 5. Recommendation

1. **Fix the execution first, as one registered revision round.** Primary variant E1 with E4b. E2 + E3 + E4a +
   E4b run as a reported second variant in the same ceiling jobs, so that the choice of bookkeeping is measured
   once. The gate variant is fixed before the run; C-B1 keeps +0.05 on instance and +0.088 on SAM 2.1. The revised
   jobs also report the D-B1 classes and, for every needed MERGE pair that is not offered, the failing condition.
2. **Do not add a recurrent or attention mechanism in this round.** Section 1.3 bounds what a decider can gain,
   and S2 or G acts on classes that hold 6.4 % of the conflation today. The revised D-B1 reading shows whether the
   residual sits in classes 0, 2, 5 and the cascade. Only then is S2 or G worth a protocol supplement.
3. **S3, S4 and S5 stay out of the second paper.** S3 and S5 (i) are questions about the base memory and belong
   with the R-a ruling.
4. **One round.** The claims review of 2026-12-07 (item J3, not ruled) proposes at most one registered revision of
   the B1 candidates, for both front ends. Ruling 93 allows more rounds with a registration each time; a cap is
   the user's choice.

**Limits of this analysis.** One seed on P2-dev. The class counts are a fragment proxy on T-B1's trajectory and are
not IDF1. The revision is designed on the 60 houses on which C-B1 is evaluated again; it changes structure, not
constants, and R-B1 on validation stays the confirmatory gate. The estimate of Section 2 is not a prediction.

## 6. Decisions for the user

| Item | Recommended | Other options | Effect |
|---|---|---|---|
| D1 revision round | One registered revision of P2-03b-P for both front ends, drafted now and ruled after the SAM 2.1 C-B1 gate and its D-B1 reading | No revision: B1 is reported as a negative P2-dev reading (option (a) of the C-B1 ruling) | Round: a protocol amendment, a code review, 25 to 45 CPU-h per front end. No round: the second paper has no B1 method claim |
| D2 gate variant | E1 + E4b as the variant C-B1 is evaluated on; E2 + E3 + E4a + E4b reported | E2 + E3 + E4a + E4b as the gate variant (closest to OG, no D-021 reading); E1 alone without the reported variant (saves one ceiling pass) | E1 needs the reading "archived, not offered to the runner" of D-021 rule 1 |
| D3 OG under E1 | Follow P2-03b-P item 8: OG re-measured under the gate variant's executor rule for R-B1 (P2-dev about 8.5 CPU-h, validation about 30 CPU-h); C-B1 thresholds unchanged | Keep the registered OG of P2-02 as the R-B1 target | Decides what "half of OG − frozen" refers to after the revision |
| D4 learned state propagation | Not in this round; S2 or G is reconsidered after the revised D-B1 reading; S3, S4, S5 are not part of the second paper | Draft the S2 or G protocol supplement now, in parallel (risk: designed before the residual is known); open a base-memory track for S3 | S2 or G changes the method and the claim and needs a new supplement |
| D5 cap | At most one revision round of the B1 candidates and executor | No cap (ruling 93: each round registered) | Limits repeated reading of P2-dev seed 7 |

## References

- G. Brasó and L. Leal-Taixé. Learning a Neural Solver for Multiple Object Tracking. CVPR 2020.
- J. Cai, M. Xu, W. Li, Y. Xiong, W. Xia, Z. Tu and S. Soatto. MeMOT: Multi-Object Tracking with Memory. CVPR 2022.
- O. Cetintas, G. Brasó and L. Leal-Taixé. Unifying Short and Long-Term Tracking with Graph Hierarchies. CVPR 2023.
- H. K. Cheng and A. G. Schwing. XMem: Long-Term Video Object Segmentation with an Atkinson-Shiffrin Memory Model.
  ECCV 2022.
- S. Ding et al. SAM2Long: Enhancing SAM 2 for Long Video Segmentation with a Training-Free Memory Tree. ICCV 2025.
- Y. Du et al. StrongSORT: Make DeepSORT Great Again. IEEE Transactions on Multimedia, 2023.
- R. Gao and L. Wang. MeMOTR: Long-Term Memory-Augmented Transformer for Multi-Object Tracking. ICCV 2023.
- J. Lee et al. Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks. ICML 2019.
- T. Meinhardt, A. Kirillov, L. Leal-Taixé and C. Feichtenhofer. TrackFormer: Multi-Object Tracking with
  Transformers. CVPR 2022.
- A. Milan, S. H. Rezatofighi, A. Dick, I. Reid and K. Schindler. Online Multi-Target Tracking Using Recurrent
  Neural Networks. AAAI 2017.
- N. Ravi et al. SAM 2: Segment Anything in Images and Videos. ICLR 2025.
- A. Sadeghian, A. Alahi and S. Savarese. Tracking the Untrackable: Learning to Track Multiple Cues with Long-Term
  Dependencies. ICCV 2017.
- J. Videnovic, A. Lukezic and M. Kristan. A Distractor-Aware Memory for Visual Object Tracking with SAM2. CVPR 2025.
- N. Wojke, A. Bewley and D. Paulus. Simple Online and Realtime Tracking with a Deep Association Metric. ICIP 2017.
- F. Yang, X. Chang, S. Sakti, Y. Wu and S. Nakamura. ReMOT: A Model-Agnostic Refinement for Multiple Object
  Tracking. Image and Vision Computing 106, 2021.
- F. Zeng, B. Dong, Y. Zhang, T. Wang, X. Zhang and Y. Wei. MOTR: End-to-End Multiple-Object Tracking with
  Transformer. ECCV 2022.
- Y. Zhang, T. Wang and X. Zhang. MOTRv2: Bootstrapping End-to-End Multi-Object Tracking by Pretrained Object
  Detectors. CVPR 2023.
- Y. Zhang et al. ByteTrack: Multi-Object Tracking by Associating Every Detection Box. ECCV 2022.
