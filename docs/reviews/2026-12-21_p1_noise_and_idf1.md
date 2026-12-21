# Paper one, two validation analyses for a CAS Q2 submission: pose and depth noise (N), identity F1 and ID switches (I)

Status: **not pursued.** The user, 2026-12-21, gave up the CAS Q2 target for paper one: 「算了我觉得那就放弃二区吧，保证三区」. Neither analysis is registered, implemented or run. The draft is kept as a record in case the target changes.

Origin:
- The simulated review of the SCI draft (`paper/build/sci/模拟审稿_12-21.md`, gaps 8 and 10) marks both as required for CAS Q2.
- The user, 2026-12-21: 「按推荐登记」, to the recommendation to register N and I now.
- A survey of real sequential RGB-D data with object changes (gap 9) runs separately and costs no compute.

Common rules:
- Validation only (43 houses); no test path is read.
- Frozen S3-04 configurations; learned methods at seed 7 with their S3-03 heads.
- No value is tuned on these runs, and no training is involved.
- House-level two-sided 90 % bootstrap intervals as in part D: 10,000 draws, seed 20261218.
- Every reading is post hoc to the test and descriptive. It is reported whatever the outcome and decides no claim of the primary test.

## N. Sensitivity of the memory to pose and depth noise

**Question.** The simulator gives exact depth and poses. Visibility tests a remembered surface against depth with a 5 cm tolerance, and the node rule places entities within 0.5 m. Does Rb-ERI's behaviour survive the depth noise of a consumer RGB-D camera and the drift of a SLAM trajectory?

**What breaks the claim.** Two outcomes would show that the advantages measured on exact inputs do not transfer to a real robot:
- at realistic noise, the IdC or MRR advantage of Rb-ERI over AssocOnly changes sign;
- at realistic noise, its in-scope false-retract rate rises above that of the hand-set retraction rules.

**Mechanism tested.** Under noise, more points of a present object's surface can be read as seen through. That predicts more false retractions for every retracting method. The question is whether the learned existence head, which also reads the free-space coverage and the view geometry, degrades less than the hand-set rules.

**Inputs changed.**
- Only the public depth and the public causal pose, consistently wherever they are read: the front-end cache geometry and the runner's online visibility tests.
- RGB, masks, descriptors, private truth and the evaluator are unchanged.
- Truth stays in the true episode frame. A drifted map is therefore scored as a robot's map would be.

**Noise models.** Deterministic, seeded per episode and condition.
- Depth:
  - Axial Gaussian noise with σ(z) = s · (0.0012 + 0.0019 (z − 0.4)²) m. This is the Kinect model of Nguyen et al. (3DIMPVT 2012).
  - Depths that leave the valid range become invalid, as the frozen front end already handles.
  - Levels D1, D2, D3: s = 1, 2, 4.
- Pose:
  - Random-walk drift of the causal pose, translation in 3D and yaw.
  - The walk is scaled per episode so that the trajectory error (RMSE against the exact pose) equals the target.
  - Levels P1, P2, P3: 2, 5, 10 cm and 0.5°, 1°, 2°. This range spans published indoor RGB-D SLAM errors on the TUM benchmark (a few centimetres).
- Combined level R = D1 + P2 serves as the "realistic" condition.
- Conditions: D1, D2, D3, P1, P2, P3 and R, seven in all. Clean values come from the existing S3-04 validation audits.

**Methods (choice N3).** Rb-ERI, AssocOnly, NoVersion, HandCost, ELU-P and RAC: the primary pair, the versioning ablation and every hand-set retraction rule.

**Front end (choice N1).** Simulator instance masks. Under depth and pose noise the masks and descriptors do not change by construction, since RGB and masks are untouched, so the caches are rebuilt from the same masks on CPU. SAM 2.1 would need its masks again: either they are stored in the cache, or SAM 2.1 runs again on a GPU. Step 0 checks which.

**Reading.** Per condition and method:
- node F1;
- MRR;
- in-scope and overall false-retract rate (FRR_in, FRR);
- IdC;
- the share of retractions whose object is present;
- house intervals for Rb-ERI − AssocOnly (IdC, MRR) and for Rb-ERI against ELU-P, RAC and HandCost (FRR_in, node F1).

Plotted as degradation curves over D1 to D3 and P1 to P3, with R marked.

**Verdict at R, fixed before the run:**
- **holds**: Rb-ERI − AssocOnly keeps the clean sign in both IdC and MRR with intervals that exclude zero, and Rb-ERI's FRR_in stays below that of ELU-P, RAC and HandCost.
- **weakened**: the signs are kept but an interval includes zero, or one of the three rules reaches Rb-ERI's FRR_in.
- **reversed**: a sign flips.

**Steps.**
- N-0, check, no run:
  - whether the instance caches can be rebuilt from public depth, pose and the private instance images with descriptors copied by mask digest;
  - that copying gives byte-identical descriptors on a sample;
  - that a rebuild without noise reproduces the S3-04 cache seal;
  - whether SAM 2.1 masks are stored.
- N-1, trial: two episodes, all seven conditions, the six methods. Reports the CPU cost and a trajectory-RMSE check of the pose noise.
- N-2, run: on westc, with workers sized from the trial and the host's free cores. The slot comes from the paper-one coordinator.
- N-3, report: export `results/vsmt_lean_review_noise_<commit>.json`.

**Cost.**
- Part C replayed the 43 validation episodes of one method and one front end for about 17 CPU-h on average (LOG-342: 774 jobs, about 310 to 340 CPU-h).
- Six methods and seven conditions come to about 700 CPU-h, plus the cache rebuilds. That is about 30 to 45 h on westc at 16 to 24 workers.
- The trial replaces this estimate.

## I. Identity F1 and ID switches

**Question.** IdC scores one decision per moved object, at its first re-observation. Reviewers expect the standard identity metrics, which score every committed fragment over the whole episode. Do the identity differences between the methods show there too?

**Definitions.**
- IDF1 is taken from paper two (`src/identity_revision/p2_02_errors.py`, `idf1`):
  - optimal one-to-one matching between memory records (deduplication folds followed) and in-scope instances, over committed fragments;
  - IDF1 = 2 IDTP / (committed + labelled), with IDP and IDR.
- Fragment labels: the dominant instance at the frozen 0.5 share. In scope means the node-scope exclusions (rulings 56 and 69).
- ID switch:
  - for each in-scope instance, take its labelled committed fragments in time order;
  - a switch is counted when a fragment's record differs from the record of the instance's previous fragment;
  - a REACTIVATE of the same record is not a switch, and neither is a fold into the same canonical record;
  - reported per 100 in-scope instances and per 1,000 committed fragments.

**Runs (choice I1).**
- All nine methods, both front ends, at seed 7 (learned methods), on the 43 validation episodes. These are the configurations part C replayed.
- I-0 checks whether the stored validation audits of S3-03/S3-04 keep the per-frame commits (fragment, entity, operation) and the fragment labels.
  - If they do, nothing is run.
  - If they do not, the frozen runner replays the 774 jobs with the transaction log kept.
- Replays are deterministic: part C's check C3 matched every trajectory digest. Each replay must again match the S3-03 trajectory digest of its job.

**Reading.**
- Per method and front end: IDF1, IDP, IDR and ID switches.
- House intervals for Rb-ERI against AssocOnly, NoVersion and HandCost.
- No verdict is registered. The columns are descriptive and stand beside IdC.
- The paper states that they come from validation because the test audits do not keep the per-fragment commits.

**Steps.** I-0 (check), I-1 (trial on two episodes per method and front end), I-2 (run), I-3 (report, `results/vsmt_lean_review_idf1_<commit>.json`).

**Cost.** If I-0 finds no usable logs, about 300 to 350 CPU-h, as part C. Otherwise a few CPU-h.

## Choices for the ruling (recommended first)

- **N1 front end.**
  - (a) simulator instance masks only (recommended): CPU only.
  - (b) both front ends: SAM 2.1 may need its masks again on a GPU.
- **N2 conditions.**
  - (a) D1–D3, P1–P3 and R (recommended).
  - (b) R and the two strongest levels only, about 40 % of the cost.
- **N3 methods.**
  - (a) the six listed (recommended).
  - (b) all nine, about 1.6 times the cost.
  - (c) Rb-ERI, AssocOnly, ELU-P and RAC only.
- **N4 seeds.**
  - (a) seed 7 (recommended), as parts C to F.
  - (b) all five learned seeds, about 3 times the cost for the learned methods.
- **N5 verdict.** The holds / weakened / reversed rule at R as written (recommended).
- **N6 evaluation frame.**
  - (a) truth in the true frame, so drift counts against the map (recommended).
  - (b) align the noisy trajectory to the truth before scoring.
- **I1 runs.**
  - (a) nine methods, both front ends, seed 7 (recommended).
  - (b) five seeds for the learned methods.
- **I2 ID switch.** As defined above (recommended).
- **Order and host.**
  - (a) I first, then N (recommended): I is cheaper, and the replay with logs is part of N's runner.
  - (b) N first.
  - Both run on westc in the slots the coordinator gives; neither uses the RTX 5090.
- **Paper use.** Section 4.2 (or an appendix) gets one robustness figure for N and two IDF1 and ID-switch columns for I, marked as validation.

Each code change is a single-responsibility commit reviewed by the user before any run (D-059), and each step keeps the usual plan, trial, run and report receipts.

## Gap 9: real sequential RGB-D data with object changes (survey of 2026-12-21, sources read that day; no compute)

No released dataset has all five things the reviewers ask for:

- real sensor depth;
- one continuous capture across the change;
- estimated poses;
- objects removed or moved while out of view;
- per-object identity ground truth across the change.

The closest candidates, each with what it lacks:

- **Aria Digital Twin** (ICCV 2023).
  - Has: real continuous capture; dense per-pixel instance IDs and 6DoF object trajectories through moves; estimated MPS trajectories, or our own SLAM on the VRS files.
  - Lacks: real sensor depth, since its depth is rendered from the digital twin. Removals are not stated.
  - Unverified: whether moves ever happen out of the wearer's view.
  - Access: non-commercial research licence; a few GB per sequence.
- **RIO10 / 3RScan raw sequences.**
  - Has: real Tango RGB-D; full identity ground truth with removed and moved lists; 5 to 12 visits per scene; loaders already in this project.
  - Lacks: continuity, because the visits are separate captures.
- **IT3DEgo** (CVPR 2024).
  - Has: real HoloLens 2 depth; estimated on-device poses; continuous capture; identity across moves.
  - Lacks: removals, and the moves happen in view. Suitable for IdC-type metrics only.
- **Bogenberger et al.** (RA-L 2026).
  - Has the exact design: a robot with RGB-D and VIO, with moved, added and removed objects.
  - Lacks: a release. None was found.
- **Khronos.** One real bag with removals and additions out of view, but too small and with no moved objects.

Ways to close the gap, for the user's ruling:

- ask Bogenberger et al. for their data;
- screen a few ADT dual-person sequences for out-of-view moves, and declare the rendered depth an idealised upper bound or estimate the depth;
- record a small sequence ourselves (RGB-D plus VIO, with changes labelled before and after).
