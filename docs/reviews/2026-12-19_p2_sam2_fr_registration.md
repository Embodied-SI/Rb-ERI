# F-R: accepting far retracted records on the frozen SAM 2.1 memory (registration of a diagnostic closed loop)

Date: 2026-12-19. Paper two (D-225), stage P2-S2, branch `claude/idc-reid-diagnosis-57ef49`.
Status: **full run done; reading `holds` (LOG-350).** The user approved the registration on 2026-12-19 ("批准 A 登记",
option A of the long-distance re-identification reading; given in the SAM 2.1 rescue session as "批准 A，验证先等":
no validation protocol of L-G is registered or drafted before the closed-loop reading of F-R is in). The user
then ruled the base as registered ("F-R 基座照登记", Section 10, choice 6). The user passed
the code review under D-059 on 2026-12-19 ("F-R 代码评审通过"; commits `744e3dd` and `4e530ec`) and
confirmed the implementer's values ("确认 F-R 登记值", Section 10, choices 1 to 5). The user released the trial on
2026-12-20 ("继续", with the host of a clone of westc, port 22957, Xeon Platinum 8481C; the coordinating session
granted 6 workers). Trial 07:11 to 07:28 CST: 6 of 6 jobs done, C1 to C7 passed, the control replay reproduced
the released final memory on both houses on this CPU model, anon peak 2.27 GiB, no OOM kill. Export
`results/p2_fr_trial_4e530ec.json` (sha256 `08eb9957`). The user released the full run on 2026-12-20 ("放行
F-R 全量"; 24 workers granted by the coordinating session). Run 11:43 to 12:27 CST: 70 of 70 jobs done, C1 to C7
passed, anon peak 13.0 GiB, no OOM kill. Export `results/p2_fr_4e530ec.json` (sha256 `4ada9f0c`). Net gain +7
kept events (10 to 17, 0 lost), node F1 −0.0012, IDF1 −0.0043 on 72 houses: `holds`.
Source: the open-loop reading of the identity-continuity diagnosis (exploratory, not a LOG entry; its scripts
and outputs are kept in the session notes outside the repository). Section 1 states the numbers this
registration rests on.

## 1. Question

Identity continuity (ruling 102-0) asks, for an object moved in an unobserved window, whether the first mask of
the object after the move is assigned to a record that carried the object before the move. On the SAM 2.1 front
end the frozen memory keeps 10 of the 158 events of P2-dev and P2-dev2 (memory seed 7, 72 houses).

The open-loop reading replayed the frozen memory on those 72 houses and dumped every candidate row of every
event frame and of every tenth other frame (521,167 rows, 91,426 masks, 8,664 frames, each re-solved and equal
to the log). It counted, per mask and on one frame, without re-solving the assignment:

| Quantity | Count |
|---|---|
| events | 158 |
| kept by the frozen memory | 10 |
| old record among the candidates | 51, of which 40 farther than 3 m |
| far old record by state | retracted 20 (6 bound), active 13 (0 bound), dormant 7 (0 bound) |
| far candidates on ordinary object masks | 23,161, of which 415 the mask's own object (1.8 %) |
| far retracted candidates on ordinary object masks | 319, of which 29 own |
| far retracted candidates on reappearance masks | 36, of which 21 own (58.3 %) |

Raising the association logit of far retracted candidates by a constant gave, in that count (events gained
against ordinary object masks that go from a right to a wrong assignment, of 30,047 sampled):

| Bonus | Events gained | Right to wrong | Per 1,000 |
|---|---|---|---|
| +1.0 | 3 | 4 | 0.13 |
| +2.0 | 8 | 8 | 0.27 |
| +3.0 | 11 | 29 | 0.97 |
| +4.0 | 13 | 65 | 2.2 |
| every far retracted candidate | 14 | 207 | 6.9 |

The same bonus on far records that are not retracted costs 497 right-to-wrong masks for 3 events at +2.0, and
7,161 for 13 events at +6.0. The far retracted record is therefore the only place where the count finds a cheap
acceptance.

F-R asks whether that count holds in closed loop: with the bonus acting on every frame of a run, does the frozen
memory keep more of the 158 events, and what does it pay on node F1, IDF1 and wrong binds.

The decision this serves for the main line: whether a learned treatment of far retracted records (a retrained
association head) is worth registering for paper two, or whether the far-retracted route closes. F-R itself is a
diagnostic arm with a hand-set value and is never a main-table arm.

## 2. Arms

All arms use the frozen `dea8c20` memory, heads, configuration, recall, solve, existence step, executor and
evaluator, the released SAM 2.1 cache, and memory seed 7. Nothing is trained or tuned.

| Arm | Association logits | Houses |
|---|---|---|
| `frozen` (control) | the frozen head's | the released P2-03b observe jobs, not re-run |
| `F-R` | the frozen head's, plus 2.0 on rows whose record is retracted and farther than 3.0 m | 72 |
| `F-R0` (mechanism check) | the frozen head's, plus 0.0 on the same rows | the 2 trial houses |
| `control` replay (mechanism check) | the frozen head's, no hook | the 2 trial houses |

**The bonus**, frozen here. One association row of a frame is a (mask, recalled record) pair with the 14 frozen
features. The row is *raised* when `state_is_retracted` is 1 and `centroid_distance_m` is greater than 3.0. The
logit the frozen head gave a raised row is increased by 2.0. No other row, no birth logit and no feature
changes. 3.0 m is the frozen local recall radius (`RECALL_LOCAL_RADIUS_M`), so a raised row is always one the
global recall offered. The value 2.0 is the open-loop setting with the highest gain at a cost below 0.5 per
1,000.

**How the bonus enters the run.** The job process replaces the frozen module function
`vsmt.lean_runner._association_logits` by a wrapper that calls the frozen function and then adds the bonus
(`p2_fr_bonus.Hook`). The frozen worktree stays byte-identical and clean. Every frozen use of the logits (the
runner's solve, the program's decision basis, the node audit's diagnostics) reads the wrapped function. A
raised row that wins the solve on a retracted record is committed by the frozen executor as REACTIVATE, as in
the frozen memory.

**What does not change.** Recall (top 5 by cosine within 3 m, top 3 globally), the one-to-one assignment, the
existence head and its retractions, deduplication, and the evaluator. A record the recall does not offer cannot
be raised.

## 3. Data and read boundary

- The 72 SAM 2.1 houses whose released observe run carries at least one ruling 102-0 event: 37 of the 58 P2-dev
  houses (82 events, `p2-03b/jobs/p2_02i/sam2/p2_dev`) and 35 of the 59 P2-dev2 houses (76 events,
  `p2-03b/jobs/p2_03c_2/sam2/p2_dev2`). The entry point builds the list from the released `p2_job.json` files
  and refuses when it is not 72 houses with 158 events.
- Each F-R job reads what the released observe job of its house read: the released SAM 2.1 cache
  `s3-02-sam2-3f6ef1d/train`, the public episode, the private geometry tables for the evaluator, the heads and
  the configuration. Every path passes the D-225-P boundary. No path names the validation set; T1 `test/*` and
  T2 `s3-05-run/*` are not read.
- The bonus reads only the sealed public feature rows of the frame. The report reads the evaluator's private
  labels of the run's history log to classify binds (Section 6); they do not enter the run.
- Both development sets were read by the diagnosis that chose the setting (limit 1).

## 4. Steps and entry points

| Step | Command | Job | Output |
|---|---|---|---|
| 1 trial | `ops/p2/p2_fr.py run --trial --arm control --arm F-R0 --arm F-R` | `p2_fr_job.py` | 6 runs on the 2 trial houses |
| 2 trial report | `ops/p2/p2_fr.py report --trial --export ...` | | checks, counts, time and memory; stops for a report |
| 3 run | `ops/p2/p2_fr.py run --arm F-R` | `p2_fr_job.py` | the other 70 F-R runs (the trial's 2 are kept) |
| 4 report | `ops/p2/p2_fr.py report --export ...` | | checks, reads, reading, export |

Trial houses, fixed here: `procthor10k-0.1.2-train-02969` (P2-dev, 1,824 frames, 5 events) and
`procthor10k-0.1.2-train-03157` (P2-dev2, 419 frames, 4 events). Each holds one event the open-loop count
recovers at +2.0 (`Statue|surface|8|47` at tick 1044, `Pillow|2|0|2` at tick 345).

Method: `src/identity_revision/p2_fr_bonus.py` (raised rows, the bonus, the hook and its per-run summary),
`p2_fr_report.py` (rows, event table, bind classes, mechanism checks, reading). Entry points:
`ops/p2/p2_fr.py`, `ops/p2/p2_fr_job.py`. Tests: `tests/test_p2_fr_bonus.py`, `test_p2_fr_report.py`,
`test_p2_fr_entry.py` (41 tests, CPU, seconds; three of them run the runner of the checkout on five hand-built
frames: the head alone opens a new record for an object that returns 3.4 m away, a bonus of 0.0 ends in the
same memory, the bonus of 2.0 reactivates the retracted record). The run spec of a house is its released observe spec with the output
directory and the phase (`p2_fr`) changed and the P2-02i reading hook off (`p2_gr.replay_spec`); an F-R or
F-R0 spec adds the block `"fr_bonus": {"arm", "bonus", "min_distance_m"}`. The job is `p2_03b_job.run_job`
(arm `observe`, which executes nothing) with the hook installed before it; a spec without the block runs
`p2_03b_job.run_job` unchanged. Step 3 refuses to start until the four control and F-R0 jobs of the trial are
done, and `control` and `F-R0` are accepted only with `--trial`.

Outputs per job, under `<out>/jobs/<arm>/<episode>/s7/run/`: the files of a P2-03b observe job (`p2_job.json`,
`history.json.gz`, the audit, the receipt) and `fr_bonus.json` (rows raised, frames with a raised row, and
every committed bind on a raised row with its tick, the logit the head gave it and the mask's birth logit).

## 5. Mechanism checks (ruling 88), limits fixed before any run

The report evaluates the reads of Section 6 only when all pass. The trial report applies the same checks to the
two trial houses.

| Check | What it shows | Pass |
|---|---|---|
| C1 `houses` | the houses read are the registered ones | 72 houses, 158 events in the released runs (trial: the 2 trial houses) |
| C2 `control_reproduced` | the entry point runs the released memory: the control replay ends in the released final memory digest | identical on both trial houses |
| C3 `hook_neutral` | the hook alone changes nothing: F-R0 ends in the released final memory digest, with the hook called on every frame | identical on both trial houses |
| C4 `bonus_scope` | the bonus touches only the registered rows: every raised row is retracted and farther than 3.0 m, and the hook was called on every frame of every F-R run | smallest raised distance above 3.0 m; calls at least the frames, in every run |
| C5 `bonus_acts` | the arm differs from the control: committed binds on raised rows | at least 1 (trial and full run) |
| C6 `events_identical` | both arms are judged on the same events (ruling 102-0): the (object, tick) sets of the F-R run and of the released run of each house | equal in every house |
| C7 `runs_complete` | no house is missing | 72 succeeded F-R runs (trial: 2) |

C2 and C3 are also enforced inside the job: a control or F-R0 job whose final memory differs from the released
one fails. A job whose hook was called on fewer frames than the run has fails.

Reported with the checks and not gating: rows raised, frames with a raised row, binds on raised rows by atom,
and the share of those binds whose unraised logit was below the mask's birth logit (the binds the bonus made).

## 6. Reads and the reading

**Events.** From `analysis.per_event` of each `p2_job.json`: the category of each of the 158 events in `frozen`
and in `F-R` (kept, born with the carrier recalled, born with the carrier not recalled, bound to another
object, carrier conflated, no prior carrier). The table gives kept in each arm, the events gained (not kept in
`frozen`, kept in `F-R`), the events lost, the net gain, the category transitions, HC@10 and HC at the end per
arm, and the fate of each of the 8 events the open-loop count recovers.

**Per house** (72 houses, `F-R` minus `frozen`): node F1 (primary column), IDF1, B³ precision and recall,
identity continuity, HC@10, HC at the end, missing-residual rate, false-retract rate, retrieval success,
records per instance, minority-evidence share. The mean over houses is the estimate; the paired house
bootstrap of the first paper (10,000 draws, seed 20261205, one-sided 95 %) gives the lower bound. A house where
a metric is undefined in either arm is excluded for that metric. Summed over houses: births by subtype, extra
records, conflated records.

**Binds on raised rows.** Each committed bind on a raised row is classified with the evaluator's labels of the
F-R run, on the state before the frame: `same_object` (the record's strict-majority label is the mask's
object), `other_object` (it is another object or a structure), `record_without_majority`,
`mask_not_an_object` (the mask has no in-scope label). This
is the closed-loop count of what the bonus bought and what it bound wrongly.

**Reading**, fixed before any run. The estimates decide; the bounds are reported.

- `holds`: the net gain in kept events is at least +4 (half of the open-loop +8), the mean node F1 difference
  is not below −0.005, and the mean IDF1 difference is not below −0.005.
- `no gain`: the net gain is below +4.
- `gain with cost`: the net gain is at least +4 and one of the two differences is below −0.005.

**Stop rule**, fixed before any run.

1. The trial stops for a report. If a mechanism check fails in the trial, the full run does not start.
2. In the full run a failed job is kept as it is and reported; nothing is re-run silently, and the report
   withholds the reads when a check fails.
3. One setting. No other bonus, distance or condition is run on these houses under this registration, whatever
   the result.
4. After the report nothing follows without a ruling.

What each outcome would put to the user, none of it started by this stage: `holds`, registering a retrained
association head (the learned form of this acceptance) with a confirmation on houses this diagnosis has not
read; `no gain`, closing the far-retracted route, which leaves the loss upstream (49 events without a record of
their own, 58 old records not recalled) and in records that are not retracted (68 events, where the count found
no cheap rule); `gain with cost`, the trade-off itself.

## 7. Power

The reading is a count on 158 events, of which the open-loop count expects +8 (10 to 18) and at most +14 (the
20 far retracted old records the recall offers, 6 already bound). Both arms are deterministic and share the
memory seed, the head and the frames, so the difference is the bonus and not training variation; it is still
one seed and one head. An exact one-sided sign test on the discordant events is reported and decides nothing:
8 gained and 0 lost gives p = 0.004, 6 gained and 2 lost gives p = 0.145. The per-house identity continuity is
defined on few events per house (2.2 on average), so its bootstrap bound is expected to be wide. On node F1 and
IDF1 the expected difference is near zero: the open-loop count changes 30 of 30,047 sampled ordinary object
masks.

## 8. Cost and disk

Estimates from earlier closed-loop runs of the same job on westc (P2-dev R-G: 10.6 job-hours for 65,634 frames;
P2-dev2 R-G under sharing: 19.8 job-hours for 71,477 frames; peak RSS 1.0 to 1.2 GiB per job; about 1.9 MiB of
output per run).

| Step | Jobs | Frames | Job-hours | Wall |
|---|---|---|---|---|
| trial | 6 (2 houses × control, F-R0, F-R) | 6,729 | 1.1 to 1.9 (measured 0.86) | 20 to 30 min at 6 workers (measured 16 min) |
| run | 70 | 99,328 | 13 to 23 (14.4 from the trial's F-R rate) | 2 to 3 h at 8 workers |
| reports | | | minutes | |

The 72 houses hold 101,571 frames (the entry point's count from the released house lists; the 85,510 first
written here was a counting slip, corrected after the trial; no registered value depends on it). Disk: about 0.15 GiB under a new root `/root/autodl-tmp/p2-sam2-fr`; no cache
is written. One process per job, one thread per process, nice 19; the worker count is the granted slot capped
by the P2-02 memory rule; largest house first. westc serves paper one first: every step starts only in a slot
granted by the coordinating session. The code runs from a worktree of its own at the reviewed commit; the
frozen worktree `/root/p2-frozen-dea8c20` is read and not changed.

## 9. Limits

1. The setting (+2.0, 3.0 m, retracted only) was read on the same 72 houses, from both P2-dev and P2-dev2. F-R
   is a closed-loop check of an open-loop count, not a confirmation. A claim needs houses this diagnosis has not
   read.
2. A hand-set bonus on a learned cost is at odds with the paper's learned costs. F-R is a diagnostic arm; a
   result of `holds` supports registering a retrained head, not reporting F-R.
3. One memory seed (7), one arm (`VSMT-lean`), the SAM 2.1 front end only.
4. The arm cannot help the 49 events without a record of their own, the 58 events whose old record the recall
   does not offer, or the 68 events whose old record is not retracted.
5. The open-loop count was per mask on one frame without re-solving the assignment, on the frozen run's states.
   In closed loop the solve is one-to-one and an early bind changes later states; the closed-loop count can
   differ in either direction.
6. The bind classes use the evaluator's strict-majority identity of a record; a record without a majority is
   reported as its own class.
7. The event count is small (Section 7).
8. The base is the frozen memory on the released masks, not on the L-G grouped frames (LOG-345). The reading
   says whether the open-loop count holds on the states it was counted on; it does not say what the acceptance
   adds to the L-G recipe (Section 10, choice 6; ruled by the user).

## 10. Choices fixed here for review

The user approved registering option A; the following values were set by the implementer. **The user confirmed
choices 1 to 5 on 2026-12-19 ("确认 F-R 登记值") and ruled choice 6 ("F-R 基座照登记"); all six are frozen for
the trial and the run:**

1. Bonus 2.0 and distance 3.0 m (the open-loop setting; the frozen local recall radius).
2. The trial houses `train-02969` and `train-03157`, and running `F-R0` and the control replay only on them.
3. The reading: `holds` at a net gain of at least +4 kept events with node F1 and IDF1 not below −0.005; the
   estimates decide.
4. The run covers only the 72 houses that carry events; the other 45 houses of the two sets carry no event and
   are not run, so the node F1 and IDF1 differences are read on the 72.
5. The result is recorded as a LOG entry of `EXECUTE.md` after the report, numbered when it is written.
6. The base. **Ruled by the user on 2026-12-19 ("F-R 基座照登记"): the registered base, (a).** Registered: the
   frozen memory on the released SAM 2.1 masks, the states the open-loop count was
   made on, so that the bonus is the only difference from the count. Not registered, each a ruling of its own:
   (b) a second arm with the same bonus on the L-G grouped frames of P2-dev2 (threshold 0.5, head of seed 7),
   against the L-G runs of LOG-345; the cache `p2-sam2-lgconf/cache/L-G` is on westc, so no cache is built;
   it covers the P2-dev2 houses only, and the event list and the open-loop count would have to be re-read on
   the L-G runs, whose masks differ. (c) the L-G base on all 72 houses, which also needs the L-G caches of
   the P2-dev houses rebuilt (removed on 2026-12-17; about 14 GiB and a slot). The implementer's
   recommendation was the registered base first; if the reading is `holds`, the L-G base belongs in the
   registration of the retrained head, which has to be read on the L-G recipe in any case. With the ruling,
   (b) and (c) are not registered and no L-G-base arm runs under this registration.
