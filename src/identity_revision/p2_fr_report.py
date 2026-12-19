"""F-R: the reads, mechanism checks and reading of the far-retracted acceptance, on rows of finished jobs.

Registered in ``docs/reviews/2026-12-19_p2_sam2_fr_registration.md``.  Arms: ``frozen`` (the released P2-03b observe
job of each of the 72 SAM 2.1 houses of P2-dev and P2-dev2 that carry a ruling 102-0 event, memory seed 7) and
``F-R`` (the same frozen memory with the bonus of ``p2_fr_bonus`` on far retracted rows).  One house is one episode.

Reads.

- Events (``event_table``): the category of every 102-0 event in both arms (``analysis.per_event`` of ``p2_job.json``),
  kept per arm, the events gained and lost, the net gain, the category transitions, HC@10 and HC at the end, an exact
  one-sided sign test on the discordant events (reported, deciding nothing) and the fate of the eight events the
  open-loop count recovers (``OPEN_LOOP``).
- Per house: the metrics of ``p2_gr_report.METRICS``, F-R minus frozen, with the paired house bootstrap of the first
  paper; the counts of ``p2_gr_report.totals``.
- Binds on raised rows (``bind_classes``): every committed bind the bonus could have made, classified with the
  evaluator's labels on the state before its frame.

Reading (``reading``), fixed before any run; the estimates decide: ``holds`` when the net gain in kept events is at
least +4 and the mean differences of node F1 and IDF1 are not below -0.005; ``no gain`` when the net gain is below
+4; ``gain with cost`` otherwise.

Mechanism checks (``mechanism_checks``), limits fixed before any run; the reads are withheld when one fails:
``houses``, ``control_reproduced``, ``hook_neutral``, ``bonus_scope``, ``bonus_acts``, ``events_identical``,
``runs_complete`` (Section 5 of the registration).

Example event rows (``event_rows``) and their table::

    [{"arm": "frozen", "episode_id": "procthor10k-0.1.2-train-02969", "object": "Statue|surface|8|47", "tick": 1044,
      "category": "born_new_carrier_recalled", "hc10": False, "hc_end": False},
     {"arm": "F-R", "episode_id": "procthor10k-0.1.2-train-02969", "object": "Statue|surface|8|47", "tick": 1044,
      "category": "kept", "hc10": True, "hc_end": True}]
    event_table(rows) -> {"events": 1, "kept": {"frozen": 0, "F-R": 1}, "net_gain": 1, "gained": [...], "lost": [],
                          "transitions": {"born_new_carrier_recalled -> kept": 1}, ...}
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from identity_revision import p2_02_errors as errors
from identity_revision import p2_fr_bonus as bonus
from identity_revision import p2_gr_report as gr_report

SCHEMA_VERSION = "p2-fr-report-v1"
ARM = "F-R"
NEUTRAL = "F-R0"
CONTROL = gr_report.CONTROL  # "frozen"
HOUSES = 72
EVENTS = 158
HOUSES_BY_SET = {"p2_dev": 37, "p2_dev2": 35}
TRIAL_HOUSES = ("procthor10k-0.1.2-train-02969", "procthor10k-0.1.2-train-03157")
#: the open-loop count this run checks: kept by the frozen memory, the gain at +2.0, its ceiling and the events gained
OPEN_LOOP = {
    "kept_frozen": 10, "kept_gain": 8, "kept_gain_ceiling": 14,
    "ordinary_right_to_wrong_per_1000": 0.27,
    "gained": (("procthor10k-0.1.2-train-00086", "Vase|surface|4|8", 620),
               ("procthor10k-0.1.2-train-00536", "Statue|surface|4|0", 673),
               ("procthor10k-0.1.2-train-01123", "Pillow|4|0|1", 899),
               ("procthor10k-0.1.2-train-02969", "Statue|surface|8|47", 1044),
               ("procthor10k-0.1.2-train-03157", "Pillow|2|0|2", 345),
               ("procthor10k-0.1.2-train-03995", "Plate|surface|2|8", 453),
               ("procthor10k-0.1.2-train-07592", "Mug|surface|6|30", 1461),
               ("procthor10k-0.1.2-train-09362", "Laptop|surface|7|31", 450))}
READING = {"kept_gain_at_least": 4, "node_f1_not_below": -0.005, "idf1_not_below": -0.005}
BIND_CLASSES = ("same_object", "other_object", "record_without_majority", "mask_not_an_object")
KEPT = "kept"


class P2FrReportError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2FrReportError(code)


# --------------------------------------------------------------------------
# rows
# --------------------------------------------------------------------------

def job_row(job: Mapping[str, Any], *, arm: str) -> dict[str, Any]:
    """The row of one job (``p2_gr_report.job_row``) under this reading's arm name."""

    _require(arm in (CONTROL, ARM), f"arm_unknown:{arm}")
    return {**gr_report.job_row(job, arm=CONTROL), "arm": arm}


def event_rows(job: Mapping[str, Any], *, arm: str) -> list[dict[str, Any]]:
    """One row per 102-0 event of a job (``analysis.per_event``)."""

    _require(arm in (CONTROL, ARM), f"arm_unknown:{arm}")
    episode = str(job["episode_id"])
    out = []
    for event in job["analysis"]["per_event"]:
        _require(str(event["category"]) in errors.CONTINUITY_CATEGORIES, f"category_unknown:{event['category']}")
        out.append({"arm": arm, "episode_id": episode, "object": str(event["object"]), "tick": int(event["tick"]),
                    "category": str(event["category"]), "hc10": bool(event["hc10"]), "hc_end": bool(event["hc_end"])})
    return out


def _events_by_arm(events: Sequence[Mapping[str, Any]]) -> dict[str, dict[tuple[str, str, int], Mapping[str, Any]]]:
    out: dict[str, dict[tuple[str, str, int], Mapping[str, Any]]] = {CONTROL: {}, ARM: {}}
    for event in events:
        _require(event["arm"] in out, f"arm_unknown:{event['arm']}")
        key = (str(event["episode_id"]), str(event["object"]), int(event["tick"]))
        _require(key not in out[event["arm"]], f"event_duplicate:{event['arm']}:{key}")
        out[event["arm"]][key] = event
    return out


def houses_with_other_events(events: Sequence[Mapping[str, Any]]) -> list[str]:
    """Houses whose (object, tick) event sets differ between the arms (ruling 102-0: the same events for all arms)."""

    table = _events_by_arm(events)
    keys = {arm: set(table[arm]) for arm in table}
    return sorted({key[0] for key in keys[CONTROL] ^ keys[ARM]})


def sign_test(gained: int, lost: int) -> float | None:
    """One-sided exact sign test: the probability of at least ``gained`` of ``gained + lost`` at one half."""

    n = int(gained) + int(lost)
    if n == 0:
        return None
    return sum(math.comb(n, k) for k in range(int(gained), n + 1)) / 2 ** n


def event_table(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Kept per arm, the events gained and lost, the transitions, HC and the open-loop events."""

    table = _events_by_arm(events)
    _require(set(table[CONTROL]) == set(table[ARM]), "events_differ_between_arms")
    keys = sorted(table[CONTROL])

    def named(key: tuple[str, str, int]) -> dict[str, Any]:
        return {"episode_id": key[0], "object": key[1], "tick": key[2],
                CONTROL: str(table[CONTROL][key]["category"]), ARM: str(table[ARM][key]["category"])}

    kept = {arm: sum(1 for key in keys if table[arm][key]["category"] == KEPT) for arm in (CONTROL, ARM)}
    gained = [named(k) for k in keys if table[CONTROL][k]["category"] != KEPT and table[ARM][k]["category"] == KEPT]
    lost = [named(k) for k in keys if table[CONTROL][k]["category"] == KEPT and table[ARM][k]["category"] != KEPT]
    transitions: dict[str, int] = {}
    for key in keys:
        name = f"{table[CONTROL][key]['category']} -> {table[ARM][key]['category']}"
        transitions[name] = transitions.get(name, 0) + 1
    houses = {key[0] for key in keys}
    open_loop = [{**named(key), "kept": table[ARM][key]["category"] == KEPT} if key in table[CONTROL]
                 else {"episode_id": key[0], "object": key[1], "tick": key[2], "found": False}
                 for key in OPEN_LOOP["gained"] if key[0] in houses]
    return {
        "events": len(keys), "houses": len(houses), "kept": kept, "net_gain": kept[ARM] - kept[CONTROL],
        "gained": gained, "lost": lost, "sign_test_one_sided_p": sign_test(len(gained), len(lost)),
        "categories": {arm: {name: sum(1 for key in keys if table[arm][key]["category"] == name)
                             for name in errors.CONTINUITY_CATEGORIES} for arm in (CONTROL, ARM)},
        "transitions": dict(sorted(transitions.items())),
        "history_continuity": {arm: {name: sum(1 for key in keys if table[arm][key][name]) for name in ("hc10", "hc_end")}
                               for arm in (CONTROL, ARM)},
        "open_loop": {"expected": {name: OPEN_LOOP[name] for name in ("kept_frozen", "kept_gain", "kept_gain_ceiling")},
                      "gained_events": open_loop,
                      "gained_events_kept": sum(1 for item in open_loop if item.get("kept"))}}


# --------------------------------------------------------------------------
# binds on raised rows
# --------------------------------------------------------------------------

def bind_classes(history: Mapping[str, Any], binds: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Each committed bind on a raised row with the mask's object and the object its record carried before the frame.

    ``history``: the run's ``history.json.gz``; ``binds``: the ``binds`` of its ``fr_bonus.json``.  The run's log goes
    through P2-02's ledger as ``analyse_run`` does; a bind is read before its tick is applied.  Classes:
    ``same_object`` (the record's strict-majority label is the mask's object), ``other_object`` (it is another object
    or a structure), ``record_without_majority`` and ``mask_not_an_object`` (the mask has no in-scope label).
    """

    labels = history["labels"]
    ledger = errors.IdentityLedger(labels)
    recall = {int(t): v for t, v in (history.get("recall_births") or {}).items()}
    edits = {int(t): v for t, v in (history.get("oracle_edits_by_tick") or {}).items()}
    due: dict[int, list[Mapping[str, Any]]] = {}
    for bind in binds:
        due.setdefault(int(bind["tick"]), []).append(bind)
    out = []
    for record in sorted(history["transaction_log"], key=lambda r: int(r["tick"])):
        tick = int(record["tick"])
        for bind in due.pop(tick, ()):
            label = labels.get(errors.evidence_key(str(record["frame_digest"]), str(bind["fragment_id"])))
            carried = ledger.majority_of(str(bind["entity_id"]))
            if not errors.in_scope_instance(label):
                name = "mask_not_an_object"
            elif carried is None:
                name = "record_without_majority"
            else:
                name = "same_object" if carried == label else "other_object"
            out.append({**bind, "mask_object": label, "record_object": carried, "class": name,
                        "made_by_bonus": float(bind["logit"]) < float(bind["birth_logit"])})
        ledger.apply_log_record(record, recall=recall.get(tick))
        for edit in edits.get(tick, ()):
            if edit["kind"] == "split":
                ledger.apply_split(tick, str(edit["closed"]), edit["successors"])
            elif edit["kind"] == "merge":
                ledger.apply_merge(tick, str(edit["canonical"]), [str(s) for s in edit["sources"]])
            else:
                raise P2FrReportError(f"oracle_edit_kind_unknown:{edit['kind']}")
        ledger.close_tick(tick)
    _require(not due, "bind_tick_not_in_log")
    return out


def bind_summary(binds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts of the classified binds: all of them, and those whose unraised logit was below the birth logit."""

    def tally(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        return {name: sum(1 for row in rows if row["class"] == name) for name in BIND_CLASSES}

    made = [bind for bind in binds if bind["made_by_bonus"]]
    return {"binds": len(binds), "by_class": tally(binds), "below_birth": len(made), "below_birth_by_class": tally(made),
            "by_atom": {atom: sum(1 for bind in binds if bind["atom"] == atom) for atom in bonus.BIND_ATOMS}}


# --------------------------------------------------------------------------
# mechanism checks and the reading
# --------------------------------------------------------------------------

def _pinned(runs: Sequence[Mapping[str, Any]]) -> bool:
    return sorted(str(run["episode_id"]) for run in runs) == sorted(TRIAL_HOUSES) \
        and all(run["final_memory_identical"] is True for run in runs)


def mechanism_checks(*, houses_registered: Sequence[str], events_frozen: int, trial: bool,
                     control_runs: Sequence[Mapping[str, Any]], neutral_runs: Sequence[Mapping[str, Any]],
                     summaries: Sequence[Mapping[str, Any]], events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The seven checks.

    ``houses_registered``: the houses the entry point lists (72, or the trial's 2); ``events_frozen``: their events in
    the released runs; ``control_runs`` and ``neutral_runs``: ``{"episode_id", "final_memory_identical"}`` of the
    finished control replays and F-R0 runs, the latter also with ``frames`` and ``frames_seen``; ``summaries``: the
    ``fr_bonus.json`` of every finished F-R run (with ``episode_id`` and ``frames``); ``events``: the event rows of
    both arms.
    """

    setting = bonus.checked_setting(bonus.ARMS[ARM])
    expected = sorted(TRIAL_HOUSES) if trial else None
    registered = sorted(str(h) for h in houses_registered)
    listed = registered == expected if trial else (len(registered) == HOUSES and int(events_frozen) == EVENTS)
    done = sorted(str(s["episode_id"]) for s in summaries)
    seen_all = all(int(s["frames_seen"]) == int(s["frames"]) for s in summaries)
    distances = [float(s["min_distance_raised_m"]) for s in summaries if s["min_distance_raised_m"] is not None]
    settings_registered = all(bonus.checked_setting(s["setting"]) == setting for s in summaries)
    binds = sum(int(s["binds_on_raised_rows"]) for s in summaries)
    differing = houses_with_other_events(events)
    checks = {
        "houses": {"passed": bool(listed), "houses": len(registered), "events_frozen": int(events_frozen),
                   "registered": {"houses": len(TRIAL_HOUSES) if trial else HOUSES, "events": None if trial else EVENTS}},
        "control_reproduced": {"passed": _pinned(control_runs), "runs": [dict(run) for run in control_runs]},
        "hook_neutral": {"passed": _pinned(neutral_runs) and all(
            int(run["frames_seen"]) == int(run["frames"]) for run in neutral_runs), "runs": [dict(run) for run in neutral_runs]},
        "bonus_scope": {"passed": bool(summaries) and seen_all and settings_registered and all(
            d > setting["min_distance_m"] for d in distances), "hook_called_on_every_frame": seen_all,
            "setting_registered": settings_registered, "min_distance_raised_m": min(distances, default=None),
            "limit_m": setting["min_distance_m"], "rows_raised": sum(int(s["rows_raised"]) for s in summaries)},
        "bonus_acts": {"passed": binds >= 1, "binds_on_raised_rows": binds,
                       "binds_below_birth": sum(int(s["binds_below_birth"]) for s in summaries)},
        "events_identical": {"passed": bool(events) and not differing, "houses_differing": differing},
        "runs_complete": {"passed": done == registered, "runs": len(done), "houses": len(registered)},
    }
    return {"checks": checks, "passed": all(item["passed"] for item in checks.values())}


def reading(rows: Sequence[Mapping[str, Any]], events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The registered reading: the net gain in kept events against the mean differences of node F1 and IDF1."""

    table = event_table(events)
    found = {metric: gr_report.comparison(rows, metric=metric, arm=ARM, control=CONTROL) for metric in ("node_f1", "idf1")}
    _require(all(item["mean_advantage"] is not None for item in found.values()), "reading_metric_undefined")
    enough = table["net_gain"] >= READING["kept_gain_at_least"]
    within = {"node_f1": found["node_f1"]["mean_advantage"] >= READING["node_f1_not_below"],
              "idf1": found["idf1"]["mean_advantage"] >= READING["idf1_not_below"]}
    name = "no gain" if not enough else ("holds" if all(within.values()) else "gain with cost")
    return {"rule": dict(READING), "kept": table["kept"], "net_gain": table["net_gain"],
            "open_loop_gain": OPEN_LOOP["kept_gain"],
            "node_f1": {"mean": found["node_f1"]["mean_advantage"], "lower_bound": found["node_f1"]["lower_bound_one_sided"],
                        "within": within["node_f1"]},
            "idf1": {"mean": found["idf1"]["mean_advantage"], "lower_bound": found["idf1"]["lower_bound_one_sided"],
                     "within": within["idf1"]},
            "reading": name}


def evaluate(rows: Sequence[Mapping[str, Any]], events: Sequence[Mapping[str, Any]],
             binds: Sequence[Mapping[str, Any]], *, trial: bool) -> dict[str, Any]:
    """The event table, every per-house comparison, the counts and the bind classes; the reading on the full run."""

    out = {"schema_version": SCHEMA_VERSION, "bootstrap": dict(gr_report.BOOTSTRAP), "events": event_table(events),
           "comparisons": {metric: gr_report.comparison(rows, metric=metric, arm=ARM, control=CONTROL)
                           for metric in gr_report.METRICS},
           "totals": gr_report.totals(rows), "binds": bind_summary(binds)}
    if trial:
        out["reading"] = None
        out["reading_withheld"] = "the trial houses are two of 72; the registered reading is evaluated on the full run"
    else:
        out["reading"] = reading(rows, events)
    return out


__all__ = ["ARM", "BIND_CLASSES", "CONTROL", "EVENTS", "HOUSES", "HOUSES_BY_SET", "NEUTRAL", "OPEN_LOOP", "P2FrReportError",
           "READING", "SCHEMA_VERSION", "TRIAL_HOUSES", "bind_classes", "bind_summary", "event_rows", "event_table",
           "evaluate", "houses_with_other_events", "job_row", "mechanism_checks", "reading", "sign_test"]
