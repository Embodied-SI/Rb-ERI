"""F-RL: the reads, mechanism checks and reading of the learned far-retracted gate, on rows of finished jobs.

Registered in ``docs/reviews/2026-12-20_p2_sam2_frl_registration.md``.  Arms on the 72 SAM 2.1 houses of P2-dev and
P2-dev2 that carry a ruling 102-0 event (memory seed 7): ``frozen`` (the released P2-03b observe jobs), ``F-R`` (the
finished F-R runs of LOG-350, read only) and ``F-RL`` (the same frozen memory with F-R's bonus where the gate says
so).  One house is one episode.

Reading (``reading``), fixed before any run; the estimates decide, bounds are reported:

- ``selective``: kept events at least frozen + 4, wrong binds made by the bonus (another object plus a mask that is
  not an object, unraised logit below the birth logit) at most half of F-R's 140, and the mean node F1 and IDF1
  differences against frozen not below -0.005;
- ``not selective``: kept events at least frozen + 4 and wrong binds made by the bonus above 70;
- ``no gain``: kept events below frozen + 4;
- ``gain with cost``: otherwise.

Reported, deciding nothing: F-RL minus F-R on every metric, events gained and lost against F-R, the binds by class,
and the gate on F-R's bonus binds (``gate_on_fr_binds``).

Mechanism checks (``mechanism_checks``), F-R's seven with F-RL in place of F-R: ``houses``, ``control_reproduced``,
``hook_neutral`` (``F-RL0``: the gate hook with a bonus of 0.0 ends in the released memory), ``bonus_scope`` (every
raised row is retracted, beyond 3.0 m and at p >= tau, and no scope row at p >= tau is left unraised),
``bonus_acts`` (at least one bind made by the bonus), ``events_identical``, ``runs_complete``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from identity_revision import p2_02_errors as errors
from identity_revision import p2_fr_report as fr_report
from identity_revision import p2_frl_gate as gate_module
from identity_revision import p2_gr_report as gr_report

SCHEMA_VERSION = "p2-frl-report-v1"
ARM = "F-RL"
NEUTRAL = "F-RL0"
FR = fr_report.ARM  # "F-R"
CONTROL = fr_report.CONTROL  # "frozen"
HOUSES, EVENTS, HOUSES_BY_SET, TRIAL_HOUSES = (fr_report.HOUSES, fr_report.EVENTS, fr_report.HOUSES_BY_SET,
                                               fr_report.TRIAL_HOUSES)
#: F-R's full run (LOG-350): kept events and the wrong binds its bonus made (90 another object + 50 not an object)
FR_RESULT = {"kept": 17, "kept_frozen": 10, "wrong_binds_made_by_bonus": 140}
READING = {"kept_gain_at_least": 4, "wrong_binds_made_by_bonus_at_most": 70, "node_f1_not_below": -0.005,
           "idf1_not_below": -0.005}
WRONG = ("other_object", "mask_not_an_object")
KEPT = fr_report.KEPT


class P2FrlReportError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2FrlReportError(code)


# --------------------------------------------------------------------------
# rows
# --------------------------------------------------------------------------

def job_row(job: Mapping[str, Any], *, arm: str) -> dict[str, Any]:
    """The row of one job (``p2_gr_report.job_row``) under this reading's arm name."""

    _require(arm in (CONTROL, FR, ARM), f"arm_unknown:{arm}")
    return {**gr_report.job_row(job, arm=CONTROL), "arm": arm}


def event_rows(job: Mapping[str, Any], *, arm: str) -> list[dict[str, Any]]:
    """One row per 102-0 event of a job (``analysis.per_event``)."""

    _require(arm in (CONTROL, FR, ARM), f"arm_unknown:{arm}")
    return [{**row, "arm": arm} for row in fr_report.event_rows(job, arm=CONTROL)]


def _by_arm(events: Sequence[Mapping[str, Any]]) -> dict[str, dict[tuple[str, str, int], Mapping[str, Any]]]:
    out: dict[str, dict[tuple[str, str, int], Mapping[str, Any]]] = {}
    for event in events:
        key = (str(event["episode_id"]), str(event["object"]), int(event["tick"]))
        table = out.setdefault(str(event["arm"]), {})
        _require(key not in table, f"event_duplicate:{event['arm']}:{key}")
        table[key] = event
    return out


def houses_with_other_events(events: Sequence[Mapping[str, Any]], *, arm: str, control: str) -> list[str]:
    table = _by_arm(events)
    keys = {name: set(table.get(name, {})) for name in (arm, control)}
    return sorted({key[0] for key in keys[arm] ^ keys[control]})


def event_table(events: Sequence[Mapping[str, Any]], *, arm: str, control: str) -> dict[str, Any]:
    """Kept per arm, the events gained and lost by ``arm`` against ``control``, the transitions and HC."""

    table = _by_arm(events)
    _require(arm in table and control in table and set(table[arm]) == set(table[control]),
             f"events_differ_between_arms:{arm}:{control}")
    keys = sorted(table[control])

    def named(key: tuple[str, str, int]) -> dict[str, Any]:
        return {"episode_id": key[0], "object": key[1], "tick": key[2], control: str(table[control][key]["category"]),
                arm: str(table[arm][key]["category"])}

    kept = {name: sum(1 for key in keys if table[name][key]["category"] == KEPT) for name in (control, arm)}
    gained = [named(k) for k in keys if table[control][k]["category"] != KEPT and table[arm][k]["category"] == KEPT]
    lost = [named(k) for k in keys if table[control][k]["category"] == KEPT and table[arm][k]["category"] != KEPT]
    transitions: dict[str, int] = {}
    for key in keys:
        name = f"{table[control][key]['category']} -> {table[arm][key]['category']}"
        transitions[name] = transitions.get(name, 0) + 1
    return {"arm": arm, "control": control, "events": len(keys), "houses": len({key[0] for key in keys}), "kept": kept,
            "net_gain": kept[arm] - kept[control], "gained": gained, "lost": lost,
            "sign_test_one_sided_p": fr_report.sign_test(len(gained), len(lost)),
            "categories": {name: {c: sum(1 for key in keys if table[name][key]["category"] == c)
                                  for c in errors.CONTINUITY_CATEGORIES} for name in (control, arm)},
            "transitions": dict(sorted(transitions.items())),
            "history_continuity": {name: {f: sum(1 for key in keys if table[name][key][f]) for f in ("hc10", "hc_end")}
                                   for name in (control, arm)}}


def wrong_made_by_bonus(binds: Sequence[Mapping[str, Any]]) -> int:
    """Binds (``p2_fr_report.bind_classes`` rows) made by the bonus that went to another object or a non-object."""

    return sum(1 for bind in binds if bind["made_by_bonus"] and bind["class"] in WRONG)


def gate_on_fr_binds(fr_binds: Sequence[Mapping[str, Any]], frl_rows: Mapping[str, Sequence[Mapping[str, Any]]]
                     ) -> dict[str, Any]:
    """The gate's decision on F-R's bonus binds whose row the F-RL run met in the same state.

    ``fr_binds``: F-R's classified binds made by the bonus (with ``episode_id``); ``frl_rows``: episode -> the scope
    rows of its F-RL run.  A bind is matched when the F-RL run has the row at the same tick and pair with the same head
    logit (the two runs agree up to their first different decision); unmatched binds are counted, not judged.
    """

    index = {(episode, int(row["tick"]), str(row["pair"])): row for episode, rows in frl_rows.items() for row in rows}
    out: dict[str, dict[str, int]] = {}
    for bind in fr_binds:
        if not bind["made_by_bonus"]:
            continue
        slot = out.setdefault(str(bind["class"]), {"binds": 0, "matched": 0, "raised_by_gate": 0})
        slot["binds"] += 1
        row = index.get((str(bind["episode_id"]), int(bind["tick"]), str(bind["pair"])))
        if row is None or float(row["logit"]) != float(bind["logit"]):
            continue
        slot["matched"] += 1
        slot["raised_by_gate"] += int(bool(row["raised"]))
    return {"by_class": dict(sorted(out.items())),
            "rule": "F-R bonus binds whose row the F-RL run met at the same tick and pair with the same head logit"}


# --------------------------------------------------------------------------
# mechanism checks and the reading
# --------------------------------------------------------------------------

def _pinned(runs: Sequence[Mapping[str, Any]]) -> bool:
    return sorted(str(run["episode_id"]) for run in runs) == sorted(TRIAL_HOUSES) \
        and all(run["final_memory_identical"] is True for run in runs)


def scope_kept(summary: Mapping[str, Any]) -> bool:
    """Every raised row beyond the distance and at p >= tau; no scope row at p >= tau left unraised."""

    tau = summary["tau"]
    if tau is None:
        return False
    lowest_raised, highest_not = summary["min_p_raised"], summary["max_p_not_raised"]
    distance = summary["min_distance_scope_m"]
    return (lowest_raised is None or lowest_raised >= tau) and (highest_not is None or highest_not < tau) \
        and (distance is None or distance > gate_module.SCOPE["min_distance_m"])


def mechanism_checks(*, houses_registered: Sequence[str], events_frozen: int, trial: bool,
                     control_runs: Sequence[Mapping[str, Any]], neutral_runs: Sequence[Mapping[str, Any]],
                     summaries: Sequence[Mapping[str, Any]], binds: Sequence[Mapping[str, Any]],
                     events: Sequence[Mapping[str, Any]], gate_sha256: str) -> dict[str, Any]:
    """The seven checks.

    ``control_runs`` / ``neutral_runs``: ``{"episode_id", "final_memory_identical"}`` of the finished control and F-RL0
    runs (F-RL0 also with ``frames`` and ``frames_seen``); ``summaries``: every finished F-RL ``frl_hook.json``;
    ``binds``: their classified binds; ``events``: event rows of frozen and F-RL; ``gate_sha256``: the registered gate.
    """

    expected = sorted(TRIAL_HOUSES) if trial else None
    registered = sorted(str(h) for h in houses_registered)
    listed = registered == expected if trial else (len(registered) == HOUSES and int(events_frozen) == EVENTS)
    done = sorted(str(s["episode_id"]) for s in summaries)
    seen_all = all(int(s["frames_seen"]) == int(s["frames"]) for s in summaries)
    setting = gate_module.ARMS[ARM]
    registered_setting = all(dict(s["setting"]) == setting and s["gate_sha256"] == gate_sha256 for s in summaries)
    made = sum(1 for bind in binds if bind["made_by_bonus"])
    differing = houses_with_other_events(events, arm=ARM, control=CONTROL)
    checks = {
        "houses": {"passed": bool(listed), "houses": len(registered), "events_frozen": int(events_frozen)},
        "control_reproduced": {"passed": _pinned(control_runs), "runs": [dict(run) for run in control_runs]},
        "hook_neutral": {"passed": _pinned(neutral_runs) and all(
            int(run["frames_seen"]) == int(run["frames"]) for run in neutral_runs), "runs": [dict(run) for run in neutral_runs]},
        "bonus_scope": {"passed": bool(summaries) and seen_all and registered_setting and all(scope_kept(s) for s in summaries),
                        "hook_called_on_every_frame": seen_all, "setting_and_gate_registered": registered_setting,
                        "houses_out_of_scope": sorted(str(s["episode_id"]) for s in summaries if not scope_kept(s)),
                        "scope_rows": sum(int(s["scope_rows"]) for s in summaries),
                        "rows_raised": sum(int(s["rows_raised"]) for s in summaries)},
        "bonus_acts": {"passed": made >= 1, "binds_made_by_bonus": made, "binds_on_raised_rows": len(binds)},
        "events_identical": {"passed": bool(events) and not differing, "houses_differing": differing},
        "runs_complete": {"passed": done == registered, "runs": len(done), "houses": len(registered)},
    }
    return {"checks": checks, "passed": all(item["passed"] for item in checks.values())}


def reading(rows: Sequence[Mapping[str, Any]], events: Sequence[Mapping[str, Any]],
            binds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The registered reading of F-RL against frozen (Section 7 of the registration)."""

    table = event_table(events, arm=ARM, control=CONTROL)
    found = {m: gr_report.comparison(rows, metric=m, arm=ARM, control=CONTROL) for m in ("node_f1", "idf1")}
    _require(all(item["mean_advantage"] is not None for item in found.values()), "reading_metric_undefined")
    wrong = wrong_made_by_bonus(binds)
    gain = table["net_gain"] >= READING["kept_gain_at_least"]
    within = {"node_f1": found["node_f1"]["mean_advantage"] >= READING["node_f1_not_below"],
              "idf1": found["idf1"]["mean_advantage"] >= READING["idf1_not_below"]}
    few_wrong = wrong <= READING["wrong_binds_made_by_bonus_at_most"]
    if not gain:
        name = "no gain"
    elif not few_wrong:
        name = "not selective"
    elif all(within.values()):
        name = "selective"
    else:
        name = "gain with cost"
    return {"rule": dict(READING), "kept": table["kept"], "net_gain": table["net_gain"],
            "wrong_binds_made_by_bonus": wrong, "fr": dict(FR_RESULT),
            "node_f1": {"mean": found["node_f1"]["mean_advantage"], "lower_bound": found["node_f1"]["lower_bound_one_sided"],
                        "within": within["node_f1"]},
            "idf1": {"mean": found["idf1"]["mean_advantage"], "lower_bound": found["idf1"]["lower_bound_one_sided"],
                     "within": within["idf1"]},
            "reading": name}


def evaluate(rows: Sequence[Mapping[str, Any]], events: Sequence[Mapping[str, Any]],
             binds: Sequence[Mapping[str, Any]], *, trial: bool, fr: bool) -> dict[str, Any]:
    """Event tables and per-house comparisons against frozen (and F-R when ``fr``), binds by class; the reading on
    the full run."""

    out: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "bootstrap": dict(gr_report.BOOTSTRAP),
        "events": event_table(events, arm=ARM, control=CONTROL),
        "comparisons": {m: gr_report.comparison(rows, metric=m, arm=ARM, control=CONTROL) for m in gr_report.METRICS},
        "totals": gr_report.totals(rows), "binds": fr_report.bind_summary(binds),
        "wrong_binds_made_by_bonus": wrong_made_by_bonus(binds)}
    if fr:
        out["against_fr"] = {"events": event_table(events, arm=ARM, control=FR),
                             "comparisons": {m: gr_report.comparison(rows, metric=m, arm=ARM, control=FR)
                                             for m in gr_report.METRICS}}
    if trial:
        out["reading"] = None
        out["reading_withheld"] = "the trial houses are two of 72; the registered reading is evaluated on the full run"
    else:
        out["reading"] = reading(rows, events, binds)
    return out


__all__ = ["ARM", "CONTROL", "EVENTS", "FR", "FR_RESULT", "HOUSES", "HOUSES_BY_SET", "NEUTRAL", "P2FrlReportError",
           "READING", "SCHEMA_VERSION", "TRIAL_HOUSES", "WRONG", "evaluate", "event_rows", "event_table",
           "gate_on_fr_binds", "houses_with_other_events", "job_row", "mechanism_checks", "reading", "scope_kept",
           "wrong_made_by_bonus"]
