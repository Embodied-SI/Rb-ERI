#!/usr/bin/env python3
"""P2-03b: the SAM 2.1 C-B1 gate reader (planned; reviewed before it runs, D-059).

Registered in docs/DECISIONS.md, "Ruling on 2026-12-07: the SAM 2.1 C-B1 gate, fixed before the SAM 2.1 ceiling is
read"; the numbers are in ``configs/p2/p2_03b_gate_sam2.json``.  ``p2_03b.py checks --part hc`` cannot read this gate
(it refuses without instance T-HC rows, and ``sam2_column`` has no frozen arm on P2-dev), so this is a separate entry;
``ops/p2/p2_03b.py`` is not changed.

    python ops/p2/p2_03b_gate_sam2.py --out /root/autodl-tmp/p2_runs/p2-03b [--export]

Rows: T-B1 from the 58 SAM 2.1 ceiling jobs ``jobs/ceilings/sam2/p2_dev/<ep>/s7/T_B1-b``; frozen from the SAM 2.1
P2-02i observe jobs ``jobs/p2_02i/sam2/p2_dev/<ep>/s7/observe`` (frozen memory, no executed edit; refused otherwise).
Gate: T-B1 minus frozen IDF1 >= the configured minimum gain and the one-sided 95 % house-bootstrap lower bound > 0
(``p2_03b_report.house_comparison``).  The other ``sam2_column`` differences (T-B1 minus frozen, every
``p2_03b_report.METRICS`` entry) are reported beside it, ungated; one that cannot be computed is named, not fatal.
Writes ``steps/checks_b1_sam2.json``; ``--export`` copies it to ``results/p2_03b_checks_b1_sam2_<commit7>.json``.
Exit 0 passed, 3 failed, 2 refused.  Reads only P2-dev job files; no validation, ``test/*`` or ``s3-05-run/*`` path.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_common as common  # noqa: E402  (puts src/ and ops/vsmt/ on sys.path)
import p2_02_replay as replay  # noqa: E402  (job_state)
import p2_03b as stage  # noqa: E402  (context, episodes, steps)

CONFIG_PATH = common.ROOT / "configs" / "p2" / "p2_03b_gate_sam2.json"
READER = "p2_03b_gate_sam2"
STEP = "checks_b1_sam2"


def say(text: str) -> None:
    print(f"[c-b1 sam2] {text}", flush=True)


def load_config() -> dict[str, Any]:
    from identity_revision import p2_03b_report as report

    config = common.load_json(CONFIG_PATH)
    if config.get("schema_version") != "p2-03b-gate-sam2-v1":
        raise common.EntryRefusal(f"{CONFIG_PATH.name}: schema {config.get('schema_version')}")
    gate = config["gate"]
    if gate["bootstrap"] != report.BOOTSTRAP:
        raise common.EntryRefusal(f"the configured bootstrap {gate['bootstrap']} is not house_comparison's {report.BOOTSTRAP}")
    if (gate["metric"], gate["arm"], gate["control"]) != ("idf1", "T_B1", "frozen") or config["front_end"] != "sam2":
        raise common.EntryRefusal("the gate is T_B1 minus frozen IDF1 on SAM 2.1")
    return config


def frozen_edits(job: dict[str, Any]) -> dict[str, Any]:
    """What an observe job records of executed edits (all must be zero or empty)."""

    observer = job.get("observer") or {}
    journal = observer.get("journal") or {}
    summary = observer.get("summary") or {}
    oracle = (job.get("analysis") or {}).get("oracle") or {}
    return {"arm": job.get("arm"), "types": job.get("types"),
            "journal_splits": journal.get("splits"), "journal_merges": journal.get("merges"),
            "repairs_changing_memory": journal.get("repairs_changing_memory"),
            "summary_executed": summary.get("executed"), "counts_splits": (observer.get("counts") or {}).get("splits", 0),
            "counts_merges": (observer.get("counts") or {}).get("merges", 0),
            "analysis_oracle_splits": oracle.get("splits"), "analysis_oracle_merge_events": oracle.get("merge_events")}


def edits_free(found: dict[str, Any]) -> bool:
    return (found["arm"] == "observe" and found["types"] == [] and found["journal_splits"] == 0
            and found["journal_merges"] == 0 and found["repairs_changing_memory"] == 0 and found["summary_executed"] == {}
            and found["counts_splits"] == 0 and found["counts_merges"] == 0 and found["analysis_oracle_splits"] == 0
            and found["analysis_oracle_merge_events"] == 0)


def job_dirs(out: Path, episodes: list[str], init: str) -> dict[str, dict[str, Path]]:
    return {episode: {"T_B1": out / "jobs" / "ceilings" / "sam2" / "p2_dev" / episode / f"s{stage.DEV_SEED}" / f"T_B1-{init}",
                      "frozen": out / "jobs" / "p2_02i" / "sam2" / "p2_dev" / episode / f"s{stage.DEV_SEED}" / "observe"}
            for episode in episodes}


def collect_rows(out: Path, episodes: list[str], init: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The T_B1 and frozen rows, after every refusal check (no metric is read before all jobs pass)."""

    from identity_revision import p2_03b_report as report

    dirs = job_dirs(out, episodes, init)
    common.refuse_paths([str(p) for pair in dirs.values() for p in pair.values()], reader=READER)
    not_done = sorted(str(p) for pair in dirs.values() for p in pair.values() if replay.job_state(p) != "done")
    if not_done:
        raise common.EntryRefusal(f"{len(not_done)} jobs are not done, e.g. {not_done[:2]}")
    jobs = {episode: {arm: common.load_json(path / replay.JOB_FILE) for arm, path in pair.items()}
            for episode, pair in dirs.items()}
    edited = {episode: found for episode in episodes if not edits_free(found := frozen_edits(jobs[episode]["frozen"]))}
    if edited:
        first = sorted(edited)[0]
        raise common.EntryRefusal(f"{len(edited)} observe jobs record an edit or are not observe jobs, e.g. {first}: {edited[first]}")
    wrong = sorted(e for e in episodes
                   if (jobs[e]["T_B1"].get("arm"), jobs[e]["T_B1"].get("front_end"), jobs[e]["T_B1"].get("initialisation"))
                   != ("T_B1", "sam2", init)
                   or (jobs[e]["frozen"].get("front_end"), jobs[e]["frozen"].get("phase")) != ("sam2", "p2_02i")
                   or any(int(jobs[e][a].get("seed", -1)) != stage.DEV_SEED or str(jobs[e][a].get("episode_id")) != e
                          for a in ("T_B1", "frozen")))
    if wrong:
        raise common.EntryRefusal(f"{len(wrong)} episodes have jobs of another arm, front end, seed or episode, e.g. {wrong[0]}")
    rows = [report.job_row(jobs[e][arm], arm=arm) for e in episodes for arm in ("frozen", "T_B1")]
    inputs = {e: {arm: {"job": str(dirs[e][arm]), "receipt_sha256": common.file_sha256(dirs[e][arm] / "receipt.json")}
                  for arm in ("T_B1", "frozen")} for e in episodes}
    return rows, inputs


def gate_reading(rows: list[dict[str, Any]], gate: dict[str, Any]) -> dict[str, Any]:
    """The gate on ``house_comparison`` and the ungated differences beside it."""

    from identity_revision import p2_03b_report as report

    reading = report.house_comparison(rows, metric=gate["metric"], arm=gate["arm"], control=gate["control"])
    passed = (reading["mean_advantage"] >= float(gate["minimum_gain"]) - 1e-12
              and reading["lower_bound_one_sided"] > float(gate["lower_bound_above"]))
    ordered: dict[str, Any] = {}
    for metric in ["node_f1", *sorted(m for m in report.METRICS if m not in ("node_f1", gate["metric"]))]:
        try:  # the sam2_column comparisons one by one, so a metric undefined in every house cannot stop the gate
            ordered[metric] = report.house_comparison(rows, metric=metric, arm=gate["arm"], control=gate["control"])
        except ValueError as exc:
            ordered[metric] = {"metric": metric, "not_computed": f"{type(exc).__name__}: {exc}"}
    return {"gate": dict(gate), "reading": reading, "passed": bool(passed), "beside_ungated": ordered}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-root", default="/root/autodl-tmp")
    parser.add_argument("--out", default="/root/autodl-tmp/p2_runs/p2-03b")
    parser.add_argument("--allow-dirty", action="store_true", help="a dry check on a dirty checkout (no export)")
    parser.add_argument("--export", action="store_true", help="copy the step file to results/")
    args = parser.parse_args(argv)
    try:
        config = load_config()
        ctx = stage.context(args)
        if args.export and ctx["state"]["dirty"]:
            raise common.EntryRefusal("no export from a dirty checkout")
        out = Path(args.out)
        init = stage.require_step(out, "checks_b1")["initialisation"]["chosen"]
        if init != config["t_b1"]["initialisation"]:
            raise common.EntryRefusal(f"checks_b1 chose {init}, the gate is registered on {config['t_b1']['initialisation']}")
        episodes = sorted(stage.episodes(ctx, "sam2", "p2_dev"))
        if len(episodes) != int(config["episodes"]):
            raise common.EntryRefusal(f"{len(episodes)} SAM 2.1 P2-dev episodes, not {config['episodes']}")
        rows, inputs = collect_rows(out, episodes, init)
        reading = gate_reading(rows, config["gate"])
    except common.EntryRefusal as exc:
        say(f"refused: {exc}")
        return 2
    except ValueError as exc:  # the gated difference itself cannot be computed (e.g. fewer than two houses defined)
        say(f"refused: the gate cannot be computed: {type(exc).__name__}: {exc}")
        return 2
    body = {"check": "C-B1 SAM 2.1", "decision": config["decision"], "code": ctx["state"],
            "config_sha256": common.file_sha256(CONFIG_PATH), "written_utc": common.utc_now(), "front_end": "sam2",
            "set": "p2_dev", "seed": stage.DEV_SEED, "episodes": len(episodes), "initialisation": init,
            **reading, "inputs": inputs,
            "on_failure": "B1 is a negative result on both front ends; the D-B1 readings decide whether a registered revision is tried"}
    path = stage.step_path(out, STEP)
    common.write_json(path, body)
    reading = body["reading"]
    say(f"T_B1 - frozen IDF1 {reading['mean_advantage']:+.4f}, lower bound {reading['lower_bound_one_sided']:+.4f}; "
        f"gate >= {config['gate']['minimum_gain']:+.3f} and > {config['gate']['lower_bound_above']}: passed {body['passed']}; wrote {path}")
    if args.export:
        target = common.ROOT / "results" / f"{STEP.replace('checks', 'p2_03b_checks')}_{str(ctx['state']['commit'])[:7]}.json"
        shutil.copyfile(path, target)
        say(f"exported {target} (sha256 {common.file_sha256(target)})")
    return 0 if body["passed"] else 3


if __name__ == "__main__":
    sys.exit(main())
