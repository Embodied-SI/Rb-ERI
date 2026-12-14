#!/usr/bin/env python3
"""Exploration for P2-S3: T-CR with same-frame MERGE rows on the P2-dev houses (driver and report).

Registered in docs/DECISIONS.md, "Exploration on 2026-12-14: the MERGE symptom on same-frame pairs", the
58-house extension released by the user on 2026-12-14.  It is not a registered reading of P2-03c and moves no
registered line.

Two subcommands::

  run     one job of ``p2_03c_s3_together_trial_job.py`` per house and rule, in a pool of ``--workers``
          processes, largest house first.  A job with a receipt is not started again, whatever its status.
  report  the comparison with the stored frozen (P2-02i ``observe``) and T-CR (round r0) jobs of each house.

Houses: every directory of ``<out-root>/jobs/revision/<front end>/p2_dev`` (the usable P2-dev episodes).  The
spec of a job is the stored spec of the house's T-CR job of round r0 with the output paths moved to the job
directory, ``harvest`` removed and ``trial`` added.  Layout: ``<write-dir>/jobs/<episode>/<rule>/``.

Example::

  python -X utf8 p2_03c_s3_together_trial.py run --entry-dir /root/Rb-ERI-p203c-a/ops/p2 \
      --out-root /root/autodl-tmp/p2_runs/p2-03b --write-dir /root/autodl-tmp/p2-03c-2/s3/together_trial_58 \
      --workers 24
  -> [together-trial] 3/116 procthor10k-0.1.2-train-00086 together_near: succeeded (597 s)

  python -X utf8 p2_03c_s3_together_trial.py report ... --write together_trial_58.json
  -> together - T_CR: IDF1 mean +0.04 [0.03, 0.05], 50 houses above, 5 equal, 3 below; outcome ...
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
JOB_SCRIPT = HERE.with_name("p2_03c_s3_together_trial_job.py")
RULES = ("together_near", "together")
ARMS = ("frozen", "T_CR", *RULES)
THREADS = {name: "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
METRICS = ("idf1", "node_f1", "node_f1_iou", "b3_precision", "b3_recall", "records_per_instance", "extra_lineages")
#: Reading rule, fixed before the run: half of the fold oracle's bound of LOG-333 (+0.035 IDF1).
IDF1_MARK = 0.0175
MANY_MERGES = 10
BOOTSTRAP, SEED = 10000, 7


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_gz(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def houses(out_root: Path, front_end: str) -> list[str]:
    return sorted(p.name for p in (out_root / "jobs" / "revision" / front_end / "p2_dev").iterdir() if p.is_dir())


def stored(out_root: Path, front_end: str, episode: str) -> dict[str, Path]:
    jobs = out_root / "jobs"
    return {"frozen": jobs / "p2_02i" / front_end / "p2_dev" / episode / "s7" / "observe",
            "T_CR": jobs / "p2_03c_s3_r0" / front_end / "train" / episode / "s7" / "T_CR-b"}


def moved(value: Any, old: str, new: str) -> Any:
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, list):
        return [moved(v, old, new) for v in value]
    if isinstance(value, dict):
        return {k: moved(v, old, new) for k, v in value.items()}
    return value


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------

def make_spec(reference: Path, job_dir: Path, *, episode: str, rule: str, front_end: str, commit: str) -> Path:
    spec = moved(json.loads((reference / "job_spec.json").read_text(encoding="utf-8")), str(reference), str(job_dir))
    spec.pop("harvest")
    spec.update({"job_id": f"p2_03c_s3_together_trial/{front_end}/train/{episode}/s7/T_CR-b-{rule}",
                 "phase": "p2_03c_s3_together_trial", "out": str(job_dir), "our_commit": commit, "trial": {"rule": rule}})
    if str(reference) in json.dumps(spec):
        raise RuntimeError(f"the stored job's path is still in the spec of {episode} {rule}")
    path = job_dir / "job_spec.json"
    path.write_text(json.dumps(spec, indent=1, sort_keys=True), encoding="utf-8")
    return path


def run_one(task: dict[str, Any]) -> dict[str, Any]:
    started = time.time()
    with open(task["log"], "w", encoding="utf-8") as log:
        process = subprocess.run([sys.executable, "-X", "utf8", str(JOB_SCRIPT), "--entry-dir", task["entry_dir"], "--spec",
                                  task["spec"]], stdout=log, stderr=subprocess.STDOUT, cwd=task["cwd"],
                                 env={**os.environ, **THREADS})
    receipt = Path(task["job_dir"]) / "receipt.json"
    status = json.loads(receipt.read_text(encoding="utf-8"))["status"] if receipt.is_file() else "no receipt"
    return {"episode": task["episode"], "rule": task["rule"], "exit": process.returncode, "status": status,
            "seconds": round(time.time() - started, 1)}


def run(args: argparse.Namespace) -> int:
    sys.path.insert(0, args.entry_dir)
    import p2_common as common

    out_root, write_dir = Path(args.out_root), Path(args.write_dir)
    entry_root = Path(args.entry_dir).resolve().parents[1]
    code = common.code_state(entry_root)
    episodes = houses(out_root, args.front_end)
    common.refuse_paths([str(d) for e in episodes for d in stored(out_root, args.front_end, e).values()], reader="together_trial")
    tasks, kept = [], []
    for episode in episodes:
        reference = stored(out_root, args.front_end, episode)["T_CR"]
        receipt = json.loads((reference / "receipt.json").read_text(encoding="utf-8"))
        if receipt["status"] != "succeeded":
            raise RuntimeError(f"the stored T-CR job of {episode} did not succeed")
        for rule in RULES:
            job_dir = write_dir / "jobs" / episode / rule
            if (job_dir / "receipt.json").is_file():
                kept.append({"episode": episode, "rule": rule,
                             "status": json.loads((job_dir / "receipt.json").read_text(encoding="utf-8"))["status"]})
                continue
            if job_dir.exists():
                raise RuntimeError(f"{job_dir} exists without a receipt (an interrupted job): move it aside first")
            tasks.append({"episode": episode, "rule": rule, "frames": int(receipt["frames"]), "job_dir": str(job_dir),
                          "reference": str(reference)})
    tasks.sort(key=lambda t: (-t["frames"], t["episode"], t["rule"]))
    if args.limit:
        tasks = tasks[-args.limit:]
    for task in tasks:
        job_dir = Path(task["job_dir"])
        job_dir.mkdir(parents=True)
        task.update({"spec": str(make_spec(Path(task["reference"]), job_dir, episode=task["episode"], rule=task["rule"],
                                           front_end=args.front_end, commit=code["commit"])),
                     "log": str(job_dir / "job.out"), "entry_dir": args.entry_dir, "cwd": str(entry_root)})
    workers = max(1, min(args.workers, len(tasks)))
    print(f"[together-trial] {len(episodes)} houses, {len(tasks)} jobs to run, {len(kept)} with a receipt, {workers} workers, "
          f"code {code}", flush=True)
    done: list[dict[str, Any]] = []
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for future in concurrent.futures.as_completed([pool.submit(run_one, task) for task in tasks]):
            result = future.result()
            done.append(result)
            print(f"[together-trial] {len(done)}/{len(tasks)} {result['episode']} {result['rule']}: {result['status']} "
                  f"({result['seconds']:.0f} s)", flush=True)
    record = {"schema_version": "p2-03c-s3-together-trial-run-v1", "front_end": args.front_end, "code": code,
              "job_script_sha256": sha(JOB_SCRIPT), "houses": len(episodes), "rules": list(RULES),
              "workers": {"requested": args.workers, "actual": workers, "basis": args.basis},
              "order": "started by frames descending, then episode, then rule; listed as they ended",
              "kept_receipts": kept, "jobs": done,
              "wall_seconds": round(time.time() - started, 1)}
    name = f"run_{time.strftime('%Y%m%dT%H%M%S')}.json"
    (write_dir / name).write_text(json.dumps(record, indent=1, sort_keys=True), encoding="utf-8")
    failed = [r for r in done if r["status"] != "succeeded"]
    print(f"[together-trial] {len(done) - len(failed)} succeeded, {len(failed)} not, in {record['wall_seconds']:.0f} s; wrote "
          f"{write_dir / name}", flush=True)
    return 0 if not failed else 1


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def read_job(job_dir: Path) -> dict[str, Any]:
    receipt_file = job_dir / "receipt.json"
    if not receipt_file.is_file():
        return {"status": "no receipt"}
    receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
    out: dict[str, Any] = {"status": receipt["status"], "run_seconds": receipt.get("run_seconds"),
                           "peak_rss_mib": receipt.get("peak_rss_mib"), "frames": receipt.get("frames")}
    if receipt["status"] != "succeeded":
        out["error"] = receipt.get("error")
        return out
    job = json.loads((job_dir / "p2_job.json").read_text(encoding="utf-8"))
    analysis, first, fragmentation = job["analysis"], job["first_paper"], job["analysis"]["fragmentation"]
    out.update({"final_memory_digest": first["final_memory_digest"], "idf1": analysis["idf1"]["idf1"],
                "node_f1": first["report"]["node_prf1"]["node_f1"], "node_f1_iou": first["report"]["node_prf1_iou"]["node_f1"],
                "b3_precision": analysis["b_cubed"]["precision"], "b3_recall": analysis["b_cubed"]["recall"],
                "records_per_instance": fragmentation["records_per_instance_mean"],
                "extra_lineages": fragmentation["extra_lineages"], "f2_births": fragmentation["births_by_subtype"]["F2"],
                "conflated_records": analysis["conflation"]["records"]})
    observer = job.get("observer") or {}
    if "summary" in observer:
        summary = observer["summary"]
        counts = summary["counts"]
        merges = [cid.split("|")[2] for entry in load_gz(job_dir / "decisions.json.gz") for cid in entry["executed"]
                  if cid.split("|")[1] == "merge"]
        per_survivor = collections.Counter(merges)
        out.update({"merge_rows": counts.get("rows:registered:merge", 0), "merge_positive": counts.get("positive:registered:merge", 0),
                    "merges_executed": summary["executed"].get("merge", 0), "splits_executed": summary["executed"].get("split", 0),
                    "merges_by_symptom": {k: v for k, v in observer["journal"].get("symptoms", {}).items() if k.startswith("merge:")},
                    "merge_needed_record_ticks": summary["recall_miss"].get("all:merge_needed", 0),
                    "merge_not_offered_record_ticks": summary["recall_miss"].get("all:merge_recall_miss", 0),
                    "first_pass_merges": len(merges), "merges_per_survivor_max": max(per_survivor.values(), default=0),
                    "merges_on_survivors_with_many": sum(n for n in per_survivor.values() if n >= MANY_MERGES)})
    return out


def paired(table: dict[str, dict[str, Any]], episodes: list[str], a: str, b: str, metric: str) -> dict[str, Any]:
    import numpy as np

    d = np.asarray([table[e][a][metric] - table[e][b][metric] for e in episodes], dtype=np.float64)
    rng = np.random.default_rng(SEED)
    means = d[rng.integers(0, len(d), size=(BOOTSTRAP, len(d)))].mean(axis=1)
    return {"mean": float(d.mean()), "low": float(np.quantile(means, 0.025)), "high": float(np.quantile(means, 0.975)),
            "above": int((d > 1e-12).sum()), "equal": int((np.abs(d) <= 1e-12).sum()), "below": int((d < -1e-12).sum()),
            "min": float(d.min()), "max": float(d.max())}


def report(args: argparse.Namespace) -> int:
    sys.path.insert(0, args.entry_dir)
    import p2_common as common

    out_root, write_dir = Path(args.out_root), Path(args.write_dir)
    episodes = houses(out_root, args.front_end)
    common.refuse_paths([str(d) for e in episodes for d in stored(out_root, args.front_end, e).values()], reader="together_trial")
    table: dict[str, dict[str, Any]] = {}
    for episode in episodes:
        dirs = {**stored(out_root, args.front_end, episode), **{rule: write_dir / "jobs" / episode / rule for rule in RULES}}
        table[episode] = {arm: read_job(d) for arm, d in dirs.items()}
    status = {arm: dict(collections.Counter(table[e][arm]["status"] for e in episodes)) for arm in ARMS}
    full = [e for e in episodes if all(table[e][arm]["status"] == "succeeded" for arm in ARMS)]
    out: dict[str, Any] = {"schema_version": "p2-03c-s3-together-trial-v2", "front_end": args.front_end, "seed": 7,
                           "houses": len(episodes), "houses_compared": len(full), "status": status,
                           "not_compared": {e: {arm: {k: table[e][arm].get(k) for k in ("status", "error")} for arm in RULES}
                                            for e in episodes if e not in full},
                           "job_script_sha256": sha(JOB_SCRIPT), "report_script_sha256": sha(HERE),
                           "code": common.code_state(Path(args.entry_dir).resolve().parents[1]),
                           "rule": {"idf1_mark": IDF1_MARK, "bootstrap": BOOTSTRAP, "seed": SEED, "many_merges": MANY_MERGES}}
    if full:
        out["mean"] = {arm: {m: sum(table[e][arm][m] for e in full) / len(full) for m in METRICS} for arm in ARMS}
        out["difference"] = {f"{a}-{b}": {m: paired(table, full, a, b, m) for m in ("idf1", "node_f1", "b3_precision", "b3_recall")}
                             for a in RULES for b in ("T_CR", "frozen")}
        out["difference"]["T_CR-frozen"] = {m: paired(table, full, "T_CR", "frozen", m) for m in ("idf1", "node_f1")}
        out["difference"]["together-together_near"] = {m: paired(table, full, "together", "together_near", m)
                                                       for m in ("idf1", "node_f1")}
        out["totals"] = {arm: {k: sum(table[e][arm].get(k, 0) for e in full) for k in
                               ("merge_rows", "merge_positive", "merges_executed", "splits_executed", "first_pass_merges",
                                "merges_on_survivors_with_many", "merge_needed_record_ticks", "merge_not_offered_record_ticks",
                                "f2_births", "extra_lineages", "conflated_records")} for arm in ("T_CR", *RULES)}
        out["totals"]["frozen"] = {k: sum(table[e]["frozen"][k] for e in full) for k in ("f2_births", "extra_lineages", "conflated_records")}
        out["cpu_seconds"] = {rule: round(sum(table[e][rule]["run_seconds"] for e in full)) for rule in RULES}
        outcome = {}
        for rule in RULES:
            idf1, node = out["difference"][f"{rule}-T_CR"]["idf1"], out["difference"][f"{rule}-T_CR"]["node_f1"]
            outcome[rule] = "worth a proposal" if idf1["mean"] >= IDF1_MARK and idf1["low"] > 0 and node["low"] > 0 else "not shown"
        out["outcome"] = outcome
    one_house = Path(args.one_house) if args.one_house else None
    if one_house is not None and one_house.is_dir():
        episode = "procthor10k-0.1.2-train-00086"
        out["repeat_of_the_one_house_trial"] = {
            rule: read_job(one_house / rule).get("final_memory_digest") == table[episode][rule].get("final_memory_digest")
            for rule in RULES}
    out["per_house"] = table
    if args.write:
        Path(args.write).write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_house", "difference", "mean", "totals")}, indent=1)[:3000])
    for arm in ARMS if full else ():
        print("mean %-14s" % arm, {m: round(v, 4) for m, v in out["mean"][arm].items()})
    for name, body in (out.get("difference") or {}).items():
        for metric, d in body.items():
            print("%-26s %-13s %+.4f [%+.4f, %+.4f]  above %d equal %d below %d  min %+.3f max %+.3f" % (
                name, metric, d["mean"], d["low"], d["high"], d["above"], d["equal"], d["below"], d["min"], d["max"]))
    for arm, body in (out.get("totals") or {}).items():
        print("totals %-14s" % arm, body)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--entry-dir", required=True, help="ops/p2 of the worktree whose registered code runs")
        p.add_argument("--out-root", required=True, help="the P2-03b output tree with the stored jobs")
        p.add_argument("--write-dir", required=True)
        p.add_argument("--front-end", default="sam2", choices=("sam2",))
    sub.choices["run"].add_argument("--workers", type=int, required=True)
    sub.choices["run"].add_argument("--basis", default="", help="the resource basis of the worker count, recorded")
    sub.choices["run"].add_argument("--limit", type=int, default=0, help="only the N smallest jobs (a trial of the driver)")
    sub.choices["report"].add_argument("--write")
    sub.choices["report"].add_argument("--one-house", help="directory of the one-house trial jobs, for the repeat check")
    args = parser.parse_args(argv)
    return run(args) if args.command == "run" else report(args)


if __name__ == "__main__":
    sys.exit(main())
