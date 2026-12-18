#!/usr/bin/env python3
"""D-224-REV parts D and E: Rb-ERI with one cost source replaced by a rule-based arm's (validation pilots).

The frozen runner of ``dea8c20`` picks the association and birth logits in ``lean_runner._association_logits`` and the
existence decisions in ``lean_runner._existence``, each by arm.  A hybrid run is the frozen node audit of Rb-ERI (arm
key ``VSMT-lean``) with one or both of these two functions answering as they do for HandCost:

  association "hand"   ``lean_arms.hand_cost_association_logits`` (cosine per recalled pair, birth logit theta_b)
  existence   "hand"   ``lean_arms.hand_cost_existence`` (this frame's free-space coverage against rho_h)

Part E (ruling of 2026-12-19) adds the retraction rules of ELU-P and RAC as existence sources.  Both keep a
per-entity state (log-odds, runs of negative renders) that the frozen runner advances in ``_existence`` and in
``_observe_matches``; a cell with such a source sends both calls of Rb-ERI to the frozen dispatch of that arm, with
the arm's S3-04 configuration.  The same two names as an association source mean that arm's gated cosine
association; only the check cells use it, to show that a run with both sources and the arm's name written in equals
the arm's own S3-03 audit.

Front end, recall, heads, vocabulary, solver, executor, deduplication, dormancy, teacher and evaluator are untouched,
and no file of the frozen worktree is changed: ``audit-child`` imports the frozen modules, replaces the two module
attributes in its own process and then runs the frozen audit script.

Step IDs and subcommands (registered values: ``configs/vsmt/lean_review_hybrid.json`` and its base file):

  HYB-1  plan     the trial and pilot job lists and every input they read; writes <out>/hybrid/plan.json; exit 3
                  with the missing items listed
  HYB-2  trial    three jobs on the trial episode: check C4a (no swap equals the S3-03 audit of Rb-ERI), check C4b
                  (both swaps, with HandCost's name written where the frozen code writes the arm name, equal the
                  S3-03 audit of HandCost) and the pilot cell (its CPU time against part A's Rb-ERI job of the same
                  episode gives the predicted CPU-hours); exit 3 when a check fails
  HYB-3  pilot    the pilot jobs: the registered cell, seed and both front ends on the 43 validation episodes
  HYB-4  report   the reading into --export (results/vsmt_lean_review_hybrid_<commit>.json); refused unless every
                  job of the scope succeeded.  Runs are paired by seed; with both open cells present the four cells
                  are contrasted per house (ruling of 2026-12-19 on the full run)

The arm name is itself an input of the frozen run: ``lean_runner.run_frame`` passes it to the executor as
``method_id``, which enters every transaction id and through it every new entity id, and writes it into each atom's
decision basis.  A run under the name ``VSMT-lean`` therefore cannot equal a run of HandCost byte for byte, whatever
its cost sources.  The cell of check C4b names HandCost as its ``written_arm``: in that job alone the two name slots
receive HandCost's name, so the frozen compare can show that the two swapped functions are the whole difference
between the arms.  Every other cell runs under the name ``VSMT-lean`` (amendment of 2026-12-18 to check C4b).

Inputs beside those of part A: ``--part-a-out``, the output root of REV-3, whose path records of Rb-ERI and HandCost
and whose CPU seconds are read.  Resume, the read boundary and the thread environment are those of
``review_diagnostics.py``.  ``--scope full`` builds the registered full run; it is refused without ``--full-approved``.
``--scope rules`` is part E, with its own trial cells and reference arms; it takes its own ``--out`` root.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import runpy
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
CONFIG_PATH = ROOT / "configs" / "vsmt" / "lean_review_hybrid.json"
SCHEMA = "lean-review-hybrid-v1"
RULE_SOURCES = ("ELU-P", "RAC")
SOURCES = ("learned", "hand", *RULE_SOURCES)


# --------------------------------------------------------------------------
# the swap (runs inside the audit's process)
# --------------------------------------------------------------------------

def install_swaps(runner: Any, arms: Any, *, arm: str, association: str, existence: str,
                  theta_b: float | None, rho_h: float | None, written_arm: str | None = None,
                  rule_config: Mapping[str, Any] | None = None) -> None:
    """Make ``runner`` answer for ``arm`` with another arm's cost sources where asked; every other arm keeps its
    dispatch.

    ``written_arm`` (check cells only) is the name the run of ``arm`` writes into the executor's ``method_id`` and
    into the decision basis of its atoms; ``None`` leaves both as the frozen runner writes them.  ``rule_config`` is
    the S3-04 configuration of the rule arm named as a source (ELU-P or RAC).
    """

    if association not in SOURCES or existence not in SOURCES:
        raise ValueError(f"cost source must be one of {SOURCES}")
    frozen_association, frozen_existence, frozen_observe = runner._association_logits, runner._existence, runner._observe_matches
    if association in RULE_SOURCES:
        def rule_association_logits(name: str, config: Mapping[str, Any], stage_a: Mapping[str, Any], scorer: Any) -> dict[str, Any]:
            if name != arm:
                return frozen_association(name, config, stage_a, scorer)
            return frozen_association(association, rule_config, stage_a, scorer)

        runner._association_logits = rule_association_logits
    if existence in RULE_SOURCES:
        # the rule's per-entity state lives in arm_state and is advanced in both calls, as for the rule arm itself
        def rule_existence(name: str, config: Mapping[str, Any], eligible: Sequence[Mapping[str, Any]],
                           order: Sequence[str], arm_state: Mapping[str, Any], scorer: Any):
            if name != arm:
                return frozen_existence(name, config, eligible, order, arm_state, scorer)
            return frozen_existence(existence, rule_config, eligible, order, arm_state, scorer)

        def rule_observe_matches(name: str, config: Mapping[str, Any], arm_state: dict[str, Any], matched: Sequence[str]):
            if name != arm:
                return frozen_observe(name, config, arm_state, matched)
            return frozen_observe(existence, rule_config, arm_state, matched)

        runner._existence, runner._observe_matches = rule_existence, rule_observe_matches
    if association == "hand":
        def association_logits(name: str, config: Mapping[str, Any], stage_a: Mapping[str, Any], scorer: Any) -> dict[str, Any]:
            if name != arm:
                return frozen_association(name, config, stage_a, scorer)
            return arms.hand_cost_association_logits(stage_a, theta_b=theta_b)

        runner._association_logits = association_logits
    if existence == "hand":
        def existence_decisions(name: str, config: Mapping[str, Any], eligible: Sequence[Mapping[str, Any]],
                                order: Sequence[str], arm_state: Mapping[str, Any], scorer: Any):
            if name != arm:
                return frozen_existence(name, config, eligible, order, arm_state, scorer)
            return arms.hand_cost_existence(eligible, order, rho_h=rho_h), json.loads(json.dumps(dict(arm_state)))

        runner._existence = existence_decisions
    if written_arm is not None:
        frozen_apply, frozen_compile = runner.lm.apply_program, runner.compile_frame_program

        def apply_program(*positional: Any, **named: Any) -> dict[str, Any]:
            if named["method_id"] == arm:
                named["method_id"] = written_arm
            return frozen_apply(*positional, **named)

        def compile_frame_program(*positional: Any, **named: Any) -> dict[str, Any]:
            if named["arm"] == arm:
                named["arm"] = written_arm
            return frozen_compile(*positional, **named)

        runner.lm.apply_program, runner.compile_frame_program = apply_program, compile_frame_program


def audit_child(args: argparse.Namespace) -> int:
    """Import the frozen runner, install the swap, then run the frozen audit script with the remaining arguments."""

    frozen = Path(args.frozen_root).resolve()
    mine = {HERE.parent, ROOT / "src", ROOT}
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() not in mine]
    sys.path[:0] = [str(frozen / "src"), str(frozen / "ops" / "vsmt")]
    from vsmt import lean_arms, lean_runner

    for module in (lean_arms, lean_runner):
        if frozen not in Path(module.__file__).resolve().parents:
            raise SystemExit(f"{module.__name__} was not imported from the frozen worktree {frozen}")
    install_swaps(lean_runner, lean_arms, arm=args.arm, association=args.association, existence=args.existence,
                  theta_b=args.theta_b, rho_h=args.rho_h, written_arm=args.written_arm,
                  rule_config=json.loads(args.rule_config) if args.rule_config else None)
    script = Path(args.audit_argv[0]).resolve()
    if frozen not in script.parents:
        raise SystemExit(f"the audit script {script} is outside the frozen worktree")
    sys.argv = [str(script), *args.audit_argv[1:]]
    runpy.run_path(str(script), run_name="__main__")
    return 0


# --------------------------------------------------------------------------
# job lists
# --------------------------------------------------------------------------

def _rd():
    for item in (ROOT / "src", HERE.parent, ROOT):
        if str(item) not in sys.path:
            sys.path.insert(0, str(item))
    import review_diagnostics

    return review_diagnostics


def load_configs() -> tuple[dict[str, Any], dict[str, Any]]:
    rd = _rd()
    hybrid = rd.load_json(CONFIG_PATH)
    if hybrid.get("schema_version") != SCHEMA:
        raise rd.EntryRefusal(f"{CONFIG_PATH}: schema_version is not {SCHEMA}")
    return hybrid, rd.load_config(ROOT / hybrid["base"])


def arm_specs(hybrid: Mapping[str, Any], base: Mapping[str, Any]) -> dict[str, Any]:
    """Index, configuration and seeding of every arm a cell or a reading names: part A's arms and the rule arms."""

    return {**base["paths"]["arms"], **hybrid["rule_arms"]}


def cell_values(hybrid: Mapping[str, Any], base: Mapping[str, Any], front: str) -> dict[str, float]:
    """tau_r of Rb-ERI and theta_b, rho_h of HandCost at their S3-04 configurations of this front end."""

    arms = base["paths"]["arms"]
    method, hand = arms[hybrid["method_arm"]]["configs"][front], arms[hybrid["hand_arm"]]["configs"][front]
    return {"tau_r": method["config"]["tau_r"], "theta_b": hand["config"]["theta_b"], "rho_h": hand["config"]["rho_h"]}


def hybrid_jobs(hybrid: Mapping[str, Any], base: Mapping[str, Any], *, cells: Sequence[str], seeds: Sequence[int],
                fronts: Sequence[str], episode: str | None, data_root: Path, t2_dest: Path, frozen_root: Path,
                part_a_out: Path, out: Path, python: str = sys.executable) -> list[dict[str, Any]]:
    """One job per (front end, cell, seed, episode): the frozen audit of Rb-ERI behind ``audit-child``."""

    rd = _rd()
    restore, arm = base["inputs"]["restore"], hybrid["method_arm"]
    specs = arm_specs(hybrid, base)
    method = specs[arm]
    jobs = []
    for front in fronts:
        values = cell_values(hybrid, base, front)
        index = int(method["configs"][front]["index"])
        cache_root, raw_root, geometry_root = (data_root / restore["cache"][front], data_root / restore["raw"],
                                               data_root / restore["geometry"])
        reid = data_root / restore["reid"][front]
        for name, frames in rd.episodes(base, front).items():
            if episode is not None and name != episode:
                continue
            for cell in cells:
                spec = hybrid["cells"][cell]
                rule = next((source for source in (spec["association"], spec["existence"]) if source in RULE_SOURCES), None)
                rule_config = None if rule is None else specs[rule]["configs"][front]["config"]
                for seed in seeds:
                    job_out = out / "hybrid" / front / f"{cell}-s{seed}" / name
                    heads = rd.heads_relative(base, front, arm, seed)
                    entries = [{"config": {"tau_r": values["tau_r"]}, "output_root": str(job_out / "audit")}]
                    audit_argv = [str(frozen_root / base["frozen"]["node_audit"]), "run", "--cache-root", str(cache_root),
                                  "--episode-root", str(raw_root / name), "--geometry-root", str(geometry_root),
                                  "--episode-id", name, "--arm", arm, "--descriptor", base["frozen"]["descriptor"],
                                  "--weights", str(reid), "--mask-source", base["fronts"][front]["mask_source"],
                                  "--device", "cpu", "--manifest-split", "validation", "--configs", json.dumps(entries),
                                  "--heads", str(data_root / heads)]
                    reference = None
                    if spec["reference_arm"] is not None:
                        ref = specs[spec["reference_arm"]]
                        reference = str(t2_dest / rd.reference_relative(
                            base, front, spec["reference_arm"], int(ref["configs"][front]["index"]),
                            seed if ref["seeded"] else None, name))
                    part_a = part_a_out / "paths" / front / f"{arm}-c{index:02d}-s{seed}" / name
                    jobs.append({
                        "job_id": f"hybrid/{front}/{cell}-s{seed}/{name}", "part": "D", "front_end": front, "arm": cell,
                        "cell": cell, "seed": seed, "association": spec["association"], "existence": spec["existence"],
                        "written_arm": spec["written_arm"], "rule_config": rule_config, **values, "episode_id": name,
                        "frames": frames,
                        "out": str(job_out), "python": python, "frozen_root": str(frozen_root), "audit_argv": audit_argv,
                        "audit_file": str(job_out / "audit" / name / arm / rd.AUDIT_FILE),
                        "heads": str(data_root / heads), "heads_relative": heads, "reference": reference,
                        "reference_arm": spec["reference_arm"], "part_a_receipt": str(part_a / rd.RECEIPT_FILE),
                        "read_paths": [str(cache_root / name), str(raw_root / name), str(geometry_root), str(reid),
                                       str(data_root / heads)],
                    })
    return jobs


def reference_rows(hybrid: Mapping[str, Any], base: Mapping[str, Any], *, arms: Sequence[str], seeds: Sequence[int],
                   t2_dest: Path, part_a_out: Path) -> list[dict[str, Any]]:
    """Where the reading finds the runs it compares with: S3-03 reports of every seed, and part A path records of
    the runs paired with the hybrid (the same seeds; the one run of an unseeded arm).  Part A wrote path records
    for its own arms only; a rule arm of part E is compared by its report alone."""

    rd = _rd()
    rows = []
    for front in rd.FRONTS:
        for episode in rd.episodes(base, front):
            for arm in arms:
                spec = arm_specs(hybrid, base)[arm]
                index = int(spec["configs"][front]["index"])
                for s in (base["seeds"] if spec["seeded"] else [None]):
                    name = f"{arm}-c{index:02d}" + ("" if s is None else f"-s{s}")
                    paired = s is None or s in seeds
                    recorded = paired and arm in base["paths"]["arms"]
                    rows.append({"front_end": front, "arm": arm, "seed": s, "episode_id": episode, "paired": paired,
                                 "report": str(t2_dest / rd.reference_relative(base, front, arm, index, s, episode)),
                                 "paths": str(part_a_out / "paths" / front / name / episode / rd.PATHS_FILE) if recorded else None})
    return rows


def preflight(hybrid: Mapping[str, Any], base: Mapping[str, Any], jobs: Sequence[Mapping[str, Any]],
              references: Sequence[Mapping[str, Any]], *, frozen_root: Path) -> dict[str, Any]:
    rd = _rd()
    problems = list(rd.check_selection(base)) + list(rd.check_selection({**base, "paths": {"arms": hybrid["rule_arms"]}}))
    frozen = rd.load_json(rd.FREEZE_RECEIPT)["frozen_bytes"]["heads"]
    state = rd.code_state(frozen_root)
    if state.get("commit") != base["frozen"]["commit"] or state.get("dirty"):
        problems.append(f"frozen_worktree:{frozen_root}:{state}")
    for relative, path in sorted({(j["heads_relative"], j["heads"]) for j in jobs}):
        expected = frozen.get(f"{rd.SERVER_ROOT}/{relative}")
        if expected is None:
            problems.append(f"heads_not_in_freeze_receipt:{relative}")
        elif not Path(path).is_file():
            problems.append(f"heads_missing:{path}")
        elif rd.file_sha256(path) != expected:
            problems.append(f"heads_digest:{path}")
    reads = [p for j in jobs for p in j["read_paths"]] + [j["reference"] for j in jobs if j["reference"]]
    reads += [j["part_a_receipt"] for j in jobs]
    reads += [p for r in references for p in (r["report"], r["paths"]) if p]
    problems += [f"input_missing:{p}" for p in sorted(set(reads)) if not Path(p).exists()]
    try:
        rd.refuse_paths(reads, base, reader="review-hybrid")
    except rd.EntryRefusal as exc:
        problems.append(f"read_boundary:{exc}")
    unique = sorted(set(problems))
    return {"problems": unique, "problem_count": len(unique), "frozen_worktree": state}


# --------------------------------------------------------------------------
# running jobs
# --------------------------------------------------------------------------

def run_hybrid_job(job: dict[str, Any], base: Mapping[str, Any]) -> dict[str, Any]:
    """One job: the frozen full audit behind the swap, the frozen compare when the cell has a reference, the extract."""

    rd = _rd()
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **base["thread_env"]}
    receipt: dict[str, Any] = {"schema_version": SCHEMA, "job_id": job["job_id"], "started_utc": rd.utc_now(),
                               "frames": job["frames"], "code": rd.code_state(), "frozen_root": job["frozen_root"],
                               "cell": {k: job[k] for k in ("cell", "association", "existence", "written_arm", "rule_config",
                                                            "tau_r", "theta_b", "rho_h")}}
    child = [job["python"], "-X", "utf8", str(HERE), "audit-child", "--frozen-root", job["frozen_root"],
             "--arm", job["audit_argv"][job["audit_argv"].index("--arm") + 1], "--association", job["association"],
             "--existence", job["existence"], "--theta-b", str(job["theta_b"]), "--rho-h", str(job["rho_h"]),
             *(["--written-arm", job["written_arm"]] if job["written_arm"] else []),
             *(["--rule-config", json.dumps(job["rule_config"])] if job["rule_config"] else []), "--", *job["audit_argv"]]
    audit = rd.run_child(child, cwd=Path(job["frozen_root"]), env=env, log=out / "audit.log")
    receipt["audit"] = audit
    status, outputs = "failed", {}
    if audit["returncode"] == 0 and Path(job["audit_file"]).is_file():
        names = [rd.PATHS_FILE]
        if job["reference"] is not None:
            compare = rd.run_child([job["python"], "-X", "utf8", job["audit_argv"][0], "compare", "--full", job["audit_file"],
                                    "--metrics-only", job["reference"], "--out", str(out / rd.COMPARE_FILE)],
                                   cwd=Path(job["frozen_root"]), env=env, log=out / "compare.log")
            receipt["compare"] = compare
            if compare["returncode"] in (0, 3) and (out / rd.COMPARE_FILE).is_file():
                receipt["differing_fields"] = list(rd.load_json(out / rd.COMPARE_FILE)["differing_fields"])
                names.append(rd.COMPARE_FILE)
        if job["reference"] is None or "differing_fields" in receipt:
            payload = rd.load_json(job["audit_file"])
            rd.write_json(out / rd.PATHS_FILE, {**rd.extract_paths(payload, job), "report": payload["report"],
                                                "final_entities_by_state": payload["final_entities_by_state"]})
            outputs = {name: rd.file_sha256(out / name) for name in names}
            status = "succeeded"
    receipt.update({"status": status, "outputs": outputs, "finished_utc": rd.utc_now()})
    rd.write_json(out / rd.RECEIPT_FILE, receipt)
    return receipt


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------

def _ratio(numerator: float, denominator: float) -> float | None:
    return None if not denominator else numerator / denominator


def _mean(values: Sequence[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return None if not kept else sum(kept) / len(kept)


def house_value(report: Mapping[str, Any], metric: str) -> float | None:
    block = report["node_prf1"] if metric == "node_f1" else report[metric]
    return block[metric]


def arm_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pooled counts and house means of one run set (one front end, one label), from the evaluator's reports."""

    reports = [r["report"] for r in rows]

    def total(block: str, field: str) -> int:
        return sum(int(rep[block][field]) for rep in reports)

    matched, predicted, truth = (total("node_prf1", f) for f in ("matched", "predicted", "truth"))
    precision, recall = _ratio(matched, predicted), _ratio(matched, truth)
    records = [rec for r in rows for rec in (r.get("records") or [])]
    return {
        "runs": len({r["seed"] for r in rows}), "houses": len({r["episode_id"] for r in rows}),
        "node_f1_house_mean": _mean([house_value(rep, "node_f1") for rep in reports]),
        "node_f1_pooled": None if not precision or not recall else 2 * precision * recall / (precision + recall),
        "missing_residual_rate_house_mean": _mean([house_value(rep, "missing_residual_rate") for rep in reports]),
        "missing_residual_rate_pooled": _ratio(total("missing_residual_rate", "residual"), total("missing_residual_rate", "judged")),
        "false_retract_rate_in_scope_pooled": _ratio(total("false_retract_rate_in_scope", "false_retracts"),
                                                      total("false_retract_rate_in_scope", "judged_retracts")),
        "false_retract_rate_pooled": _ratio(total("false_retract_rate", "false_retracts"), total("false_retract_rate", "judged_retracts")),
        "judged_retracts": total("false_retract_rate", "judged_retracts"),
        "identity_continuity_pooled": _ratio(total("identity_continuity", "kept"), total("identity_continuity", "events")),
        "identity_continuity_counts": {f: total("identity_continuity", f) for f in ("kept", "events", "no_prior_carrier")},
        "retrieval_success_pooled": _ratio(total("retrieval_success", "successes"), total("retrieval_success", "events")),
        "contamination_auc_house_mean": _mean([house_value(rep, "contamination_auc") for rep in reports]),
        "active_entity_count_house_mean": _mean([rep["size_and_cost"]["active_entity_count"] for rep in reports]),
        "lifecycle_version_count_house_mean": _mean([rep["size_and_cost"]["lifecycle_version_count"] for rep in reports]),
        "path_categories": {name: sum(1 for rec in records if rec.get("category") == name)
                            for name in sorted({str(rec.get("category")) for rec in records})},
    }


def house_contrast(terms_by_seed: Sequence[Sequence[tuple[int, Mapping[str, Mapping[str, Any]]]]], metric: str,
                   bootstrap: Mapping[str, Any]) -> dict[str, Any]:
    """Mean over houses of a signed sum of runs, e.g. ``[(1, mine), (-1, other)]`` for a paired difference.

    ``terms_by_seed`` holds one such list per seed, each run as episode -> report.  A house's value is the mean over
    the seeds in which every term has the metric; the percentile bootstrap resamples houses and leaves the seeds fixed.
    """

    per_house: dict[str, list[float]] = {}
    seed_means = []
    for terms in terms_by_seed:
        one = {}
        for episode in sorted(set.intersection(*(set(run) for _, run in terms))):
            values = [house_value(run[episode], metric) for _, run in terms]
            if all(v is not None for v in values):
                one[episode] = sum(sign * v for (sign, _), v in zip(terms, values))
        seed_means.append(_mean(list(one.values())))
        for episode, value in one.items():
            per_house.setdefault(episode, []).append(value)
    differences = [sum(v) / len(v) for _, v in sorted(per_house.items())]
    if not differences:
        return {"houses": 0, "mean_difference": None, "interval": None, "mean_difference_by_seed": seed_means}
    rng = random.Random(int(bootstrap["seed"]))
    n, draws = len(differences), int(bootstrap["draws"])
    means = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    tail = (1.0 - float(bootstrap["two_sided_level"])) / 2.0
    return {"houses": n, "mean_difference": sum(differences) / n,
            "interval": [means[int(tail * draws)], means[min(draws - 1, int((1.0 - tail) * draws))]],
            "mean_difference_by_seed": seed_means}


def paired_events(mine: Sequence[Mapping[str, Any]], other: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """The same moved object's first labelled re-observation in two runs, by (episode, intervention ordinal)."""

    def keyed(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, Any], Mapping[str, Any]]:
        return {(r["episode_id"], rec.get("ordinal")): rec for r in rows for rec in (r.get("records") or [])}

    left, right = keyed(mine), keyed(other)
    out = {"both_kept": 0, "mine_only_kept": 0, "other_only_kept": 0, "neither_kept": 0, "judged_in_one_run_only": 0,
           "judged_in_neither": 0, "events_in_one_run_only": len(set(left) ^ set(right))}
    for key in set(left) & set(right):
        a, b = left[key], right[key]
        if not a.get("judged") or not b.get("judged"):
            out["judged_in_neither" if not a.get("judged") and not b.get("judged") else "judged_in_one_run_only"] += 1
            continue
        ka, kb = a.get("category") == "kept", b.get("category") == "kept"
        out["both_kept" if ka and kb else "mine_only_kept" if ka else "other_only_kept" if kb else "neither_kept"] += 1
    return out


def _reports(rows: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    return {r["episode_id"]: r["report"] for r in rows}


def rule_against_learned_head(cell: Mapping[str, Any], method: Mapping[str, Any], against: Mapping[str, Any]) -> dict[str, Any]:
    """Part E: a cell with a published retraction rule beside Rb-ERI, which shares its association.

    The learned existence head is not shown to add anything over the rule on a front end when all four hold: the
    cell's missing residual rate is not above Rb-ERI's and its node F1 not below (the 90 % interval of the house
    difference does not lie wholly on that side of zero), it keeps no fewer moved-object identities among the events
    both runs judge, and its pooled in-scope false-retract rate is not higher.
    """

    houses, events = against["houses"], against["events"]
    mine, theirs = cell["false_retract_rate_in_scope_pooled"], method["false_retract_rate_in_scope_pooled"]
    checks = {"residue_not_above": houses["missing_residual_rate"]["interval"][0] <= 0.0,
              "node_f1_not_below": houses["node_f1"]["interval"][1] >= 0.0,
              "identities_not_fewer": events["mine_only_kept"] >= events["other_only_kept"],
              "false_retract_rate_not_higher": mine is not None and theirs is not None and mine <= theirs}
    return {**checks, "rule_only_kept": events["mine_only_kept"], "learned_head_only_kept": events["other_only_kept"],
            "learned_head_not_shown_to_add": all(checks.values())}


def hybrid_reading(hybrid_rows: Sequence[Mapping[str, Any]], reference: Sequence[Mapping[str, Any]],
                   hybrid: Mapping[str, Any], fronts: Sequence[str], reference_arms: Sequence[str] | None = None) -> dict[str, Any]:
    """Per front end: each hybrid cell beside the reference runs, paired by seed, then by house and by event.

    A cell's run at seed s is paired with the reference run of the same seed, or with the one run of an unseeded arm.
    Part D reads its hypothesis between the two runs that share an existence source and differ in association: a
    cell with the learned existence head against Rb-ERI, a cell with the coverage rule against HandCost.  A cell of
    part E is read against Rb-ERI, which shares its association (``rule_against_learned_head``).  Events are paired
    only with a reference that has path records.
    """

    spec = hybrid["reading"]
    metrics, boot = spec["paired_house_metrics"], spec["bootstrap"]
    reading: dict[str, Any] = {}
    for front in fronts:
        mine_all = [r for r in hybrid_rows if r["front_end"] == front]
        refs = [r for r in reference if r["front_end"] == front]
        paired = {arm: [r for r in refs if r["arm"] == arm and r["paired"]] for arm in (reference_arms or spec["reference_arms"])}
        seed_arm = [r for r in refs if r["arm"] == spec["seed_range_arm"]]
        by_seed = {s: _mean([house_value(r["report"], "node_f1") for r in seed_arm if r["seed"] == s])
                   for s in sorted({r["seed"] for r in seed_arm})}
        lowest = min((v for v in by_seed.values() if v is not None), default=None)
        block: dict[str, Any] = {"reference": {arm: arm_summary(rows) for arm, rows in paired.items()},
                                 "node_f1_house_mean_by_seed": {spec["seed_range_arm"]: by_seed}, "cells": {}}

        def at(rows: Sequence[Mapping[str, Any]], seed: int) -> list[Mapping[str, Any]]:
            return [r for r in rows if r["seed"] in (seed, None)]

        for cell in sorted({r["arm"] for r in mine_all}):
            mine = [r for r in mine_all if r["arm"] == cell]
            seeds = sorted({r["seed"] for r in mine})
            summary = arm_summary(mine)
            cell_by_seed = {s: _mean([house_value(r["report"], "node_f1") for r in at(mine, s)]) for s in seeds}
            against = {}
            for arm, other in paired.items():
                recorded = any(r["records"] is not None for r in other)
                tables = {s: paired_events(at(mine, s), at(other, s)) for s in seeds} if recorded else None
                against[arm] = {
                    "houses": {m: house_contrast([[(1, _reports(at(mine, s))), (-1, _reports(at(other, s)))] for s in seeds],
                                                 m, boot) for m in metrics},
                    "events": tables and {k: sum(t[k] for t in tables.values()) for k in next(iter(tables.values()))},
                    "events_by_seed": tables}
            source = hybrid["cells"][cell]
            if source["existence"] in RULE_SOURCES:
                block["cells"][cell] = {
                    "summary": summary, "node_f1_house_mean_by_seed": cell_by_seed, "against": against,
                    "rule_against_learned_head": rule_against_learned_head(
                        summary, block["reference"][hybrid["method_arm"]], against[hybrid["method_arm"]])}
                continue
            versus = hybrid["method_arm"] if source["existence"] == "learned" else hybrid["hand_arm"]
            cosine, learned = (("mine_only_kept", "other_only_kept") if source["association"] == "hand"
                               else ("other_only_kept", "mine_only_kept"))
            events, tables = against[versus]["events"], against[versus]["events_by_seed"]
            block["cells"][cell] = {
                "summary": summary, "node_f1_house_mean_by_seed": cell_by_seed, "against": against,
                "falsifier": {"against": versus, "cosine_only_kept": events[cosine], "learned_only_kept": events[learned],
                              "hypothesis_not_supported": events[cosine] <= events[learned],
                              "seeds_with_cosine_ahead": sum(1 for t in tables.values() if t[cosine] > t[learned]),
                              "seeds": len(tables),
                              "node_f1_below_lowest_method_seed": (None if lowest is None or summary["node_f1_house_mean"] is None
                                                                   else summary["node_f1_house_mean"] < lowest),
                              "seeds_below_lowest_method_seed": (None if lowest is None else sum(
                                  1 for v in cell_by_seed.values() if v is not None and v < lowest))}}
        open_cells = {(c["association"], c["existence"]): name for name, c in hybrid["cells"].items()
                      if c["reference_arm"] is None}
        cos, hand = open_cells[("hand", "learned")], open_cells[("learned", "hand")]
        if cos in block["cells"] and hand in block["cells"] and hybrid["hand_arm"] in paired:
            # the four cells per house and seed; every contrast is learned source minus hand-written source
            seeds = sorted({r["seed"] for r in mine_all if r["arm"] == cos} & {r["seed"] for r in mine_all if r["arm"] == hand})
            runs = {name: {s: _reports(at(rows, s)) for s in seeds}
                    for name, rows in (("method", paired[hybrid["method_arm"]]), ("hand", paired[hybrid["hand_arm"]]),
                                       ("cos", [r for r in mine_all if r["arm"] == cos]),
                                       ("lh", [r for r in mine_all if r["arm"] == hand]))}
            contrasts = {"association_at_learned_existence": ((1, "method"), (-1, "cos")),
                         "association_at_hand_existence": ((1, "lh"), (-1, "hand")),
                         "existence_at_learned_association": ((1, "method"), (-1, "lh")),
                         "existence_at_cosine_association": ((1, "cos"), (-1, "hand")),
                         "interaction": ((1, "method"), (-1, "cos"), (-1, "lh"), (1, "hand"))}
            block["two_by_two"] = {
                "seeds": seeds, "cells": {"learned_learned": hybrid["method_arm"], "cosine_learned": cos,
                                          "learned_hand": hand, "cosine_hand": hybrid["hand_arm"]},
                "contrasts": {name: {m: house_contrast([[(sign, runs[run][s]) for sign, run in terms] for s in seeds], m, boot)
                                     for m in metrics} for name, terms in contrasts.items()}}
        reading[front] = block
    return reading


# --------------------------------------------------------------------------
# subcommands
# --------------------------------------------------------------------------

def _lists(args: argparse.Namespace, hybrid: Mapping[str, Any], base: Mapping[str, Any]) -> tuple[list, list, list]:
    rd = _rd()
    roots = dict(data_root=Path(args.data_root), t2_dest=Path(args.t2_dest), frozen_root=Path(args.frozen_root),
                 part_a_out=Path(args.part_a_out), out=Path(args.out))
    trial = hybrid["trial"]
    scope = hybrid[args.scope]
    trial_jobs = hybrid_jobs(hybrid, base, cells=scope.get("trial_cells", trial["cells"]), seeds=[trial["seed"]],
                             fronts=[trial["front_end"]], episode=trial["episode"], **roots)
    if args.scope == "full" and not args.full_approved:
        raise rd.EntryRefusal("the full run is registered but not approved; --full-approved names the user's ruling")
    run_jobs = hybrid_jobs(hybrid, base, cells=scope["cells"], seeds=scope["seeds"], fronts=rd.FRONTS, episode=None, **roots)
    references = reference_rows(hybrid, base, arms=scope.get("reference_arms", list(hybrid["reading"]["reference_arms"])),
                                seeds=scope["seeds"], t2_dest=roots["t2_dest"], part_a_out=roots["part_a_out"])
    return trial_jobs, run_jobs, references


def cmd_plan(args: argparse.Namespace, hybrid: Mapping[str, Any], base: Mapping[str, Any]) -> int:
    rd = _rd()
    trial_jobs, run_jobs, references = _lists(args, hybrid, base)
    check = preflight(hybrid, base, [*trial_jobs, *run_jobs], references, frozen_root=Path(args.frozen_root))
    plan = {"schema_version": SCHEMA, "step": "HYB-1", "written_utc": rd.utc_now(), "code": rd.code_state(),
            "config_sha256": rd.file_sha256(CONFIG_PATH), "base_config_sha256": rd.file_sha256(ROOT / hybrid["base"]),
            "scope": args.scope, "trial_jobs": len(trial_jobs), "run_jobs": len(run_jobs),
            "frames": sum(j["frames"] for j in run_jobs), "resources": rd.resources(), **check}
    path = rd.write_json(Path(args.out) / "hybrid" / "plan.json", plan)
    rd.say(f"plan: {len(trial_jobs)} trial jobs, {len(run_jobs)} {args.scope} jobs, {check['problem_count']} problems -> {path}")
    for problem in check["problems"][:20]:
        rd.say(f"  {problem}")
    return 0 if not check["problems"] else 3


def _require_plan(args: argparse.Namespace, hybrid: Mapping[str, Any]) -> None:
    rd = _rd()
    path = Path(args.out) / "hybrid" / "plan.json"
    if not path.is_file():
        raise rd.EntryRefusal("run plan first")
    plan = rd.load_json(path)
    if plan["problems"] or plan["scope"] != args.scope:
        raise rd.EntryRefusal("plan.json lists problems or was written for another scope; run plan again")
    if (plan["config_sha256"], plan["base_config_sha256"]) != (rd.file_sha256(CONFIG_PATH), rd.file_sha256(ROOT / hybrid["base"])):
        raise rd.EntryRefusal("a configuration changed after plan; run plan again")


def trial_check(cell: str, differing: Sequence[str] | None, hybrid: Mapping[str, Any]) -> bool | None:
    """A check cell against its reference audit, on the fields the frozen compare lists as differing: none without a
    written name (C4a), at most ``c4b_may_differ`` with one (C4b and the checks of part E); ``None`` for an open cell."""

    spec = hybrid["cells"][cell]
    if spec["reference_arm"] is None:
        return None
    if differing is None:
        return False
    return set(differing) <= (set(hybrid["c4b_may_differ"]) if spec["written_arm"] else set())


def cmd_trial(args: argparse.Namespace, hybrid: Mapping[str, Any], base: Mapping[str, Any]) -> int:
    rd = _rd()
    _require_plan(args, hybrid)
    out = Path(args.out)
    trial_jobs, run_jobs, _ = _lists(args, hybrid, base)
    pool = rd.run_pool(trial_jobs, base, workers=len(trial_jobs), retry_failed=args.retry_failed,
                       min_free_gib=args.min_free_gib, out=out, runner=run_hybrid_job)
    rows, ratios, peak = [], [], 0.0
    for job in trial_jobs:
        receipt = rd.load_json(Path(job["out"]) / rd.RECEIPT_FILE)
        audit, differing = receipt.get("audit") or {}, receipt.get("differing_fields")
        check = trial_check(job["cell"], differing, hybrid)
        part_a = (rd.load_json(job["part_a_receipt"]).get("audit") or {}).get("cpu_seconds")
        ratio = None if not audit.get("cpu_seconds") or not part_a else audit["cpu_seconds"] / part_a
        if job["cell"] in hybrid[args.scope]["cells"] and ratio:
            ratios.append(ratio)
        peak = max(peak, float(audit.get("peak_rss_mib") or 0.0))
        rows.append({"job_id": job["job_id"], "cell": job["cell"], "status": receipt.get("status"), "check_passed": check,
                     "differing_fields": differing, "cpu_seconds": audit.get("cpu_seconds"), "part_a_cpu_seconds": part_a,
                     "cpu_ratio_to_part_a": ratio, "peak_rss_mib": audit.get("peak_rss_mib")})
    # part A measured Rb-ERI on every episode; the trial scales those seconds by the cell's ratio on the trial episode
    measured = sum(float((rd.load_json(j["part_a_receipt"]).get("audit") or {}).get("cpu_seconds") or 0.0) for j in run_jobs)
    cpu_hours = None if not ratios else measured * (sum(ratios) / len(ratios)) / 3600
    sizing = rd.worker_count(rd.resources(), base, per_worker_gib=peak / 1024.0, jobs=len(run_jobs))
    passed = all(r["status"] == "succeeded" and r["check_passed"] in (None, True) for r in rows)
    rd.write_json(out / "hybrid" / "trial.json", {
        "schema_version": SCHEMA, "step": "HYB-2", "written_utc": rd.utc_now(), "code": rd.code_state(), "jobs": rows,
        "pool": pool, "predicted_cpu_hours": cpu_hours, "sizing": sizing, "passed": passed})
    rd.say(f"trial: {'passed' if passed else 'FAILED'}; predicted {cpu_hours and round(cpu_hours, 1)} CPU-h, "
           f"{sizing['workers']} workers")
    return 0 if passed else 3


def cmd_pilot(args: argparse.Namespace, hybrid: Mapping[str, Any], base: Mapping[str, Any]) -> int:
    rd = _rd()
    _require_plan(args, hybrid)
    out = Path(args.out)
    trial = out / "hybrid" / "trial.json"
    if not trial.is_file() or not rd.load_json(trial).get("passed"):
        raise rd.EntryRefusal("hybrid/trial.json missing or not passed")
    _, run_jobs, _ = _lists(args, hybrid, base)
    sizing = rd.load_json(trial)["sizing"]
    workers = int(args.workers) if args.workers else int(sizing["workers"])
    pool = rd.run_pool(run_jobs, base, workers=workers, retry_failed=args.retry_failed, min_free_gib=args.min_free_gib,
                       out=out, runner=run_hybrid_job)
    rd.write_json(out / "hybrid" / f"run_{args.scope}.json", {
        "schema_version": SCHEMA, "step": "HYB-3", "written_utc": rd.utc_now(), "code": rd.code_state(),
        "scope": args.scope, "workers": workers, "sizing": sizing, "pool": pool})
    failed = [r for r in pool["results"] if r["status"] != "succeeded"] + [{"job_id": j} for j in pool["blocked"]]
    rd.say(f"{args.scope}: {len(pool['results'])} run, {len(failed)} not succeeded")
    return 0 if not failed else 3


def cmd_report(args: argparse.Namespace, hybrid: Mapping[str, Any], base: Mapping[str, Any]) -> int:
    rd = _rd()
    _, run_jobs, references = _lists(args, hybrid, base)
    states = {j["job_id"]: rd.job_state(Path(j["out"])) for j in run_jobs}
    if any(state != "succeeded" for state in states.values()):
        raise rd.EntryRefusal(f"{sum(1 for s in states.values() if s != 'succeeded')} jobs have not succeeded")
    mine = [{**rd.load_json(Path(j["out"]) / rd.PATHS_FILE), "arm": j["cell"]} for j in run_jobs]
    theirs = [{**r, "report": rd.load_json(r["report"])["report"],
               "records": rd.load_json(r["paths"])["records"] if r["paths"] else None} for r in references]
    cpu = sum(float((rd.load_json(Path(j["out"]) / rd.RECEIPT_FILE).get("audit") or {}).get("cpu_seconds") or 0.0) for j in run_jobs)
    export = {"schema_version": SCHEMA, "step": "HYB-4", "decision": hybrid["decision"], "written_utc": rd.utc_now(),
              "code": rd.code_state(), "config_sha256": rd.file_sha256(CONFIG_PATH),
              "base_config_sha256": rd.file_sha256(ROOT / hybrid["base"]), "frozen_commit": base["frozen"]["commit"],
              "scope": args.scope, "jobs": len(run_jobs), "audit_cpu_hours": cpu / 3600,
              "values": {front: cell_values(hybrid, base, front) for front in rd.FRONTS},
              "trial": rd.load_json(Path(args.out) / "hybrid" / "trial.json")["jobs"],
              "reading": hybrid_reading(mine, theirs, hybrid, rd.FRONTS, hybrid[args.scope].get("reference_arms")),
              "note": "validation only; post hoc to the test run of S3-05; descriptive, no pass rule; identity "
                      "continuity is pooled over each run's own events, not the common event set of ruling 102"}
    path = rd.write_json(args.export, export)
    rd.say(f"report -> {path} sha256 {rd.file_sha256(path)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    child = sub.add_parser("audit-child", help="internal: the frozen audit behind the swap")
    child.add_argument("--frozen-root", required=True)
    child.add_argument("--arm", required=True)
    child.add_argument("--association", choices=SOURCES, required=True)
    child.add_argument("--existence", choices=SOURCES, required=True)
    child.add_argument("--theta-b", type=float, required=True)
    child.add_argument("--rho-h", type=float, required=True)
    child.add_argument("--written-arm", default=None)
    child.add_argument("--rule-config", default=None, help="JSON: the S3-04 configuration of the rule arm named as a source")
    child.add_argument("audit_argv", nargs=argparse.REMAINDER)
    for name in ("plan", "trial", "pilot", "report"):
        step = sub.add_parser(name)
        for flag in ("--data-root", "--t2-dest", "--frozen-root", "--part-a-out", "--out"):
            step.add_argument(flag, required=True)
        step.add_argument("--scope", choices=("pilot", "full", "rules"), default="pilot")
        step.add_argument("--full-approved", default=None, help="the user's ruling that approves the full run")
        step.add_argument("--workers", type=int, default=None)
        step.add_argument("--retry-failed", action="store_true")
        step.add_argument("--min-free-gib", type=float, default=20.0)
        if name == "report":
            step.add_argument("--export", required=True)
    args = parser.parse_args(argv)
    if args.command == "audit-child":
        args.audit_argv = args.audit_argv[1:] if args.audit_argv[:1] == ["--"] else args.audit_argv
        return audit_child(args)
    rd = _rd()
    try:
        hybrid, base = load_configs()
        return {"plan": cmd_plan, "trial": cmd_trial, "pilot": cmd_pilot, "report": cmd_report}[args.command](args, hybrid, base)
    except rd.EntryRefusal as exc:
        print(f"[review-hybrid] refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
