"""Exploratory diagnostic (unreviewed): who carries a moved object's pre-move evidence at the end of a run.

Reads the outputs of finished jobs only (``history.json.gz``, ``p2_job.json``); runs no memory and changes no
number of any registered read.  For each moved object listed in ``pre_move_keys`` (objects seen before their move)
and each arm, the final entities are rebuilt from the transaction log (BIRTH, BIND and REACTIVATE add a fragment
and make the entity active, RETRACT closes it, dormancy makes it dormant, dedup folds an entity into its canonical
one with its evidence) and the object is put in one class:

  resolves_stale  a present (active or dormant) entity holds its pre-move evidence and resolves to it by the strict
                  majority rule of ``vsmt.lean_teacher.entity_identity``, with no post-move evidence of it
  resolves_moved  as above, but the entity also holds post-move evidence of the object
  hidden          present entities hold its pre-move evidence, none resolves to it (ambiguous or another object)
  gone            no present entity holds its pre-move evidence
  absent          the object is not in this arm's ``pre_move_keys``

There is no geometry here, so ``resolves_stale`` is not the missing-residual set of the metric (which tests the
entity centroid against the old centroid within delta_moved); the classes show where the pre-move evidence went.
The rebuild is checked against ``final_entities_by_state``: present and retracted counts must match every job.

Usage (an unpacked copy of the job directories under ROOT, paths as on westc):

  python -X utf8 ops/p2/p2_mrr_carriers.py ROOT
"""

from __future__ import annotations

import collections
import gzip
import json
import os
import sys

ARMS = ("frozen", "R-G", "L-G", "O-G")


def roots(root: str) -> dict[str, str]:
    return {"V": f"{root}/root/autodl-tmp/p2-sam2-lgval/jobs", "C": f"{root}/root/autodl-tmp/p2-sam2-lgconf/jobs",
            "F": f"{root}/root/autodl-tmp/p2_runs/p2-03b/jobs/p2_03c_2/sam2/p2_dev2"}


def job_dir(r: dict[str, str], set_name: str, arm: str, ep: str) -> str:
    if set_name == "validation":
        return (f"{r['V']}/p2_lgval_observe/sam2/validation/{ep}/s7/observe" if arm == "frozen"
                else f"{r['V']}/{arm}/{ep}/s7/run")
    return f"{r['F']}/{ep}/s7/observe" if arm == "frozen" else f"{r['C']}/{arm}/{ep}/s7/run"


def houses(r: dict[str, str], set_name: str) -> list[str]:
    base = f"{r['V']}/p2_lgval_observe/sam2/validation" if set_name == "validation" else r["F"]
    return sorted(e for e in os.listdir(base) if os.path.isfile(job_dir(r, set_name, "frozen", e) + "/p2_job.json"))


def rebuild(history: dict) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Final state and evidence (``frame_digest|fragment_id``) of every entity of the transaction log."""

    state: dict[str, str] = {}
    evidence: dict[str, list[str]] = collections.defaultdict(list)
    for t in history["transaction_log"]:
        for o in t["operations"]:
            atom, entity = o["atom"], o.get("entity_id")
            if atom in ("BIRTH", "BIND", "REACTIVATE"):
                state[entity] = "active"
                evidence[entity].append(f"{t['frame_digest']}|{o['fragment_id']}")
            elif atom == "RETRACT":
                state[entity] = "retracted"
        maintenance = t["post_maintenance"] or {}
        for d in maintenance.get("dormancy") or []:
            if state.get(d["entity_id"]) == "active":
                state[d["entity_id"]] = "dormant"
        for d in maintenance.get("dedup") or []:
            evidence[d["canonical_entity_id"]].extend(evidence.get(d["folded_entity_id"], []))
            state[d["folded_entity_id"]] = "folded"
    return state, evidence


def resolved_key(evidence: list[str], labels: dict[str, str | None]) -> str | None:
    counts = collections.Counter(labels[f] for f in evidence if labels.get(f))
    if not counts:
        return None
    key, n = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    return key if n / sum(counts.values()) > 0.5 else None


def classify(history: dict) -> dict[str, str]:
    state, evidence = rebuild(history)
    labels = history["labels"]
    out = {}
    for key, fragments in history["pre_move_keys"].items():
        pre = set(fragments)
        carriers = [e for e, s in state.items() if s in ("active", "dormant") and pre & set(evidence[e])]
        cls = "hidden" if carriers else "gone"
        for e in carriers:
            if resolved_key(evidence[e], labels) == key:
                moved = any(labels.get(f) == key and f not in pre for f in evidence[e])
                cls = "resolves_moved" if moved else "resolves_stale"
                if cls == "resolves_stale":
                    break
        out[key] = cls
    return out


def main(root: str) -> int:
    r = roots(root)
    rows: dict[tuple[str, str, str], dict[str, str]] = collections.defaultdict(dict)
    saved: dict[tuple[str, str], collections.Counter] = collections.defaultdict(collections.Counter)
    mismatches = 0
    for set_name in ("validation", "p2_dev2"):
        for ep in houses(r, set_name):
            for arm in ARMS:
                path = job_dir(r, set_name, arm, ep)
                history = json.load(gzip.open(path + "/history.json.gz"))
                job = json.load(open(path + "/p2_job.json", encoding="utf-8"))["first_paper"]
                state, _ = rebuild(history)
                got = collections.Counter(s for s in state.values() if s != "folded")
                want = job["final_entities_by_state"]
                if (got["active"] + got["dormant"], got["retracted"]) != (
                        want.get("active", 0) + want.get("dormant", 0), want.get("retracted", 0)):
                    mismatches += 1
                m = job["report"]["missing_residual_rate"]
                saved[(set_name, arm)]["residual"] += m["residual"]
                saved[(set_name, arm)]["judged"] += m["judged"]
                for key, cls in classify(history).items():
                    rows[(set_name, ep, key)][arm] = cls
    print(f"rebuild check: {mismatches} jobs whose present or retracted count differs")
    classes = ("resolves_stale", "resolves_moved", "hidden", "gone", "absent")
    for set_name in ("validation", "p2_dev2"):
        print(f"== {set_name}: moved objects with pre-move evidence: {sum(1 for k in rows if k[0] == set_name)}")
        for arm in ARMS:
            c = collections.Counter(v.get(arm, "absent") for k, v in rows.items() if k[0] == set_name)
            print(f"  {arm:6s} " + " ".join(f"{n}={c[n]}" for n in classes)
                  + f" | saved residual {saved[(set_name, arm)]['residual']}/{saved[(set_name, arm)]['judged']}")
        for arm in ARMS[1:]:
            t = collections.Counter((v.get("frozen", "absent"), v.get(arm, "absent"))
                                    for k, v in rows.items() if k[0] == set_name)
            into = {f: n for (f, a), n in t.items() if a == "resolves_stale" and f != "resolves_stale"}
            out = {a: n for (f, a), n in t.items() if f == "resolves_stale" and a != "resolves_stale"}
            print(f"  frozen -> {arm}: became resolves_stale from {into}; left resolves_stale for {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
