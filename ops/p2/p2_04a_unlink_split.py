"""P2-04-2, read-only P2-dev diagnostic (DECISIONS "Ruling on 2026-12-15: the P2-04-2 checks of the on edge"): split the on_unlink label changes of the T-E rollout (check 6) by what changed.

For each unlink row (keyed by its edge ID, as LabelConsistency) met at consecutive ticks with a different label:
child_drift = the child record's majority instance changed; parent_drift = the child's stayed and the parent's
changed; same_instances = both stayed (the label moved with the truth or with observability).  The counter of
check 6 tells changed_with_truth from changed_alone by the truth parent of the earlier child instance, which is not
stored, so the split is reported over all label changes and checked against the receipt's total.
"""
import collections, gzip, json, sys
from pathlib import Path

# Usage: python -X utf8 ops/p2/p2_04a_unlink_split.py /root/autodl-tmp/p2_runs/p2-04a/jobs/ceilings/<front>/p2_dev
root = Path(sys.argv[1])
total = collections.Counter(); examples = collections.defaultdict(list); causes = collections.Counter()
houses = collections.Counter()
for job in sorted(root.glob("*/s7")):
    arm = job / "arms" / "T-E"
    cands = json.load(gzip.open(arm / "candidates.json.gz"))
    labels = json.load(gzip.open(arm / "labels.json.gz"))
    previous = {}
    for c_tick, l_tick in zip(cands, labels):
        assert c_tick["tick"] == l_tick["tick"]
        for row in c_tick["candidates"]:
            if row["type"] != "on_unlink":
                continue
            label = l_tick["labels"][row["candidate_id"]]
            key = row["edge_id"]
            now = (bool(label["positive"]), label["child_instance"], label["parent_instance"], label.get("cause"), c_tick["tick"])
            before = previous.get(key); previous[key] = now
            if before is None:
                continue
            total["transitions"] += 1
            if before[0] == now[0]:
                total["kept"] += 1; continue
            if before[1] != now[1]:
                kind = "child_drift"
            elif before[2] != now[2]:
                kind = "parent_drift"
            else:
                kind = "same_instances"
            total[kind] += 1; houses[(kind, job.parent.name)] += 1
            causes[(kind, before[3], now[3])] += 1
            if len(examples[kind]) < 4:
                examples[kind].append({"house": job.parent.name, "ticks": [before[4], now[4]], "label": [before[0], now[0]],
                                       "child": [before[1], now[1]], "parent": [before[2], now[2]], "cause": [before[3], now[3]]})
print(json.dumps({"counts": dict(total), "houses_per_kind": {k: sum(1 for (kk, _) in houses if kk == k) for k in ("child_drift", "parent_drift", "same_instances")},
                  "causes": {f"{k}: {a} -> {b}": n for (k, a, b), n in causes.most_common(12)}, "examples": examples}, indent=1))
