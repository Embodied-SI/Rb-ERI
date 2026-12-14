"""Comparison of the one-house trial jobs with the stored frozen and T-CR jobs (exploration of 2026-12-14)."""
import collections, gzip, hashlib, json, os, sys
J = "/root/autodl-tmp/p2_runs/p2-03b/jobs"; E = "procthor10k-0.1.2-train-00086"
T = "/root/autodl-tmp/p2-03c-2/s3/together_trial"
JOBS = {"frozen": f"{J}/p2_02i/sam2/p2_dev/{E}/s7/observe", "T_CR_stored": f"{J}/p2_03c_s3_r0/sam2/train/{E}/s7/T_CR-b",
        "registered": f"{T}/registered", "together_near": f"{T}/together_near", "together": f"{T}/together"}

def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()

def gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)

def read(name, d):
    if not os.path.isfile(f"{d}/receipt.json"):
        return {"status": "no receipt"}
    receipt = json.load(open(f"{d}/receipt.json"))
    out = {"status": receipt["status"], "run_seconds": receipt.get("run_seconds"), "peak_rss_mib": receipt.get("peak_rss_mib"),
           "candidates": receipt.get("candidates"), "trial": receipt.get("trial"), "error": receipt.get("error")}
    if receipt["status"] != "succeeded":
        return out
    job = json.load(open(f"{d}/p2_job.json")); a = job["analysis"]; fp = job["first_paper"]; fr = a["fragmentation"]
    out.update({
        "p2_job_sha256": sha(f"{d}/p2_job.json"), "final_memory_digest": fp["final_memory_digest"],
        "idf1": a["idf1"]["idf1"], "idtp": a["idf1"]["idtp"], "b3_precision": a["b_cubed"]["precision"], "b3_recall": a["b_cubed"]["recall"],
        "node_f1": fp["report"]["node_prf1"]["node_f1"], "node_precision": fp["report"]["node_prf1"]["node_precision"],
        "node_recall": fp["report"]["node_prf1"]["node_recall"], "node_predicted": fp["report"]["node_prf1"]["predicted"],
        "node_f1_iou": fp["report"]["node_prf1_iou"]["node_f1"],
        "final_entities_by_state": fp["final_entities_by_state"],
        "instances": fr["instances_in_memory"], "fragmented_instances": fr["fragmented_instances"], "extra_lineages": fr["extra_lineages"],
        "extra_lineages_by_subtype": fr["extra_lineages_by_subtype"], "records_per_instance_mean": fr["records_per_instance_mean"],
        "records_per_instance_max": fr["records_per_instance_max"], "births_by_subtype": fr["births_by_subtype"],
        "conflated_records": a["conflation"]["records"], "minority_evidence": a["conflation"]["minority_evidence"],
        "identity_continuity": fp["report"].get("identity_continuity"), "false_retract_rate": fp["report"].get("false_retract_rate")})
    obs = job.get("observer") or {}
    if "summary" in obs:
        s = obs["summary"]; c = s["counts"]
        out.update({"rows_merge": c.get("rows:registered:merge"), "positive_merge": c.get("positive:registered:merge"),
                    "executed": s["executed"], "second_pass_merges": c.get("second_pass_merges"),
                    "journal_symptoms": obs["journal"].get("symptoms"),
                    "merge_needed_record_ticks": s["recall_miss"].get("all:merge_needed"),
                    "merge_recall_miss_record_ticks": s["recall_miss"].get("all:merge_recall_miss"),
                    "merge_misses": s.get("merge_misses"), "splits": c.get("splits"), "veto": s.get("veto"), "repair_ticks": s["repair_ticks"]})
        decisions = gz(f"{d}/decisions.json.gz")
        merges = [(int(p["tick"]), cid.split("|")[2], cid.split("|")[3]) for p in decisions for cid in p["executed"] if cid.split("|")[1] == "merge"]
        per_survivor = collections.Counter(older for _, older, _ in merges)
        out["executed_merges_first_pass_listed"] = len(merges)
        out["merge_ticks"] = len({t for t, _, _ in merges})
        out["survivors"] = len(per_survivor)
        out["merges_per_survivor_histogram"] = dict(sorted(collections.Counter(per_survivor.values()).items()))
        out["merges_per_survivor_max"] = max(per_survivor.values()) if per_survivor else 0
        out["decisions_sha256"] = hashlib.sha256(json.dumps([[p["tick"], p["accepted"], p["executed"]] for p in decisions], sort_keys=True).encode()).hexdigest()
    return out

table = {name: read(name, d) for name, d in JOBS.items()}
check = None
if table["registered"].get("status") == "succeeded":
    a, b = table["registered"], table["T_CR_stored"]
    check = {name: a[name] == b[name] for name in ("final_memory_digest", "idf1", "node_f1", "decisions_sha256", "extra_lineages", "rows_merge")}
    check["passed"] = all(check.values())
out = {"schema_version": "p2-03c-s3-together-trial-v1", "episode_id": E, "front_end": "sam2", "seed": 7, "jobs": JOBS,
       "integrity_registered_equals_stored_T_CR": check, "table": table,
       "script_sha256": sha("/root/autodl-tmp/p2-03c-2/s3/p2_03c_s3_together_trial_job.py")}
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], "w"), indent=1, sort_keys=True)
print("check", check)
keys = ("status", "run_seconds", "idf1", "b3_precision", "b3_recall", "node_f1", "node_precision", "node_recall", "node_predicted", "node_f1_iou",
        "instances", "fragmented_instances", "extra_lineages", "extra_lineages_by_subtype", "records_per_instance_mean", "records_per_instance_max",
        "births_by_subtype", "conflated_records", "minority_evidence", "final_entities_by_state", "rows_merge", "positive_merge", "executed",
        "second_pass_merges", "journal_symptoms", "merge_needed_record_ticks", "merge_recall_miss_record_ticks", "merge_misses",
        "merge_ticks", "survivors", "merges_per_survivor_histogram", "merges_per_survivor_max", "trial", "candidates", "error")
for key in keys:
    print(key)
    for name in JOBS:
        value = table[name].get(key)
        print("   %-14s %s" % (name, round(value, 4) if isinstance(value, float) else value))
