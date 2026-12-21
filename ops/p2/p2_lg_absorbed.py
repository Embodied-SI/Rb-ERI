#!/usr/bin/env python3
"""Read-only analysis of the objects a grouping arm absorbs (SAM 2.1, base level; exploratory).

A grouping arm of GR removes or joins masks before the frozen memory runs.  A drop or a join that puts two objects
in one mask leaves the smaller object without a mask of its own: the base-level trace classes that object-frame
``absorbed``.  This script reads the traces and the grouping plans that the GR steps wrote and changes none of
them.  No count of a registered report comes from here.

Subcommands
  objects  Per object-frame, compare an arm with the frozen control: which decision absorbed an object, which
           decisions repaired one (``pieces`` in the control, ``own`` in the arm), and how often each kind of
           decision is right.  A decision is right when both masks carry the same private label.
  cases    Pick absorbed objects per category, each with a matched correct decision, for the example cards.
  cards    Draw the cards.  Server only: frames are read through the frozen ``dea8c20`` readers.
  sweep    On the selection houses, group the pair tables at several thresholds and relation filters and count
           repaired and swallowed objects (open loop, private-level targets).
  export   Collect the JSON outputs of the steps above in one file.

Layout read by ``objects`` and ``cases``:
  <arm-jobs>/<house>/s7/cache/grouping.json.gz        the arm's drops and joins per tick
  <arm-jobs>/<house>/s7/trace_base/objects.json.gz    the arm's object-frames
  <frozen-jobs>/<house>/s7/trace_base/{objects,fragments,pairs}.json.gz    the control and the masks before grouping

Example (server paths; a copy with the same relative layout works as well):

  python -X utf8 ops/p2/p2_lg_absorbed.py objects --arm-jobs /root/autodl-tmp/p2-sam2-gr/jobs/L-G \
      --frozen-jobs /root/autodl-tmp/p2-sam2-st/jobs/p2_dev/sam2 --out /root/autodl-tmp/p2-sam2-lg/absorbed/L-G
  python -X utf8 ops/p2/p2_lg_absorbed.py sweep --pairs /root/autodl-tmp/p2-sam2-lg/pairs/select \
      --head /root/autodl-tmp/p2-sam2-lg/heads/s7.json --out /root/autodl-tmp/p2-sam2-lg/absorbed
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Iterator

HERE = Path(__file__).resolve()
SEED_DIR = "s7"                      # the memory seed of the GR runs
NO_PLAN = {"drops": [], "joins": []}
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99)
# sweep variants: the relations whose pairs may not be grouped
VARIANTS = {"all": (), "no_apart": ("apart",), "no_apart_touching": ("touching", "apart"),
            "nested_only": ("overlapping", "touching", "apart")}
# cases: name, absorbed type (None: any), absorber type, decision, relations
CATEGORIES = (
    ("chair_chair_apart", "Chair", "Chair", "join", ("apart",)),
    ("painting_painting_apart", "Painting", "Painting", "join", ("apart",)),
    ("pillow_bed_touching", "Pillow", "Bed", "join", ("touching", "overlapping")),
    ("painting_wall_touching", "Painting", "wall", "join", ("touching", "overlapping")),
    ("tvstand_tv_apart", "TVStand", "Television", "join", ("apart", "touching")),
    ("small_on_table_nested", None, "DiningTable", "drop", ("nested",)),
)
CASES_PER_CATEGORY = 3
CASES_SEED = 20261217


def table(path: Path) -> list[dict[str, Any]]:
    """The rows of a column-oriented gzip JSON table, as dicts."""
    with gzip.open(path) as handle:
        data = json.load(handle)
    return [dict(zip(data["columns"], row)) for row in data["rows"]]


def type_of(label: str | None) -> str | None:
    """``Chair|2|2|6`` -> ``Chair``."""
    return None if label is None else str(label).split("|")[0]


def size_bin(pixels: int) -> str:
    return "<1k" if pixels < 1000 else "1k-5k" if pixels < 5000 else "5k-20k" if pixels < 20000 else ">=20k"


def ratio_bin(ratio: float) -> str:
    return "r<0.2" if ratio < 0.2 else "r0.2-0.5" if ratio < 0.5 else "r>=0.5"


def cosine_bin(cosine: float) -> str:
    return "c<0.7" if cosine < 0.7 else "c0.7-0.8" if cosine < 0.8 else "c>=0.8"


def houses(arm_jobs: Path) -> list[str]:
    return sorted(p.name for p in Path(arm_jobs).iterdir() if (p / SEED_DIR / "trace_base").is_dir())


class House:
    """One house: the arm's object-frames and plan, the control's object-frames, and the masks before grouping."""

    def __init__(self, arm_jobs: Path, frozen_jobs: Path, name: str) -> None:
        arm = Path(arm_jobs) / name / SEED_DIR
        control = Path(frozen_jobs) / name / SEED_DIR / "trace_base"
        self.name = name
        self.arm_rows = table(arm / "trace_base/objects.json.gz")
        self.control_rows = table(control / "objects.json.gz")
        self.fragments = {(r["tick"], r["fragment"]): r for r in table(control / "fragments.json.gz")}
        self.pairs: dict[tuple[int, str, str], dict[str, Any]] = {}
        for r in table(control / "pairs.json.gz"):
            self.pairs[(r["tick"], r["small"], r["large"])] = self.pairs[(r["tick"], r["large"], r["small"])] = r
        with gzip.open(arm / "cache/grouping.json.gz") as handle:
            self.plan = {r["tick"]: r for r in json.load(handle)["rows"]}

    @staticmethod
    def by_frame(rows: list[dict[str, Any]], *, objects_only: bool) -> dict[tuple[int, str], dict[str, Any]]:
        return {(r["tick"], r["key"]): r for r in rows if not objects_only or r["scope"] == "object"}

    def label(self, tick: int, fragment: str) -> str | None:
        row = self.fragments.get((tick, fragment))
        return None if row is None else row["label"]

    def same_label(self, tick: int, a: str, b: str) -> bool:
        label = self.label(tick, a)
        return label is not None and label == self.label(tick, b)

    def relation(self, tick: int, a: str, b: str) -> tuple[str, dict[str, Any] | None]:
        """The pair's relation and its trace row; a pair the trace does not list counts as apart."""
        row = self.pairs.get((tick, a, b))
        return ("apart", None) if row is None else (row["relation"], row)

    def ranked(self, tick: int, members: list[str]) -> list[str]:
        """Members of a join, largest mask first (stable on ties)."""
        return sorted(members, key=lambda f: -self.fragments[(tick, f)]["pixels"])

    def decisions(self, tick: int) -> Iterator[tuple[str, str, str]]:
        """(decision, mask, other): every drop, and every join member against the join's largest mask."""
        plan = self.plan.get(tick, NO_PLAN)
        for drop in plan["drops"]:
            yield "drop", drop["fragment"], drop["into"]
        for join in plan["joins"]:
            first = self.ranked(tick, join["members"])[0]
            for member in join["members"]:
                if member != first:
                    yield "join", member, first

    def fate(self, tick: int, mask: str) -> tuple[str, str, str | None]:
        """What the plan did with one mask: (decision, mask, the mask it went into or was joined with)."""
        plan = self.plan.get(tick, NO_PLAN)
        drop = next((d for d in plan["drops"] if d["fragment"] == mask), None)
        if drop is not None:
            return "drop", mask, drop["into"]
        join = next((j for j in plan["joins"] if mask in j["members"]), None)
        if join is not None:
            ranked = self.ranked(tick, join["members"])
            return "join", mask, ranked[0] if ranked[0] != mask else ranked[1]
        return "kept", mask, None

    def repairing(self, tick: int, masks: list[str]) -> set[tuple[str, str]]:
        """The right decisions that touch an object's masks, as (decision, relation)."""
        plan = self.plan.get(tick, NO_PLAN)
        used = set()
        for mask in masks:
            drop = next((d for d in plan["drops"] if mask in (d["fragment"], d["into"])), None)
            if drop is not None:
                used.add(("drop", self.relation(tick, drop["fragment"], drop["into"])[0]))
            for join in plan["joins"]:
                if mask in join["members"]:
                    first, *rest = self.ranked(tick, join["members"])
                    used.update(("join", self.relation(tick, m, first)[0]) for m in rest
                                if self.label(tick, m) == self.label(tick, first))
        return used


def top(counter: collections.Counter, n: int = 25) -> list[list[Any]]:
    return [[list(k) if isinstance(k, tuple) else k, v] for k, v in counter.most_common(n)]


def right_wrong(counter: collections.Counter) -> list[dict[str, Any]]:
    """Counters keyed (..., right) -> rows with the right and wrong counts side by side."""
    keys = sorted({k[:-1] for k in counter})
    return [{"key": list(k), "right": counter[(*k, True)], "wrong": counter[(*k, False)]} for k in keys]


def cmd_objects(args: argparse.Namespace) -> int:
    count: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    events, lost = [], []
    names = houses(args.arm_jobs)
    for name in names:
        house = House(args.arm_jobs, args.frozen_jobs, name)
        arm = house.by_frame(house.arm_rows, objects_only=True)
        control = house.by_frame(house.control_rows, objects_only=True)

        # every decision of the plan
        for tick in house.plan:
            for how, mask, other in house.decisions(tick):
                right = house.same_label(tick, mask, other)
                relation, pair = house.relation(tick, mask, other)
                count["decisions"][(how, relation, right)] += 1
                if pair is not None:
                    count["bins"][(how, relation, ratio_bin(pair["ratio"]), cosine_bin(pair["cosine"]), right)] += 1

        # every object-frame present in both traces
        for key, after in arm.items():
            before = control.get(key)
            if before is None:
                continue
            tick = key[0]
            if after["mask_class"] == "absorbed" and before["mask_class"] != "absorbed":
                masks = before["masks"] or []
                fates = [house.fate(tick, m) for m in masks]
                count["newly_absorbed"][before["mask_class"]] += 1
                count["mechanism"]["+".join(sorted({f[0] for f in fates})) if masks else "no_mask_before"] += 1
                count["absorbed_type"][after["type"]] += 1
                count["absorbed_size"][size_bin(after["visible_px"])] += 1
                main = next((f for f in fates if f[0] != "kept"), None)
                if main is not None:
                    how, mask, other = main
                    relation, pair = house.relation(tick, mask, other)
                    other_label = house.label(tick, other)
                    count["mechanism_by_relation"][(how, relation)] += 1
                    count["type_pairs"][(after["type"], type_of(other_label))] += 1
                    count["absorber_type"][type_of(other_label)] += 1
                    events.append({
                        "ep": name, "tick": tick, "key": key[1], "type": after["type"], "px": after["visible_px"],
                        "prior": before["mask_class"], "how": how, "mask": mask, "other": other,
                        "other_label": other_label, "relation": relation,
                        "containment": pair and pair["containment"], "ratio": pair and pair["ratio"],
                        "cosine": pair and pair["cosine"], "absorber_label": after["absorber_label"],
                        "record_before": before["record_after"], "record_after": after["record_after"]})
            elif before["mask_class"] == "pieces" and after["mask_class"] == "own":
                used = house.repairing(tick, before["masks"] or [])
                count["repaired"][before["kind"]] += 1
                count["repairs_by_decisions"]["+".join(sorted(f"{a}:{b}" for a, b in used)) or "none"] += 1
            elif before["mask_class"] != after["mask_class"]:
                count["other_changes"][(before["mask_class"], after["mask_class"])] += 1

        # objects the control holds in a record at some tick and the arm never does
        def held(frames: dict) -> set[str]:
            return {k[1] for k, r in frames.items() if r["record_after"] in ("one", "several")}
        frames_all = collections.Counter(k[1] for k in arm)
        frames_absorbed = collections.Counter(k[1] for k, r in arm.items() if r["mask_class"] == "absorbed")
        for key in sorted(held(control) - held(arm)):
            lost.append({"ep": name, "key": key, "type": type_of(key), "frames": frames_all[key],
                         "absorbed_frames": frames_absorbed[key]})
            count["lost_types"][type_of(key)] += 1
        print(f"[absorbed] {name}: {len(events)} absorbed events so far", flush=True)

    summary = {
        "arm_jobs": Path(args.arm_jobs).name, "houses": len(names),
        "newly_absorbed": sum(count["newly_absorbed"].values()),
        "newly_absorbed_by_prior_class": dict(count["newly_absorbed"]),
        "repaired_pieces_to_own": sum(count["repaired"].values()), "repaired_by_kind": dict(count["repaired"]),
        "other_changes": top(count["other_changes"], 20),
        "mechanism": dict(count["mechanism"]), "mechanism_by_relation": top(count["mechanism_by_relation"], 20),
        "absorbed_type": top(count["absorbed_type"]), "absorber_type": top(count["absorber_type"]),
        "type_pairs": top(count["type_pairs"], 40), "absorbed_size": dict(count["absorbed_size"]),
        "repairs_by_decisions": top(count["repairs_by_decisions"], 30),
        "decisions": right_wrong(count["decisions"]),            # key: decision, relation
        "decision_bins": right_wrong(count["bins"]),             # key: decision, relation, pixel ratio, ReID cosine
        "lost_objects": len(lost), "lost_types": top(count["lost_types"], 30),
        "lost_absorbed_in_half_their_frames": sum(1 for x in lost if x["absorbed_frames"] >= 0.5 * x["frames"]),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "objects.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    (out / "events.json").write_text(json.dumps(events), encoding="utf-8", newline="\n")
    (out / "lost.json").write_text(json.dumps(lost, indent=0), encoding="utf-8", newline="\n")
    print(json.dumps({k: summary[k] for k in ("newly_absorbed", "repaired_pieces_to_own", "mechanism",
                                              "lost_objects", "decisions")}, indent=1))
    return 0


def cmd_cases(args: argparse.Namespace) -> int:
    rng = random.Random(CASES_SEED)
    events = json.loads(Path(args.events).read_text(encoding="utf-8"))
    # correct decisions that repaired their object, by (decision, relation, type)
    correct: dict[tuple[str, str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for name in houses(args.arm_jobs):
        house = House(args.arm_jobs, args.frozen_jobs, name)
        arm = house.by_frame(house.arm_rows, objects_only=False)
        control = house.by_frame(house.control_rows, objects_only=False)
        for tick in house.plan:
            for how, mask, other in house.decisions(tick):
                if not house.same_label(tick, mask, other):
                    continue
                label = house.label(tick, mask)
                before, after = control.get((tick, label)), arm.get((tick, label))
                if not before or not after or before["scope"] != "object":
                    continue
                if not (before["mask_class"] == "pieces" and after["mask_class"] == "own"):
                    continue
                relation, pair = house.relation(tick, mask, other)
                correct[(how, relation, before["type"])].append({
                    "ep": name, "tick": tick, "key": label, "type": before["type"], "px": before["visible_px"],
                    "mask": mask, "other": other, "how": how, "relation": relation,
                    "containment": pair and pair["containment"], "ratio": pair and pair["ratio"],
                    "cosine": pair and pair["cosine"]})
    cases = []
    for category, absorbed, absorber, how, relations in CATEGORIES:
        pool = [e for e in events if e["how"] == how and e["relation"] in relations
                and (absorbed is None or e["type"] == absorbed) and type_of(e["other_label"] or "") == absorber]
        objects = sorted({(e["ep"], e["key"]) for e in pool})
        for chosen in rng.sample(objects, min(CASES_PER_CATEGORY, len(objects))):
            failure = rng.choice([e for e in pool if (e["ep"], e["key"]) == chosen])
            match, level = None, None
            for key, text in (((how, failure["relation"], failure["type"]), "same decision, relation and type"),
                              ((how, failure["relation"], absorber), "same decision and relation, absorber's type")):
                same_house = [c for c in correct.get(key, []) if c["ep"] == failure["ep"]]
                if same_house or correct.get(key):
                    match = rng.choice(same_house or correct[key])
                    level = text + (", same house" if same_house else ", other house")
                    break
            cases.append({"category": category, "population": len(pool), "failure": failure, "match": match,
                          "match_level": level})
    Path(args.out).write_text(json.dumps(cases, indent=1), encoding="utf-8", newline="\n")
    print(len(cases), "cases;", dict(collections.Counter(c["match_level"] for c in cases)))
    return 0


def cmd_cards(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(HERE.parent))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    import p2_02f_job as f_job
    import p2_st_atlas as atlas

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    specs: dict[str, Any] = {}
    episodes: dict[str, Any] = {}

    def spec(ep: str) -> Any:
        if ep not in specs:
            specs[ep] = json.loads((Path(args.frozen_jobs) / ep / SEED_DIR / "trace_base/job_spec.json").read_text())
        return specs[ep]

    common = f_job.prepare_frozen(spec(cases[0]["failure"]["ep"]))

    def frame(ep: str, tick: int) -> Any:
        if ep not in episodes:
            episodes[ep] = atlas.Episode(common, spec(ep))
        return episodes[ep].frame(int(tick))

    def instance(fr: Any, key: str) -> Any:
        return fr["kid"] == fr["keys"].index(key) if key in fr["keys"] else np.zeros(fr["kid"].shape, bool)

    def number(value: float | None) -> str:
        return "-" if value is None else f"{value:.2f}"

    def card(axes: Any, case: dict[str, Any], failure: bool) -> None:
        fr = frame(case["ep"], case["tick"])
        ids, stack, rgb = fr["ids"], fr["masks"], fr["rgb"]
        mask, other = stack[ids.index(case["mask"])], stack[ids.index(case["other"])]
        obj = instance(fr, case["key"])
        absorber = instance(fr, case["other_label"]) if failure and case.get("other_label") else np.zeros_like(obj)
        union = mask | other
        rows, cols = np.nonzero(union | obj)
        pad = 25
        r0, r1 = max(0, rows.min() - pad), min(rgb.shape[0], rows.max() + pad)
        c0, c1 = max(0, cols.min() - pad), min(rgb.shape[1], cols.max() + pad)
        left, middle, right = axes
        name = type_of(case["key"])
        # left: the frame, the object (magenta) and its absorber (cyan)
        left.imshow(rgb)
        left.contour(obj.astype(float), levels=[0.5], colors=["#ff2bd6"], linewidths=1.4)
        if absorber.any():
            left.contour(absorber.astype(float), levels=[0.5], colors=["#00e5ff"], linewidths=1.0)
        left.add_patch(plt.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec="white", lw=0.8, ls="--"))
        left.set_title(f"{'FAILURE' if failure else 'CORRECT'}: {name} {'absorbed' if failure else 'repaired'}",
                       fontsize=9, loc="left")
        # middle: the two masks of the decision and the mask the arm made of them
        crop = (slice(r0, r1), slice(c0, c1))
        middle.imshow((rgb[crop] * 0.55).astype(np.uint8))
        for m, colour in ((mask, (1.0, 0.83, 0.0)), (other, (0.0, 0.9, 1.0))):
            overlay = np.zeros((*m[crop].shape, 4))
            overlay[m[crop]] = (*colour, 0.45)
            middle.imshow(overlay)
            middle.contour(m[crop].astype(float), levels=[0.5], colors=[colour], linewidths=1.0)
        middle.contour(union[crop].astype(float), levels=[0.5], colors=["white"], linewidths=1.2, linestyles="dashed")
        middle.contour(obj[crop].astype(float), levels=[0.5], colors=["#ff2bd6"], linewidths=1.2, linestyles="dotted")
        middle.set_title(f"yellow: mask of {name}, cyan: other mask, white: the arm's result", fontsize=7, loc="left")
        # right: the numbers of the decision
        def label(fragment: str) -> str:
            return str(fr["fragments"].get(fragment, {}).get("label"))[:28]
        lines = [f"{case['ep'][-5:]}  tick {case['tick']}", f"object: {case['key'][:40]}",
                 f"visible {case['px']} px", "",
                 f"decision: {case['how']} "
                 f"({'remove yellow into cyan' if case['how'] == 'drop' else 'join into one mask'})",
                 f"relation: {case['relation']}",
                 f"containment {number(case.get('containment'))}  ratio {number(case.get('ratio'))}",
                 f"ReID cosine {number(case.get('cosine'))}", "",
                 f"yellow {int(mask.sum())} px  label {label(case['mask'])}",
                 f"cyan   {int(other.sum())} px  label {label(case['other'])}", ""]
        if failure:
            lines += [f"frozen: {case['prior']}" + (" (one mask of its own)" if case["prior"] == "own" else ""),
                      "arm: absorbed (no mask left)", f"record after, frozen: {case['record_before']}",
                      f"record after, arm:    {case['record_after']}"]
        else:
            lines += ["frozen: pieces (several masks)", "arm: own (one mask)"]
        right.text(0, 1, "\n".join(lines), fontsize=7.2, family="monospace", va="top", transform=right.transAxes)
        for ax in axes:
            ax.set_xticks([]), ax.set_yticks([])
        right.axis("off")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for category in dict.fromkeys(c["category"] for c in cases):
        batch = [c for c in cases if c["category"] == category]
        fig, grid = plt.subplots(len(batch) * 2, 3, figsize=(12.5, 3.9 * len(batch) * 2), squeeze=False,
                                 gridspec_kw={"width_ratios": [1, 1, 0.95]})
        for i, case in enumerate(batch):
            card(grid[2 * i], case["failure"], True)
            if case["match"]:
                card(grid[2 * i + 1], case["match"], False)
                grid[2 * i + 1][2].text(0, 0.02, f"match: {case['match_level']}", fontsize=7,
                                        transform=grid[2 * i + 1][2].transAxes)
            else:
                for ax in grid[2 * i + 1]:
                    ax.axis("off")
        fig.suptitle(f"{category}: {batch[0]['population']} absorbed object-frames in this category (base level)",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"{category}.jpg", dpi=80, pil_kwargs={"quality": 85})
        plt.close(fig)
        print("[absorbed] wrote", category, flush=True)
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(Path(args.src)))
    import numpy as np

    from identity_revision import p2_lg_head as head_module, p2_lg_pairs as pairs_module

    payload = json.loads(Path(args.head).read_text(encoding="utf-8"))
    scorer = head_module.Scorer(payload)
    relations = pairs_module.RELATIONS
    px_small = pairs_module.FIELDS.index("pixels_small")
    px_large = pairs_module.FIELDS.index("pixels_large")
    thresholds = {f"{t}": t for t in THRESHOLDS}
    thresholds["calibrated"] = pairs_module.calibrated_threshold(payload["pos_weight"])

    frames = []
    for path in sorted(Path(args.pairs).glob("*/pairs.npz")):
        z = np.load(path)
        probability = scorer(z["x"])
        for f in np.unique(z["frame"]):
            s = z["frame"] == f
            frames.append({"p": probability[s], "y": z["y"][s], "rel": z["relation"][s],
                           "a": z["small"][s].astype(int), "b": z["large"][s].astype(int),
                           "px_a": z["x"][s, px_small], "px_b": z["x"][s, px_large]})
    print("[absorbed] frames", len(frames), "pairs", sum(len(f["y"]) for f in frames), flush=True)

    def linkage(n: int, a: Any, b: Any, probability: Any, threshold: float) -> list[list[int]]:
        """Average linkage on one frame's pair table, vectorised.

        Same rule as ``p2_lg_pairs.average_linkage`` (merge the two groups with the highest mean pair probability
        while that mean reaches the threshold); checked against it on 300 random frames (0 mismatches).
        """
        total = np.zeros((n, n))
        total[a, b] = probability
        total[b, a] = probability
        size = np.ones(n)
        alive = np.ones(n, bool)
        members = [[i] for i in range(n)]
        while alive.sum() >= 2:
            mean = total / np.outer(size, size)
            mean[~alive, :] = -1
            mean[:, ~alive] = -1
            np.fill_diagonal(mean, -1)
            g, h = divmod(int(np.argmax(mean)), n)
            if mean[g, h] < threshold:
                break
            total[g, :] += total[h, :]
            total[:, g] += total[:, h]
            total[g, g] = 0
            size[g] += size[h]
            alive[h] = False
            members[g] += members[h]
            members[h] = []
        return [m for m in members if len(m) >= 2]

    def objects_of(n: int, a: Any, b: Any, y: Any) -> list[int]:
        """Each mask's object, from the positive pairs (union-find root)."""
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i, j, positive in zip(a, b, y):
            if positive:
                parent[find(i)] = find(j)
        return [find(i) for i in range(n)]

    result = {}
    for variant, banned_names in VARIANTS.items():
        banned = [relations.index(r) for r in banned_names]
        for name, threshold in thresholds.items():
            decisions: collections.Counter = collections.Counter()
            objects: collections.Counter = collections.Counter()
            for fr in frames:
                a, b = fr["a"], fr["b"]
                n = int(max(a.max(), b.max())) + 1
                pixels = np.zeros(n)
                pixels[a], pixels[b] = fr["px_a"], fr["px_b"]
                probability = fr["p"].copy()
                if banned:
                    probability[np.isin(fr["rel"], banned)] = 0.0
                target = {}
                relation = {}
                for i, j, y, r in zip(a, b, fr["y"], fr["rel"]):
                    target[(int(i), int(j))] = target[(int(j), int(i))] = int(y)
                    relation[(int(i), int(j))] = relation[(int(j), int(i))] = int(r)
                # each grouped mask goes into its group's largest mask, the leader
                leader = {}
                for group in linkage(n, a, b, probability, threshold):
                    group = sorted((int(m) for m in group), key=lambda m: -pixels[m])
                    for m in group:
                        leader[m] = group[0]
                    for m in group[1:]:
                        key = (m, group[0])
                        decisions[(relations[relation[key]], "right" if target[key] else "wrong")] += 1
                owner = objects_of(n, a, b, fr["y"])
                masks_of = collections.defaultdict(list)
                for m in range(n):
                    masks_of[owner[m]].append(m)
                for obj, masks in masks_of.items():
                    kept = [owner[leader.get(m, m)] == obj for m in masks]     # the mask stays with its object
                    if len(masks) >= 2:
                        objects["multi"] += 1
                        if all(kept) and len({leader.get(m, m) for m in masks}) == 1:
                            objects["multi_repaired"] += 1
                        elif not any(kept):
                            objects["multi_swallowed"] += 1
                    else:
                        objects["single"] += 1
                        if not kept[0]:
                            objects["single_swallowed"] += 1
            result[f"{variant}@{name}"] = {
                "threshold": threshold, "banned_relations": list(banned_names),
                "decisions": {f"{r}:{v}": c for (r, v), c in sorted(decisions.items())}, "objects": dict(objects)}
            print(f"[absorbed] {variant}@{name}: repaired {objects['multi_repaired']} of {objects['multi']},"
                  f" single swallowed {objects['single_swallowed']} of {objects['single']},"
                  f" multi swallowed {objects['multi_swallowed']}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sweep.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "what": "absorbed-object analysis of the learned grouping (exploratory, read-only)",
        "script": "ops/p2/p2_lg_absorbed.py", "script_sha256": hashlib.sha256(HERE.read_bytes()).hexdigest(),
        "objects": {}}
    for item in args.objects:
        name, _, path = item.partition("=")
        payload["objects"][name] = json.loads(Path(path).read_text(encoding="utf-8"))
    for name in ("sweep", "cases"):
        path = getattr(args, name)
        if path:
            payload[name] = json.loads(Path(path).read_text(encoding="utf-8"))
    Path(args.export).write_text(json.dumps(payload, indent=1), encoding="utf-8", newline="\n")
    print("[absorbed] wrote", args.export)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def jobs(p: argparse.ArgumentParser) -> None:
        p.add_argument("--arm-jobs", required=True, type=Path, help="the arm's GR job directory, one house each")
        p.add_argument("--frozen-jobs", required=True, type=Path, help="the control's ST trace jobs, one house each")

    p = sub.add_parser("objects")
    jobs(p)
    p.add_argument("--out", required=True, type=Path, help="directory for objects.json, events.json, lost.json")
    p.set_defaults(run=cmd_objects)

    p = sub.add_parser("cases")
    jobs(p)
    p.add_argument("--events", required=True, type=Path, help="events.json of the objects step")
    p.add_argument("--out", required=True, type=Path, help="cases.json to write")
    p.set_defaults(run=cmd_cases)

    p = sub.add_parser("cards")
    p.add_argument("--frozen-jobs", required=True, type=Path)
    p.add_argument("--cases", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="directory for the JPEG cards")
    p.set_defaults(run=cmd_cards)

    p = sub.add_parser("sweep")
    p.add_argument("--src", type=Path, default=HERE.parents[2] / "src")
    p.add_argument("--pairs", required=True, type=Path, help="pair tables of the selection houses, <house>/pairs.npz")
    p.add_argument("--head", required=True, type=Path, help="the trained pair head (JSON)")
    p.add_argument("--out", required=True, type=Path, help="directory for sweep.json")
    p.set_defaults(run=cmd_sweep)

    p = sub.add_parser("export")
    p.add_argument("--objects", nargs="+", default=[], metavar="ARM=objects.json")
    p.add_argument("--sweep", type=Path)
    p.add_argument("--cases", type=Path)
    p.add_argument("--export", required=True, type=Path)
    p.set_defaults(run=cmd_export)

    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
