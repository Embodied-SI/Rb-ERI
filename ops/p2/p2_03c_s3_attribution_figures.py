#!/usr/bin/env python3
"""P2-S3 CR: the figures of the attribution reading (``p2_03c_s3_attribution.py``), as PNG files.

Reads the attribution JSON and the S-sel-t1 export of one front end and draws seven figures.  It computes
nothing beyond sums, means and one least-squares line over the houses; every curve and count is in the JSON.

Example::

  python p2_03c_s3_attribution_figures.py --attribution results/p2_03c_s3_attribution_sam2_0c6977a.json \
      --export results/p2_03c_s3_s_sel_t1_sam2_0c6977a.json --out docs/reviews/figures/p2_s3_attribution_sam2 --lang en
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ARMS = ("frozen", "T_CR", "t0", "t1")
ARM_LABEL = {"frozen": "frozen", "T_CR": "T-CR (teacher)", "t0": "CR, t0 heads", "t1": "CR, t1 heads"}
ARM_COLOR = {"frozen": "#8a8a8a", "T_CR": "#1b7837", "t0": "#d6912b", "t1": "#2166ac"}
STATE_LABEL = {"r0": "r0: teacher acts (selection houses)", "sel": "sel: t0 heads act (selection houses)",
               "sel_t1": "sel_t1: t1 heads act (rows it refused)", "train_r0": "train_r0: teacher acts (training houses)",
               "train_r1": "train_r1: t0 heads act (training houses)"}
STATE_COLOR = {"r0": "#1b7837", "sel": "#2166ac", "sel_t1": "#b2182b", "train_r0": "#7fbf7b", "train_r1": "#92c5de"}
FAMILIES = ("registered", "F", "G")
TITLES = {
    "en": {
        "outcome": "1. Outcome: IDF1 gain of CR over frozen per selection house, against the teacher's gain and half of it",
        "edits": "2. The closed loop: executed edits, positive share of the accepted rows, gain and cost per SPLIT",
        "ranking": "3. Ranking of the rows: precision-recall on seen houses (train_r1), unseen houses (sel), teacher states (r0)",
        "scores": "4. Scores of positive and negative rows (SPLIT head)",
        "thresholds": "5. t1 SPLIT head: precision and recall by threshold, and calibration on each kind of state",
        "families": "6. SPLIT families: where the positives are and how the t1 head does on each",
        "columns": "7. Each SPLIT column alone: AUC on teacher states (r0) and on t0-head states (sel); red = opposite direction",
    },
    "zh": {
        "outcome": "1. 结果：每个选择屋上 CR 相对 frozen 的 IDF1 增益，对照教师增益及其一半",
        "edits": "2. 闭环里做了什么：执行的编辑数、接受行的正例占比、每次 SPLIT 的得与失",
        "ranking": "3. 对行的排序：precision-recall 曲线（见过的屋 train_r1、没见过的屋 sel、教师状态 r0）",
        "scores": "4. 正例行与负例行的得分分布（SPLIT head）",
        "thresholds": "5. t1 SPLIT head：阈值与精确率、召回，以及在不同状态上的校准",
        "families": "6. SPLIT 三个族：正例在哪里，t1 head 在各族上的表现",
        "columns": "7. 单列的区分力：同一列在教师状态（r0）与 t0 head 状态（sel）上的 AUC，红线表示方向相反",
    },
}


def save(fig, out: Path, name: str, title: str) -> None:
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)


def fig_outcome(att: dict, export: dict, out: Path, title: str) -> None:
    houses = sorted(export["per_house"])
    value = {arm: np.array([export["per_house"][h][arm]["idf1"] for h in houses]) for arm in ARMS}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    gain = value["T_CR"] - value["frozen"]
    for arm in ("t0", "t1"):
        ax.scatter(gain, value[arm] - value["frozen"], s=28, color=ARM_COLOR[arm], alpha=0.8,
                   label=f"{ARM_LABEL[arm]}: mean {np.mean(value[arm] - value['frozen']):+.4f}")
    top = float(gain.max()) * 1.05
    ax.plot([0, top], [0, top], color=ARM_COLOR["T_CR"], lw=1, label="teacher's gain (y = x)")
    ax.plot([0, top], [0, top / 2], color="k", lw=1, ls="--", label="needed: half of it")
    ax.axhline(0, color="#8a8a8a", lw=0.8)
    ax.set_xlabel("T-CR minus frozen, IDF1, per house")
    ax.set_ylabel("CR minus frozen, IDF1, per house")
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[1]
    metrics = ("idf1", "b3_precision", "b3_recall", "node_f1")
    width = 0.2
    for k, arm in enumerate(ARMS):
        heights = [export["mean_metrics"][arm][m] for m in metrics]
        bars = ax.bar(np.arange(len(metrics)) + (k - 1.5) * width, heights, width, color=ARM_COLOR[arm], label=ARM_LABEL[arm])
        for bar, h in zip(bars, heights):
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(["IDF1", "B³ precision", "B³ recall", "node F1"])
    ax.set_ylim(0.45, 1.02)
    ax.set_ylabel("mean over 47 houses")
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    save(fig, out, "1_outcome", title)


def fig_edits(att: dict, export: dict, out: Path, title: str) -> None:
    houses = sorted(att["houses"])
    total = {arm: {key: sum(att["houses"][h][arm][key] for h in houses)
                   for key in ("splits", "merges")} for arm in ARMS}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    ax = axes[0]
    width = 0.25
    for k, arm in enumerate(("T_CR", "t0", "t1")):
        heights = [total[arm]["splits"], total[arm]["merges"]]
        bars = ax.bar(np.arange(2) + (k - 1) * width, heights, width, color=ARM_COLOR[arm], label=ARM_LABEL[arm])
        for bar, h in zip(bars, heights):
            ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:,}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels(["executed SPLIT", "executed MERGE"])
    ax.set_ylabel("edits over 47 houses")
    ax.set_title("executed edits", fontsize=10)
    ax.legend(fontsize=8)
    ax = axes[1]
    names = list(export["agreement"]["t1"])
    for k, arm in enumerate(("t0", "t1")):
        good = np.array([export["agreement"][arm][n]["accepted_positive"] for n in names])
        bad = np.array([export["agreement"][arm][n]["false_accept"] for n in names])
        x = np.arange(len(names)) + (k - 0.5) * 0.38
        ax.bar(x, good, 0.36, color=ARM_COLOR[arm], label=f"{ARM_LABEL[arm]}: teacher's label positive")
        ax.bar(x, bad, 0.36, bottom=good, color=ARM_COLOR[arm], alpha=0.35, hatch="//", label=f"{ARM_LABEL[arm]}: not positive")
        for xi, g, b in zip(x, good, bad):
            ax.text(xi, g + b, f"{g / max(g + b, 1):.0%}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels([n.replace(":", "\n") for n in names], fontsize=8)
    ax.set_ylabel("accepted rows (label: share positive)")
    ax.set_title("accepted rows by family", fontsize=10)
    ax.legend(fontsize=7)
    ax = axes[2]
    # mean change of B3 precision and recall against frozen, and the same per 1,000 executed SPLIT
    base = export["mean_metrics"]["frozen"]
    for k, arm in enumerate(("T_CR", "t0", "t1")):
        change = [export["mean_metrics"][arm][m] - base[m] for m in ("b3_precision", "b3_recall")]
        bars = ax.bar(np.arange(2) + (k - 1) * width, change, width, color=ARM_COLOR[arm], label=ARM_LABEL[arm])
        for bar, value in zip(bars, change):
            per = 1000.0 * value / max(total[arm]["splits"], 1)
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:+.3f}\n({per:+.3f})", ha="center",
                    va="bottom" if value >= 0 else "top", fontsize=7)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels(["B³ precision", "B³ recall"])
    ax.set_ylabel("mean change against frozen (in brackets: per 1,000 executed SPLIT)")
    ax.set_title("gain and cost of the edits", fontsize=10)
    ax.margins(y=0.2)
    ax.legend(fontsize=8)
    save(fig, out, "2_edits", title)


def fig_ranking(att: dict, out: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
    for ax, head in zip(axes, ("split", "merge")):
        for name, style in (("t1", "-"), ("t0", ":")):
            for state in ("train_r1", "sel", "sel_t1", "r0"):
                cell = att["scores"][name][head][state]
                if not cell.get("curve", {}).get("recall"):
                    continue
                ax.plot(cell["curve"]["recall"], cell["curve"]["precision"], style, color=STATE_COLOR[state], lw=1.8 if name == "t1" else 1.2,
                        label=f"{name} heads on {state} (AUC {cell.get('auc', float('nan')):.2f}, AP {cell.get('average_precision', float('nan')):.2f})")
                at = cell["at_0.5"]
                if name == "t1" and at["accepted"]:
                    ax.plot(at["accepted_positive"] / cell["positives"], at["accepted_positive"] / at["accepted"], "o", color=STATE_COLOR[state],
                            markeredgecolor="k", ms=7)
        ax.axhline(0.8, color="k", lw=0.8, ls="--")
        ax.text(0.99, 0.81, "precision 0.8", ha="right", va="bottom", fontsize=8)
        ax.set_xscale("log")
        ax.set_xlim(0.005, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("row recall (log scale)")
        ax.set_title(f"{head.upper()} head   (solid t1, dotted t0; dot = acting threshold 0.5)", fontsize=10)
        ax.legend(fontsize=7, loc="upper right")
    axes[0].set_ylabel("precision")
    save(fig, out, "3_ranking", title)


def fig_scores(att: dict, out: Path, title: str) -> None:
    bins = att["bins"]
    centres = (np.arange(bins) + 0.5) / bins
    panels = (("t1", "sel"), ("t1", "r0"), ("t0", "r0"))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (name, state) in zip(axes, panels):
        cell = att["scores"][name]["split"][state]
        negative, positive = np.array(cell["histogram"]["negative"]), np.array(cell["histogram"]["positive"])
        ax.bar(centres, negative, 1 / bins, color="#8a8a8a", alpha=0.7, label=f"negative rows ({negative.sum():,})")
        ax.bar(centres, positive, 1 / bins, color="#b2182b", alpha=0.7, label=f"positive rows ({positive.sum():,})")
        ax.axvline(0.5, color="k", lw=0.8, ls="--")
        ax.set_yscale("log")
        at = cell["at_0.5"]
        ax.set_title(f"{name} SPLIT head on {state}: above 0.5, {at['accepted']:,} rows, "
                     f"{at['accepted_positive'] / max(at['accepted'], 1):.0%} positive", fontsize=9)
        ax.set_xlabel("score")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("rows (log scale)")
    save(fig, out, "4_scores", title)


def fig_thresholds(att: dict, out: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax, ax2 = axes[0], axes[1]
    for state in ("train_r1", "sel", "sel_t1", "r0"):
        cell = att["scores"]["t1"]["split"][state]
        ts = sorted(cell["thresholds"], key=float)
        accepted = np.array([cell["thresholds"][t]["accepted"] for t in ts], dtype=float)
        good = np.array([cell["thresholds"][t]["accepted_positive"] for t in ts], dtype=float)
        ax.plot([float(t) for t in ts], good / np.maximum(accepted, 1), "o-", color=STATE_COLOR[state], label=state)
        ax2.plot([float(t) for t in ts], good / cell["positives"], "o-", color=STATE_COLOR[state], label=state)
    ax.axhline(0.8, color="k", lw=0.8, ls="--")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("threshold on the t1 SPLIT score")
    ax.set_ylabel("precision of the rows above it")
    ax.legend(fontsize=8)
    ax2.set_yscale("log")
    ax2.set_xlabel("threshold on the t1 SPLIT score")
    ax2.set_ylabel("row recall (log scale)")
    ax2.legend(fontsize=8)
    ax = axes[2]
    for state in ("train_r1", "sel", "r0"):
        table = [row for row in att["scores"]["t1"]["split"][state]["calibration"] if row["rows"]]
        ax.plot([row["mean_score"] for row in table], [row["positive_share"] for row in table], "o-", color=STATE_COLOR[state], label=state)
    ax.plot([0, 1], [0, 1], color="k", lw=0.8, ls="--")
    ax.set_xlabel("mean score in the bin")
    ax.set_ylabel("share of positive rows in the bin")
    ax.set_title("calibration (on the diagonal: score = share positive)", fontsize=9)
    ax.legend(fontsize=8)
    save(fig, out, "5_thresholds", title)


def fig_families(att: dict, export: dict, out: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axes[0]
    states = ("r0", "sel", "sel_t1")
    for k, family in enumerate(FAMILIES):
        share = [att["columns"]["split"][s]["families"][family]["positives"] / max(att["columns"]["split"][s]["families"][family]["rows"], 1)
                 for s in states]
        bars = ax.bar(np.arange(len(states)) + (k - 1) * 0.27, share, 0.27, label=family)
        for bar, s in zip(bars, states):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{att['columns']['split'][s]['families'][family]['positives']:,}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(np.arange(len(states)))
    ax.set_xticklabels(states)
    ax.set_ylabel("share of positive rows (label: positive rows)")
    ax.set_title("positives per family and row set", fontsize=9)
    ax.legend(fontsize=8)
    ax = axes[1]
    for family, style in zip(FAMILIES, ("-", "--", ":")):
        for state in ("sel", "r0"):
            cell = att["scores"]["t1"]["split"][state].get("families", {}).get(family)
            if cell and cell.get("curve", {}).get("recall"):
                ax.plot(cell["curve"]["recall"], cell["curve"]["precision"], style, color=STATE_COLOR[state],
                        label=f"{family} on {state} (AP {cell.get('average_precision', float('nan')):.2f})")
    ax.axhline(0.8, color="k", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlim(0.005, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("row recall within the family (log scale)")
    ax.set_ylabel("precision")
    ax.set_title("t1 SPLIT head per family", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[2]
    names = [n for n in export["agreement"]["t1"] if n.endswith("split")]
    for k, arm in enumerate(("t0", "t1")):
        entry = [export["agreement"][arm][n] for n in names]
        precision = [e["accepted_positive"] / max(e["accepted"], 1) for e in entry]
        bars = ax.bar(np.arange(len(names)) + (k - 0.5) * 0.38, precision, 0.36, color=ARM_COLOR[arm], label=ARM_LABEL[arm])
        for bar, e in zip(bars, entry):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{e['accepted']:,}", ha="center", va="bottom", fontsize=8)
    ax.axhline(0.8, color="k", lw=0.8, ls="--")
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels([n.split(":")[0] for n in names])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("share positive of the accepted rows (label: accepted)")
    ax.set_title("closed loop, per family", fontsize=9)
    ax.legend(fontsize=8)
    save(fig, out, "6_families", title)


def fig_columns(att: dict, out: Path, title: str) -> None:
    table = att["columns"]["split"]
    names = [n for n in table["r0"]["columns"] if "auc" in table["r0"]["columns"][n] and "auc" in table["sel"]["columns"][n]]
    names.sort(key=lambda n: table["sel"]["columns"][n]["auc"])
    fig, ax = plt.subplots(figsize=(10, 0.32 * len(names) + 1.8))
    y = np.arange(len(names))
    for state, marker in (("r0", "s"), ("sel", "o"), ("train_r1", "x")):
        ax.plot([table[state]["columns"][n].get("auc", np.nan) for n in names], y, marker, color=STATE_COLOR[state], ms=6, label=state)
    for k, n in enumerate(names):
        a, b = table["r0"]["columns"][n]["auc"], table["sel"]["columns"][n]["auc"]
        ax.plot([a, b], [k, k], color="#b2182b" if (a - 0.5) * (b - 0.5) < 0 else "#bdbdbd", lw=1.5 if (a - 0.5) * (b - 0.5) < 0 else 0.8, zorder=0)
    ax.axvline(0.5, color="k", lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("AUC of the column alone (0.5 = no information; red bar = opposite meaning on r0 and sel)")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, out, "7_columns", title)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--attribution", required=True)
    parser.add_argument("--export", required=True, help="the S-sel-t1 export of the same front end")
    parser.add_argument("--out", required=True, help="directory of the PNG files")
    parser.add_argument("--lang", choices=sorted(TITLES), default="en", help="language of the figure titles")
    args = parser.parse_args(argv)
    if args.lang == "zh":
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
    att = json.loads(Path(args.attribution).read_text(encoding="utf-8"))
    export = json.loads(Path(args.export).read_text(encoding="utf-8"))
    out, titles = Path(args.out), TITLES[args.lang]
    fig_outcome(att, export, out, titles["outcome"])
    fig_edits(att, export, out, titles["edits"])
    fig_ranking(att, out, titles["ranking"])
    fig_scores(att, out, titles["scores"])
    fig_thresholds(att, out, titles["thresholds"])
    fig_families(att, export, out, titles["families"])
    fig_columns(att, out, titles["columns"])
    print(f"wrote 7 figures to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
