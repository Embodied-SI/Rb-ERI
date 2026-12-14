#!/usr/bin/env python3
"""P2-S3 CR: sheets of the MERGE gallery (``p2_03c_s3_merge_gallery.py``), one PNG per kind of outcome.

Reads the manifest and the tiles the gallery wrote and lays the examples of each kind out as rows: the two tiles
and a caption with the counts of the manifest.  Record A is red, record B is blue.  Nothing else is read.

Example::

  python ops/p2/p2_03c_s3_merge_gallery_figures.py --gallery <pulled merge_gallery_sam2> \
      --out docs/reviews/figures/p2_s3_merge_gallery_sam2 --lang en
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import image as mpimg  # noqa: E402

KINDS = ("never_offered_shared_frame", "never_offered_apart", "offered_refused", "wrong_merge", "right_merge")
ROWS_PER_SHEET = 6
RED, BLUE = "#e62828", "#285aeb"

TEXT = {
    "en": {
        "title": {
            "never_offered_shared_frame": "1. Needed MERGE, never offered: the two records are seen in one frame ({n} of {needed})",
            "never_offered_apart": "2. Needed MERGE, never offered: no common frame ({n} of {needed})",
            "offered_refused": "3. Needed MERGE, offered, refused by the head ({n} of {needed})",
            "wrong_merge": "4. MERGE the head executed, label not positive ({n} of {executed} executed; {two} join two objects)",
            "right_merge": "5. MERGE the head executed, label positive ({n} of {executed} executed)",
        },
        "same": "Same object: {instance}", "house": "house {house}",
        "a": "A (red): {keys} fragments, ticks {first}-{last}; labels {labels}",
        "b": "B (blue): {keys} fragments, ticks {first}-{last}; labels {labels}",
        "shared": "seen together in {n} frames (tick {tick} shown: left the mask of A, right the mask of B)",
        "apart": "never in one frame; centroids {d} m apart (left A at tick {ta}, right B at tick {tb})",
        "views": "share {n} frames; centroids {d} m apart (left A at tick {ta}, right B at tick {tb})",
        "why_shared": "The generator pairs two records only if they never share a frame: no MERGE row exists.",
        "why_apart": "No row: the pair fails the cosine floor 0.6 or the 1 m centroid limit, or has no symptom.",
        "not_positive": "offered, but only at passes where the row's label was not yet positive",
        "refused": "offered with a positive label at {passes} passes; highest score {p:.3f} (acts at 0.5); cosine {c}, centroid distance {dist} m",
        "executed": "executed at tick {tick} with score {p:.3f}; symptoms {symptoms}{second}",
        "second": "; second pass (after a SPLIT)",
        "two": "Two different objects joined.", "scope": "One side has no in-scope majority (structure or unlabelled).",
        "right": "Both sides are the same object.",
    },
    "zh": {
        "title": {
            "never_offered_shared_frame": "1. 该合并却从未给出候选：两条记录在同一帧里同时出现（{n} / {needed}）",
            "never_offered_apart": "2. 该合并却从未给出候选：没有公共帧（{n} / {needed}）",
            "offered_refused": "3. 该合并、给出了候选、被头拒绝（{n} / {needed}）",
            "wrong_merge": "4. 头执行了但标签不为正的 MERGE（{n} / 已执行 {executed}；其中 {two} 次把两个物体并在一起）",
            "right_merge": "5. 头执行且标签为正的 MERGE（{n} / 已执行 {executed}）",
        },
        "same": "同一个物体：{instance}", "house": "房屋 {house}",
        "a": "A（红）：{keys} 个片段，tick {first}-{last}；标签 {labels}",
        "b": "B（蓝）：{keys} 个片段，tick {first}-{last}；标签 {labels}",
        "shared": "在 {n} 帧里同时出现（所示为 tick {tick}：左为 A 的掩码，右为 B 的掩码）",
        "apart": "从未同帧；质心相距 {d} m（左为 A 在 tick {ta}，右为 B 在 tick {tb}）",
        "views": "有 {n} 帧同帧；质心相距 {d} m（左为 A 在 tick {ta}，右为 B 在 tick {tb}）",
        "why_shared": "生成器只给“从未同帧”的两条记录配对：这一对没有 MERGE 行。",
        "why_apart": "没有行：这一对没过余弦下限 0.6 或 1 m 质心上限，或没有症状。",
        "not_positive": "给出过候选，但给出时该行的标签还不为正",
        "refused": "在 {passes} 次 pass 中以正标签给出；头的最高分 {p:.3f}（0.5 才执行）；余弦 {c}，质心距离 {dist} m",
        "executed": "在 tick {tick} 执行，分数 {p:.3f}；症状 {symptoms}{second}",
        "second": "；第二遍（SPLIT 之后）",
        "two": "把两个不同的物体并在了一起。", "scope": "有一侧没有范围内多数（结构件或无标签）。",
        "right": "两侧是同一个物体。",
    },
}


def short(labels: str) -> str:
    """Label counts with structure names cut to type and room (``wall|8|0.00|5.40|... x2`` -> ``wall|8 x2``)."""

    out = []
    for item in labels.split(", "):
        name, _, count = item.rpartition(" x")
        if name[:1].islower():
            name = "|".join(name.split("|")[:2])
        out.append(f"{name} x{count}" if count else item)
    return ", ".join(out)


def caption(example: dict[str, Any], words: dict[str, Any]) -> list[tuple[str, str]]:
    kind, a, b = example["kind"], example["a"], example["b"]
    lines: list[tuple[str, str]] = [(words["house"].format(house=example["house"].rsplit("-", 1)[-1]), "black")]
    if example.get("instance"):
        lines.append((words["same"].format(instance=example["instance"]), "black"))
    lines.append((words["a"].format(keys=a["keys"], first=a["first_tick"], last=a["last_tick"], labels=short(a["labels"])), RED))
    lines.append((words["b"].format(keys=b["keys"], first=b["first_tick"], last=b["last_tick"], labels=short(b["labels"])), BLUE))
    if example["same_frame_shown"]:
        lines.append((words["shared"].format(n=example["shared_frames"], tick=example["shown_ticks"][0]), "black"))
    else:
        lines.append((words["apart" if not example["shared_frames"] else "views"].format(
            d=example["centroid_distance_m"], n=example["shared_frames"], ta=example["shown_ticks"][0],
            tb=example["shown_ticks"][1]), "black"))
    if kind == "never_offered_shared_frame":
        lines.append((words["why_shared"], "black"))
    elif kind == "never_offered_apart":
        lines.append((words["why_apart"], "black"))
    elif kind == "offered_refused":
        r = example.get("refused")
        lines.append((words["refused"].format(passes=r["passes"], p=r["best_probability"], c=round(r["f_mean_cosine"], 2),
                                              dist=round(r["centroid_distance_m"], 2)) if r else words["not_positive"], "black"))
    elif kind in ("wrong_merge", "right_merge"):
        lines.append((words["executed"].format(tick=example["tick"], p=example["probability"],
                                               symptoms=", ".join(example["symptoms"] or ()),
                                               second=words["second"] if example.get("second_pass") else ""), "black"))
        lines.append((words["right"] if kind == "right_merge" else words["two"] if example.get("two_objects") else words["scope"],
                      "black"))
    return lines


def spread(examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The examples in turn over the houses, the joins of two objects first and an object type not yet shown before
    a repeated one."""

    def kind_of(example: dict[str, Any]) -> str:
        return (example.get("instance") or example["b"]["labels"]).split("|")[0]

    queues: dict[str, list[dict[str, Any]]] = {}
    for example in sorted(examples, key=lambda e: not e.get("two_objects")):
        queues.setdefault(example["house"], []).append(example)
    out: list[dict[str, Any]] = []
    shown: set[str] = set()
    while any(queues.values()):
        for house in sorted(queues):
            queue = queues[house]
            if not queue:
                continue
            pick = next((e for e in queue if kind_of(e) not in shown), queue[0])
            queue.remove(pick)
            shown.add(kind_of(pick))
            out.append(pick)
    return out


def sheet(examples: list[dict[str, Any]], title: str, gallery: Path, path: Path, words: dict[str, Any]) -> None:
    rows = len(examples)
    figure = plt.figure(figsize=(13.5, 3.1 * rows + 0.7), dpi=100)
    grid = figure.add_gridspec(rows, 3, width_ratios=(1, 1, 1.75), left=0.01, right=0.99, top=1 - 0.55 / (3.1 * rows + 0.7),
                               bottom=0.01, wspace=0.03, hspace=0.06)
    figure.suptitle(title, fontsize=13, x=0.01, ha="left", y=1 - 0.12 / (3.1 * rows + 0.7))
    for row, example in enumerate(examples):
        for column, name in enumerate(example["tiles"]):
            axis = figure.add_subplot(grid[row, column])
            axis.imshow(mpimg.imread(gallery / name))
            axis.set_xticks([])
            axis.set_yticks([])
        axis = figure.add_subplot(grid[row, 2])
        axis.axis("off")
        for position, (line, colour) in enumerate(caption(example, words)):
            axis.text(0.02, 0.92 - 0.135 * position, line, fontsize=10.5, color=colour, va="top", ha="left", wrap=True,
                      transform=axis.transAxes)
    figure.savefig(path)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gallery", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--lang", choices=sorted(TEXT), default="en")
    args = parser.parse_args(argv)
    if args.lang == "zh":
        matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
    words = TEXT[args.lang]
    gallery, out = Path(args.gallery), Path(args.out)
    manifest = json.loads((gallery / "manifest.json").read_text(encoding="utf-8"))
    totals = manifest["totals"]
    executed = totals.get("wrong_merge", 0) + totals.get("right_merge", 0)
    out.mkdir(parents=True, exist_ok=True)
    for number, kind in enumerate(KINDS, start=1):
        chosen = spread([e for e in manifest["examples"] if e["kind"] == kind])[:ROWS_PER_SHEET]
        if not chosen:
            continue
        title = words["title"][kind].format(n=totals.get(kind, 0), needed=totals.get("needed", 0), executed=executed,
                                            two=totals.get("wrong_merge_two_objects", 0))
        sheet(chosen, title, gallery, out / f"{number}_{kind}.png", words)
        print(f"wrote {out / f'{number}_{kind}.png'} ({len(chosen)} examples)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
