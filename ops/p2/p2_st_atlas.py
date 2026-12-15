#!/usr/bin/env python3
"""ST: the case atlas -- failure cases of each class with a matched correct case (exploratory; release of 2026-12-16).

Reads the finished trace jobs of ``p2_st.py run`` (their ``objects.json.gz`` and ``fragments.json.gz``) and, for the
sampled cases only, the cache frame, its masks, the public RGB frame and the private instance image, through the
frozen ``dea8c20`` readers.  Writes PNG sheets and ``atlas.json`` under --atlas-out; nothing else.  Pictures only: no
count of the report comes from here.

Cases.  In-scope object-frames of the houses named by --halves, in the classes of ``CLASSES`` (the mask classes of
``p2_st_trace``, and the ``own`` object-frames whose record stage is not one carrier).  Per class, --per-class cases
are drawn with ``random.Random(--seed)``: first distinct (house, object) groups from the sorted list, then one frame
of each.  A correct case is an object-frame of class ``own`` whose one mask was bound into the primary carrier and
that has one carrier after the tick.  The matched correct case of a failure is drawn, in this order of preference,
from the same house, type and size bin; the same type and size bin in any house of the halves; the same type.  The
match level is written on the card (``no correct case of this type`` when none exists).

Card.  Left: the RGB frame with the outline of the instance.  Middle: the masks that touch the instance (those
labelled with it, the absorber, and any mask holding at least ``SHOWN_MIN_SHARE`` of its pixels), numbered by
fragment.  Right: the mask stage, each shown mask (pixels, label, share of the instance it covers, atom, target
record and the target's majority), and the record classes before and after the tick.

Example (server):

  python -X utf8 ops/p2/p2_st_atlas.py --out /root/autodl-tmp/p2-sam2-st --atlas-out /root/autodl-tmp/p2-sam2-st/atlas_even \
      --halves even --per-class 8 --seed 20261216
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_02_job  # noqa: E402  (imports nothing from vsmt at module level)
import p2_02f_job as f_job  # noqa: E402

SHOWN_MIN_SHARE = 0.1
CARDS_PER_SHEET = 4
SIZE_BINS = ((400, "196-399"), (1600, "400-1599"), (6400, "1600-6399"), (None, "6400+"))
Row = Mapping[str, Any]
CLASSES: tuple[tuple[str, Callable[[Row], bool]], ...] = (
    ("pieces_near_duplicate", lambda r: r["mask_class"] == "pieces" and r["kind"] == "near_duplicate"),
    ("pieces_part_in_whole", lambda r: r["mask_class"] == "pieces" and r["kind"] == "part_in_whole"),
    ("pieces_separate", lambda r: r["mask_class"] == "pieces" and r["kind"] in ("overlapping", "touching", "apart")),
    ("partial", lambda r: r["mask_class"] == "partial"),
    ("absorbed_object", lambda r: r["mask_class"] == "absorbed" and r["absorber"] == "object"),
    ("absorbed_structure", lambda r: r["mask_class"] == "absorbed" and r["absorber"] in ("floor", "structural")),
    ("absorbed_unlabelled", lambda r: r["mask_class"] == "absorbed" and r["absorber"] == "unlabelled"),
    ("none", lambda r: r["mask_class"] == "none"),
    ("own_several_carriers", lambda r: r["mask_class"] == "own" and r["record_after"] == "several"),
    ("own_no_carrier", lambda r: r["mask_class"] == "own" and str(r["record_after"]).startswith("none")),
    ("own_bound_elsewhere", lambda r: r["mask_class"] == "own" and r["record_after"] == "one"
     and r["outcomes"] != "bind_primary"),
)


def is_correct(row: Row) -> bool:
    return row["mask_class"] == "own" and row["outcomes"] == "bind_primary" and row["record_after"] == "one"


def size_bin(pixels: int) -> str:
    return next(name for upper, name in SIZE_BINS if upper is None or pixels < upper)


def load_rows(common: Any, path: Path) -> list[dict[str, Any]]:
    body = common.load_json_gz(path)
    return [dict(zip(body["columns"], row)) for row in body["rows"]]


def draw_cases(rows_by_house: Mapping[str, list[dict[str, Any]]], *, per_class: int, seed: int) -> list[dict[str, Any]]:
    """The sampled failures, each with its matched correct case (or None)."""

    rng = random.Random(seed)
    correct: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for house, rows in sorted(rows_by_house.items()):
        for row in rows:
            if is_correct(row):
                for key in ((house, row["type"], size_bin(row["visible_px"])), (row["type"], size_bin(row["visible_px"])),
                            (row["type"],)):
                    correct.setdefault(key, []).append(row)
    cases = []
    for name, test in CLASSES:
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for house, rows in sorted(rows_by_house.items()):
            for row in rows:
                if test(row):
                    groups.setdefault((house, row["key"]), []).append(row)
        chosen = rng.sample(sorted(groups), min(per_class, len(groups)))
        for group in sorted(chosen):
            failure = rng.choice(groups[group])
            bin_name = size_bin(failure["visible_px"])
            match, level = None, "no correct case of this type"
            for key, text in (((group[0], failure["type"], bin_name), "same house, type and size bin"),
                              ((failure["type"], bin_name), "same type and size bin"),
                              ((failure["type"],), "same type")):
                if correct.get(key):
                    match, level = rng.choice(correct[key]), text
                    break
            cases.append({"class": name, "population": len(groups), "failure": failure, "match": match, "match_level": level})
    return cases


class Episode:
    """Random access to the frames of one episode through the frozen readers."""

    def __init__(self, common: Any, spec: Mapping[str, Any]) -> None:
        import lean_s2_04_evaluate_episode as s2_04

        self.common, self.s2_04, self.level = common, s2_04, str(spec.get("level", "private"))
        inputs = f_job.released_dev_inputs(common, spec)
        self.cache_dir, self.root, self.digests = inputs["cache_dir"], inputs["episode_root"], inputs["frame_digests"]
        self.paths = sorted(self.cache_dir.glob(f"*{s2_04.diag.cache_runner.FRAME_FILE_SUFFIX}"))
        if len(self.paths) != len(self.digests):
            raise RuntimeError(f"{self.cache_dir} has {len(self.paths)} frames, the history log {len(self.digests)}")
        fragments = load_rows(common, Path(spec["out"]) / "fragments.json.gz")
        self.fragments: dict[int, dict[str, dict[str, Any]]] = {}
        for row in fragments:
            self.fragments.setdefault(int(row["tick"]), {})[str(row["fragment"])] = row

    def frame(self, tick: int) -> dict[str, Any]:
        import numpy as np
        from PIL import Image

        from identity_revision import p2_st_trace as st
        from vsmt import lean_evaluation as ev

        index = tick - 1
        runner = self.s2_04.diag.cache_runner
        frame = runner.load_cache_frame(self.paths[index])
        if str(frame["frame_digest"]) != self.digests[index]:
            raise RuntimeError(f"cache frame {index} is not the history log's frame")
        masks = runner.read_masks_file(self.cache_dir / f"{index:04d}{runner.MASK_FILE_SUFFIX}")
        record, image = self.s2_04.load_private_frame(self.root, index)
        public = self.root / "public"
        public_record = self.common.load_json(public / f"{index:04d}.frame.json")
        with Image.open(public / public_record["rgb_path"]) as picture:
            rgb = np.asarray(picture.convert("RGB"), dtype=np.uint8)
        kid, keys = st.key_image(image, ev.object_of_label(record))
        if self.level == "base":
            kid, keys = st.merge_parts(kid, keys)
        return {"ids": [str(row["fragment_id"]) for row in frame["fragments"]],
                "masks": np.asarray(masks["masks"], dtype=bool), "rgb": rgb, "kid": kid, "keys": keys,
                "fragments": self.fragments.get(tick, {})}


def short(text: Any, width: int = 34) -> str:
    text = "-" if text is None else str(text)
    return text if len(text) <= width else text[: width - 1] + "~"


def draw_card(axes: Any, house: str, row: Row, frame: Mapping[str, Any], title: str) -> None:
    import numpy as np

    left, middle, right = axes
    rgb, kid, keys, stack = frame["rgb"], frame["kid"], frame["keys"], frame["masks"]
    here = kid == keys.index(row["key"]) if row["key"] in keys else np.zeros(kid.shape, dtype=bool)
    pixels = max(1, int(here.sum()))
    left.imshow(rgb, interpolation="nearest")
    left.contour(here.astype(float), levels=[0.5], colors=["#ff2bd6"], linewidths=1.6)
    left.set_title(short(title, 60), fontsize=8, loc="left")
    middle.imshow((rgb * 0.45).astype(np.uint8), interpolation="nearest")
    middle.contour(here.astype(float), levels=[0.5], colors=["#ff2bd6"], linewidths=1.0, linestyles="dotted")
    shown = [n for n, fragment_id in enumerate(frame["ids"])
             if fragment_id in row["masks"] or fragment_id == row["absorber_mask"]
             or float(np.logical_and(stack[n], here).sum()) / pixels >= SHOWN_MIN_SHARE]
    colours = ["#ffd400", "#00e5ff", "#7cff4f", "#ff8a00", "#b388ff", "#ff5252", "#40c4ff", "#eeff41"]
    lines = [f"{house[-11:]}  tick {row['tick']}", short(row["key"], 44), f"visible {row['visible_px']} px",
             f"mask: {row['mask_class']}" + (f" / {row['kind']}" if row["kind"] else "")
             + (f" / by {row['absorber']}" if row["absorber"] else ""),
             f"best cover {row['best_coverage']}  union {row['union_coverage']}  any mask {row['covered_by_any']}", ""]
    for slot, n in enumerate(shown):
        fragment_id = frame["ids"][n]
        colour = colours[slot % len(colours)]
        overlay = np.zeros((*kid.shape, 4))
        overlay[stack[n]] = (*[int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)], 0.38)
        middle.imshow(overlay, interpolation="nearest")
        middle.contour(stack[n].astype(float), levels=[0.5], colors=[colour], linewidths=1.2)
        ys, xs = np.nonzero(stack[n])
        number = fragment_id.rsplit(":", 1)[-1].lstrip("0") or "0"
        middle.text(float(xs.mean()), float(ys.mean()), number, color=colour, fontsize=9, weight="bold", ha="center",
                    va="center")
        item = frame["fragments"].get(fragment_id, {})
        share = float(np.logical_and(stack[n], here).sum()) / pixels
        own = "*" if fragment_id in row["masks"] else " "
        lines.append(f"{own}m{number} {int(stack[n].sum())}px on-obj {share:.2f} {short(item.get('label'), 26)}")
        lines.append(f"    {item.get('atom') or 'none'} -> {short(item.get('entity'), 14)} "
                     f"[{short(item.get('target_majority'), 22)}] {item.get('outcome')}")
    lines += ["", f"record before: {row['record_before']}", f"record after:  {row['record_after']} "
                                                             f"(live carriers {row['live_carriers']})",
              "* = mask labelled with this object"]
    right.text(0.0, 1.0, "\n".join(lines), fontsize=6.6, family="monospace", va="top", ha="left", transform=right.transAxes)
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    right.axis("off")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, help="the ST output root of p2_st.py run")
    parser.add_argument("--atlas-out", required=True)
    parser.add_argument("--halves", choices=("even", "odd", "both"), required=True)
    parser.add_argument("--episode", action="append", help="draw from these houses only (repeatable; a dry check)")
    parser.add_argument("--level", choices=("private", "base"), default="private")
    parser.add_argument("--per-class", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args(argv)
    specs = sorted((json.loads(path.read_text(encoding="utf-8")) for path in Path(args.out).glob(f"jobs/p2_dev/sam2/*/s7/{'trace' if args.level == 'private' else 'trace_base'}/job_spec.json")),
                   key=lambda spec: spec["episode_id"])
    if not specs:
        print("[p2-st atlas] no trace job under --out", flush=True)
        return 1
    common = f_job.prepare_frozen(specs[0])
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wanted = {"even": (0,), "odd": (1,), "both": (0, 1)}[args.halves]
    chosen = {spec["episode_id"]: spec for position, spec in enumerate(specs) if position % 2 in wanted}
    if args.episode:
        chosen = {spec["episode_id"]: spec for spec in specs if spec["episode_id"] in set(args.episode)}
    rows_by_house = {}
    for house, spec in chosen.items():
        receipt = common.load_json(Path(spec["out"]) / p2_02_job.RECEIPT_FILE)
        if receipt.get("status") != "succeeded":
            print(f"[p2-st atlas] {house}: the trace job did not succeed", flush=True)
            return 1
        rows_by_house[house] = [row for row in load_rows(common, Path(spec["out"]) / "objects.json.gz")
                                if row["scope"] == "object"]
    cases = draw_cases(rows_by_house, per_class=args.per_class, seed=args.seed)
    house_of = {id(row): house for house, rows in rows_by_house.items() for row in rows}
    episodes: dict[str, Episode] = {}

    def frame_of(row: Row) -> tuple[str, dict[str, Any]]:
        house = house_of[id(row)]
        if house not in episodes:
            episodes[house] = Episode(common, chosen[house])
        return house, episodes[house].frame(int(row["tick"]))

    out = Path(args.atlas_out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for name, _ in CLASSES:
        members = [case for case in cases if case["class"] == name]
        for sheet in range(0, len(members), CARDS_PER_SHEET):
            batch = members[sheet:sheet + CARDS_PER_SHEET]
            figure, grid = plt.subplots(len(batch) * 2, 3, figsize=(13.5, 4.3 * len(batch) * 2), squeeze=False,
                                        gridspec_kw={"width_ratios": [1, 1, 1.15]})
            for slot, case in enumerate(batch):
                house, frame = frame_of(case["failure"])
                draw_card(grid[slot * 2], house, case["failure"], frame,
                          f"FAILURE {name} ({case['population']} objects in this class)")
                if case["match"] is None:
                    for axis in grid[slot * 2 + 1]:
                        axis.axis("off")
                    grid[slot * 2 + 1][0].text(0.0, 0.5, case["match_level"], fontsize=9)
                else:
                    match_house, match_frame = frame_of(case["match"])
                    draw_card(grid[slot * 2 + 1], match_house, case["match"], match_frame,
                              f"CORRECT ({case['match_level']})")
                index.append({"class": name, "sheet": sheet // CARDS_PER_SHEET + 1, "house": house,
                              "failure": {k: case["failure"][k] for k in ("tick", "key", "visible_px", "mask_class", "kind",
                                                                         "absorber", "outcomes", "record_after")},
                              "match_level": case["match_level"],
                              "match": None if case["match"] is None else {
                                  "house": house_of[id(case["match"])], "tick": case["match"]["tick"],
                                  "key": case["match"]["key"], "visible_px": case["match"]["visible_px"]}})
            figure.tight_layout()
            target = out / f"{name}_{sheet // CARDS_PER_SHEET + 1}.png"
            figure.savefig(target, dpi=85)
            plt.close(figure)
            print(f"[p2-st atlas] wrote {target}", flush=True)
    common.write_json(out / "atlas.json", {"halves": args.halves, "seed": args.seed, "per_class": args.per_class,
                                           "houses": sorted(chosen), "cases": index})
    return 0


if __name__ == "__main__":
    sys.exit(main())
