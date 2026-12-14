"""P2-04-1, Stage A (P2-04-P Section 5 item 7, "Evidence"): public pair evidence of each frame and its sums per
record pair.

Planned: reviewed by the user before any run (D-059).  A pure core on public inputs only: the frame's masks, the
executor fields of its fragments (box, pixel count, projected descriptor), its public surface points and the node
memory's transaction log.  No label, truth or future frame is read here.

Per frame (``PairEvidence.add_frame``).  A pair of the frame's fragments is kept as a contact row when

- its masks are ``nested``, ``overlapping`` or ``touching`` (the frozen rule of ``p2_03b_candidates.pair_relation``:
  nested at 0.9 of the smaller mask, touching by 4-neighbour contact), and
- its two boxes are within ``contact_max_gap_m`` of each other in 3D (largest separation over the three axes).  A
  mask contact across a depth edge, a mug in front of a far wall, is not kept.

A row holds, for fragments a and b: the relation; the contact length (pixel pairs, one of a and one of b, that are
4-neighbours); the overlap in pixels; the cosine of the two descriptors; the angle between the planes fitted to the
two fragments' surface points and the mean distance of each fragment's centre from the other's plane (None with
fewer than ``PLANE_MIN_POINTS`` points on either side); the 3D box gap.

The frame's NOOP atoms of the node memory's log record are kept as ``missed`` (``add_log_record``): the frozen
runner wrote one for a record whose place was in view while no fragment was bound to it.

Per record pair (``PairEvidence.table``).  Evidence is summed at a repair tick over the fragments each record owns
then (``owner``: evidence key -> record), so a fold or a SPLIT of the node memory moves the evidence with the
fragments.  Implementer's reading of "they accumulate per record pair".  Each contact row counts once per direction,
(child, parent) = (owner of a, owner of b) and the reverse; with c a fragment of the child, p one of the parent and
v the vertical axis:

- ``gap`` = bottom of c - top of p (v); ``rise`` = bottom of c - bottom of p;
- ``footprint`` = share of c's horizontal box inside p's; ``box_inside`` = share of c's box volume inside p's (a
  degenerate box counts as inside when its centre is);
- ``containment`` = overlap / pixels of c; ``size_ratio`` = pixels of c / pixels of p;
- an ``on`` observation: ``rise`` >= -``on_below_tolerance_m`` (the child is not below the parent).

``PairTable.row`` gives one ordered pair's sums as plain floats (``STATISTICS`` lists the names).  Means are over
contact rows; ``frames_*`` count distinct ticks.

Example.  Frame 12 shows a mug mask touching a table-top mask along 9 pixel pairs; the mug's box bottom is 0.02 m
above the table top's box top and 0.04 m above its bottom.  Row: relation ``touching``, contact 9, gap +0.02 for
(mug, table) and about -0.12 for (table, mug).  (mug, table) is an ``on`` observation (rise +0.04), and so is
(table, mug) (rise -0.04 >= -0.25): the direction is left to the candidates' features.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from identity_revision import p2_03b_candidates as cands

SCHEMA_VERSION = "p2-04a-pairs-v1"
RELATIONS = ("nested", "overlapping", "touching")
NESTED_MIN_CONTAINMENT = cands.NESTED_MIN_CONTAINMENT
PLANE_MIN_POINTS = 3
#: Sums of one ordered record pair (``PairTable.row``).
STATISTICS = (
    "rows", "frames_contact", "frames_nested", "frames_overlapping", "frames_touching", "frames_on", "frames_on_since",
    "contact_px_mean", "contact_px_max", "containment_mean", "containment_max", "size_ratio_mean",
    "gap_mean_m", "gap_min_m", "gap_max_m", "gap_abs_min_m", "rise_mean_m", "footprint_mean", "footprint_max",
    "box_inside_mean", "box_inside_max", "box_gap_mean_m", "plane_rows", "plane_angle_mean_deg", "plane_offset_mean_m",
    "cosine_mean", "first_tick", "last_tick",
)
#: (statistic, per-row quantity, reducer over the pair's contact rows)
_REDUCED = (
    ("contact_px_mean", "contact_px", "mean"), ("contact_px_max", "contact_px", "max"),
    ("containment_mean", "containment", "mean"), ("containment_max", "containment", "max"),
    ("size_ratio_mean", "size_ratio", "mean"), ("gap_mean_m", "gap", "mean"), ("gap_min_m", "gap", "min"),
    ("gap_max_m", "gap", "max"), ("gap_abs_min_m", "gap_abs", "min"), ("rise_mean_m", "rise", "mean"),
    ("footprint_mean", "footprint", "mean"), ("footprint_max", "footprint", "max"),
    ("box_inside_mean", "box_inside", "mean"), ("box_inside_max", "box_inside", "max"),
    ("box_gap_mean_m", "box_gap", "mean"), ("cosine_mean", "cosine", "mean"),
)


class P2PairsError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2PairsError(code)


# --------------------------------------------------------------------------
# one frame
# --------------------------------------------------------------------------

def box_gap(lo_a: np.ndarray, hi_a: np.ndarray, lo_b: np.ndarray, hi_b: np.ndarray) -> np.ndarray:
    """Largest separation of two boxes over the axes (0 when they meet); broadcasts over leading dimensions."""

    return np.clip(np.maximum(lo_a - hi_b, lo_b - hi_a), 0.0, None).max(axis=-1)


def inside_share(lo_c: np.ndarray, hi_c: np.ndarray, lo_p: np.ndarray, hi_p: np.ndarray, axes: Sequence[int]) -> np.ndarray:
    """Share of box c that lies inside box p over ``axes``; a box without extent counts 1 when its centre is inside
    p and 0 otherwise.  Row-wise on (n, 3) arrays."""

    axes = list(axes)
    size = np.clip(hi_c - lo_c, 0.0, None)[:, axes]
    overlap = np.clip(np.minimum(hi_c, hi_p) - np.maximum(lo_c, lo_p), 0.0, None)[:, axes]
    centre = (lo_c + hi_c) / 2.0
    centred = ((centre >= lo_p) & (centre <= hi_p))[:, axes].all(axis=1).astype(np.float64)
    measure = size.prod(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(measure > 0.0, overlap.prod(axis=1) / np.where(measure > 0.0, measure, 1.0), centred)


def fit_plane(points: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """(centre, unit normal) of the least-squares plane through ``points``; None with too few points."""

    array = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if array.shape[0] < PLANE_MIN_POINTS:
        return None
    centre = array.mean(axis=0)
    _, _, rows = np.linalg.svd(array - centre, full_matrices=False)
    return centre, rows[-1]


def plane_relation(a: tuple[np.ndarray, np.ndarray] | None, b: tuple[np.ndarray, np.ndarray] | None
                   ) -> tuple[float | None, float | None]:
    """(angle between the normals in degrees, 0 to 90; mean distance of each centre from the other plane)."""

    if a is None or b is None:
        return None, None
    cosine = min(1.0, abs(float(a[1] @ b[1])))
    offset = (abs(float(a[1] @ (b[0] - a[0]))) + abs(float(b[1] @ (a[0] - b[0])))) / 2.0
    return float(np.degrees(np.arccos(cosine))), offset


def mask_contacts(masks: Any) -> list[tuple[int, int, str, int, int]]:
    """(i, j, relation, contact length, overlap) of every pair of masks, i < j, that is not ``apart``.

    The relation is ``p2_03b_candidates.frame_relations``'s, computed on the meeting window of the two boxes grown by
    one pixel, which holds every overlapping pixel and every 4-neighbour contact of the pair.
    """

    stack = np.asarray(masks, dtype=bool)
    _require(stack.ndim == 3, "masks_not_a_stack")
    height, width = stack.shape[1:]
    boxes, sizes = [], []
    for mask in stack:
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        _require(rows.size > 0, "mask_empty")
        boxes.append((max(rows[0] - 1, 0), min(rows[-1] + 1, height - 1), max(cols[0] - 1, 0), min(cols[-1] + 1, width - 1)))
        sizes.append(int(mask.sum()))
    out = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            r0, r1 = max(boxes[i][0], boxes[j][0]), min(boxes[i][1], boxes[j][1])
            c0, c1 = max(boxes[i][2], boxes[j][2]), min(boxes[i][3], boxes[j][3])
            if r0 > r1 or c0 > c1:
                continue
            a, b = stack[i, r0:r1 + 1, c0:c1 + 1], stack[j, r0:r1 + 1, c0:c1 + 1]
            overlap = int(np.logical_and(a, b).sum())
            contact = int(np.logical_and(a[1:, :], b[:-1, :]).sum() + np.logical_and(a[:-1, :], b[1:, :]).sum()
                          + np.logical_and(a[:, 1:], b[:, :-1]).sum() + np.logical_and(a[:, :-1], b[:, 1:]).sum())
            if overlap / min(sizes[i], sizes[j]) >= NESTED_MIN_CONTAINMENT:
                relation = "nested"
            elif overlap > 0:
                relation = "overlapping"
            elif contact > 0:
                relation = "touching"
            else:
                continue
            out.append((i, j, relation, contact, overlap))
    return out


# --------------------------------------------------------------------------
# the evidence of a run
# --------------------------------------------------------------------------

class PairEvidence:
    """Contact rows and sightings of one replayed episode (see the module docstring)."""

    def __init__(self, *, vertical_axis: int, contact_max_gap_m: float, on_below_tolerance_m: float) -> None:
        _require(int(vertical_axis) in (0, 1, 2), "vertical_axis_invalid")
        _require(float(contact_max_gap_m) >= 0.0 and float(on_below_tolerance_m) >= 0.0, "pair_constant_invalid")
        self.vertical = int(vertical_axis)
        self.flat = [axis for axis in range(3) if axis != self.vertical]
        self.contact_max_gap_m = float(contact_max_gap_m)
        self.on_below_tolerance_m = float(on_below_tolerance_m)
        self.keys: list[str] = []                 # evidence key of every fragment seen, in frame order
        self.index: dict[str, int] = {}
        self._tick: list[int] = []
        self._pixels: list[int] = []
        self._lo: list[list[float]] = []
        self._hi: list[list[float]] = []
        self._rows: list[tuple[int, int, int, int, int, float, float, float, float]] = []
        self.missed: dict[str, list[int]] = {}    # record -> ticks of its NOOP atoms
        self.last_tick = 0
        self.counts = {"frames": 0, "fragments": 0, "mask_contacts": 0, "contact_rows": 0, "dropped_far_in_3d": 0}

    def add_frame(self, *, tick: int, frame_digest: str, fragment_ids: Sequence[str],
                  fragments: Mapping[str, Mapping[str, Any]], masks: Any,
                  surface_points: Mapping[str, Sequence[Sequence[float]]]) -> dict[str, int]:
        """One frame.  ``fragment_ids`` is the order of ``masks``; ``fragments`` maps a fragment ID to its executor
        fields (``aabb_min_m``, ``aabb_max_m``, ``pixel_count``, ``descriptor``)."""

        _require(int(tick) > self.last_tick, "pair_frame_tick_not_increasing")
        ids = [str(f) for f in fragment_ids]
        stack = np.asarray(masks, dtype=bool)
        _require(stack.ndim == 3 and stack.shape[0] == len(ids), "masks_do_not_match_fragments")
        first = len(self.keys)
        for fragment_id in ids:
            key = cands.evidence_key({"frame_digest": frame_digest, "fragment_id": fragment_id})
            _require(key not in self.index, f"fragment_seen_twice:{key}")
            fragment = fragments[fragment_id]
            self.index[key] = len(self.keys)
            self.keys.append(key)
            self._tick.append(int(tick))
            self._pixels.append(int(fragment["pixel_count"]))
            self._lo.append([float(v) for v in fragment["aabb_min_m"]])
            self._hi.append([float(v) for v in fragment["aabb_max_m"]])
        lo, hi = np.asarray(self._lo[first:], dtype=np.float64), np.asarray(self._hi[first:], dtype=np.float64)
        contacts = mask_contacts(stack) if len(ids) >= 2 else []
        planes: dict[int, Any] = {}
        units: dict[int, np.ndarray] = {}
        kept = 0
        for i, j, relation, contact, overlap in contacts:
            gap = float(box_gap(lo[i], hi[i], lo[j], hi[j]))
            if gap > self.contact_max_gap_m:
                self.counts["dropped_far_in_3d"] += 1
                continue
            for n in (i, j):
                if n not in planes:
                    planes[n] = fit_plane(surface_points.get(ids[n], ()))
                    vector = np.asarray(fragments[ids[n]]["descriptor"], dtype=np.float64)
                    units[n] = vector / (float(np.linalg.norm(vector)) or 1.0)
            angle, offset = plane_relation(planes[i], planes[j])
            self._rows.append((first + i, first + j, RELATIONS.index(relation), contact, overlap, float(units[i] @ units[j]),
                               np.nan if angle is None else angle, np.nan if offset is None else offset, gap))
            kept += 1
        self.last_tick = int(tick)
        self.counts["frames"] += 1
        self.counts["fragments"] += len(ids)
        self.counts["mask_contacts"] += len(contacts)
        self.counts["contact_rows"] += kept
        return {"fragments": len(ids), "mask_contacts": len(contacts), "contact_rows": kept}

    def add_log_record(self, log_record: Mapping[str, Any]) -> None:
        """Keep the tick's NOOP atoms: the records whose place was in view with no fragment bound to them."""

        tick = int(log_record["tick"])
        for operation in log_record["operations"]:
            if operation["atom"] == "NOOP" and operation.get("entity_id") is not None:
                self.missed.setdefault(str(operation["entity_id"]), []).append(tick)

    def missed_since(self, record: str, since: int) -> list[int]:
        return [tick for tick in self.missed.get(str(record), ()) if tick > int(since)]

    def table(self, owner: Mapping[str, str], *, since: int) -> "PairTable":
        """The sums per ordered record pair under ``owner``; ``since``: the previous repair tick (0 at the first)."""

        return PairTable(self, owner, since=int(since))


class PairTable:
    """Per-record-pair sums of a ``PairEvidence`` under one ownership (built at a repair tick)."""

    def __init__(self, evidence: PairEvidence, owner: Mapping[str, str], *, since: int) -> None:
        self.since = int(since)
        self.records = sorted({str(record) for record in owner.values()})
        code = {record: n for n, record in enumerate(self.records)}
        count = len(evidence.keys)
        self.tick = np.asarray(evidence._tick, dtype=np.int64)
        self.lo = np.asarray(evidence._lo, dtype=np.float64).reshape(count, 3)
        self.hi = np.asarray(evidence._hi, dtype=np.float64).reshape(count, 3)
        self.record_of = np.asarray([code[str(owner[key])] if key in owner else -1 for key in evidence.keys], dtype=np.int64)
        order = np.argsort(self.record_of, kind="stable")
        bounds = np.searchsorted(self.record_of[order], np.arange(len(self.records) + 1))
        self._fragments = {record: order[bounds[n]:bounds[n + 1]] for n, record in enumerate(self.records)}
        self._code = code
        self._groups: dict[tuple[int, int], int] = {}
        self._sums: dict[str, np.ndarray] = {}
        self._on_ticks: dict[tuple[int, int], list[int]] = {}
        self._contact_ticks: dict[tuple[int, int], list[int]] = {}
        rows = np.asarray(evidence._rows, dtype=np.float64).reshape(-1, 9)
        if rows.shape[0] == 0:
            return
        a, b = rows[:, 0].astype(np.int64), rows[:, 1].astype(np.int64)
        valid = (self.record_of[a] >= 0) & (self.record_of[b] >= 0) & (self.record_of[a] != self.record_of[b])
        rows, a, b = rows[valid], a[valid], b[valid]
        if rows.shape[0] == 0:
            return
        child, parent = np.concatenate([a, b]), np.concatenate([b, a])       # each row once per direction
        rows = np.concatenate([rows, rows])
        pixels = np.asarray(evidence._pixels, dtype=np.float64)
        v = evidence.vertical
        gap = self.lo[child, v] - self.hi[parent, v]
        rise = self.lo[child, v] - self.lo[parent, v]
        on = rise >= -evidence.on_below_tolerance_m
        tick = self.tick[child]
        values = {
            "contact_px": rows[:, 3], "containment": rows[:, 4] / pixels[child], "size_ratio": pixels[child] / pixels[parent],
            "gap": gap, "gap_abs": np.abs(gap), "rise": rise,
            "footprint": inside_share(self.lo[child], self.hi[child], self.lo[parent], self.hi[parent], evidence.flat),
            "box_inside": inside_share(self.lo[child], self.hi[child], self.lo[parent], self.hi[parent], (0, 1, 2)),
            "box_gap": rows[:, 8], "cosine": rows[:, 5],
        }
        pair = self.record_of[child] * len(self.records) + self.record_of[parent]
        order = np.lexsort((tick, pair))
        pair, tick, on = pair[order], tick[order], on[order]
        relation = rows[order, 2].astype(np.int64)
        starts = np.flatnonzero(np.concatenate([[True], pair[1:] != pair[:-1]]))

        def frames(flag: np.ndarray) -> np.ndarray:
            """Distinct ticks per pair among the rows with ``flag`` (the rows are sorted by pair, then tick)."""

            chosen = np.flatnonzero(flag)
            marks = np.zeros(len(pair), dtype=np.int64)
            if chosen.size:
                p, t = pair[chosen], tick[chosen]
                marks[chosen[np.concatenate([[True], (p[1:] != p[:-1]) | (t[1:] != t[:-1])])]] = 1
            return np.add.reduceat(marks, starts)

        count = np.add.reduceat(np.ones(len(pair)), starts)
        sums: dict[str, np.ndarray] = {"rows": count, "frames_contact": frames(np.ones(len(pair), dtype=bool))}
        for n, name in enumerate(RELATIONS):
            sums[f"frames_{name}"] = frames(relation == n)
        sums["frames_on"] = frames(on)
        sums["frames_on_since"] = frames(on & (tick > self.since))
        size = len(self.records)
        for n in np.flatnonzero(on & (tick > self.since)):
            ticks = self._on_ticks.setdefault((int(pair[n]) // size, int(pair[n]) % size), [])
            if not ticks or ticks[-1] != int(tick[n]):
                ticks.append(int(tick[n]))
        for n in np.flatnonzero(tick > self.since):
            ticks = self._contact_ticks.setdefault((int(pair[n]) // size, int(pair[n]) % size), [])
            if not ticks or ticks[-1] != int(tick[n]):
                ticks.append(int(tick[n]))
        for name, quantity, reducer in _REDUCED:
            column = values[quantity][order]
            if reducer == "mean":
                sums[name] = np.add.reduceat(column, starts) / count
            else:
                sums[name] = (np.minimum if reducer == "min" else np.maximum).reduceat(column, starts)
        angle, offset = rows[order, 6], rows[order, 7]
        planar = ~np.isnan(angle)
        sums["plane_rows"] = np.add.reduceat(planar.astype(np.float64), starts)
        divisor = np.where(sums["plane_rows"] > 0, sums["plane_rows"], 1.0)
        for name, column in (("plane_angle_mean_deg", angle), ("plane_offset_mean_m", offset)):
            sums[name] = np.add.reduceat(np.where(planar, column, 0.0), starts) / divisor   # 0 without a plane row
        sums["first_tick"] = np.minimum.reduceat(tick, starts)
        sums["last_tick"] = np.maximum.reduceat(tick, starts)
        self._sums = sums
        self._groups = {(int(code_pair) // size, int(code_pair) % size): n for n, code_pair in enumerate(pair[starts])}

    def pairs(self) -> list[tuple[str, str]]:
        """Every ordered (child, parent) with a contact row."""

        return sorted((self.records[c], self.records[p]) for c, p in self._groups)

    def row(self, child: str, parent: str) -> dict[str, float] | None:
        """The sums of one ordered pair as floats; None when the two records share no contact row."""

        c, p = self._code.get(str(child)), self._code.get(str(parent))
        if c is None or p is None or (c, p) not in self._groups:
            return None
        n = self._groups[(c, p)]
        return {name: float(self._sums[name][n]) for name in STATISTICS}

    def on_ticks_since(self, child: str, parent: str) -> list[int]:
        """The ticks after ``since`` with an ``on`` observation of (child, parent), in order."""

        c, p = self._code.get(str(child)), self._code.get(str(parent))
        return list(self._on_ticks.get((c, p), ())) if c is not None and p is not None else []

    def contact_ticks_since(self, child: str, parent: str) -> list[int]:
        """The ticks after ``since`` with a contact row of (child, parent), any relation, in order (``part_of``)."""

        c, p = self._code.get(str(child)), self._code.get(str(parent))
        return list(self._contact_ticks.get((c, p), ())) if c is not None and p is not None else []

    def sightings(self, record: str, *, since: int | None = None) -> np.ndarray:
        """Indices of the fragments ``record`` owns, seen after ``since`` (default: the table's)."""

        found = self._fragments.get(str(record))
        if found is None:
            return np.zeros(0, dtype=np.int64)
        return found[self.tick[found] > (self.since if since is None else int(since))]

    def ticks_seen(self, record: str) -> np.ndarray:
        found = self._fragments.get(str(record))
        return np.zeros(0, dtype=np.int64) if found is None else np.unique(self.tick[found])

    def covisible_frames(self, a: str, b: str) -> int:
        """Frames in which both records have a fragment."""

        return int(np.intersect1d(self.ticks_seen(a), self.ticks_seen(b), assume_unique=True).size)


__all__ = ["NESTED_MIN_CONTAINMENT", "P2PairsError", "PLANE_MIN_POINTS", "PairEvidence", "PairTable", "RELATIONS",
           "SCHEMA_VERSION", "STATISTICS", "box_gap", "fit_plane", "inside_share", "mask_contacts", "plane_relation"]
