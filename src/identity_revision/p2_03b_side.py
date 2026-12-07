"""P2-03b C side files (DECISIONS P2-03b-P item 4): per fragment, raw C and C·P, sealed per episode.

One crop pass (P2-01 item 4, through the front end's frozen ReID head) for every fragment of at least 196 px whose crop
window is smaller than the frame.  Every other fragment takes C = F (P2-01):

========== ================================================= =========================
status     when                                              raw C
========== ================================================= =========================
crop       >= 196 px and the crop window is smaller than     the pooled crop descriptor
           the frame
full_frame the crop window is the whole frame                the cached F
small      below 196 px                                      the cached F
small_ms   below 196 px, MS memory, the MS cache carries its C  the MS-cache C
refused    a crop whose pooling floor refused the crop        the cached F (fallback)
========== ================================================= =========================

C·P is raw C through the front end's frozen ReID head (unit 128-d).  Under the MS memory the small fragments would keep
their MS-cache C (status ``small_ms``); the MS memory is never wired (P2-03a-P pilot ruling of 2026-12-07), so the stage
passes no ``small_c`` and ``small_ms`` does not occur.  The status stays in ``STATUSES`` for the side-file schema.

The side file of one episode (``side.npz``)::

    keys    str  (n,)       "<frame digest>|<fragment_id>", in frame order then cache fragment order
    status  str  (n,)       one of STATUSES
    C       float32 (n, 768)
    CP      float32 (n, 128)
    header  str  ()         JSON: schema, episode, front end, ReID payload digest, counts, digests of the arrays, seal

The seal is sha256 over the canonical header without the seal.  ``read_side`` recomputes every digest and refuses a
path under a test root.  The candidate generator reads ``cp_table(side)`` (``p2_03b_candidates.CpTable``), which holds
only the rows whose C differs from F (``crop`` and ``small_ms``): every other key falls back there to the observer's
own FP, so the float32 copy of F·P stored here never replaces it.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from identity_revision import p2_01_core as core
from identity_revision import p2_03b_candidates as cands

SCHEMA_VERSION = "p2-03b-side-v1"
MIN_CROP_PIXELS = 196
STATUSES = ("crop", "full_frame", "small", "small_ms", "refused")
C_DIFFERS = ("crop", "small_ms")
FRONT_ENDS = ("instance", "sam2")
RAW_WIDTH = 768
PROJECTED_WIDTH = 128
FORBIDDEN_PATH_PARTS = ("/test/", "s3-05-run")


class P2SideError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2SideError(code)


def protocol_constants() -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "min_crop_pixels": MIN_CROP_PIXELS, "statuses": list(STATUSES),
            "front_ends": list(FRONT_ENDS), "raw_width": RAW_WIDTH, "projected_width": PROJECTED_WIDTH}


def validate_protocol(protocol: Mapping[str, Any]) -> None:
    block = dict((protocol.get("side") or {}).get("constants") or {})
    _require(block == protocol_constants(), "protocol_side_differs")


def fragment_status(pixels: int, window: Mapping[str, int]) -> str:
    """The planned status of one fragment (``refused`` is set only after the crop pass)."""

    if int(pixels) < MIN_CROP_PIXELS:
        return "small"
    return "full_frame" if core.is_full_frame(window) else "crop"


def plan_frame(tick: int, frame_digest: str, fragments: Sequence[Mapping[str, Any]], masks: Any,
               mask_sha256s: Sequence[str]) -> list[dict[str, Any]]:
    """View rows of every fragment of one cached frame (no label is read); each mask must carry the fragment's digest
    and pixel count."""

    stack = np.asarray(masks, dtype=bool)
    _require(stack.shape[0] == len(fragments) == len(mask_sha256s), "mask_file_does_not_match_frame")
    rows = []
    for slot, fragment in enumerate(fragments):
        _require(str(mask_sha256s[slot]) == str(fragment["mask_sha256"]), "mask_digest_differs")
        pixels = int(fragment["pixel_count"])
        _require(int(stack[slot].sum()) == pixels, "mask_pixels_differ")
        window = core.crop_window(stack[slot])
        rows.append({"key": f"{frame_digest}|{fragment['fragment_id']}", "tick": int(tick), "pixels": pixels, "slot": slot,
                     "mask_sha256": str(fragment["mask_sha256"]), "window": window,
                     "status": fragment_status(pixels, window)})
    return rows


def needs_crop_pass(view: Mapping[str, Any]) -> bool:
    return view["status"] == "crop"


def side_rows(views: Sequence[Mapping[str, Any]], raw_f: Mapping[str, Any], raw_c: Mapping[str, Any | None],
              projector: Callable[[Sequence[Sequence[float]]], list[list[float]]], *,
              small_c: Mapping[str, Any] | None = None, batch: int = 4096) -> dict[str, Any]:
    """Keys, final statuses, raw C and C·P of an episode's views (view order).

    ``raw_f`` holds every view's cached descriptor; ``raw_c`` every crop view's pooled crop (None or NaN where the
    floor refused it); ``small_c`` (MS memory only, never passed by the stage) the MS-cache C of small fragments.
    """

    keys, statuses, rows = [], [], []
    seen: set[str] = set()
    for view in views:
        key = str(view["key"])
        _require(key not in seen, f"view_key_duplicate:{key}")
        seen.add(key)
        _require(key in raw_f, f"f_missing:{key}")
        status = view["status"]
        vector = np.asarray(raw_f[key], dtype=np.float64)
        if status == "crop":
            _require(key in raw_c, f"crop_view_not_encoded:{key}")
            crop = raw_c[key]
            if crop is None or not np.isfinite(np.asarray(crop, dtype=np.float64)).all():
                status = "refused"
            else:
                vector = np.asarray(crop, dtype=np.float64)
        elif status == "small" and small_c is not None and key in small_c:
            vector = np.asarray(small_c[key], dtype=np.float64)
            status = "small_ms"
        _require(vector.shape == (RAW_WIDTH,), f"raw_width_differs:{key}")
        keys.append(key)
        statuses.append(status)
        rows.append(vector)
    projected: list[list[float]] = []
    for start in range(0, len(rows), batch):
        part = rows[start:start + batch]
        out = projector([row.tolist() for row in part])
        _require(len(out) == len(part), "projector_returned_wrong_count")
        projected.extend(out)
    cp = np.asarray(projected, dtype=np.float32).reshape(-1, PROJECTED_WIDTH)
    return {"keys": keys, "status": statuses,
            "C": np.asarray(rows, dtype=np.float32).reshape(-1, RAW_WIDTH), "CP": cp}


def _array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(str(contiguous.dtype).encode() + str(contiguous.shape).encode() + contiguous.tobytes()).hexdigest()


def _text_sha256(values: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def header_for(rows: Mapping[str, Any], *, episode_id: str, front_end: str, reid_payload_sha256: str) -> dict[str, Any]:
    _require(front_end in FRONT_ENDS, f"front_end_unknown:{front_end}")
    _require(all(s in STATUSES for s in rows["status"]), "status_unknown")
    header = {"schema_version": SCHEMA_VERSION, "episode_id": episode_id, "front_end": front_end,
              "reid_payload_sha256": reid_payload_sha256, "fragments": len(rows["keys"]),
              "status_counts": dict(sorted(Counter(rows["status"]).items())),
              "keys_sha256": _text_sha256(rows["keys"]), "status_sha256": _text_sha256(rows["status"]),
              "C_sha256": _array_sha256(rows["C"]), "CP_sha256": _array_sha256(rows["CP"])}
    header["seal"] = hashlib.sha256(_canonical(header)).hexdigest()
    return header


def _refuse_test_path(path: Path) -> None:
    text = str(path).replace("\\", "/")
    _require(not any(part in text for part in FORBIDDEN_PATH_PARTS), f"forbidden_path:{text}")


def write_side(path: Path, rows: Mapping[str, Any], *, episode_id: str, front_end: str, reid_payload_sha256: str
               ) -> dict[str, Any]:
    path = Path(path)
    _refuse_test_path(path)
    header = header_for(rows, episode_id=episode_id, front_end=front_end, reid_payload_sha256=reid_payload_sha256)
    with open(path, "wb") as handle:
        np.savez(handle, keys=np.asarray(rows["keys"], dtype=str), status=np.asarray(rows["status"], dtype=str),
                 C=rows["C"], CP=rows["CP"], header=np.asarray(json.dumps(header, sort_keys=True)))
    return header


def read_side(path: Path, *, front_end: str | None = None, episode_id: str | None = None) -> dict[str, Any]:
    """The side file with every digest and the seal recomputed."""

    path = Path(path)
    _refuse_test_path(path)
    with np.load(path, allow_pickle=False) as stored:
        rows = {"keys": [str(k) for k in stored["keys"]], "status": [str(s) for s in stored["status"]],
                "C": np.asarray(stored["C"]), "CP": np.asarray(stored["CP"])}
        header = json.loads(str(stored["header"]))
    expected = header_for(rows, episode_id=header["episode_id"], front_end=header["front_end"],
                          reid_payload_sha256=header["reid_payload_sha256"])
    _require(expected == header, f"side_seal_broken:{path.name}")
    _require(front_end is None or header["front_end"] == front_end, "side_front_end_differs")
    _require(episode_id is None or header["episode_id"] == episode_id, "side_episode_differs")
    return {**rows, "header": header}


def cp_table(side: Mapping[str, Any]) -> cands.CpTable:
    """The C·P table the candidate generator reads: the rows whose C differs from F (other keys fall back to FP)."""

    return cands.CpTable({key: np.asarray(row, dtype=np.float64)
                          for key, row, status in zip(side["keys"], side["CP"], side["status"]) if status in C_DIFFERS})


__all__ = ["C_DIFFERS", "FRONT_ENDS", "MIN_CROP_PIXELS", "P2SideError", "SCHEMA_VERSION", "STATUSES", "cp_table", "fragment_status",
           "header_for", "needs_crop_pass", "plan_frame", "protocol_constants", "read_side", "side_rows",
           "validate_protocol", "write_side"]
