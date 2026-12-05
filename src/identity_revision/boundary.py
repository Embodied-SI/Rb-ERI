"""Read boundary and sample lists shared by the P2 entry points (D-225-P, "Data-use boundary of both steps").

P2 reads only T3 train, T1 validation, T0 weights and ReID heads, and the T2 S3-03 run root.  Every reader refuses a
path that names test data or the S3-05 run root, before the path is opened:

>>> refuse_forbidden_path("/root/autodl-tmp/vsmt_outputs/s3-02-3f6ef1d/validation/x")
'/root/autodl-tmp/vsmt_outputs/s3-02-3f6ef1d/validation/x'
>>> refuse_forbidden_path("/root/autodl-tmp/vsmt_outputs/s3-02-3f6ef1d/test/x")
Traceback (most recent call last):
...
identity_revision.boundary.P2BoundaryError: forbidden_path:/test/

The P2-dev subset is the first 60 succeeded episodes of the frozen S3-01 train list in manifest order (positions 100 to
170, 69,673 frames); the one registered extension is the next 60 succeeded episodes in the same order.  It is chosen by
order only: the raw S3-02 report is read for ``status`` and ``observations`` and nothing else.
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

#: D-225-P: "the P2 readers refuse any path containing ``/test/`` or ``s3-05-run``".
FORBIDDEN_PATH_MARKERS = ("/test/", "s3-05-run")
P2_DEV_EPISODES = 60
EXTENSION_EPISODES = 60
#: A raw S3-02 episode writes exactly one public frame per reported observation (checked on all 60 P2-dev
#: episodes on 2026-12-06: the files and the sealed cache both hold `observations` frames).
FRAMES_PER_OBSERVATION_OFFSET = 0


class P2BoundaryError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2BoundaryError(code)


def normalised_path(path: Any) -> str:
    """The path as a forward-slash string (Windows separators folded), the form the markers are matched against."""

    return str(path).replace("\\", "/")


def refuse_forbidden_path(path: Any) -> str:
    """Return the normalised path, or raise ``forbidden_path:<marker>``.

    A trailing slash is appended before matching, so a directory named ``test`` itself (``.../train/test``) is refused
    as well as anything below it.
    """

    text = normalised_path(path)
    probe = text if text.endswith("/") else text + "/"
    for marker in FORBIDDEN_PATH_MARKERS:
        _require(marker not in probe, f"forbidden_path:{marker}")
    return text


def refuse_forbidden_paths(paths: Iterable[Any]) -> list[str]:
    return [refuse_forbidden_path(path) for path in paths if path is not None]


def succeeded_in_manifest_order(train_manifest: Sequence[str], raw_houses: Sequence[Mapping[str, Any]]) -> list[str]:
    """The S3-01 train list in manifest order, kept to the episodes the S3-02 raw report marks ``succeeded``."""

    status = {}
    for row in raw_houses:
        key = str(row["house_id"])
        _require(key not in status, "raw_report_duplicate_house")
        status[key] = str(row["status"])
    _require(len(set(train_manifest)) == len(train_manifest), "train_manifest_duplicate_episode")
    _require(set(train_manifest) == set(status), "raw_report_does_not_cover_the_train_manifest")
    return [episode for episode in train_manifest if status[episode] == "succeeded"]


def p2_dev_episodes(train_manifest: Sequence[str], raw_houses: Sequence[Mapping[str, Any]], *,
                    extended: bool = False) -> list[str]:
    """P2-dev (60 episodes), or P2-dev plus the registered extension (120) when ``extended``."""

    ordered = succeeded_in_manifest_order(train_manifest, raw_houses)
    count = P2_DEV_EPISODES + (EXTENSION_EPISODES if extended else 0)
    _require(len(ordered) >= count, "not_enough_succeeded_train_episodes")
    return ordered[:count]


def expected_frames(raw_houses: Sequence[Mapping[str, Any]], episodes: Sequence[str]) -> dict[str, int]:
    """Frames per episode as the raw report implies them (one frame per observation); readers compare it with the files."""

    by_id = {str(row["house_id"]): row for row in raw_houses}
    return {episode: int(by_id[episode]["observations"]) + FRAMES_PER_OBSERVATION_OFFSET for episode in episodes}


def fetch_selects(episodes: Sequence[str], *, split: str, kinds: Sequence[str]) -> list[str]:
    """``hf_fetch.py --select`` prefixes: one tar per episode and kind, e.g. ``train/raw/<episode>.tar``."""

    _require(split in ("train", "validation"), "split_not_readable_by_p2")
    out = []
    for kind in kinds:
        for episode in episodes:
            select = str(PurePosixPath(split) / kind / f"{episode}.tar")
            refuse_forbidden_path(select)
            out.append(select)
    return out


__all__ = [
    "FORBIDDEN_PATH_MARKERS", "P2BoundaryError", "expected_frames", "fetch_selects", "normalised_path",
    "p2_dev_episodes", "refuse_forbidden_path", "refuse_forbidden_paths", "succeeded_in_manifest_order",
]
