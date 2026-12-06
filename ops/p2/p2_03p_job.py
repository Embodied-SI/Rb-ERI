#!/usr/bin/env python3
"""P2-03a-P: one pilot job (setup, pass, training or audit) through the reviewed P2-03a job wrapper ``p2_03_job``.

Started by ``ops/p2/p2_03p.py`` as ``python -X utf8 ops/p2/p2_03p_job.py --spec <job dir>/job_spec.json``.  Every
step of ``p2_03_job`` runs unchanged (frozen worktree, one thread, read boundary, cache identity, the frozen S3-03
command, receipts).  One difference, for an audit whose spec names ``"manifest_split": "train"``: the pilot's
evaluation houses are train-split episodes, so the frozen run context carries them in its validation slot with the
train roots (``p2_03p.pilot_inputs``), and the node audit command that ``RunContext.audit`` builds names
``--manifest-split train`` instead of ``validation``.  The frozen node audit accepts ``train`` and then checks that
the episode is in the S3 train manifest (ruling 104-6).  A spec without the key runs exactly as P2-03a's.

Example (abridged)::

  RunContext.audit(...)       -> [..., "--cache-root", "<data>/vsmt_caches/s3-02-instance-3f6ef1d/train", ...,
                                  "--manifest-split", "validation", ...]
  PilotRunContext.audit(...)  -> [..., the same roots ..., "--manifest-split", "train", ...]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_03_job as base  # noqa: E402

SPLITS = ("validation", "train")
ORIGINAL_CONTEXT = base.context


def pilot_context(manifest: Any, spec: dict[str, Any]) -> Any:
    """``p2_03_job.context`` for a pilot spec: the frozen ``RunContext``, with the audit split switched for ``train``."""

    split = spec.get("manifest_split", "validation")
    if split not in SPLITS:
        raise RuntimeError(f"manifest_split {split!r} is not one of {SPLITS}")
    if split == "validation":
        return ORIGINAL_CONTEXT(manifest, spec)

    class PilotRunContext(manifest.RunContext):
        def audit(self, *args: Any, **kwargs: Any) -> list[str]:
            argv = list(super().audit(*args, **kwargs))
            at = argv.index("--manifest-split")
            if argv[at + 1] != "validation":
                raise RuntimeError(f"the frozen audit command names --manifest-split {argv[at + 1]}, not validation")
            argv[at + 1] = "train"
            return argv

    return PilotRunContext(run_root=Path(spec["run_root"]), inputs=spec["inputs"], python=sys.executable, fronts=(base.FRONT,))


def main(argv: list[str] | None = None) -> int:
    base.context = pilot_context
    return base.main(argv)


if __name__ == "__main__":
    sys.exit(main())
