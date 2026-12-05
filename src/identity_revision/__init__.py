"""Second paper (D-225): identity revision.

P2-01 and P2-02 as registered in docs/DECISIONS.md "D-225-P" (approved 2026-12-05).  The modules here are pure cores:
they read no file, load no model and run no simulator.  The entry points under ``ops/p2/`` read the released data and
call them.  Frozen first-paper modules (``vsmt.*``) are imported, never copied or edited.

- ``p2_01_core``: ReID separability by fragment size (P2-01).
"""
