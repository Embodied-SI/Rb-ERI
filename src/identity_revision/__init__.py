"""Second paper (D-225): identity revision.

P2-01 and P2-02 as registered in docs/DECISIONS.md "D-225-P" (approved 2026-12-05).  The modules here are pure cores:
they read no file, load no model and run no simulator.  The entry points under ``ops/p2/`` read the released data and
call them.  Frozen first-paper modules (``vsmt.*``) are imported, never copied or edited.

- ``boundary``: the read boundary (``/test/``, ``s3-05-run``) and the P2-dev episode list.
- ``p2_01_core``: ReID separability by fragment size (P2-01).
- ``p2_01_episode``: P2-01 region rows, crop inputs, pooling plans and per-anchor summaries.
- ``p2_01_columns``: P2-01 scored pairs as columns and the item-6 tables computed from them.
- ``p2_02_errors``: P2-02 identity ledger, error subtypes C1-C3 and F1-F3, IdC attribution, IDF1, B-cubed, HC.
- ``p2_02_oracle``: P2-02 oracle SPLIT and MERGE, variants O, OS, OM, OG (public symptoms) and OL.
- ``p2_02_observer``: P2-02 per-frame observer attached to the frozen runner; oracle repair and the OL evaluation.
- ``p2_02_merge``: P2-02 rows per (reading, episode, seed, variant) in the registered merge order.
- ``p2_02_stop_rule``: P2-02 bounds, the stop rule G1-G3 and check K (D-225-P item 8).
- ``p2_03_admission``: P2-03a small-fragment admission (MS, MS-F), mechanism checks M1 and M3, the MS seal
  (D-225-P3).
- ``p2_03_scope``: P2-03a evaluator scope switch (frozen 196 px, expanded 64 px) and per-scope diagnostics.
- ``p2_03_rule``: P2-03a rule A1/A2 and the reported comparisons (D-225-P3 item 7).
"""
