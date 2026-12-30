---
name: verify-helical-mrope
description: >-
  Adversarial pre-flight verification for helical-mrope (2D+T Event-Clock Attention & Physical KV Eviction).
  Use before committing/shipping changes, updating the manuscript, or launching paid Modal H100 runs (skip for typo-only prose edits).
---

# Verify `helical-mrope`

Run this skill from the `helical-mrope` repository root whenever `helical_mrope/`, `paper/`, `README.md`, or `PAPER.md` change.

## Steps

1. **Run the 3-gate verification script**:
   ```bash
   PYTHONPATH=. python3 .agents/skills/verify-helical-mrope/scripts/verify_repo.py
   ```
   *(Pass `--full` to run all 179 tests instead of the 29-test core fast subset; pass `../state-gated-rope/.venv/bin/python` if `pytest` lives in that venv.)*

   This enforces:
   - **Gate 1 (Frozen Pre-Registration & Stage JSON Integrity):** All `PREREG_*.md` and committed `results/stage*.json` match `origin/main` verbatim.
   - **Gate 2 (Causality, 2-Ch Key-Bias, Factorial & Physical KV-Cache Parity Suite):** Runs core tests (`test_v2_key_bias_2ch.py`, `test_stage14_factorial_dedup_flow.py`, `test_jacobian_mrope.py`, or full 179-test suite with `--full`).
   - **Gate 3 (Manuscript Sync, Regression-String Guards & Double-Blind Hygiene):** Verifies `paper/main_v2_compact.tex` ↔ `paper/main_v2_compact.bbl` exact 1-to-1 sync, blocks regressions of stale decimal `GB` values (`17.96 GB`/`34.79 GB`) or the retracted `~14% faster` claim, confirms explicit `D_{\mathrm{KL}}` definition, and compiles `\anonymoustrue` with 0 Overfull/Undefined and 0 author/repo leaks in both `.bbl` and PDF text.

2. **Report concrete evidence**:
   State exact commands run, each gate's outcome, test pass count + wall time, and any failure verbatim.
