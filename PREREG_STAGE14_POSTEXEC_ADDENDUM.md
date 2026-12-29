# Post-Execution Deviation Addendum: Stage 14 (`PREREG_STAGE14_FACTORIAL_DEDUP_FLOW_CMDACT.md`)

- **Date:** 2026-12-29 (recorded verbatim alongside frozen `PREREG_STAGE14_FACTORIAL_DEDUP_FLOW_CMDACT.md`, which remains immutable)
- **Repository:** `metanoetes/helical-mrope` (`v1.4.0`)

---

## Logged Deviations & Methodological Disclosures

1. **Stage 14B Budget Overrun & Retry Overhead:** Planned Stage 14B eval cap was `$2.50` (total Stage 14 cap `$29.00`). Completed Stage 14B merged shards totaled `$11.59` (plus `~$10.60` stopped/timed-out retry overhead from the initial unbatched dedup loop and a 60-minute `s42` container timeout prior to sharding), bringing Stage 14 completed spend to `$38.915` (`~$49.52` including retries).
2. **Dedup Grid Reduction (`10 → 8` Configs):** Evaluated 8 calibrated dedup thresholds instead of 10 after merging redundant intermediate thresholds (`PerceptDINO` 3→2: `0.015, 0.035`; `VQFrac` 3→2: `0.20, 0.45`; `PerceptL1` kept all 3 thresholds + `Exact`).
3. **Active `144f` Dedup `t_pos` Indexing Scope:** Pause rollouts physically compress the prompt to `k_len` frames (compressing wall-clock `t_pos`), whereas `_eval_active_144f_dedup` applies `external_evict_mask` while keeping `t_pos = 0..143` uncompressed to preserve aligned teacher-forced scoring across all 144 frames. This difference is explicitly disclosed in Table 7 of `paper/main.tex` and `PAPER.md`.
4. **Decay-Free `(1,0,1)` Channel Simplification Note:** Stage 14A's `(1,0,1)` (`λ_k ≡ 0`) retained the 4-channel Dekker tensor layout (`zq_hi = zq_lo = 0`) strictly for controlled ablation parity; a simplified v2 implementation can pack the bounded key bias `b_n ∈ [-9.21, 0]` in 1–2 `bf16` channels and reclaim a temporal RoPE plane.
