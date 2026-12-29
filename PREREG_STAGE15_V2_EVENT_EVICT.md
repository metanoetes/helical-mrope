# Pre-Registration: Stage 15 — `v2.0` Event-Clock + 2-Channel Key-Only Novelty Bias & Compressed-`t_pos` Active-144f Dedup Audit

- **Date:** 2026-12-29
- **Status:** LOCKED IN GIT PRIOR TO ANY STAGE-15 GPU RUN
- **Motivation:** Stage 14A (`2x2x2` factorial across 3 seeds at `81.9M` DROID) empirically established that **Dekker exponential decay (`lambda > 0`) hurts long-horizon recall** and adds `~14%` wall-clock training overhead, whereas the decay-free `(1, 0, 1)` cell (`Event Clock + Novelty Bias`, `lambda = 0`) beats `(1, 1, 1)` across **3/3 seeds** on strict Distant-Only NLL (`3.628` vs `3.685`), `n=128` counterfactual swap (`+1.714` vs `+1.482`), and Natural-Pause FVD (`71.1` vs `77.2`). In `(1, 0, 1)`, 2 of the 4 Dekker channels (`-zq_hi = -zq_lo = 0`) are identically zero. Stage 15 replaces the 4-channel Dekker tail with a clean **2-channel key-only bias (`dekker_mode="key_bias_2ch"`)**, reclaiming 1 full temporal RoPE plane (`(7, 12, 12)` at `d_head = 64`), and closes the Stage 14B `_eval_active_144f_dedup` audit by evaluating active-`144f` front-end frame deduplication under **compressed `t_pos`** alongside uncompressed `t_pos`.
- **Budget Cap:** `<= $6.50` total Modal H100 compute (`Part A` eval-only `<= $1.20`; `Part B` 3-seed `event_evict_2ch_2tier_w4` train + full Stage-14A eval `<= $5.30`).

---

## Part A (`--part dedup_compressed`, Eval-Only, 3 Seeds, Est `~$0.80`)

### Design
Evaluate the 3 cached `81.9M` `standard_mrope_2tier_w4` checkpoints (`seeds 42, 101, 202`) on the exact Stage 14B `n=16` active continuous `144f` DROID clips across all 8 `DEDUP_CONFIGS` (`exact`, `pixel_l1 ∈ {0.015, 0.025, 0.040}`, `cos_dist ∈ {0.015, 0.035}`, `vq_frac ∈ {0.20, 0.45}`) under three strictly aligned protocols:
1. **`uncompressed_t_pos`** (Stage 14B baseline): `external_evict_mask` drops skipped frames from archive groups while `t_pos = 0..143` remains uncompressed and local rulers keep wall-clock recent frames.
2. **`compressed_t_pos_archive_evict`**: same archive eviction + `t_pos[f] = sum_{tau < f} 1[tau kept]` (compressed temporal RoPE coordinate, zero wall-clock drift on archive groups).
3. **`compressed_t_pos_full_stream`**: `compressed t_pos` + skipped frames also dropped from `(W=4, W=2)` rulers (`external_evict_rulers=True`), proved bit-exact (`< 1e-5`) against physically dropping skipped frames before `M-RoPE`.

### Pre-Registered Hypotheses & Honest Decision Rule
- **H15-A1:** Compressing `t_pos` on active `144f` video will improve (or clarify) `standard_mrope_2tier_w4` + front-end dedup relative to uncompressed `t_pos`, closing any evaluation asymmetry with pause rollouts.
- **H15-A2 (Pareto Boundary Check):** Even under the most favorable compressed-`t_pos` active-`144f` protocol, frame-level dedup at thresholds aggressive enough to stop jittered pauses (`percept_l1_0p025/0p040`, `vq_frac_0p45`) drops whole moving frames (all 64 patches), degrading active-`144f` overall NLL and/or strict Distant-Only NLL relative to patch-level eviction `event_evict` (`tau=0.005 / 0.05`). If compressed-`t_pos` front-end dedup matches or beats patch-level eviction on active `144f` NLL at equal KV retention, we will report that honestly and narrow the claim accordingly.

---

## Part B (`--part v2_train_eval`, 3 Seeds, Est `~$4.20`)

### Architecture (`event_evict_2ch_2tier_w4`)
- Exact Stage 14A `81.9M` 2-tier DROID backbone (`n_layers=12, d_model=768, n_heads=12, n_kv_heads=4, d_head=64, action_dim=16`, `W=(4,2)` FlexAttention rulers, patch-matched `8x8` causal EMA, `slot_pool_mode="mean"`, `ar_raster_causal=True`, `value_mode="none"`).
- **`dekker_mode="key_bias_2ch"`**, `disable_dekker_decay=True` (`lambda == 0`), `enable_jacobian=True` (`beta = 1.0`, 20% log-linear `eps: 50 -> 1e-4`), `mrope_section=(7, 12, 12)` (`d_qk_content = 62`, reclaiming 1 temporal RoPE plane), `d_ff = 2000` (`81.76M` params, `0.16%` *fewer* than `standard_mrope_2tier_w4`'s `81.89M`, `d_ff % 16 == 0`).
- Zero-mask ragged physical KV compaction via finite `-2048.0` sentinel at channel `-2` (`logit = -724.0` nats).
- Bit-identical training protocol to Stage 14A (`3000` steps, `BS=32`, AdamW `lr=4e-4 -> 4e-5`, seeds `{42, 101, 202}`) and bit-identical Stage 14A evaluation suite (ID `24f`, `3x` FPS, `144f` Ov/Ch/DistOnly, Pause64 f76, `W_prot=0` eviction KL + removed attention mass `alpha`, `n=128` counterfactual swap dense & evicted, closed-loop Exact/Jittered/Natural Pause + Static Neg Ctrl with FVD/LPIPS/PSNR + RAFT-Small optical flow).

### Pre-Registered Primary Comparisons (3-Seed Paired vs Cached Stage 14A Arms)
1. **H15-B1 (Parity / Improvement vs 4-ch `(1,0,1)`):** `event_evict_2ch_2tier_w4` matches or improves upon 4-channel `jacobian_nodecay_2tier_w4` (`(1,0,1)`) on `DistOnly 144f NLL`, `n=128 Swap` (dense & evicted), and `Exact/Jittered/Natural Pause` FVD & RAFT `dir_cos` while eliminating 2 dead channels and reclaiming 1 temporal RoPE plane at `0.16%` fewer parameters.
2. **H15-B2 (Dominance vs Legacy 4-ch `(1,1,1)` & `(0,0,0)` M-RoPE):** `event_evict_2ch_2tier_w4` outperforms `jacobian_helical_2tier_w4` `(1,1,1)` on `DistOnly 144f NLL` and `n=128 Swap`, and dominates `standard_mrope_2tier_w4` on Pause64/Jittered-Pause64 FVD, RAFT `dir_cos`, and `n=128 Swap`, while keeping `W_prot=0` eviction KL `< 0.005` nats and removed attention mass `alpha < 0.005`.
3. **Null / Failure Reporting:** If reclaiming the 7th temporal RoPE plane hurts `DistOnly NLL` or pause FVD relative to 4-ch `(1,0,1)` (e.g., if `d_ff=2000` vs `2016` costs >0.01 nats), report exact paired 3-seed numbers honestly without tuning or post-hoc filtering.
