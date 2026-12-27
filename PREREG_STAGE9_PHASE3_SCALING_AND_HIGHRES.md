# Pre-Registration: Stage 9 Phase 3 — Scaling (`197M d_head=128`), Native High-Res (`256×256`), Moving-Cam 3-Seed CIs, & Canonical 3D Video FVD (`PREREG_STAGE9_PHASE3_SCALING_AND_HIGHRES.md`)

- **Date:** 2026-12-27
- **Trigger:** Fresh Gemini Neon (XHigh) Area-Chair Gate #9 (`1485a7c8`, **`8.0 / 10` Clear Strong Accept / Borderline Spotlight**, **`GO FOR PHASE 3`**).
- **Cumulative Spend Entering Phase 3:** **`$58.340 / $100.00`** (`$41.660` remaining → **`$26.660` strictly spendable** above the `$15.00` hard safety reserve).
- **Locked Phase 3 Hard Cap:** **`<= $23.30`** (`$18.80` expected → final cumulative **`$77.14` expected / `<= $81.64` hard cap**, strictly preserving **`$18.36–$22.86 >= $15.00`** final safety reserve!).

---

## Mandatory Reporting Hygiene Locked by Gate #9
1. **Quarantine `ST-MMD²` (`[mean, 4*rms_diff]`):** Direction-blind motion magnitude rewarded `w2ruler` hallucination jitter (`13.5`). Replace with canonical pretrained 3D Video FVD (`R(2+1)D-18` & `R3D-18` Kinetics-400) + unbiased `DINOv2 AppMMD²` (`n=128, K=1`) + `Mot-PSNR` + `mot_ratio` + `Pause64` exact-freeze rate (`0/32` vs `12–18/32`).
2. **Strict 16-vs-48 Subset Hygiene:** Always report matched 16-clip dense `ov/ch/mid` alongside 16-clip `evict144` and `sink2_w22_144f` so 16-clip numbers are never compared against 48-clip dense numbers.
3. **Training Stability:** All Phase 3 runs retain the zero-init `RMSNorm(d_model)` `act_proj` fix + `torch.isfinite(grad_norm)` step guard (logging `n_skipped_nan` in every JSON).

---

## Execution Order, Exact Budgets, & PASS/FAIL Gates

### 1. Stage 9C — `berkeley_rpt` Moving Wrist-Camera 3-Seed Closure (`Est $1.85`, `Cap $2.40`)
- Corpus: `/vol/stage5_berkeley_rpt_vq8x8_v1/` (exact Stage 5 `seed=42` splits & `rng=2026` eval clips).
- Train `seeds {101, 202}` × 4 core `30.2M` arms (`standard_mrope_w2ruler`, `standard_mrope_2tier_w4`, `naive_helical_mean_rot`, `jacobian_helical_2tier_w4`), `1,400` steps compiled+Flex (`lr_max=6e-4, B=32, micro_bs=16`, canonical `eps_anneal=280`).
- Run 3-seed closed-loop RGB rollouts (`n=16 × 3` seeds on `long_120to128`, `T=0.85, p=0.90`) across all 4 core arms + `2tier_w4+Sink(2)+W(22)` + `jac_evict_tau005` + `copy_last_frame`.
- **PASS Gate:** `jac_2tier` wins `3/3` seeds vs `2tier_w4` on `FPS3x`, `144f Ov/Ch`, `Pause64`, & `>= 85%` evict `KL <= 0.02`; 3-seed rollout CI confirms `#1` RGB quality.

### 2. Stage 9D-1 — Canonical 3D Video FVD + `T ∈ {0.0, 0.5}` + `5 fps` 3.2s Rollouts on Stage 8B-v2 (`Est $0.75`, `Cap $1.00`)
- Eval-only on saved Stage 8B-v2 `82M` `seed=42` action-conditioned checkpoints (`/vol/droid_wm_82m_act_v2/`):
  - **(a)** Canonical pretrained Kinetics-400 3D Video FVD (`R(2+1)D-18` & `R3D-18`) + KVD (unbiased RBF-MMD²) on `n=128, K=1` distinct episodes vs `128` disjoint real episodes (+ real-vs-real noise floor).
  - **(b)** `15 fps` `long_112to128` at `T=0.50` & `T=0.0` (greedy) + `5 fps` (`3.2s`) action-following (`pf=24, gf=16`) & `Pause64` (`pf=76, gf=16`) with exact `freeze_rate_exact_copy` & `freeze_rate_near` tables + PNG strips.
- **PASS Gate:** Canonical 3D FVD penalizes both `w2ruler` meltdown and `copy`/`Sink+W` freezing, ranking `jac_2tier` `#1/#2`; locks optimal `T` & horizon protocol for Stage 9B's `256×256` Oral Figure 1.

### 3. Stage 9B — High-Res `256×256` (`16×16 = 256` tok/f) `82M` Action-Conditioned DROID + Oral Fig 1 (`Est $6.55`, `Cap $8.20`)
- **(a) Native `256×256` Tokenization (`~$0.95`):** `~1.2M` aligned DROID frames (`14` MP4s `file-000..013`, `amused-256` native `16×16 = 256` tok/f, exact 8-DoF states/actions; Gate-0 `VQ PSNR >= 23.0 dB` & `mean r > 0.25`).
- **(b) 4-Arm `82M` Action-Conditioned Training (`~$4.40`):** `w2ruler`, `2tier_w4`, `naive`, `jac_2tier`, `2,000` steps @ `B=16` (`micro_bs=8, ga=2`, `16f = 4,096` tok/clip → `131.1M` tok/arm), eval `ID 16f`, `3×FPS 48f (12.3k tok)`, `96f (24.6k tok)` & `144f (36.9k tok)` OOD + `Pause64` + matched 16-clip compaction!
- **(c) Crisp `256×256` Oral Figure 1 + 3D FVD + Real `24.6k–36.9k` tok Physical KV VRAM/Latency Benchmark (`~$1.20`).**
- **PASS Gate:** Gate-0 VQ PSNR `>= 23 dB`; `jac_2tier` matches `2tier_w4` ID (`<= +0.02`), wins `FPS3x`, `96f/144f`, `Pause64`, & `>= 85%` evict `KL <= 0.02` at `24.6k–36.9k` tok; crisp `256×256` rollouts beat dense & `Sink+W` baselines on 3D FVD + `Mot-PSNR` + non-freezing.

### 4. Stage 9A — `197M d_head=128` Scaling Law on `4.05M` Action-Conditioned DROID (`Est $8.80`, `Cap $10.50`)
- 4 core arms (`w2ruler`, `2tier_w4`, `naive`, `jac_2tier`), `16L, d=1024, H=8, Hkv=4, d_head=128, d_ff=2816/2784` (`22/24` T-pairs), `lr_max=3e-4`, finite-grad guard.
- **Mandatory 50-step smoke gate first (`$0.08`)** verifying `0` NaN, VRAM, and exact `ms/st` at `micro_bs=16, ga=2, B=32`.
- Full run: `3,500` steps @ `B=32` (`172M` tok/arm), saving & evaluating **both `step 3,000` (exact iso-token `82M → 197M` scaling point!) and `step 3,500`**.
- **PASS Gate:** Monotonic `30M → 82M → 197M` ID improvement (`197M` ID `< 1.62` vs `82M` `1.652`); `197M jac_2tier` keeps ID parity (`<= +0.015`), beats `197M 2tier_w4` on `act_dCh`, `FPS3x`, `144f Ch/Mid-ReExp`, & `Pause64`, and maintains `>= 85%` eviction at `KL <= 0.01`.

### 5. Stage 9D-2 — Trained `197M` Rollouts & Systems Closure (`Est $0.85`, `Cap $1.20`)
- Eval-only on Stage 9A `197M` checkpoints: `n=128, K=1` rollouts + canonical 3D FVD + `AppMMD²` + **real trained-weight `197M` Inductor+CUDAGraph `B=16/B=1, pf=512/1024` verification** (eliminating Stage 7's untrained-weight `197M` footnote!).

### 6. Final Gate #10 Fresh Gemini Neon (XHigh) Area-Chair Sign-Off + `FINAL_PAPER_SUMMARY.md` Update
