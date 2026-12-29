# Pre-Registration: Stage 13 (Option A+ Closure) — Exact-Parity Streaming CUDAGraphs, Full-Grid Attention-Mass Audit, Upgraded Counterfactual Swap, & Complete `2×2` Clock × Key-Bias Factorial

- **Date:** 2026-12-28 (locked before launching any Stage 13 Modal GPU jobs)
- **Repository:** `metanoetes/helical-mrope` (post-`0c0bd2c`)
- **Trigger:** Independent Stage 12 external research review (`7.5/10` Weak Accept, upgraded from `7.0/10`, with executed notebook `helical_mrope_stage12_review.ipynb`) verified the core distant-memory, non-duplicate robustness, and `256×256` loss-gated rescue results, and uncovered two concrete implementation bugs plus two methodological gaps to resolve prior to publication:
  1. **Stage 13A — Exact-Parity, Zero-Clamp Streaming CUDAGraph Benchmark (`197M`, Priority 1 + long-horizon streaming from Priority 5):**
     - **Fix Bug 2A (Baseline semantic parity):** Stage 12B's `base_2tier_dense` CUDAGraph zero-filled unused future archive/ruler slots, called unmasked SDPA (diluting softmax by $Z/(Z+m)$), and left stale previous-frame keys in shifted ruler tails. Replace with **semantically exact valid-prefix attention** for `base_2tier_dense` (benchmarking both `flash_attn_with_kvcache(..., cache_seqlens=...)` FlashDecoding AND exact GPU-masked PyTorch SDPA, taking the **fastest exact-parity baseline** as headline!).
     - **Fix Bug 2B (Zero bucket capacity clamps + off-by-one overlap):** Allocate per-layer bucket headroom $\ge (\text{gf} + 1)\cdot P + 1$ so overflow is mathematically impossible (`overflow_clamps == 0` across every batch size, horizon, and threshold), and fix the `cap - P - 2` write-offset off-by-one.
     - **Mandatory Automated Per-Step Parity Gate:** Before timing each regime, compare BOTH the `base_2tier_dense` CUDAGraph decoder AND the `jac_evict` CUDAGraph decoders against `VideoWorldModel.prefill_compacted_cache + decode_step_compacted` on identical forced tokens across frame boundaries (e.g. `pf=16 → 2` full generated frames = `128` consecutive steps across a frame boundary), logging exact per-step `max_abs_logit_diff`, `mean_abs_logit_diff`, and `top1_match_pct` (requiring `100%` or `>= 99%` bf16 exact top-1 match and small bf16 logit error — and verifying `fp32` exact `< 1e-4` parity locally in pytest!).
     - **Longer Continuous Trajectory (`gf=16` AND `gf=64`):** Benchmark `pf=1024 → gf=16` (1,024 fresh tokens, apples-to-apples with Stage 12B) at `B ∈ {1, 8, 16, 32}` AND **`pf=1024 → gf=64` (4,096 fresh evolving tokens)** at `B ∈ {1, 8, 16}` to measure true prefill amortization into end-to-end wall-clock speedup and zero-clamp stability over 4× longer generation!
  2. **Stage 13B — Full-Grid Removed-Attention-Mass Audit, Upgraded `n=128` Counterfactual Swap, & Closed-Loop Jittered `PatchChangeEvict` (Priority 2 + Swap Deepening, 3 Seeds, Eval-Only):**
     - **Fix Bug 1 (Column-0 spatial aliasing):** Upgrade `audit_removed_attention_mass` to evaluate **all 64 patches** (`query_patch_stride=1`, chunked for low VRAM), verifying `unique_patches=64, unique_rows=8, unique_cols=8`, across **`n=8` clips** on both `144f` (`626,688` head-positions/seed) and `Pause64` (`811,008` head-positions/seed) at **both** `τ=0.05` and `τ=0.005`, reporting full-grid AND **motion-stratified** (changed vs. static query patches) `p50 / p90 / p95 / p99 / max` removed attention mass $\alpha$ and analytical bound verification.
     - **Upgrade Counterfactual Distant-History Swap (`n=128`):** Expand from `n=64` to **`n=128` paired interventions** (meeting the Stage 12 PREREG plan), rename `directional_flip_acc` to **`directional_sensitivity`**, and additionally log:
       - `preference_reversal_rate` ($\mathbb{I}[z_{\mathrm{orig}} < 0 < z_{\mathrm{swap}}]$) and conditional reversal rate among $z_{\mathrm{orig}} < 0$,
       - `top1_changed_rate` and `top1_became_Aprime_rate`,
       - `Aprime_rank_orig_median`, `Aprime_rank_swap_median`, `Aprime_rank_gain_mean/median`, `Aprime_rank_improved_rate`,
       - Missing **`τ=0.005` evicted row** across all 3 seeds, and
       - **Compacted-cache vs. teacher-forced swap parity check** (`prefill_compacted_cache + decode_step_compacted` on the exact same interventions for `Jacobian` `τ ∈ {0.05, 0.005}`, `s42`, confirming masked eviction matches physically compacted KV cache on the interventions!).
     - **Closed-Loop Jittered `Pause64` `PatchChangeEvict` (3 seeds):** Add exact closed-loop `patch_change_evict=True` rollout evaluation on `standard_mrope_2tier_w4` across all 3 seeds on Jittered `Pause64` (closing the reviewer's `G12A-3` gap).
  3. **Stage 13C — Complete the True `2×2` Clock × Novelty-Bias Factorial (`wallclock_jacobian_2tier_w4`, `81.9M`, `s42`, Priority 3):**
     - Train the missing 4th cell **`wallclock_jacobian_2tier_w4`**: identical 2-tier `(W=4, W=2)` layout, `81.62M` parameters, identical causal patch-matched EMA novelty detector driving $\beta\log(g_{f,p,k}+\varepsilon)$ key bias (with identical 20% log-linear $\varepsilon: 50 \to 10^{-4}$ annealing) and physical eviction (`g > τ`), **but using standard wall-clock frame index $t = f$** for archive temporal RoPE with zero helical decay ($\lambda_k \equiv 0$, so zero confounding wall-clock exponential decay).
     - Train identically to Stage 8B-v2 / Stage 12A (`3,000` steps, `s42`, `147.5M` tok) and run the complete Stage 12A/13B teacher-forced + full-grid $\alpha$ + `n=128` counterfactual swap + exact/jittered/natural/static closed-loop rollout suite, completing the exact `2×2` table:
       - `{Wall-Clock, Event-Clock} × {β=0 No Novelty Bias, β=1 Log-Novelty Bias}` = `{M-RoPE, Wall-Clock Jacobian, Helical, Jacobian Helical}`.

---

## 1. Budget Caps & Hard Stop Rules

| Sub-Stage | Scope | Est. H100 Cost | Hard Cap |
|---|---|---:|---:|
| **Stage 13A (`197M` Exact-Parity CG Streaming)** | Parity gate + exact-prefix `base_2tier_dense` (`flash_attn_with_kvcache` & exact masked SDPA) vs zero-clamp `Jacobian` (`τ ∈ {0.05, 0.005}`) at `pf=1024 → gf=16` (`B ∈ {1,8,16,32}`) AND `pf=1024 → gf=64` (`B ∈ {1,8,16}`) | `$1.10` | `$2.50` |
| **Stage 13B (Full-Grid α + `n=128` Swap + Jittered PCD, 3 Seeds)** | Eval-only across `{42, 101, 202}` (+ `s42` `ema_fox`, `helical_2tier`, `wallclock_jacobian`): all-64-patch `n=8` clip $\alpha$-audit (stratified changed/static), `n=128` upgraded swap + compacted-cache parity, and 3-seed closed-loop jittered `PatchChangeEvict` | `$1.30` | `$2.50` |
| **Stage 13C (`wallclock_jacobian_2tier_w4` Train + Full Eval)** | Train `81.9M` `wallclock_jacobian_2tier_w4` (`3,000` steps, `s42`) + full Stage 12A/13B TF/swap/α/rollout evals | `$1.20` | `$2.20` |
| **Total Stage 13 (Option A+)** | Complete Priority 1–3 + `gf=64` streaming closure | **`~$3.60`** | **`$7.20`** |

---

## 2. Pre-Registered Quantitative PASS / FAIL Gates (Reported Verbatim Regardless of Outcome)

### Stage 13A — Exact-Parity, Zero-Clamp Streaming CUDAGraph (`197M`)
- **G13A-1 (Exact Semantic Parity & Zero Clamps):**
  - On identical forced tokens across frame boundaries (`128` consecutive steps across a frame shift), BOTH the timed `base_2tier_dense` CUDAGraph path AND `jac_evict` (`τ ∈ {0.05, 0.005}`) CUDAGraph paths match `VideoWorldModel.prefill_compacted_cache + decode_step_compacted` to bf16 numerical precision (`mean_abs_logit_diff <= 0.05`, `top1_match >= 98%`, with `fp32` unit test `< 1e-4` locally).
  - `overflow_clamps == 0` across **every single regime** (`B ∈ {1, 8, 16, 32}`, `gf ∈ {16, 64}`, `τ ∈ {0.05, 0.005}`).
- **G13A-2 (Exact-Baseline Streaming Speedup & Prefill Amortization):**
  - Against the **fastest semantically-exact `base_2tier_dense`** baseline at `pf=1024`, physically compacted `Jacobian (2-tier)` (`τ=0.05`) achieves:
    - `>= 1.50×` decode speedup at `B=8` and `>= 2.00×` at `B=16/32` (`gf=16` and `gf=64`),
    - Strictly higher end-to-end (prefill + decode) speedup at `gf=64` than at `gf=16` across all batch sizes (quantifying prefill amortization candidly, including whether `B=1` crosses `> 1.00×` E2E at `gf=64`),
    - `>= 2.5×` lower true `max_memory_allocated()` decode peak VRAM at `B=16/32`.

### Stage 13B — Full-Grid Removed Mass & Upgraded `n=128` Counterfactual Swap
- **G13B-1 (Full-Grid Spatial Coverage & Motion-Stratified Removed Mass $\alpha$):**
  - Confirm `unique_patches == 64`, `unique_rows == 8`, `unique_cols == 8` across all `n=8` clips (`144f` & `Pause64`), `max_bound_violation <= 1e-2` (bf16; `0.00` in fp32), and report full-grid + changed-query + static-query `p50 / p95 / p99 / max` for both `τ=0.05` and `τ=0.005`.
  - Confirm full-grid `Jacobian (2-tier)` (`τ=0.005`) satisfies `p50(α) <= 0.01` and `p95(α) <= 0.05` across all 3 seeds on both `144f` and `Pause64`, and cuts `p50(α)` by `>= 20×` relative to unweighted `Helical (2-tier, β=0)`.
- **G13B-2 (Upgraded `n=128` Counterfactual Swap & Compacted-Cache Parity):**
  - Across `n=128` paired distant-history interventions (3 seeds), physically evicted `Jacobian (2-tier)` (`τ=0.05` and `τ=0.005`) retains `>= 90%` of dense `Jacobian`'s mean directional log-odds shift $\Delta_{\mathrm{swap}}$, beats `M-RoPE (2-tier)`, `Sink+W`, `FoX (2-tier)`, and `PatchChangeEvict` on `3/3` seeds on $\Delta_{\mathrm{swap}}$, preference reversal rate, and $A'$ rank gain, and matches the physically compacted KV cache path (`prefill_compacted_cache + decode_step_compacted`) within `|Δ_swap_diff| <= 0.02` nats on `s42`.
- **G13B-3 (Closed-Loop Jittered `Pause64` `PatchChangeEvict`):**
  - Report 3-seed closed-loop Jittered `Pause64` FVD (`R(2+1)D`, I3D), PSNR, LPIPS, and live KV for `M-RoPE + PatchChangeEvict` directly alongside `Jacobian (2-tier)` (`τ=0.05` / `τ=0.005`).

### Stage 13C — True `2×2` Clock × Novelty-Bias Factorial (`wallclock_jacobian_2tier_w4`, `81.9M`, `s42`)
- **G13C-1 (Causal Separation of Event Clock from Novelty-Weighted Eviction):**
  - Report all 4 cells (`M-RoPE`, `Wall-Clock Jacobian`, `Helical β=0`, `Jacobian Helical`) on ID `24f`, `3× FPS`, `144f` dense & distant-only NLL, `Pause64` (`f76 Ch`, `Δ_all`, exact/near freezes, FVD), `W_prot=0` eviction KL (`τ=0.05`, `τ=0.005`), full-grid $\alpha$, `n=128` counterfactual swap, jittered `Pause64`, natural pauses, and static negative control.
  - Hypothesis tested cleanly (reported verbatim whether confirmed or refuted): adding $\beta\log(g{+}\varepsilon)$ to wall-clock M-RoPE (`Wall-Clock Jacobian`) dramatically cuts `W_prot=0` eviction KL (`>= 10×` vs `Helical β=0` / `PatchChangeEvict`), **while** adding the event clock (`Jacobian Helical` vs. `Wall-Clock Jacobian`) further reduces `3× FPS` NLL, `Pause64 Δ_all`, `144f` distant-only NLL, and post-pause rollout FVD — isolating each mechanism's independent causal contribution.
