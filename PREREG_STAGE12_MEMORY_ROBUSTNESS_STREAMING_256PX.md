# Pre-Registration: Stage 12 — Distant Causal Memory, Non-Duplicate Robustness, True Streaming H100 Latency, & Loss-Gated `256×256` Retry

- **Date:** 2026-12-28 (locked before launching any Stage 12 Modal GPU jobs)
- **Repository:** `metanoetes/helical-mrope` (post-`9819175`)
- **Trigger:** External quantitative review (`7.0/10` Weak Accept with executed notebook `helical_mrope_review.ipynb`) validated our core event-clock + log-novelty bias + physical KV eviction architecture, and identified four highest-priority scientific/systems gaps plus two code/scorecard fixes:
  1. **Priority 1 (Genuine Distant Recall & Removed-Mass Bound):** `strict_mid_reexp_mask` did not exclude target tokens that reappeared inside the recent 24-frame window or sink frames; we must measure exact contamination rate, re-score under a strict `distant_only` mask, run a **controlled counterfactual distant-history swap** (identical sinks + recent 24f + actions, swapping only the distant memory cue), and empirically audit per-layer **removed softmax mass $\alpha$** vs. the analytical bound $\|y - y_{\mathrm{kept}}\|_2 \le 2\alpha\max_i\|v_i\|_2$.
  2. **Priority 2 (Beyond Artificial Exact Repeats & Clean `2×2` Factorial):** Separate the event clock from log-novelty key weighting in a matched `2×2` factorial at `81.9M` (`M-RoPE 2-tier`, `EMA-FoX`, **`Helical 2-tier β=0`**, `Jacobian 2-tier`), compare against **exact-duplicate-frame skipping** and **patch-change-detector eviction** at matched KV budget, and evaluate on **(a) naturally occurring low-motion DROID pauses**, **(b) camera-jitter + sensor-noise Pause64**, and **(c) a genuinely static zero-action negative control** measuring spurious movement.
  3. **Priority 4a (True End-to-End Streaming H100 Throughput):** Replace/supplement fixed-position `CUDAGraph` replay with **continuously evolving streaming autoregressive generation** on real trained `197M` checkpoints (`512f` & `1,024f` prompts generating fresh evolving frames with live EMA, live clock updates, and live in-place compaction), reporting prefill time, end-to-end generation time, `p50`/`p95` per-frame latency, true `max_memory_allocated()` peak VRAM, and both KV ratios (vs. timed 2-tier baseline AND vs. 4-group dense).
  4. **Priority 4b (Loss-Gated `ε`-Annealing Retry on Native `256×256`):** Test whether delaying `ε`-annealing (`50 → 1e-4`) until `16×16` spatial syntax converges (loss-gated / late warmup) rescues `Jacobian (2-tier)` from its Stage 9B failure (`KL = 0.181` vs `≤ 0.02`, `96f` drift `2.590`).
  5. **Explicit Scope Boundary (Priority 3):** Multi-minute autonomous simulation under novel *commanded* controller actions with object tracking / contact physics requires an interactive simulator environment beyond offline DROID `observation.state` and is scoped honestly as future work.

---

## 1. Budget Caps & Hard Stop Rules

| Sub-Stage | Scope | Est. H100 Cost | Hard Cap |
|---|---|---:|---:|
| **Stage 12A-train (`2×2` cell)** | Train 1 missing `81.9M` DROID action-cond arm: `helical_2tier_w4` (identical 2-tier `(W=4,W=2)` + EMA clock + T-RoPE, `β=0`, `3,000` steps, `s42`, bit-identical Stage 8B-v2 setup) | `$0.90` | `$1.50` |
| **Stage 12A-eval (P1 + P2)** | Eval-only on existing 3-seed `81.9M` checkpoints + `helical_2tier_w4` (`s42`): `distant_only` re-exposure + leak rate, controlled counterfactual distant-history swap (`n ≥ 128` positions), removed-mass $\alpha$ quantiles (`p50/p90/p95/p99/max`), natural DROID pauses (`n=32`), jittered/noisy Pause64 (`±1px` + `σ=4/255`, `n=32`), static zero-action negative control (`n=32`), and equal-KV `ExactFrameSkip` / `PatchChangeEvict` baselines | `$1.60` | `$3.00` |
| **Stage 12B (P4a Streaming `197M`)** | True end-to-end evolving streaming autoregressive generation on trained `197M` (`M-RoPE 2-tier` vs `Jacobian 2-tier` physical compaction `τ ∈ {0.05, 0.005}`) at `pf ∈ {512, 1024}` generating `gf=16` fresh frames (`1,024` tokens) at `B=1` and `B=8` (plus `B=16` if fits), logging prefill ms, end-to-end gen ms, `p50`/`p95` ms/frame, `max_memory_allocated()`, and both KV ratios | `$0.70` | `$1.50` |
| **Stage 12C (P4b `256×256` Retry)** | Retrain ONLY `jacobian_helical_2tier_w4` (`81.9M`, `3,600` steps, `s42`) on existing `/vol/droid_vq16x16_256px_v1` with **loss-gated `ε`-annealing** (hold `ε=50.0` until `step ≥ 1,200` AND `val_ov ≤ 2.40` [fallback trigger at `step=2,000` so ≥800 steps remain], then log-linear anneal `50 → 1e-4` over `800` steps, holding `1e-4` for the final `≥ 800` steps) + exact Stage 9B Evals A–E + `96f` & `Pause64` RGB rollouts | `$1.80` | `$3.00` |
| **Total Stage 12** | Full Option 3 closure | **`~$5.00`** | **`$9.00`** |

---

## 2. Pre-Registered Quantitative PASS / FAIL Gates (Reported Verbatim Regardless of Outcome)

### Stage 12A — Genuine Distant Memory, Robustness, & `2×2` Disentanglement
- **G12A-1 (Strict Distant-Only Re-Exposure & Counterfactual Swap):**
  - Report exact fraction of old `strict_mid_reexp_mask` tokens that were contaminated by recent `[f-24, f)` or sink `[0, 2)` copies on DROID `144f`.
  - Under `strict_distant_only_reexp_mask`, `Jacobian (2-tier)` (3-seed mean, dense and `τ=0.05` evicted) achieves strictly lower distant-only NLL than `M-RoPE (2-tier)` and `Sink(2)+W(22)` on `3/3` seeds.
  - On the **controlled counterfactual distant-history swap** (sinks `[0..1]`, recent `[f-24..f-1]`, and actions bit-identical; only distant `[2, f-24)` patch swapped `A → A'`): `Sink(2)+W(22)` confirms `Δ_swap = 0.0000` sanity check, while physically evicted `Jacobian (2-tier)` (`τ=0.05`, `~10%` KV) retains **`≥ 85%` of dense `Jacobian`'s directional counterfactual sensitivity `Δ_swap`** and beats `M-RoPE (2-tier)` and `FoX (2-tier)` on `3/3` seeds.
- **G12A-2 (Removed Attention-Mass $\alpha$ Audit):**
  - Across all 12 layers on DROID `144f` and `Pause64` (`W_prot=0, τ=0.05`), `Jacobian (2-tier)` achieves median removed attention mass `p50(α) ≤ 0.01` and `p95(α) ≤ 0.10`, strictly lower than `Helical (2-tier, β=0)` and `FoX (2-tier)` at matched eviction thresholds, with empirical $\|y - y_{\mathrm{kept}}\|_2 \le 2\alpha\max_i\|v_i\|_2$ holding identically.
- **G12A-3 (Beyond Exact Duplicates — Natural Pauses, Jittered Pause64, & Static Negative Control):**
  - **Jittered/Noisy Pause64 (`±1px` + `σ=4/255`):** `M-RoPE + ExactFrameSkip` fails to collapse jittered pauses (eviction drops near `0%`), whereas physically evicted `Jacobian (2-tier)` (`τ=0.05`) still evicts `≥ 70%` KV, maintains strictly lower `R(2+1)D` / `I3D` FVD and fewer exact/near freezes than `M-RoPE (2-tier)`, `M-RoPE + ExactFrameSkip`, `M-RoPE + PatchChangeEvict` (matched KV), `FoX`, and `Sink+W` on `3/3` seeds.
  - **Natural Low-Motion DROID Pauses (`n=32` real un-synthesized stationary spans):** Report teacher-forced resumption NLL and closed-loop resumption FVD/PSNR/Mot-PSNR/freeze counts honestly across all 3 seeds (exploratory/confirmatory check).
  - **Genuinely Static Zero-Action Negative Control (`n=32`, 64f pause + 16f `Δq=0`):** `Jacobian (2-tier)` (dense and evicted) does NOT hallucinate spurious motion — mean static agreement `same_frac ≥ 0.90` and RGB PSNR vs. static ground truth within `≤ 0.5 dB` of `M-RoPE (2-tier)` (no spurious-movement failure!).
- **G12A-4 (`2×2` Clock × Key-Weighting Factorial at `81.9M`, `s42`):**
  - `Helical (2-tier, β=0)` isolates the event clock vs. `M-RoPE (2-tier)` (cutting `Pause64 Δ_all` substantially), while `Jacobian (2-tier, β=1)` cuts `W_prot=0` eviction KL by `≥ 10×` relative to `Helical (2-tier, β=0)`, directly separating temporal indexing from trainable eviction at identical 2-tier layout and parameter count.

### Stage 12B — True End-to-End Continuously Evolving Streaming `197M` Benchmark
- **G12B-1:** On fresh continuously evolving `197M` generation (`pf=1,024 → gf=16`, live EMA/clock/compaction inside the decode loop, zero fixed-position replay), physical compaction (`τ=0.05`) achieves **`≥ 1.15×` end-to-end streaming decode speedup at `B=1` and `≥ 1.50×` at `B=8`/`B=16`** (reporting prefill ms, gen ms, `p50`/`p95` ms/frame, `torch.cuda.max_memory_allocated()`, and both timed-2T and 4-group KV ratios candidly).

### Stage 12C — Loss-Gated `ε`-Annealing `256×256` Retry
- **G12C-1 (Rescuing Stage 9B `256×256` Gate):** Under loss-gated `ε`-annealing, `81.9M` `256×256` `Jacobian (2-tier)` (`3,600` steps, `s42`) achieves:
  - `ID 16f Ov ≤ 2.013` (within `+0.02` of `M-RoPE 2-tier`'s `1.993`),
  - `96f (24.6k tok) Ov ≤ 1.636` (beating dense `M-RoPE 2-tier` instead of drifting to `2.590`),
  - `96f` `W_prot=0` eviction (`τ=0.05` or `τ=0.005`) **`KL ≤ 0.02`** (vs. Stage 9B's failed `0.181`) at `≥ 75%` eviction, and
  - Closed-loop `96f` PSNR `≥ 19.0 dB` (eliminating Stage 9B's `16.88–17.83 dB` visual washout).
  If any sub-gate fails, we report the failure verbatim as a persistent `16×16` high-spatial-entropy boundary!
