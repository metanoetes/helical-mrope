# Pre-Registration: Stage 17 — Locked Single-Config Fresh Held-Out DROID Test & Unified Quality–Systems Closure (TMLR Submission)

**Date:** 2026-12-29  
**Repository:** `helical-mrope` (`v2.1.4` → TMLR submission closure)  
**Hard Modal H100 Spend Cap:** `\$8.50` (expected `\$5.50–\$7.00` across 3-seed command-only `v2.1` training + fresh held-out evaluation + same-container trained-checkpoint `CUDAGraph` systems benchmark)

---

## 1. Motivation & Locked Operating Point

External pre-submission review identified three decisive empirical closures needed before TMLR submission:
1. **Validation-split reuse:** Stages 8–16 reused the same 64 `DROID` validation episodes (`perm[:64]` of `val_160`) across iterative architecture decisions.
2. **Split quality vs. systems operating points:** Headline `197M` `v2.1` systems numbers used a weight-grafted checkpoint at $\tau = 0.05$, whereas principal quality metrics were measured on trained `81.9M` checkpoints at $\tau = 0.005$ (and realized-state vs. separate 4-channel command-only runs).
3. **Stronger memory & deployment regimes:** Need fresh-episode command-only rollouts covering natural stationary pauses, camera/scene cuts, static controls, coherent multi-patch (`2×2`) occluded-region swaps, episode-level + seed-level uncertainty, and the batch-1 (`B=1`) latency crossover on a **trained** checkpoint at its exact quality threshold.

**Locked Primary Configuration (zero tuning on test):**
- **Architecture:** `event_evict_2ch_nope_2tier_w4` (`v2.1`: `81.91M`, 12L, `d=768, H_q=12, H_kv=4, d_head=64, d_ff=2016`, `λ=0`, 2-ch key-folded log-novelty bias + 2 unrotated `NoPE` content channels, 2 archive groups + 2 local event-clock rulers `W=(4,2)`).
- **Conditioning:** **Strictly command-only** (`actions_f16.pt` only; zero realized `states_f16.pt` at train or test time), using exact causal 1-frame shift `u_drive[f] = u[f-1]`, `du_cmd[f] = u_drive[f] - u_drive[f-1]`, normalized strictly with `train_eps` statistics.
- **Eviction Threshold:** **$\tau = 0.005$** ($W_{\mathrm{prot}} = 0$, frame 0 kept) — locked identically across **every** quality, KL, rollout, and live `CUDAGraph` latency/VRAM measurement.
- **Seeds:** `{42, 101, 202}` (`3,000` steps, identical hyperparameters to Stages 14C and 16A).

---

## 2. Strictly Disjoint Fresh Held-Out Test Split

From `/vol/droid_vq8x8_4m_act_v1/` (`14,037` aligned episodes; `11,903` train `is_val=False`, `1,536` `is_val=True` episodes with `length >= 160`):
- **Prior Val-64 (`NEVER touched here`):** `perm = np.random.default_rng(2026).permutation(len(val_160))`, `prior_val64 = val_160[perm[:64]]`.
- **Fresh Held-Out Test Pool (`1,472` strictly untouched episodes):** `fresh_pool = val_160[perm[64:]]`.
  - `fresh_test_64 = fresh_pool[:64]` (used for `ID24`, `3× FPS 72f`, `144f` on `[:48]`, `RegionSwap64`, `Swap128`, `SceneChange32`, `Exact/Jittered Pause64` & `Static32` on `[:32]`).
  - `fresh_nat_32`: top `32` natural-pause episodes mined strictly from `fresh_pool` (`perm[64:]`, zero overlap with `prior_val64` or Stage 12A/14C natural-pause episodes).
- **Mandatory Hard Assertions:**
  - `set(train_ids).isdisjoint(fresh_ids)`
  - `set(prior_val64_ids).isdisjoint(fresh_ids)`
  - `set(prior_val64_ids).isdisjoint(fresh_nat_ids)`
  - Persist sorted episode indices and their SHA-256 manifest in `results/stage17_tmlr_fresh_test.json`.

---

## 3. Matched Command-Only Baselines (Exact Same Fresh Split & Seeds)

1. **`standard_mrope_2tier_w4` (Dense)** — existing 3-seed command-only checkpoints in `/vol/droid_wm_82m_cmd_act_v1/` (`0` GPU retrain cost).
2. **`M-RoPE + Sink(2)+W(22)`** — fixed-window eviction on trained `standard_mrope_2tier_w4` (matched memory baseline).
3. **`M-RoPE + PatchChangeEvict`** — heuristic patch-change eviction matched to `v2.1` live KV budget.
4. **`jacobian_helical_2tier_w4` (4-ch `(1,1,1)` at $\tau=0.005$)** — existing 3-seed command-only checkpoints in `/vol/droid_wm_82m_cmd_act_v1/` (direct 4-ch vs. 2-ch comparison on fresh episodes).
5. **`event_evict_2ch_nope_2tier_w4` (`v2.1`, Dense & Evicted at locked $\tau = 0.005$)** — newly trained 3-seed command-only checkpoints saved to `/vol/droid_wm_82m_cmd_act_v1/`.

---

## 4. Six Pre-Registered Evaluation Axes & Dual Uncertainty Reporting

Every metric reports **both** 3-seed mean $\pm$ SD (`ddof=1`) **and** per-episode paired bootstrap 95% CIs (`2,000` resamples, RNG seed `202617`) pooled/averaged over episodes:

1. **Continuous `144f` & `3× FPS` Teacher-Forced + Eviction KL ($\tau = 0.005$):**
   `ID24`, `FPS3x Ov`, `144f Ov`, `DistOnly` (distant-only re-exposure absent from sinks `[0,2)` and recent `[f-24,f)`), `KL = D_KL(p_dense || p_evicted)` on frames `120..143`, full-grid removed mass `α_p50 / α_p95`, and live KV fraction.
2. **Coherent `2×2` Occluded-Region Swap (`RegionSwap64`) + Single-Patch `Swap128`:**
   - `RegionSwap64`: On fresh `144f` episodes, locate `64` distinct `(clip, frame, 2×2 block)` events where $\ge 3$ of the 4 contiguous patches reappear at `f ∈ [32, 136]` after complete absence across `[f-24, f)` and `[0, 2)`. Replace all earlier occurrences of that coherent `2×2` block in `[2, f-24)` with a coherent `2×2` block from a donor episode (absent from `[0, f)`). Score joint 4-patch log-odds shift $\Delta_{\mathrm{region}}$, retained log-odds ratio (evicted/dense), directional sensitivity, **exact pairwise region preference reversal rate** (model assigns higher joint log-prob to swapped region $A'$ than original $A$), and joint top-1 patch change rate.
   - `Swap128`: Single-patch swap continuity benchmark (`n = 128`), reporting mean log-odds shift, retained ratio, directional sensitivity, pairwise reversal, and top-1 change.
3. **Abrupt Scene / Camera Changes (`SceneChange32`):**
   - Stitch 32 fresh disjoint pairs `(Scene A [0..47], Scene B [0..31], Scene A [48..63])` (`96` frames total, strictly command-conditioned with zero-delta command across the cut). Score `SceneA_Return` NLL (frames `80..95`), `Overall` NLL, `KL(τ=0.005)`, and live KV% — proving abrupt scene changes do not corrupt eviction or erase pre-cut memory.
4. **Fresh Un-Synthesized Natural Pauses (`FreshNatPause32`, open-loop `T=0.85, p=0.90`):**
   - Mined strictly from `perm[64:]` (`32` episodes × `3` seeds = `96` rollouts). Score `R(2+1)D` FVD, `I3D` FVD, `PSNR`, `RAFT-Small` optical flow (`dir_acc_60deg`, `dir_cos`, `cumDispErr`), and live KV% at locked $\tau = 0.005$.
5. **Fresh Exact & Jittered `Pause64` + Static Zero-Command Control (`FreshPause32` / `FreshStatic32`):**
   - Open-loop rollouts (`32` eps × `3` seeds = `96` rollouts) at locked $\tau = 0.005$: exact/near freeze count, `R(2+1)D`, `I3D`, `RAFT-Small`, and static agreement %.
6. **Unified Same-Model, Same-Threshold Trained-Checkpoint H100 `CUDAGraph` Benchmark (`v2.1` Trained `81.9M` at $\tau = 0.005$ vs. Trained `M-RoPE (2-tier)`):**
   - Zero weight grafting; exact same container; exact same trained `81.9M` command-only `seed=42` weights evaluated in Axes 1–5; exact locked $\tau = 0.005$!
   - **Batched regime (`pf = 1,024 → gf = 16`, `65.5k` tokens):** `B ∈ {1, 8, 16, 32}` — mean & median `ms/frame`, prefill `ms`, E2E speedup, live decode peak `MiB/GiB`, live KV%, `0` clamps, and `128`-step exact top-1 parity ($\ge 99.0\%$).
   - **Explicit Batch-1 (`B = 1`) Crossover Sweep:** `pf ∈ {256, 512, 1024, 2048}` (`16.4k → 131.1k` tokens, `gf = 8`) — pinpointing the exact sequence length where trained `v2.1` at $\tau = 0.005$ crosses over dense `M-RoPE (2-tier)` at `B = 1`.

---

## 5. Pre-Registered Pass / Falsification Gates

| Gate | Criterion (Evaluated Strictly on Fresh Held-Out Split at Locked $\tau = 0.005$) |
|---|---|
| **H17-1 (Disjointness & Command Sanity)** | `0` episode overlap with `train` or `prior_val64`; `v2.1` `Δ_cmd > +0.10` nats on `fresh_test_64` ID24 (`0` NaN skips). |
| **H17-2 (Fresh Distant Memory & Eviction Fidelity)** | Evicted `v2.1` ($\tau=0.005$) beats dense `M-RoPE`, `Sink+W`, and `PatchChangeEvict` on fresh `DistOnly` (`3/3` seeds & episode bootstrap 95% CI `< 0`), with `KL <= 0.001` and `<= 20%` live KV. |
| **H17-3 (Coherent Region Swap & Scene Cuts)** | Evicted `v2.1` retains `>= 95%` of dense `RegionSwap64` log-odds response with strictly higher $\Delta_{\mathrm{region}}$ than `M-RoPE` and `Sink+W` (`3/3` seeds), and beats `M-RoPE` / `Sink+W` on `SceneChange32` return NLL with `KL <= 0.002`. |
| **H17-4 (Fresh Natural Pauses & Controls)** | Evicted `v2.1` beats `M-RoPE` on fresh `FreshNatPause32` `R(2+1)D` FVD and `RAFT-Small` `acc60` (episode 95% CI `> 0`), holds `<= 2/96` Exact `Pause64` freezes (vs. `> 40/96` `M-RoPE`), and keeps `>= 95%` static zero-command agreement. |
| **H17-5 (Unified Trained-Checkpoint Systems)** | On the **exact trained `81.9M` `v2.1` checkpoint at $\tau = 0.005$**, `128`-step parity `>= 99.0%` (`0` clamps), decode speedup `>= 1.5×` at `B = 32, pf = 1024` with `>= 2.5×` lower decode peak VRAM, and exact `B = 1` crossover curve reported candidly. |
