# Pre-Registration: Stage 10 — Matched `82M` `FoX (2-tier)`, `EMA-FoX (2-tier)`, & `CoPE (2-tier)` Head-to-Head Closure (`PREREG_STAGE10_FOX_BASELINE.md`)

- **Status:** LOCKED BEFORE IMPLEMENTATION / EXECUTION
- **Budget Cap:** **`$13.50`** total (`Part A Seed-0 PoC + Rollouts: ~$3.90 / $5.00 cap`; `Part B 3-Seed Closure: ~$7.40 / $8.50 cap`), fitting strictly inside the **`$14.902` unspent reserve** (`$85.098 / $100.00` spent across Stages M0–9).
- **Trigger:** External adversarial referee audit (DeepSeek Pro v4-pro) identifying the absence of matched `82M` real-video `FoX` (Lin et al., ICLR 2025) and `CoPE` (Golovneva et al., NeurIPS 2024) baselines as the single decisive untested gap for the novelty claim.
- **Scope:** `/Users/peterwei/wokshop/helical-mrope` only. Zero edits to frozen Stages M0–9 result JSONs or cached baseline checkpoints.

---

## 1. Scientific Question & Why Three Matched Arms Are Required

At toy scale (`visual_kv_overwrite` & `visual_bandpass_offset`), pole-free annealed `jacobian_helical_frame_qk` beats `temporal_fox` across every split (`0.987` vs. `0.292` `Stale-100×`, `0.985/0.994` vs. `0.586/0.327` `Hold-200×`, `0.65–0.69` vs. `0.10–0.12` bandpass; [`results/jacobian_2dt_eps50_anneal.json`](results/jacobian_2dt_eps50_anneal.json)). However, no `FoX` or `CoPE` arm has yet been trained at `82M` on real video (`DROID`), leaving three distinct reviewer hypotheses untested:

1. **H1 (Authentic FoX sufficiency):** Does published **Forgetting Transformer (`FoX`, Lin et al., ICLR 2025)**—with a learned token-local forget gate, no temporal RoPE, and the identical 2-tier `(W=4, W=2)` local ruler layout—already prevent `Pause64` freezing (`0/32`) and `144f` collapse?
2. **H2 (EMA-gated FoX ablation):** If `FoX` fails on `Pause64` due to token-local forget-gate blowup during static frames (analogous to FoX's `4.604×` ambient-noise blowup in 1D speech), what happens when monotonic decay is driven by **our exact 1-frame-lagged patch-matched EMA novelty clock** (`EMA-FoX`, zero temporal RoPE, zero Jacobian dwell bias `β = 0`)? This cleanly isolates the marginal contribution of temporal rotary phase $R_T(C_f)$ and key-folded dwell bias $\log(g_{f,p,k} + \varepsilon)$.
3. **H3 (Query-conditioned CoPE counting):** Does **CoPE (Golovneva et al., NeurIPS 2024)** lifted cleanly to strictly raster-causal frame-level temporal counting on archive groups `hk = 0, 1` match or beat `Jacobian (2-tier)` on `FPS3x`, `144f`, `Mid-ReExp 24+`, and `Pause64`, and at what systems/memory cost?

---

## 2. Exact Non-Strawman Arm Specifications (`81.9M` Action-Cond / `81.8M` Uncond, `12L, d=768, H_q=12, H_kv=4, d_head=64`)

All three new arms share **identical** `SwiGLU` MLPs, per-head QK-RMSNorm, `rope_base = 10,000`, `2D (H, W)` spatial M-RoPE planes (`(12, 12)` spatial pairs preserved intact so intra-frame 2D geometry is never sabotaged), exact **role-split 2-tier FlexAttention rulers (`hk = 2: W = 4`, `hk = 3: W = 2`)**, WGMMA-aligned `d_ff % 16 == 0`, and `< 0.40%` parameter parity vs. `standard_mrope_2tier_w4` (`81.91M` act-cond / `81.81M` uncond):

| New Arm | Archive Groups (`hk = 0, 1`) Mechanism | Spatial `(H,W)` & Rulers (`hk=2,3`) | `d_ff` (`% 16 == 0`) | Target Params (`82M` Act-Cond) | Causal Leak Test |
|---|---|---|---:|---:|---|
| **`fox_dekker_2tier_w4`** *(Authentic FoX, Lin et al. ICLR 2025)* | Per-token linear forget gate $f_{t,k} = \operatorname{softplus}(-(w_k^\top x_t + b_k)) \ge 0$ (Lin et al. `logspace` bias init calibrated to 24–144f video horizons: per-token decay `[0.0005, 0.005]` $\approx$ `[0.032, 0.32]`/frame), cumulative log-decay $F_{m,k} = \sum_{t \le m} f_{t,k}$ packed exact via 14-bit Dekker `60+4` into unmodified FlashAttention (`T`-RoPE disabled, `inv_freq_t = 0`, `β = 0`). | Identical `2D (H,W)` RoPE + `(W=4, W=2)` `FlexAttention` rulers | `2048` | `~81.90M` (`-0.01%`) | `0.000000` (strictly per-token causal prefix sum) |
| **`ema_fox_2tier_w4`** *(Shared-Clock Monotonic Decay Ablation)* | Identical 1-frame-lagged patch-matched EMA novelty clock $C_{f,k} = \sum_{\tau < f} g_{\tau,k}$ (`d_g=32`, mean pool, deadzone `0.06`, `γ_max=0.95`, `φ_k=0`) driving Dekker `60+4` decay $-\lambda_k(C_{f_m,k}-C_{f_n,k})$, with **no temporal RoPE** (`inv_freq_t = 0`) and **no Jacobian bias** (`β = 0`). | Identical `2D (H,W)` RoPE + `(W=4, W=2)` `FlexAttention` rulers | `2016` | `~81.62M` (`-0.36%`, exact match to `jacobian_helical_2tier_w4`) | `0.000000` (1-frame lag) |
| **`cope_frame_2tier_w4`** *(Strictly Raster-Causal Frame-Level CoPE, Golovneva et al. NeurIPS 2024)* | Archive groups compute strictly causal frame-level query-conditioned gates $g_{f_m, f_n, k} = \sigma(\langle q_{m,k}^{\text{cope}}, \bar{k}_{f_n, k}^{\text{cope}} \rangle)$ using mean-pooled completed prior-frame summaries $\bar{k}_{f_n,k}$ ($f_n < f_m$; zero intra-frame leak), reverse-cumsummed to $p_{f_m, f_n, k} = \sum_{\tau = f_n}^{f_m - 1} g_{f_m, \tau, k} \in [0, p_{\max}]$ ($p_{\max} = 32$), linearly interpolating learned position embeddings $e_{k,0..p_{\max}}$ (`d_cope = 16`, projected into additive temporal logit bias $q_m^\top e[p_{f_m, f_n}]$ per CoPE Eq. 3–4; `T`-RoPE disabled on archive groups). | Identical `2D (H,W)` RoPE + `(W=4, W=2)` `FlexAttention` rulers | `2048` | `~81.94M` (`+0.04%`) | `0.000000` (strictly $f_n < f_m$ prior-frame keys) |

> **Anti-Strawman Safeguards (`PREFLIGHT_CHECKLIST.md`):**
> - Every new arm gets the **exact same** `(W=4, W=2)` local sliding-window rulers as `standard_mrope_2tier_w4` and `jacobian_helical_2tier_w4`.
> - Every new arm keeps intact `2D (H, W)` spatial M-RoPE (so FoX and CoPE do not lose 2D image geometry).
> - `fox_dekker_2tier_w4` uses 14-bit Dekker double-`bf16` (no single-`bf16` precision cliff and no custom-kernel handicap) and authentic `logspace` bias initialization verified in Seed-0 X-ray to avoid premature total forgetting or flat zero decay.
> - Local CPU unit tests (`$0`) must verify `0.000000` future-patch perturbation leak, exact `d_ff % 16 == 0`, `< 0.40%` param parity, and exact prefill-vs-`T=1`-decode KV-cache parity (`< 1e-4` `fp32`) for all three arms **before** any Modal H100 launch.

---

## 3. Two-Phase Execution & Exact Cost Ledger

### Part A — Seed-0 (`seed = 42`) Action-Conditioned `81.9M` PoC + Gate/Clock X-Ray + Flagship Rollout Closure (`~$3.90`, Cap `$5.00`)
Reuses cached `/vol/droid_vq8x8_4m_act_v1/` (`4.05M` frames) and exact `modal_stage8b_action_cond_82m.py` + `modal_stage9d1_fvd_and_5fps.py` hyperparameters (`3,000` steps, `B=32, micro_bs=8`, `147.5M` tok/arm, `lr_max=4e-4`, `lr_min=4e-5`, identical `eval_rng=2026` clips):

1. **Train 3 new arms in parallel (`3× H100`, `seed = 42`):**
   - `fox_dekker_2tier_w4` (~10 min, `~$0.75`)
   - `ema_fox_2tier_w4` (~13 min, `~$0.95`)
   - `cope_frame_2tier_w4` (~15 min, `~$1.10`)
   - Runs full Evals A–E (`ID 24f`, `act_dCh`, `FPS3x`, `144f` Ov/Ch/St + strict `Mid-ReExp 24+`, `Pause64 f76 & Δ_all`, equal-KV `Sink+W` & gate-threshold eviction KL at `W_prot = 0` for `fox_dekker` / `ema_fox`, plus gate/forget-rate distribution X-ray across ID, `Pause64`, and `144f`).
2. **Paired Flagship Rollout Eval (`1× H100`, ~15 min, `~$1.10`):**
   - Evaluates the 3 new checkpoints alongside already-saved `stage8b` `jacobian_helical_2tier_w4` and `standard_mrope_2tier_w4` checkpoints on:
     - Flagship **`5 fps 3.2s Zero-Action Pause64`** (`n = 32, pf = 76, gf = 16, T = 0.85`): K400 3D FVD, KVD, Mot-PSNR, exact & near freeze counts (two-sided Fisher exact test vs. `Jacobian`).
     - **`Mid-ReExp 24+` Occlusion Re-Exposure Rollouts** (`n = 32, pf = 112, gf = 16, T = 0.85`): Full & re-exposed-patch PSNR / SSIM11 / LPIPS.
     - **Unbiased `n = 128, K = 1` Pareto Frontier** (`15 fps, 112→128, T = 0.85`): K400 FVD, DINOv2 AppMMD², Mot-PSNR, LPIPS, and live KV%.
3. **Mandatory Gate-0 X-Ray Stop Check (`PREFLIGHT_CHECKLIST §1.3`):**
   - Inspect forget-gate / CoPE-gate histograms before unlocking Part B. If `fox_dekker_2tier_w4` or `cope_frame_2tier_w4` shows pathological saturation (`>95%` saturated at `0` or `1` due to init), diagnose and fix init on Seed 0 first so Part B never tests a mis-initialized baseline.

### Part B — 3-Seed Confirmatory Closure (`~$7.40`, Cap `$8.50`, Unlocked ONLY After Part A Gate-0 Review)
1. **Unconditional `81.8M` DROID Table 1 Closure (`seeds {42, 101, 202}`, exact `modal_stage8c_multiseed_82m.py` protocol, `2,100` steps):**
   - `fox_dekker_2tier_w4` × 3 seeds (`~$1.75`) + strongest of `{ema_fox_2tier_w4, cope_frame_2tier_w4}` × 3 seeds (`~$1.85`) = **`~$3.60`**.
2. **Action-Conditioned `81.9M` DROID Table 3 Closure (`seeds {101, 202}`, exact `modal_stage8b` protocol, `3,000` steps):**
   - `fox_dekker_2tier_w4` × 2 seeds (`~$1.55`) + strongest of `{ema_fox_2tier_w4, cope_frame_2tier_w4}` × 2 seeds (`~$2.25`) = **`~$3.80`**.
3. **Exact paired 3-seed t-tests (`df = 2`)** vs. saved `jacobian_helical_2tier_w4` seeds `{42, 101, 202}` across every axis.

---

## 4. Pre-Registered Binary Decision & Falsification Gates (`F1`–`F4`)

Every outcome (pass OR fail) will be published verbatim in `PAPER.md` and `paper/main.tex`:

- **Gate `F1` (`Pause64` Non-Freezing & Drift):** On flagship `5 fps 3.2s Zero-Action Pause64` (`n = 32`), `Jacobian (2-tier)` (`0/32` exact, `1–2/32` near, FVD `100.0–104.3`, `5.9%` KV) beats `fox_dekker_2tier_w4` and `cope_frame_2tier_w4` by either (a) `≥ 5/32` fewer exact/near freezes (Fisher `p < 0.05`) OR (b) `≥ 10` FVD points lower AND `≥ 3×` lower teacher-forced `Pause64 Δ_all`.
  - *Falsification rule:* If `fox_dekker_2tier_w4` achieves `≤ 2/32` exact freezes and `FVD ≤ 105`, we will report explicitly that authentic FoX already solves dense post-pause freezing and restrict our novelty claims to occlusion re-exposure (`F2`) and lossless `W_prot = 0` physical KV eviction (`F3`).
- **Gate `F2` (Occlusion Re-Exposure `Mid-ReExp 24+` & `n = 128` Pareto):** `Jacobian (2-tier)` beats `fox_dekker_2tier_w4` and `ema_fox_2tier_w4` on strict `Mid-ReExp 24+` by `≥ 0.15` nats (3-seed paired `p < 0.05` in Part B) AND holds strictly lower `DINOv2 AppMMD²` on `n = 128 K = 1` rollouts.
- **Gate `F3` (`W_prot = 0` Physical KV Eviction Fidelity):** At matched `~85%–90%` archive KV eviction (`W_prot = 0`, `144f`), `Jacobian (2-tier)` (`KL = 0.0012–0.0047`) achieves **`≥ 10×` lower eviction KL** than both `fox_dekker_2tier_w4` and `ema_fox_2tier_w4` (testing whether the key-folded log-dwell bias is strictly required for lossless physical KV deletion).
- **Gate `F4` (Causality & Systems Parity):** All three new arms pass `0.000000` future-patch leak and KV-cache decode parity tests locally before GPU execution; `cope_frame_2tier_w4` training/decode latency and KV-memory footprint are benchmarked directly against `jacobian_helical_2tier_w4` to quantify the practical cost of query-conditioned position tables vs. write-once Dekker KV caches.
