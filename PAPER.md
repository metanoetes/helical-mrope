# Helical M-RoPE: Proper-Time Transport and Physical KV Eviction for Causal Video World Models

**Author:** Peter Wei (`peterwei.org`)  
**Date:** December 2026  
**LaTeX Manuscript & Figures:** [`paper/main.tex`](paper/main.tex) · [`paper/helical_mrope.pdf`](paper/helical_mrope.pdf) · [`paper/generate_figures.py`](paper/generate_figures.py) · [`FINAL_PAPER_SUMMARY.md`](FINAL_PAPER_SUMMARY.md)

> **Status:** Complete manuscript covering Stages M0–9 (`30.2M` / `81.8M` unconditional + `81.9M` / `197M d_head=128` `4.05M`-frame action-conditioned + `256×256` high-resolution boundary studies, 5 real-video corpora, 3-seed moving-camera closure, canonical Kinetics-400 3D FVD + `5 fps 3.2s Pause64`, and real trained-weight H100 systems benchmarks; `$85.098 / $100.00` exact cumulative Modal H100 spend across all runs including failed/timed-out pilots, `$14.902` unspent reserve; Stage 10 matched 82M `FoX (2-tier)` head-to-head pre-registered in `PREREG_STAGE10_FOX_BASELINE.md`). Zero quarantined metrics (`32×4` JEDi proxy and direction-blind `ST-MMD²` strictly excluded).

---

## Abstract

Causal video Transformers using Multimodal Rotary Position Embeddings (`M-RoPE`), `VideoRoPE`, or `HoPE` advance temporal phase by wall-clock frame index $t$, causing phase drift, closed-loop visual collapse, and post-pause freezing under variable frame rates (`3×–4×` FPS), idle pauses (`Pause64`), and long-horizon rollouts (`5×–6×` training length). Offline frequency rescaling (`YaRN-T`) requires foreknowledge of horizon and frame rate and degrades under non-uniform pauses; fixed-window truncation (`StreamingLLM` / `Sink+W`) stabilizes short horizons only by amputating long-range scene memory.

We introduce **Helical M-RoPE**—the causal `2D+T` specialization of **Helical Gauge Attention**—combining:
1. a strictly raster-causal (`0.000000` future-patch leak), patch-matched event clock $C_{f,k} = \sum_{\tau < f} g_{\tau,k}$ ($d_g = 32$, $S_{-1,p,k} = \mathbf{0}$, $\gamma_k \in (0, 0.95)$) with exact `1/K` FPS-linear mean pooling;
2. a **pole-free proper-time change-of-variables dwell measure** (1D Jacobian log-weight $b_{f,p,k} = \log(g_{f,p,k} + \varepsilon)$, $\varepsilon: 50 \to 10^{-4}$) folded at zero extra channel or FLOP cost into the four existing 14-bit Dekker double-`bf16` helical coordinates inside QK-only attention (`value_mode="none"`); and
3. a **role-split 2-tier KV layout** pairing event-clock archive groups (`hk = 0, 1`) with fixed $WP$ local sliding-window rulers (`hk = 2: W = 4`, `hk = 3: W = 2`) via fused `FlexAttention`, using `-0.09%` to `-0.36%` *fewer* parameters than matched baselines.

Because near-static patches ($g_{f,p,k} \le \tau$) receive vanishing Jacobian weight, they are **physically evicted in-place from the KV cache** with zero 4D attention mask at decode time (`1.14×10⁻⁵` `fp32` parity). Across five real-video corpora (`> 6.2M` tokenized frames spanning `DROID`, continuously moving wrist camera `UC Berkeley RPT`, natural YouTube actions `UCF-101`, `UT Austin MUTEX`, and native `256×256` `DROID`) and `30M → 82M → 197M` scale:
- On unconditional `81.8M` `DROID` (3 seeds), `Jacobian (2-tier)` sweeps `3/3` seeds vs. matched `M-RoPE (2-tier)` across `3×` FPS (`p = 0.0092 / 0.0400`), `6×` horizon (`p = 0.0031 / 0.0347`), strict occlusion re-exposure (`Mid-ReExp 24+`, `p = 0.0865`), and **`17.5×` lower `Pause64` drift** (`+0.058` vs. `+1.017`, `t = -32.38, p = 0.0010`), evicting `89.1%` KV at `KL = 0.0012` (`0.00014` at `τ = 0.005`), while `Helical (1-tier)` wins `#1` ID (`1.733`, `p = 0.118`) and dense `Mid-ReExp` (`3.163`, `p = 0.0480`).
- On continuously moving wrist camera `UC Berkeley RPT` (3 seeds, `48` closed-loop rollouts), `Jacobian (2-tier)` sweeps `3/3` seeds on every teacher-forced axis (`#1` ID `2.331`, `p = 0.0315`; `12.5×`↓ `Pause64` drift, `p = 0.0115`; `86.5%` evict `KL = 0.014` / `81.8%` `KL = 0.0005`) and **`86.6%`-evicted `Jacobian (2-tier)` (`13.4%` KV) wins `#1` across all 48 closed-loop RGB rollouts (`22.74 dB`, `14.89 dB` Mot-PSNR [`+1.09 dB` above `copy_last_frame`], `0.8046 SSIM11`, `0.1319 LPIPS`)**, beating dense `M-RoPE (2-tier)` (`+2.07 dB, p = 0.0179`; Mot-PSNR `p = 0.0037`; SSIM `p = 0.0259`; LPIPS `p = 0.0348`) and `Sink(2)+W(22)` (`+1.20 dB, p = 0.0493`; Mot-PSNR `p = 0.0484`; SSIM/LPIPS `p = 0.171 / 0.250`).
- On action-conditioned `4.05M`-frame `DROID` (`81.9M` 3-seed → `197M d_head=128` single-seed), `Jacobian (2-tier)` cuts `Pause64` drift `20.5×` (`p = 0.0420`), improves `Mid-ReExp 24+` (`p = 0.0190`), wins `#1` on `n = 32` occlusion re-exposure rollouts (`17.97 dB / 18.57 dB` re-exposed patch PSNR at `12.0%` KV), **eliminates `5 fps 3.2s Zero-Action Pause64` freezing (`0/32` exact / `1–2/32` near freezes, canonical K400 `FVD = 100.0–104.3`, `KVD = 19.1–24.1` vs. `11–15/32` exact freezes [two-sided Fisher `p = 3.47×10⁻⁴` vs. `M-RoPE` and `p = 7.09×10⁻⁶` vs. `Sink+W`; near freezes `p ≤ 1.46×10⁻¹⁰`] and `FVD = 131.5–133.2` for all baselines including `Sink+W`)**, and scales to `197M` (`s42`) with training overhead amortized from `+44%` down to **`+14.2%`**, setting overall records on unbiased `n = 128, K = 1` **`#1 DINOv2 AppMMD² = 1.80`** (`11.6%` KV) and **`#1 Mot-PSNR = 13.36 dB`** (`14.7%` KV).
- On real trained `197M d_head=128` weights (`7.5%` live KV) on H100 GPUs (`Inductor + CUDAGraph`), physical KV compaction achieves **`2.15×` measured contiguous speedup** (`6.47×` VRAM cut vs. 4-group dense; `11.02×` VRAM cut at `B = 1`) and `2.70×` simulated paged roofline (`10.28×` VRAM cut) at `65.5k` tokens *(analytically stacking with hybrid `FP8+BF16` Dekker quantization [`0.99965` cosine, `KL = 0.0033`] to `19.51×–28.11×` KV compression)*.
- Finally, native `256×256` (`16×16 = 256` tok/f, `24.6k–36.9k` tok, single-seed unconditional since `act_dCh ≈ 0`) and `UCF-101` document an explicit **failure and regime boundary**: `Jacobian (2-tier)` **failed its pre-registered `256px` PASS gate** under fixed-step `eps_anneal = 1,000` (`96f` drift `2.590`, `KL = 0.181`, though winning `#1 Pause64 FVD = 86.0` at `4.8%` KV and `5.83×` VRAM), whereas 1-tier `Helical` is immune to `ε`-anneal timing and sweeps dense high-spatial-entropy long-horizon modeling (`256px 96f`: `#1` `1.4653` NLL, **`20.90 dB` = `+4.03/+6.96 dB` over dense baselines**, `AppMMD² 4.70`).

---

## 1. Method Summary

- **Strictly Raster-Causal Patch-Matched Event Clock:** Post-`RMSNorm` attention inputs (`norm1(x)`) project into $d_g = 32$ $L_2$-normalized patch features with causal EMA $S_{-1,p,k} = \mathbf{0}$, $\gamma_k \in (0, 0.95)$. Per-patch novelty $g_{f,p,k} = \phi_k + (1-\phi_k)\tanh(\kappa_k\operatorname{ReLU}(\nu_{f,p,k}-\tau_k))$ mean-pools across patches for exact `1/K` FPS-linear scaling and accumulates with a 1-frame lag $C_{f,k} = \sum_{t<f} g_{t,k}$ (`0.000000` future-patch leak; exact intra-frame `(H,W)` identity).
- **Free Dekker Key-Folded Jacobian (`0` extra channels/FLOPs):** Applying $q_{\mathrm{scale}} = \sqrt{d_{\mathrm{head}}/(d_{\mathrm{head}}-4)}$ and folding per-patch $b_{n,k} = \beta^{\mathrm{jac}}_k \log(g_{f_n,p_n,k} + \varepsilon)$ into $z^{(k)}_{n,k} = (\lambda_k C_{f_n,k} + b_{n,k}) z_{\text{scale}}$ inside the 4 Dekker double-`bf16` coordinates ($s_{\mathrm{bf16}} = 181/64$ for $d_{\mathrm{head}}{=}64$; $4.0$ for $d_{\mathrm{head}}{=}128$; QK-only `value_mode="none"`) yields exact proper-time damped attention with log-measure bias in an immutable write-once KV cache. Log-linear annealing $\varepsilon: 50 \to 10^{-4}$ over the first `20%` of training steps eliminates cold-start stalls.
- **Role-Split 2-Tier Layout & Zero-Mask Physical KV Compaction:** Archive KV groups (`hk = 0, 1`) evict completed tokens with $g_{f,p,k} \le \tau$ in-place (`attn_mask=None`, `W_prot = 0`, frame `0` kept; finite `-2048.0` Dekker sentinel for ragged `B > 1` tails), while local rulers (`hk = 2: W = 4`, `hk = 3: W = 2`) use cached `FlexAttention` `BlockMask` during training and fixed $WP$ sliding buffers during decode.

---

## 2. Headline Verified Tables (All Gate #10 Audited)

### Table 1 — DROID `81.8M` Unconditional 3-Seed Closure (`seeds {42, 101, 202}`, `103.2M` tok/arm)

| `81.8M` Arm | Params | ID `24f` Ov ↓ | `FPS3x` Ov / Ch ↓ | `144f` Ov / Ch ↓ | Strict `Mid-ReExp` ↓ | `Pause64 f76` (`Δall`) ↓ | Eviction `144f` (`sub16`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `M-RoPE (w2)` (`3s`) | `81.81M` | `1.755±0.009` | `1.299 / 4.275±0.062` | `1.295 / 4.292±0.078` | `3.684±0.145` | `7.043±0.446 (+0.913)` | `87.2%` Sink+W: MidRe `3.602±0.127` |
| `M-RoPE (2-tier)` (`3s`) | `81.81M` | `1.751±0.017` | `1.286 / 4.329±0.105` | `1.253 / 4.398±0.116` | `3.857±0.261` | `6.678±0.617 (+1.017)` | `90.6%` Sink+W: MidRe `3.624±0.121` |
| `HoPE (w2)` (`s42`) | `81.81M` | `1.745` | `1.289 / 4.174` | `1.317 / 4.173` | `3.473` | `6.218 (+0.728)` | `87.2%` Sink+W: MidRe `3.520` |
| `VideoRoPE* (w2)` (`s42`) | `81.81M` | `1.737` | `1.448 / 4.191` | `1.489 / 4.074` | *`3.142`* | `7.376 (+1.098)` | `87.2%` Sink+W: MidRe `3.495` |
| `M-RoPE + YaRN-T` (`s=6`) | `81.81M` | `1.950` | `1.408 /` *`3.922`* | `1.363 /` *`3.854`* | *`2.870`* | `5.790 (+0.258)` | — (requires known `L`) |
| **`Helical (1-tier)`** (`3s`) | `81.51–81.74M` | **`1.733±0.008`** | **`1.214 / 3.939±0.067`** | `1.230 /` **`3.992±0.069`** | **`3.163±0.107`** | `5.743±0.268 (+0.284)` | `79.9%`: MidRe **`3.311`**, KL `0.178` |
| **`Jacobian (2-tier)`** (`3s`) | `81.51–81.74M` | `1.760±0.014` | `1.224 / 3.977±0.069` | **`1.192`** `/ 4.003±0.104` | `3.334±0.124` | **`5.112±0.112 (+0.058)`** | **`89.1%`**: MidRe `3.403`, **KL `0.0012`** (`τ=.005: .00014`) |

### Table 2 — Cross-Domain Generalization & 3-Seed Moving Wrist Camera (`berkeley_rpt` 3-Seed, `UCF-101`, `MUTEX`)

| Corpus | Arm (`30.1M`) | ID Ov ↓ | `3×/4×` FPS Ov / Ch ↓ | `144f` Ov / Ch ↓ | `Mid-ReExp` ↓ | `Pause64 f76` (`Δall`) ↓ | Eviction `144f` (`sub16`) / 3-Seed Rollout (`48` eps) |
|---|---|---:|---:|---:|---:|---:|---|
| `berkeley_rpt` (`3s`) | `M-RoPE (2-tier)` | `2.356±0.011` | `2.251 / 3.844` | `3.053 / 4.454` | `3.240±0.066` | `4.586 (+0.535)` | `90.6%` Sink+W: `2.449` Ov; Rollout: `20.66 dB` dense / `21.53 dB` Sink+W |
| `berkeley_rpt` (`3s`) | **`Jacobian (2-tier)`** | **`2.331±0.003`** | **`1.993 / 3.506`** | **`2.475 / 3.722`** | `3.046±0.014` | **`4.085 (+0.043)`** (`12.5×`↓) | **`86.5%` (`2.398` Ov, KL `0.014`; `τ=.005: .0005`)**; Rollout (`13.4%` KV): **`#1 22.74 dB / 14.89 Mot / 0.8046 SSIM / 0.1319 LPIPS`** |
| `UCF-101` (`2.2k`) | `M-RoPE (2-tier)` | `3.434` | `2.550 / 4.564` | `2.488 / 4.500` | `3.482` | `5.678 (+0.383)` | `90.6%` Sink+W (`1.5k`): `1.844` |
| `UCF-101` (`2.2k`) | **`Helical (1-tier)`** | **`3.374`** | **`2.421 / 4.398`** | **`2.339 / 4.322`** | **`3.323`** | `6.708 (+0.436)` | `80.5%` (`1.5k`), KL `0.181` |
| `UCF-101` (`2.2k`) | **`Jacobian (2-tier)`** | `3.420` | `2.438 / 4.408` | `2.654 / 4.631` | `3.501` | **`5.165 (+0.042)`** (`9.0×`↓) | **`79.6%–83.2%`, KL `0.0007–0.0151`** |
| `MUTEX` (`20 fps`) | `M-RoPE (2-tier)` | `2.164` | `1.828 / 3.418` | `1.851 / 3.608` | **`2.608`** *(dense)* | `3.634 (+0.052)` | `84.4%` Sink+W40: `1.732` Ov |
| `MUTEX` (`20 fps`) | **`Jacobian (2-tier)`** | **`2.136`** | **`1.773`** `/ 3.435` | **`1.817`** `/ 3.648` | `2.701` *(dense)* | **`3.583 (+0.017)`** | **`84.2%` (`1.700` Ov), KL `0.00027`** |

### Table 3 — Action-Conditioned `4.05M`-Frame Scaling (`81.9M` 3-Seed → `197M d_head=128`) & Closed-Loop Pareto Evaluation

- **Teacher-Forced Scaling (`lr = 4e-4` @ `81.9M`; `lr = 3e-4` @ `197M`):** At `81.9M` (3 seeds), `Jacobian (2-tier)` sweeps `3/3` seeds (`act_dCh +0.201`, `144f 1.105/3.570`, `Mid-ReExp 2.758` vs. `3.244`, `Pause64 +0.048` vs. `+0.977` [`20.5×`↓], `89.7%` evict `KL = 0.0047`). At `197M d_head=128` (`197.04M`, `-0.13%` fewer params, `0` NaN skips), compiled training overhead amortizes from **`+44%` (`82M`) to `+14.2%` (`197M`)**, and `Jacobian (2-tier)` wins `#1 act_dCh (+0.231)`, `#1 FPS3x (1.130/3.539)`, `#1 144f (1.136/3.553)`, `#1 Pause64 (4.592 / +0.064)`, and `89.3%` evict (`KL = 0.00565`, `MidRe 2.743` vs. `Sink+W 3.233`), while candidly holding single-seed ID at `1.655` (`+0.015` vs. `197M 2-tier 1.641`, flat vs. `82M 1.652`).
- **Closed-Loop Action Re-Exposure (`n = 32`):** `88.0%`-evicted `Jacobian (2-tier)` ranks `#1` across all 10 specs (`17.97 dB` PSNR, `18.57 dB` re-exposed patch PSNR, `0.5987 SSIM11`, `0.1886 LPIPS`).
- **Unbiased `n = 128, K = 1` Pareto Frontier (`15 fps`, `T = 0.85`):** `197M` `Jacobian Evict` sets overall dataset records on **`#1 DINOv2 AppMMD² × 10³ = 1.80`** (`τ = 0.05`, `11.6%` KV; `82M` `τ = 0.005`: `1.95` vs. `3.88–4.86` `Sink+W` & `6.65–8.49` collapsed dense baselines) and **`#1 Mot-PSNR = 13.36 dB`** (`14.7%` KV; `82M`: `13.26 dB` vs. `12.89 dB` `copy`). At `T = 0.50`, `197M` `Jacobian` (`18.82 / 18.80 dB`) beats `copy_last_frame` (`18.75 dB`) on full PSNR.
- **Flagship `5 fps 3.2s Zero-Action Pause64` (`n = 32, T = 0.85`):** On `81.9M`, `Jacobian (2-tier)` dense (`FVD = 100.0`, `KVD = 19.1`, `0/32` exact / `1/32` near freezes) and `94.1%`-evicted (`5.9%` KV: `FVD = 104.3`, `KVD = 24.1`, `0/32` exact / `2/32` near freezes) crush `M-RoPE (w2)` (`132.1`, `11/32` exact / `27/32` near), `M-RoPE (2-tier)` (`131.5`, `11/32` / `28/32`), and `Sink(2)+W(22)` (`133.2`, `15/32` / `27/32`).

### Table 4 — Native `256×256` (`16×16 = 256` tok/f, `24.6k–36.9k` tok) Regime Boundary & Real Trained-Weight H100 Systems

- **Native `256×256` (`1.29M` frames, `VQ PSNR 24.14 dB`, `3,600` steps):** `Helical (1-tier)` sweeps `#1` ID (`1.985`), `#1 FPS3x (1.640/3.527)`, `#1 96f (1.465/3.264)`, and closed-loop `96f (24.6k tok)` (**`20.90 dB` = `+4.03 dB` vs. dense `2-tier` `16.88`, `+6.96 dB` vs. dense `w2` `13.94`**, `AppMMD² 4.70` vs. `19.13 / 68.17`). `Jacobian (2-tier)` wins `#1 Pause64` (`4.667 / +0.101`; closed-loop actual `T = 0.85` `4.8%` KV **`#1 FVD = 86.03`, `KVD = 11.02`, `0/24` exact freezes** vs. `97.04` `Sink+W` and `110.93` dense `2-tier`) and cuts `36.9k`-tok physical KV VRAM **`5.83×`** (`B = 4: 294 vs. 1,716 MB`), while fixed-step premature `eps_anneal = 1,000` caused `96f` drift (`2.590`, `KL = 0.181`) and `act_dCh ≈ 0` across all four `256px` arms.
- **Real Trained-Weight H100 `Inductor + CUDAGraph` Decode (`65.5k` Tokens):**
  - **`82M` (`d_head = 64`):** `1.53×` measured contiguous / `1.97×` simulated paged roofline (`B = 16`), `1.13×` streaming (`B = 1`, `52.7 MB` = `14.57×` VRAM cut vs. 4-group dense `768 MB`).
  - **Real Trained `197M` (`d_head = 128`, `7.51%` real live KV):** **`2.15×` measured contiguous** (`426.8 → 198.2 ms/f`, `6.47×` VRAM cut) / **`2.70×` simulated paged roofline** (`157.9 ms/f`, `10.28×` VRAM cut) at `B = 16`, and **`1.18×`** (`185.9 MB` = `11.02×` VRAM cut vs. `2,048 MB`) at `B = 1`.
  - **Analytical Stacked Hybrid `FP8+BF16` Dekker:** `0.99965` cosine at `65.5k`, `KL = 0.00333`, **`19.51×` (`144f`) to `28.11×` (`Pause64` est.)** analytical KV compression.

---

## 3. Honest Limitations & Scope Boundaries
1. **Missing Real-Video `FoX` / `CoPE` Head-to-Head & Public-Protocol Anchor:** While `temporal_fox` was beaten on the annealed `2D+T` synthetic kill-gate (`0.987` vs. `0.292` `Stale100x`; `0.985/0.994` vs. `0.586/0.327` `Hold200x`; `0.69` vs. `0.12` bandpass), `FoX` and `CoPE` have not yet been trained at `82M` on real video (`DROID` / `Pause64` / eviction); a matched `82M` `FoX (2-tier)` baseline is pre-registered in [`PREREG_STAGE10_FOX_BASELINE.md`](PREREG_STAGE10_FOX_BASELINE.md). All real-video numbers also use a custom `aMUSEd` tokenization protocol without an external published video-prediction FVD anchor.
2. Pretrained VLM post-hoc surgery (Step M0 `Qwen3-VL-4B`) hits `128K–262K` `T`-clock lock-in despite `294×` lower step-0 text NLL shock—confirming from-scratch pretraining is required.
3. **Failed `256×256` Pre-Registered PASS Gate & High-Spatial-Entropy Boundary:** `Jacobian (2-tier)` failed its pre-registered `256px` PASS gate (`ID 2.037`, `96f` drift `2.590`, eviction `KL = 0.181` vs. `≤ 0.02`) under fixed-step `eps_anneal = 1,000` (and lagged on `UCF-101 s2200` dense `144f`), whereas 1-tier `Helical` is immune to `ε`-schedule timing and sweeps dense long-horizon modeling; future high-res Jacobian runs require loss-gated `ε`-annealing. All four `256px` arms also had `act_dCh ≈ 0` (effectively unconditional).
4. Single-seed `197M` missed the exploratory `ID < 1.62` gate (`1.624` best; `Jacobian (2-tier)` `1.655` flat vs. `82M` `1.652` at `0.87` tok/param `lr = 3e-4`), `197M`/`256px`/`UCF`/`MUTEX` are single-seed (`s42`), and visually collapsed dense baselines can achieve lower raw `112×112` K400 FVD (`67.7–74.4`) despite severe `AppMMD²`/`LPIPS` breakdown, requiring joint Pareto reporting.
5. `2.70×/1.97×` are simulated paged rooflines (mean live KV without block-table indirection) and `19.51×–28.11×` FP8+BF16 is an analytical stacked ratio; full `360°` 3D look-away requires non-Abelian `SO(3)` gauge transport beyond 2D Eulerian patches.
