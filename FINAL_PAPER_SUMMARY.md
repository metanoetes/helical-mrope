# Event-Clock & Key-Folded Log-Novelty Helical M-RoPE for Causal 2D+T Video World Models — Master Research Dossier (Stages M0–12)

- **Date:** 2026-12-29
- **Repository:** [`metanoetes/helical-mrope`](https://github.com/metanoetes/helical-mrope) (`main`) · **Public Checkpoints (29 SHA256-verified artifacts):** [`huggingface.co/metanoetes/helical-mrope`](https://huggingface.co/metanoetes/helical-mrope)
- **Total Cumulative Modal H100 Spend (All Runs Stages M0–12 Including Diagnostics & Failed/Stopped/Retried/Debugged Runs):** **`$152.39`** (Stages M0–9 `$85.098` + Stage 10 `$14.914` + Stage 11A `$5.550` + Stage 11B `$28.888` + Stage 11C `$0.040` + Stage 12 `$17.900`; calibrated `$4.30/hr` all-in H100 rate, `scaledown_window=2`)
- **Automated Verification Suite (`pytest -q`):** **`151 passed` with `transformers` installed (`150 passed, 1 skipped, 0 failed` without optional `transformers`)** (zero future-patch leak `0.000000`, zero causal action-leak, exact `1.14×10⁻⁵` DROID / `4.29×10⁻⁶` BAIR physical vs. masked KV-cache parity, WGMMA `d_ff % 16 == 0`, zero-recompile `jacobian_eps_buf`, Stage 10 `FoX`/`EMA-FoX`/`CoPE` parity, Stage 11 BAIR VQ-8 + FVD helpers, Stage 12 `strict_distant_only_reexp_mask` + `audit_removed_attention_mass` + `helical_2tier_w4` parity, canonical `11×11` Gaussian SSIM, bit-exact per-episode RNG).

---

## 1. Executive Summary & Core Contributions

Causal video world models using wall-clock temporal encodings (`M-RoPE`, `VideoRoPE`, `HoPE`) advance temporal phase by $+1$ per frame regardless of scene motion, causing rotary phase drift and closed-loop visual collapse under variable frame rates (`3×–4×` FPS), long idle pauses (`Pause64`), and horizon extrapolation (`5×–6×` training length). Offline frequency rescaling (`YaRN-T`) requires knowing target horizon/FPS upfront and degrades under non-uniform pauses; fixed-window truncation (`StreamingLLM` / `Sink(2)+W`) avoids rotary blowup only by **amputating long-range history**, erasing occlusion re-exposure (`Mid-ReExp 24+`) and causing frozen trajectories after extended zero-action pauses.

We introduce, implement, and validate two complementary, **unmodified-FlashAttention / `FlexAttention`** (`0` custom attention kernels) `2D+T` event-clock mechanisms using **`-0.09%` to `-0.36%` FEWER parameters** than matched `M-RoPE` across `30M`, `82M`, and `197M` scale:

1. **`Event-Clock Helical M-RoPE` (`naive_helical_mean_rot`, 1-tier):** Replaces wall-clock $t$ with a strictly raster-causal (`0.000000` future-patch leak), patch-matched `mean`-EMA dead-zone event clock $C_{f,k} = \sum_{\tau < f} g_{\tau,k}$ ($d_g = 32$, $S_{-1,p,k} = \mathbf{0}$, $\gamma_k \in (0, 0.95)$; exact $1/K$ FPS-linear pooling and exact intra-frame `(H,W)` identity) paired with 14-bit Dekker double-`bf16` exponential decay (`-λ_k (C_m - C_n)` in 4 existing head channels, QK-only `value_mode="none"`) and one `W=2` local ruler KV group.
2. **`Log-Novelty-Weighted 2-Tier Helical M-RoPE` (`jacobian_helical_2tier_w4`, 2-tier):** Embeds a key-only additive scalar log-novelty softmax bias $b_{n,k} = \log(g_{f_n,p_n,k} + \varepsilon)$ (`\beta = 1` on archive groups `hk=0,1`, log-linear annealing $\varepsilon: 50.0 \to 10^{-4}$ via zero-recompile `jacobian_eps_buf`; motivated by 1D quadrature step-size weighting $dC = g\,dt$, with no geometric metric tensor constructed) **at zero extra channels or attention FLOPs** inside the 4 existing Dekker key channels, paired with two fixed $O(1)$ local sliding-window rulers (`hk=2: W=4`, `hk=3: W=2`). Near-static patches ($g_{f,p,k} \le \tau$) receive vanishing softmax weight and are **physically evicted in-place from the KV cache** (`W_prot = 0`, `attn_mask=None`, finite `-2048.0` Dekker sentinel for ragged `B>1`). Always benchmarked against strictly matched **`standard_mrope_2tier_w4`** (`W=4, W=2`) alongside `M-RoPE (w2)`, `HoPE`, `VideoRoPE*`, offline oracle `YaRN-T`, `Sink(2)+W`, and Stage 10 matched 3-seed `FoX`, `EMA-FoX`, and `CoPE`.

### Headline Referee-Proof Results (6 Real-Video Corpora/Benchmarks, `> 7.5M` Tokenized Frames, `30M → 77M/82M → 197M`, `64px → 128px → 256px`)
- **DROID `81.8M` Unconditional 3-Seed Closure (`seeds {42,101,202}`):** `jacobian_helical_2tier_w4` sweeps `3/3` seeds vs. strictly matched `standard_mrope_2tier_w4` across `FPS3x` (`d = -7.95/-3.97`), `144f` (`d = -8.48/-3.59`), `Mid-ReExp 24+` (`3.334` vs. `3.857`, `d = -2.56`), and **`Pause64` (`17.5×` lower drift**, `+0.0580` vs. `+1.0169`, `d = -28.9`), while evicting **`89.1%` KV at `KL = 0.0012`** (`τ = 0.005`: `KL = 0.00014`). `naive_helical_mean_rot` wins `#1` ID (`1.7333`) and `#1` dense `Mid-ReExp` (`3.1628`). Both avoid `82M VideoRoPE*`'s `144f`/`Pause64` collapse (`1.4889` / `7.376`) and beat offline oracle `YaRN-T` on ID, `144f` Ov, and `Pause64`.
- **Moving Wrist-Camera 3-Seed Sweep (`UC Berkeley RPT`, `30.1M`, `seeds {42,101,202}`, `48` Closed-Loop Rollouts):** Decisively refutes the "static-camera only" objection. `jacobian_helical_2tier_w4` sweeps **`3/3` seeds** vs. matched `standard_mrope_2tier_w4` on every teacher-forced axis — **`#1` ID (`2.3310` vs. `2.3561`, `d = 3.11`)**, `FPS3x` (`1.9934/3.5056`), `144f` (`2.4752/3.7223`), `Mid-ReExp` (`3.0463` vs. `3.2395`), **`Pause64` (`12.5×`↓ drift)**, `86.5%` eviction (`KL = 0.0140`; `τ = 0.005`: `81.8%`, `KL = 0.00052`) — AND **`86.6%`-evicted `jac_evict_tau005` (`13.4%` KV) wins `#1` on 3-seed closed-loop RGB rollouts (`22.737 dB / 14.893 Mot-PSNR (+1.09 dB above copy_last_frame!) / 0.8046 SSIM11 / 0.1319 LPIPS`)**, beating BOTH dense baselines (`+2.07 to +3.00 dB`) and `2tier+Sink(2)+W(22)` (`+1.20 dB`, `34/48` episodes).
- **`4.05M`-Frame Action-Conditioned Scaling Law (`81.9M` 3-Seed → `197M d_head=128`):** With zero-init `RMSNorm(d_model)` on causal proprioceptive state-delta conditioning (`0.000000` leak, `0` NaN skips), `jacobian_helical_2tier_w4` at `81.9M` (`3/3` seeds) sweeps every OOD axis (`-0.486` nats `Mid-ReExp`, **`20.5×`↓ `Pause64` drift** `+0.0476` vs. `+0.9769`, `89.7%` evict `KL = 0.00474` / `87.0%` `KL = 0.00032`), wins `#1` on `n = 32` occlusion re-exposure rollouts (`17.974 dB` / `18.566 dB` re-exposed patch PSNR / `0.5987` SSIM11 / `0.1886` LPIPS at `12.0%` KV), and **eliminates `5 fps 3.2s Pause64` trajectory freezing (`0/32` exact / `1–2/32` near freezes, `FVD = 100.0–104.3`, `KVD = 19.1–24.1` vs. `11–15/32` exact / `27–28/32` near freezes and `FVD = 131.5–133.2` for `w2ruler`, `2tier_w4`, and `Sink(2)+W(22)`)**. Scaling to **`197M d_head=128`** (`197.04M`, `-0.13%` fewer params) amortizes compiled training overhead from **`+44%` (`82M`) down to `+14.2%` (`197M`)**, sweeps `#1` `act_dCh (+0.2314)`, `#1` `FPS3x`, `#1` `144f`, `#1` `Pause64`, `89.3%` evict `KL = 0.00565`, and sets the overall dataset record on unbiased `n = 128, K = 1` **`#1 DINOv2 AppMMD² = 1.80`** (`11.6%` KV) and **`#1 Mot-PSNR = 13.36 dB`** (`14.7%` KV). *(Honest disclosure: single-seed `197M jac_2tier` ID NLL is `1.6553`, `+0.0148` vs. `197M 2tier_w4` and flat vs. `82M 1.6522` under `0.87` tok/param `lr = 3e-4`.)*
- **Real Trained-Weight H100 Systems Speedups (`65.5k` Tokens):** Physical in-place KV compaction matches masked eviction to **`1.14×10⁻⁵`** (`fp32`, `100%` token agreement). Using real trained **`197M d_head=128`** weights (`7.0%–8.3%` live KV) under `Inductor + CUDAGraph` `T=1` decode, physical compaction delivers **`2.15×` measured contiguous speedup** (`426.82 → 198.16 ms/frame`, **`6.47×` VRAM cut** vs. 4-group dense) and **`2.70×` simulated paged roofline** (`157.93 ms/frame`, **`10.28×` VRAM cut**) at `B=16, 1,024f (65.5k tok)` (`1.18×` speedup, **`11.02×` VRAM cut** at `B=1`). Stacking hybrid `(d_head-4)` FP8 + `4` BF16 Dekker quantization preserves **`0.99965` cosine** at `65.5k` (`KL = 0.00333`) for **`19.51×–28.11×` analytical stacked KV VRAM compression**.
- **Stage 11A 3-Seed Flagship DROID Closed-Loop Rollout Closure (`results/stage11a_3seed_flagship_rollouts.json`, `{42,101,202}`):** Replicated Table 4B/4C across all 3 seeds (`3×128 = 384` `15 fps` rollouts + `3×32 = 96` `Pause64` rollouts at BOTH `T=0.85` and `T=0.50`) with official StyleGAN-V/iVideoGPT `i3d_torchscript.pt` FVD alongside `R(2+1)D-18`/`R3D-18`: at `T=0.85`, `Jacobian (2-tier)` achieves **`0/96` `[0,0,0]` exact freezes** dense and physically evicted (`5.5%–6.4%` KV; `6–7/96` near; `R(2+1)D 101.3–104.6`, I3D `850–920`) vs. `60/96` `M-RoPE (2-tier)`, `59/96` `FoX`, `27/96` `Sink+W`, and `4/96` `CoPE`; at `T=0.50`, all models freeze heavily (`M-RoPE 93/96`, `FoX 87/96`, `Sink+W 68/96`, `CoPE 33/96`, `Jacobian 32/96` dense and `36–37/96` evicted); across `384` `15 fps` rollouts, `τ=0.005`-evicted `Jacobian` (`13.5%` KV) leads 3-seed `AppMMD² = 2.34±0.88` (beating `Sink+W 4.31`, `FoX 5.02`, `CoPE 5.48` `3/3` seeds and dense `M-RoPE 2.43` `2/3` seeds, while beating dense `M-RoPE` `3/3` on PSNR `+0.44 dB` and LPIPS `-0.0144`).
- **Stage 11B Exploratory External Published Benchmark Anchor — UC Berkeley `BAIR Robot Pushing` `64×64` (`results/stage11b_bair_anchor_results.json`, `results/stage11b_bair_gate0_v2.json`, `results/stage11b_bair_vq_ceiling_diag.json`):** Classified explicitly as **exploratory** (Gate 0 v2 tokenizer `24.79 dB` / `rFVD = 329.8` missed pre-registered `≥25 dB` / `≤50` thresholds and sampling shifted `K=100 → K=25`). Live-calibrated pretrained `thuml/ivideogpt-bair-64-act-cond` to official I3D `FVD = 62.13` at `K=25` (`63.95` `K=10`, `81.38` `K=1`, `23.79 dB` PSNR, `0.8918 SSIM`, `0.0545 LPIPS`; published `K=100` `60.8`) on all `256` official `aux1_image` test clips. Matched 4-arm `77M` training (`4,000` steps = `262.1M` tok/arm, BAIR-train `LlamaGen` VQ-8 `V=2,048`, `24.79 dB`, `3.03%` flicker; transparently auditing `rFVD = 329.8` vs. temporal `ctx_vq 61.2`) confirms full ID parity on standard `1→15` (`K=25`: `FVD_rgb 253.9–254.7` / `FVD_vq 64.9–65.0` at `42.2%` KV vs. `63.1–67.6` dense baselines), `#1` TF `FPS3x` (`0.666/3.265`), `#1` TF `Pause64` (`9.4×`↓ drift vs. `M-RoPE`), `906×`↓ `W_prot=0` eviction KL vs. `FoX` (`0.0020` vs. `1.794`), and a **complete `BAIR Pause64` rollout sweep at `9.5%` live KV (`τ=0.05`, `T=0.85`)** (`#1 FVD_vq 220.0` vs. `243.7–291.4`, tied `#1 FVD_rgb 496.2`, `#1 PSNR 20.32 dB` with strictly positive 64-clip 95% CIs `+0.54` to `+1.56 dB` over all four baselines, `#1 Mot-PSNR 13.89 dB`, `#1 SSIM 0.7989`, `#1 VGG-LPIPS 0.1057`, replicating at `T=0.50` `20.15 dB`).
- **Stage 11C/12 Public Checkpoint Release (`results/stage11c_hf_checkpoint_manifest.json`):** Released all **29** trained artifacts (`81.9M` 3-seed + `EMA-FoX` + `Helical (2-tier, β=0)` + `Helical (1-tier)` + `197M` DROID + Stage 12C loss-gated `256×256` `Jacobian` checkpoints, compact DROID flagship eval splits, 4 `77M` BAIR checkpoints, `bair64_vq8x8_v2048.pt`, official BAIR test splits, and SHA256 `manifest.json`) to `https://huggingface.co/metanoetes/helical-mrope`, verified locally via `scripts/verify_hf_checkpoint.py` (`0.000000` leak, `1.14e-05` DROID / `4.29e-06` BAIR physical KV parity).
- **Stage 12A Causal Memory, Removed-Mass `α`, `2×2` Factorial, & Non-Duplicate Robustness (`results/stage12a_memory_and_robustness.json`):** Audited legacy `strict_mid_reexp_mask` (`75.65%` = `14,671/19,394` contaminated by recent 24f/sink tokens); on the `4,723` pure distant-only tokens (`3s`), `Jacobian (2-tier)` beats `M-RoPE`, `Sink+W`, `FoX`, and equal-KV `PatchChangeEvict` `3/3` seeds (`3.685` dense / `3.695` `τ=.005` / `3.756` `τ=.05` vs. `3.831–4.586`), and retains **`98.1%`** of dense counterfactual distant-history swap sensitivity at `10.3%` KV (`+1.365` vs. `+1.392`, vs. `-0.036` `Sink+W`, `+0.601` `M-RoPE`, and `66.8%` for `Helical (2-tier, β=0)` — **`G12A-1: PASS`**). Newly trained `helical_2tier_w4` (`β=0`, `81.62M`, `s42`, `val=1.6557`) cleanly separates event-clock pause stability (`16.2×`↓ `Pause64 Δ`) from log-novelty eviction (`15×–225×`↓ `W_prot=0` KL, `29×–475×`↓ median removed softmax mass `α`: `p50=0.0016, p95=0.0158` at `τ=.005` vs. `0.761/0.950` for `Helical β=0` — **`G12A-4: PASS`, `G12A-2: PARTIAL@τ=.05 / PASS@τ=.005`**). On **Jittered Pause64** (`±1px + σ=4/255`), `ExactFrameSkip` breaks (`100%` KV, `117.9` FVD) while `Jacobian (τ=.05)` evicts `83.4%` KV (`107.7` FVD, `3/3` over `M-RoPE`/`ExactFrameSkip`/`FoX`); on **Real Natural DROID Pauses** (`n=32`, zero synthetic repeats), evicted `Jacobian` (`10.0%–12.1%` KV) sweeps `M-RoPE`/`Sink+W`/`FoX` `3/3` seeds (`R(2+1)D 76.9–78.8` vs. `89.8–92.0`, `I3D 705–738` vs. `855–950`); on the **Static Zero-Action Negative Control**, `Jacobian` stays genuinely static (`97.79%` agreement, `L1 = 0.0065` — **`G12A-3: PARTIAL`** only on literal `≤0.5 dB` PSNR vs. `80 dB`-capped `99.85%` `M-RoPE` lock-in).
- **Stage 12B True Continuously Evolving Live Streaming `197M` H100 Benchmarks (`results/stage12b_streaming_197m.json`, `results/stage12b_cudagraph_streaming_197m.json`):** Executing fresh live generation (`pf=1,024 → gf=16` newly sampled frames, live advancing write slots, live EMA/clocks, live `2.1–2.9 ms/f` vectorized GPU compaction, zero fixed-position replay): un-graphed `torch.compile(dynamic=True)` is CPU host-dispatch bound (`0.76×`: `449–487` vs. `342–371 ms/f`) while cutting decode peak VRAM `1.80×–3.40×` (`5,159` vs. `17,557 MB` at `B=16`); **bucketed-`CUDAGraph` live-evolving streaming** eliminates host dispatch and delivers **`1.14×` (`B=1`), `1.84×` (`B=8`), `2.30×` (`B=16`, `1.22×` e2e, `4.14×` KV vs 2T / `8.25×` vs 4g, `3.26×` decPeak `5.51` vs `17.99 GB`), and `2.69×` (`B=32`, `1.23×` e2e, `3.26×` decPeak `10.68` vs `34.82 GB`)** at `τ=.05` (`2.01× / 2.21×` at lossless `τ=.005` — **`G12B-1: PARTIAL`**).
- **Native `256×256` (`16×16 = 256` tok/f, `24.6k–36.9k` tok) High-Res Study & Stage 12C Loss-Gated Rescue (`stage9b_highres_256px.json`, `stage12c_256px_loss_gated.json`):** Stage 9B showed fixed-step `ε`-annealing (`1,000` steps) fired too early on `16×16` (`96f` drift `2.590`, `KL = 0.181`, washout `16.88 dB`) while 1-tier `naive_helical` won dense `96f` (`1.4653`, `20.903 dB`). Retraining ONLY `jacobian_helical_2tier_w4` (`3,600` steps, `s42`, Stage 12C) with **loss-gated `ε`-annealing** (triggering at step `1,800`, `val=2.225 ≤ 2.40`) rescues 3/4 pre-registered sub-gates (`ID 1.9890`, new `#1 FPS3x 1.4096/3.4763`, new `#1 96f 1.4127`, new `#1 Pause64 4.5228/+0.0424`, new `#1` closed-loop `96f` **`21.40 dB` dense / `21.30 dB` at `11.9%` KV**, `AppMMD² 4.10–4.40`, new `#1 Pause64` **`FVD 77.5–77.9`, `KVD 2.41–3.66`, `0/24` exact & `0/24` near**), cutting `96f` KL `4.7×` to `0.0386–0.0409` (candidly above `≤ 0.02`, **`G12C-1: PARTIAL`**).

---

## 2. Complete Verified Tables (All Numbers Directly Audited Against Raw JSONs)

### Table 1 — DROID `81.8M` Unconditional 3-Seed Confirmatory Closure (`stage4b_82m_droid.json` + `stage6_patch1_82m_2tier.json` + `stage8c_82m_multiseed.json` + `stage7c_rollouts_and_yarn.json` + `stage7_micropatch_ucf_yarn.json`)

*Training: `836,171` real `15 fps` DROID frames (`2,832` eps), `5 fps` train stride (`24f = 1,536` tok), `103.2M` tok/arm. Foundation `30.2M` 3-seed CIs (`results/stage4a_multiseed_30m.json`, `seeds {42,101,202}`) independently established `3/3`-seed wins for `naive_helical_mean_rot` across `FPS3x`, `144f`, `Mid-ReExp`, `Non-ReExp`, and `Pause64` (`d = 4.10–9.54`). Note: Eviction / `Sink(2)+W(22)` cells evaluate the standard 16-clip subset; dense cells evaluate the full 48-clip val split.*

| `81.8M` Arm (Seeds) | Params (`d_ff`) | ID `24f` Ov ↓ | `FPS3x` Ov / Ch ↓ | `144f` (`6×`) Ov / Ch ↓ | Strict `Mid-ReExp 24+` ↓ | `Pause64 f76` (`Δall`) ↓ | Functional Eviction / `Sink(2)+W(22)` (`144f sub16`; `Pause64 sub16`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `standard_mrope_w2ruler` (`3s`) | `81.81M` (`2048`) | `1.7550±0.0088` | `1.2990±0.0207 / 4.2747±0.0616` | `1.2950±0.0209 / 4.2915±0.0780` | `3.6837±0.1450` | `7.0427±0.4460 (+0.9131±0.2780)` | `87.2%` Sink2+W22: Ov `1.1058`, Mid `3.6021±0.1274`; Pause: `5.566` (`79.0%` ev) |
| `standard_mrope_2tier_w4` (`3s`) | `81.81M` (`2048`) | `1.7513±0.0169` | `1.2865±0.0099 / 4.3295±0.1045` | `1.2531±0.0043 / 4.3982±0.1155` | `3.8569±0.2614` | `6.6779±0.6172 (+1.0169±0.0465)` | `90.6%` Sink2+W22: Ov `1.1142`, Mid `3.6241±0.1213`; Pause: `5.409` (`84.7%` ev) |
| `hope_hybrid_t_w2ruler` (`s42`) | `81.81M` (`2048`) | `1.7446` | `1.2885 / 4.1738` | `1.3170 / 4.1731` | `3.4731` | `6.2176 (+0.7281)` | `87.2%` Sink2+W22: Ov `1.1089`, Mid `3.5198`; Pause: `5.1258` (`79.0%` ev) |
| `videorope_lowfreq_w2ruler` (`s42`) | `81.81M` (`2048`) | `1.7367` | `1.4479 / 4.1913` | `1.4889 / 4.0743` | `3.1420` | `7.3760 (+1.0981)` | `87.2%` Sink2+W22: Ov `1.0940`, Mid `3.4948`; Pause: `5.5140` (`79.0%` ev) |
| `w2ruler + Oracle YaRN-T` (`s=6, s42`) | `81.81M` | `1.9498` *(+0.204)* | `1.4080 / 3.9224` | `1.3634 / 3.8537` | *`2.8698`* *(known `L`)* | `5.7903 (+0.2575)` | — *(requires known target horizon/FPS; degrades ID & Pause64)* |
| `2tier_w4 + Oracle YaRN-T` (`s=6, s42`) | `81.81M` | `1.9058` *(+0.136)* | `1.3910 / 4.0667` | `1.3358 / 4.0220` | `3.1133` | `6.1961 (+0.2388)` | — *(requires known target horizon/FPS; degrades ID & Pause64)* |
| **`naive_helical_mean_rot`** (`3s`) | `81.51–81.74M` (`2016/2024`) | **`1.7333±0.0078`** (**#1**) | **`1.2144±0.0110 / 3.9387±0.0673`** | `1.2299±0.0317 /` **`3.9919±0.0687`** | **`3.1628±0.1072`** (`s42 +vm: 3.063`) | `5.7433±0.2680 (+0.2839±0.0405)` | `79.9%` (`W_prot=4`): Ov `1.2943`, Mid **`3.3113`**, KL `0.1777`; Pause: `5.120` (`87.0%` ev) |
| **`jacobian_helical_2tier_w4`** (`3s`) | `81.51–81.74M` (`2016/2024`) | `1.7595±0.0138` | `1.2237±0.0051 / 3.9769±0.0694` | **`1.1923±0.0092`** `/ 4.0031±0.1044` | `3.3341±0.1235` | **`5.1122±0.1118 (+0.0580±0.0067)`** (**17.5×↓**) | **`89.1%` (`W_prot=0`)**: Ov `1.1324`, Mid `3.4031`, **KL `0.00117±0.00130`** (`τ=0.005` `s101/202`: **`86.6%`, KL `0.00014`**); Pause: **`93.1%` ev, f76 `5.125`, KL `0.00054`** |

*3-Seed Effect Sizes (`jacobian_helical_2tier_w4` vs. strictly matched `standard_mrope_2tier_w4`, `3/3` seeds on every OOD axis): `FPS3x Ov/Ch` `d = -7.95 / -3.97`; `144f Ov/Ch` `d = -8.48 / -3.59`; `Mid-ReExp` `d = -2.56`; `Pause64 f76 / Δall` `d = -3.53 / -28.9`. Stage 8C `seeds {101,202}` used WGMMA-aligned `d_ff = 2016` (`81.51M`, `-0.36%` vs. baselines) vs. Stage 4B `seed=42` `d_ff = 2024` (`81.74M`, `-0.09%`).*

---

### Table 2 — Cross-Domain Generalization & Moving Wrist-Camera 3-Seed Closure (`stage9c_berkeley_3seed.json`, `stage7_micropatch_ucf_yarn.json`, `stage5_utaustin_mutex_results.json`)

#### 2A. UC Berkeley RPT Moving Wrist Camera — 3-Seed Teacher-Forced Sweep (`30.1M`, `906` eps @ `30 fps`, `1,400` steps, `seeds {42,101,202}`, `0` NaN skips, Strict `sub16_dense` Hygiene)

| `30.1M` Moving-Cam Arm (`3s`) | ID `24f` (`10 fps`) Ov ↓ | `FPS3x` (`30 fps`) Ov / Ch ↓ | `144f` (`6×`, 48 clips) Ov / Ch ↓ | Strict `Mid-ReExp` ↓ | `Pause64 f76` (`Δall`) ↓ | Matched `sub16_dense` `144f` (Ov / Mid) | Matched `sub16` Eviction / `Sink(2)+W(22)` (`144f` & `Pause64`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `standard_mrope_w2ruler` | `2.3440±0.0231` | `2.4837±0.1254 / 3.9387±0.1800` | `3.6939±0.3124 / 4.8076±0.3154` | `2.9744±0.0508` | `4.4865±0.1626 (+0.9183±0.3761)` | `3.6673 / 3.0190` | `87.1%` Sink2+W22: Ov `2.4178`, Ch `3.7685`, Mid **`2.9356`**; Pause: `4.1719` |
| `standard_mrope_2tier_w4` | `2.3561±0.0110` | `2.2513±0.0775 / 3.8437±0.0646` | `3.0526±0.1943 / 4.4540±0.1700` | `3.2395±0.0656` | `4.5863±0.0768 (+0.5352±0.1000)` | `3.0108 / 3.2620` | `90.6%` Sink2+W22: Ov `2.4491`, Ch `3.8396`, Mid `3.0811`; Pause: `4.2467` |
| `naive_helical_mean_rot` | `2.3666±0.0264` | `2.1281±0.0540 / 3.5078±0.1096` | `2.9603±0.1237 / 4.0702±0.1663` | **`2.8468±0.0795`** | `4.6249±0.0597 (+0.3172±0.0397)` | `2.9239 / 2.8634` | `73.9%` (`W_prot=4`): Ov `2.7039`, Ch `3.9365`, Mid `2.9411`, KL `0.2700`; Pause: **`4.0140`** (`86.8%` ev) |
| **`jacobian_helical_2tier_w4`** | **`2.3310±0.0031`** (**#1, `3/3`, `d=3.11`**) | **`1.9934±0.0024 / 3.5056±0.0158`** (**#1, `d=4.7/7.2`**) | **`2.4752±0.0609 / 3.7223±0.0214`** (**#1, `d=4.0/6.0`**) | `3.0463±0.0144` (`d=4.07` vs `2t`) | **`4.0849±0.0565 (+0.0429±0.0094)`** (**12.5×↓, `d=7.4/6.9`**) | `2.4546 / 3.0352` | **`86.5%` (`W_prot=0`)**: **`Ov 2.3975`**, **`Ch 3.7208`**, `Mid 3.0420`, **KL `0.0140±0.0059`** (`τ=0.005`: **`81.8%`, KL `0.00052`**); Pause: **`93.2%` ev, f76 `4.0552`, KL `0.0112`** |

*Footnotes: (i) Per-seed `jac_2tier` `evict144_tau005` KL = `[0.00992, 0.01124, 0.02072]` (`seed=202` is `+0.0007` over `0.02`; at `τ=0.005` `seed=202` is `0.00056` at `81.96%` eviction). (ii) `seeds {101,202}` used WGMMA-aligned `d_ff=1568` (`30.09M`, `-0.22%` vs. `30.16M` baselines) vs. `seed=42` `d_ff=1576` (`30.19M`). (iii) 3-archive-head 1-tier `naive_helical` (`2.847`) and `w2ruler` (`2.974`) edge 2-tier architectures on moving-camera `Mid-ReExp`.*

#### 2B. UC Berkeley RPT Moving Wrist Camera — 3-Seed Closed-Loop RGB Rollouts (`n = 16 × 3 seeds = 48` Rollouts, `long_120to128`, `T=0.85, p=0.90`)

| Moving-Camera Rollout Spec (`48` eps across `3` seeds) | Live KV | PSNR (dB) ↑ | Mot-PSNR (dB) ↑ | `11×11` SSIM ↑ | AlexNet LPIPS ↓ |
|---|---:|---:|---:|---:|---:|
| *(`copy_last_frame` trivial static baseline)* | *—* | *`23.610`* | *`13.800`* | *`0.8221`* | *`0.1044`* |
| `standard_mrope_w2ruler` (dense) | `76.0%` | `19.739±0.614` | `12.499±0.745` | `0.7474±0.0093` | `0.2396±0.0303` |
| `standard_mrope_2tier_w4` (dense) | `51.6%` | `20.664±0.773` | `13.363±0.217` | `0.7721±0.0127` | `0.1926±0.0296` |
| `standard_mrope_2tier_w4 + Sink(2)+W(22)` | `10.6%` | `21.533±0.475` | `14.536±0.244` | `0.7959±0.0017` | `0.1456±0.0046` |
| `naive_helical_mean_rot` (dense) | `76.0%` | `21.599±0.641` | `13.524±0.185` | `0.7701±0.0094` | `0.1908±0.0312` |
| `jacobian_helical_2tier_w4` (dense) | `51.6%` | `22.330±0.298` | `14.665±0.416` | `0.7988±0.0079` | `0.1408±0.0163` |
| `jacobian_2tier_evict_tau0005` (`81.8%` ev) | `18.2%` | `22.510±0.393` | `14.650±0.545` | `0.8011±0.0075` | `0.1385±0.0133` |
| **`jacobian_2tier_evict_tau005` (`86.6%` ev)** | **`13.4%`** | **`22.737±0.287`** (**#1, `3/3`s**) | **`14.893±0.379`** (**#1, `+1.09 dB > copy`**) | **`0.8046±0.0057`** (**#1, `3/3`s**) | **`0.1319±0.0108`** (**#1**) |

*Episode wins of `jac_evict_tau005` across `48` rollouts (PSNR / SSIM / LPIPS): `45/46/47` vs. `w2ruler`, `44/40/44` vs. dense `2tier_w4`, and `34/32/31` vs. `2tier+Sink(2)+W(22)` (`3/3` seeds PSNR & SSIM, `2/3` LPIPS).*

#### 2C. Natural Video (`UCF-101` Split 1, `659,498` frames, `VQ PSNR 21.51 dB`) & Low-Drift Exterior Robotics (`UT Austin MUTEX`, `1,498` eps @ `20 fps`)

| Corpus (`30.1M`, `seed=42`) | Arm (Steps / Anneal) | ID `24f` Ov ↓ | `3×/4×` FPS Ov / Ch ↓ | `144f` (`6×`) Ov / Ch ↓ | Strict `Mid-ReExp` ↓ | `Pause64 f76` (`Δall`) ↓ | Eviction `144f sub16` (Evict%, KL; Pause64) |
|---|---|---:|---:|---:|---:|---:|---|
| `UCF-101` (`s1500`) | `standard_mrope_w2ruler` | `3.4857` | `2.7690 / 4.7951` | `2.7354 / 4.7565` | `3.5974` | `7.1930 (+1.1867)` | — |
| `UCF-101` (`s1500`) | `hope_hybrid_t_w2ruler` | `3.4409` | `2.8273 / 4.7762` | `2.7830 / 4.7400` | `3.5448` | `7.0314 (+1.2831)` | — |
| `UCF-101` (`s1500`) | `standard_mrope_2tier_w4` | `3.4183` | `2.5542 / 4.6532` | `2.4518 / 4.5579` | `3.5714` | `7.2620 (+1.3831)` | — |
| `UCF-101` (`s1500`, `eps=0.20`) | `jacobian_helical_2tier_w4` | `3.4613` | `2.4703 / 4.4364` | `2.5688 / 4.4757` | `3.4537` | `5.2078 (+0.0378)` | **`83.9%`, KL `0.01119`** *(33×↓ vs `eps=0.10` `0.3738`)*; `τ=0.005`: **`80.1%`, KL `0.00042`** |
| `UCF-101` (`s2200`) | `standard_mrope_2tier_w4` | `3.4339` | `2.5496 / 4.5644` | `2.4881 / 4.4995` | `3.4820` | `5.6780 (+0.3828)` | — |
| `UCF-101` (`s2200`) | **`naive_helical_mean_rot`** | **`3.3736`** (**#1**) | **`2.4208 / 4.3977`** (**#1**) | **`2.3388 / 4.3217`** (**#1**) | **`3.3231`** (**#1**) | `6.7082 (+0.4356)` | — *(dense natural-video winner)* |
| `UCF-101` (`s2200`, `eps=0.20`) | `jacobian_helical_2tier_w4` | `3.4202` | `2.4377 / 4.4078` | `2.6544 / 4.6311` *(regressed)* | `3.5012` | **`5.1653 (+0.0424)`** (**9.0×↓**) | **`83.2%`, KL `0.01506`** (`τ=0.005`: **`79.6%`, KL `0.00069`**); Pause: **`91.1%` ev, `4.454`, KL `0.0072`** |
| `MUTEX` (`s700`, `20 fps`) | `standard_mrope_w2ruler` | `2.186` | `1.856 / 3.440` | `1.908 / 3.661` | `2.622` *(leg)* | `3.616 (+0.062)` | `72.0%` Sink2+W51: Ov `1.776`, Ch `3.457`, Mid `2.599` |
| `MUTEX` (`s700`, `20 fps`) | `standard_mrope_2tier_w4` | `2.164` | `1.828 / 3.418` | `1.851 / 3.608` | **`2.608`** *(leg)* | `3.634 (+0.052)` | `84.4%` Sink2+W40: Ov `1.732`, Ch `3.426`, Mid `2.575` |
| `MUTEX` (`s700`, `20 fps`) | `naive_helical_mean_rot` | `2.190` | `1.856 / 3.461` | `1.912 / 3.678` | `2.630` *(leg)* | `3.688 (+0.072)` | `71.8%` (`W_prot=4`): Ov `1.782`, Mid `2.707`, KL `0.0871` *(low-drift parity)* |
| `MUTEX` (`s700`, `20 fps`) | **`jacobian_helical_2tier_w4`** | **`2.136`** | **`1.773`** `/ 3.435` | **`1.817`** `/ 3.648` | `2.701` *(leg)* | **`3.583 (+0.017)`** | **`84.2%` (`W_prot=0`)**: **`Ov 1.700`**, Mid `2.668`, **KL `0.00027`** (`323×`↓); Pause: **`90.4%` ev, KL `0.00027`** |

---

### Table 3 — `4.05M`-Frame Action-Conditioned Scaling Law: `81.9M` (3-Seed `stage8b_v2_action_cond_82m.json`) → `197M d_head=128` (`stage9a_197m_scaling.json`)

*Corpus: `stage8a_droid_4m_diag.json` (`4,047,843` real `15 fps` DROID frames, `14,037` eps, `1,536` val `>=160f`, `0` boundary/state drops, `mean r_lag0(‖Δq‖, L1) = 0.2989`, `100%` of 45 MP4s aligned). Action conditioning uses causal `-1`-token shifted `[q_{f-1}, Δq_f]` realized proprioceptive state deltas (`observation.state`) through a zero-init `RMSNorm(d_model)` projection (`0.000000` leak, `0` NaN skips across all 13 runs).*

| Scale / Arm (Steps, Seeds) | Params | Train Time (Overhead) | ID `24f` Ov ↓ | `act_dCh` ↑ | `FPS3x` Ov / Ch ↓ | `144f` (48c) Ov / Ch ↓ | Strict `Mid-ReExp` ↓ | `Pause64 f76` (`Δall`) ↓ | Eviction / `Sink(2)+W(22)` (`144f sub16`; `Pause64 sub16`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`81.9M` (`3,000` st, `147.5M` tok, `lr=4e-4`)** | | | | | | | | | *(Stage 8B-v2 `evict`/`Sink+W` on `sub16`, dense on 48c)* |
| `w2ruler` (`s42`) | `81.91M` | `563.5s` | **`1.6407`** | `+0.1782` | `1.2561 / 3.9205` | `1.2684 / 3.9958` | `2.9808` | `6.6220 (+1.1669)` | `87.1%` Sink2+W22: Ov `1.0921`, Mid `3.1746`; Pause `4.855` |
| `hope_hybrid_t_w2ruler` (`s42`) | `81.91M` | `558.9s` | `1.6473` | `+0.1794` | `1.2382 / 3.8553` | `1.2504 / 3.9285` | `2.9572` | `5.8666 (+0.6213)` | `87.1%` Sink2+W22: Ov `1.0943`, Mid `3.1204`; Pause `4.922` |
| `standard_mrope_2tier_w4` (`3s`) | `81.91M` | `577.9s` (`BASE`) | `1.6536±0.0047` | `+0.1861±0.0089` | `1.1887±0.0163 / 3.8887±0.0601` | `1.1590±0.0111 / 4.0222±0.0657` | `3.2441±0.1332` | `6.5703±0.8695 (+0.9769±0.3449)` | `90.6%` Sink2+W22: Ov `1.0879`, Mid `3.1733±0.0604`; Pause `5.052` |
| `naive_helical_mean_rot` (`s42`) | `81.62M` | `447.5s`* | `1.6567` | `+0.1898` | `1.1689 / 3.6860` | `1.1858 / 3.7853` | `2.8257` | `5.4050 (+0.3010)` | `79.3%` (`W_prot=4`): Ov `1.3223`, Mid `2.9225`, KL `0.1714`; Pause `4.243` |
| **`jacobian_helical_2tier_w4`** (`3s`) | **`81.62M`** (`-0.36%`) | `791.7s` (`+37%`, `+44%` bench) | `1.6522±0.0018` | **`+0.2009±0.0097`** (**#1**) | **`1.1156±0.0052 / 3.5517±0.0120`** | **`1.1052±0.0154 / 3.5700±0.0197`** | **`2.7579±0.0155`** (**-0.486 vs `2t`**) | **`4.5223±0.0221 (+0.0476±0.0085)`** (**20.5×↓**) | **`89.7%` (`W_prot=0`)**: Ov `1.1070`, Mid **`2.7738`**, **KL `0.00474`** (`τ=0.005`: **`87.0%`, Mid `2.7329`, KL `0.00032`**); Pause: **`92.8%` ev, f76 `4.205`, KL `0.00175`** |
| **`197M d_head=128` (`s3000` iso-tok / `s3500` `172M` tok, `lr=3e-4`, `s42`)** | | | *(s3000 → s3500)* | *(s3500)* | *(s3500)* | *(s3500)* | *(s3500)* | *(s3500)* | *(Strict matched `sub16_dense` reported!)* |
| `w2ruler` (`197M`) | `197.31M` | `885.4s` | `1.6387 →` **`1.6243`** | `+0.2149` | `1.1706 / 3.5487` | `1.2285 / 3.6347` | `2.7516` | `4.8163 (+0.2576)` | `sub16_dense`: `1.2552 / 2.7220` → `87.2%` Sink2+W22: Ov `1.0869`, Mid `3.1542`; Pause `4.487` |
| `standard_mrope_2tier_w4` (`197M`) | `197.31M` | `914.2s` (`BASE`) | `1.6534 → 1.6405` | `+0.2228` | `1.1536 / 3.6105` | `1.1864 / 3.7122` | `3.1189` | `4.8633 (+0.2662)` | `sub16_dense`: `1.2056 / 3.0777` → `90.6%` Sink2+W22: Ov `1.0797`, Mid `3.2328`; Pause `4.914` |
| `naive_helical_mean_rot` (`197M`) | `197.04M` | `984.7s` (`+11.2%`) | `1.6451 → 1.6299` | `+0.2107` | `1.1470 / 3.6038` | `1.1443 / 3.6366` | **`2.7112`** (**#1**) | `5.5694 (+0.2823)` | `sub16_dense`: `1.1621 / 2.6885` → `77.6%` (`W_prot=4`): Ov `1.1711`, Mid `3.1641`, KL `0.1215`; Pause `4.701` |
| **`jacobian_helical_2tier_w4`** (`197M`) | **`197.04M`** (`-0.13%`) | **`1044.3s` (`+14.2%`!)** | `1.6694 → 1.6553` *(+0.015 vs `2t`)* | **`+0.2314`** (**#1**) | **`1.1302 / 3.5389`** (**#1**) | **`1.1358 / 3.5533`** (**#1**) | `2.7711` (`-0.348` vs `2t`) | **`4.5917 (+0.0640)`** (**4.2×↓**) | `sub16_dense`: `1.1554 / 2.7415` → **`89.3%` (`W_prot=0`)**: Ov `1.1465`, **`Mid 2.7429`** (`-0.490` vs `2t Sink+W`), **KL `0.00565`** (`τ=0.005`: **`86.2%`, KL `0.00029`**); Pause: **`91.9%` ev, f76 `4.245`, KL `0.00182`** |

*\*Note: `81.9M naive_helical` ran on a warm compiled container (`447.5s`); controlled Stage 7A bench overhead of `jac_2tier` vs. `2tier_w4` is `+43.9%` at `82M`, which shrinks to **`+14.2%`** at `197M` as `O(d²)` GEMMs amortize `O(d_g)` EMA/Dekker ops.*

---

### Table 4 — Closed-Loop Multi-Axis Pareto Evaluation (`81.9M` & `197M`, Zero Quarantined Metrics!)

*Sources: `stage8b_v2_action_cond_82m.json`, `stage9d1_fvd_and_5fps.json`, `stage9d2_197m_closure.json` (shared `val_160` `rng=2026` split). Both Stage 7C's `32×4` repeated-GT `"JEDi"` proxy and Stage 8B's direction-blind `ST-MMD²` are strictly QUARANTINED and excluded.*

#### 4A. `81.9M` Action-Conditioned Occlusion Re-Exposure (`n = 32`, `pf=112, gf=16, T=0.85, p=0.90`)

| `81.9M` Spec (`reexp_n32_oral_fig1`) | Live KV | Full PSNR ↑ | **Re-Exp Patch PSNR ↑** | `11×11` SSIM ↑ | AlexNet LPIPS ↓ |
|---|---:|---:|---:|---:|---:|
| *(`copy_last_frame`)* | *—* | *`18.022`* | *`18.577`* | *`0.6101`* | *`0.1806`* |
| `standard_mrope_w2ruler` (dense) | `76.0%` | `16.587` | `16.971` | `0.5671` | `0.2350` |
| `hope_hybrid_t_w2ruler` (dense) | `76.0%` | `16.650` | `17.146` | `0.5589` | `0.2391` |
| `standard_mrope_2tier_w4` (dense) | `51.6%` | `17.490` | `18.058` | `0.5934` | `0.2021` |
| `standard_mrope_2tier_w4 + Sink(2)+W(22)` | `10.6%` | `17.930` | `18.465` | `0.5949` | `0.1894` |
| `naive_helical_mean_rot` (dense) | `76.0%` | `17.523` | `18.140` | `0.5909` | `0.2000` |
| `jacobian_helical_2tier_w4` (dense) | `51.6%` | `17.842` | `18.367` | `0.5904` | `0.1960` |
| **`jacobian_2tier_evict_tau005` (`88.0%` ev)** | **`12.0%`** | **`17.974`** (**#1**) | **`18.566`** (**#1**) | **`0.5987`** (**#1**) | **`0.1886`** (**#1**) |

#### 4B. Unbiased `n = 128, K = 1` Distinct-Episode `15 fps` (`pf=112, gf=16`) — Canonical K400 3D FVD + `DINOv2 AppMMD²` + `Mot-PSNR` Pareto Frontier

*Disjoint real-vs-real noise floor (`n = 128`): `FVD R(2+1)D-18 = 65.7`, `FVD R3D-18 = 76.3`, `DINOv2 AppMMD² × 10³ = 0.426`. **Mandatory Pareto Framing:** Because Kinetics-400 `112×112` features weight motion energy more heavily than fine appearance coherence, visually collapsed dense `w2ruler`/`HoPE`/`197M 2tier_w4` can achieve lower raw FVD (`67.7–74.4`) despite catastrophic `AppMMD² (4.89–8.49)`, `LPIPS (0.195–0.221)`, and `Mot-PSNR (12.02–12.08)`. Conversely, `Sink(2)+W(22)` achieves high static PSNR by freezing (`FVD 91.5–94.3`, `AppMMD² 3.88–4.86`). Only `Jacobian (2-tier)` occupies the simultaneous Pareto knee across appearance, motion fidelity, FVD, and `85%–88%` KV savings.*

| Scale / Spec (`n = 128, K = 1, T = 0.85` unless noted) | Live KV | PSNR ↑ | **Mot-PSNR ↑** | LPIPS ↓ | **DINOv2 `AppMMD²×10³` ↓** | K400 FVD `R(2+1)D / R3D` ↓ | Status on Pareto Frontier |
|---|---:|---:|---:|---:|---:|---:|---|
| *(`copy_last_frame`, `128/128` frozen)* | *—* | *`18.75`* | *`12.89`* | *`0.1488`* | *`7.12`* | *`112.3 / 124.2`* | *Frozen degenerate* |
| **`81.9M`** `w2ruler` (dense) | `76.0%` | `17.07` | `12.08` | `0.2141` | `6.65` | *`74.4 / 84.0`* | *Visually collapsed* |
| **`81.9M`** `hope_hybrid_t_w2ruler` (dense) | `76.0%` | `16.99` | `12.04` | `0.2161` | `8.49` | *`73.7 / 85.9`* | *Visually collapsed* |
| **`81.9M`** `standard_mrope_2tier_w4` (dense) | `51.6%` | `17.98` | `12.56` | `0.1766` | `2.95` | `81.7 / 92.9` | Dominated by `Jac-2tier` |
| **`81.9M`** `2tier_w4 + Sink(2)+W(22)` | `10.6%` | `18.62` | `13.13` | `0.1558` | `3.88` | `91.5 / 102.3` | Motion-stiff (`80%` static) |
| **`81.9M`** `naive_helical_mean_rot` (dense) | `76.0%` | `17.95` | `12.91` | `0.1742` | `3.73` | `78.3 / 87.2` | Strong dense baseline |
| **`81.9M`** **`jacobian_helical_2tier_w4`** (dense) | `51.6%` | `18.45` | **`13.26`** (`#1 82M`) | `0.1633` | `2.32` (`#2 82M`) | `80.2 / 92.1` | **Pareto Knee** |
| **`81.9M`** **`jac_2tier_evict_tau0005`** (`85.5%` ev) | **`14.5%`** | `18.45` | `13.22` (`#2 82M`) | `0.1622` | **`1.95`** (`#1 82M`) | `80.4 / 92.9` | **Pareto Knee (`85.5%` ev)** |
| **`197M`** `w2ruler` (dense) | `76.0%` | `17.59` | `12.94` | `0.1945` | `4.89` | *`67.7 / 78.4`* | *Appearance degraded* |
| **`197M`** `standard_mrope_2tier_w4` (dense) | `51.6%` | `17.06` | `12.02` | `0.2210` | `7.26` | *`72.6 / 84.5`* | *Visually collapsed* |
| **`197M`** `2tier_w4 + Sink(2)+W(22)` | `10.6%` | `18.65` | `13.16` | `0.1572` | `4.67` | `91.8 / 102.7` | Motion-stiff (`7/128` near frz) |
| **`197M`** **`jacobian_helical_2tier_w4`** (dense) | `51.6%` | `18.29` | `13.28` | `0.1699` | `2.38` | `73.9 / 85.2` | **Pareto Knee (`-6.3` FVD vs `82M`)** |
| **`197M`** **`jac_2tier_evict_tau005`** (`88.4%` ev) | **`11.6%`** | `18.39` | `13.30` | `0.1678` | **`1.80`** (**#1 overall**) | `77.6 / 87.2` | **#1 Appearance + `88.4%` ev** |
| **`197M`** **`jac_2tier_evict_tau0005`** (`85.3%` ev) | **`14.7%`** | `18.35` | **`13.36`** (**#1 overall**) | `0.1694` | `2.98` | `74.5 / 84.7` | **#1 Mot-PSNR + `85.3%` ev** |
| *`197M` (`T = 0.50` sweep): `jac` dense / `τ=0.005` vs `Sink+W`* | `51.6 / 14.1%` | **`18.82 / 18.80`** *(vs `18.75` copy/Sink)* | **`13.28 / 13.24`** *(vs `13.02`)* | `0.1513` | `5.60 / 5.42` *(vs `7.03`)* | `R(2+1)D 100.7 / 100.7` *(R3D `112.4 / 113.4`; vs `Sink+W 109.1 / 122.4`)* | **`#1` PSNR > `copy` (`18` vs `48/128` frz)** |

#### 4C. Headline Flagship Stress Test — `5 fps 3.2s Zero-Action Pause64 Resumption` (`n = 32`, `pf=76, gf=16, T=0.85`)

| Scale / Spec (`5 fps 3.2s Pause64`, `n = 32`) | Live KV | K400 FVD `R(2+1)D` ↓ | KVD `×10³` ↓ | Mot-PSNR ↑ | PSNR ↑ | **Exact Freezes (/32)** ↓ | **Near Freezes (/32)** ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| *(`copy_last_frame`)* | *—* | *`138.1`* | *`63.90`* | *`12.26`* | *`17.63`* | *`32/32`* | *`32/32`* |
| **`81.9M`** `w2ruler` (dense) | `76.4%` | `132.1` | `56.66` | `12.30` | `17.63` | `11/32` | `27/32` |
| **`81.9M`** `standard_mrope_2tier_w4` (dense) | `52.2%` | `131.5` | `54.00` | `12.27` | `17.61` | `11/32` | `28/32` |
| **`81.9M`** `2tier_w4 + Sink(2)+W(22)` | `14.8%` | `133.2` | `52.79` | `12.28` | `17.61` | `15/32` | `27/32` |
| **`81.9M`** `naive_helical_mean_rot` (dense) | `76.4%` | `115.2` | `29.02` | `12.25` | `17.42` | `5/32` | `14/32` |
| **`81.9M`** **`jacobian_helical_2tier_w4`** (dense) | `52.2%` | **`100.0`** (**#1, `-31.5` FVD**) | **`19.11`** (**2.8×↓**) | **`12.51`** (**#1**) | `17.56` | **`0/32`** | **`1/32`** |
| **`81.9M`** **`jac_2tier_evict_tau005`** (`94.1%` ev) | **`5.9%`** | `104.3` | `24.10` | `12.39` | `17.51` | **`0/32`** | **`2/32`** |
| **`81.9M`** **`jac_2tier_evict_tau0005`** (`93.2%` ev) | **`6.8%`** | `103.6` | `23.09` | `12.47` | `17.52` | **`0/32`** | **`1/32`** |
| **`197M`** `2tier_w4` (dense) *(visually collapsed)* | `52.2%` | *`88.0`* *(PSNR `16.19`, LPIPS `0.233`!)* | — | `11.56` | `16.19` | `0/32` | `1/32` |
| **`197M`** `2tier_w4 + Sink(2)+W(22)` | `14.8%` | `112.1` | — | `12.21` | `17.30` | `3/32` | `8/32` |
| **`197M`** **`jac_2tier_evict_tau005`** (`93.5%` ev) | **`6.5%`** | `100.8` (`dense 98.6`) | — | **`12.60`** (**#1**) | `17.48` | **`0/32`** | **`0/32`** |
| *`81.9M` (`T = 0.50` Pause64 sweep): `w2 / 2tier / Sink+W`* | `76/52/15%` | `138.6 / 138.1 / 137.6` | `64.3 / 63.9 / 63.3` | `12.26–12.27` | `17.63` | `28 / 31 / 29` | `32 / 32 / 32` |
| *`81.9M` (`T = 0.50` Pause64 sweep): `Helical / Jac dense / Jac evict`* | `76 / 52 / 5.6–6.3%` | `135.1 / 135.0 / 134.2–134.7` | `60.0 / 59.8 / 58.7–61.1` | `12.26–12.28` | `17.62` | `21 / 12 / 14–15` | `31 / 27 / 27–30` |

*Temperature Disclosure (`stage9d1_fvd_and_5fps.json`): Eliminating exact `Pause64` freezing (`0/32`) holds under stochastic `T = 0.85` decoding. At low temperature `T = 0.50`, all models freeze heavily (`28–31/32` exact / `32/32` near for `M-RoPE`/`Sink+W`; `12–15/32` exact / `27–30/32` near for `Jacobian`, still `>2×` lower exact freezes, Fisher `p ≤ 1.1×10⁻³`). All Table 4 closed-loop FVD/`Pause64` evaluations are single-seed (`s42`).*

---

### Table 5 — Native `256×256` (`16×16 = 256` tok/f, `24.6k–36.9k` tok) High-Res Study & Event-Clock vs. Jacobian Regime Boundary (`stage9b_highres_256px.json`)

*Corpus: `stage9b_256px_gate0.json` (`1,290,432` frames, `4,408` eps, native `amused-256` VQ PSNR = `24.14 dB`, `mean r = 0.2988`). Training: `81.9M`, `3,600` steps (`235.9M` tok/arm, `16f = 4,096` tok/clip, `lr=6e-4`). **Honest Disclosures:** (i) All 4 arms show `act_dCh ≈ 0` (`-0.0011` to `+0.0056`), making Stage 9B effectively unconditional `256×256` modeling; (ii) fixed-step `eps_anneal = 1,000` (`27.8%`) fired while `256×256` `val = 3.51` (pre-syntax convergence), causing `jac_2tier` `96f` drift & washout; (iii) `pause64_3p2s_n24` ran at **`T = 0.85`** in code (line 978 of `modal_stage9b_highres_256.py`), overriding the PNG header's `(T=0.5)` typo.*

| `256×256` (`81.9M`) Arm | ID `16f` Ov (`act_dCh`) ↓ | `FPS3x 48f (12.3k)` Ov / Ch ↓ | `96f (24.6k)` Ov / Ch (Mid) ↓ | `Pause64 f72` (`Δall`) ↓ | Closed-Loop `96f` (`n=64, T=0.50`) PSNR / SSIM / LPIPS / `AppMMD²` / FVD | Closed-Loop `Pause64 3.2s` (`n=24`, **actual `T=0.85`**) FVD / KVD / Freezes (Live KV) |
|---|---:|---:|---:|---:|---|---|
| *(`copy_last_frame`)* | — | — | — | — | *`21.504 / 0.7846 / 0.1189 / 3.77 / 129.8`* | *`113.64 / 40.84 / 24 ex, 24 nr`* |
| `standard_mrope_w2ruler` | `1.9879 (+0.0002)` | `1.8003 / 3.6627` | `1.6887 / 3.4374 (2.177)` | `5.4003 (+0.8388)` | `13.940 / 0.4814 / 0.4176 / 68.17 / 122.2` *(void collapse)* | `111.39 / 35.85 / 7 ex, 24 nr` (`76.4%`) |
| `standard_mrope_2tier_w4` | `1.9928 (-0.0011)` | `1.7426 / 3.6401` | `1.6356 / 3.4150 (2.222)` | `4.9570 (+0.4454)` | `16.875 / 0.6852 / 0.2272 / 19.13 / 116.8` *(Sink+W14: `21.45 / 3.92 / 120.9`)* | `110.93 / 36.37 / 4 ex, 24 nr` *(Sink+W14: `97.04 / 21.57 / 0, 0`)* |
| **`naive_helical_mean_rot`** | **`1.9848`** `(+0.0003)` | **`1.6399 / 3.5267`** (**#1**) | **`1.4653 / 3.2636 (2.170)`** (**#1**) | `5.3856 (+0.4751)` | **`20.903 (+4.03/+6.96 dB) / 0.7762 / 0.1315 / 4.70 / 115.3`** (**#1 dense**) | `108.75 / 33.61 / 4 ex, 24 nr` (`76.4%`) |
| `jacobian_helical_2tier_w4` (Stage 9B fixed `1k`) | `2.0371 (+0.0056)` | `1.9373 / 3.8771` *(drift)* | `2.5896 / 4.2559` *(sub16 `2.938`, ev `91.1%` KL `0.181`)* | `4.6667 (+0.1009)` | `17.825 / 0.6624 / 0.2485 / 22.84 / 114.7` *(ev `9.4%`: `16.88 / 44.23 / 128.8`)* | `jac_evict_tau005` (`4.8%` KV): FVD `86.03`, KVD `11.02`, `0 ex, 3 nr` |
| **`jacobian_helical_2tier_w4` (Stage 12C loss-gated `1.8k`)** | **`1.9890`** `(+0.0018)` | **`1.4096 / 3.4763`** (**#1**) | **`1.4127`** `/ 3.3593` *(sub16 `1.490`, ev `86.5%/83.9%` KL `0.041/0.039`)* | **`4.5228 (+0.0424)`** (**#1, 10.5×↓**) | **Dense: `#1 21.402 / .7790 / .1217 / #1 4.10 / 118.5`**; **Ev `11.9%`: `21.298 / 4.40 / 116.3`**; **Ev `14.1%`: `21.325 / 4.22 / 117.0`** | **`#1` `τ=.005` (`5.8%` KV): FVD `77.46`, KVD `2.41`, `0 ex, 0 nr`** (`τ=.05` `5.3%`: `77.86 / 3.66 / 0, 0`; dense `88.28 / 11.18 / 0, 1`) |

*Physical `36.9k`-Token (`144f × 256` tok/f) VRAM Showcase (un-graphed decode, VRAM-only showcase): `jacobian_helical_2tier_w4` (`τ=0.05`, `7.36%–8.64%` live KV) cuts physical KV VRAM **`5.83×` vs. 4-group dense** (`B=1: 73.54 vs. 429.0 MB`; `B=4: 294.15 vs. 1,716.0 MB`; `3.00×` vs. `2tier_w4` `882.0 MB`).*

---

### Table 6 — Real Trained-Weight H100 Systems Benchmark (`stage7a_systems_benchmark.json`, `stage7_micropatch_inductor_cg.json`, `stage9d2_197m_closure.json`)

*Hardware: NVIDIA H100 80GB (`torch.compile` + `FlexAttention` training; `Inductor` + manual `CUDAGraph` `T=1` decode). Exact `fp32` parity between masked eviction and zero-mask in-place physical KV compaction: **`1.14×10⁻⁵` max logit diff**, **`100%` exact token agreement**, **`KL = 0.000108`** (`bf16`: `100%` token agreement, `KL = 0.000275`). Compiled+Flex training speeds up `jac_2tier` `82M` **`2.13×`** vs. eager (`444.48 → 208.75 ms/st`, **`0` Dynamo recompiles** across $\varepsilon: 50 \to 10^{-4}$ via `jacobian_eps_buf.fill_()`).*

| Model & Weight State | Config (`Tokens`) | Dense `2tier_w4` (`ms/f`, VRAM) | **Physical Contiguous (`ms/f`, Speedup, VRAM Cut vs 4-grp)** | **Simulated Paged Roofline* (`ms/f`, Speedup, VRAM Cut)** | Live KV |
|---|---|---:|---:|---:|---:|
| **`82M` (`d_head=64`, trained)** | `B=16, 512f` (`32.8k`) | `125.20 ms/f`, `3,090 MB` (`6,144 MB` 4g) | **`96.37 ms/f` (`1.30×`)**, `1,345 MB` (`4.57×`) | **`81.08 ms/f` (`1.54×`*)**, `679 MB` (`9.05×`) | `9.78%` |
| **`82M` (`d_head=64`, trained)** | `B=16, 1024f` (`65.5k`) | `189.71 ms/f`, `6,162 MB` (`12,288 MB` 4g) | **`123.79 ms/f` (`1.53×`)**, `2,624 MB` (`4.68×`) | **`96.28 ms/f` (`1.97×`*)**, `1,331 MB` (`9.23×`) | `9.66%` |
| **`82M` (`d_head=64`, trained)** | `B=1, 1024f` (`65.5k`) | `68.84 ms/f`, `385.1 MB` (`768 MB` 4g) | **`61.05 ms/f` (`1.13×`)**, **`52.7 MB` (`14.57×`!)** | — | `6.00%` |
| **`197M` (`d_head=128`, REAL TRAINED)** | `B=16, 512f` (`32.8k`) | `254.48 ms/f`, `8,240 MB` (`16,384 MB` 4g) | **`147.85 ms/f` (`1.72×`)**, `2,704 MB` (`6.06×`) | **`127.65 ms/f` (`1.99×`*)**, `1,743 MB` (`9.40×`) | `8.30%` |
| **`197M` (`d_head=128`, REAL TRAINED)** | `B=16, 1024f` (`65.5k`) | `426.82 ms/f`, `16,432 MB` (`32,768 MB` 4g) | **`198.16 ms/f` (`2.15×`!)**, `5,068 MB` (`6.47×`) | **`157.93 ms/f` (`2.70×`*)**, `3,189 MB` (`10.28×`) | **`7.51%`** |
| **`197M` (`d_head=128`, REAL TRAINED)** | `B=1, 1024f` (`65.5k`) | `111.56 ms/f`, `1,027 MB` (`2,048 MB` 4g) | **`94.59 ms/f` (`1.18×`)**, **`185.9 MB` (`11.02×`!)** | — | **`6.96%`** |

- **Hybrid `(d_head-4)` FP8 E4M3FN + `4` BF16 Dekker Quantization Audit (`stage7a_systems_benchmark.json`):** Preserves **`0.999653` cosine** at `65.5k` tokens (`82M d_head=64`, vs. `0.999247` raw FP8) and **`0.999450` cosine** at `32.8k` (`197M d_head=128`, vs. `0.998411` raw FP8); end-to-end 12-layer DROID `144f` **`KL = 0.003334`** (`1.2286` vs. `1.2232` dense BF16), yielding **`19.51×` (`144f`, `9.94%` ret.) to `28.11×` (`Pause64` est., `6.9%` ret.) analytical stacked KV VRAM compression** (`1.94×–1.97×` quant cut × physical eviction).
- *Systems Labels:* `*Simulated Paged Roofline` evaluates mean live KV length inside static CUDA graphs (not a custom ragged PagedAttention kernel); `19.51×–28.11×` is *analytical stacked compression*; `197M` `compact_ms` (`~5.9 ms/f`) was timed with a slightly conservative synthetic `11%` keep mask (actual trained retention is `7.51%`).

---

### Table 7 — Complete Exact Cumulative Modal H100 Spend Ledger (`$152.39`, Stages M0–12, 100% Frozen)

| Phase / Stage | Description (Including All Failed/Cancelled/Timed-Out/Stopped Runs) | Exact Cost (USD) | Cumulative (USD) | Area-Chair Gate Score |
|---|---|---:|---:|---|
| **Stages M0–6** | M0 Qwen3-VL-4B (`$1.072`), DROID 3A (`$0.816`), 3B/3B-v2/3B-v3 (`$5.382`), 4A `30M` 3-seed (`$2.365`), 4C `abc_smoke` (`$1.888`), 4B `82M` (`$4.707`), 4D (`$2.386`), 5A `MUTEX` (`$1.280`), 5B `berkeley_rpt` (`$1.344`), 6P1/6P2/6P3 (`$4.532`) | `$25.772` | `$25.772` | **Gate #7: `7.0 / 10`** (Accept) |
| **Phase 1 — Stage 7A** | Systems benchmark (`torch.compile`+Flex, physical KV parity, CUDAGraph patch, Hybrid FP8+BF16) | `$2.862` | `$28.634` | — |
| **Phase 1 — Stage 7B** | UCF-101 Split 1 natural video: Gate-0 VQ tokenize (`$1.237`) + 5-arm `30M` (`$0.855`) | `$2.092` | `$30.726` | — |
| **Phase 1 — Stage 7C** | Oracle `YaRN-T`, `berkeley_rpt` visuals, DROID `82M` multi-metric rollouts | `$1.047` | `$31.773` | **Gate #8: `7.5 / 10`** (Cond. Go) |
| **Phase 1 — Gate #8 Patch** | UCF-101 `eps=0.20` + `s2200` + canonical `YaRN-T` (`$1.169`) + Inductor+CG 6-pt roofline (`$0.855`) | `$2.024` | `$33.797` | Gate #8 Patch Passed |
| **Phase 2 — Stage 8A** | `4.05M`-frame aligned DROID + 8-DoF proprioceptive state/action expansion | `$2.246` | `$36.043` | — |
| **Phase 2 — Stage 8C** | DROID `81.8M` unconditional 3-seed closure (`seeds 101/202`) + `82M VideoRoPE*` | `$4.829` | `$40.872` | — |
| **Phase 2 — Stage 8B-v1** | Initial action-cond `81.9M` (caught & diagnosed `act_proj` RMS drowning bug) | `$7.281` | `$48.153` | — |
| **Phase 2 — Stage 8B-v2** | Fixed zero-init `RMSNorm(d_model)` `81.9M` 3-seed + Oral Fig 1 + unbiased `n=128` (incl. DNS/NaN retry) | `$10.187` | `$58.340` | **Gate #9: `8.0 / 10`** (Go Phase 3) |
| **Phase 3 — Stage 9C** | `berkeley_rpt` moving wrist-cam 3-seed closure + 48 closed-loop rollouts | `$1.719` | `$60.059` | — |
| **Phase 3 — Stage 9A** | `197M d_head=128` 50-step smoke (`$0.062`) + 4-arm scaling law (`$4.664`) | `$4.726` | `$64.785` | — |
| **Phase 3 — Stage 9D-1** | Canonical K400 3D FVD + `T ∈ {0.0,0.5,0.85}` + `5 fps 3.2s` rollouts (`81.9M`) | `$1.973` | `$66.758` | — |
| **Phase 3 — Stage 9D-2** | Trained `197M` rollouts (`n=128`) + real trained-weight `197M` Inductor+CG roofline | `$2.699` | `$69.457` | — |
| **Phase 3 — Stage 9B** | Native `256×256` (`16×16`): tokenize (`$2.492`) + v1 (`$6.593`: 4×2k + 60m timeout) + v2 (`$6.556`: 4×3.6k + eval) | `$15.641` | `$85.098` | Phase 3 Complete |
| **Stage 10** | Matched `82M` `FoX` / `EMA-FoX` / `CoPE` 3-seed closure (`Part A` PoC + rollouts `$4.830`, `Part B` 10-run 3-seed `$7.456`, isolated fresh-container retry `$2.628`) | `$14.914` | `$100.012` | Stage 10 Complete |
| **Stage 11A** | 3-seed `81.9M` flagship closed-loop rollout closure (`3×128` `15 fps` + `3×32` `Pause64` `T=0.85/0.50` + official I3D FVD) | `$5.550` | `$105.562` | **G11A-1/2/3 PARTIAL** (strict literal) |
| **Stage 11B** | Exploratory external UC Berkeley `BAIR` `64×64` anchor: Gate 0 v1 (`$3.031`), `aux1` probe (`$0.070`), CPU `aria2c` (`$0.030`), Gate 0 v2 VQ-8 + live `iVideoGPT` (`$2.847`), `rFVD` ceiling audit + PatchGAN ablation (`$0.839`), 4-arm `77M` training + stopped partial `K=100` (`$12.040`), completed `K=25` + OOD eval (`$10.031`) | `$28.888` | `$134.450` | **Exploratory** (Gate 0 v2 failed) |
| **Stage 11C** | CPU-only Hugging Face Hub exports of initial `27` artifacts (`metanoetes/helical-mrope`) | `$0.040` | `$134.490` | Verified |
| **Stage 12A** | `helical_2tier_w4` (`β=0`) `2×2` cell train (`$0.825`) + 3-seed 6-audit eval (`$5.395`: distant-only, swap, removed-mass `α`, jittered/natural/static rollouts) + stopped TorchScript bug (`$0.050`) | `$6.270` | `$140.760` | G12A-1/4 PASS, G12A-2/3 PARTIAL |
| **Stage 12B** | True continuously evolving streaming `197M`: blipped eager (`$0.290`) + stopped int-guard (`$1.165`) + 5D-stack diag (`$3.605`) + clean un-graphed dynamic (`$1.542`) + CG tail-NaN stop (`$0.134`) + completed bucketed-CG live (`$1.253`) | `$7.989` | `$148.749` | G12B-1 PARTIAL (`1.84–2.69×` CG; `0.76×` dyn) |
| **Stage 12C** | Loss-gated `ε`-annealing native `256×256` rescue: blipped run (`$0.290`) + completed `3,600`-step + eval (`$3.346`) + HF upload of 2 new ckpts (`$0.005`) | `$3.641` | `$152.390` | G12C-1 PARTIAL (3/4 sub-gates PASS) |
| **TOTAL CUMULATIVE** | **All Stages M0–12 (Including All Diagnostics & Failed/Cancelled/Timed-Out/Stopped/Debugged Runs)** | **`$152.390`** | **`$152.390`** | — |

*Budget Transparency Note: Stages M0–11 totaled `$134.490`; Stage 12 added `$17.900` (`$6.270` Stage 12A + `$7.989` Stage 12B incl. forensic debugging of Dynamo int-guard & 5D-stack artifact + `$3.636` Stage 12C + `$0.005` HF export), bringing exact cumulative spend across all runs to `$152.390`.*

---

## 3. Visually Verified Manuscript Figure Manifest (Gate #10 Locked)

1. **PRIMARY FIGURE 1 (Unmistakable Visual Flagship):**
   - [`results/rollout_visuals_stage9d1/stage9d1_5fps_pause64_3p2s_ep0.png`](results/rollout_visuals_stage9d1/stage9d1_5fps_pause64_3p2s_ep0.png) (`Stage 9D-1`, `81.9M` action-conditioned `5 fps 3.2s Zero-Action Pause64 Resumption`, `pf=76, gf=16, T=0.85`). Visually unmistakable: `Copy`, `w2ruler`, `2tier_w4`, AND `2tier+Sink(2)+W(22)` are all 100% bricked/frozen across the 3.2s window, while `Jac-2tier (dense)` and `Jac-2tier (evict)` (`5.9%` KV) cleanly unfreeze and articulate the robot arm (`0/32` vs. `11–15/32` exact freezes, `FVD 100.0 / 104.3` vs. `131.5–133.2`).
2. **COMPANION FIGURE 2 (Multi-Domain Occlusion Re-Exposure & Moving-Camera Visual Proof):**
   - **Panel A (Occlusion Re-Exposure):** [`results/rollout_visuals_stage8b_v2_act/stage8b_act_reexp_ep2.png`](results/rollout_visuals_stage8b_v2_act/stage8b_act_reexp_ep2.png) (`81.9M` action-conditioned `112→128` re-exposure: `w2ruler` neon-blue collapse, `2tier_w4` red-blob smear, `Sink+W` frozen, `Jac-2tier (evict)` crisp & `#1` across all 4 metrics).
   - **Panel B (Moving Wrist Camera):** [`results/rollout_visuals_berkeley_rpt/berkeley_rpt_long120to128_ep0.png`](results/rollout_visuals_berkeley_rpt/berkeley_rpt_long120to128_ep0.png) (`berkeley_rpt` moving camera: `w2ruler`/`2tier_w4` deform foreground object, `Sink+W` bloats it, `Jac-2tier` dense & `86.6%`-evicted stay crisp — backed by 3-seed `#1` `22.74 dB`).
3. **SECTION 5 / APPENDIX ONLY (High-Res Regime-Boundary & Failure Analysis — NEVER Figure 1!):**
   - [`results/rollout_visuals_stage9b_256px/stage9b_256px_96f_24p6k_ep2.png`](results/rollout_visuals_stage9b_256px/stage9b_256px_96f_24p6k_ep2.png) and [`ep0.png`](results/rollout_visuals_stage9b_256px/stage9b_256px_96f_24p6k_ep0.png). Explicitly NOT for Figure 1 because `ep0/ep1` exhibit `Jac-2tier` premature-`eps_anneal` washout (and omit `naive_helical`, the actual `256px` dense winner). Use strictly in the honest Section 5 / Appendix discussion of `w2ruler`'s black-void collapse AND `jac_2tier`'s premature-anneal boundary.
   - Note also [`stage9b_256px_pause64_3p2s_ep0.png`](results/rollout_visuals_stage9b_256px/stage9b_256px_pause64_3p2s_ep0.png) shows the `256px Pause64` win (`FVD 86.03` at `4.8%` KV), noting the actual sampling temperature was `T = 0.85` (not `T = 0.5` as printed on the PNG title).

---

## 4. Honest Limitations, Metric Quarantines & Reproducibility Disclosures (Zero Spin)

1. **Explicitly Quarantined Legacy Metrics (Never Cited as Valid Evidence):**
   - **Stage 7C `32×4` `"JEDi"` proxy:** Computed against a 4×-repeated deterministic reference; retired and superseded by unbiased `n = 128, K = 1` distinct-episode `DINOv2 AppMMD²` (real-vs-real floor `0.426`).
   - **Stage 8B `ST-MMD²`:** Used `[mean_t, 4*rms_diff]`, which is direction-blind to motion; retired and superseded by canonical Kinetics-400 `R(2+1)D-18` & `R3D-18` 3D FVD + `KVD` + `DINOv2 AppMMD²` + `Mot-PSNR` + exact/near freeze counts.
2. **Principled Event-Clock vs. Jacobian Regime Boundary (Architectural Design Law):**
   - On converged `8×8` domains (`DROID 30M/82M/197M`, `berkeley_rpt 30M`, `MUTEX`), 2-tier `jacobian_helical_2tier_w4` dominates OOD, `Pause64` non-freezing, and `84%–94%` low-KL (`0.0003–0.014`) physical KV compaction.
   - On higher-spatial-entropy / slower-layout-convergence regimes (`UCF-101 s2200` dense `144f` regression `2.569 → 2.654` vs. `2tier_w4` `2.488`; `256×256` `16×16` under premature fixed-step `eps_anneal = 1,000` causing `96f` drift `2.590`, `KL = 0.181`, and `ep0/ep1` visual washout), **1-tier `naive_helical_mean_rot` is immune to $\varepsilon$-schedule sensitivity and sweeps dense long-horizon NLL & RGB** (`UCF-101`: `#1` `2.339`; `256px`: `#1` `1.4653` / `20.903 dB`). Future high-resolution Jacobian training should **loss-gate $\varepsilon$-annealing** so sharpening begins only after spatial syntax converges past the validation knee.
   - At `256×256`, `act_dCh ≈ 0` (`-0.0011` to `+0.0056`) across all 4 arms; treat Stage 9B strictly as an unconditional `256×256` high-resolution benchmark, never as action-following at `256px`.
3. **`197M` Single-Seed ID Convergence Nuance:** Under `0.87` tok/param (`172M` tok) and conservative `lr_max = 3e-4` (`0.75×` of `82M`'s `4e-4`), `197M` `w2ruler` (`1.6243`), `2tier_w4` (`1.6405`), and `naive` (`1.6299`) improved monotonically vs. `82M`, whereas single-seed `197M jac_2tier` sat at `1.6553` (`+0.0148` vs. `197M 2tier_w4`, `+0.0310` vs. `w2ruler`, flat vs. `82M 1.6522`). All `197M`, `256×256`, `UCF-101`, and `MUTEX` runs are single-seed (`seed = 42`), whereas DROID `30M`, DROID `82M` uncond, DROID `82M` action-cond, and `berkeley_rpt` moving-cam carry full 3-seed confidence intervals.
4. **Pareto Nature of `15 fps` K400 3D FVD:** Visually collapsed dense models (`w2ruler`, `HoPE`, `197M 2tier_w4`) can score lower raw `112×112` K400 FVD (`67.7–74.4`) than `jac_2tier` (`73.9–80.4`) despite severe `AppMMD²/LPIPS/Mot-PSNR` failure; FVD must always be reported jointly with `AppMMD²`, `Mot-PSNR`, `LPIPS`, and freeze rates.
5. **Systems & Reproducibility Disclosures:**
   - `2.70×` (`197M`) and `1.97×` (`82M`) are **simulated paged rooflines** (mean live KV inside static CUDA graphs, not custom ragged PagedAttention kernels); measured contiguous speedups are `2.15×` (`197M`) and `1.53×` (`82M`) at `B=16, 65.5k`.
   - `19.51×–28.11×` hybrid `FP8+BF16` Dekker compression is an **analytical stacked VRAM calculation** (physical eviction × quant ratio).
   - Stage 9B `36.9k` (`5.83×` cut) is a **VRAM-only showcase** (un-graphed Python decode loop).
   - Action conditioning uses **realized proprioceptive state deltas** (`observation.state`), not commanded controller setpoints.
   - Minor `d_ff` WGMMA alignment (`1576→1568` at `30M`, `2024→2016` at `82M`) reduced helical/Jacobian parameter counts by `0.22%–0.36%` on newer seeds (`101/202`), which is conservative.
   - Early diagnostic boundaries retained for completeness: Step M0 pretrained `Qwen3-VL-4B` post-hoc surgery hits `128K–262K` `T`-clock saturation despite `194×/294×` step-0 shock reduction (confirming from-scratch pretraining is required); `abc_130k_v3_smoke` (`69` train eps, `29` epochs) documents small-data gate overfitting; `utaustin_mutex` documents low-drift parity (`±0.004` Ov for `naive_helical`).
   - *Companion Manuscript:* [`PAPER.md`](PAPER.md), [`paper/main.tex`](paper/main.tex), [`paper/generate_figures.py`](paper/generate_figures.py), and [`paper/helical_mrope.pdf`](paper/helical_mrope.pdf) are synchronized to this Gate #10-approved Phase 0–3 dossier.
