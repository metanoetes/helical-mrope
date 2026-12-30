# Helical M-RoPE: Event-Clock Temporal Indexing & Trainable Physical KV Eviction for Causal Video World Models

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25788449.svg)](https://doi.org/10.5281/zenodo.25788449) *(Concept DOI · `v2.2.0` Version DOI: [`10.5281/zenodo.25788450`](https://doi.org/10.5281/zenodo.25788450))*

**Author:** Peter Wei (`peterwei.org`)  
**Paper & Artifacts:** **17-Page Canonical Preprint (`v2.2.0`):** [`paper/helical_mrope.pdf`](paper/helical_mrope.pdf) ([`paper/main.tex`](paper/main.tex)) · **Stage 15/16 Gate Scorecard:** [`STAGE15_16_GATE_SCORECARD.md`](STAGE15_16_GATE_SCORECARD.md) · [`PAPER.md`](PAPER.md) · [`FINAL_PAPER_SUMMARY.md`](FINAL_PAPER_SUMMARY.md) · **Checkpoints:** [`huggingface.co/metanoetes/helical-mrope`](https://huggingface.co/metanoetes/helical-mrope) (`52` Stages 1–14 published; `6` Stage 15B/16A + `3` Stage 17 archived on Modal)  
**Companion Papers:** Paper 1A [`state-gated-rope`](https://github.com/metanoetes/state-gated-rope) (`v0.7.0`, DOI [`10.5281/zenodo.25788445`](https://doi.org/10.5281/zenodo.25788445), 1D event-clock RoPE) · Unit A [`gauge-sequence-models`](https://github.com/metanoetes/gauge-sequence-models) (`v1.2.0`, DOI [`10.5281/zenodo.25788454`](https://doi.org/10.5281/zenodo.25788454), Unified Non-Abelian $SO(3)\oplus 1$ Attention & Linear Recurrence)

Autoregressive video Transformers (`M-RoPE`, `VideoRoPE`, `HoPE`) incur linear KV-cache memory growth, quadratic attention compute, and wall-clock temporal phase drift across variable frame rates (`3×–4×` FPS), natural and idle pauses, and long-horizon rollouts (`5×–6×` training length). Fixed-window truncation (`StreamingLLM` / `Sink+W`) bounds memory only by discarding distant scene history, while front-end frame deduplication cannot evict static background patches inside active frames or survive sensor jitter at a single threshold.

**Helical M-RoPE** unifies three mechanisms under a single learned raster-causal visual novelty signal inside unmodified FlashAttention and `FlexAttention` (**zero custom attention kernels**, `-0.36%` to `+0.11%` matched parameter spread across all scales; exact `+0.0001%` for `v2.0`/`v2.1` at `81.91M`):

1. **Strictly Raster-Causal `2D+T` Event Clock (`naive_helical_mean_rot`):** Replaces wall-clock $t$ with a 1-frame-lagged, patch-matched causal EMA dead-zone clock $C_{f,k} = \sum_{\tau < f} g_{\tau,k}$ (`0.000000` future-patch leak, pre-$\tanh$ mean pooling that is `1/K`-linear on sparse discrete patch-change events with explicit smooth-motion limits analyzed in `paper/main.tex` §2.1, exact intra-frame `(H,W)` identity) and optional 14-bit Dekker double-`bf16` decay (`value_mode="none"`, QK-only).
2. **Zero-Channel-Cost Key-Folded Log-Novelty Bias & 2-Tier Physical KV Eviction (`event_evict_2ch_nope_2tier_w4` [`v2.1`, 2-ch `λ=0` + 2 NoPE] / `event_evict_2ch_2tier_w4` [`v2.0`, 2-ch `λ=0`] / `jacobian_nodecay_2tier_w4` [4-ch `λ=0`] / `jacobian_helical_2tier_w4` [4-ch `λ>0`]):** Folds the per-patch key-only scalar log-novelty softmax bias $b_{n,k} = \log(g_{f_n,p_n,k} + \varepsilon)$ (log-linear annealing $\varepsilon: 50 \to 10^{-4}$ via zero-recompile `jacobian_eps_buf`) directly into the trailing **2** (`v2.1`, allocating the 2 reclaimed dimensions as unrotated `NoPE` content channels while keeping the rotary spectrum bit-identical to `(6,12,12)/(22,20,20)`) or **4** Dekker key channels on archive KV groups (`hk = 0, 1`) paired with fixed $O(1)$ local sliding-window rulers (`hk = 2: W = 4`, `hk = 3: W = 2`). Near-static patches ($g_{f,p,k} \le \tau$) receive vanishing softmax weight and are **physically evicted in-place from the KV cache** (`attn_mask=None`, `W_prot = 0`, finite `-2048.0` sentinel for ragged batches).

![Controlled 5 fps 3.2s Zero-Action Pause64 Diagnostic (81.9M DROID)](results/rollout_visuals_stage9d1/stage9d1_5fps_pause64_3p2s_ep0.png)

*Figure 1 (Controlled pause diagnostic — `Stage 9D-1` `s42` ep0, backed by `Stage 11A` 3-seed `96`-rollout closure on `81.9M` DROID, `T=0.85`): while trivial front-end frame deduplication can also handle exact-duplicate pauses, `Jacobian (2-tier)` preserves **uncontaminated distant-only scene memory** (`DistOnly 3.63–3.70` vs. `4.23–4.29` for perceptual/VQ frame dedup and `3.83–4.59` for `PatchChangeEvict`/`M-RoPE`/`Sink+W`), outperforms baselines on **real un-synthesized natural DROID pauses** and **strictly command-conditioned rollouts** (`actions_f16` only, Stage 14C) at `10%–13%` live KV, and cuts H100 live decode peak VRAM up to `3.86×` (`-25.17 GiB` at `B=32`; `4.16×` / `-26.82 GiB` for same-container weight-grafted `v2.1`). On this controlled `T=0.85` `Pause64` diagnostic, `M-RoPE`, `FoX`, and `Sink+W` freeze heavily (`60/96`, `59/96`, `27/96` exact), whereas `Jacobian` dense and evicted (`5.5%–6.4%` KV) hit `0/96` exact (`6–7/96` near; `RAFT-Small` `dir_acc_60deg` `+7.7–10.3pp`, candidly noting `-0.087 dB` paired PSNR vs. frozen `M-RoPE`; at `T=0.50`, all models freeze heavily with `Jacobian` at `32–37/96` vs. `93/96` `M-RoPE`).*

---

## Headline Verified Results

All tables, effect sizes, metric quarantines, and honest limitations are compiled in [`FINAL_PAPER_SUMMARY.md`](FINAL_PAPER_SUMMARY.md) and backed by raw JSON logs in [`results/`](results/).

| Benchmark / Axis | Matched Baseline (`M-RoPE 2-tier` / `Sink+W`) | **Helical / Jacobian M-RoPE** | Source JSON |
|---|---|---|---|
| **DROID `81.8M` Uncond (3 seeds)** | `144f`: `1.253/4.398`, `MidRe`: `3.857`, `Pause64 Δ`: `+1.017` | **Jac 2-tier (`3/3` seeds):** `1.192/4.003`, `MidRe 3.334`, **`+0.058` (`17.5×`↓)**, `89.1%` ev (`KL 0.0012`) | [`stage8c_82m_multiseed.json`](results/stage8c_82m_multiseed.json) |
| **Moving Wrist Cam `berkeley_rpt` (3 seeds, `48` rollouts)** | Dense: `20.66 dB` (`13.36` Mot); `Sink+W`: `21.53 dB` (`14.54` Mot) | **Jac evict (`13.4%` KV):** **`22.74 dB` (`+2.07/+1.20 dB`, 16-clip 95% CI `[+1.34,+2.81]` / `[+0.57,+1.86]`)**, **`14.89` Mot (`+1.09 > copy`)**, `0.8046 SSIM`, `0.1319 LPIPS` | [`stage9c_berkeley_3seed.json`](results/stage9c_berkeley_3seed.json) |
| **Action-Cond `4.05M` DROID `81.9M` (3 seeds) & `197M`** | `82M`: `MidRe 3.244`, `Pause64 Δ +0.977`; `197M`: `AppMMD² 4.67–7.26` | **`82M` (`3/3` seeds):** `MidRe 2.758`, **`20.5×`↓ Pause** (`89.7%` ev); **`197M` (`s42`):** **`#1 AppMMD² 1.80`**, **`#1 Mot 13.36 dB`**, `+14.2%` train overhead | [`stage8b_v2_action_cond_82m.json`](results/stage8b_v2_action_cond_82m.json), [`stage9a_197m_scaling.json`](results/stage9a_197m_scaling.json) |
| **`5 fps 3.2s Pause64` Resumption (`3 seeds`, `96` rollouts, `81.9M`)** | `T=0.85`: `M-RoPE 60/96`, `FoX 59/96`, `Sink+W 27/96`, `CoPE 4/96` exact (`R(2+1)D 116.5–135.2`); `T=0.50`: `93 / 87 / 68 / 33` of `96` | **Jac dense / `6.4%` / `5.5%` KV:** `T=0.85`: **`0/96` exact `[0,0,0]`**, `6–7/96` near, **`R(2+1)D 101.3–104.6`**, **I3D `850–920`**; `T=0.50`: `32–37/96` exact (`79–84/96` near) | [`stage11a_3seed_flagship_rollouts.json`](results/stage11a_3seed_flagship_rollouts.json) |
| **Matched `82M` `FoX` / `EMA-FoX` / `CoPE` Head-to-Head (`3s` Tables 1, 3, & `384` `15 fps` rollouts)** | `FoX`: `59/96` `T=0.85` frz, `MidRe 3.029`, `W_prot=0` 3s-mean `KL 4.20±1.85 / 8.99±3.13`; `EMA-FoX`: `11/32` near, evict `KL 0.09–0.10`; `CoPE`: `Pause64 Δ +0.282`, 3s `AppMMD² 5.48`, `1.83×` VRAM, non-evictable | **Jac 2-tier:** beats `FoX` `3/3` seeds (`MidRe`, `Pause64 Δ`, `1,898×–13,192×`↓ evict KL), beats `CoPE` `3/3` seeds (`Pause64 Δ` `3.5×–5.9×`↓, `Pause64` FVD, 3s `AppMMD² 2.34 vs 5.48`), **`14×–203×`↓** evict KL vs `EMA-FoX` (`CoPE` leads dense `MidRe` & `15 fps` FVD at `1.83×` VRAM / `3.5×` rollout cost) | [`stage10b_fox_cope_3seed.json`](results/stage10b_fox_cope_3seed.json), [`stage11a_3seed_flagship_rollouts.json`](results/stage11a_3seed_flagship_rollouts.json) |
| **Exploratory External `BAIR` `64×64` Anchor (`77M`, `s42`, live `iVideoGPT` `62.13` FVD)** | `1→15 (K=25)`: `FVD_vq 63.1–67.6`; `P64 (T=.85)`: `M-RoPE 291.4 / 18.76 dB`, `FoX 264.6 / 19.21 dB` (`W_prot=0` KL `1.794`), `CoPE 243.7 / 19.39 dB` (`2.16×` tr.), `Sink+W 246.3 / 19.78 dB` | **Jac 2-tier (`76.9M`, `+10.6%` tr.):** `1→15` parity (`64.9–65.0` at `42.2%` KV); `#1 FPS3x`, `#1 P64 Δ` (`9.4×`↓), `906×`↓ evict KL (`0.0020`); **`9.5%` KV (`τ=.05`) leads `BAIR Pause64` (`#1 FVD_vq 220.0`, `#1 PSNR 20.32 dB` [`+0.54` to `+1.56 dB` 95% CIs vs. all 4], `#1 Mot 13.89`, `#1 SSIM .7989`, `#1 LPIPS .1057`)** *(exploratory: 2D VQ-8 `rFVD=329.8` vs. temporal `ctx_vq 61.2` disclosed)* | [`stage11b_bair_anchor_results.json`](results/stage11b_bair_anchor_results.json), [`stage11b_bair_gate0_v2.json`](results/stage11b_bair_gate0_v2.json) |
| **Stage 12A/13B & Stage 14A Complete 3-Seed `2×2×2` Factorial (`Clock × Decay × Bias`, 24 ckpts) & Distant Memory (`81.9M`)** | `DistOnly` (`4,723` pure tok): `M-RoPE 4.270`, `Sink+W 4.586`, `FoX 4.347`, `PatchChg 3.831`; `Swap128`: `M-RoPE +0.655`, `Sink+W -0.032`; both Wall-Clock+Bias cells collapse (`144f 1.90–1.98`, `KL .049–.071`, static stability `21.5%–37.4%`); Event-Clock No-Bias fails eviction (`KL .093–.098`) | **Yates contrasts isolate `Clock×Bias`** (`144f: -.378±.075` vs. `Decay: +.018±.130`): **decay-free `(1,0,1)` (`λ=0`) reaches `DistOnly 3.628/3.633`, `Swap128 +1.714/+1.711`, `KL .00033`, `α_p95 .0134`, NatP FVD `71.1/73.1`**; full `(1,1,1)` holds `DistOnly 3.685/3.695`, `98.6%–99.7%` `Swap128` at `10.3%–13.0%` KV, `KL .00037`, and modestly damps sensor jitter (`EPEm 1.48` vs. `1.78 px`) | [`stage14a_2x2x2_factorial.json`](results/stage14a_2x2x2_factorial.json), [`stage12a_memory_and_robustness.json`](results/stage12a_memory_and_robustness.json), [`stage13bc_fullgrid_swap_factorial.json`](results/stage13bc_fullgrid_swap_factorial.json) |
| **Stage 14B `RAFT-Small` Optical-Flow Motion Accuracy & Approximate Perceptual/VQ Frame-Dedup Frontier (`3s`, `81.9M`)** | All 8 dedup configs (`Exact`, `PerceptL1`, `PerceptDINO`, `VQFrac`) clear Exact `Pause64` (`0/96`), **but** at any single threshold leave active `144f DistOnly 4.226–4.285` (flat across `12.5%–50.7%` KV), miss jitter when loose, or hurt NatP PSNR/FVD when aggressive (`VQFrac .45`: `95.0` FVD, `17.14 dB`); `PatchChg` hurts NatP PSNR (`16.70`) & `EPEm` (`1.385`) | **Jac Evict (`τ=.005`, `6.4%–13.0%` KV):** ExactP64 RAFT `acc60` **`+10.34pp` `[+6.58,+13.95]`** (`27.6%` vs `17.2%`; candidly PSNR `-0.056/-0.087 dB`, realized `dir_cos` CI overlaps `0`); JitP64 `acc60` **`+4.00pp` `[+1.77,+6.14]`**; NatP **`R(2+1)D 76.9 / I3D 705`**, **`PSNR +0.105 dB` `[+0.011,+0.209]`**, **`cumDispErr -0.170 px` `[-0.346,-0.020]`**, and **`DistOnly 3.695`** (`-0.53` to `-0.60` nats better than frame dedup at equal KV) | [`stage14b_dedup_and_flow.json`](results/stage14b_dedup_and_flow.json) |
| **Stage 15 (`v2.0`) Compressed-`t_pos` Dedup Closure & 2-Ch `(7,12,12)` Confirmation (`3s`, `81.9M`)** | Active `144f` compressed-`t_pos` archive dedup stays at `DistOnly 4.277–4.306`; exact full-stream frame dropping (`<1e-5` vs. physical removal) explodes `144f` Ov `1.175 → 1.471` (`L1 .040`) / `1.736` (`VQFrac .45`) while `DistOnly` stays `3.929–4.128` | **`event_evict_2ch_2tier_w4` (`λ=0`, 2-ch bias, `+1` T-plane, `81.91M` `+0.0001%` vs. M-RoPE):** tightest **`W_prot=0` KL `0.00029` (`τ=.005`) / `0.00480` (`τ=.05`)**, `α_p50/p95 .0018/.0149`, **`99.96%` (`τ=.005`) / `99.3%` (`τ=.05`) Swap128 ret.**, JitP64 FVD `95.8/791` (`98.2/803` ev, beating dense CoPE; behind `(1,0,1)` `92.5/92.3`), NatP `17.77 dB / I3D 687`, Stat **`97.6%` dense / `97.9%` ev** *(trails 4-ch `(1,0,1)` on `DistOnly` `3.702` vs. `3.628` & `Swap128` `+1.40` vs. `+1.71`, diagnosed in Stage 16A)* | [`stage15a_dedup_compressed_3seed.json`](results/stage15a_dedup_compressed_3seed.json), [`stage15b_event_evict_2ch_3seed.json`](results/stage15b_event_evict_2ch_3seed.json) |
| **Stage 17 / 17B / 17C Fresh Held-Out Command-Only `v2.1` (`H17-1..5 PASS`, `3s`, `81.9M`, locked `τ=.005`), `0`-Break Guarded Training & Subprocess-Isolated `B=1` Sweep** | Fresh disjoint `perm[64:]` (`0` overlap w/ train or Val-64): `M-RoPE (2-tier)` `DistOnly 4.490`, `RegionSwap64 +.541` (`3.6%` T1), `SceneRet 1.939`, `FreshNatP 96.9` R2 / `32.5%` `acc60`, `P64 63/96` frz; `Sink+W` `DistOnly 4.658`, `RegionSwap -.009`; `PatchChg` `DistOnly 3.937`, `KL .1605`; `81.9M` `B=32` `353.4 ms/f`, `13.65 GiB`; guarded PyTorch `2.5.1` train `182.75 ms/step` (`0` breaks) | **Locked command-only `v2.1` (`τ=.005`, `13.8%` KV, `KL .00030`, `0` NaN skips):** `DistOnly 3.753` (`-0.722 [-.762,-.684]` boot vs. M-RoPE; `-0.136 [-.188,-.086]` vs. PatchChg), **`RegionSwap64 +1.587` (`99.99%` ret., `29.2%` T1)**, **`SceneRet 1.525` (`KL .00018`, `-0.414 [-.441,-.389]`)**, **`FreshNatP 77.4` R2 / `37.5%` `acc60` (`+5.01pp`)**, **`0/96` EP64 frz**, `97.4%` static agr.; **Stage 17B `0`-break guarded PyTorch `2.5.1` train:** `0` `torch._dynamo.explain` breaks across all 5 arms (`+7.29%` `v2.1` `196.07 ms/step`, `+7.29%–+7.79%` across all 4 event-clock arms, `0.17%` drift); **exact trained `81.9M` `v2.1` `s42` CG (zero grafting, `100%` parity, `0` clamps):** **`1.20×/1.47×/1.82×`** decode speedup (`B=8/16/32`), **`2.51×`** VRAM cut (`5.43 GiB`); **Stage 17C subprocess-isolated `B=1` sweep (`16.4k–131.1k` tok, `191.3 MiB` baseline, `0` clamps):** **`1.27×` (`16.4k`), `1.47×` (`32.8k`), `1.75×` (`65.5k`: `388.1` vs. `677.7 MiB`; `1.74×` at `gf=16`), and `2.24×` (`131.1k`: `488.3` vs. `1,094.8 MiB`)** lower peak VRAM (`0.77×–0.86×` lat.) | [`PREREG_STAGE17_TMLR_FRESH_TEST.md`](PREREG_STAGE17_TMLR_FRESH_TEST.md), [`stage17_tmlr_fresh_test.json`](results/stage17_tmlr_fresh_test.json), [`stage17b_systems_hygiene_h100.json`](results/stage17b_systems_hygiene_h100.json), [`stage17c_b1_subprocess_h100.json`](results/stage17c_b1_subprocess_h100.json) |
| **Stage 16 (`v2.1.3`) 2-Ch + 2 NoPE Causal Closure (`H16-A1/A2 PASS`, `3s`, `81.9M`) & Same-Container `16B-v3` Systems** | `v2.0` `(7,12,12)`: `DistOnly 3.702`, `Swap128 +1.402`, `1/96` EP64 frz, `α_p95 .0149`; matched-12w same-container `M-RoPE (2-tier)`: `121.62 ms/step` (`404.2k tok/s`) | **`event_evict_2ch_nope_2tier_w4` (`(6,12,12)+2NoPE`, `λ=0`, `81.91M`):** clears **BOTH** `H16-A1` & `H16-A2` mean gates (co-equal overall with 4-ch `(1,0,1)`) — **`DistOnly 3.658±.114`**, **`Swap128 +1.588/+1.579` (`99.4%` ret., `#1` `98.2%` dir. sens., `3/3` dense / `2/3` evicted vs. `v2.0`)**, **`0/96` EP64 frz (`#1` R2 `100.5`)**, **tightest-ever `α_p50/p95 .0017/.0115` (`KL .00032`)**, NatP `74.5/76.8`, JitP64 `EPE_m 1.48 / magR 0.34`; controlled 12w overhead **`+8.49%` (`(1,0,1)`) / `+8.56%` (`v2.1`) / `+9.30%` (`(1,1,1)`) / `+9.72%` (`v2.0`)** (`0` logged `torch._dynamo.explain` graph breaks on all 4 event-clock arms; `λ=0` vs. `λ>0` within `0.75%`); **same-container weight-grafted `197M` `v2.1` (`-2` sentinel) vs. trained `M-RoPE` CG = `100.0%` top-1 parity (`0` clamps), `116.3 / 170.1 / 207.5 / 289.0 ms/f` (`1.68× / 2.25× / 2.89×` mean, `4.16×` / `-26.82 GiB` VRAM at `B=32`)** | [`PREREG_STAGE16_V21_NOPE_AND_SYSTEMS.md`](PREREG_STAGE16_V21_NOPE_AND_SYSTEMS.md), [`stage16a_event_evict_2ch_nope_3seed.json`](results/stage16a_event_evict_2ch_nope_3seed.json), [`stage16b_v3_same_container_h100.json`](results/stage16b_v3_same_container_h100.json) |
| **Stage 14C Strictly Command-Conditioned DROID (`actions_f16.pt` ONLY, Zero Realized States, `3s`, `81.9M`)** | `M-RoPE (2-tier)` (`Δ_cmd +.132`): `DistOnly 4.468` (`Sink+W 4.676`), `Swap128 +.580`, `P64 Δ_ov +.353`, ExactP64 `67/96` frz (`136.5` FVD), NatP `94.0` R2 / `923` I3D / `cos +.233` / `acc60 33.1%` | **Jac 2-tier (`Δ_cmd +.144`, `3/3` seeds):** `DistOnly 3.771 / 3.776` (`13.5%` KV, `KL .00031`), `Swap128 +1.304/+1.299` (`99.6%` ret.), `P64 Δ_ov +.019` (`19.1×`↓), ExactP64 `0/96` frz (`acc60 +8.67pp`, `cumE -0.203 px`, candidly PSNR `-0.118 dB`), **NatP (`10.3%–12.3%` KV): `R2 80.0/82.1`, `I3D 773/805`, `PSNR +0.097 dB [+0.019,+0.188]`, `dir_cos +0.037 [+0.013,+0.060]`, `acc60 +6.5–6.7pp`, `cumE -0.14 to -0.21 px`** | [`stage14c_cmd_action.json`](results/stage14c_cmd_action.json) |
| **Stage 13A Exact-Parity, Zero-Clamp Streaming `197M d_head=128` H100 (`65.5k` tok, `0` clamps, `99.2%–100%` top-1 parity)** | Exact valid-prefix `flash_attn_with_kvcache` (`2.88–3.08 TB/s`, `24.7×` faster than masked SDPA): `115.7` (`B=1`), `286.5` (`B=8`), `470.7` (`B=16`, `17.54 GiB` decPk), `836.5` (`B=32`, `33.97 GiB`) at `gf=16` (`473.3` at `B=16, gf=64`) | Static CG (`B=16`): **`2.15×`**; **Stage 13A Exact-Parity Flash-CG (`τ=.05`, `0` clamps, live `2.5–3.3 ms/f` compaction):** **`1.69×` (`B=8`), `2.29×` (`B=16`, `3.75×` decPk `4.68 GiB`), `2.91×` (`B=32`, `3.86×` decPk `8.80 GiB`, `-25.17 GiB` HBM3)** at `gf=16`; **`gf=64` (`4,096` tok): `1.39×` (`B=8`) & `1.59×` (`B=16`) E2E incl. prefill** *(candid `B=1`: `1.00×` dec / `6.32×` KV vs 2T; un-graphed dyn compile `0.76×`)* | [`stage13a_exact_parity_streaming_197m.json`](results/stage13a_exact_parity_streaming_197m.json), [`stage9d2_197m_closure.json`](results/stage9d2_197m_closure.json) |
| **Native `256×256` (`24.6k` tok) Loss-Gated `ε`-Annealing Rescue (`s42`, uncond)** | Dense `2tier` / `w2`: `96f` `1.636/1.689`, `16.88/13.94 dB`; Stage 9B fixed-`1k` `Jac`: `2.590`, `KL .181`, `16.88 dB` (FAIL) | **Stage 12C Loss-Gated `Jac` (`step 1,800` trigger):** `ID 1.989`, **new `#1 96f` `1.413`**, **new `#1` rollout `21.40 dB` dense / `21.30 dB` at `11.9%` KV (`AppMMD² 4.10–4.40`, beating `Helical 20.90 dB`)**, **new `#1 Pause64` `77.5–77.9`, `0/24` ex/nr**, KL cut `4.7×` to `0.039–0.041` (`G12C-1: PARTIAL` vs `≤ 0.02`) | [`stage9b_highres_256px.json`](results/stage9b_highres_256px.json), [`stage12c_256px_loss_gated.json`](results/stage12c_256px_loss_gated.json) |

---

## Installation & Quickstart

```bash
pip install -e ".[dev]"
```

### Video World Model with Zero-Mask Physical KV Eviction

```python
import torch
from helical_mrope import VideoWorldModel

model = VideoWorldModel(
    arm="event_evict_2ch_nope_2tier_w4",  # v2.1 decay-free 2-ch bias + 2 NoPE (or "jacobian_helical_2tier_w4" for 4-ch)
    vocab_size=8192,
    d_model=512,
    n_layers=8,
    n_heads=8,
    n_kv_heads=4,
    d_ff=1568,  # 16-aligned for H100 WGMMA
    grid_hw=(8, 8),
    action_dim=16,  # optional causal proprioceptive conditioning
).eval()

tokens = torch.randint(0, 8192, (1, 4 * 64))
actions = torch.zeros(1, 4, 16)
with torch.no_grad():
    logits, _ = model(tokens, n_frames=4, action_cond=actions)  # (1, 256, 8192)
```

Run the standalone quickstart verifying zero future-patch leak and exact physical KV compaction parity:

```bash
python examples/video_world_model_quickstart.py
```

---

## Public Checkpoints & Verification

All **52** trained artifacts—`81.9M` DROID (complete 3-seed `2×2×2` `Clock × Decay × Bias` factorial = 24 checkpoints + 3-seed `FoX`/`CoPE` + `EMA-FoX` + `Helical (1-tier)` + 6 Stage 14C strictly command-conditioned DROID checkpoints), `197M` DROID, Stage 12C loss-gated `256×256` `Jacobian`, compact DROID flagship `n=128` / `Pause64` validation splits, all four `77M` BAIR `64×64` checkpoints, the frozen BAIR-train VQ-8 tokenizer (`bair64_vq8x8_v2048.pt`), tokenized official BAIR `256`-clip test splits, and SHA256 `manifest.json`—are publicly released at [`https://huggingface.co/metanoetes/helical-mrope`](https://huggingface.co/metanoetes/helical-mrope). Verify any DROID or BAIR checkpoint end-to-end (SHA256 + `0.000000` future-patch leak + physical KV parity):

```bash
python scripts/verify_hf_checkpoint.py --ckpt checkpoints/droid_82m_act/jacobian_helical_2tier_w4_s3000_seed42.pt
python scripts/verify_hf_checkpoint.py --ckpt checkpoints/droid_82m_act/jacobian_nodecay_2tier_w4_s3000_seed42.pt
python scripts/verify_hf_checkpoint.py --ckpt checkpoints/droid_82m_cmd_act/jacobian_helical_2tier_w4_s3000_seed42.pt
python scripts/verify_hf_checkpoint.py --ckpt checkpoints/bair_77m_act/jacobian_helical_2tier_w4_s4000_seed42.pt
```

Run the full automated unit, causality, factorial, optical-flow, dedup, 2-channel key-bias, Stage 17 fresh-split/PyTorch-guard, and physical KV-cache parity suite (`185 passed` with `transformers` installed; `184 passed, 1 skipped` without optional `transformers` Qwen3-VL diagnostic test):

```bash
pytest -q
```

---

## Repository Map

- [`helical_mrope/`](helical_mrope/) — Core PyTorch package (`mrope_gqa.py` attention, 4-ch Dekker & 2-ch `key_bias_2ch + 2 NoPE`, `video_wm.py` world models including all 8 cells of the `2×2×2` factorial + `v2.0`/`v2.1`, `FoX`/`EMA-FoX`/`CoPE`, `strict_distant_only_reexp_mask`, `audit_removed_attention_mass`, & physical KV cache, `eval_metrics.py` compressed-`t_pos` dedup + RAFT optical flow + Yates contrasts, `bair_vq.py`, `layers.py` / `models.py` / `tasks.py`).
- [`tests/`](tests/) — `185` automated tests (`184 passed, 1 skipped` without optional `transformers`) covering raster causality (`0.000000` leak), Dekker & 2-channel key-bias precision (`tests/test_v2_key_bias_2ch.py`), `eps` annealing, action conditioning, WGMMA alignment, Stages 10–17 factorial/dedup/RAFT/fresh-split/PyTorch-guard/KV parity (`1.14×10⁻⁵` `fp32`).
- [`examples/`](examples/) — Runnable [`video_world_model_quickstart.py`](examples/video_world_model_quickstart.py) and [`qwen_vl_retrofit.py`](examples/qwen_vl_retrofit.py) (diagnostic post-hoc VLM helper; see [`CLOSURE_M0_VLM_PAUSE.md`](CLOSURE_M0_VLM_PAUSE.md)).
- [`scripts/`](scripts/) — [`verify_hf_checkpoint.py`](scripts/verify_hf_checkpoint.py) standalone SHA256 + causality + physical KV parity verifier against Hugging Face Hub (`52` published Stages 1–14 artifacts; `6` Stage 15B/16A + `3` Stage 17 checkpoints archived on Modal).
- [`STAGE15_16_GATE_SCORECARD.md`](STAGE15_16_GATE_SCORECARD.md) & [`FINAL_PAPER_SUMMARY.md`](FINAL_PAPER_SUMMARY.md) — Formal post-run `H15/H16` gate scorecard & budget reconciliation (`$6.81` vs. `$6.00` initial Stage 16 cap) plus complete Stages M0–14 dossier.
- [`PAPER.md`](PAPER.md) & [`paper/`](paper/) — Canonical 17-page LaTeX preprint (`main.tex`, `main.bbl`, `references.bib`, `generate_figures.py`, `generate_v21_figures.py`, compiled `helical_mrope.pdf`, and arXiv bundle `arxiv_submission.tar.gz`) plus archival Stages M0–14 Markdown dossier (`PAPER.md`).
- [`results/`](results/) — Raw JSON evaluation outputs (`stage11–17` included, including `stage16b_v3_same_container_h100.json`, `stage17_tmlr_fresh_test.json`, `stage17b_systems_hygiene_h100.json`, and `stage17c_b1_subprocess_h100.json`) and qualitative rollout grids.
- `modal_stage*.py` & `PREREG_*.md` — Reproducible Modal H100 experiment scripts and locked pre-registration documents across Stages M0–17.

## License

MIT License — see [`LICENSE`](LICENSE).
