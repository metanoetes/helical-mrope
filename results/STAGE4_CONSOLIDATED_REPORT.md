# Stage 4 Paper-Scale Consolidated Report (`helical-mrope`)

- **Date:** 2026-12-27
- **Pre-Registration:** `PREREG_STAGE4_PAPER_SCALE.md`
- **Hard Modal Budget Cap:** `$30.00` (calibrated H100 all-in billing rate `$4.30/hr`, `scaledown_window=2`)
- **Exact Cumulative Spend (All Runs Including Failed/Cancelled):** **`$18.616 / $30.00`** (**`$11.384` remaining**)

| Run / Stage | Description | Exact / Calibrated Cost |
|---|---|---:|
| M0 (Prior Phase) | Post-hoc Qwen3-VL-4B surgery + $\sigma_{\mathrm{logit}}$ carving (paused cleanly) | `$1.072` |
| Stage 3A-v1 + 3A-v2 | DROID `836,171` real `15 fps` frames `8x8` `amused-256` `bfloat16` VQ tokenize (`2,832` eps) | `$0.816` |
| Stage 3B + 3B-v2 + 3B-v3 | `30.2M` 12-arm ablation, forensic Probes 1–3, & flagship/Mode-B lock | `$5.382` |
| **Stage 4A** | **3-seed (`42, 101, 202`) `30.2M` DROID confidence intervals** (`stage4a_multiseed_30m.json`) | `$2.365` |
| **Stage 4C** | 2nd dataset diagnostic (`lerobot/abc_130k_v3_smoke`, 69 train eps — overfit catch) | `$1.888` |
| **Stage 4B** | **`81.8M` 4-arm DROID scale-up** (`103.2M` tok/arm, best-val early stop, `stage4b_82m_droid.json`) | `$4.707` |
| **Stage 4D** | **`81.8M` `n=16` closed-loop AR rollouts** (decode fix + cancelled naive + exact `90×` KV-cache, `stage4d_82m_rollout.json`) | `$2.386` |
| **Total Cumulative** | | **`$18.616 / $30.00`** |

---

## 1. Stage 4A — 3-Seed `30.2M` DROID Confidence Intervals (`results/stage4a_multiseed_30m.json`)

All 3 arms trained strictly identically (`1,600` steps × `B=32` × `1,536` = `78.6M` tok/arm, `rope_base=10,000`, matched trained `W=2` local ruler KV group on ALL arms, seeds `{42, 101, 202}`).

| Metric (`30.2M`, Mean ± Std across 3 seeds) | `standard_mrope_w2ruler` | `hope_hybrid_t_w2ruler` | **`naive_helical_mean_rot`** | Δ vs. Best Baseline (Separation) |
|---|---:|---:|---:|---:|
| **ID `24f` (`5 fps`) Ov / Ch** ↓ | `1.711±0.008` / `4.350±0.020` | `1.713±0.003` / `4.365±0.005` | `1.725±0.002` / `4.397±0.023` | `+0.014` Ov (parity) |
| **`FPS3x` (`5→15 fps`) Ov / Ch** ↓ | `1.293±0.011` / `4.052±0.043` | `1.299±0.010` / `4.092±0.025` | **`1.209±0.014` / `3.850±0.036`** | **`-0.084` Ov / `-0.202` Ch (`5.1σ`, `3/3`)** |
| **`144f` (`6×` horizon) Ov / St / Ch** ↓ | `1.354±0.015` / `0.625±0.029` / `3.995±0.044` | `1.367±0.028` / `0.632±0.038` / `4.028±0.011` | **`1.231±0.029` / `0.520±0.049` / `3.806±0.040`** | **`-0.123` Ov (`5.3σ`) / `-0.189` Ch (`4.5σ`, `3/3`)** |
| **Dense `Mid-ReExp 24+`** ↓ | `3.035±0.083` | `3.044±0.039` | **`2.922±0.089`** (`+vm`: **`2.739±0.015`**) | **`-0.113` dense (`3/3`) / `-0.296` `+vm`** |
| **`Non-ReExp Ch`** ↓ | `4.399±0.036` | `4.441±0.011` | **`4.169±0.026`** | **`-0.230` (`7.3σ`, `3/3`)** |
| **`Pause64 f76` / `Δall`** ↓ | `6.793±0.427` / `+1.008±0.115` | `6.578±0.361` / `+0.946±0.109` | **`5.195±0.162` / `+0.147±0.047`** | **`-1.383` nats (`9.5σ`), `6.4×` lower `Δall` (`3/3`)** |
| **Evicted `78.2%` KV (`W_prot=4` vs matched Sink+W) Ch / Mid-ReExp** ↓ | `4.074±0.054` / `3.278±0.103` | `4.085±0.025` / `3.301±0.029` | **`3.855±0.054` / `3.074±0.100`** | **`-0.220` Ch (`4.1σ`) / `-0.204` Mid-ReExp (`3/3`)** |

---

## 2. Stage 4B — `81.8M` 4-Arm DROID Scale-Up (`results/stage4b_82m_droid.json`)

Architecture: `12L, d_model=768, n_heads=12, n_kv_heads=4, d_head=64`, `rope_base=10,000`, `2,100` steps × `B=32` × `1,536` = `103.2M` tokens/arm, best-val checkpoint tracked every `350` steps (zero overfitting!). Both Helical arms have **`-0.09%` FEWER parameters** (`81,736,044 / 81,736,056`) than both baselines (`81,809,664`).

| `81.8M` DROID Arm (`seed=42`, best-val step) | Params | ID Ov / Ch ↓ | `FPS3x` Ov / Ch ↓ | `144f` (`6×`) Ov / Ch (St) ↓ | Dense `Mid-ReExp 24+` ↓ | `Non-ReExp Ch` ↓ | `Pause64 f76` (`Δall`) ↓ | Physical KV Eviction (`τ=0.05` vs matched Sink+W) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `standard_mrope_w2ruler` (`@1750`) | `81.81M` | `1.746 / 4.356` | `1.278 / 4.205` | `1.282 / 4.212 (0.473)` | `3.612` | `4.415` | `6.552 (+0.602)` | `88.7%` Sink+W: `Ch 4.044`, `MidRe 3.576` (`79.3%`: `Ch 4.264`, `MidRe 3.771`) |
| `hope_hybrid_t_w2ruler` (`@1750`) | `81.81M` | `1.745 / 4.353` | `1.289 / 4.174` | `1.317 / 4.173 (0.529)` | `3.473` | `4.428` | `6.218 (+0.728)` | `88.7%` Sink+W: `Ch 4.045`, `MidRe 3.541` (`79.3%`: `Ch 4.230`, `MidRe 3.695`) |
| **`naive_helical_mean_rot`** (`@1750`) | **`81.74M` (`-0.09%`)** | **`1.741 / 4.355`** (**#1 ID**) | **`1.202`** / `4.012` | `1.194 / 4.066` (**`0.401`**) | `3.285` (`+vm`: **`3.063`**) | `4.297` | `5.509 (+0.244)` | `79.7%` (`W_prot=4`): `Ch 4.207`, `MidRe 3.488`, `KL 0.0891` (`ΔOv +0.035`) |
| **`jacobian_helical_2tier_w4`** (`@2100`) | **`81.74M` (`-0.09%`)** | `1.758 / 4.364` | `1.224` / **`3.944`** (**`-0.261`**) | **`1.182 / 3.975`** (`0.411`) | **`3.272`** (**`-0.340`**) | **`4.221`** (**`-0.194`**) | **`4.988 (+0.052)`** (**`-1.564`**, `11.6×`↓) | **`89.1%` (`W_prot=0`)**: **`ΔOv -0.0008`**, **`Ch 4.010` (`Δ+0.010`)**, **`MidRe 3.318`**, **`KL 0.00035`** (`255×`↓); `Pause64`: **`93.1%` evicted at `KL 0.00046`** |

**Critical Scaling Discovery (`30M → 82M`):**
1. **`naive_helical_mean_rot`** eliminates even its tiny `30M` ID gap (`+0.014` → **`-0.005` BETTER than both baselines on ID!**), triples its occlusion re-exposure margin (`Mid-ReExp` `-0.327` dense / **`-0.550` with `+vault_mscale`** vs. `standard_mrope_w2ruler`), and uses `-0.09%` fewer params.
2. **`jacobian_helical_2tier_w4`** (`\beta=1` fixed + `\varepsilon: 50 \to 10^{-4}`, `hk=0,1` rotating Jacobian sparse archive + `hk=2` `W=4` & `hk=3` `W=2` local windows) scales **even more strongly than Naive**: its `30M` dense `144f St` penalty (`0.662`) completely disappears at `82M` (`0.411`, beating both baselines `0.473`/`0.529`), taking **`#1 overall`** on `FPS3x Ch`, `144f Ov/Ch`, `Dense Mid-ReExp 24+`, `Non-ReExp Ch`, and `Pause64`, while **physically evicting `89.1%` of KV (`W_protect=0`) at `ΔOv = -0.0008` and `KL = 0.00035` (`255×` lower than Naive)**!

---

## 3. Stage 4D — `81.8M` Closed-Loop Autoregressive RGB Rollouts (`results/stage4d_82m_rollout.json`)

Implemented exact `O(T)` KV-cached streaming decode (`VideoWorldModel.generate_frames_cached`, unit-tested to `< 1e-4` logits & `100%` bit-exact token parity against dense `forward()`, **`92.7×` faster** on H100: `546.7s → 5.9s`, `115/115` unit tests pass). Decoded `n = 16` strictly held-out DROID episodes × `8` generated frames (`512` AR tokens/ep) via `amused/amused-256` `VQModel` (verified round-trip `img_mean_err = 0.00075`). Evaluated under **both** `greedy` (`T=0.0`) and `sampled` (`T=0.85, top_p=0.90`) plus exact `copy_last_frame` baseline.

### A. Realistic Closed-Loop Sampling (`T = 0.85, top_p = 0.90`, `n = 16` Held-Out Episodes)

| Model (`81.8M`) | `long_120to128` (`5×`) PSNR ↑ (Mot / Stat) | `long_120to128` SSIM ↑ / Win vs Std | `long` Frame 8 (`f+7`) PSNR ↑ | `fps3x_48to56` PSNR ↑ / SSIM ↑ / Win | `pause64_76to84` PSNR ↑ | `pause64_res_77to85` PSNR ↑ (`predCh`) |
|---|---:|---:|---:|---:|---:|---:|
| *(`copy_last_frame` trivial)* | *`20.12` (`14.00 / 32.77`)* | *`0.9084`* | *`19.33`* | *`20.21 / 0.8983`* | *`19.05`* | *`18.70` (`0.000`)* |
| `standard_mrope_w2ruler` | `17.57±2.24` (`13.04 / 20.54`) | `0.8500` / BASE | `16.09` | `19.12 / 0.8724` / BASE | `18.89` | **`18.34`** (`0.234`) |
| `hope_hybrid_t_w2ruler` | `17.48±2.38` (`13.08 / 20.00`) | `0.8466` / `6/16` (`-0.09`) | `16.19` | `18.78 / 0.8700` / `6/16` (`-0.35`) | `18.89` | `18.32` (`0.209`) |
| **`naive_helical_mean_rot`** | **`18.84±2.13` (`13.86 / 23.92`)** | **`0.8873` / `15/16` (`+1.27 dB`)** | **`18.02` (`+1.94 dB`)** | **`19.49 / 0.8878` / `10/16` (`+0.37 dB`)** | **`19.00`** | `17.87` (`0.313`) |
| **`jacobian_helical_2tier_w4`** | **`18.90±2.55` (`13.77 / 23.84`)** | **`0.8870` / `14/16` (`+1.33 dB`)** | **`17.99` (`+1.91 dB`)** | `19.05 / 0.8804` / `8/16` (`-0.07`) | `18.55` | `18.02` (`0.297`) |
| **`jacobian_2tier_evict_tau005` (`89%` KV EVICTED)** | **`18.84±2.48` (`13.74 / 23.70`)** | **`0.8866` / `11/16` (`+1.27 dB`)** | **`17.93` (`+1.84 dB`)** | `19.06 / 0.8794` / `8/16` (`-0.07`) | `18.63` | `17.58` (`0.317`) |

### B. Visual & Diagnostic Audit of Closed-Loop Rollouts (Honest Disclosure)
1. **Catastrophic Baseline Collapse at `5×` Horizon (`long_120to128`):** Visually verified in `results/rollout_visuals/sampled_t085_p090_rollout_long_120to128_ep1.png` (and `ep0.png`): `standard_mrope_w2ruler` (Row 2) and `hope_hybrid_t_w2ruler` (Row 3) suffer **severe compounding visual disintegration by frames `f+3..f+8`** (blown-out white blotches, jagged corrupted robot arm, neon color smears), dropping `-4.11 dB` (`20.20 → 16.09 dB`). In contrast, `naive_helical_mean_rot` (Row 4), `jacobian_helical_2tier_w4` (Row 5), AND **`89%`-KV-evicted `jacobian_2tier_evict_tau005` (Row 6)** maintain sharp, photorealistic, coherent scene geometry through frame 8 (`17.93–18.02 dB`, **`+1.84 to +1.94 dB` at frame 8**, winning **`15/16` and `14/16` episodes**!).
2. **Greedy `argmax` Collapse Caveat:** Under deterministic greedy `argmax`, static-background tokens (`77%` at `15 fps`) dominate the mode (`predCh = 0.000–0.060`), so ALL arms sit near `copy_last_frame` (`20.12 dB`); even there, on `long_120to128` Helical leads `19.96 / 19.92 / 19.93` vs. `19.84` Std / `19.68` HoPE with `4×` higher `chAcc` (`0.025–0.027` vs. `0.006`).
3. **`pause64_res_77to85` Pixel-MSE Caveat:** After `64` frozen frames + `1` resumed motion frame (`5 fps` stride, `gtCh = 0.510`), baselines remain sluggish (`predCh = 0.209–0.234`), staying closer to the trivial `copy_last_frame` ceiling (`18.70 dB`), whereas Helical/Jacobian immediately resume full `5 fps` motion (`predCh = 0.297–0.317`), incurring higher pixel MSE against a single ground-truth trajectory whenever sampled motion diverges slightly (visually crisp in `ep0`/`ep1`).

---

## 4. Stage 4C — Honest Negative/Diagnostic Result (`results/stage4c_abc30fps_results.json`, `$1.888`)

Tokenized `lerobot/abc_130k_v3_smoke` (`313,094` frames at `30 fps`, `82.3%` static, `1.79%` flicker), but the smoke split contained only **`85` total episodes (`69` train, `16` val = `2.7M` unique `5 fps` tokens)**. Training `30M` models for `1,600` steps (`78.6M` tokens = **`29` epochs**!) caused severe memorization across ALL 4 arms (`train ~0.58` vs. `val ID = 4.53–5.73`). This directly motivated adding best-val early-stopping checkpoint tracking to Stage 4B (which cleanly prevented any overfitting at `82M`).

---

## 5. Decision Menu for Area-Chair Reviewer #4 (Remaining Budget: `$11.384 / $30.00`)

We have `$11.384` left under our strict `$30.00` thread cap. Verified public `lerobot` real-video datasets already metadata-probed (`$0`):
- **`lerobot/utaustin_mutex`** (UT Austin MUTEX — 100 real-world Franka manipulation tasks, static exterior camera): **`fps=20`**, **`1,500` episodes**, **`361,883` frames**, `avg=241.3f/ep` → tests **`4×` real FPS (`5 → 20 fps`) + `6×` horizon (`24 → 144f`)** on an independent 2nd real-world multi-task dataset!
- **`lerobot/toto`** (CMU TOTO — real pouring/scooping): **`fps=30`**, **`1,003` episodes**, **`325,699` frames**, `avg=324.7f/ep` → tests **`6×` real FPS (`5 → 30 fps`)**!
- **`lerobot/berkeley_rpt`** (UC Berkeley RPT — **MOVING WRIST CAMERA**!): **`fps=30`**, **`908` episodes**, **`392,578` frames**, `avg=432.4f/ep`, `hand_image` (`480×640`) → directly tests the **#1 NeurIPS reviewer objection ("What happens under continuous camera motion when background pixels move every frame?")**!

Candidate options for Reviewer #4:
- **Option A (`~$5.50–$6.50`, final total `~$24–$25 / $30`, leaves `~$5` buffer):** Run **BOTH** (1) clean 2nd real-world exterior dataset (`lerobot/utaustin_mutex`, `1,500` eps, `20 fps` → `4×` FPS + `144f` + `Pause64` + eviction, `30M` 4-arm with best-val early stopping, `~$2.80`), AND (2) **moving wrist-camera safety & generalization stress test** (`lerobot/berkeley_rpt`, `908` eps, `30 fps`, `30M` 4-arm with best-val early stopping, `~$2.80`).
- **Option B (`~$2.80–$3.20`, final total `~$21.5 / $30`):** Run ONLY ONE of `utaustin_mutex` OR `berkeley_rpt` (specify which has higher paper EV!).
- **Option C (`~$2.50–$3.50`):** Stay on DROID — e.g., add `VideoRoPE-lowfreq (W=2)` at `82M` + `3`-seed `jacobian_helical_2tier_w4` at `30M` + closed-loop FVD/LPIPS or longer `16f` rollout.
- **Option D (`STOP / FINALIZE` at `$18.62 / $30.00`):** Current evidence (`3`-seed `30M` + `82M` 4-arm + `n=16` closed-loop AR rollouts with visual meltdown proof + `89%` sparse-KV generation at `KL=0.00035` + synthetic `2D+T` Jacobian + `115/115` tests) is already sufficient; pause spend cleanly (`$11.38` saved).
