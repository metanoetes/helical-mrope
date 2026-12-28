# Pre-Registration: Stage 11 — 3-Seed Flagship Rollout Closure, Public Checkpoint Release, & External BAIR Robot Pushing `64×64` Anchor

- **Date:** 2026-12-28 (locked before running any Stage 11 Modal GPU jobs)
- **Repository:** `metanoetes/helical-mrope` (post-`87fd5bf`)
- **Trigger:** External adversarial review (`EVAL_DEEPSEEK_2026-12-28.md`, `6.5/10` Weak Accept) identified three remaining blockers preventing a decisive main-track `7.5+` score:
  1. Flagship `81.9M` closed-loop rollouts (`5 fps 3.2s Pause64` & `n=128` `15 fps` Pareto) were single-seed (`s42`) despite trained `s101`/`s202` checkpoints already existing on Modal volumes.
  2. No trained checkpoints were publicly released for independent verification.
  3. All quantitative results used internal `aMUSEd`-tokenized splits and `R(2+1)D-18`/`R3D-18` FVD without an externally comparable published video-prediction benchmark anchor using standard Kinetics-400 I3D (`i3d_torchscript.pt`) FVD.

---

## 1. Budget Caps & Hard Stop Rules

| Sub-Stage | Scope | Est. H100 Cost | Hard Cap |
|---|---|---:|---:|
| **Stage 11A (Tier 2a)** | Eval-only 3-seed (`{42, 101, 202}`) flagship rollouts on already-trained `/vol/droid_wm_82m_act_v2` checkpoints (`M-RoPE 2-tier` dense + `Sink+W`, `FoX`, `CoPE`, `Jacobian` dense + `τ=0.05` + `τ=0.005`), adding official `i3d_torchscript.pt` FVD + `T=0.50` Pause64 for all 4 arms + per-episode arrays | `$2.20` | `$3.50` |
| **Stage 11B Gate 0 (Tier 3a)** | Download official UC Berkeley BAIR Robot Pushing (`bair_robot_pushing_dataset_v0.tar`), tokenize `43,264` train + `256` official test clips (`image_main` `64×64` → `128×128`, `amused-256` `8×8=64` tok/f, 4-d `action`), verify action lag alignment & VQ reconstruction ceiling (`I3D FVD`, `PSNR`), and calibrate `i3d_torchscript.pt` FVD against live pretrained `thuml/ivideogpt-bair-64-act-cond` | `$0.70` | `$1.50` |
| **Stage 11B Train + Eval (Tier 3b)** | Train 4 matched `81.9M` (`action_dim=4`, `F_train=16`, `T=1,024`, `BS=64`, `4,000` steps = `262.1M` tok/arm, `lr=4e-4`, canonical 20% `ε`-anneal `800` steps) arms on BAIR `64×64` (`M-RoPE 2-tier`, `FoX 2-tier`, `CoPE 2-tier`, `Jacobian 2-tier`, `max_inputs=1` fresh containers) + official `256`-clip `1→15` I3D FVD (`K=1` & `K=100` best-of-100 PSNR/SSIM/VGG-LPIPS) + BAIR OOD (`30f`, `3×` repeat, `Pause64` `T=0.85` & `T=0.50`, physical KV eviction) | `$7.50` | `$12.00` |
| **Stage 11C (Tier 2b)** | Export trained `81.9M` DROID (3 seeds × 4 core arms), `197M` DROID (4 arms), and `81.9M` BAIR (4 arms) checkpoints + SHA256 manifest to `https://huggingface.co/metanoetes/helical-mrope` + standalone `scripts/verify_hf_checkpoint.py` | `$0.00` (CPU) | `$0.10` |
| **Total Stage 11** | Full Tier 2 + Tier 3 closure | **`~$10.40`** | **`$17.10`** |

---

## 2. Locked Experimental Protocols

### Stage 11A — 3-Seed Flagship Rollout Closure (`modal_stage11a_3seed_flagship.py`)
- **Checkpoints (already trained, zero retraining):** `/vol/droid_wm_82m_act_v2/{arm}_82m_act_s3000_seed{42,101,202}.pt` for `arm ∈ {standard_mrope_2tier_w4, fox_dekker_2tier_w4, cope_frame_2tier_w4, jacobian_helical_2tier_w4}`.
- **Specs evaluated per seed (7 specs × 3 seeds = 21 eval bundles):**
  1. `standard_mrope_2tier_w4` (dense)
  2. `standard_mrope_2tier_w4_sink2_w22` (`Sink(2)+W(22)`)
  3. `fox_dekker_2tier_w4` (dense)
  4. `cope_frame_2tier_w4` (dense, `chunk_bs=8` to avoid VRAM blowup)
  5. `jacobian_helical_2tier_w4` (dense)
  6. `jacobian_2tier_evict_tau005` (`τ=0.05, W_prot=0`)
  7. `jacobian_2tier_evict_tau0005` (`τ=0.005, W_prot=0`)
- **Splits (bit-identical to `stage9d1` `rng=2026`):**
  - `n=128, K=1` `15 fps` (`pf=112, gf=16, T=0.85, p=0.90, base_seed=8000`): logs `R(2+1)D-18` FVD/KVD, `R3D-18` FVD/KVD, **official `i3d_torchscript.pt` FVD**, `DINOv2 AppMMD²×10³`, `PSNR`, `Mot-PSNR`, `SSIM11`, `Alex-LPIPS`, exact (`≥99.9%`) & near (`≥95%`) freeze counts, and per-episode arrays (`psnr_ep`, `ssim11_ep`, `lpips_ep`).
  - `n=32` `5 fps 3.2s Zero-Action Pause64` (`pf=76, gf=16, base_seed=8300`) at **both `T=0.85` and `T=0.50`**: logs `R(2+1)D-18` FVD/KVD, **official `i3d_torchscript.pt` FVD**, `PSNR`, `Mot-PSNR`, `SSIM11`, `Alex-LPIPS`, exact & near freeze counts, and per-episode binary freeze arrays (`exact_freeze_ep`, `near_freeze_ep`) for pooled `n=96` (3 seeds × 32 clips) and 32-clip cluster bootstrap reporting.
- **Pre-Registered Stage 11A PASS/FAIL Gates:**
  - **G11A-1 (`T=0.85 Pause64` 3-Seed Consistency):** `Jacobian (2-tier)` (both dense and `τ=0.05` evicted) achieves strictly fewer exact freezes and lower `R(2+1)D-18` & `I3D` FVD than `M-RoPE (2-tier)`, `Sink(2)+W(22)`, and `FoX (2-tier)` on **`3/3` seeds** (pooled exact freezes `≤ 3/96` for `Jacobian` vs. `≥ 25/96` for `M-RoPE`/`Sink+W`/`FoX`).
  - **G11A-2 (`T=0.50 Pause64` Honest Temperature Boundary):** Disclose 3-seed `T=0.50` exact/near freeze counts for all 7 specs; `Jacobian (2-tier)` cuts exact freezes vs. `M-RoPE (2-tier)` and `Sink(2)+W(22)` on `3/3` seeds (even if heavy freezing persists across all arms at `T=0.50`).
  - **G11A-3 (`n=128` `AppMMD²` 3-Seed Pareto):** `Jacobian (2-tier)` (dense or `τ=0.005`/`0.05` evicted) beats `M-RoPE (2-tier)`, `Sink(2)+W(22)`, `FoX (2-tier)`, and `CoPE (2-tier)` on `DINOv2 AppMMD²` on **`3/3` seeds**.

### Stage 11B — External Benchmark Anchor: BAIR Robot Pushing `64×64` (`modal_stage11b_bair_anchor.py`)
- **Dataset:** Official UC Berkeley `bair_robot_pushing_dataset_v0.tar` (`softmotion30_44k/train/*.tfrecords` = `43,264` trajectories × `30f` = `1.298M` frames; `softmotion30_44k/test/*.tfrecords` = `256` official test trajectories × `30f`), using canonical `image_main` (`64×64` RGB) and `4-d` `action` ONLY (matching `iVideoGPT` & `MaskViT` exactly; no privileged `endeffector_pos`).
- **Action Alignment (Gate 0 check):** In BAIR, `raw_action[t]` transitions frame `t → t+1`, so `action_cond[:, 0] = 0` and `action_cond[:, f] = (raw_action[:, f-1] - μ) / σ` for `f ≥ 1` (exact `-1`-token causal shift in `VideoWorldModel`, verified `0.000000` future leak). Gate 0 must confirm `r(‖raw_action[t]‖, L1(x_{t+1}, x_t)) > 0.15` and `VQ-VAE recon PSNR ≥ 25.0 dB` (`I3D FVD(VQ-recon, GT)` logged explicitly).
- **External Evaluator Calibration (Gate 0):** Run `i3d_torchscript.pt` (`flateon/FVD-I3D-torchscript`, `rescale=True, resize=True, return_features=True` on `[0, 255]` RGB matching `thuml/iVideoGPT/ivideogpt/utils/video_metric.py` verbatim) on live pretrained `thuml/ivideogpt-bair-64-act-cond` (`256` official test clips, `1→15`) to confirm our evaluator reproduces the published `iVideoGPT` FVD regime (`~60.8` at `K=100`; we log `K=1` and `K=10`/`K=100` honestly).
- **Model Architecture & Training (4 Matched `81.9M` Arms, Seed 42, `max_inputs=1`):**
  - Arms: `standard_mrope_2tier_w4`, `fox_dekker_2tier_w4`, `cope_frame_2tier_w4`, `jacobian_helical_2tier_w4` (`12L, d=768, H_q=12, H_kv=4, d_head=64`, WGMMA `d_ff=2048/2016`, `action_dim=4`, `grid_hw=(8,8)`).
  - Training: `F_train = 16` (`T = 1,024` tok/clip, random 16-frame window from each 30-frame train trajectory), `BS = 64` (`65,536` tok/step), `4,000` steps (`262.1M` tok/arm), AdamW `lr_max = 4e-4`, `10%` warmup (`400` steps), cosine decay to `4e-5`, canonical `20%` log-linear `ε`-anneal (`50 → 1e-4` over `800` steps).
- **Evaluations on Official `256` BAIR Test Trajectories:**
  1. **Standard External BAIR Benchmark (`pf=1, gf=15`, frames `0..15`, `64×64`):**
     - `K=1` unbiased (`256` rollouts) AND **`K=100` standard BAIR protocol** (`25,600` rollouts for `i3d_torchscript.pt` FVD + best-of-100 `PSNR`, `SSIM11`, `VGG-LPIPS`, `Alex-LPIPS`, `T=0.85, p=0.90` and `T=1.0, top_k=100` check on `s42` — locked primary: `T=0.85, p=0.90` matching the rest of the paper, plus `T=1.0, top_k=100` sensitivity check at `K=10`!). Reported side-by-side with published `VideoGPT (103.3)`, `FitVid (93.6)`, `MaskViT (93.7 / 70.5)`, `MAGVIT (62.0)`, and `iVideoGPT (75.0 / 60.8)`.
  2. **BAIR Zero-Shot OOD Stress Suite:**
     - Teacher-forced (`256` test clips): `ID 16f` (`act_dCh` zero-action sensitivity), `30f` (`~2×` horizon, frames `16..29`), `3×` repeat rate-shift (`48f`), `Pause64` (`8f` real + `64f` exact zero-action pause + `15f` real resumption, `f72` resume shock & `Δ_all`), and `W_prot=0` eviction (`evict_pct`, `KL`, `τ ∈ {0.05, 0.005}`) vs. `Sink(2)+W(14)`.
     - Closed-loop **`BAIR 30f` (`pf=15, gf=15`, `n=64` clips, `T=0.85`):** zero-shot `2×` rollout `I3D FVD`, `PSNR`, `Mot-PSNR`, `SSIM11`, `VGG-LPIPS`, live KV %.
     - Closed-loop **`BAIR Pause64` (`pf=72` [`8f` + `64f` zero-action pause], `gf=15`, `n=64` clips, BOTH `T=0.85` AND `T=0.50`):** `I3D FVD`, `PSNR`, `Mot-PSNR`, exact (`≥99.9%`) & near (`≥95%`) freeze counts, live KV %.
- **Pre-Registered Stage 11B PASS/FAIL Gates:**
  - **G11B-1 (External BAIR Parity / Competitiveness):** On standard `1→15` BAIR (`K=100`, `256` official test clips), `Jacobian (2-tier)` achieves `I3D FVD` within `≤ +5.0` of matched `M-RoPE (2-tier)` (no ID regression) and competitive with published discrete world-model baselines (explicitly reporting raw FVD honestly whether `≤ 80`, `80–105`, or `> 105` alongside the frozen `amused-256` VQ ceiling!).
  - **G11B-2 (BAIR OOD `Pause64` & Eviction):** On BAIR `Pause64`, `Jacobian (2-tier)` achieves `≥ 3×` lower teacher-forced `Δ_all` than `M-RoPE (2-tier)` and `FoX (2-tier)`, strictly fewer `T=0.85` closed-loop exact freezes and lower `I3D FVD` than `M-RoPE (2-tier)`, `Sink(2)+W(14)`, and `FoX (2-tier)`, AND physically evicts `≥ 70%` KV on `30f`/`Pause64` at `W_prot=0` `KL ≤ 0.02`.

---

## 3. Honesty & Statistical Reporting Rules (Locked)
- No parametric `df=2` $t$-test $p$-values anywhere; report 3-seed `mean ± SD`, seed ranges `[min, max]`, per-seed win counts, paired clip-level bootstrap 95% CIs (`10,000` resamples), and Fisher exact tests for binary freeze counts (`n=32`, `n=64`, or pooled `n=96`).
- All PASS/FAIL gates (including any FAIL!) will be reported verbatim in the paper and summary tables.
