# Pre-Registration Addendum: Stage 11B v2 (`BAIR 64×64 aux1_image` & BAIR-Trained `f=8` VQ-8 Tokenizer)

**Date:** 2026-12-28  
**Parent Pre-Registration:** [`PREREG_STAGE11_3SEED_FLAGSHIP_AND_BAIR.md`](PREREG_STAGE11_3SEED_FLAGSHIP_AND_BAIR.md) (frozen, unmodified)  
**Status:** LOCKED BEFORE STAGE 11B GATE 0 v2 & TRAINING

## 1. Stage 11A Spend Disclosure
- `modal_stage11a_3seed_flagship.py` completed cleanly across all 3 seeds `{42, 101, 202}` (`results/stage11a_3seed_flagship_rollouts.json`, `$5.550` actual vs. `$3.50` estimate/cap, because `s42` was re-evaluated alongside `s101`/`s202` under the full I3D + `CoPE` + `T=0.50` harness to verify bit-parity with `stage9d1`/`stage10a`).

## 2. Stage 11B Gate 0 v1 Catch (`results/stage11b_bair_gate0.json`, `$3.031`)
Gate 0 v1 halted Stage 11B **before any GPU world-model training spend** after catching two objective defects:
1. **Canonical camera-view mismatch:** Gate 0 v1 parsed `image_main/encoded` (top-down Sawyer arm view) instead of the canonical BAIR Robot Pushing benchmark view `image_aux1/encoded` used across `SVG`, `FitVid`, `VideoGPT`, `MaskViT`, `MAGVIT`, and `iVideoGPT` (`ivideogpt/data/simple_dataloader.py: 'bair_robot_pushing': 'aux1_image'`). Feeding `image_main` to `thuml/ivideogpt-bair-64-act-cond` produced `PSNR = 13.06 dB` and `I3D FVD = 765.8`. A 60s probe (`$0.07`) on official `bair_sample.npz` confirmed `aux1_image` immediately restores `iVideoGPT` (`ctx_vq` recon `23.79 dB / SSIM 0.8767 / VGG-LPIPS 0.0583`, `K=10` rollout `21.92 dB`).
2. **Zero-shot ImageNet `8×8` tokenizer reconstruction ceiling failure:** Frozen `amused-256` at `8×8` scored `PSNR = 18.98 dB < 25.0 dB` (`I3D FVD = 973.3`) on `image_main` and `20.35 dB` (`VGG-LPIPS = 0.224`) on `aux1_image`. Probing alternative zero-shot ImageNet `f=8` tokenizers on `aux1_image` (`LlamaGen VQ-8`: `18.89 dB`, `Cosmos-Tokenizer-DI8x8`: `18.67 dB`, `ldm-vq-f8`: `14.20 dB`) confirmed that zero-shot `256px` ImageNet `8×8` tokenizers cannot support a `<100` I3D FVD external benchmark on `64×64` BAIR — matching why every published discrete BAIR model (`VideoGPT`, `MaskViT`, `MAGVIT`, `iVideoGPT`) trains or fine-tunes its VQ tokenizer on the `43,264` BAIR `train` split.

## 3. Amended Stage 11B v2 Protocol (Locked)
1. **CPU Data Pre-Fetch (`~$0.12`):** Download official UC Berkeley `bair_robot_pushing_dataset_v0.tar` on CPU and cache canonical `image_aux1` (`uint8`) + 4-d `action` (`float16`) shards in `/vol/bair64_raw_aux1_v1/` (`43,264` train, `256` official test).
2. **BAIR-Train Native `f=8` VQ-8 Tokenizer (`helical_mrope/bair_vq.py`, zero test leakage):**
   - Architecture: `LlamaGen VQ-8` (`64×64 -> 8×8 = 64` discrete tokens/frame, `codebook_size = 2048`, `codebook_embed_dim = 8`, L2-normalized codebook), initialized from `FoundationVision/LlamaGen/vq_ds8_c2i.pt` encoder/decoder + 2,048 random BAIR `train` patch latents.
   - Fine-tuned strictly on the `43,264` BAIR `train` `aux1_image` clips (`6,000` steps, `BS = 256`, `lr = 2e-4` cosine, `L1 + 0.5*L2 + 0.25*VGG-LPIPS + vq + commit + 0.01*entropy`). Always select final step `6,000` (never early-stop on test).
   - Export frozen `bair_vq8x8_v2048.pt` publicly on `https://huggingface.co/metanoetes/helical-mrope` alongside all world models.
3. **Locked Gate 0 v2 Pass Criteria (All 256 Official `test` `aux1_image` Clips):**
   - `vq_psnr_ge_25`: VQ reconstruction `PSNR >= 25.0 dB` (15 predicted frames `1..15`)
   - `vq_fvd_le_50`: VQ reconstruction `i3d_torchscript.pt` `FVD <= 50.0` (16 frames)
   - `flicker_le_12pct`: test `A-B-A` token flicker `<= 12%`
   - `ivideogpt_fvd_le_95`: live `thuml/ivideogpt-bair-64-act-cond` (`transformers==4.38.2, diffusers==0.27.2`) calibration at `K = 25` achieves `I3D FVD <= 95.0` on our exact evaluator.
4. **Locked 4-Arm World-Model Training (`--part train-eval`, only after `GATE0_ALL_PASS`):**
   - Strictly WGMMA 16-aligned, `<0.38%` parameter-matched `77M` arms (`vocab_size = 2048`, `action_dim = 4`, `12L`, `d=768`, `H=12`, `H_kv=4`):
     - `standard_mrope_2tier_w4` (`d_ff=2048`, `77.192M`)
     - `cope_frame_2tier_w4` (`d_ff=2000`, `77.082M`, `-0.14%`)
     - `fox_dekker_2tier_w4` (`d_ff=2064`, `77.062M`, `-0.17%`)
     - `jacobian_helical_2tier_w4` (`d_ff=2016`, `76.897M`, `-0.38%`)
   - `4,000` steps, `BS = 64`, `F_train = 16`, `T = 1,024` (`262.1M` tok/arm), `lr = 4e-4`, canonical 20% `eps`-anneal (`800` steps).
   - Official BAIR `1 -> 15` (`256` test clips): `T = 0.95, top_p = 0.95`, logging `K in {1, 10, 25, 50, 100}` `i3d_torchscript.pt` FVD + best-of-`K` PSNR / `SSIM11` / VGG-LPIPS / Alex-LPIPS.
   - BAIR Zero-Shot OOD Stress Suite: Teacher-forced (`ID16`, `act_dCh`, `30f`, `3×` repeat `48f`, `Pause64`, `W_prot=0` eviction KL) + closed-loop `30f` (`n=64`) and `Pause64` (`n=64`, BOTH `T=0.85` & `T=0.50`, with per-episode arrays for exact clip-level bootstrap CIs and Fisher exact tests).
5. **Revised Stage 11B Budget Cap:** `$3.03` (Gate 0 v1) + `$0.07` (probe) + `$0.12` (CPU fetch) + `~$1.20` (Gate 0 v2 VQ-8 FT + live iVideoGPT `K=25`) + `~$6.50` (4-arm train-eval) = `~$11.0` total (hard cap `$15.50` across all Stage 11B runs).
