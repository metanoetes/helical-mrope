# Pre-Registration: Stage 4 Paper-Ready Multi-Seed, 82M Scale-Up, 2nd Real-Video Domain & Closed-Loop Rollout (`STAGE_4_PAPER_SCALE`)

**Status:** LOCKED AFTER STAGE 3B-v3 ARCHITECTURE LOCK  
**Budget Envelope:** **`~$10.50–$12.50`** out of `$22.73` remaining (`$7.270` spent → total `~$18–$20 / $30.00`, preserving `~$10` reserve).  
**Locked Flagship:** **`naive_helical_mean_rot`** (Event-Clock Helical M-RoPE: patch-matched `mean` EMA clock + rotating `T` on all KV groups + Dekker double-`bf16` helical damping + `W=2` local ruler, `0` FA3 changes, `+0.1%` params).  
**Locked Mode B:** **`jacobian_helical_2tier_w4`** (optional zero-param `β=1` Pause/Bounded-KL mode, `88%` KV eviction at `KL = 0.0012`).

---

## 1. Stage 4A — Multi-Seed Confidence Intervals (`~30.2M`, DROID, `~$1.95`)
- Complete `3` full seeds (`{42, 101, 202}`, reusing cached seed `42`!) for the 3 core `W=2`-matched arms (`standard_mrope_w2ruler`, `hope_hybrid_t_w2ruler`, `naive_helical_mean_rot`).
- Evaluate ALL dense metrics (`ID 24f`, `FPS3x 72f`, `144f f96..143 Ov/St/Ch`, `Mid-ReExp 24+`, `Non-ReExp Ch`, `Pause64 f76/Δall`), zero-retrain `+vault_mscale`, AND `W_protect=4` (`τ=0.05`, `~79%` KV evicted) vs equal-KV `Sink+W` on `W=2` baselines.
- **Success Criterion:** Flagship beats BOTH `W=2` baselines across all `3/3` seeds with non-overlapping 95% confidence intervals (`>= -0.15` nats on `FPS3x Ch` and `144f Ch`, `>= -0.10` nats on `Mid-ReExp 24+`, and `>= -1.0` nats on `Pause64 f76`) while maintaining `<= +0.015` nats ID parity.

## 2. Stage 4B + 4D — `~82M` Scale-Up on DROID + Closed-Loop Autoregressive Rollout Visual Eval (`~$5.80–$6.80`)
- Scale `2.7×` to **`12` layers, `d_model=768`, `n_heads=12`, `n_kv_heads=4`, `d_head=64`, `rope_base=10,000.0`** (`81.81M` baselines `d_ff=2048` vs **`81.74M`** Helical `d_ff=2024` — **`-0.09%` FEWER params for Helical!**).
- Train `4` arms (`standard_mrope_w2ruler`, `hope_hybrid_t_w2ruler`, `naive_helical_mean_rot`, `jacobian_helical_2tier_w4`) for `2,800` steps × `B=32` × `1,536` tok = **`137.6M` training tokens/arm** on DROID.
- Run full teacher-forced Evals A–E (`ID`, `FPS3x`, `144f`, `Mid-ReExp`, `Non-ReExp`, `Pause64`, `+vault_mscale`, `W_protect=4` & Mode B `τ=0.05` KV eviction vs matched `Sink+W`), **PLUS Stage 4D Closed-Loop Autoregressive Rollout Visual Evaluation** (greedy + `T=0.7` rollout decoded through frozen `amused/amused-256` `VQModel` in `bfloat16` across `16` held-out episodes):
  1. `Rollout 1 (OOD 3× FPS)`: condition on `48` frames (`15 fps`), autoregressively generate next `16` frames (`1,024` tokens) → RGB **PSNR**, **SSIM**, **Token Acc**.
  2. `Rollout 2 (OOD 6× Horizon)`: condition on `120` frames (`15 fps`), autoregressively generate next `16` frames → RGB **PSNR**, **SSIM**, **Static-Region PSNR**, **Motion-Region PSNR**.
  3. `Rollout 3 (Pause64 Recovery)`: condition on `12` active + `64` frozen (`76` frames @ `5 fps`), autoregressively generate next `12` frames (`768` tokens) → **Post-Pause RGB PSNR & SSIM** + visual rollout strips saved to `results/rollout_visuals/`.

## 3. Stage 4C — 2nd Real-Video Domain (`lerobot/abc_130k_v3_smoke`, Native `30 fps` Bimanual Manipulation — `6×` Real FPS Upsampling!, `~$2.40`)
- Tokenize all `313,094` frames (`85` long-horizon real-world episodes averaging `~3,680` frames/ep, `224x224 -> 128x128 -> 8x8` `amused-256` `bfloat16` VQ codes = `20.0M` tokens, deterministic `80/20` episode-hash split, `~17` strictly held-out test episodes) to `/vol/abc30fps_vq8x8_v1/`.
- Train `4` strictly matched `~30.2M` arms (`standard_mrope_w2ruler`, `hope_hybrid_t_w2ruler`, `naive_helical_mean_rot`, `jacobian_helical_2tier_w4`) for `1,600` steps on `24` frames @ **`5 fps` (`stride = 6` from native `30 fps`!)**.
- Evaluate **ZERO-SHOT**:
  - `ID 24f @ 5fps`
  - **`OOD 3× FPS (72f @ 15fps)`**
  - **`OOD 6× REAL CAMERA FPS (144f @ native 30fps — exact same 4.8s physical episode at 6× camera FPS!!)`**
  - **`OOD 10× Long Horizon (240f @ 30fps = 15,360 tokens!!)`** (including `Mid-ReExp 24+`!)
  - **`OOD Pause64`** + physical KV eviction (`W_protect=4` & Mode B `τ=0.05`, `>= 80%` KV evicted) vs matched-KV `Sink+W`!
