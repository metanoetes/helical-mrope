# Pre-Registration: Stage 8 Phase 2 — 4.05M-Frame Action-Conditioned `82M` World Model, Occlusion-Re-Exposure Visual Proof, & `82M` Multi-Seed Closure (`PREREG_STAGE8_PHASE2_ACTION_COND_AND_MULTISEED.md`)

- **Date:** 2026-12-27
- **Trigger:** Fresh Gemini Neon (XHigh) Area-Chair Gate #8 (`3015a47d`, **`7.5 / 10` Strong Accept**, `CONDITIONAL GO`) + Gate #8 `$1.15` Pre-Phase-2 Micro-Patch completed (`results/stage7_micropatch_ucf_yarn.json`, `results/stage7_micropatch_inductor_cg.json`).
- **Hard Phase 2 Budget Ceiling:** **`<= $20.50` incremental** (keeping cumulative spend `<= $54.00 / $100.00` before **Fresh Gemini Neon (XHigh) Area-Chair Gate #9**, strictly preserving `>= $15.00` final reserve after Phase 3).

---

## 1. Stage 8A — `4.05M`-Frame Zero-Overfit DROID + Aligned 8-DoF State/Action Corpus (`Cap: $2.80`)
- **Source:** `lerobot/droid_1.0.1` (`meta/episodes/chunk-000/file-000.parquet`: `45` MP4 files `file-000..044`, `14,153` episodes, `4,049,351` real `15 fps` frames; `13` data parquet files `data/chunk-000/file-000..012.parquet`).
- **Exact Alignment & Anti-Corruption Guardrails:**
  - Use exact timestamp offset `start_f = int(round(from_timestamp * fps_native))`, skipping `<= 2` file-boundary rollover episodes per MP4 (same proven LeRobot v3.0 fix from Stage 5).
  - Save exact aligned `tokens_i16.pt` `(N_frames, 64)` (`amused-256` `8×8` VQ), `states_f16.pt` `(N_frames, 8)` (`observation.state`: 7 joint rad + 1 gripper), `actions_f16.pt` `(N_frames, 8)` (`action`: 8-DoF absolute target pose), and `index.json` to `/vol/droid_vq8x8_4m_act_v1/`.
  - Preserve identical deterministic `sha256(str(ep_idx)) % 100 >= 85` (`15%`) train/val split so zero episodes ever cross train/val.
  - **Mandatory Gate 8A Verification:** Compute `Pearson_r(||state[t+1] - state[t]||_2, pixel_L1(frame[t+1], frame[t]))` on every MP4 file (require mean `r > 0.25` and `>= 90%` of MP4s positive, verifying 0-frame misalignment!).

## 2. Stage 8B — Action-Conditioned `82M` 5-Arm World Model & Deterministic Occlusion-Re-Exposure Visual Proof (`Cap: $9.50`)
- **Causal FPS-Invariant Action Conditioning (`action_dim = 16`):**
  - Frame `f` conditioned on `a_cond(f) = [q_{f-1}, Δq_f]` (`q_{f-1} = state[t_{f-1}]`, `Δq_f = state[t_f] - state[t_{f-1}]`; `a_cond(0) = [q_0, 0]`), projected by identical 2-layer zero-init `act_proj` (`16 -> 128 -> 768`) across ALL 5 arms and shifted `-1` token onto `[f*P - 1 : (f+1)*P - 1]`.
  - Pre-flight locally unit-tested (`tests/test_video_wm.py`): exact `0.000000` leak of `a_cond[f:]` into all logits predicting frames `< f` AND clocks `C_0..C_{f-1}`, and `< 1e-4` bit-exact `generate_frames_compacted(..., action_cond)` parity.
- **Training (`compiled + FlexAttention`, WGMMA `d_ff = 2048 / 2016`, canonical `eps_anneal = 0.20 * steps`):**
  - All 5 `82M` arms (`standard_mrope_w2ruler`, `hope_hybrid_t_w2ruler`, `standard_mrope_2tier_w4`, `naive_helical_mean_rot`, `jacobian_helical_2tier_w4`) trained for `2,500` steps (`B=32, 24f @ stride=3 = 5 fps`, `122.9M` tok/arm, `< 0.09` epochs on `4.05M` frames — strictly zero-overfit!), plus `seeds {101, 202}` on the top 2 arms (`standard_mrope_2tier_w4` & `jacobian_helical_2tier_w4`) for 3-seed action-conditioned CIs!
- **Flagship Evaluations & Oral Figure 1:**
  1. Full canonical Evals A–E (`id24 f1..24`, `3× FPS` with `1/3`-scaled `Δq_f`, `144f` Ov/Ch/St + strict `Mid-ReExp 24+`, zero-action `Pause64` with `Δq = 0`, physical compacted eviction `τ = 0.05` vs. matched `Sink(2)+W` on all 3 baselines).
  2. **Deterministic Occlusion-Re-Exposure (`Mid-ReExp 24+`) Closed-Loop Rollout Proof vs. `Sink(2)+W(22)`:** Select `n = 32` held-out validation episodes with high strict `Mid-ReExp 24+` density during frames `112..128` (`pf = 112, gf = 16`, `T = 0.85, p = 0.90`, commanded GT actions `a_cond`), comparing `copy_last_frame`, all 5 dense arms, `2tier+Sink(2)+W(22)`, and `89%`-evicted `jacobian_2tier_evict_tau005` on **Overall AND Re-Exposed-Patch PSNR / `11×11` SSIM / LPIPS** + side-by-side PNG visual strips (`results/rollout_visuals_stage8b_act/`).
  3. **True Unbiased Distributional Realism (`n = 128, K = 1` DISTINCT episodes!):** Cleanly replaces Stage 7C's quarantined `32×4` metric — evaluates `128` distinct held-out episodes (`K = 1` rollout/ep, `16f` action-conditioned `long_112to128`) vs. `128` distinct real episodes using non-telescoping per-frame & mean-step-norm DINOv2 RBF-MMD² + mean/best-of-1 PSNR/SSIM11/LPIPS/DINOv2-cos!
- **Gate `P2-B` PASS:** Action-conditioned `jacobian_2tier` (and `89%`-evicted `jacobian_2tier_evict_tau005`) beats **BOTH `copy_last_frame` AND dense baselines** in closed-loop RGB AND outperforms `Sink(2)+W(22)` on `Mid-ReExp 24+` re-exposed patches and zero-action `Pause64`.

## 3. Stage 8C — `82M` Unconditional DROID Multi-Seed Closure (`Cap: $6.20`)
- Exact Stage 4B/6 corpus (`/vol/droid_vq8x8_v1/`), `2,100` steps (`compiled + FlexAttention`, WGMMA `d_ff = 2048 / 2016`, canonical `eps_anneal = 0.20 * steps`):
  - `seeds {101, 202}` for the 4 core arms (`standard_mrope_w2ruler`, `standard_mrope_2tier_w4`, `naive_helical_mean_rot`, `jacobian_helical_2tier_w4`) — 8 compiled runs (`~$0.52`/run = `~$4.20`).
  - `seed = 42` for `82M videorope_lowfreq_w2ruler` (`~$0.50`) so ALL 6 architectural families exist at `82M`!
  - Combine with Stage 4B/6 `seed = 42` (`results/stage4b_82m_droid.json`, `results/stage6_patch1_82m_2tier.json`) for exact 3-seed mean ± std + paired Cohen's `d` across every canonical Table-2 metric!
- **Mandatory Checkpoint:** Convene **Fresh Gemini Neon (XHigh) Area-Chair Gate #9** (`<= $54.00` cumulative) before unlocking Phase 3 (`197M d_head=128` + `256×256` + `berkeley_rpt` 3-seed).
