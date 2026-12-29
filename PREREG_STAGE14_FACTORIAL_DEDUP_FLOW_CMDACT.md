# Pre-Registration: Stage 14 — Complete 3-Seed `2×2×2` Factorial (`Clock × Decay × Bias`), Approximate Perceptual Frame Deduplication, RAFT Optical-Flow Motion Accuracy, & Strictly Command-Conditioned DROID

- **Date:** 2026-12-29 (locked before launching any Stage 14 Modal GPU jobs)
- **Repository:** `metanoetes/helical-mrope` (post-`a78d57d`)
- **Trigger:** Independent adversarial review of `a78d57d` (`7/10`, Borderline Weak Reject at NeurIPS/ICLR main track with credible path to acceptance) identified four empirically testable gaps alongside two prose/math overclaims:
  1. **Confounded Stage 13C factorial (Concern 3 / Priority 1):** `wallclock_jacobian_2tier_w4` disabled Dekker exponential decay (`disable_dekker_decay=True`, $\lambda_k \equiv 0$) at the same time it switched to wall-clock coordinates (`wallclock_t_coord=True`), while both Helical cells kept learned $\lambda_k > 0$, and the two added cells ran single-seed (`s42`). Stage 14A resolves this completely with a **3-seed `2×2×2` factorial (`Clock × Dekker Decay × Novelty Bias` = 8 cells × 3 seeds = 24 checkpoints)** and exact Yates orthogonal contrasts.
  2. **Approximate perceptual frame-deduplication baseline (Concern 1 / Priority 2):** Stage 12A tested exact-duplicate frame skipping (`ExactFrameSkip`), which trivially matches `Exact Pause64` and breaks on jittered pauses. Stage 14B adds **causal approximate perceptual frame deduplication** on `M-RoPE (2-tier)`—RGB pixel-L1 (`PerceptL1Skip`), DINOv2-small cosine distance (`PerceptCosSkip`), and VQ-patch-change fraction (`VQFracSkip`) across calibrated threshold grids—scored on **both** pause rollouts (Exact, Jittered, Natural) **and** active continuous `144f` video KV retention / `DistOnly` NLL (exposing frame-level vs. patch-level compression trade-offs at identical thresholds).
  3. **Direct motion-trajectory & directional accuracy (Concern 2):** Paired PSNR on Exact `Pause64` is slightly negative (`-0.088 dB`) vs. frozen `M-RoPE` while FVD/Mot-PSNR improve, leaving open whether freeze-escaping motion tracks true robot trajectories or adds plausible/wrong-direction motion. Stage 14A/B/C add **pretrained `RAFT-Small` dense optical-flow trajectory evaluation** (`epe_all`, `epe_motion`, dominant-vector `dir_cos`, `dir_acc_60deg`, `mag_ratio`, `cum_disp_err_px`) across all 3 seeds (`96` rollouts per suite).
  4. **Command-conditioned vs. realized-state robotics prediction (Concern 5 / Priority 3):** Prior DROID runs conditioned on realized proprioception $[q_{f-1}, q_f - q_{f-1}]$ (`states_f16.pt`). Stage 8A already aligned and stored `actions_f16.pt` (commanded 8-DoF absolute target joint/gripper pose $u_t$, verified via Modal probe: `|u_t - q_{t+1}| = 0.0370 < |u_t - q_t| = 0.0445`, `corr(u_{t-3} - q_{t-3}, q_t - q_{t-3}) = 0.8652`). Stage 14C trains 3-seed matched `M-RoPE (2-tier)` vs. `Jacobian (2-tier)` conditioned **exclusively** on strictly causal commanded setpoints $[u_{f-1}, u_{f-1} - u_{f-2}]$ from `actions_f16.pt` (zero `states_f16.pt` anywhere during training or open-loop rollout).

---

## 1. Locked Experimental Matrix & Budget Caps

| Sub-Stage | Script | Scope | Est. H100 Cost | Hard Cap |
|---|---|---|---:|---:|
| **Stage 14A (`2×2×2` Factorial, 3 Seeds)** | `modal_stage14a_2x2x2_factorial.py` | Train all 16 missing `(arm, seed)` cells across `{42, 101, 202}` to complete all 8 cells × 3 seeds = 24 `81.9M` checkpoints (`3,000` steps each), then run unified 3-seed TF + eviction KL + full-grid $\alpha$ + `n=128` swap + 4 rollout suites (w/ RAFT flow) + Yates orthogonal contrasts | `~$14.50` | `$19.00` |
| **Stage 14B (Approx. Dedup + RAFT Flow, 3 Seeds)** | `modal_stage14b_dedup_and_flow.py` | Eval-only across `{42, 101, 202}`: RAFT optical-flow trajectory metrics for `copy_last_frame` + all 8 core specs (`M-RoPE`, `Sink+W`, `PatchChangeEvict`, `FoX`, `CoPE`, `Jacobian dense/τ=.005/τ=.05`) AND 10 front-end frame-dedup baselines (`Exact`, `PerceptL1` ×3, `PerceptDINO` ×3, `VQFrac` ×3) on Exact/Jittered/Natural Pauses + active `144f` KV/NLL | `~$1.20` | `$2.50` |
| **Stage 14C (Command-Conditioned DROID, 3 Seeds)** | `modal_stage14c_cmd_action.py` | Train 3-seed matched `M-RoPE (2-tier)` vs. `Jacobian (2-tier)` (`6` runs, `81.9M`, `3,000` steps) using **pure commanded actions** $[u_{f-1}, u_{f-1} - u_{f-2}]$ from `actions_f16.pt` (zero realized states) + full TF/swap/eviction + Exact/Jittered/Natural/Static rollouts w/ RAFT flow | `~$5.30` | `$7.50` |
| **Total Stage 14** | | Complete Option B closure | **`~$21.00`** | **`$29.00`** |

### Exact `2×2×2` Truth Table (All 8 Cells, 2-Tier `W=(4,2)`, `81.62M–81.91M`)

| Cell `(C, D, B)` | Arm Name | Event Clock (`C_f`) | Dekker Decay (`λ_k > 0`) | Novelty Bias (`β=1`) | Cached | New Runs |
|---|---|---:|---:|---:|---|---:|
| `(0, 0, 0)` | `standard_mrope_2tier_w4` | 0 | 0 | 0 | `s42, s101, s202` | 0 |
| `(0, 0, 1)` | `wallclock_jacobian_2tier_w4` | 0 | 0 | 1 | `s42` | 2 |
| `(0, 1, 0)` | `wallclock_decay_2tier_w4` | 0 | 1 | 0 | — | 3 |
| `(0, 1, 1)` | `wallclock_decay_jacobian_2tier_w4` | 0 | 1 | 1 | — | 3 |
| `(1, 0, 0)` | `helical_nodecay_2tier_w4` | 1 | 0 | 0 | — | 3 |
| `(1, 0, 1)` | `jacobian_nodecay_2tier_w4` | 1 | 0 | 1 | — | 3 |
| `(1, 1, 0)` | `helical_2tier_w4` | 1 | 1 | 0 | `s42` | 2 |
| `(1, 1, 1)` | `jacobian_helical_2tier_w4` | 1 | 1 | 1 | `s42, s101, s202` | 0 |

---

## 2. Pre-Registered Quantitative Evaluation Criteria (Reported Verbatim Regardless of Outcome)

- **G14A-1 (Clean Causal Attribution in `2×2×2`):** Report all 8 cells (3-seed mean ± SD) plus 3-seed Yates main effects (`Clock`, `Decay`, `Bias`) and interactions (`Clock×Decay`, `Clock×Bias`, `Decay×Bias`, `Clock×Decay×Bias`) on `ID24`, `3×FPS`, `144f Ov`, `DistOnly`, `Pause64 Δ_all`, `W_prot=0` eviction KL / full-grid `α_p95` (across all 6 EMA-trained cells), Exact/Jittered/Natural Pause FVD & RAFT `dir_cos`, and Static Neg Ctrl agreement. Critically test the two previously missing decoupling cells:
  - `(1, 0, 1)` `jacobian_nodecay_2tier_w4` (Event-Clock + Bias, **no** Dekker decay): directly measures whether Event-Clock alone rescues `Wall-Clock Jacobian`'s OOD and mid-layer eviction collapse, or whether $\lambda_k > 0$ decay is also causally required.
  - `(0, 1, 1)` `wallclock_decay_jacobian_2tier_w4` (Wall-Clock + Dekker decay + Bias): directly measures whether wall-clock decay rescues mid-layer eviction KL and whether wall-clock decay degrades `Pause64` / `DistOnly` relative to event-clock decay.
  - **Zero spin rule:** Whatever mechanism the 3-seed `2×2×2` data establish (2-way `Clock×Bias`, `Decay×Bias`, or 3-way `Clock×Decay×Bias`), the revised manuscript will report that exact causal attribution verbatim.
- **G14B-1 (Motion-Trajectory Accuracy via RAFT-Small):** Compare physically evicted `Jacobian (2-tier)` (`τ=0.005`, `τ=0.05`) vs. dense `M-RoPE`, `FoX`, `Sink+W`, `CoPE`, and `copy_last_frame` on 3-seed RAFT `epe_motion`, `dir_cos`, `dir_acc_60deg`, `mag_ratio`, and `cum_disp_err_px` (with paired 32-clip cluster bootstrap 95% CIs) across Exact `Pause64`, Jittered `Pause64`, and Natural DROID Pauses. Success criterion for rejecting the "escapes freezes via inaccurate/noisy motion" null hypothesis: strictly positive paired 32-clip 95% CI on `dir_cos` and `dir_acc_60deg` AND non-degraded (or strictly lower) `epe_motion` vs. dense `M-RoPE` on Exact `Pause64` and Natural Pauses.
- **G14B-2 (Approximate Perceptual Frame-Dedup Frontier):** Report the full threshold sweep of `PerceptL1Skip`, `PerceptCosSkip` (DINOv2), and `VQFracSkip` alongside `Jacobian (2-tier)` on BOTH pause suites AND active continuous `144f` video (`live_kv_pct` and `DistOnly` NLL at the exact same threshold). Honestly disclose any pause regime where tuned perceptual frame-dedup matches or beats `Jacobian`, while quantifying the active-video KV-budget and `DistOnly` NLL gap.
- **G14C-1 (Command-Conditioned DROID Transfer):** Verify strict command sensitivity (`Δ_cmd_act > +0.05` nats when zeroing commanded deltas on ID Changed patches, zero realized states used) and report 3-seed `M-RoPE (2-tier)` vs. `Jacobian (2-tier)` across `3×FPS`, `144f`, `DistOnly`, `Pause64 Δ_all`, `W_prot=0` eviction KL, `n=128` swap, and Exact/Jittered/Natural Pause rollouts with RAFT optical-flow metrics.
