# Pre-Registration: Stage 6 Final Camera-Ready Closure (`PREREG_STAGE6_FINAL_CLOSURE.md`)

- **Date:** 2026-12-27
- **Trigger:** Fresh Gemini Neon (XHigh) Area-Chair Review #5 (`d5199f16`) Verdict = **EXECUTE SCOPED OPTION 2, THEN HARD STOP**
- **Prior Exact Cumulative Spend:** `$21.240 / $30.00` (`$8.760` remaining)
- **Hard Stage 6 Budget Ceiling:** `<= $5.25` incremental (keeping final cumulative spend `<= $26.50 / $30.00`, preserving `>= $3.50` reserve; **HARD STOP immediately after Patch 3 regardless of outcome**).

---

## 1. Mandatory Pre-Launch `$0` Engineering Fixes & Unit-Test Guardrails
1. **Exact `Sink+W` KV-Cache in `VideoWorldModel.generate_frames_cached()`:** Support `sink_window_frames=(n_sink, n_recent)` on `BaselineMRoPEGQA`, verified to `< 1e-4` max logit diff & `100%` token parity against dense `forward(..., sink_window_frames=...)`.
2. **Exact `11×11` Gaussian-Windowed Local SSIM (`sigma=1.5`):** Replace Stage 4D's global whole-image SSIM with canonical Wang et al. (2004) `11×11` Gaussian-windowed SSIM (`SSIM(x, x) == 1.0`, catches local block/blur distortion), plus real **LPIPS (AlexNet)** and **Sobel edge sharpness**.
3. **Strict Per-Episode Deterministic RNG (`episode_seeds`):** Each episode `ep_i` draws from its own `torch.Generator` seeded by `base_seed + ep_i`, verified bit-identical across `chunk_bs = 1, 4, 16`.
4. **Strict `Mid-ReExp 24+` Mask Fix (`modal_stage5_crossdomain.py`):** Exclude sink frames `0, 1` (`earlier = cf[:, 2 : f - 24, :]`) and 1-frame flicker (`cur != cf[:, f - 2, :]`), matching Stage 4B identically (while logging `mid_re_legacy` for continuity).

---

## 2. Exact Three Closure Patches (Zero Hyperparameter Retuning)

### Patch 1 — DROID `82M` `standard_mrope_2tier_w4` + `Pause64 Sink+W` (`~$1.35`)
- Train `81.81M standard_mrope_2tier_w4` (`12L, d=768, H=12/4, d_head=64`, `hk=2: W=4, hk=3: W=2`, `2,100` steps, `seed=42`, best-val every `350` steps — identical to Stage 4B!) → save to `/vol/droid_wm_82m_v1/standard_mrope_2tier_w4_82m_s2100.pt`.
- Run Evals A–E on `82M standard_mrope_2tier_w4` AND evaluate equal-KV `Sink+W` on **`Pause64`** across all 3 cached `82M` baselines (`standard_mrope_w2ruler`, `hope_hybrid_t_w2ruler`, `standard_mrope_2tier_w4`).
- **Pass:** `jacobian_helical_2tier_w4` beats `standard_mrope_2tier_w4` on `FPS3x Ch`, `144f Ov/Ch`, `Mid-ReExp`, and `Pause64` with `ID <= +0.02` and `KL < 0.001`; document `Sink+W`'s `Pause64` & `Mid-ReExp` performance transparently.

### Patch 2 — Stage 4D `82M` `n = 16` Closed-Loop AR Rollout Closure (`~$1.05`)
- Re-run closed-loop rollouts (`greedy` + `sampled T=0.85, p=0.90` + `copy_last_frame`) across all **8 specs**:
  1. `standard_mrope_w2ruler`
  2. `standard_mrope_w2ruler_sink2_w22` *(strongest StreamingLLM: `2+22=24=L_train`!)*
  3. `standard_mrope_2tier_w4`
  4. `standard_mrope_2tier_w4_sink2_w22`
  5. `hope_hybrid_t_w2ruler`
  6. `naive_helical_mean_rot`
  7. `jacobian_helical_2tier_w4`
  8. `jacobian_2tier_evict_tau005` (`89%` sparse KV)
- Compute exact **`11×11` Gaussian SSIM**, **LPIPS (AlexNet)**, **PSNR (overall / motion / static / per-frame)**, **Sobel sharpness**, valid paired episode win rates (with identical per-episode RNG across all 8 specs!), save raw `gen_toks`, and regenerate side-by-side PNG strips.
- **Pass / Honest Fallback:** Helical/Jacobian/89%-Evicted beat all dense baselines (`w2ruler`, `hope`, `2tier_w4`) on `long_120to128` across PSNR, `11×11` SSIM, and LPIPS; report `Sink(2)+W(22)` honestly (including its trade-off on `Pause64` and `Mid-ReExp 24+`).

### Patch 3 — `berkeley_rpt` Moving Wrist-Camera `1,400`-Step Convergence (`~$2.05`)
- Re-run all 5 `30.2M` arms on `lerobot/berkeley_rpt` (`10 fps` `stride=3`, `1,400` steps = `68.8M` tok = `3.25×` raw / `9.74×` `10fps` epochs, fresh 1,400-step cosine schedule, `eps_anneal=280`, best-val evaluated on ALL 64 `clips_id24` clips every `100` steps), with fixed strict `Mid-ReExp` AND `Pause64 Sink+W` on all 3 baselines.
- **Full Gate 2 Pass:** Converged ID gap `<= +0.03` nats (`naive` vs `w2ruler`, `jacobian` vs `2tier_w4`) while retaining `>= -0.15` nats on `3×FPS Ch`, `>= -0.25` nats on `144f Ch`, and beating `Sink+W` on `Pause64` & strict `Mid-ReExp`.
- **Honest Scope-Boundary Fallback:** If a converged `+0.04..+0.08` moving-camera ID gap persists at plateau, publish transparently as a converged static-vs-egomotion Pareto tradeoff. **Do NOT extend `utaustin_mutex` and do NOT spend further Modal budget after Patch 3.**
