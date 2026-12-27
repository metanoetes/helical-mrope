# Pre-Registration Addendum: Stage 3B Lock (`VIDEO_WM_32M_v2_1`)

**Status:** LOCKED BEFORE STAGE 3B LAUNCH  
**Supersedes / Locks Open Parameters From:** [PREREG_VIDEO_WM_32M.md](file:///Users/peterwei/wokshop/helical-mrope/PREREG_VIDEO_WM_32M.md)  
**Cumulative Modal Spend Entering Stage 3B:** `$1.888 / $30.00` (`$1.072` paused VLM surgery + `$0.346` Stage 3A fp16/uint16 bug catch + `$0.470` Stage 3A successful DROID tokenization & gate). **`$28.112` remaining.**

---

## 1. Stage 3A Hard-Gate Outcome (`ALL_PASS: true`, [stage3a_droid_diag.json](file:///Users/peterwei/wokshop/helical-mrope/results/stage3a_droid_diag.json))

- **D1 (Volume): PASS** — `836,171` frames (`53,514,944` raw `8x8` discrete tokens) across `2,832` multi-lab `lerobot/droid_1.0.1` episodes (`2,350` train `>= 72f`, `326` strictly held-out val episodes `>= 160f`; `8,126 / 8,192` codebook codes active; `bfloat16` `amused-256` `VQModel` `[-1, 1]` `PSNR = 19.26 dB`; exact `diff = 0` frame alignment on all 9 mp4 chunks).
- **D2 (Static Background Rate): PASS** — `77.37%` static patches at `15 fps` (`63.29%` at `5 fps`), well above `>= 55%`.
- **D3 (Low VQ Voronoi Flicker): PASS** — `2.79%` A-B-A 1-frame flicker at `15 fps` (`5.4x` below `<= 15%`).
- **D4 (Natural Non-Markov Occlusion Re-Exposure): PASS** — `55,607` `reexpose_24+` and `54,696` `mid_reexpose_24+` tokens across `128` val `144f` episodes.
- **D5 (`slot_pool_mode` Selection): LOCKED TO `"rms"`** — On real `15 fps` DROID video, `lse` (`0.9165`) and `multiscale_bg` (`0.9185`) saturated near `1.0` due to 1–2 patch VQ flicker, whereas `"rms"` stayed cleanly unsaturated (`g_frame_real_mean = 0.4643`, `g_frame_static_tail = 0.00000`, `g_frame_pause_hold = 0.00000`, `pause_snr = 40,470x`, `69.89%` real `15 fps` patch tokens evictable at `tau = 0.05`, `100.0%` on static holds).

---

## 2. Two Final Parameter Locks Entering Stage 3B

1. **`slot_pool_mode = "rms"`** (locked by D5 diagnostic above, identical across `naive_helical_mrope` and `jacobian_helical_mrope`).
2. **Pole-Free Jacobian Annealing Schedule (`jacobian_helical_mrope` only):** Fixed `\beta = 1.0` at every step + log-linear `\varepsilon: 50.0 \to 10^{-4}` over the first `20%` of training steps (`320 / 1,600` steps), verified `3/3` converged on `visual_kv_overwrite` (`0.9870 ± 0.0226` zero-shot `Stale100x` vs `0.412` Naive `\beta=0`, `163x` lower eviction logit shift; [jacobian_2dt_eps50_anneal.json](file:///Users/peterwei/wokshop/helical-mrope/results/jacobian_2dt_eps50_anneal.json)).

All 5 arms (`standard_mrope`, `videorope_lowfreq`, `hope_hybrid_t`, `naive_helical_mrope`, `jacobian_helical_mrope`), model size (`~30.8M`, `<0.12%` spread, `0` extra params for Jacobian vs Naive), locked `rope_base = 10,000.0`, Evals A–E, and Gates `W1–W3` remain **100% unchanged** from [PREREG_VIDEO_WM_32M.md](file:///Users/peterwei/wokshop/helical-mrope/PREREG_VIDEO_WM_32M.md).
