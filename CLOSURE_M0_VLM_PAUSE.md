# Closure Note — `helical-mrope` `2D+T` VLM `T`-Axis Surgery Loop (**HARD-STOPPED / PAUSED**)

- **Date:** `2026-12-26`
- **Total Incremental Modal Spend:** **`$1.072 / $30.00`** (`$0.472` Step M0 + `$0.600` Step M0-v2 bugfix & `F512`/`U=8` closure; **`$28.928` (`96.4%`) preserved**)
- **Fresh Area-Chair Reviewer Verdict (`Gemini Neon XHigh`, read-only audit):** **`PAUSE IMMEDIATELY`** (`3.5 / 10` standalone VLM surgery ceiling; `4.5–5.5 / 10` even after spending remaining `$28.93`)
- **Primary Evidence:** [`PREREG_M0_VLM.md`](PREREG_M0_VLM.md) · [`results/SUMMARY_M0_VLM.md`](results/SUMMARY_M0_VLM.md) · [`results/m0_vlm_diagnostic.json`](results/m0_vlm_diagnostic.json) · [`results/dinov2_real_stream_audit.md`](results/dinov2_real_stream_audit.md)

---

## 1. Why the Hard Stop Rule Triggered (Zero Spin)

1. **No Indie-Reachable Failure Cliff on Modern `3B–4B` VLMs:**
   - Stock `Qwen3-VL-4B-Instruct` (`rope_theta = 5M`, `262k` context, interleaved `[24, 20, 20]`, literal `<t seconds>` text timestamps) scored **`1.00` on `F512` Passkey** (`16.4k` tokens = `6.25%` of its `262k` window), **`1.00 / 1.00` on `F160_U8` Overwrite**, and **`1.00` on `small_edit_bg`**.
   - Stock `Qwen2.5-VL-3B-Instruct` also survived `F256` (`1.00`) and `F160_U8` (`1.00 / 1.00`) because `W` (`76.8%` of logit variance, slowest wavelength `5.06M`) handles content-matched retrieval even when `T` (`13.2%` share) wraps `3.2×` at `F512`.
   - `event_clock_zero_train` matched stock on Passkey/Small-Edit and *degraded* `F160_U8` (`1.00 → 0.75` on Qwen3-VL; `1.00 → 0.50` on Qwen2.5-VL).
2. **Literal Pre-Registered Gates (`PREREG_M0_VLM.md`) Failed Once Confounds Were Stripped:**
   - **`M0-1` visual NLL artifact:** Negative `Δimg = -0.038` / `Δvid = -0.033` on `Qwen3-VL-4B` were off-policy entropy-flattening artifacts on ~100–144 boilerplate caption tokens (proved by destructive `evict_blind_first2_t` scoring `Δimg = -0.206` while breaking OCR and blowing up `text_nll +0.298`). The genuinely clean `M0-1` result is `8,192`-token real-prose `text_nll` (`+0.00383` nats).
   - **`M0-2` native ViT clock:** Pre-registered `multiscale_c4c8_bg` failed on native `8×8` temporal-merged Qwen-VL ViT tokens (`4/7` Qwen3-VL, `2–3/7` Qwen2.5-VL); post-hoc `c4_lse_t012` hit `7/7` on Qwen3-VL only while starving `video_classroom` (`event_g = 0.044`) and `video_talking_head` (`0.167`).
   - **`M0-3` anti-frame-drop:** Matched-budget `cosine_drop_matched` held `1.00` on Qwen2.5-VL and `0.833` (`16.7 pp < 20 pp`) on Qwen3-VL; only unregistered `cosine_drop_th006` (retaining `1.0` frame out of 32) dropped to `0.00` — and stock M-RoPE already gets `1.00` at Helical M-RoPE's exact KV-cache memory & FLOP cost.
3. **Joint Conclusion with Sibling `helical-surgery` (`OLMo-2-1B` Step R1):**
   - On `OLMo-2-1B`, low-budget surgical LoRA collapsed into pure Dekker decay (`C/T = 0.96` even on exact repeats; `QK`-only lost to `dekker_only_8k`). Together with Step M0, this establishes a clean boundary: **Helical State-Gated RoPE is a *from-scratch pretraining* win (text+code & `124M` Mimi audio in `state-gated-rope` `v0.5.0`), not a high-ROI post-hoc retrofit onto `128k–262k`-pretrained VLMs.**

---

## 2. Clean Findings Banked (Zero Further Spend)

1. **Interleaved M-RoPE Blind `T[:-2]` Trap & GQA-Native Calibrated Eviction (`Qwen3-VL-4B`):** Slowest `T` planes `[60..63]` (`hw = 12.3M`) carry `4.8×` more logit std (`0.394–0.461`) than fast `T` planes (`0.096`), so naive `T[:-2]` blows up `text_nll` by `+1.126` nats and `vid_real_nll` by `+0.825` nats, whereas GQA per-KV-group `min(sigma_logit)` restricted strictly to `I_T` (`100%` `(H, W)` intact) holds `Δtext = +0.00383` nats (`294×` cleaner than `T[:-2]`, `885×` cleaner than DroPE, `0.0` stock parity).
2. **`7/7` Multi-Scale `DINOv2-small` Event Clock:** [`run_dinov2_stream_audit.py`](run_dinov2_stream_audit.py) (`4×4` macro + background-adaptive `8×8` micro with zero-excluded Boltzmann smooth-max) cleared `7/7` real-stream gates on `16×16` DINOv2 patches (`35×` lift on `24×24` small objects, `52×` on `video_classroom`, `r = +0.79` on `gui_terminal_demo`, while keeping `±6px` shake & pan silenced).
3. **Reusable Verified Modules (`49/49` Tests Passing):** [`helical_mrope/mrope_gqa.py`](helical_mrope/mrope_gqa.py), [`helical_mrope/qwen_vl_surgery.py`](helical_mrope/qwen_vl_surgery.py), and [`tests/test_qwen_vl_surgery.py`](tests/test_qwen_vl_surgery.py) (incl. fp32 Dekker ST backward + live HF `DynamicCache` prefill/decode parity).
4. **Completed Cross-Modality Evidence Already Shipped:** `$11.17` 7/8-arm `124M` Mimi audio study ([`SUMMARY_AUDIO_CODEC_124M.md`](SUMMARY_AUDIO_CODEC_124M.md)) and `$0` 54-model `2D+T` mechanistic kill-gate ([`SUMMARY_2DT_KILLGATE.md`](SUMMARY_2DT_KILLGATE.md)).
