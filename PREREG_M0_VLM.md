# Pre-Registration: Step M0 — Zero-Shock `T`-Axis M-RoPE Surgery & Native Vision-Clock Diagnostic (`Qwen2.5-VL-3B-Instruct` & `Qwen3-VL-4B-Instruct`)

- **Date:** `2026-12-26`
- **Repository:** `/Users/peterwei/wokshop/helical-mrope` (disjoint sibling repo; `state-gated-rope`, `gauge-rope`, and `helical-surgery` untouched)
- **Target Models (Evaluated Sequentially in 1 H100 Container):**
  1. `Qwen/Qwen2.5-VL-3B-Instruct` (`36L`, `16Q/2KV` GQA, `d_head = 128`, contiguous `mrope_section = [16, 24, 24]`, `rope_theta = 1M`, `qkv_bias = True`, no `qk_norm`, slowest `T` half-wavelength = `80.1` ticks)
  2. `Qwen/Qwen3-VL-4B-Instruct` (`36L`, `32Q/8KV` GQA, `d_head = 128`, interleaved `mrope_section = [24, 20, 20]`, `rope_theta = 5M`, `qk_norm = True`, DeepStack visual features)
- **Prerequisite:** Local `$0` `DINOv2-small` real-stream audit **PASS (`7/7` Stage-0 visual gates)** via multi-scale `4×4` macro + background-adaptive `8×8` micro zero-excluded smooth-max ([`results/dinov2_real_stream_audit.md`](results/dinov2_real_stream_audit.md)) and `49/49` local CPU tests green (including live HF `Qwen3VLTextAttention` & `Qwen2_5_VLAttention` `0.0` stock parity).
- **Calibrated All-In Modal Budget Cap:** **`<= $2.00`** (`1×` Modal H100, `scaledown_window=2`, expected `~8–15 min` = **`$0.60–$1.10`** all-in at `$4.30/hr` effective; strictly within overall `$30.00` loop cap).

---

## 1. Scientific Goals (Zero Training Updates)

Before spending `$10–$20` on Step M1 VLM surgical adaptation, settle **four concrete unknowns** on real pretrained `3B–4B` VLMs:

1. **Zero-Shock `T`-Axis Eviction (`100%` `(H, W)` Preserved):** Does GQA-native per-KV-group calibrated `T`-plane eviction (`evict_kvgroup_min_logit_std_t`) open a 4-channel Dekker surgical slot (`124 + 4`) with `< +0.010` nats shock on real video, static single-image/GUI OCR, and pure text — beating blind `T[:-2]` (`evict_blind_last2_t`) and discontinuous temporal RoPE removal (`drope_t_step0` / `drope_full_step0`)?
2. **Native VLM Vision-Token Clock Audit (All 11 Real Streams):** Does our causal `multiscale_c4c8_bg` clock (`4×4` macro + `8×8` background-adaptive micro, zero-excluded smooth-max) transfer cleanly from `DINOv2-small` onto **Qwen2.5-VL-3B's and Qwen3-VL-4B's actual post-merger ViT vision tokens** across all 11 real streams (`gui_terminal_demo`, `gui_app_cursor_h264`, 5 real MP4s, tripod, `±6px` handheld shake, `3px/f` smooth pan, `24×24` small object)?
3. **Real Failure-Cliff & Zero-Train Event-Clock vs. Cosine Frame-Drop Profiling:** Where do stock `Qwen2.5-VL-3B` and `Qwen3-VL-4B` actually fail on:
   - **`visual_passkey_idle_dwell`** (`16, 64, 128, 256` frames = `1×` to `16×` real idle/jittered dwell),
   - **`visual_kv_overwrite`** (`16, 64, 128` frames, 2 keys overwritten `3×` + 2 keys untouched from Frame 0),
   - **`small_edit_static_bg`** (a subtle localized `24×24`-scale status change inside a static GUI dashboard where matched-budget **Cosine Frame-Drop** drops the edited frame while Helical M-RoPE retains 100% of KV frames and ticks right on the edit)?
4. **Backbone Selection for Step M1:** Directly determine whether `Qwen2.5-VL-3B-Instruct` or `Qwen3-VL-4B-Instruct` (or both) gives the cleanest zero-shock entry + clearest real capability gap for Step M1.

---

## 2. Strictly Disjoint Calibration vs. Evaluation Splits (`m0_vlm_eval_pack.npz`)

All calibration tensors come exclusively from `cal_vlm` (never reused in any eval split):
- **Calibration (`cal_vlm`):** `6` real video/GUI sequences (`video_street_cars`, `video_walk_pause`, `video_classroom`, `photo_smooth_pan`, first 3 GUI screens, and 1 pure-text block) used solely to collect per-`(layer, kv_group, plane)` `E_qk`, exact O(T) causal `sigma_logit`, and KV-group attention geometry (`mean_dist`, `bos_sink`, `local_mass`, `long_mass`).
- **Disjoint Step-0 Shock Evals:**
  - `img_spatial_nll`: `12` disjoint static single-image GUI screenshots + real photos with grounded visual descriptions & OCR/layout Q&A (measures `(H, W)` spatial integrity).
  - `vid_real_nll`: `6` disjoint real video streams (`video_idle_room`, `video_talking_head`, `gui_terminal_demo`, `photo_static_tripod`, `photo_handheld_6px`, held-out GUI screens) with multi-frame QA/caption target NLL.
  - `text_nll`: `8` disjoint pure-text sequences (`T = 1,024`) verifying zero text regression (`pos_t == pos_h == pos_w`).

---

## 3. Conditions Compared at Step 0

| Condition | Description |
|---|---|
| `stock_mrope` | Unmodified HF model (`max_diff == 0.0` verified against unwrapped forward) |
| `drope_full_step0` | All `(T, H, W)` RoPE removed (Sakana DroPE step-0 baseline) |
| `drope_t_step0` | ONLY `T`-axis RoPE removed; `(H, W)` kept intact |
| `evict_blind_first2_t` | Drop fastest 2 `T` planes (negative control) |
| `evict_blind_last2_t` | Drop slowest 2 `T` planes (legacy `qwen_vl_retrofit.py` behavior) |
| `evict_layer_min_logit_std_t` | Per-layer least `sigma_logit` 2 `T` planes |
| `evict_kvgroup_min_qk_t` | Per-KV-group least `E_qk` 2 `T` planes |
| `evict_kvgroup_min_logit_std_t` | **Primary:** Per-KV-group least `sigma_logit` 2 `T` planes (`100%` `(H, W)` preserved) |
| `evict_kvgroup_min_logit_std_any` | Diagnostic unrestricted 2-plane eviction across all 64 planes |

Plus on the 3 streaming VLM capability probes (`visual_passkey_idle_dwell`, `visual_kv_overwrite`, `small_edit_static_bg`):
- `stock_mrope` vs. **`event_clock_zero_train`** (`α_clk = 1.0, λ = 0`, replacing `position_ids[0]` on video spans via our causal native-vision `multiscale_c4c8_bg` clock, zero weight updates!) vs. **`cosine_frame_drop_matched`** (causal global/coarse cosine frame pruning matched to the event clock's exact frame budget!).

---

## 4. Pre-Registered Pass / Kill Gates (Locked Prior to Launch)

- **Gate M0-1 (Zero-Shock `T`-Axis Eviction):** On at least one target VLM (`Qwen2.5-VL-3B` or `Qwen3-VL-4B`), `evict_kvgroup_min_logit_std_t` achieves:
  - `Δ img_spatial_nll <= +0.015` nats AND `Δ vid_real_nll <= +0.015` nats AND `Δ text_nll <= +0.015` nats vs. `stock_mrope`, AND
  - `>= 10×` smaller combined shock than `drope_full_step0`.
- **Gate M0-2 (Native VLM Vision-Token Clock Viability):** Directly on the winning VLM's own post-merger ViT tokens, `multiscale_c4c8_bg` passes **`>= 6/7`** locked Stage-0 real-stream gates (with `±6px` handheld shake `hold_g <= 0.05` and `24×24` small object `event_g >= 0.20`).
- **Gate M0-3 (Genuine Real-VLM Failure Cliff or Anti-Frame-Drop Separation):** Either (a) stock VLM degrades measurably under `4×–16×` idle dwell / visual KV-overwrite while `event_clock_zero_train` recovers/holds, OR (b) `cosine_frame_drop_matched` suffers `>= 20 pp` drop on `small_edit_static_bg` / static-background detail recall where `event_clock_zero_train` holds intact.
- **Hard Kill / Pivot Rule:** If **both** `Qwen2.5-VL-3B` and `Qwen3-VL-4B` suffer `> +0.050` nats shock under calibrated `T`-only 2-plane eviction, OR neither shows any degradation under long idle dwell / visual overwrite AND cosine frame-drop loses nothing on small edits, **pause this prong immediately** after the Fresh Neon (XHigh) Area-Chair Review without launching Step M1.
