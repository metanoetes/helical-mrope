# Step M0 Summary — Zero-Shock `T`-Axis M-RoPE Surgery & Native Vision-Clock Diagnostic

- **GPU:** `NVIDIA H100 80GB HBM3` | **Total Wall:** `501.99s` | **Calibrated All-In Cost:** **`$0.600`** (`$4.30/hr` effective)

---
## Qwen/Qwen2.5-VL-3B-Instruct (`qwen25_vl_3b`, `wall=272.53s`, `sec=[16, 24, 24]`, `interleaved=False`)

- **Parity:** `stock_max_diff=0.000000`, `custom_max_diff=0.000000`
- **Variance Share:** `T=0.132`, `H=0.100`, `W=0.768`
- **Gates:** `M0-1 Zero-Shock`=FAIL (`Δimg=+0.02525`, `Δvid=+0.02492`, `Δtxt=+0.00663`, DroPE ratio=`676.1×`) | `M0-2 Native ViT Clock`=FAIL (`best=c4_lse_t006 5/7`; c4_lse_t006=5/7, c4_lse_t012=4/7, c4_lse_t015=4/7, c4_zmax_t012=4/7, ms_bg_t012_t018=2/7, ms_bg_t015_t022=3/7) | `M0-3 Cliff/Anti-Drop`=**PASS**

### 1. Step-0 Zero-Update Shock Table

| Condition | `img_spatial_nll` | `vid_real_nll` | `text_nll` | `photo_ocr_acc` |
|---|---:|---:|---:|---:|
| `stock_mrope` | `3.09642` | `4.61975` | `2.58884` | `1.000` |
| `drope_full_step0` | `18.36816` | `22.46420` | `7.87732` | `0.000` |
| `drope_t_step0` | `14.73666` | `23.36111` | `7.55170` | `0.000` |
| `evict_blind_first2_t` | `3.39015` | `4.76872` | `3.16364` | `0.167` |
| `evict_blind_last2_t` | `3.06181` | `4.60380` | `2.60408` | `1.000` |
| `evict_layer_min_logit_std_t` | `3.12720` | `4.62774` | `2.59736` | `1.000` |
| `evict_kvgroup_min_qk_t` | `3.13718` | `4.63435` | `2.59620` | `1.000` |
| `evict_kvgroup_min_logit_std_t` | `3.12167` | `4.64467` | `2.59547` | `1.000` |
| `evict_kvgroup_min_logit_std_any` | `3.13190` | `4.65393` | `2.59572` | `1.000` |

### 2. Native ViT Vision-Token Clock (Best: `c4_lse_t006` = `5/7`)

| Stream | `hold_g` | `event_g` | `comp_x` | `r` |
|---|---:|---:|---:|---:|
| `gui_terminal_demo` | `0.022` | **`0.662`** | `8.6×` | `+0.92` |
| `gui_app_cursor_h264` | `0.021` | **`0.655`** | `8.5×` | `+0.50` |
| `video_idle_room` | `0.122` | **`0.731`** | `3.9×` | `+0.78` |
| `video_walk_pause` | `0.025` | **`0.543`** | `4.5×` | `+0.69` |
| `video_street_cars` | `0.025` | **`0.394`** | `4.4×` | `+0.58` |
| `video_classroom` | `0.001` | **`0.152`** | `25.5×` | `+0.67` |
| `video_talking_head` | `0.022` | **`0.265`** | `9.8×` | `+0.64` |
| `photo_static_tripod_h264` | `0.011` | **`0.537`** | `12.5×` | `+0.81` |
| `photo_handheld_6px_h264` | `0.274` | **`0.601`** | `3.2×` | `+0.47` |
| `photo_smooth_pan_3px_h264` | `0.224` | **`0.688`** | `3.6×` | `+0.58` |
| `photo_small_object_24px_h264` | `0.014` | **`0.213`** | `9.5×` | `+0.74` |

### 3. Streaming Probes (`stock` vs `event_clock_zero_train` vs `cosine_drop`)

**Passkey + Idle Dwell (`acc / nll`):**

| Horizon | `ev_comp` | `stock` | `event_clock_zero_train` | `cosine_drop_matched` | `cosine_drop_th006` |
|---|---:|---|---|---|---|
| `F16` | `2.32×` | `1.00 / 0.02` | `1.00 / 0.02` | `1.00 / 0.02` | `1.00 / 0.02` |
| `F64` | `4.44×` | `1.00 / 0.01` | `1.00 / 0.01` | `1.00 / 0.01` | `1.00 / 0.01` |
| `F128` | `5.21×` | `1.00 / 0.01` | `1.00 / 0.01` | `1.00 / 0.01` | `1.00 / 0.01` |
| `F256` | `6.46×` | `1.00 / 0.01` | `1.00 / 0.01` | `1.00 / 0.01` | `1.00 / 0.01` |
| `F512` | `6.87×` | `0.75 / 0.20` | `0.75 / 0.20` | `0.75 / 0.21` | `0.75 / 0.20` |

**KV-Overwrite (`over_acc [stale] / untouch_acc`):**

| Horizon | `ev_comp` | `stock` | `event_clock_zero_train` | `cosine_drop_matched` | `cosine_drop_th006` |
|---|---:|---|---|---|---|
| `F32` | `2.4×` | `0.50 [0.50] / 1.00` | `0.25 [0.75] / 1.00` | `0.75 [0.25] / 1.00` | `0.75 [0.25] / 1.00` |
| `F96` | `2.58×` | `1.00 [0.00] / 1.00` | `0.75 [0.25] / 1.00` | `0.50 [0.50] / 1.00` | `0.50 [0.50] / 1.00` |
| `F160` | `2.53×` | `1.00 [0.00] / 1.00` | `1.00 [0.00] / 1.00` | `1.00 [0.00] / 1.00` | `0.75 [0.25] / 1.00` |
| `F160_U8` | `2.48×` | `1.00 [0.00] / 1.00` | `0.50 [0.50] / 1.00` | `0.50 [0.50] / 1.00` | `0.00 [1.00] / 1.00` |

**Small Localized Edit Anti-Frame-Drop (`ev_comp=2.46×`, `drop_matched_kept=13.0`, `drop_th006_kept=1.5`):**
- `stock`: `all=1.00` (trans `1.00` / pers `1.00`, `nll=0.06`)
- `event_clock_zero_train`: **`all=1.00`** (trans `1.00` / pers `1.00`, `nll=0.06`)
- `cosine_drop_matched`: `all=1.00` (trans `1.00` / pers `1.00`, `nll=0.06`)
- `cosine_drop_th006`: `all=0.33` (trans `0.33` / pers `0.33`, `nll=1.76`)

---
## Qwen/Qwen3-VL-4B-Instruct (`qwen3_vl_4b`, `wall=214.42s`, `sec=[24, 20, 20]`, `interleaved=True`)

- **Parity:** `stock_max_diff=0.000000`, `custom_max_diff=0.000000`
- **Variance Share:** `T=0.469`, `H=0.256`, `W=0.275`
- **Gates:** `M0-1 Zero-Shock`=**PASS** (`Δimg=-0.03795`, `Δvid=-0.03306`, `Δtxt=+0.00383`, DroPE ratio=`194.0×`) | `M0-2 Native ViT Clock`=**PASS** (`best=c4_lse_t012 7/7`; c4_lse_t006=6/7, c4_lse_t012=7/7, c4_lse_t015=7/7, c4_zmax_t012=6/7, ms_bg_t012_t018=4/7, ms_bg_t015_t022=4/7) | `M0-3 Cliff/Anti-Drop`=**PASS**

### 1. Step-0 Zero-Update Shock Table

| Condition | `img_spatial_nll` | `vid_real_nll` | `text_nll` | `photo_ocr_acc` |
|---|---:|---:|---:|---:|
| `stock_mrope` | `3.70219` | `5.74105` | `2.44842` | `1.000` |
| `drope_full_step0` | `5.71998` | `14.85433` | `5.83762` | `0.500` |
| `drope_t_step0` | `3.85300` | `5.77597` | `3.09127` | `0.833` |
| `evict_blind_first2_t` | `3.49634` | `5.68320` | `2.74606` | `0.833` |
| `evict_blind_last2_t` | `3.61478` | `6.56634` | `3.57474` | `1.000` |
| `evict_layer_min_logit_std_t` | `3.71457` | `5.73867` | `2.46408` | `1.000` |
| `evict_kvgroup_min_qk_t` | `3.69111` | `5.72583` | `2.45265` | `1.000` |
| `evict_kvgroup_min_logit_std_t` | `3.66424` | `5.70799` | `2.45225` | `1.000` |
| `evict_kvgroup_min_logit_std_any` | `3.73960` | `5.73018` | `2.45151` | `1.000` |

### 2. Native ViT Vision-Token Clock (Best: `c4_lse_t012` = `7/7`)

| Stream | `hold_g` | `event_g` | `comp_x` | `r` |
|---|---:|---:|---:|---:|
| `gui_terminal_demo` | `0.029` | **`0.653`** | `8.2×` | `+0.88` |
| `gui_app_cursor_h264` | `0.015` | **`0.726`** | `8.1×` | `+0.53` |
| `video_idle_room` | `0.000` | **`0.630`** | `6.9×` | `+0.88` |
| `video_walk_pause` | `0.004` | **`0.469`** | `5.8×` | `+0.57` |
| `video_street_cars` | `0.000` | **`0.313`** | `5.5×` | `+0.55` |
| `video_classroom` | `0.000` | **`0.044`** | `89.3×` | `+0.49` |
| `video_talking_head` | `0.000` | **`0.167`** | `34.4×` | `+0.82` |
| `photo_static_tripod_h264` | `0.002` | **`0.518`** | `14.8×` | `+0.85` |
| `photo_handheld_6px_h264` | `0.035` | **`0.507`** | `10.7×` | `+0.70` |
| `photo_smooth_pan_3px_h264` | `0.013` | **`0.637`** | `11.8×` | `+0.72` |
| `photo_small_object_24px_h264` | `0.001` | **`0.273`** | `9.5×` | `+0.71` |

### 3. Streaming Probes (`stock` vs `event_clock_zero_train` vs `cosine_drop`)

**Passkey + Idle Dwell (`acc / nll`):**

| Horizon | `ev_comp` | `stock` | `event_clock_zero_train` | `cosine_drop_matched` | `cosine_drop_th006` |
|---|---:|---|---|---|---|
| `F16` | `2.52×` | `1.00 / 0.00` | `1.00 / 0.00` | `1.00 / 0.00` | `1.00 / 0.00` |
| `F64` | `6.07×` | `1.00 / 0.00` | `1.00 / 0.00` | `1.00 / 0.00` | `1.00 / 0.00` |
| `F128` | `7.96×` | `1.00 / 0.00` | `1.00 / 0.00` | `1.00 / 0.00` | `1.00 / 0.00` |
| `F256` | `11.43×` | `0.75 / 0.30` | `0.75 / 0.25` | `0.75 / 0.30` | `0.75 / 0.31` |
| `F512` | `10.22×` | `1.00 / 0.00` | `1.00 / 0.00` | `1.00 / 0.00` | `1.00 / 0.00` |

**KV-Overwrite (`over_acc [stale] / untouch_acc`):**

| Horizon | `ev_comp` | `stock` | `event_clock_zero_train` | `cosine_drop_matched` | `cosine_drop_th006` |
|---|---:|---|---|---|---|
| `F32` | `3.14×` | `1.00 [0.00] / 1.00` | `1.00 [0.00] / 1.00` | `0.75 [0.25] / 1.00` | `0.50 [0.50] / 1.00` |
| `F96` | `3.4×` | `1.00 [0.00] / 1.00` | `1.00 [0.00] / 1.00` | `1.00 [0.00] / 1.00` | `0.75 [0.25] / 1.00` |
| `F160` | `4.24×` | `0.75 [0.00] / 1.00` | `0.75 [0.00] / 1.00` | `0.75 [0.00] / 1.00` | `0.50 [0.25] / 1.00` |
| `F160_U8` | `4.28×` | `1.00 [0.00] / 1.00` | `0.75 [0.00] / 1.00` | `0.75 [0.00] / 1.00` | `0.50 [0.00] / 1.00` |

**Small Localized Edit Anti-Frame-Drop (`ev_comp=8.12×`, `drop_matched_kept=5.0`, `drop_th006_kept=1.0`):**
- `stock`: `all=1.00` (trans `1.00` / pers `1.00`, `nll=0.00`)
- `event_clock_zero_train`: **`all=1.00`** (trans `1.00` / pers `1.00`, `nll=0.00`)
- `cosine_drop_matched`: `all=0.83` (trans `0.67` / pers `1.00`, `nll=0.39`)
- `cosine_drop_th006`: `all=0.00` (trans `0.00` / pers `0.00`, `nll=2.73`)

