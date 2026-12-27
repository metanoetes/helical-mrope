# Phase 0 Real `DINOv2-small` Stream Novelty Audit (`$0` Local)

All visual features extracted from frozen `facebook/dinov2-small` (`16×16` patch tokens, `384`-dim) on real downloaded MP4s/GIFs and H.264-encoded real GUI/photo streams. Metrics report raw `hold_g`, `event_g`, `mean_g`, and `compression_x` (zero floor-divided `1e-4` SNR illusions).

## 1. Per-Stream Comparison (Legacy `coarse4` vs. Multi-Scale `c4+c8` Background-Adaptive Zero-Excluded Smooth-Max)

| Stream | `fine16` raw (`hold_g` / `event_g` / Comp) | Legacy `coarse4_lse` `τ=0.06` (`hold_g` / `event_g` / Comp) | **NEW `c4+c8_bg` `κ=3.5`** (`hold_g` / `event_g` / Comp / `r`) | **NEW `c4+c8_bg` `κ=4.0`** (`hold_g` / `event_g` / Comp) |
|---|---|---|---|---|
| `gui_terminal_demo` | `0.003` / **`0.166`** / `41.0×` | `0.000` / **`0.093`** / `82.8×` | `0.000` / **`0.332`** / `23.2×` / `r=+0.79` | `0.000` / **`0.370`** / `20.8×` |
| `gui_app_cursor_h264` | `0.048` / **`0.564`** / `12.1×` | `0.000` / **`0.505`** / `39.5×` | `0.000` / **`0.734`** / `20.7×` / `r=+0.44` | `0.000` / **`0.780`** / `19.0×` |
| `video_idle_room` | `0.047` / **`0.613`** / `5.9×` | `0.000` / **`0.658`** / `9.4×` | `0.000` / **`0.859`** / `6.2×` / `r=+0.87` | `0.000` / **`0.886`** / `5.9×` |
| `video_walk_pause` | `0.087` / **`0.626`** / `4.0×` | `0.000` / **`0.477`** / `8.7×` | `0.009` / **`0.726`** / `3.7×` / `r=+0.65` | `0.010` / **`0.771`** / `3.5×` |
| `video_street_cars` | `0.079` / **`0.524`** / `3.9×` | `0.000` / **`0.402`** / `6.4×` | `0.001` / **`0.681`** / `3.4×` / `r=+0.75` | `0.001` / **`0.734`** / `3.2×` |
| `video_classroom` | `0.038` / **`0.242`** / `8.3×` | `0.000` / **`0.007`** / `669.8×` | `0.000` / **`0.368`** / `8.7×` / `r=+0.51` | `0.000` / **`0.397`** / `7.9×` |
| `video_talking_head` | `0.074` / **`0.365`** / `7.7×` | `0.000` / **`0.100`** / `65.0×` | `0.000` / **`0.353`** / `17.8×` / `r=+0.88` | `0.000` / **`0.393`** / `16.0×` |
| `photo_static_tripod_h264` | `0.011` / **`0.580`** / `16.4×` | `0.000` / **`0.557`** / `22.5×` | `0.000` / **`0.602`** / `17.9×` / `r=+0.68` | `0.000` / **`0.605`** / `17.2×` |
| `photo_handheld_6px_h264` | `0.181` / **`0.627`** / `4.6×` | `0.002` / **`0.555`** / `21.0×` | `0.008` / **`0.635`** / `14.9×` / `r=+0.55` | `0.009` / **`0.643`** / `14.2×` |
| `photo_smooth_pan_3px_h264` | `0.161` / **`0.726`** / `4.9×` | `0.002` / **`0.614`** / `20.4×` | `0.010` / **`0.731`** / `13.8×` / `r=+0.62` | `0.011` / **`0.751`** / `13.1×` |
| `photo_small_object_24px_h264` | `0.018` / **`0.219`** / `11.6×` | `0.000` / **`0.017`** / `21.6×` | `0.000` / **`0.595`** / `9.4×` / `r=+0.52` | `0.000` / **`0.618`** / `8.9×` |

## 2. Locked Stage-0 Visual Scope Gate Verdicts

| Operator | GUI App (`>=5×` & `ev>=0.30`) | GUI Terminal (`>=5×` & `ev>=0.30`) | Walk-Pause (`ev>=0.25`, `hd<=0.03`) | Street Cars (`ev>=0.25`, `hd<=0.03`) | Idle Room (`ev>=0.25`, `hd<=0.03`) | 24×24 Small Obj (`ev>=0.20`, `hd<=0.03`) | ±6px Shake (`ev>=0.30`, `hd<=0.05`) |
|---|---|---|---|---|---|---|---|
| `coarse4_rms_dz008` | FAIL | FAIL | FAIL | FAIL | **PASS** | FAIL | **PASS** |
| `coarse4_slotdz_lse_t006` | **PASS** | FAIL | **PASS** | **PASS** | **PASS** | FAIL | **PASS** |
| `coarse4_slotdz_lse_t008` | **PASS** | FAIL | **PASS** | **PASS** | **PASS** | FAIL | **PASS** |
| `multiscale_c4c8_bg_k30` | **PASS** | FAIL | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| `multiscale_c4c8_bg_k35` | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| `multiscale_c4c8_bg_k40` | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
