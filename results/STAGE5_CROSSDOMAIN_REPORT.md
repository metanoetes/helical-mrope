# Stage 5 Cross-Domain & Moving-Camera Consolidated Report (`helical-mrope`)

- **Date:** 2026-12-27
- **Pre-Registration:** `PREREG_STAGE5_CROSSDOMAIN_AND_MOVINGCAM.md`
- **Hard Modal Budget Cap:** `$30.00` (calibrated `$4.30/hr` all-in H100 rate, `scaledown_window=2`)
- **Stage 5 Spend:** `$2.624` total (`$0.050` Gate-0 boundary catch + `$1.230` UT Austin MUTEX + `$1.344` Berkeley RPT)
- **Exact Cumulative Thread Spend:** **`$21.240 / $30.00`** (**`$8.760` remaining**)

---

## 1. Gate 0 Pre-Flight Audits (Both Passed Cleanly; Zero Frame Misalignment)

Fixed LeRobot v3.0 file-boundary episode rollover via exact `round(from_timestamp * fps)` alignment (`<= 1` boundary episode skipped per MP4, `0` frame drift):

| Dataset | Camera Type | Native FPS / Train FPS | Clean Episodes (`Train / Val / Val>=160`) | Total Frames | `VQ PSNR` (`bf16`) | Codebook Used | Static Native / Train | Flicker ABA | Gate 0 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **`lerobot/utaustin_mutex`** | Static exterior (`image`) | `20 fps` / `5 fps` (`s=4`) | `1,498` (`1,263 / 235 / 157`) | `361,883` | `18.45 dB` | `99.27%` | `71.36% / 48.58%` | `2.75%` | **PASS** |
| **`lerobot/berkeley_rpt`** | **Moving wrist (`hand_image`)** | `30 fps` / `10 fps` (`s=3`) | `906` (`765 / 141 / 139`) | `392,578` | **`27.32 dB`** | **`99.90%`** | `65.07% / 43.82%` | `3.29%` | **PASS** |

All 10 trained models across both datasets (`30.2M`, `8L, d=512, H=8/4, d_head=64`, `rope_base=10,000`, `700` steps = `34.4M` tokens) hit `best@700` with **zero overfitting** (`tr = 1.90–1.95` vs `val = 2.16–2.21` on MUTEX; `tr = 3.21–3.60` vs `val = 2.78–3.13` on Berkeley RPT — note all arms were still descending `-0.05` to `-0.12` nats per 100 steps at step 700!).

---

## 2. Stage 5A — `lerobot/utaustin_mutex` (`20 fps`, 100 Real Franka Tasks, `results/stage5_utaustin_mutex_results.json`)

Epoch ratio: `1.76×` raw / `7.04×` `5 fps`. Strictly matched controls: `standard_mrope_w2ruler` & `hope_hybrid_t_w2ruler` match `naive_helical_mean_rot` (`1-tier W=2`); **`standard_mrope_2tier_w4`** strictly matches `jacobian_helical_2tier_w4` (`2-tier W=4, W=2`).

| `30.2M` Arm (`700` steps, `best@700`) | ID (`5 fps`) Ov / Ch (St) ↓ | `4×` FPS (`20 fps`) Ov / Ch (St) ↓ | `144f` (`6×`) Ov / Ch (St) ↓ | `Mid-ReExp 24+` ↓ | `Non-ReExp Ch` ↓ | `Pause64 f76` (`Δall`) ↓ | Functional Eviction (`τ=0.05` vs Equal-KV `Sink+W`, ALL metrics) |
|---|---:|---:|---:|---:|---:|---:|---|
| `standard_mrope_w2ruler` | `2.186 / 3.367 (0.889)` | `1.856 / 3.440 (1.196)` | `1.908 / 3.661 (1.204)` | `2.622` | `3.767` | `3.616 (+0.062)` | `72.0%` Sink(2)+W(51): `Ov 1.776, St 1.139, Ch 3.457, MidRe 2.599` |
| `hope_hybrid_t_w2ruler` | `2.189 / 3.371 (0.890)` | `1.860 / 3.434 (1.203)` | `1.916 / 3.662 (1.214)` | `2.615` | `3.770` | `3.613 (+0.063)` | `72.0%` Sink(2)+W(51): `Ov 1.782, St 1.148, Ch 3.456, MidRe 2.587` |
| `standard_mrope_2tier_w4` *(2-tier ctrl)* | `2.164 / 3.332 (0.880)` | `1.828 / 3.418 (1.165)` | `1.851 / 3.608 (1.145)` | **`2.608`** | **`3.730`** | `3.634 (+0.052)` | `84.4%` Sink(2)+W(40): `Ov 1.732, St 1.091, Ch 3.426, MidRe 2.575` |
| `naive_helical_mean_rot` *(1-tier)* | `2.190 / 3.381 (0.881)` | `1.856 / 3.461 (1.187)` | `1.912 / 3.678 (1.203)` | `2.630` (`+vm`: `2.607`) | `3.783` | `3.688 (+0.072)` | `71.8%` (`W_prot=4`): `Ov 1.782 (Δ-0.002), St 1.109, Ch 3.560, MidRe 2.707, KL 0.0871` |
| **`jacobian_helical_2tier_w4`** *(2-tier)* | **`2.136`** / `3.346` (**`0.807`**) | **`1.773`** / `3.435` (**`1.080`**) | **`1.817`** / `3.648` (**`1.082`**) | `2.701` | `3.744` | **`3.583 (+0.017)`** | **`84.2%` (`W_prot=0`)**: **`Ov 1.700 (Δ-0.001), St 1.026`**, `Ch 3.481 (Δ-0.001), MidRe 2.668`, **`KL 0.00027`** (`323×`↓); `Pause64`: **`90.4%` evicted, `KL 0.00027`** |

**Honest MUTEX Assessment:**
- **2-Tier Confounder Cleared:** `jacobian_helical_2tier_w4` beats its strictly matched `standard_mrope_2tier_w4` baseline on **ID Ov (`-0.028`) & St (`-0.073`), `4×` FPS Ov (`-0.055`), `144f` Ov (`-0.034`) & St (`-0.063`), `Pause64` (`-0.051` f76, `3.1×` lower `Δall`), AND equal-KV `84.2%` eviction (`Ov 1.700` vs `1.732` Sink+W, `St 1.026` vs `1.091`, `KL = 0.00027`)** — while trading slightly higher `Ch`/`Mid-ReExp` (`+0.040`/`+0.093`).
- **Gate 1 Honest Miss for `naive_helical_mean_rot` at `700` steps:** At `700` steps (`34.4M` tok), `standard_mrope_w2ruler` itself barely exhibited any OOD drift (`Pause64 Δall = +0.062` vs `+1.008` on DROID) because all models were still under-converged (`val` still falling `-0.05`/100 steps) and leaning on local `W=2` heads; `naive_helical_mean_rot` sat at exact parity (`±0.004` Ov) rather than hitting the pre-registered `-0.10` margin.

---

## 3. Stage 5B — `lerobot/berkeley_rpt` Moving Wrist Camera (`30 fps`, `results/stage5_berkeley_rpt_results.json`)

Epoch ratio: `1.62×` raw / `4.87×` `10 fps`. Continuous egocentric wrist-camera motion (`hand_image`, `480×640` → `128×128`, `43.8%` static at `10 fps` / `65.1%` at `30 fps`).

| `30.2M` Moving-Camera Arm (`700` steps) | ID (`10 fps`) Ov / Ch (St) ↓ | `3×` FPS (`30 fps`) Ov / Ch (St) ↓ | `144f` (`6×`) Ov / Ch (St) ↓ | `Mid-ReExp 24+` ↓ | `Non-ReExp Ch` ↓ | `Pause64 f76` (`Δall`) ↓ | Functional Eviction (`τ=0.05` vs Equal-KV `Sink+W`, ALL metrics) |
|---|---:|---:|---:|---:|---:|---:|---|
| `standard_mrope_w2ruler` | **`2.917`** / `4.163 (1.423)` | `2.896 / 4.401 (1.803)` | `3.875 / 5.189 (2.592)` | `3.679` | `4.902` | `4.475 (+0.482)` | `82.5%` Sink(2)+W(31): `Ov 3.102, St 1.814, Ch 4.505, MidRe 3.463` |
| `hope_hybrid_t_w2ruler` | `3.302 / 4.415 (1.966)` | `2.931 / 4.217 (1.997)` | `3.521 / 4.677 (2.392)` | `3.391` | `4.533` | `4.528 (+0.085)` | `82.5%` Sink(2)+W(31): `Ov 3.207, St 2.091, Ch 4.423, MidRe 3.351` |
| `standard_mrope_2tier_w4` *(2-tier ctrl)* | `2.952 / 4.121 (1.550)` | `2.625 / 4.053 (1.589)` | `3.204 / 4.515 (1.925)` | `3.391` | `4.370` | `4.460 (+0.222)` | **`89.9%` Sink(2)+W(24)**: **`Ov 2.867, St 1.656, Ch 4.187, MidRe 3.216`** *(truncates to exact `24f` train horizon!)* |
| **`naive_helical_mean_rot`** *(1-tier)* | `3.032 / 4.227 (1.599)` | **`2.665 / 4.009 (1.689)`** | **`3.281 / 4.458 (2.133)`** | **`3.248`** (`+vm`: **`3.239`**) | **`4.323`** | `4.462 (+0.091)` | **`82.7%` (`W_prot=4`)**: **`Ov 3.092 (Δ-0.121), Ch 4.355, MidRe 3.270`** *(beats BOTH 1-tier Sink+W!)*, `KL 0.194` |
| **`jacobian_helical_2tier_w4`** *(2-tier)* | `3.075 / 4.235 (1.683)` | `2.634` / **`3.997`** (`1.645`) | **`3.037 / 4.277 (1.828)`** | `3.264` | **`4.215`** | **`4.441 (+0.025)`** | **`90.0%` (`W_prot=0`)**: `Ov 3.006 (Δ-0.007), St 1.835, Ch 4.283 (Δ-0.002), MidRe 3.270`, **`KL 0.00096`** (`202×`↓); `Pause64`: **`94.4%` evicted, `KL 0.00080`** |

**Breakthrough Moving-Camera Findings + Honest Caveats:**
1. **Massive OOD Extrapolation Win Under Continuous Moving-Camera Motion:**
   - `standard_mrope_w2ruler` **collapses severely** on moving-camera `144f` (`3.875 Ov / 5.189 Ch`), and `hope_hybrid_t_w2ruler` incurs a massive **`+0.384`-nat ID penalty** (`3.302` vs `2.917`) because dropping temporal RoPE breaks fast egocentric camera velocity tracking.
   - **`naive_helical_mean_rot`** crushes `standard_mrope_w2ruler` by **`-0.231` Ov / `-0.392` Ch** on `3×` real FPS, **`-0.594` Ov / `-0.731` Ch** on `144f` (`6×` horizon), **`-0.431` nats** on `Mid-ReExp` (`#1` overall!), **`-0.578` nats** on `Non-ReExp Ch`, `5.3×` lower `Pause64 Δall`, AND beats BOTH 1-tier `Sink+W` baselines on `Ov, Ch, MidRe` at `82.7%` KV eviction!
   - **`jacobian_helical_2tier_w4`** crushes its strictly matched **`standard_mrope_2tier_w4`** control by **`-0.167` Ov / `-0.238` Ch** on `144f` (`-0.838` Ov / `-0.913` Ch vs `w2ruler` — **`#1` overall!**), **`-0.127`** on `Mid-ReExp`, **`-0.155`** on `Non-ReExp Ch`, **`8.9×` lower `Pause64 Δall`**, while retaining only `10.0%` KV (`hk0=16.3%, hk1=19.6%, hk2=2.8%, hk3=1.4%`) at **`KL = 0.00096`** (`202×` lower than Naive)!
   - **Mechanism (`g_frame` under moving wrist camera):** Even on a moving wrist camera, smooth `30 fps` motion creates velocity-modulated patch overlap (`hk0/hk1` `g_frame` `mean = 0.046/0.055`, `p90 = 0.137/0.145` on Jacobian; `0.078/0.061` on Naive), so the event clock acts as an **automatic camera-speed / optical-flow odometer**!
2. **Honest Gate 2 Caveats:**
   - **Under-converged `700`-step ID gap (`+0.115` Naive, `+0.122` Jacobian):** At step 700, `val_ov` was still dropping `-0.10` to `-0.12` nats per 100 steps on all arms (`3.032` vs `2.917` Std; still `-0.270` better than HoPE `3.302`!). That exceeds Gate 2's pre-registered `<= +0.03` ID bar at step 700.
   - **Equal-KV `Sink(2)+W(24)` on `2-tier`:** Matching `10%` KV retention forces `standard_mrope_2tier_w4` onto `W=24` (its exact training length), rescuing it from `3.204 → 2.867` (`Ch 4.187`), which beats `jacobian_helical_2tier_w4` (`3.006 / 4.283`) on that 16-clip window (though still losing on dense long-range horizon and `Pause64`, and requiring knowing `W=24` offline whereas Jacobian is adaptive/online with `KL = 0.00096`).

---

## 4. Decision Menu for Fresh Neon Area-Chair Reviewer #5 (Remaining Budget: `$8.760 / $30.00`)

We have **`$8.760`** still available under the `$30.00` cap, with a 3-dataset real-video portfolio (`DROID` 3-seed `30M` + `82M` + `n=16` closed-loop rollouts; `UT Austin MUTEX` `20 fps` 5-arm; `UC Berkeley RPT` moving wrist-camera `30 fps` 5-arm):

- **Option 1 — Surgical Camera-Ready Closure Patch (`~$1.40–$1.80`, final total `~$22.7–$23.0 / $30`, saves `~$7`):**
  1. Train **`82M standard_mrope_2tier_w4`** on DROID (`2,100` steps, `~$1.05`) so our flagship `82M` DROID table ALSO eliminates the 2-tier window confounder!
  2. Re-run Stage 4D closed-loop `82M` rollouts (`~$0.45`, using exact `90×` KV-cache) adding `standard_mrope_2tier_w4` AND `standard_mrope_w2ruler + Sink+W`, fixing `_psnr_and_ssim_detail` to exact **`11×11` Gaussian windowed SSIM** + deterministic per-episode RNG + Sobel edge sharpness / LPIPS!
- **Option 2 — Option 1 + Convergence Extension on Stage 5 (`~$3.50–$4.20`, final total `~$24.8–$25.5 / $30`):**
  - Execute Option 1 (`~$1.60`) PLUS run `1,400` steps (still safe with best-val early stop every `100` steps, `~$2.10` combined across MUTEX & Berkeley RPT) to test whether (a) `berkeley_rpt`'s `+0.115` ID gap closes to `<= 0.03` once converged (just like DROID did from step 700 → 1600), and (b) `utaustin_mutex`'s `naive_helical_mean_rot` opens its OOD lead once the models actually learn long-range heads beyond local `W=2`!
- **Option 3 — `STOP / FINALIZE` at `$21.24 / $30.00`:**
  - Pause Modal spend immediately (`$8.76` saved), fix the `11×11` SSIM metric locally on saved tokens/rollouts or report transparently, and compile the final publication-ready master report.
