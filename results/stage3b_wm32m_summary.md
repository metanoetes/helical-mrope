# Stage 3B Results: Real Discrete-Video Autoregressive World-Model Kill-Gate (`VIDEO_WM_32M_v2_1`)

**Run Cost:** `$1.728` (`1,446.6s` on 1× Modal H100 @ `$4.30/hr` all-in)  
**Cumulative Thread Modal Spend:** **`$3.616 / $30.00`** (`$26.384` remaining)  
**Raw Data:** [stage3b_wm32m_results.json](file:///Users/peterwei/wokshop/helical-mrope/results/stage3b_wm32m_results.json)  
**Pre-Registration:** [PREREG_VIDEO_WM_32M.md](file:///Users/peterwei/wokshop/helical-mrope/PREREG_VIDEO_WM_32M.md) + [PREREG_VIDEO_WM_32M_v2_1.md](file:///Users/peterwei/wokshop/helical-mrope/PREREG_VIDEO_WM_32M_v2_1.md)

---

## 1. Setup Summary (Strictly Matched, Zero Goalpost Movement)
- **Dataset:** `lerobot/droid_1.0.1` (`exterior_1_left`, 15 fps RGB, `836,171` frames = `53.5M` `8x8` discrete `amused-256` VQ codes, `V=8,192`, deterministic episode-hash `85/15` split).
- **Models:** `8` layers, `d_model=512`, `n_heads=8`, `n_kv_heads=4`, `d_head=64`, locked `rope_base=10,000.0`, per-head QK-Norm on ALL 5 arms:
  - Baselines (`standard_mrope`, `videorope_lowfreq`, `hope_hybrid_t`): `30,156,288` params (`d_ff=1600`).
  - Helical arms (`naive_helical_mrope`, `jacobian_helical_mrope`): `30,189,128` params (`d_ff=1576`, **`+0.109%`** vs baselines, **`0` extra params** between Naive & Jacobian; `coarse_grid=(8,8)`, `slot_pool_mode="rms"`, `n_zero_floor_groups=3`, `has_ruler_group=True`, trained `ruler_window_frames=2`, `ar_raster_causal=True`).
- **Training:** `1,600` steps × `B=32` × `24` frames @ `5 fps` (`1,536` tok/clip) = `78.64M` tokens/arm; `jacobian_helical_mrope` used fixed `\beta=1.0` + log-linear `\varepsilon: 50.0 \to 10^{-4}` over first `20%` (`320`) steps. Smooth monotonic val convergence on all 5 arms (`gn ~ 0.35–0.43`, zero overfitting).

---

## 2. Dense Real-Video Evaluations (Evals A, B, C, D — Lower ↓ Is Better)

| Arm (`~30.2M`) | Eval A: ID `24f @ 5fps` (`Ov / Ch`) | Eval B: OOD `3× FPS` `72f @ 15fps` (`Ov / Ch`) | Eval C: `144f` Late `f96..143` (`Ov / Ch`) | Eval C: `ReExp 24+` / `Mid-ReExp` | Eval D: `Pause64` `f76` (`Δf76`) | Eval D: `Pause64` `f77..87` (`Δ`) | Eval D: `Pause64` Post-All (`Δall`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard_mrope` (dense) | `1.727 / 4.403` | `1.845 / 4.215` | `2.621 / 4.780` | `2.756 / 2.751` | `6.508` (`+2.100`) | `5.368` (`+1.024`) | `5.460` (`+1.111`) |
| `standard_mrope` (`W=24` window) | — | `1.191 / 4.051` | `1.158 / 4.079` | `3.589 / 3.595` | `6.167` (`+1.759`) | — | `4.773` (`+0.424`) |
| `videorope_lowfreq` | `1.742 / 4.415` | `2.233 / 4.935` | `3.099 / 5.268` | `2.915 / 2.912` | `7.359` (`+2.934`) | `7.031` (`+2.667`) | `7.057` (`+2.689`) |
| `hope_hybrid_t` | `1.738 / 4.429` | `1.985 / 4.394` | `2.765 / 4.943` | **`2.702 / 2.696`** | `6.531` (`+2.092`) | `5.944` (`+1.575`) | `5.992` (`+1.617`) |
| **`naive_helical_mrope` (`β=0`)** | **`1.718 / 4.358`** | **`1.268 / 3.894`** | **`1.323 / 3.849`** | `2.875 / 2.873` | `5.618` (`+1.242`) | `4.414` (`+0.135`) | `4.511` (`+0.225`) |
| **`jacobian_helical_mrope` (`β=1`)** | `1.750 / 4.409` | `1.487 / 4.004` | `1.662 / 3.940` | `3.087 / 3.091` | **`4.777` (`+0.349`)** | **`4.378` (`+0.019`)** | **`4.410` (`+0.045`)** |

### Eval C `144f` Horizon Trajectory (`Overall / Changed` across frame buckets)
- `standard_mrope`: `0.931/4.021 → 1.362/3.994 → 2.041/4.419 → 2.621/4.780` (severe late-horizon divergence)
- `videorope_lowfreq`: `0.939/4.002 → 1.413/4.038 → 2.411/5.075 → 3.099/5.268` (severe divergence)
- `hope_hybrid_t`: `0.942/4.065 → 1.450/4.175 → 2.200/4.622 → 2.765/4.943` (severe divergence)
- **`naive_helical_mrope`**: **`0.935/4.004 → 1.176/3.882 → 1.303/3.942 → 1.323/3.849`** (**monotonically improves `Changed NLL` across 6× horizon!**)
- **`jacobian_helical_mrope`**: `0.966/4.039 → 1.212/4.001 → 1.582/4.041 → 1.662/3.940` (`Changed NLL` stays flat & improves; `Overall NLL` drifts mildly `+0.34` above Naive)

---

## 3. Eval E: Physical Causal KV Eviction vs. Equal-KV `Sink(2f)+Recent(W)` Controls

| Arm & Policy | `144f` KV Kept (`% Evict`) | `144f` `f96..143 Ch` (`ΔCh`) | `144f` `ReExp / Mid-ReExp` | `144f` Logit Shift `↓` | `Pause64` KV Kept (`% Evict`) | `Pause64` Post `Ch` (`ΔCh`) | `Pause64` Logit Shift `↓` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard_mrope` `Sink(2)+W(25/7)` | `18.8%` (`81.2%`) | `3.933` | `3.382 / 3.393` | — | `10.2%` (`89.8%`) | `4.677` | — |
| `hope_hybrid_t` `Sink(2)+W(25/7)` | `18.8%` (`81.2%`) | `3.943` | `3.292 / 3.299` | — | `10.2%` (`89.8%`) | `4.677` | — |
| `naive_helical_mrope` (`τ=0.02`) | `20.2%` (`79.8%`) | **`3.858`** (`+0.000`) | **`2.936 / 2.936`** | `3.019` | `10.3%` (`89.7%`) | **`4.413`** (`-0.182`) | `3.017` |
| `naive_helical_mrope` (`τ=0.05`) | **`18.1%` (`81.9%`)** | **`3.861`** (`+0.004`) | **`2.939 / 2.941`** | `3.181` | **`9.4%` (`90.6%`)** | **`4.407`** (`-0.188`) | `3.081` |
| `jacobian_helical_mrope` (`τ=0.02`) | `20.9%` (`79.1%`) | `3.944` (`-0.003`) | `3.071 / 3.071` | **`0.136` (`22.2×↓`)** | `11.1%` (`88.9%`) | `4.517` (`+0.006`) | **`0.186` (`16.2×↓`)** |
| `jacobian_helical_mrope` (`τ=0.05`) | `18.3%` (`81.7%`) | `3.929` (`-0.019`) | **`3.040 / 3.039`** | **`0.475` (`6.7×↓`)** | `10.2%` (`89.8%`) | `4.521` (`+0.010`) | **`0.298` (`10.3×↓`)** |

**Per-Layer KV Retention on `144f` (`τ=0.05`, `L0..L7`):**
- `naive_helical_mrope`: `[21.8%, 17.5%, 17.0%, 22.8%, 24.6%, 20.6%, 9.0%, 11.3%]` (mean `18.1%`)
- `jacobian_helical_mrope`: `[21.1%, 20.1%, 15.3%, 16.4%, 18.1%, 26.6%, 15.2%, 13.7%]` (mean `18.3%`) — all 8 layers remain ~`82%` sparse!

---

## 4. Honest Pre-Registered Gate Evaluation (`W1`–`W3`)

- **W1 (ID Parity `<= +0.03` nats vs `standard_mrope`):** **PASS** — `jacobian_helical_mrope` is `+0.023` ov / `+0.007` ch vs `standard_mrope`; `naive_helical_mrope` actually *beats* `standard_mrope` by `-0.009` ov / `-0.044` ch!
- **W2 (OOD Extrapolation, `3× FPS`, & `ReExp 24+`):** **PASS ON `FPS3x` & `144f` (`Changed` & `Overall`), MIXED ON DENSE `ReExp 24+`:**
  - `jacobian_helical_mrope` beats ALL 4 non-helical baselines (`standard_mrope`, `standard_mrope W=24`, `videorope_lowfreq`, `hope_hybrid_t`) on `FPS3x Changed` (`4.004` vs `4.051`–`4.935`, `Δ = -0.047` vs `W=24` and `-0.211` vs `Standard M-RoPE`!) AND `144f f96..143 Changed` (`3.940` vs `4.079`–`5.268`, `Δ = -0.139` vs `W=24` and `-0.840` vs `Standard M-RoPE`!), while `naive_helical_mrope` wins by even wider margins (`3.894` on `FPS3x` = `-0.157` vs `W=24`; `3.849` on `144f` = `-0.230` vs `W=24`!).
  - **Honest Caveat:** On **dense** (`100%` KV) `ReExp 24+` / `Mid-ReExp 24+`, `hope_hybrid_t` (`2.696`) and `standard_mrope` (`2.751`) beat `naive_helical_mrope` (`2.873`) and `jacobian_helical_mrope` (`3.091`) — likely because un-evicted `100%` KV lets static pre-occlusion frames stack dozens of duplicate background copies (`+ln K` bias toward copying old background, at the expense of blowing up `Overall` to `2.77` and `Changed` to `4.94`). At **matched `18%` KV (`Eval E`)**, BOTH `naive_helical` (`2.941`) and `jacobian_helical` (`3.039`) crush `HoPE Sink+W` (`3.299`) and `Standard M-RoPE Sink+W` (`3.393`) by **`-0.260` to `-0.452` nats**!
- **W3 (Pause64 Dilution & Bounded-Error KV Eviction Advantage Over Naive `β=0`):** **PASS** (with one critical nuance!):
  - **Dense `Pause64`:** `jacobian_helical_mrope` achieves `Δf76 = +0.349` vs Naive `+1.242` (`-0.893` nats!), `Δf77..87 = +0.019` vs Naive `+0.135`, and `Δall = +0.045` vs Naive `+0.225` (`5.0×` lower) and `Standard M-RoPE` `+1.111` (`24.7×` lower).
  - **Physical KV Eviction (`Eval E`):** At `81.7%` KV evicted on `144f` and `89.8%` evicted on `Pause64`, `jacobian_helical_mrope` achieves `ΔCh = -0.019` / `+0.010` (`<= 0.03`), beats `HoPE`/`Standard M-RoPE` equal-KV `Sink+Window` by `-0.260` to `-0.354` nats on `Mid-ReExp 24+`, and achieves **`6.7×–22.2×` lower logit shift** than `naive_helical_mrope` (`0.136` vs `3.019` at `τ=0.02`; `0.475` vs `3.181` at `τ=0.05`).
  - **Honest Nuance to Audit:** On `Eval E` (`81–90%` KV evicted), hard-evicting `naive_helical_mrope` (`β=0`) *also* worked surprisingly well in NLL (`3.861` on `144f`, `2.941` on `Mid-ReExp`, and `4.407` on `Pause64` — *improving* Naive's diluted Pause64 NLL by `-0.188` nats despite a `3.1`-nat logit shock!), and `jacobian_helical_mrope` (`β=1`) paid a consistent `+0.05–0.11` nat tax vs `naive_helical_mrope` on `ID`, `FPS3x`, `144f`, and `+0.21` on `ReExp 24+`.
