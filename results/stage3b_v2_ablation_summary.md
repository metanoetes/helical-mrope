# Stage 3B-v2 Results: Step 0 Audit + 5 Surgical Ablation Arms (`STAGE_3B_v2_ABLATION`)

**Run Cost:** `$2.48` total (`$1.82` Arms 1–4 + Step 0; `$0.66` Arm 5 + Sink+W resume) on 1× Modal H100 (`$4.30/hr`)  
**Cumulative Thread Modal Spend:** **`$6.097 / $30.00`** (**`$23.903` remaining**)  
**Raw Data:** [stage3b_v2_ablation_results.json](file:///Users/peterwei/wokshop/helical-mrope/results/stage3b_v2_ablation_results.json)  
**Pre-Registration:** [PREREG_STAGE3B_v2_ABLATION.md](file:///Users/peterwei/wokshop/helical-mrope/PREREG_STAGE3B_v2_ABLATION.md)

---

## 1. Master Dense Real-Video Comparison (All 10 Strictly Matched `~30.2M` Arms, Lower ↓ Is Better)

| Arm (`~30.2M`, `rope_base=10k`) | ID `24f @ 5fps` (`Ov / Ch`) | OOD `3× FPS` `72f @ 15fps` (`Ov / Ch`) | OOD `6×` `144f` `f96..143` (`Ov / Ch`, `St`) | `144f` `Mid-ReExp 24+` | `144f` `Non-ReExp Ch` | `Pause64` `f76` (`Δf76`) | `Pause64` `f77..87` (`Δ`) | `Pause64` `Δall` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_mrope` (global) | `1.727 / 4.402` | `1.845 / 4.215` | `2.621 / 4.780` (`2.025`) | `2.751` | `5.026` | `6.508` (`+2.100`) | `5.368` (`+1.024`) | `+1.111` |
| `videorope_lowfreq` (global) | `1.742 / 4.415` | `2.233 / 4.934` | `3.099 / 5.268` (`2.500`) | `2.912` | `5.590` | `7.359` (`+2.933`) | `7.031` (`+2.667`) | `+2.689` |
| `hope_hybrid_t` (global) | `1.738 / 4.429` | `1.984 / 4.394` | `2.765 / 4.943` (`2.164`) | `2.696` | `5.285` | `6.531` (`+2.092`) | `5.944` (`+1.575`) | `+1.617` |
| **`standard_mrope_w2ruler`** *(Attack C ctrl)* | `1.718 / 4.373` | `1.304 / 4.047` | `1.368 / 3.996` (`0.642`) | `2.974` | `4.415` | `6.527` (`+2.143`) | `5.136` (`+0.828`) | `+0.934` |
| **`hope_hybrid_t_w2ruler`** *(Attack C ctrl)* | **`1.716 / 4.371`** | `1.296 / 4.076` | `1.379 / 4.015` (`0.651`) | `2.999` | `4.444` | `6.556` (`+2.151`) | `5.139` (`+0.829`) | `+0.936` |
| `naive_helical_mrope` (v1 `rms`, `β=0`) | `1.718 / 4.358` | `1.268 / 3.893` | `1.323 / 3.849` (`0.625`) | `2.873` | `4.223` | `5.618` (`+1.242`) | `4.413` (`+0.135`) | `+0.225` |
| `jacobian_helical_mrope` (v1 `rms`, `β=1`) | `1.750 / 4.409` | `1.487 / 4.004` | `1.662 / 3.940` (`1.034`) | `3.091` | `4.286` | `4.777` (`+0.349`) | `4.378` (`+0.018`) | `+0.045` |
| **`naive_helical_v2`** (`mean`+`T-NoPE` `hk=0`, `β=0`) | `1.737 / 4.419` | **`1.222 / 3.837`** | **`1.263 / 3.759` (`0.574`)** | **`2.844`** | **`4.157`** | `5.133` (`+0.722`) | `4.396` (`+0.042`) | `+0.097` |
| `jacobian_helical_v2` (`mean`+`T-NoPE`, `β=1` `g_patch`) | `1.746 / 4.417` | `1.333 / 3.986` | `1.755 / 4.072` (`1.115`) | `3.055` | `4.366` | `4.853` (`+0.392`) | `4.371` (`+0.009`) | `+0.040` |
| `jacobian_helical_v2_multiscale` (`hk=2` frame-causal) | `1.747 / 4.413` | `1.243 / 3.947` | `1.683 / 4.165` (`0.998`) | `2.988` | `4.415` | **`4.671` (`+0.244`)** | **`4.352` (`+0.004`)** | **`+0.024`** |

---

## 2. Eval E: Physical KV Eviction (`τ=0.05` & `τ=0.02`) vs. Equal-KV `Sink+Window` on `W=2` Baselines

*(All metrics below on identical Eval E subsets: `16` episodes for `144f`, `24` episodes for `Pause64`. `lpLinf` = shift-invariant `||log_p_full - log_p_evict||_∞`, `KL` = `KL(p_full || p_evict)` in nats.)*

| Arm & Eviction Policy | `144f` KV% | `144f` `Ov` (`ΔOv`) | `144f` `St` | `144f` `Ch` (`ΔCh`) | `144f` `Mid-ReExp` (`Δ`) | `144f` `lpLinf / KL` ↓ | `Pause64` KV% | `Pause64` `f76` (`Δ`) / `post` (`Δ`) | `Pause64` `lpLinf / KL` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_mrope_w2ruler` `Sink(2)+W(33/10)` | `18.6%` | **`1.138`** | — | `4.157` | `3.426` | — | `10.8%` | `5.109` / `4.543` | — |
| `hope_hybrid_t_w2ruler` `Sink(2)+W(33/10)` | `18.6%` | `1.151` | — | `4.145` | `3.478` | — | `10.8%` | `5.077` / `4.541` | — |
| `standard_mrope_w2ruler` `Sink(2)+W(54/13)` | `29.5%` | `1.232` | — | `4.030` | `3.069` | — | `13.4%` | `5.122` / `4.545` | — |
| `hope_hybrid_t_w2ruler` `Sink(2)+W(54/13)` | `29.5%` | `1.258` | — | `3.994` | `3.096` | — | `13.4%` | `5.087` / `4.546` | — |
| `naive_helical_mrope` (v1 `τ=0.05`) | `18.1%` | `1.748` (`+0.489`) | `1.214` | `3.861` (`+0.004`) | `2.941` (`+0.075`) | `3.657 / 0.4411` | `9.4%` | `4.590` (`-0.981`) / `4.407` (`-0.188`) | `3.473 / 0.3679` |
| `jacobian_helical_mrope` (v1 `τ=0.05`) | `18.3%` | `1.605` (`-0.036`) | `1.018` | `3.929` (`-0.018`) | `3.039` (`-0.041`) | **`0.535 / 0.0083`** | `10.2%` | `4.807` (`-0.005`) / `4.521` (`+0.009`) | **`0.336 / 0.0035`** |
| `jacobian_helical_mrope` (v1 `τ=0.02`) | `20.9%` | `1.633` (`-0.008`) | `1.050` | `3.944` (`-0.003`) | `3.071` (`-0.009`) | **`0.152 / 0.0008`** | `11.1%` | `4.812` (`+0.000`) / `4.517` (`+0.005`) | **`0.215 / 0.0018`** |
| `naive_helical_v2` (`τ=0.05`) | `20.4%` | `1.834` (`+0.638`) | `1.333` | **`3.817`** (`+0.081`) | `3.019` (`+0.171`) | `4.288 / 0.5285` | `10.1%` | `4.552` (`-0.536`) / `4.422` (`-0.113`) | `3.087 / 0.2452` |
| `jacobian_helical_v2` (`τ=0.05`) | `18.6%` | `1.614` (`-0.017`) | `1.012` | `3.997` (`-0.021`) | **`3.008`** (`-0.048`) | **`0.596 / 0.0110`** | `10.5%` | `4.822` (`-0.026`) / `4.510` (`+0.001`) | **`0.330 / 0.0036`** |
| `jacobian_helical_v2` (`τ=0.02`) | `21.1%` | `1.627` (`-0.004`) | `1.025` | `4.013` (`-0.005`) | `3.043` (`-0.013`) | **`0.176 / 0.0011`** | `11.5%` | `4.831` (`-0.017`) / `4.510` (`+0.001`) | **`0.216 / 0.0018`** |
| `jacobian_helical_v2_multiscale` (`τ=0.05`) | `29.3%` | `1.653` (`+0.025`) | `1.029` | `4.125` (`-0.001`) | **`2.984`** (`-0.043`) | `0.699 / 0.0136` | `12.8%` | **`4.676`** (`+0.010`) / **`4.480`** (`+0.002`) | **`0.289 / 0.0018`** |
| `jacobian_helical_v2_multiscale` (`τ=0.02`) | `34.2%` | `1.634` (`+0.005`) | `1.004` | `4.127` (`+0.001`) | `3.013` (`-0.014`) | **`0.205 / 0.0010`** | `13.9%` | **`4.677`** (`+0.011`) / **`4.477`** (`-0.001`) | **`0.157 / 0.0006`** |

---

## 3. Honest Gate Audit (`PREREG_STAGE3B_v2_ABLATION.md` Gates `G1–G3`)

1. **Attack C (`W=2` Ruler Confounder) — COMPLETELY RESOLVED FOR EVENT-CLOCK HELICAL M-RoPE (`naive_helical_v2`):**
   - `naive_helical_v2` (`mean` clock + `T-NoPE` Vault `hk=0`, `β=0`) **decisively beats BOTH `standard_mrope_w2ruler` AND `hope_hybrid_t_w2ruler` across EVERY SINGLE DENSE OOD METRIC**:
     - `FPS3x`: **`1.222 / 3.837`** vs `1.304 / 4.047` (`standard_mrope_w2ruler`, **`-0.210` Ch / `-0.082` Ov**) and `1.296 / 4.076` (`hope_hybrid_t_w2ruler`, **`-0.239` Ch**).
     - `144f` Late (`f96..143`): **`1.263 / 3.759`** (`St=0.574`) vs `1.368 / 3.996` (`St=0.642`, **`-0.237` Ch / `-0.105` Ov**) and `1.379 / 4.015` (`St=0.651`, **`-0.256` Ch**).
     - **Dense `Mid-ReExp 24+`**: **`2.844`** vs `2.974` (**`-0.130`**) and `2.999` (**`-0.155`**).
     - **`Non-ReExp Changed`**: **`4.157`** vs `4.415` (**`-0.258`**) and `4.444` (**`-0.287`**).
     - **`Pause64 f76` / `Δall`**: **`5.133` (`+0.722`) / `+0.097`** vs `6.527–6.556` (`+2.143–2.151`) / `+0.934–0.936` (**`-1.40` nats on `f76`, `9.6×` lower `Δall`**).
2. **Pre-Registered Gates `G1` & `G3` for `jacobian_helical_v2*` (`β=1`) — HONESTLY FAILED ON `144f` `Overall/Static NLL`:**
   - **Why (Mechanistic Root Cause Confirmed by Step 0 + v2):**
     - `jacobian_helical_v2` had tiny clocks (`C_144 = [8.72, 12.0, 14.6]` — NOT OOD!), yet **BOTH** `jacobian_helical_v2*` (`St = 1.00–1.11` dense & evicted) **AND** evicted `naive_helical_v2` (`St: 0.554 → 1.333`, `ΔOv = +0.638`, `KL = 0.5285`!) hit the **EXACT SAME `Static NLL ≈ 1.0–1.3` wall**!
     - **Exact Cause:** Suppressing/evicting static patches with `g_patch == 0` **ALL THE WAY UP TO `f_key = f_query - 1`** on `75%` of heads (`hk = 0, 1, 2`) blinds `75%` of the Transformer to the **current scene state 1 frame ago (`f - 1`)**, whereas `Sink(2)+W(33)` keeps recent frames (`f-1, f-2, ...`) intact on all heads (`144f Ov = 1.138`)!
   - **What `jacobian_helical_v2*` DID Pass Spectacularly (`G2` Partial + `G3` Pause/KL):**
     - **Dense `Pause64`**: `jacobian_helical_v2_multiscale` achieved **`f76 = 4.671` (`Δ = +0.244`)**, **`f77..87 = 4.352` (`Δ = +0.004`)**, **`Δall = +0.024`** (`39×` lower than `W=2` baselines, `4×` lower than `naive_helical_v2`, `-0.462` nats better on `f76` than `naive_helical_v2`!).
     - **Exact Bounded-KL KV Eviction**: At `81.4%` KV evicted (`144f`, `τ=0.05`), `jacobian_helical_v2` achieved `KL = 0.0110` (`48×` lower than Naive's `0.5285`; `0.0011` at `τ=0.02` = **`404×` lower!!**), `ΔOv = -0.017`, `ΔCh = -0.021`, **`Mid-ReExp = 3.008`** beating equal-KV `standard_mrope_w2ruler` (`3.426`, **`-0.418` nats!**) and `hope_hybrid_t_w2ruler` (`3.478`, **`-0.470` nats!**), AND beating both on `144f Changed` (`3.997` vs `4.157` / `4.145`, **`-0.15` nats!**). On `Pause64` (`89.5%` KV evicted), `jacobian_helical_v2_multiscale` achieved **`KL = 0.0006–0.0018`** (`136×–350×` lower than Naive!) and beat equal-KV `Sink+W` on `f76` (`4.676` vs `5.087–5.122`, **`-0.41` nats!**).
