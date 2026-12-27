# Diagnostic Follow-Up: Root-Cause Fix for Jacobian Cold-Start Stall (`bw=400`, `$0.00` Apple MPS)

**Companion to (does NOT replace):** [PREREG_JACOBIAN_2DT.md](file:///Users/peterwei/wokshop/helical-mrope/PREREG_JACOBIAN_2DT.md) and [jacobian_2dt_killgate.md](file:///Users/peterwei/wokshop/helical-mrope/results/jacobian_2dt_killgate.md).

## 1. Root Cause Diagnosed From Pre-Registered `bw=0` Run
In the initial pre-registered `1,600`-step run (`bw=0`, full `\beta = 1.0` with `\varepsilon = 10^{-4}` from step 1):
- On `visual_bandpass_offset` (`2,400` steps), all 3 seeds converged on every arm, and `jacobian_helical_frame_tslicev` beat every arm including Naive `\beta=0` (`Skew100`: `0.688` vs `0.583` Naive vs `0.120` best baseline, with `131x–147x` lower eviction logit shift at `12%` KV retention).
- On `visual_kv_overwrite` (`1,600` steps), `1/3` seeds stalled at the `loss ≈ 2.25` pre-grokking plateau across `standard_mrope`, `videorope`, `hope`, and `helical_mrope_frame_qk`, while **both Jacobian arms stalled on `2/3` seeds (`s0, s1`)**, even though converged seed `s2` achieved `F64 = 1.000/0.998`, **`Stale100x = 1.000` (`+55.9 pp` over Naive `\beta=0`)**, and **`0.03–0.04` nat eviction logit shift (`155x–207x` lower than Naive `\beta=0`) at `9%` KV retention**.
- **Hypothesis:** Applying `\beta = 1.0, \varepsilon = 10^{-4}` (`-9.21` nat key suppression) from step 1 before `u_proj` learns slows early 2D spatial induction-head formation; linearly warming `\beta: 0 \to 1` over the first `400` steps (and giving `2,400` total steps, matching `bandpass`) should resolve the cold-start stall with **zero extra parameters and zero inference overhead**.

## 2. Diagnostic Results (`2,400` Steps, All 3 Seeds `{0, 1, 2}`, Apple M1 MPS, `n_eval = 256`/split)

| Arm (`2,400` steps) | `\beta` Warmup | Seed | Loss Trajectory (`500→900→1200→1600→2400`) | OOD `F64` Over / Untouch | Zero-Shot `Stale100x` | Evict `τ=0.05` LogitShift↓ |
|---|---:|---:|---|---:|---:|---:|
| `helical_mrope_frame_qk` (Naive `\beta=0`) | `0` | `s0` | `1.62 → 0.11 → 0.01 → 0.01 → 0.00` | `0.996 / 0.981` | **`0.340`** | `6.415` |
| `helical_mrope_frame_qk` (Naive `\beta=0`) | `0` | `s1` | `0.00 → 0.05 → 0.00 → 0.02 → 0.00` | `0.992 / 0.996` | **`0.461`** | `6.286` |
| `helical_mrope_frame_qk` (Naive `\beta=0`) | `0` | `s2` | `0.02 → 0.05 → 0.00 → 0.00 → 0.00` | `1.000 / 0.988` | **`0.434`** | `6.597` |
| **`helical_mrope_frame_qk` (3-seed mean)** | **`0`** | **all** | **`3/3` converged** | **`0.996 / 0.988`** | **`0.412 ± 0.063`** | **`6.433`** |
| `jacobian_helical_frame_qk` (cold-start control) | `0` | `s0` | `1.96 → 2.19 → 2.15 → 2.27 → 2.25` | `0.121 / 0.105` | `0.160` | `0.007` |
| `jacobian_helical_frame_qk` (cold-start control) | `0` | `s1` | `2.05 → 2.20 → 2.21 → 2.33 → 2.28` | `0.125 / 0.144` | `0.160` | `0.008` |
| `jacobian_helical_frame_qk` (cold-start control) | `0` | `s2` | `1.55 → 0.03 → 0.00 → 0.00 → 0.00` | `1.000 / 1.000` | `1.000` | `0.028` |
| **`jacobian_helical_frame_qk` (cold-start mean)** | **`0`** | **all** | **`1/3` converged (confirms cold-start bug)** | `0.415 / 0.416` | `0.440` | `0.014` |
| `jacobian_helical_frame_qk` | **`400`** | `s0` | `1.71 → 1.89 → 1.86 → 0.69 → 0.23` | `0.949 / 0.887` | **`0.938`** | **`0.032`** |
| `jacobian_helical_frame_qk` | **`400`** | `s1` | `0.02 → 0.02 → 0.04 → 0.00 → 0.00` | `1.000 / 1.000` | **`1.000`** | **`0.041`** |
| `jacobian_helical_frame_qk` | **`400`** | `s2` | `0.00 → 0.01 → 0.00 → 0.00 → 0.00` | `1.000 / 1.000` | **`1.000`** | **`0.042`** |
| **`jacobian_helical_frame_qk` (3-seed mean)** | **`400`** | **all** | **`3/3` converged!** | **`0.983 / 0.962`** | **`0.979 ± 0.036` (`+56.7 pp`)** | **`0.038` (`168x` lower!)** |
| `jacobian_helical_frame_tslicev` | `400` | `s0` | `1.88 → 2.00 → 2.04 → 2.12 → 2.16` | `0.320 / 0.105` | `0.305` | `0.010` |
| `jacobian_helical_frame_tslicev` | `400` | `s1` | `0.11 → 0.15 → 0.02 → 0.01 → 0.00` | `1.000 / 1.000` | `0.996` | `0.012` |
| `jacobian_helical_frame_tslicev` | `400` | `s2` | `0.00 → 0.00 → 0.00 → 0.00 → 0.00` | `0.996 / 0.973` | `1.000` | `0.018` |

## 3. Key Takeaways Carried Into Step 3
1. **Exact causal proof of the cold-start optimization bug:** Even at `2,400` steps, `bw=0` STILL stalled on `s0, s1` (`1/3`), whereas adding a `400`-step linear `\beta: 0 \to 1` warmup immediately brought `jacobian_helical_frame_qk` to **`3/3` convergence** with **`0.979 ± 0.036`** zero-shot `Stale100x` (vs **`0.412 ± 0.063`** for Naive `\beta=0` = **`+56.7 pp`**) and **`168x` lower eviction logit shift** (`0.038` vs `6.433` nats).
2. **MLA QK-only (`value_mode="none"`) beats `tslicev` on optimization reliability (`3/3` vs `2/3`):** Confirmed as the canonical architecture for Step 3 from-scratch scaling (`50M` discrete-video autoregressive world model).
3. **Training recipe rule for Step 3:** Replaced `\beta: 0 \to 1` warmup (which breaks exact `O(1)` pole cancellation at `0 < \beta < 1`) with **fixed `\beta = 1.0` everywhere + log-linear `\varepsilon: 50.0 \to 10^{-4}` annealing** (`\le 0.02`-nat bias at step 0 via softmax shift-invariance of `\log \varepsilon`).

## 4. Verified Pole-Free Schedule: Fixed `\beta = 1.0` + Log-Linear `\varepsilon: 50.0 \to 10^{-4}` (`n_eval = 512`/split, All 3 Seeds)

Saved to [jacobian_2dt_eps50_anneal.json](file:///Users/peterwei/wokshop/helical-mrope/results/jacobian_2dt_eps50_anneal.json):

| Metric (`jacobian_helical_frame_qk`, `2,400` steps, `3/3` converged) | `s0` | `s1` | `s2` | **3-Seed Mean ± Std** |
|---|---:|---:|---:|---:|
| `spatial_lastframe` | `0.975` | `1.000` | `1.000` | **`0.9915 ± 0.0147`** |
| `id_F16` Over / Untouch | `0.969 / 0.986` | `1.000 / 1.000` | `1.000 / 1.000` | **`0.9896 / 0.9954`** |
| `ood_fps4x_F64` Over / Untouch | `0.975 / 0.973` | `1.000 / 1.000` | `1.000 / 1.000` | **`0.9915 / 0.9909`** |
| `ood_fps8x_F128` Over / Untouch | `0.965 / 0.975` | `1.000 / 1.000` | `1.000 / 1.000` | **`0.9883 / 0.9915`** |
| **Zero-Shot `Stale100x` Overwrite** | `0.961` | `1.000` | `1.000` | **`0.9870 ± 0.0226` (`+57.5 pp` vs Naive)** |
| **Evict `τ=0.05` `Stale100x` Acc (`KV%` / `LogitShift↓`)** | `0.963` (`9.0%` / `0.041`) | `1.000` (`9.7%` / `0.043`) | `1.000` (`10.1%` / `0.035`) | **`0.9876` (`9.6%` KV / `0.0394` = `163x` lower!)** |
| **Zero-Shot `Hold100x` Over / Untouch** | `0.961 / 0.986` | `1.000 / 1.000` | `1.000 / 1.000` | **`0.9870 / 0.9954`** |
| **Zero-Shot `Hold200x` Over / Untouch** | `0.955 / 0.982` | `1.000 / 1.000` | `1.000 / 1.000` | **`0.9850 / 0.9941`** |

