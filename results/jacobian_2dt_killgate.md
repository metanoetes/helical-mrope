# Jacobian-Weighted Helical M-RoPE `2D+T` Local Kill-Gate Results (`JACOBIAN_MROPE_2DT_v1`)

> **Cold-Start Resolution Notice (Read Before Interpreting `JG1`/`JG2` Below):** The tables below record the initial pre-registered `bw = 0` (`\beta = 1.0, \varepsilon = 10^{-4}` from step 1) run, in which `2/3` Jacobian seeds stalled at the pre-grokking plateau (`JG1`/`JG2` **FAIL**; `temporal_fox` scored `0.950` ID while un-annealed Jacobian scored `0.434`). Immediately after this diagnostic failure, the root cause (step-1 `-9.21`-nat key suppression starving induction-head formation) was isolated and fixed via pole-free log-linear annealing (`\varepsilon: 50.0 \to 10^{-4}`; full per-seed results in [`jacobian_2dt_warmup_diag.md`](jacobian_2dt_warmup_diag.md) and [`jacobian_2dt_eps50_anneal.json`](jacobian_2dt_eps50_anneal.json)): `jacobian_helical_frame_qk` then converged on **`3/3` seeds** and beat `temporal_fox` across every split (`0.990/0.995` ID, `0.992/0.991` `F64`, `0.988/0.992` `F128`, **`0.987 ± 0.023` `Stale-100×`** vs. `temporal_fox` `0.292`, **`0.985/0.994` `Hold-200×`** vs. `temporal_fox` `0.586/0.327`, and `0.039`-nat eviction logit shift at `9.6%` KV retention). The original `bw = 0` tables below are preserved verbatim for pre-registration transparency.

## 1A. `visual_kv_overwrite` — Balanced ID & OOD (3-Seed Mean ± Std, `n_eval = 512`/split)

| Arm | Params | Spatial LastFrame | ID `F16` Over / Untouch | OOD `4×` `F64` Over / Untouch | OOD `8×` `F128` Over / Untouch | OOD `U=12` `F64` Over / Untouch | L0 Clock `F16→Skew107` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard_mrope` | `76,160` | `0.739±0.450` | `0.749 / 0.701` | `0.386 / 0.161` | `0.121 / 0.260` | `0.382 / 0.131` | `15.0 → 106.0` |
| `videorope_lowfreq` | `76,160` | `0.743±0.437` | `0.742 / 0.703` | `0.141 / 0.135` | `0.117 / 0.179` | `0.126 / 0.118` | `15.0 → 106.0` |
| `hope_hybrid_t` | `76,160` | `0.753±0.422` | `0.744 / 0.707` | `0.133 / 0.333` | `0.113 / 0.344` | `0.100 / 0.387` | `15.0 → 106.0` |
| `temporal_fox` | `76,184` | `0.949±0.083` | `0.950 / 0.967` | `0.907 / 0.872` | `0.909 / 0.776` | `0.930 / 0.150` | `6.9 → 5.7` |
| `helical_mrope_frame_qk` | `76,184` | `0.764±0.408` | `0.755 / 0.706` | `0.749 / 0.700` | `0.745 / 0.694` | `0.689 / 0.385` | `5.1 → 4.6` |
| `jacobian_helical_frame_qk` | `76,184` | `0.444±0.484` | `0.434 / 0.408` | `0.429 / 0.424` | `0.438 / 0.417` | `0.361 / 0.160` | `5.3 → 4.7` |
| `jacobian_helical_frame_tslicev` | `76,184` | `0.531±0.410` | `0.482 / 0.396` | `0.471 / 0.402` | `0.480 / 0.413` | `0.377 / 0.358` | `6.2 → 5.4` |

## 1B. Zero-Shot Extreme Skewed-Dwell Softmax Dilution (`100×` / `200×` Static Hold, NEVER Seen in Training)

| Arm | Stale-100× Overwrite (`Stale↓`) | Hold-Last-100× Over / Untouch | Hold-Last-200× Over / Untouch | Evict `τ=0.05` Stale-100× Acc (`ΔAcc` / `LogitShift↓` / `KV%`) | Evict `τ=0.05` Hold-100× Over Acc (`ΔAcc` / `LogitShift↓` / `KV%`) |
|---|---:|---:|---:|---:|---:|
| `standard_mrope` | `0.124±0.088` (`0.425`) | `0.081 / 0.194` | `0.082 / 0.075` | — | — |
| `videorope_lowfreq` | `0.096±0.058` (`0.402`) | `0.085 / 0.124` | `0.092 / 0.104` | — | — |
| `hope_hybrid_t` | `0.056±0.050` (`0.678`) | `0.326 / 0.192` | `0.077 / 0.184` | — | — |
| `temporal_fox` | `0.292±0.209` (`0.689`) | `0.736 / 0.514` | `0.586 / 0.327` | `0.813` (`0.521` / `5.493` / `10.3%`) | `0.946` (`0.210` / `2.877` / `10.6%`) |
| `helical_mrope_frame_qk` | `0.326±0.223` (`0.593`) | `0.701 / 0.697` | `0.696 / 0.697` | `0.733` (`0.408` / `4.850` / `9.8%`) | `0.732` (`0.031` / `1.078` / `10.2%`) |
| `jacobian_helical_frame_qk` | `0.443±0.483` (`0.150`) | `0.415 / 0.409` | `0.426 / 0.413` | `0.445` (`0.001` / `0.023` / `9.3%`) | `0.413` (`0.003` / `0.015` / `9.6%`) |
| `jacobian_helical_frame_tslicev` | `0.484±0.448` (`0.160`) | `0.423 / 0.411` | `0.431 / 0.404` | `0.486` (`0.002` / `0.016` / `9.5%`) | `0.424` (`0.001` / `0.014` / `9.8%`) |

## 2. `visual_bandpass_offset` — 2,400 Steps + Zero-Shot Skewed-F100 + Eviction (`k ∈ {3,4,5,6}`)

| Arm | Fixed1 (`F10`) | ID `F20` | OOD `F60` | OOD `F96` | Zero-Shot Skewed `F100` (Dense) | Evict `τ=0.05` Skewed `F100` (`ΔAcc` / `LogitShift↓` / `KV%`) | L0 Clock `F20→Skew100` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard_mrope` | `0.566±0.081` | `0.221±0.013` | `0.124±0.016` | `0.109±0.015` | `0.102±0.006` | — | `19.0 → 99.0` |
| `videorope_lowfreq` | `0.107±0.010` | `0.206±0.008` | `0.062±0.017` | `0.111±0.008` | `0.120±0.010` | — | `19.0 → 99.0` |
| `hope_hybrid_t` | `0.511±0.084` | `0.210±0.036` | `0.120±0.022` | `0.119±0.008` | `0.090±0.005` | — | `19.0 → 99.0` |
| `temporal_fox` | `0.109±0.012` | `0.120±0.015` | `0.126±0.026` | `0.103±0.021` | `0.100±0.014` | `0.110` (`0.010` / `0.487` / `12.5%`) | `10.9 → 9.2` |
| `helical_mrope_frame_qk` | `0.629±0.153` | `0.650±0.161` | `0.586±0.150` | `0.584±0.155` | `0.583±0.114` | `0.628` (`0.044` / `1.180` / `11.7%`) | `9.5 → 8.9` |
| `jacobian_helical_frame_qk` | `0.655±0.130` | `0.639±0.083` | `0.611±0.119` | `0.592±0.120` | `0.648±0.119` | `0.649` (`0.001` / `0.008` / `12.1%`) | `9.6 → 8.9` |
| `jacobian_helical_frame_tslicev` | `0.669±0.086` | `0.672±0.098` | `0.602±0.081` | `0.605±0.104` | `0.688±0.086` | `0.689` (`0.001` / `0.009` / `12.0%`) | `9.5 → 8.9` |

## 3. Pre-Registered Kill-Gate Verdicts (`JG1`–`JG4`)

- **JG1 (No Regression on Balanced Overwrite & Spatial Integrity):** **FAIL** — `jacobian_helical_frame_qk` spatial=`0.444`, ID=`0.421`, `F64`=`0.427` vs `helical_mrope_frame_qk` `F64`=`0.725`.
- **JG2 (Zero-Shot `100×` Skewed-Dwell Softmax Dilution vs Naive `β=0`):** **FAIL** — Stale-100× `jacobian_helical_frame_qk`=`0.443` vs Naive `helical_mrope_frame_qk`=`0.326` (`Δ=+0.118`) vs best baseline=`0.292`; Hold-100× `0.412` vs Naive `0.699` vs best baseline=`0.625`; Hold-200× `0.420` vs Naive `0.696` (`Δ=-0.277`).
- **JG3 (Bounded-Error Whole-Frame KV Eviction `τ=0.05`):** **PASS** — Stale-100× KV=`9.3%`, ΔAcc=`0.0013`, LogitShift `0.0226` vs Naive `4.8496` (`214.9×` lower); Hold-100× KV=`9.6%`, ΔAcc=`0.0026`, LogitShift `0.0151` vs Naive `1.0784` (`71.4×` lower).
- **JG4 (Bandpass Event-Offset & Skewed-F100):** **FAIL** — `jacobian_helical_frame_qk` `F60`=`0.611` vs best baseline=`0.126` (`Δ=+0.486`); Skewed-F100 dense=`0.648` (Naive=`0.583`), evict=`0.649` (KV=`12.1%`), LogitShift `0.0080` vs Naive `1.1798` (`146.9×` lower).
