# Helical M-RoPE `2D+T` Local M1 Kill-Gate Results (`HELICAL_MROPE_2DT_v1.1`)

## 1. `visual_kv_overwrite` (3-Seed Mean ± Std, `n_eval = 512`/split)

| Arm | Params | Spatial LastFrame | ID `F16` Over / Untouch | OOD `4×` `F64` Over / Untouch (Stale ↓) | OOD `8×` `F128` Over / Untouch | OOD `U=12` `F64` Over / Untouch | L0 Clock `F16→F64` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard_mrope` | `78,464` | `0.047 ± 0.000` | `0.031 / 0.035` | `0.062±0.000 / 0.039±0.000` (`0.051`) | `0.062 / 0.027` | `0.023 / 0.027` | `15.0 → 63.0` |

## 2. `visual_bandpass_offset` (3-Seed Mean ± Std, Interior `k ∈ {3,4,5,6}`, `n_eval = 512`)

| Arm | Params | Fixed Dwell=1 (`F10`) | ID `F20` Interior | OOD `3×` `F60` Interior | OOD `4.8×` `F96` Interior | L0 Clock `F20→F60` |
|---|---:|---:|---:|---:|---:|---:|
| `standard_mrope` | `76,800` | `0.090 ± 0.000` | `0.078 ± 0.000` | `0.090 ± 0.000` | `0.078 ± 0.000` | `19.0 → 59.0` |

## 3. Pre-Registered Kill-Gate Verdicts (`G1`–`G4`)

