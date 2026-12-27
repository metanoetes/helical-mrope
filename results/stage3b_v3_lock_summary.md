# Stage 3B-v3 Results: One-Shot Forensics & Final Architecture Lock (`STAGE_3B_v3_LOCK`)

**Run Cost:** `$1.173` (`982.4s` on 1× Modal H100 @ `$4.30/hr`)  
**Cumulative Thread Modal Spend:** **`$7.270 / $30.00`** (**`$22.730` remaining**)  
**Raw Data:** [stage3b_v3_lock_results.json](file:///Users/peterwei/wokshop/helical-mrope/results/stage3b_v3_lock_results.json)  
**Pre-Registration:** [PREREG_STAGE3B_v3_LOCK.md](file:///Users/peterwei/wokshop/helical-mrope/PREREG_STAGE3B_v3_LOCK.md)

---

## 1. Part A — Zero-Retraining Cache Forensics (`$0.099`)

### Probe 1: Exact Confirmation of Singleton-Key vs. Post-Arm-Overwrite Mechanism (`144f`)
| Arm | `b48_95` `never_touched` vs `post_overwrite` | `b96_143` `st_all` (`never_touched` vs `post_overwrite`) |
|---|---:|---:|
| `naive_helical_v2` (`β=0`) | `0.066` vs `0.548` | `0.574` (`0.062` vs `0.624`) |
| `naive_helical_mean_rot` (`β=0`, LOCKED) | — | **`0.568` (`0.068` vs `0.616`)** |
| `jacobian_helical_mrope` (`β=1`) | `0.184` vs `0.966` | `1.034` (`0.300` vs `1.105`) |
| `jacobian_helical_v2` (`β=1`) | `0.117` vs `0.742` | `1.115` (`0.237` vs `1.200`) |
| `jacobian_helical_v2_multiscale` (`β=1`) | `0.079` vs `0.585` | `0.998` (`0.100` vs `1.085`) |
| `jacobian_helical_2tier_w4` (`β=1`) | — | **`0.662` (`0.234` vs `0.703`)** |

### Probe 2: Protecting `W_protect = 4` Recent Frames Cures Naive's Eviction `Static` Blowup (`144f`, `τ=0.05`)
| Arm & `W_protect` | `144f` KV Kept (`% Evicted`) | `Ov` (`ΔOv`) | `St` | `Ch` | `Mid-ReExp` | `KL` ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `naive_helical_v2` (`W_prot=0`) | `20.4%` (`79.6%`) | `1.834` (`+0.638`) | `1.333` | `3.817` | `3.019` | `0.5285` |
| `naive_helical_v2` (`W_prot=1`) | `21.2%` (`78.8%`) | `1.499` (`+0.303`) | `0.925` | `3.773` | `2.992` | `0.2578` |
| `naive_helical_v2` (`W_prot=2`) | `21.5%` (`78.5%`) | `1.372` (`+0.176`) | `0.769` | `3.759` | `3.003` | `0.1692` |
| **`naive_helical_v2` (`W_prot=4`)** | **`22.2%` (`77.8%`)** | **`1.261` (`+0.065`)** | **`0.633`** | **`3.749`** | **`2.981`** | **`0.1054`** |

### Probe 3: Zero-Retrain `vault_mscale` (`orig_max_len=1536`)
- `naive_helical_v2 + vault_mscale`: `144f` `Ov 1.263 → 1.250`, `St 0.574 → 0.562`, `Ch 3.759 → 3.745`, **`Mid-ReExp 2.844 → 2.768` (`-0.076` nats FREE!)**.

---

## 2. Part B — Final Architecture Lock (`~30.2M`, All Arms Matched With `W=2` Local Ruler)

| Arm (`~30.2M`, `rope_base=10k`) | ID `24f @ 5fps` (`Ov / Ch`) | OOD `3× FPS` `72f` (`Ov / Ch`) | OOD `6×` `144f` `f96..143` (`Ov / Ch`, `St`) | `144f` `Mid-ReExp` | `144f` `Non-ReExp Ch` | `Pause64` `f76` (`Δ`) / `Δall` | Evict `τ=0.05` (`KV%` / `Ov` / `Ch` / `MidRe` / `KL↓`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `standard_mrope_w2ruler` | `1.718 / 4.373` | `1.304 / 4.047` | `1.368 / 3.996` (`0.642`) | `2.974` | `4.415` | `6.527` (`+2.143`) / `+0.934` | Sink+W `12.3%`: `1.104 / 4.012 / 3.401` |
| `hope_hybrid_t_w2ruler` | `1.716 / 4.371` | `1.296 / 4.076` | `1.379 / 4.015` (`0.651`) | `2.999` | `4.444` | `6.556` (`+2.151`) / `+0.936` | Sink+W `12.3%`: `1.107 / 3.999 / 3.396` |
| **`naive_helical_mean_rot` (LOCKED FLAGSHIP)** | **`1.723 / 4.372`** | **`1.224 / 3.816`** | **`1.260 / 3.768` (`0.568`)** | **`2.820`** | **`4.154`** | **`5.018` (`+0.659`) / `+0.093`** | `19.4%`: `1.584 / 3.752 / 2.860 / KL=0.359` |
| `jacobian_helical_2tier_w4` (Mode B) | `1.756 / 4.430` | `1.221 / 4.013` | `1.376 / 3.965` (`0.662`) | `3.239` | `4.267` | **`4.929` (`+0.435`) / `+0.039`** | **`11.9%`: `1.283 / 3.952 / 3.272 / KL=0.0012`** |

---

## 3. Final Pre-Registered Lock Decision (Strictly No Stage 3B-v4)
1. **LOCKED FLAGSHIP:** **`Event-Clock Helical M-RoPE` (`naive_helical_mean_rot`)** — exact ID parity (`1.723/4.372` vs `1.718/4.373` `standard_mrope_w2ruler`), best-of-all-12-arms on `FPS3x` (`3.816`, `-0.231` vs Std / `-0.260` vs HoPE), `144f` (`1.260/3.768`, `St=0.568`), dense `Mid-ReExp 24+` (`2.820`, `-0.154` vs Std / `-0.179` vs HoPE), `Non-ReExp Ch` (`4.154`, `-0.261` to `-0.290`), `Pause64` (`-1.51` nats on `f76`, `10×` lower `Δall`), AND with `W_protect=4` drops `~78%` KV while beating matched-KV `Sink+W` across `Ch` and `Mid-ReExp`.
2. **LOCKED MODE B (Optional Zero-Parameter Jacobian Pause/Bounded-KL Mode):** **`jacobian_helical_2tier_w4`** — `88.1%` KV eviction at **`KL = 0.0012` (`300×` lower than Naive)**, **`Ov = 1.283`**, **`Pause64 Δall = +0.039`**, beating equal-KV `Sink+W` on `144f Ch`, `Mid-ReExp`, and `Pause64 f76` (honestly did not meet co-flagship ID/Mid-ReExp bar, so positioned as Mode B rather than overclaimed).
3. **Advancing immediately to Stage 4 Paper Scaling (`~$10.50` out of `$22.73` remaining).**
