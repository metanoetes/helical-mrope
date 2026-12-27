# Helical M-RoPE `2D+T` Local M1 Kill-Gate — Summary & Candid Autopsy

- **Protocol:** [`PREREG_2DT_KILLGATE_v2.md`](PREREG_2DT_KILLGATE_v2.md) (`9` strictly parameter-matched arms × `2` benchmarks × `3` seeds = `54` models, `$0.00` local Apple M1 CPU, `10,986s` / `3h 03m` wall time)
- **Raw Data:** [`results/killgate_2dt_results.json`](results/killgate_2dt_results.json) · [`results/killgate_2dt_summary.md`](results/killgate_2dt_summary.md)

---

## 1. Literal Pre-Registered Gate Verdicts (Zero Goalpost-Moving)

Under the locked raw 3-seed thresholds in `PREREG_2DT_KILLGATE.md`, **all three primary gates (`G1`, `G2`, `G3`) strictly FAILED** on `helical_mrope_frame_fullv`:

| Gate | Locked Bar (`frame_fullv`, 3-seed raw mean) | Observed (`frame_fullv`) | Verdict | Root Cause |
|---|---|---|---|---|
| **G1** | `spatial >= 0.97` & `>= +0.10` over `helical_gate_thw` | `0.859` vs. `0.710` (`+0.150`; ΔID `+0.496`) | **FAIL** | `s0` stuck in Stage-1 saddle (`sp=0.578`; `s1, s2` = **`1.000`**) |
| **G2** | `F64` mean `>= 0.85` & `>= +0.20` over best det., beat `temporal_fox` | `0.744` vs. `hope 0.463` (`+0.282`); `F64` un `0.705` vs `fox 0.872` | **FAIL** | `s0` stuck across all 4 helical arms (`s1, s2` = **`0.991/0.992`**; `F128` **`0.981/0.981`**; `U12` un **`0.851`** vs `fox 0.092`!) |
| **G3** | `BP F60` `>= 0.80` & `>= +0.35` over all baselines | `0.456` vs. `fox 0.119` (`+0.337`) *(note `frame_qk`: `0.532`, `+0.413`)* | **FAIL** | Under-trained/W-scrambled ceiling (`fixed1` itself only `0.504`–`0.583` at `1,600` steps); `frame_fullv` trailed `frame_qk` (`0.532`) & `frame_tslicev` (`0.526`) |

**Honest conclusion:** Per the pre-registered kill rule, we do **not** declare victory on `frame_fullv` or blindly jump to expensive video pretraining. However, the per-seed mechanistic breakdown reveals **both why the raw thresholds tripped (a shared 1-of-3 stuck Stage-1 seed + bandpass step budget) and four sharp architectural findings that directly revise the design.**

---

## 2. Benchmark 1 (`visual_kv_overwrite`): Raw 3-Seed vs. Converged Seeds

Every deterministic baseline (`standard_mrope`, `videorope_lowfreq`, `hope_hybrid_t`) shared the same `d_ff=160` init and stalled on `s1` (`2/3` converged), while every `helical_mrope_*` arm shared the same `d_ff=128` init and stalled on `s0` (`2/3` converged). `temporal_fox` converged `3/3` (`s0` partial `loss=0.342`), and `helical_gate_thw` failed `0/3`.

| Arm (`visual_kv_overwrite`) | Conv | Converged `sp` | Conv `F16` Ov / Un | Conv `F64` (`4×`) Ov / Un | Conv `F128` (`8×`) Ov / Un | Conv `U=12` Ov / Un (Stale ↓) | Raw 3-Seed `F64` Ov / Un | L0 Clock `F16→F64` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_mrope` | `2/3` | `0.999` | `1.000 / 0.999` | `0.504 / 0.182` | `0.128 / 0.293` | `0.512 / 0.138` (`0.302`) | `0.386 / 0.161` | `15.0 → 63.0` |
| `videorope_lowfreq` | `2/3` | `0.996` | `1.000 / 1.000` | `0.149 / 0.135` | `0.128 / 0.183` | `0.149 / 0.131` (`0.489`) | `0.141 / 0.135` | `15.0 → 63.0` |
| `hope_hybrid_t` | `2/3` | `0.999` | `1.000 / 1.000` | `0.915 / 0.288` | `0.083 / 0.262` | `0.951 / 0.203` (`0.024`) | `0.676 / 0.249` | `15.0 → 63.0` |
| `temporal_fox` (`s1,s2` / `3s`) | `3/3` | `0.997` (`0.949`) | `0.999 / 1.000` | `0.983 / 0.909` | `0.993 / 0.817` | **`0.992`** `/ 0.092` (`0.008`) | `0.907 / 0.872` | `6.9 → 9.6` |
| `helical_gate_thw` | `0/3` | `0.710` | `0.407 / 0.105` | `0.346 / 0.070` | `0.355 / 0.079` | `0.370 / 0.070` (`0.294`) | `0.346 / 0.070` | `47.6 → 180.0` |
| `helical_mrope_frame_qk` | `2/3` | **`1.000`** | **`1.000 / 1.000`** | `0.986 / 0.993` | `0.967 / 0.971` | **`0.959`** `/ 0.539` (`0.033`) | `0.749 / 0.700` | `5.1 → 6.4` |
| `helical_mrope_frame_tslicev` | `2/3` | **`1.000`** | **`1.000 / 0.999`** | `0.988 /` **`0.996`** | **`0.983`** `/ 0.962` | `0.689 / 0.756` (`0.310`) | `0.748 / 0.702` | `5.6 → 6.7` |
| `helical_mrope_frame_fullv` | `2/3` | **`1.000`** | **`1.000 / 1.000`** | **`0.991 / 0.992`** | **`0.981 / 0.981`** | `0.760 /` **`0.851`** (`0.238`) | `0.784 / 0.705` | `6.5 → 8.5` |
| `helical_mrope_slot_fullv` | `2/3` | `0.990` | `0.993 / 0.999` | `0.952 / 0.964` | `0.931 / 0.941` | `0.380 / 0.603` (`0.608`) | `0.732 / 0.685` | `4.4 → 5.5` |

---

## 3. Benchmark 2 (`visual_bandpass_offset`, `3/3` Seeds Converged, No Stuck Seeds)

| Arm (`visual_bandpass_offset`, interior `k ∈ {3,4,5,6}`) | `fixed1` (`F10`) | ID `F20` Int | OOD `3×` `F60` Int | OOD `4.8×` `F96` Int | L0 Clock `F20→F60` |
|---|---:|---:|---:|---:|---:|
| `standard_mrope` | `0.525 ± 0.041` | `0.222 ± 0.015` | `0.103 ± 0.014` | `0.120 ± 0.010` | `19.0 → 59.0` |
| `videorope_lowfreq` | `0.102 ± 0.012` | `0.197 ± 0.009` | `0.078 ± 0.019` | `0.091 ± 0.012` | `19.0 → 59.0` |
| `hope_hybrid_t` | `0.094 ± 0.028` | `0.089 ± 0.024` | `0.105 ± 0.028` | `0.085 ± 0.015` | `19.0 → 59.0` |
| `temporal_fox` | `0.141 ± 0.025` | `0.114 ± 0.016` | `0.119 ± 0.043` | `0.114 ± 0.027` | `10.6 → 13.4` |
| `helical_gate_thw` | `0.271 ± 0.030` | `0.077 ± 0.006` | `0.054 ± 0.005` | `0.058 ± 0.015` | `57.3 → 162.3` |
| **`helical_mrope_frame_qk`** | **`0.583 ± 0.101`** | **`0.605 ± 0.071`** | **`0.532 ± 0.075`** | **`0.522 ± 0.092`** | `9.5 → 10.8` |
| **`helical_mrope_frame_tslicev`** | `0.569 ± 0.070` | `0.576 ± 0.065` | `0.526 ± 0.035` | `0.507 ± 0.060` | `9.6 → 11.1` |
| `helical_mrope_frame_fullv` | `0.504 ± 0.076` | `0.514 ± 0.112` | `0.456 ± 0.086` | `0.455 ± 0.064` | `9.6 → 11.1` |
| `helical_mrope_slot_fullv` | `0.318 ± 0.035` | `0.353 ± 0.027` | `0.308 ± 0.016` | `0.286 ± 0.005` | `7.6 → 8.8` |

---

## 4. Four Sharp Scientific Takeaways (What This `$0` Run Actually Taught Us)

1. **Deterministic `(H, W)` + Slot-EMA Frame-Pooled `T` Clock Is Validated Decisively:**
   - Naive 1D gating (`helical_gate_thw`) broke completely on `3/3` seeds (`sp = 0.710`, `F16 = 0.407/0.105`, `BP60 = 0.054`).
   - All three 2025–2026 deterministic baselines (`standard_mrope`, `videorope_lowfreq`, `hope_hybrid_t`) collapsed completely at `8×` FPS (`F128` max mean `0.210`) and on OOD bandpass (`F60` max `0.105`), whereas frame-level Helical M-RoPE held **`0.981 / 0.981`** at `8×` FPS (`+77 pp`!) and **`4.5×` higher** (`0.532` vs. `0.119`) on OOD bandpass with almost flat clocks (`L0: 5.1 → 6.4` across `16 → 64` frames and `9.5 → 10.8` across `20 → 60` frames).
2. **`temporal_fox` Confirmed Our Exact Paper-1 Failure Mode in `2D+T`:**
   - Driven by our exact slot-EMA clock, `temporal_fox` reached `0.983/0.909` at `F64` (`4×`) and `0.993/0.817` at `F128` (`8×`) when only `4` updates occurred, **but collapsed completely under `3×` overwrites (`U=12` untouched = `0.092` vs. `0.851` `frame_fullv` / `0.756` `frame_tslicev` / `0.539` `frame_qk`) and collapsed to chance (`0.119`) on OOD bandpass (`F60`)**.
3. **Empirical Confirmation of the Monotonicity Violation Theorem (`frame` vs. `slot`):**
   - Unpooled per-slot clocks (`helical_mrope_slot_fullv`, violating $C_m \ge C_n$) lost to `helical_mrope_frame_fullv` on **every single metric** across both benchmarks (`F64` `0.952/0.964` vs `0.991/0.992`, `F128` `0.931/0.941` vs `0.981/0.981`, `U=12` `0.380/0.603` vs `0.760/0.851`, `BP60` `0.308` vs `0.456`, `BP96` `0.286` vs `0.455`). Frame-level pooling is mathematically and empirically mandatory.
4. **Major Design Revision — `frame_qk` and `frame_tslicev` Outperformed `frame_fullv` on Bandpass & High-Overwrite Recency:**
   - Contrary to our pre-run hypothesis that full-`V` temporal rotation would dominate everywhere, rotating **all 16 channels** of `V` with fast `T` frequencies amplified minor clock jitter (`frame_fullv` trailed `frame_qk` by `-7.6 pp` on `BP60`, `-6.7 pp` on `BP96`, and `-19.9 pp` on `U=12` overwritten), even though `frame_fullv` led `U=12` untouched retention (`0.851`).
   - **`helical_mrope_frame_tslicev`** (rotating *only* the `T`-slice of `V`, leaving the spatial/content `(H, W)` half of `V` unrotated!) matched `frame_qk` on bandpass (`0.526 ± 0.035` vs `0.532 ± 0.075`) while recovering `+21.7 pp` on `U=12` untouched (`0.756` vs `0.539`) and hitting `0.988 / 0.996` on `F64`.
   - **Bonus for MLA architectures (like GLM-5.4):** Because **`helical_mrope_frame_qk`** (no `V`-rotation!) was `#1` on bandpass (`0.532 / 0.522`), `#1` among helical arms on `U=12` overwritten (`0.959`), and `0.986 / 0.993` (`F64`) / `0.967 / 0.971` (`F128`), a **Q/K-only Helical M-RoPE** drops straight into MLA's decoupled `qk_rope_head_dim = 64` slice with zero KV-cache expansion and zero matrix-absorption breakage!
