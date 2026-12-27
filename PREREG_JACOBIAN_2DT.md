# Pre-Registration: Jacobian-Weighted Helical M-RoPE `2D+T` Local Kill-Gate (`JACOBIAN_MROPE_2DT_v1`)

**Status:** LOCKED BEFORE EXECUTION  
**Budget:** `$0.00` (Local Apple M1 CPU)  
**Scope:** `/Users/peterwei/wokshop/helical-mrope/` only.

---

## 1. Theoretical Hypothesis & What Is Being Tested

Our Fresh Neon Area-Chair audit of Step M0 (`CLOSURE_M0_VLM_PAUSE.md`) identified a genuine mathematical flaw in naive (`beta = 0`) Helical M-RoPE:
- Freezing `Delta C = 0` on static idle frames prevents temporal rotary phase wrap-around, **but leaves `K` duplicate idle keys un-decayed in the softmax denominator**, inflating their combined mass by `+ln(K)` (`+4.605` nats for a `100x` static hold) and requiring `100%` KV cache retention.
- Reparameterizing continuous-time attention from wall-clock `dt` to event-clock `dC(tau) = g(tau) dtau` requires the **exact Riemannian change-of-variables Jacobian measure** `b_n = +1.0 * log(g_n + eps)` (`eps = 1e-4`), which:
  1. Absorbs **for free** into the existing 4 Dekker double-`bf16` channels (`z_k = (lambda_k C_n + b_n) * z_scale`, `z_q = lambda_k C_m * z_scale`) with **zero extra parameters, zero extra head dimensions, zero extra FLOPs**, and unmodified `is_causal=True` FlashAttention.
  2. Is the **unique** exact `K`-subframe reparameterization-invariant exponent (`sum_{i=1}^K (g/K)^beta = K^{1-beta} g^beta = g <=> beta = 1`).
  3. Exhibits **exact `1/(g + eps)` gradient-pole cancellation** as `g -> 0`, keeping `dL/dg_n = O(1)` smooth all the way down to `g = 0` at `eps = 1e-4`.
  4. Yields a **Bounded-Error Whole-Frame KV Eviction Theorem**: physically discarding idle frames (`max_h g_{f,h} <= tau`) after frame `f` completes perturbs attention logits by at most `O(M (tau + eps))` without retraining.

---

## 2. Experimental Matrix (Strictly Parameter-Matched, Zero Skewed Dwell in Training)

All `7` arms use `ToyMultimodalTransformer` (`d_model=64`, `n_heads=4`, `d_head=16`, `n_layers=2`, `<0.05%` total param spread, **`0` extra parameters** for Jacobian vs. Naive Helical M-RoPE):

1. `standard_mrope` (`d_ff=160`)
2. `videorope_lowfreq` (`d_ff=160`)
3. `hope_hybrid_t` (`d_ff=160`)
4. `temporal_fox` (`d_ff=128`)
5. `helical_mrope_frame_qk` (`d_ff=128`, Naive `beta = 0`, MLA QK-only)
6. `jacobian_helical_frame_qk` (`d_ff=128`, Exact Riemannian `beta = 1.0`, `eps = 1e-4`, MLA QK-only)
7. `jacobian_helical_frame_tslicev` (`d_ff=128`, Exact Riemannian `beta = 1.0`, `eps = 1e-4`, T-slice Value transport)

### Training (3 seeds: `{0, 1, 2}`, IDENTICAL balanced ID distributions — ZERO skewed-dwell training data!)
- **Benchmark 1 (`visual_kv_overwrite`):** `1,600` steps, `batch_size=64`, `AdamW(lr_max=4e-3 -> 4e-4, wd=0.01)`, balanced composition curriculum `F=4 (U=0) -> F in [6,10] (U=2) -> F in [12,20] (U=4)`.
- **Benchmark 2 (`visual_bandpass_offset`):** `2,400` steps, `batch_size=64`, `AdamW(lr_max=4e-3 -> 4e-4, wd=0.01)`, balanced curriculum `fixed1 F=10 -> F in [14,26]`.

### Evaluation Splits (`n_eval = 512` per split, fixed eval seed `9999`)
- **Benchmark 1 Standard:** `spatial_lastframe`, `id_F16` (`overwritten`/`untouched`), `ood_fps4x_F64`, `ood_fps8x_F128`, `ood_updates12_F64`.
- **Benchmark 1 Zero-Shot Extreme Skewed Dwell (NEW):**
  - `skewed_stale_overwrite_100x` (`F=107`): Queried key's penultimate STALE value held for `100` consecutive frames, then overwritten by a `1`-frame fresh flash!
  - `skewed_hold_last_100x` (`F=107`, `overwritten` & `untouched`): All early events `1` frame; final distractor scene held statically for `100` frames.
  - `skewed_hold_last_200x` (`F=207`, `overwritten` & `untouched`): `200` static distractor frames.
- **Benchmark 1 Zero-Shot Physical Causal KV Eviction (NEW):**
  - Evaluate `helical_mrope_frame_qk`, `jacobian_helical_frame_qk`, `jacobian_helical_frame_tslicev`, and `temporal_fox` on `skewed_stale_overwrite_100x` and `skewed_hold_last_100x` with `evict_gate_threshold = 0.05` (whole-frame eviction across ALL heads for frames `f >= 1` with `max_h g_{f,h} <= 0.05`).
  - Report: `acc_evict`, `|acc_full - acc_evict|`, `kv_retention_frac`, and `max_logit_shift = mean_b ||logits_full - logits_evict||_inf`.
- **Benchmark 2 Standard + Zero-Shot Skewed Dwell + Eviction:**
  - `fixed1_interior` (`F10`), `id_F20_interior`, `ood_F60_interior`, `ood_F96_interior`, PLUS zero-shot `skewed_F100_interior` (`91` static frames on one non-target distractor scene + `1` frame each for the other `9` scenes), dense AND evicted (`tau=0.05`).

---

## 3. Pre-Registered Pass / Kill Gates (Evaluated Before Any Modal Spend)

All 4 gates must PASS to recommend advancing to a Fresh Neon Area-Chair Review + Step 3 real discrete-video world-model kill-gate (`~$2-$4` H100):

- **JG1 (No Regression on Balanced Overwrite & Spatial Integrity):**
  `jacobian_helical_frame_qk` achieves `spatial_lastframe >= 0.990`, `id_F16` mean `>= 0.980`, and `ood_fps4x_F64` mean `>= 0.950` (within `<= 0.020` of `helical_mrope_frame_qk`).
- **JG2 (Zero-Shot `100x` Skewed-Dwell Softmax-Dilution Victory Over Naive `beta = 0`):**
  `jacobian_helical_frame_qk` achieves `>= 0.850` on `skewed_stale_overwrite_100x` AND `>= 0.850` mean on `skewed_hold_last_100x`, beating:
  - all non-helical baselines (`standard_mrope`, `videorope_lowfreq`, `hope_hybrid_t`, `temporal_fox`) by **`>= +0.200`** (`+20 pp`), AND
  - Naive `beta = 0` (`helical_mrope_frame_qk`) by **`>= +0.150`** (`+15 pp`) on `skewed_stale_overwrite_100x` (or `>= +0.100` on BOTH `skewed_stale_overwrite_100x` and `skewed_hold_last_200x`).
- **JG3 (Bounded-Error Whole-Frame KV Eviction Fidelity at `tau = 0.05`):**
  On `skewed_stale_overwrite_100x` and `skewed_hold_last_100x`, `jacobian_helical_frame_qk` retains **`<= 0.25`** of KV frames (`>= 75%` evicted), holds **`|acc_full - acc_evict| <= 0.020`**, AND achieves **`>= 5.0x` lower** `max_logit_shift` than Naive `beta = 0` (`helical_mrope_frame_qk`).
- **JG4 (Bandpass Event-Offset + Skewed-Dwell Bandpass):**
  `jacobian_helical_frame_tslicev` (or `qk`) achieves `ood_F60_interior >= 0.850` (`>= +0.350` over best non-helical baseline), AND on zero-shot `skewed_F100_interior` holds `>= 0.850` (both dense and evicted at `tau = 0.05`, `<= 0.25` KV retention) with **`>= 3.0x` lower** eviction logit shift than Naive `beta = 0` (or `>= +0.100` dense accuracy over Naive `beta = 0`).

### Kill Rule
If Naive `beta = 0` already solves `skewed_stale_overwrite_100x` and `skewed_hold_last_200x` within `< 0.05` of Jacobian `beta = 1` without severe eviction drift, OR if Jacobian `beta = 1` fails `JG1`–`JG3`, record the exact diagnostic failure honestly and pause before spending Modal credits.
