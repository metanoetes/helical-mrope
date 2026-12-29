# Pre-Registration: Stage 16 — `v2.1` 2-Channel Key-Bias + 2 NoPE Content Channels & Same-Container / CUDAGraph Systems Closure

**Status:** LOCKED BEFORE GPU EXECUTION (`2026-12-29`)  
**Repository:** `helical-mrope` (`v2.1` closure following Stage 15B & independent peer review)  
**Budget Cap:** `<= $6.00` total Modal H100 (`~$4.20` Stage 16A + `~$1.00` Stage 16B)

---

## 1. Scientific Motivation

In Stage 15B (`PREREG_STAGE15_V2_EVENT_EVICT.md`), replacing 4-channel Dekker (`(1,0,1)`, `λ=0`, `mrope_section=(6,12,12)`) with 2-channel key-only bias (`event_evict_2ch_2tier_w4`, `mrope_section=(7,12,12)`) delivered the tightest `W_prot=0` eviction KL measured (`0.00029` at `τ=0.005`, `0.00480` at `τ=0.05`) and zero dead query channels, **but** missed `H15-B1/B2` on distant memory (`DistOnly 3.702` vs. `3.628`, `Swap128 +1.402` vs. `+1.714`, `1/96` Exact Pause64 freeze).

Our diagnostic hypothesis was that assigning the 2 reclaimed channels to a **7th high-frequency rotated temporal plane** `(7,12,12)` introduced long-horizon temporal aliasing (`6×` extrapolation) rather than helping distant retrieval. Stage 16A directly tests that causal hypothesis by holding the rotary spectrum **bit-identical** to 4-channel `(1,0,1)` (`mrope_section=(6,12,12)` at `d_head=64`, `(22,20,20)` at `d_head=128`) and allocating the 2 reclaimed channels to **unrotated `NoPE` content dimensions** (`nope_content_pairs=1`, arm `event_evict_2ch_nope_2tier_w4`, `d_ff=2016` → `81,911,800` params = `+0.0001%` vs. `M-RoPE`).

Stage 16B closes two systems audit gaps flagged by independent peer review:
1. **Same-container training throughput timing:** Measures 5 arms back-to-back on the exact same H100 (`standard_mrope_2tier_w4`, `jacobian_nodecay_2tier_w4`, `jacobian_helical_2tier_w4`, `event_evict_2ch_2tier_w4`, `event_evict_2ch_nope_2tier_w4`) under identical `bf16` + `torch.compile`, eliminating cross-stage container timing confounds.
2. **Live `197M d_head=128` H100 `CUDAGraph` streaming parity & latency check for 2-channel `-2` sentinel + `2 NoPE`:** Directly validates `event_evict_2ch_nope_2tier_w4` (`dekker_sentinel_idx = -2`) inside `flash_attn_with_kvcache` `CUDAGraph`s (`pf=1,024 -> gf=16`, `B in {1, 8, 16, 32}`) with mandatory 128-step frame-boundary parity gate (`>= 99%` top-1 match, `0` overflow clamps).

---

## 2. Pre-Registered Hypotheses & Decision Rules

### Part A — Stage 16A (`event_evict_2ch_nope_2tier_w4`, 3 seeds `{42, 101, 202}`, bit-identical Stage 14A/15B train + eval)
- **H16-A1 (NoPE vs. 7th T-Plane Causal Diagnosis):** Across 3 matched seeds `{42, 101, 202}`, `event_evict_2ch_nope_2tier_w4` (`(6,12,12)+2NoPE`) outperforms `event_evict_2ch_2tier_w4` (`(7,12,12)`) on `DistOnly` (mean `< 3.67` nats) and `Swap128` (mean `> +1.55`), with `0/96` Exact Pause64 freezes and `W_prot=0` eviction `KL(τ=0.005) <= 0.0005`.
- **H16-A2 (Parity with 4-ch `(1,0,1)`):** `event_evict_2ch_nope_2tier_w4` matches 4-ch `jacobian_nodecay_2tier_w4` within `+0.03` nats on `DistOnly` (`<= 3.66`) and within `0.15` on `Swap128` (`>= +1.56`), with `>= 99.0%` `Swap128` eviction retention at `τ=0.005`.
- **Failure Disclosure:** If `event_evict_2ch_nope_2tier_w4` fails `H16-A1` or `H16-A2`, report the null/trade-off candidly and retain 4-ch `(1,0,1)` as the primary `λ=0` architecture in the manuscript.

### Part B — Stage 16B (Same-Container Timing + `197M` `CUDAGraph` 2-ch Check)
- **H16-B1 (Controlled Training Overhead):** Report exact same-container `tok/s` and `ms/step` ratios for all 5 `82M` arms on one H100 (replacing cross-stage wall-time ratios).
- **H16-B2 (2-ch `CUDAGraph` Exact-Parity Streaming):** `event_evict_2ch_nope_2tier_w4` (`d_head=128`, `sentinel_idx=-2`) passes the 128-step frame-boundary parity check (`>= 99.0%` top-1 match vs. `VideoWorldModel.prefill_compacted_cache + decode_step_compacted`), incurs `0` overflow clamps across `B in {1, 8, 16, 32}`, and matches or improves upon 4-ch `(1,1,1)` Stage 13A streaming decode latency and peak VRAM.

---

## 3. Exact Artifacts
- `results/stage16a_event_evict_2ch_nope_3seed.json`
- `results/stage16b_timing_and_2ch_cudagraph_h100.json`
