# Pre-Registration `HELICAL_MROPE_2DT_v1`: Local M1 `2D+T` Multimodal Kill-Gate

- **Date:** `2026-12-25`
- **Status:** **LOCKED BEFORE EXECUTION** (Immutable Pre-Registration Rule; zero benchmark runs executed prior to lock)
- **Parent Note:** [`obsidian/llm/projects/Helical M-RoPE — Multimodal Followup.md`](../obsidian/llm/projects/Helical%20M-RoPE%20%E2%80%94%20Multimodal%20Followup.md)
- **Compute Budget:** `$0.00` (100% local Apple M1 CPU, `3` seeds × `9` strictly parameter-matched arms × `2` benchmarks = `54` models)

---

## 1. Scientific Questions & Theoretical Claims Under Test

Before investing paid GPU compute in real streaming audio or video-LLM retrofits, this kill-gate tests four falsifiable claims on a controlled `2D+T` visual grid-world stream (`3×3` patch frames with variable-length static frame holds simulating variable FPS / idle screens):

1. **Q1 (Beats Deterministic 2025–2026 Multimodal RoPE & Temporal Forgetting):** Does frame-level Helical M-RoPE (`helical_mrope_frame_fullv`) strictly beat `standard_mrope`, `videorope_lowfreq` (VideoRoPE-style low-frequency `T`), `hope_hybrid_t` (HoPE-style zero-freq/low-freq hybrid `T`), and `temporal_fox` (same novelty clock, monotonic scalar decay only) on OOD `4×–8×` FPS visual state-overwrite, untouched early-object retention, and OOD interior visual bandpass event-offset recall—while keeping `>= 98%` 2D spatial localization?
2. **Q2 (Deterministic `(H, W)` Is Mandatory):** Does naively applying 1D Helical State-Gated RoPE across flattened patches (`helical_gate_thw`, gating `T, H, W` together) degrade 2D spatial neighbor localization across repeated background tiles compared to keeping `(H, W)` deterministic 2D RoPE?
3. **Q3 (Frame-Level Monotonicity & Intra-Frame Identity Theorem):** Under a frame-level slot-EMA novelty clock $C_{f,h}^{(T)}$ broadcast to all patches in frame $f$, intra-frame $\Delta C^{(T)} \equiv 0$ (exact 2D RoPE + exact $R(0) = I$ Value identity) and global $-\lambda_h(C_m - C_n) \le 0$ holds everywhere. Does `helical_mrope_frame_fullv` strictly beat unpooled per-spatial-slot clocks (`helical_mrope_slot_fullv`, where non-monotonic intra-frame/cross-frame $C_{f,r,c}$ violates $\Delta C \ge 0$)?
4. **Q4 (`Clock × Value Rotation` & Full-`V` vs. `T`-Slice-`V`):** Does temporal Value phase transport remain essential in `2D+T` (`frame_fullv` vs. `frame_qk`), and does rotating all `d_head` Value channels (`frame_fullv`, zero distortion intra-frame by $\Delta C = 0$) match or beat rotating only the `T` half of `V` (`frame_tslicev`)?

---

## 2. Locked Model & Arm Specifications (`9` Strictly Parameter-Matched Arms)

- **Backbone:** 2-layer pre-norm causal Transformer (`RMSNorm`, GELU MLP, `d_model = 64`, `n_heads = 4`, `d_head = 16` = `8` rotary pairs, `is_causal = True` SDPA).
- **Axis Allocation (`[T=4, H=2, W=2]`):**
  - Shared symmetric 2D spatial RoPE across all 3D arms: `H` pairs `[1.0, 0.25]`, `W` pairs `[1.0, 0.25]` rad/cell.
  - Text query tokens sit at frame center `(h = 1.0, w = 1.0)` with temporal step `+1.0` per query token past the last frame's temporal coordinate.
- **Parameter Matching:** `d_ff = 160` for ungated arms vs. `d_ff = 128` for EMA-gated arms (`<= 32` params spread, `< 0.05%` across all 9 arms).

| # | Arm Name | Temporal Clock `T` | Spatial `(H, W)` | Helical / Decay | Value Rotation |
|---|---|---|---|---|---|
| 1 | `standard_mrope` | Deterministic frame index $f$, `500^{-j/4}` | Deterministic 2D | None | None |
| 2 | `videorope_lowfreq` | Deterministic $f$, low-freq `[0.15, 0.045, 0.013, 0.004]` | Deterministic 2D | None | None |
| 3 | `hope_hybrid_t` | Deterministic $f$, HFA `[0.0, 0.0, 0.0447, 0.00946]` | Deterministic 2D | None | None |
| 4 | `temporal_fox` | Slot-EMA frame-pooled novelty $C_f^{(T)}$ | Deterministic 2D | Scalar $-\lambda_h \Delta C^{(T)}$ only (no `T`-RoPE) | None |
| 5 | `helical_gate_thw` | Naive 1D Helical RoPE over flattened `(T, H, W)` tokens | Gated (1D) | 2-ch spiral | Full `V` |
| 6 | `helical_mrope_frame_qk` | Slot-EMA frame-pooled $C_f^{(T)}$, `500^{-j/4}` | Deterministic 2D | 2-ch spiral (`T` clock) | None |
| 7 | `helical_mrope_frame_tslicev` | Slot-EMA frame-pooled $C_f^{(T)}$, `500^{-j/4}` | Deterministic 2D | 2-ch spiral (`T` clock) | `T`-slice (`8/16` ch) |
| 8 | `helical_mrope_frame_fullv` | Slot-EMA frame-pooled $C_f^{(T)}$, `500^{-j/4}` | Deterministic 2D | 2-ch spiral (`T` clock) | **Full `V` (`16/16` ch)** |
| 9 | `helical_mrope_slot_fullv` | Unpooled per-slot $C_{f,r,c}^{(T)}$, `500^{-j/4}` | Deterministic 2D | 2-ch spiral (slot clock) | Full `V` (`16/16` ch) |

*Frame-level slot-EMA novelty definition:* Each head maintains causal per-slot EMA $S_{f,r,c,h} = \gamma_h S_{f-1,r,c,h} + (1-\gamma_h) u_{f,r,c,h}$ ($\gamma_{\max} = 0.88$, $d_g = 16$), computes per-slot novelty $\nu_{f,r,c,h} = \operatorname{clip}(1 - \cos(u_{f,r,c,h}, S_{f-1,r,c,h}), 0, 2)$, pools via smooth RMS $\bar{\nu}_{f,h} = \sqrt{\frac{1}{HW}\sum_{r,c}\nu_{f,r,c,h}^2 + \epsilon^2} - \epsilon$ ($\epsilon = 10^{-4}$), and ticks $g_{f,h} = \tanh(\kappa_h \bar{\nu}_{f,h})$.

---

## 3. Locked Benchmarks & Training Protocol (`3` Seeds: `0, 1, 2`)

- **Optimizer:** `AdamW(lr = 3e-3 -> 3e-4 cosine, weight_decay = 0.01, grad_clip = 1.0)`, `batch_size = 64`, `steps = 1,500` per run, `n_eval = 512` per condition.

### Benchmark 1: `visual_kv_overwrite` (2D+T Visual State-Overwrite + Untouched Retention + Spatial Neighbor)
- `3×3` frames (`9` patches/frame), shared content vocabulary `V = 32` (`0..31`) for keys, neighbor values, and repeated frame background symbols `bg`.
- `4` keys per episode (`2` untouched, `2` overwritten across `n_updates` events). In each keyframe, key `K` sits at a random cell `(r, c)` with distinct symbols on all in-bounds orthogonal neighbors (`UP, DOWN, LEFT, RIGHT`) and a uniform repeated `bg` symbol on non-neighbor cells. Each keyframe is held statically for $d_e \ge 1$ frames.
- **Train (ID):** `n_updates = 4` (`8` events total), `F = 16` frames (`144` vis tok, random composition dwell), `4` queries/seq (`2` overwritten + `2` untouched, each `[QUERY, K, DIR]` with guaranteed stale history on overwritten queries).
- **Eval Conditions:**
  - `spatial_lastframe`: query the very last frame's `(K, DIR)` (pure 2D spatial localization check).
  - `id_F16`: `n_updates = 4, F = 16` (`1×` ID) — overwritten acc, stale err, untouched acc.
  - `ood_fps4x_F64`: `n_updates = 4, F = 64` (`4×` FPS/static hold) — overwritten acc, stale err, untouched acc.
  - `ood_fps8x_F128`: `n_updates = 4, F = 128` (`8×` FPS/static hold) — overwritten acc, stale err, untouched acc.
  - `ood_updates12_F64`: `n_updates = 12, F = 64` (`3×` more overwrites, testing $2\pi$ aliasing) — overwritten acc, stale err, untouched acc.

### Benchmark 2: `visual_bandpass_offset` (2D+T Visual Semantic Event-Offset Recall)
- `3×3` frames (`9` patches/frame), shared state/bg vocab `0..15`, `LANDMARK = 16`.
- `M = 10` distinct visual scene events per episode (random `LANDMARK` cell `(r_e, c_e)`, distinct symbols on orthogonal neighbors, frame background `bg_e != bg_{e-1}` on remaining cells), each held statically for random composition dwell $d_e \ge 1$.
- Query: `[QUERY_OFFSET, OFFSET_k, DIR]` → symbol in direction `DIR` of `LANDMARK` exactly `k ∈ {1, 2, 3, 4, 5, 6}` distinct scene changes ago.
- **Train (ID):** `M = 10, F = 20` frames (`180` vis tok, random composition), `3` queries/seq.
- **Eval Conditions:**
  - `fixed1_interior`: `d_e ≡ 1, F = 10`, `k ∈ {3, 4, 5, 6}` (sanity check: frame offset == event offset).
  - `id_F20_interior`: `M = 10, F = 20`, `k ∈ {3, 4, 5, 6}`.
  - `ood_F60_interior`: `M = 10, F = 60` (`3×` static hold dwell), `k ∈ {3, 4, 5, 6}`.
  - `ood_F96_interior`: `M = 10, F = 96` (`4.8×` static hold dwell), `k ∈ {3, 4, 5, 6}`.

---

## 4. Pre-Registered Pass & Kill Gates (3-Seed Means)

1. **G1 (Spatial Integrity & Why `(H, W)` Must Stay Deterministic):**
   - `helical_mrope_frame_fullv` achieves `>= 0.97` on `spatial_lastframe`, AND beats `helical_gate_thw` by `>= +0.10` (`+10 pp`) on `spatial_lastframe` or `id_F16` mean accuracy.
2. **G2 (OOD Variable-FPS Overwrite + Untouched Retention):**
   - On `ood_fps4x_F64` (mean of overwritten & untouched), `helical_mrope_frame_fullv` achieves `>= 0.85` AND beats the best deterministic RoPE baseline (`max(standard_mrope, videorope_lowfreq, hope_hybrid_t)`) by `>= +0.20` (`+20 pp`), while beating `temporal_fox` on `ood_fps4x_F64` untouched retention or `ood_updates12_F64` overwritten accuracy.
3. **G3 (OOD Visual Bandpass Event-Offset Recall):**
   - On `ood_F60_interior` (`k ∈ {3, 4, 5, 6}`), `helical_mrope_frame_fullv` achieves `>= 0.80` AND beats ALL of `standard_mrope`, `videorope_lowfreq`, `hope_hybrid_t`, and `temporal_fox` by `>= +0.35` (`+35 pp`).
4. **G4 (Ablation Arbitration — Informational, Not Kill):**
   - Compare `frame_fullv` vs. `slot_fullv` (testing the Monotonicity Violation Theorem), `frame_fullv` vs. `frame_tslicev` (full-`V` vs. `T`-slice-`V`), and `frame_fullv` vs. `frame_qk` (`Clock × V-Rotation` synergy).
5. **KILL RULE:** If `helical_mrope_frame_fullv` fails **G1** OR fails **both G2 and G3** against the best deterministic M-RoPE/VideoRoPE/HoPE/FoX baseline, **STOP** and diagnose before investing any GPU budget in multimodal Helical M-RoPE.
