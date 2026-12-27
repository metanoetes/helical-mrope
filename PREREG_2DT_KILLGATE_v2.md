# Pre-Registration `HELICAL_MROPE_2DT_v2`: Calibrated Local M1 `2D+T` Kill-Gate

- **Date:** `2026-12-25`
- **Status:** **LOCKED BEFORE EXECUTION** (Calibrated strictly on `standard_mrope` baseline only; zero non-baseline arms executed prior to lock)
- **Supersedes:** `PREREG_2DT_KILLGATE.md` / `v1.1` (baseline-only diagnostic showed 4-direction `[QUERY, K, DIR]` exceeded the 2-layer × 4-head Layer-1 head budget and stalled `standard_mrope` at chance; switching to `2×3` frames with `[QUERY, K]` / `[OFFSET_k]` `DOWN` relation immediately lifted `standard_mrope` to `100.0%` ID on `visual_kv_overwrite` and `72%+` by step 900 on `visual_bandpass_offset` `fixed1`).

---

## 1. Locked `2×3` Visual Grid & Benchmarks (`V = 16` Shared Visual Vocabulary)

- **Frame geometry:** `GRID_H = 2`, `GRID_W = 3` (`6` patches/frame).
- **Spatial binding rule (`DOWN` with horizontal distractor & repeated `bg`):**
  - Row `0` places the key/landmark at a random column `c ∈ {0, 1, 2}`, a distinct horizontal distractor `d1` at `(0, (c + 1) % 3)`, and repeated background symbol `bg` at the remaining cell.
  - Row `1` places the target symbol `V` directly below at `(1, c)` (`Δh = +1, Δw = 0`), and repeated `bg` at the other two cells of Row `1` (creating consecutive `bg, bg` repeats in flattened raster order that warp naive 1D gated clocks while keeping 2D deterministic `(H, W)` exact).
  - All keys, target values, horizontal distractors, and frame backgrounds share the exact same content vocabulary `[0..15]`.

### Benchmark 1: `visual_kv_overwrite` (`vocab = 17`, `n_classes = 16`)
- `4` distinct keys (`2` active/overwritten, `2` untouched). Query tail: `[QUERY, K]` (`n_queries = 4` in training, `1` in eval).
- **Staged curriculum (identical across all 9 arms, `steps = 1,600`, `batch_size = 64`):**
  - `step <= 500`: `n_updates = 0, n_frames = 4` (2D spatial neighbor binding + associative lookup).
  - `500 < step <= 900`: `n_updates = 2, n_frames ∈ [6, 10]` (overwriting + short static holds).
  - `step > 900`: `n_updates = 4, n_frames ∈ [12, 20]` (full ID overwrite + variable static holds).
- **Eval (`n_eval = 512`/split):** `spatial_lastframe`, `id_F16` (`u=4, F=16`), `ood_fps4x_F64` (`u=4, F=64`), `ood_fps8x_F128` (`u=4, F=128`), `ood_updates12_F64` (`u=12, F=64`).

### Benchmark 2: `visual_bandpass_offset` (`vocab = 23`, `n_classes = 16`)
- `M = 10` distinct `2×3` scene events (`LANDMARK = 16` at random `c ∈ {0, 1, 2}`, target `V` at `(1, c)`, distractor `d1`, frame `bg_e != bg_{e-1}`), held statically for random composition dwells $d_e \ge 1$.
- Query: single token `[OFFSET_k]` (`k ∈ {1..6}`), asking for `V` from `k` distinct scene changes ago.
- **Staged curriculum (identical across all 9 arms, `steps = 1,600`, `batch_size = 64`):**
  - `step <= 450` or `step % 5 == 0`: `fixed_dwell = True` (`n_frames = 10`).
  - Otherwise: `fixed_dwell = False`, `n_frames ∈ [14, 26]` (mean `20`).
- **Eval (`n_eval = 512`/split):** `fixed1_interior` (`d=1, F=10`), `id_F20_interior` (`F=20`), `ood_F60_interior` (`F=60`, `3×`), `ood_F96_interior` (`F=96`, `4.8×`), all on interior bandpass offsets `k ∈ {3, 4, 5, 6}`.

---

## 2. Locked Arms (`9` Strictly Parameter-Matched Arms, `<= 32` Params Spread) & Pass/Kill Gates

All `9` arms (`standard_mrope`, `videorope_lowfreq`, `hope_hybrid_t`, `temporal_fox`, `helical_gate_thw`, `helical_mrope_frame_qk`, `helical_mrope_frame_tslicev`, `helical_mrope_frame_fullv`, `helical_mrope_slot_fullv`), optimizer (`AdamW`, `lr = 4e-3 → 4e-4` cosine, `5%` warmup, `wd = 0.01`, `grad_clip = 1.0`), `3` seeds (`0, 1, 2`), and pre-registered gates **`G1`–`G4` + Kill Rule** remain identical to [`PREREG_2DT_KILLGATE.md`](PREREG_2DT_KILLGATE.md).
