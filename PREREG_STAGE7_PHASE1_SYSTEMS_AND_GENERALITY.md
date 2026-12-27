# Pre-Registration: Stage 7 Phase 1 — Physical KV Compaction, FlexAttention, Natural Video, & Moving-Camera Rollouts (`PREREG_STAGE7_PHASE1_SYSTEMS_AND_GENERALITY.md`)

- **Date:** 2026-12-27
- **Trigger:** User-authorized `$100.00` ceiling + Fresh Gemini Neon (XHigh) Area-Chair Plan Review #7 (`c4bc1d32`) **APPROVE WITH MANDATORY MODIFICATIONS**
- **Prior Exact Cumulative Spend:** `$25.772 / $100.00` (`$74.228` remaining)
- **Hard Phase 1 Budget Ceiling:** **`<= $9.20` incremental** (keeping cumulative spend `<= $34.97 / $100.00`; Fresh Neon Area-Chair Gate #8 required BEFORE unlocking Phase 2!).

---

## 1. Stage 7A — True Physical Compacted KV Cache + `FlexAttention` & `torch.compile` Systems Benchmark (`Cap: $2.50`)
### Engineering Upgrades (Verified Locally at `$0` Before Any GPU Spend)
1. **Zero-Recompile `jacobian_eps_buf`:** Replace mutable Python float `self.jacobian_eps` in `HelicalMRoPEGQA` with a persistent-False fp32 tensor buffer `self.jacobian_eps_buf` updated in-place via `.fill_(float(eps))` so `torch.compile` compiles ONCE across log-linear `ε: 50 → 1e-4` annealing.
2. **Fused `FlexAttention` Cached `BlockMask` for Sliding-Window Ruler Heads (`W=4, W=2`):** Replace per-layer `(T, T)` boolean mask allocation + non-Flash SDPA on `BaselineMRoPEGQA` and `HelicalMRoPEGQA` with PyTorch 2.5.1 `torch.nn.attention.flex_attention` + shape-keyed cached `BlockMask` (falling back cleanly to exact masked SDPA on CPU/MPS or non-CUDA devices). Eliminates the `+44.9%` masked-ruler slowdown and `256×256` `36k`-token OOM.
3. **Contiguous Precomputed M-RoPE Frequency Vector & `d_head=128` `VideoWorldModel` Support:** Replace scatter indexing `angles[:, :, :, self.t_pair_idx] = ...` with precomputed contiguous index maps; add `d_head=128` (`(24,20,20)` / `(22,20,20)` `124+4` Dekker) support to `VideoWorldModel` (ready for Stage 9A `197M`).
4. **True Zero-Mask, Zero-`cat` Physical In-Place KV Compaction (`W_protect = 0` & `W_protect > 0`) + Fixed Rolling Ring Buffers for Rulers:**
   - Memory KV groups (`hk=0..n_mem_kv-1`): write in-progress frame `f` patches directly at `[L_arch + p]`, attend to contiguous `[:L_arch + p + 1]` (native FlashDecoding, `0` mask, `0` `torch.cat` for `B=1`!), and at frame end (`p == P-1`) compact ONLY the completed frame's `P` tokens in-place (`g_p > τ` copied to `[L_arch : L_arch + n_kept]`, `L_arch += n_kept`).
   - Ruler KV groups (`W=4, W=2`): fixed `(W+1)*P` rolling ring buffers (`O(1)` VRAM).
   - Batched `B > 1` serving: compact per-group to `L_max = max_b L_{b,hk}` (or `L_live` padded slice) so physical KV VRAM drops `6×–10×` across the batch.
   - **Unit-test parity:** `< 1e-4` max logit diff & `100%` identical tokens vs. masked SDPA eviction on both `B=1` and `B=4`!

### H100 Benchmark & Kill-Gate `P1-A`
- Measure `82M d_head=64` & `197M d_head=128` training throughput (`eager` vs. `compiled + FlexAttention`) across `standard_mrope_w2ruler`, `standard_mrope_2tier_w4`, `naive_helical_mean_rot`, `jacobian_helical_2tier_w4`.
- Measure `82M` DROID `144f` exact `KL` of physical compaction vs. dense (`<= 0.0005` required) AND decode latency (`ms/frame`, `tok/s`) + peak KV VRAM (`MB`) at `144f (9.2k)`, `256f (16.4k)`, `512f (32.8k)`, `1,024f (65.5k)` for `B=1` (compiled) & `B=16` (batched, noting `512f/1024f` replay empirical `~11%` DROID retention beyond max episode length).
- **Gate `P1-A` PASS:** Exact `< 1e-4` parity (`KL <= 0.0005`); compiled+Flex `82M jacobian_2tier` training speedup `>= 1.5×` vs. eager (`<= 850s` equivalent for `2,100` steps) with `<= 20%` overhead vs. matched `2tier_w4`; physical compaction achieves **`>= 2.0×` decode speedup** AND **`>= 6.0×` lower peak KV VRAM** at `512f–1,024f` (`B=16`; `>= 1.5×` at `B=1` compiled `1,024f`).

---

## 2. Stage 7B — Non-Robotics Natural Video Benchmark (`Cap: $4.20`)
- **Gate 0 (`$0.20` pre-flight):** Probe `2–3` train + `1` val shards of **`Dev-Jahn/OpenVid-1M-wds`** filtered strictly to ONE native FPS band (`29.5–30.5 fps`, fallback `23.9–25.1 fps`), `length >= 165`, shot-cut rejected (`max L1 < 0.25` after `3×` running-median check). Require: `VQ PSNR >= 19.5 dB`, `1-frame flicker <= 12%`, `>= 1,500` train / `>= 100` val clips `>= 165f`, `strict Mid-ReExp 24+ >= 1,000`.
- **Automatic Fallback:** If OpenVid fails Gate 0, immediately tokenize **`quchenyuan/UCF101-ZIP`** (official Split 1, constant `25 fps`, `>= 165f`, zero video-source leakage) under the same Gate 0 thresholds.
- **Training & Evals (`$4.00`):** 5-arm `30.2M` (`w2ruler`, `hope`, `2tier_w4`, `naive_helical`, `jacobian_2tier`) compiled+Flex (`1,400–1,800` steps, `<= 10×` train-FPS epochs, best-val on all 64 `clips_id24` every `100` steps), full Evals A–E (`ID`, `3×` FPS, `144f`, strict `Mid-ReExp`, `Non-ReExp`, `Pause64`, physical compacted eviction vs. matched `Sink+W` + `Pause64 Sink(2)+W(22)`).
- **Gate `P1-B` PASS:** Gate-0 passes; at least one Helical/Jacobian arm achieves ID parity (`<= +0.02` vs. matched baseline), beats matched dense baseline on `>= 3/4` OOD axes (`3×` FPS, `144f`, `Mid-ReExp`, `Pause64`), and evicts `>= 70%` KV at `KL <= 0.02`.

---

## 3. Stage 7C — Moving-Camera Closed-Loop Rollouts + Oracle `YaRN-T` + Perceptual/JEDi Audit (`Cap: $2.50`)
1. **Oracle `YaRN-T` (`$0.20`):** Evaluate temporal-axis-only `YaRN-T` (`s=3` on `FPS3x`, `s=6` on `144f`, plus `Pause64`) on saved `82M` DROID `standard_mrope_w2ruler` & `standard_mrope_2tier_w4` checkpoints (rulers untouched).
2. **`berkeley_rpt` Moving Wrist-Camera Closed-Loop Rollouts (`$1.00`):** Run `n = 16` closed-loop rollouts (`long_120to128` + `fps3x_48to56`, `T=0.85, p=0.90`, `copy_last_frame` + all 5 `1,400`-step arms + `Sink(2)+W(22)` + physically compacted `jacobian`) with `11×11` Gaussian SSIM, AlexNet LPIPS, PSNR, and side-by-side PNG strips.
3. **DROID `82M` Perceptual & Distributional Rollout Audit (`$1.30`):** `n = 32` `16`-frame Best-of-4 (`K=4`) PSNR/SSIM11/LPIPS + DINOv2 feature/motion distance + **`n = 128` JEDi (DINOv2 MMD, unbiased at small `n`)** using fast physically compacted decode!
- **Gate `P1-C` PASS:** Moving-camera `berkeley_rpt` rollouts beat dense `w2ruler`/`2tier_w4` on `long_120to128`; `YaRN-T` documents non-uniform `Pause64` degradation vs. Helical/Jacobian; Fresh Neon Area-Chair Gate #8 approves Phase 1 JSONs & spend (`<= $36.00` cumulative) before Phase 2.
