# Pre-Registration: Step 3 Real Discrete-Video Autoregressive World-Model Kill-Gate (`VIDEO_WM_50M_v1`)

**Status:** DRAFT FOR FRESH NEON (XHIGH) AREA-CHAIR REVIEW #1 (NO MODAL DOLLARS SPENT YET)  
**Estimated Calibrated Modal H100 Cost (`$4.30/hr` all-in, `scaledown_window=2`):** **`~$2.80–$3.80`** (`$28.928` remaining in `$30.00` cap)  
**Scope:** `/Users/peterwei/wokshop/helical-mrope/` only.

---

## 1. Scientific Objective & Why This Is the Decisive Test

Our Step 1 (`$0`) results proved mathematically and empirically on synthetic `2D+T` grid-worlds that:
- Naive `\beta=0` Helical M-RoPE suffers catastrophic `+ln(K)` softmax dilution under skewed idle dwell (`0.412` on zero-shot `Stale100x`, `6.43` nat eviction shock).
- Exact Riemannian Jacobian `\beta=1` Helical M-RoPE (`+log(g_n + 1e-4)` absorbed FREE into the 4 Dekker channels, with linear `\beta: 0 \to 1` warmup over the first 10% of training steps) eliminates dilution (`0.979`, `+56.7 pp` over Naive `\beta=0`) and gives `131x–168x` lower eviction logit shift at `9%–12%` KV retention (`88%–91%` KV evicted).

**The Remaining Existential Question (Only Answerable on Real Video):**
Does from-scratch **Raster-Causal Jacobian Helical M-RoPE (`ar_raster_causal=True`, `value_mode="none"`, `beta=1.0`)** actually win on **real multi-environment RGB video tokenized into discrete visual codes** — where frames have real lighting flicker, continuous arm/hand motion, real static backgrounds (`~70–85%` static patches), natural idle pauses, and next-token cross-entropy loss — against strong 2025–2026 baselines (`Standard M-RoPE`, `VideoRoPE`, `HoPE`, and `Naive \beta=0 Helical M-RoPE`)?

---

## 2. Dataset & Frozen Discrete Tokenizer (100% Public, Ungated, Zero-Friction)

- **Real-World Video Corpus:** `lerobot/droid_1.0.1` (`videos/observation.images.exterior_1_left/chunk-000/file-000.mp4` + `file-001.mp4`, ~`994 MB`, plus `meta/episodes/chunk-000/file-000.parquet`).
  - Real multi-lab Franka robotics RGB streams (`15 fps`, dozens of physical kitchens/offices/labs/tasks, natural motion + pauses, mean episode length `~288` frames).
  - **Strict Episode-Level Split:** First `85%` of episodes = train; last `15%` of episodes (disjoint episodes/rooms, filtering for episodes with `>= 160` frames for clean OOD `144`-frame evals) = held-out validation & OOD test. ZERO frame/clip leakage across splits.
- **Frozen Discrete Image Tokenizer:** `amused/amused-256` (`subfolder="vqvae"`, standard `diffusers.VQModel`, ungated, `292.5 MB` fp16).
  - Spatial compression `16x`: resize frames to `128x128` RGB → exact **`8x8 = 64` discrete tokens per frame**, codebook size **`V = 8,192`**.
  - One-time tokenization pass on Modal H100 (~30–60s) saved to persistent volume `constellation-hf-cache` as compact `uint16` `.pt` shards (~`50–65 MB` for `400k–500k` frames = **`~26M–32M` discrete video tokens**).

---

## 3. Strictly Parameter-Matched `~50M` Autoregressive Video World Model (`5` Arms)

All `5` arms share the exact same decoder-only Transformer skeleton:
- `n_layers = 12`, `d_model = 512`, `n_heads = 8`, `n_kv_heads = 4`, `d_head = 64`
- Weight-tied token embedding & LM head (`8,192 x 512 = 4.19M` params)
- Pre-RMSNorm + per-head QK-RMSNorm on ALL 5 arms (Qwen3-VL style) + SwiGLU MLP (`d_ff` adjusted slightly per arm so total trainable parameter spread is **`< 0.15%`**, targeting **`~48M–50M` params**)
- Strict raster-order autoregressive next-token prediction loss over `T_train = 24` frames (`24 x 64 = 1,536` tokens/clip) sampled at **`5 fps` (`stride = 3` from native `15 fps`)**

### The 5 Arms
1. **`standard_mrope`**: Interleaved `(T, H, W)` M-RoPE (`mrope_section=(8, 12, 12)`, `rope_theta = 10,000` — standard calibrated base, NOT handicapped).
2. **`videorope_lowfreq`**: VideoRoPE low-frequency `T`-axis allocation (`inv_freq_t` scaled down `4x` / lowest frequency band, per Wei et al. 2025).
3. **`hope_hybrid_t`**: HoPE (NeurIPS 2025) hybrid `T` frequency allocation keeping high-frequency `T` pairs and zeroing the lowest-frequency `T` pairs (`NoPE` long-range T channels).
4. **`naive_helical_mrope`**: `HelicalMRoPEGQA(..., d_head=64, mrope_section=(6, 12, 12), coarse_grid=(4, 4), value_mode="none", slot_pool_mode="multiscale_bg", qk_norm=True, enable_jacobian=False, ar_raster_causal=True)` — exact `0.000000` future-patch leak, `1`-frame-lagged `C_f = C_{f-1} + g_{f-1}`, vault group `eps_0 = 0`, local ruler group `eps_3 = 0.85`.
5. **`jacobian_helical_mrope`**: Identical to Arm 4 EXCEPT `enable_jacobian=True, jacobian_eps=1e-4, jacobian_beta_mode="fixed"` (**`0` extra parameters** vs Arm 4; `beta = 1.0` on memory KV groups `0, 1, 2` and `beta = 0.0` on local sliding-window ruler KV group `3`; linear warmup of `\beta: 0 \to 1` over first `10%` of training steps).

### Training Budget (Matched Across All 5 Arms)
- `2,000` steps × global batch `32` clips × `1,536` tokens = **`98.3M` training tokens** per arm (~`3` epochs over `32M` tokens, or `~65M` tokens at `1,500` steps if we want even tighter cost).
- `bf16` autocast + `AdamW(lr=6e-4 -> 6e-5, wd=0.1, betas=(0.9, 0.95))` + `10%` linear warmup + cosine decay + grad clip `1.0`.
- Estimated wall-clock on 1× H100 SXM (`~180k–220k` tok/s at `L=1536`): `~7.5–9.0` min/arm × `5` arms = `~40–45` min + `~3` min tokenization/eval = **`~45–50` min total = `~$3.20–$3.60`** at calibrated `$4.30/hr` all-in!

---

## 4. Un-Gameable Zero-Shot Real-Video Evaluation Suite

Because `~75%` of patches on real `15 fps` video are static background (where trivial frame-copying gets low overall NLL), **EVERY evaluation reports BOTH Overall NLL and Motion-Active Token NLL (`NLL_changed`, strictly on tokens where `tok(f, p) != tok(f-1, p)`)** on strictly held-out episodes:

1. **`Eval A — ID_24f_5fps` (`24` frames, `1,536` tokens @ `5 fps`):** Checks ID parity (overall NLL & `NLL_changed`).
2. **`Eval B — OOD_FPS3x_72f_15fps` (`72` frames, `4,608` tokens @ native `15 fps`):** Exact same `4.8s` physical duration at **`3x` higher native camera FPS** (zero retraining!). Measures `Overall NLL` and `NLL_changed` on the final `24` frames.
3. **`Eval C — OOD_LongRollout_144f_15fps` (`144` frames, `9,216` tokens = `6x` training frames & `6x` context length!):** Native `15 fps` long-horizon real episodes. Measures `Overall NLL` and `NLL_changed` on frames `96..143` (and per-bucket NLL across frames `0..23`, `24..47`, `48..95`, `96..143` to verify zero phase-wrap cliff!).
4. **`Eval D — OOD_Pause64_Dilution` (Real-Video Skewed-Dwell Stress Test!):** Take held-out `5 fps` episodes: play `12` real active frames, hold frame `11` statically for **`64` idle frames (`4,096` idle tokens)**, then resume the real next `12` frames (`88` frames = `5,632` tokens). Compute **`ΔNLL_pause = NLL_changed(frames 76..87, paused) - NLL_changed(frames 12..23, unpaused)`** on the exact same physical episodes! (Ideal = `0.000`.)
5. **`Eval E — OOD_Real_KV_Eviction` (Bounded-Error Physical KV Eviction on Real Video):**
   - For Arms 4 & 5 (`naive_helical_mrope`, `jacobian_helical_mrope`): keep the last `W = 2` frames (`128` tokens) intact for local ruler KV group 3 (sliding window), and physically evict strictly past tokens (`f_key < f_query - 1`) on memory KV groups `0, 1, 2` whenever `g_patch(f_key, p) <= tau` (`tau in {0.02, 0.05}`).
   - Also compare against an **equal-KV-budget Sliding-Window / StreamingLLM sink+recent baseline** on `Standard M-RoPE` (`2` sink frames + `W` recent frames matching exact same `% KV retained`!) so nobody can claim "any truncation works"!
   - Evaluate on BOTH natural `OOD_LongRollout_144f_15fps` AND `OOD_Pause64_Dilution`: report **`% KV evicted`**, **`ΔNLL_changed(evict - full)`**, and **mean max logit shift `||logits_full - logits_evict||_∞`**.

---

## 5. Pre-Registered Pass / Pause Gates for Step 3 (Deciding Whether to Scale to `124M`)

- **W1 (ID Parity — No Free-Lunch Tax):** `jacobian_helical_mrope` stays within **`<= +0.03` nats** of `standard_mrope` on `ID_24f_5fps` (`Overall NLL` and `NLL_changed`).
- **W2 (OOD Real-Video Extrapolation & FPS Generalization):** `jacobian_helical_mrope` beats ALL 3 non-helical baselines (`standard_mrope`, `videorope_lowfreq`, `hope_hybrid_t`) on **`OOD_LongRollout_144f_15fps` (`NLL_changed`)** AND **`OOD_FPS3x_72f_15fps` (`NLL_changed`)** by a clear, non-trivial margin (**`>= 0.05` nats** on `144f` or `3x FPS`, with zero late-horizon NLL divergence!).
- **W3 (Real-Video Pause Dilution & Bounded-Error KV Eviction Advantage Over Naive `\beta=0`):**
  - On `OOD_Pause64_Dilution`, `jacobian_helical_mrope` achieves lower **`ΔNLL_pause`** than BOTH all non-helical baselines AND `naive_helical_mrope`, AND
  - Under physical KV eviction (`>= 50%` KV tokens evicted on natural `144f` `15 fps` real video, and `>= 65%` evicted on `Pause64`), `jacobian_helical_mrope` achieves **`|ΔNLL_changed| <= 0.03` nats**, beats the equal-KV-budget Sink+Window `Standard M-RoPE` baseline, AND shows **`>= 3x` lower** eviction logit shift than `naive_helical_mrope`!

### Kill / Pause Rule
If `Standard M-RoPE` / `VideoRoPE` / `HoPE` already extrapolate flatly to `144` frames and `3x` FPS with `< 0.03` nat gap and Sink+Window matches Jacobian KV eviction, OR if `jacobian_helical_mrope` degrades ID NLL by `> 0.05` nats or fails to beat `naive_helical_mrope` on pause dilution / eviction fidelity, **PAUSE immediately after Step 3 (`~$3.50` spent) and archive an honest negative/bounded result** rather than burning `$10–$15` on `124M` scaling.
