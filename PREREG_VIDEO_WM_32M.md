# Pre-Registration: Step 3 Real Discrete-Video Autoregressive World-Model Kill-Gate (`VIDEO_WM_32M_v2`)

**Status:** LOCKED AFTER FRESH NEON (XHIGH) AREA-CHAIR REVIEW #1 (`953ee40f`, Verdict: `GO WITH MANDATORY REVISIONS`)  
**Budget Cap:** Stage 3A **`~$0.15–$0.25`** (hard gate before Stage 3B) + Stage 3B **`~$2.20–$2.80`** = **`<= $3.05` total** (all-in H100 rate `$4.30/hr`, `scaledown_window=2`; `$28.928` remaining in `$30.00` cap → preserves **`>= $25.88`**).  
**Scope:** `/Users/peterwei/wokshop/helical-mrope/` only.

---

## 1. Mandatory Area-Chair Revisions Incorporated (`v1 -> v2`)

All 5 Area-Chair catches from `953ee40f` are fixed in code and locked into this protocol:
1. **Exact Pole-Free `eps`-Annealing (Fixed `\beta = 1.0` Everywhere):** Replaced `\beta: 0 \to 1` warmup (which broke gradient-pole cancellation at `0 < \beta < 1`) with **fixed `\beta = 1.0` from step 0** and **log-linear `\varepsilon(t): 1.0 \to 10^{-4}` annealing** over the first `10%` of training steps (`dL/dg_n = O(1)` exact cancellation at every step; verified locally by unit test & 3-seed MPS run).
2. **Patch-Matched EMA (`coarse_grid = grid_hw = (8, 8)`):** Eliminates the `4x4 -> 8x8` coarse-to-fine mismatch so static textured patches achieve exact `cos = 1.000 -> g_patch = 0.000` (verified by unit test `< 1e-3`).
3. **Decoupled Ruler & Zero-Floor Memory Groups (`n_zero_floor_groups = 3`, `has_ruler_group = True`):** All 3 memory KV groups (`0, 1, 2`) have hard-masked `floor == 0.0` (`beta = 1.0`), while dedicated local ruler KV group `3` has `init_ruler_eps = 0.85, beta = 0.0`.
4. **Trained Causal Sliding Window on KV Group 3 (`ruler_window_frames = 2`):** Trained AND evaluated with an exact `W = 2`-frame (`128`-token) causal window on KV group `3` (both Arm 4 & Arm 5), eliminating train-eval mismatch and `Pause64` dilution leak.
5. **Locked `rope_base = 10,000.0` Across All 5 Arms, Max-Shifted `multiscale_bg`, Stage 3A `$0.20` VQ Flicker Gate, `~32M` Right-Sizing (`8L/512d`, `>= 1.0M` Raw Frames), & Non-Markov Occlusion Re-Exposure Metrics (`NLL_reexpose_24+`, `NLL_mid_reexpose_24+`).**

---

## 2. Stage 3A: Real-Video Tokenization & VQ Flicker Gate (`~$0.15–$0.25`, Mandatory Gate Before Stage 3B)

- **Corpus:** `lerobot/droid_1.0.1` (`videos/observation.images.exterior_1_left/chunk-000/file-000.mp4` .. `file-004.mp4`, targeting **`>= 1.0M` real `15 fps` RGB frames**, `~3,500+` multi-lab Franka manipulation episodes).
- **Frozen Discrete Tokenizer:** `amused/amused-256` (`subfolder="vqvae"`, `diffusers.VQModel` fp16, `128x128 -> 8x8 = 64` discrete tokens/frame, codebook `V = 8,192`).
- **Deterministic Episode-Hash Split:** Split episodes via `sha256(str(episode_index)) % 100 < 85` (`85%` train / `15%` held-out val — prevents single-lab tail bias and guarantees zero frame/clip leakage across splits).
- **Stage 3A Hard Gates (ALL must pass before launching Stage 3B):**
  - **D1 (Data Volume):** `>= 800,000` tokenized `15 fps` frames (`>= 51M` raw discrete tokens) AND `>= 100` held-out val episodes with length `>= 160` frames.
  - **D2 (Static Background Rate):** Native `15 fps` exact token-equality static-patch rate **`>= 55%`**.
  - **D3 (Low VQ Voronoi Flicker):** Native `15 fps` `A-B-A` 1-frame flicker rate (`tok[t-1] == tok[t+1] != tok[t]`) **`<= 15%`** of all patches.
  - **D4 (Non-Markov Long-Range Signal):** At least **`>= 2,000`** natural `reexpose_24+` tokens AND **`>= 500`** `mid_reexpose_24+` tokens (excluding frames `0, 1`) across the held-out `144`-frame val episodes.
  - **D5 (Gate Pooling Selection):** Compare untrained `g_frame` SNR (active-motion frames vs static-hold frames) across `slot_pool_mode in {"rms", "lse", "multiscale_bg"}` and lock the cleanest flicker-resistant mode before Stage 3B training!
- **STOP Rule:** If Stage 3A fails `D2` or `D3` (severe VQ boundary flicker) or `D4`, **STOP before Stage 3B** (`$0.20` spent) and reassess tokenizer/dataset!

---

## 3. Stage 3B: Strictly Parameter-Matched `~32M` Autoregressive Video World Model (`5` Arms, `~$2.20–$2.80`)

### Architecture (`~32M` params, `< 0.15%` spread across all 5 arms)
- `n_layers = 8`, `d_model = 512`, `n_heads = 8`, `n_kv_heads = 4`, `d_head = 64`, `rope_base = 10,000.0` (IDENTICAL across all 5 arms!)
- Weight-tied token embedding & LM head (`8,192 x 512 = 4.19M` params)
- Pre-RMSNorm + per-head QK-RMSNorm on ALL 5 arms + SwiGLU MLP (`d_ff` adjusted slightly per arm for `< 0.15%` param parity)
- Strict raster-order next-token prediction over `T_train = 24` frames (`1,536` tokens/clip) sampled at **`5 fps` (`stride = 3`, random phase offset `0, 1, 2` during training so all `15 fps` frames are utilized!)**

### The 5 Arms
1. **`standard_mrope`**: Interleaved `(T, H, W)` M-RoPE (`mrope_section=(8, 12, 12)`, `rope_base=10,000`).
2. **`videorope_lowfreq`**: VideoRoPE low-frequency `T`-axis allocation (`inv_freq_t = std_t / 4.0`, wavelengths `25f .. 10,500f`).
3. **`hope_hybrid_t`**: HoPE (NeurIPS 2025) hybrid `T` allocation (top 4 `T` pairs active, bottom 4 `T` pairs zeroed/NoPE).
4. **`naive_helical_mrope`**: `HelicalMRoPEGQA(..., d_head=64, mrope_section=(6, 12, 12), coarse_grid=(8, 8), rope_base=10_000.0, value_mode="none", slot_pool_mode=<D5 winner>, qk_norm=True, n_zero_floor_groups=3, has_ruler_group=True, ruler_window_frames=2, enable_jacobian=False, ar_raster_causal=True)`.
5. **`jacobian_helical_mrope`**: Identical to Arm 4 EXCEPT `enable_jacobian=True, jacobian_beta_mode="fixed"` (`beta = 1.0` on KV groups `0, 1, 2`; `beta = 0.0` on sliding-window ruler KV group `3`; **`0` extra parameters** vs Arm 4; log-linear `eps: 1.0 -> 1e-4` annealing over first `10%` of steps).

### Training Schedule (Matched Across All 5 Arms)
- `1,600` steps × global batch `32` clips × `1,536` tokens = **`78.6M` training tokens** per arm (`bf16` autocast, `AdamW(lr=6e-4 -> 6e-5, wd=0.1, betas=(0.9, 0.95))`, `10%` linear LR warmup + cosine decay, grad clip `1.0`).
- Validation NLL logged every `250` steps on fixed held-out episode batch to verify zero overfitting.

---

## 4. Un-Gameable Zero-Shot Real-Video Evaluation Suite (Evals A–E)

All evaluations run on strictly held-out episodes (`>= 160` frames, deterministic seed) and report **Overall NLL** AND **Motion-Active NLL (`NLL_changed`: `tok(f, p) != tok(f-1, p)`)**:

1. **`Eval A — ID_24f_5fps` (`24` frames, `1,536` tokens @ `5 fps`):** ID parity (`Overall NLL`, `NLL_changed`).
2. **`Eval B — OOD_FPS3x_72f_15fps` (`72` frames, `4,608` tokens @ native `15 fps`):** Same `4.8s` physical duration at `3x` native FPS. Reports `Overall NLL` and `NLL_changed` on final `24` frames (`48..71`), PLUS **`Standard M-RoPE (W=24 sliding window)`** control.
3. **`Eval C — OOD_LongRollout_144f_15fps` (`144` frames, `9,216` tokens = `6x` training length!):** Native `15 fps` long episodes. Reports:
   - `Overall NLL` and `NLL_changed` across buckets (`0..23`, `24..47`, `48..95`, `96..143`)
   - **`NLL_reexpose_24+`:** Strictly on natural occlusion re-exposure tokens (`tok(f, p) != tok(f-1, p)` AND `tok(f, p) != tok(f-2, p)` AND `tok(f, p) in {tok(0..f-24, p)}`)
   - **`NLL_mid_reexpose_24+`:** Same, excluding frames `0, 1` (`tok(f, p) in {tok(2..f-24, p)}`) so `2-sink + window` cannot cheat!
   - Includes **`Standard M-RoPE (W=24 window)`** control!
4. **`Eval D — OOD_Pause64_Dilution` (`88` frames = `12` active + `64` static hold + `12` resumed active @ `5 fps`):**
   - Split cleanly into **`f76` (immediate resumption — tests pre-pause velocity/state across 64 frozen frames!)** AND **`f77..87` (sustained post-pause rollout — tests immunity to 4,096 frozen KV tokens!)**.
   - Reports exact **`ΔNLL_pause = NLL_changed(paused) - NLL_changed(unpaused)`** on the exact same physical episodes!
5. **`Eval E — OOD_Real_KV_Eviction` (`tau in {0.02, 0.05}` on BOTH `144f` real `15 fps` video AND `Pause64`):**
   - Physical causal KV eviction on memory KV groups `0, 1, 2` (`f_key < f_query`, Frame `0` protected, `g_patch <= tau` evicted) + trained `W=2` sliding window on KV group `3`.
   - Total KV retention computed honestly across ALL 4 KV groups: `KV_ret = (r_0 + r_1 + r_2 + W/F) / 4`, logged per layer `L0..L7`.
   - Compared head-to-head against **equal-KV-budget `Sink(2f) + Recent(W)` on BOTH `Standard M-RoPE` AND `HoPE`**, AND against evicted **`naive_helical_mrope`**, reporting **`% KV evicted`**, **`ΔNLL_changed(evict - full)`**, **`ΔNLL_reexpose_24+`**, and **mean max logit shift `||logits_full - logits_evict||_∞`**!

---

## 5. Pre-Registered Stage 3B Pass / Pause Gates

- **W1 (ID Parity):** `jacobian_helical_mrope` within `<= +0.03` nats of `standard_mrope` on `ID_24f_5fps` (`Overall NLL` and `NLL_changed`).
- **W2 (OOD Extrapolation, FPS, & Non-Markov Occlusion Re-Exposure):** `jacobian_helical_mrope` does NOT regress `Overall NLL` vs baselines AND beats `standard_mrope`, `standard_mrope (W=24)`, `videorope_lowfreq`, and `hope_hybrid_t` on **`NLL_reexpose_24+` / `NLL_mid_reexpose_24+` (`144f`)** OR **`OOD_FPS3x_72f_15fps` (`NLL_changed`)** by **`>= 0.05` nats**.
- **W3 (Real-Video Pause Dilution & Bounded-Error KV Eviction Advantage Over Naive `\beta=0`):**
  - Lower `ΔNLL_pause` (`f76` and/or `f77..87`) than all non-helical baselines AND `naive_helical_mrope`, AND
  - At `>= 50%` total KV evicted (`144f` natural `15 fps`) / `>= 65%` evicted (`Pause64`): `jacobian_helical_mrope` holds `|ΔNLL_changed| <= 0.03` nats, beats equal-KV `Sink+Window` (`Standard M-RoPE` & `HoPE`) on `NLL_reexpose_24+` / `NLL_mid_reexpose_24+`, AND achieves **`>= 3x` lower** eviction logit shift than `naive_helical_mrope`.

**Hard Pause Rule:** After Stage 3B (`<= $3.05` spend), run Fresh Neon (XHigh) Area-Chair Review #2; if `W1–W3` do not show a clear, publishable real-video win, **PAUSE immediately** (preserving `>= $25.88`).
