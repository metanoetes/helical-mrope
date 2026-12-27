# Pre-Registration: Stage 3B-v3 One-Shot Forensics & Architecture Lock (`STAGE_3B_v3_LOCK`)

**Status:** LOCKED BEFORE LAUNCH (Directly Implementing Fresh Neon Area-Chair Review #3 `3ce0ac6b` — Strictly NO Stage 3B-v4!)  
**Estimated Calibrated Modal H100 Cost (`$4.30/hr`, `scaledown_window=2`):** **`~$1.06`** (`$6.097` spent → `~$7.16 / $30.00`, preserving **`~$22.84`** for Stage 4 paper scaling).  
**Scope:** `/Users/peterwei/wokshop/helical-mrope/` only.

---

## 1. Part A: Zero-Retraining Cache Forensics (`~$0.06`, on Cached `/vol/droid_wm_32m_v2/` Checkpoints)

1. **Probe 1 (`St_never_touched` vs. `St_post_overwrite` across `b1_23 .. b96_143`):** On cached `naive_helical_v2`, `jacobian_helical_mrope`, `jacobian_helical_v2`, and `jacobian_helical_v2_multiscale`, split static pixels at `f` into:
   - `St_never_touched`: `tok[0..f, p]` has never changed since Frame `0` (singleton key at `f=0`, zero arm sweeps!).
   - `St_post_overwrite`: `tok[f, p] == tok[f-1, p]`, but `tok` changed at least once in `1..f-1` (arm swept past and settled!).
2. **Probe 2 (`W_protect in {0, 1, 2, 4}` recent un-evicted frames on cached `naive_helical_mrope` & `naive_helical_v2`, `τ = 0.05`):** Measure `144f` `Ov`, `St`, `Ch`, `Mid-ReExp`, `KV%`, `lpLinf`, and `KL(p_full || p_evict)` to test whether protecting `1–2` recent frames eliminates Naive's `+0.64` `Ov` / `+0.78` `St` eviction blowup.
3. **Probe 3 (`set_vault_mscale(True, orig_max_len=1536)` zero-retrain check):** Measure `144f` `Ov`, `St`, `Ch`, `Mid-ReExp` on cached `naive_helical_v2` & `jacobian_helical_v2`.

---

## 2. Part B: Exactly 2 Surgical `~30.2M` Arms (`~$1.00`, `1,600` Steps, `B=32`, Seed `42`, `rope_base=10,000`)

1. **`naive_helical_mean_rot`** (`30,189,128` params): `slot_pool_mode="mean"`, rotating `hk=0` (`vault_t_nope=False`), `n_zero_floor_groups=3`, `ruler_window_frames=2`, `\beta = 0`. Completes the `2x2` (`rms/mean x rot/T-NoPE`) ablation to lock the optimal `\beta=0` flagship without the `+0.021/+0.048` `T-NoPE` ID tax.
2. **`jacobian_helical_2tier_w4`** (`30,189,136` params, `+8` scalars = `+0.00003%`): Strict write-once immutable `2-tier` KV architecture:
   - `hk = 0, 1` (`50%` heads): zero-floor `mean`-clock **rotating** Jacobian sparse archive (`\beta = 1.0`, `g_patch`, `eps: 50 -> 1e-4` over first 20% steps).
   - `hk = 2` (`25%` heads): high-floor (`0.85`) local sliding window **`W = 4`**, `\beta = 0`.
   - `hk = 3` (`25%` heads): high-floor (`0.85`) local sliding window **`W = 2`**, `\beta = 0`.
   - Matched against equal-KV `Sink(2f)+Recent(W)` on cached `standard_mrope_w2ruler` & `hope_hybrid_t_w2ruler`.

---

## 3. Hard One-Shot Architecture Lock Criteria (Verbatim From Review #3 `3ce0ac6b` — NO Stage 3B-v4!)

- **Lock `\beta = 0` Flagship:** Select `naive_helical_mean_rot` if `ID 24f <= 1.720 / 4.375` AND it beats `standard_mrope_w2ruler` by `>= 0.15` nats on `FPS3x Ch` & `144f Ch`; otherwise lock `naive_helical_v2` (or `naive_helical_mrope` if strict ID parity dominates).
- **Graduate `jacobian_helical_2tier_w4` as Co-Flagship ONLY IF ALL 5 Hold:**
  1. `ID 24f` within `<= +0.025` of `W=2` baselines (`Ov` & `Ch`),
  2. `144f f96..143` **`St <= 0.70` (`Ov <= 1.38`, `Ch <= 3.92`)**,
  3. Evicted `Mid-ReExp 24+` beats matched-KV `Sink+W` (`standard_mrope_w2ruler` & `hope_hybrid_t_w2ruler`) by `>= 0.25` nats,
  4. `Pause64 Δall <= 0.06`, AND
  5. `144f KL(p_full || p_evict) <= 0.02` at `>= 80%` KV evicted.
- **Otherwise:** Immediately STOP `\beta = 1` architectural iteration, lock the winning `\beta = 0` Event-Clock Helical M-RoPE as flagship + `\beta = 1` as optional Pause/Eviction Mode, and proceed directly to **Stage 4 Paper Scaling (`~$11.50–$14.50` out of `$22.84` remaining)**.
