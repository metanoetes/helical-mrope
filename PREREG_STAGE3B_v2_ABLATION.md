# Pre-Registration: Stage 3B-v2 Targeted Confounder & Mechanism Ablation (`STAGE_3B_v2_ABLATION`)

**Status:** LOCKED BEFORE LAUNCH (Directly Implementing Fresh Neon Area-Chair Review #2 `343cd02f`)  
**Estimated Calibrated Modal H100 Cost (`$4.30/hr`, `scaledown_window=2`):** **`~$2.13`** (`$3.616` spent so far → `~$5.75 / $30.00`, preserving **`~$24.25`**).  
**Scope:** `/Users/peterwei/wokshop/helical-mrope/` only.

---

## 1. Three Stage 3B Confounders Being Resolved

1. **Attack C (`W=2` Ruler Head Asymmetry):** Train **`standard_mrope_w2ruler`** and **`hope_hybrid_t_w2ruler`** with the exact same trained `W = 2`-frame sliding window on KV group `3` as Helical arms.
2. **Attack A (Dense `ReExp 24+` & `C_144` OOD Rotary Wrap):** Switch frame clock pooling from `rms` (`sqrt(changed_frac)`) to **`mean`** (`mean_s relu(nu_s - tau)`, exact `1/K` FPS-linear scaling) AND turn Vault KV group `hk = 0` into an **OOD-proof 2D spatial vault (`vault_t_nope = True`)** keeping full `(H, W)` spatial RoPE + monotonic `-lam_0 * Delta C` decay + Jacobian `\beta = 1` (0 extra params; `hk = 1, 2, 3` keep full rotating `(T, H, W)` M-RoPE).
3. **Attack B (Patch-Eviction vs. Static-Context Duality in Jacobian `\beta=1`):** Compare **`naive_helical_v2`** (`\beta=0`), **`jacobian_helical_v2`** (`\beta=1`, `g_patch` on `hk=0,1,2`), and **`jacobian_helical_v2_multiscale`** (`\beta=1`, `g_patch` on `hk=0,1` and strictly causal `g_frame_causal[f,p] = max(g_patch[f,p], g_frame[f-1])` on `hk=2` — `0.000000` future-patch leak, `0` extra params, un-blinding active-frame static context on `50%` of heads while collapsing to `0.000` during static pauses).

---

## 2. Step 0 Zero-Retraining Audit (`~$0.05`) + 5 New Strictly Matched `30.2M` Arms (`~$2.08`)

- **Step 0 (Cached `/vol/droid_wm_32m_v2/` Checkpoints):** Log learned per-layer `(lambdas, gammas, deadzones, floors)`, actual `clock_kv` (`C_24 @ 5fps`, `C_72 @ 15fps`, `C_144 @ 15fps`), complete `Eval E` (`Overall NLL`, `Static NLL`, `Pause64 f76` under eviction, exact 16-ep `ΔReExp`/`ΔMid-ReExp`, shift-invariant `||log_p_full - log_p_evict||_∞`, and `KL(p_full || p_evict)`), plus `ReExp` vs `Non-ReExp Changed` bucket decomposition.
- **5 New Arms (`1,600` steps × `B=32` × `24f @ 5fps` = `78.64M` tokens/arm, `rope_base=10,000.0`, seed `42`, `eps: 50.0 -> 1e-4` over first 20% steps at fixed `\beta=1.0`):**
  1. `standard_mrope_w2ruler` (`30,156,288` params)
  2. `hope_hybrid_t_w2ruler` (`30,156,288` params)
  3. `naive_helical_v2` (`30,189,128` params; `mean` clock + `T-NoPE` Vault `hk=0`, `\beta=0`)
  4. `jacobian_helical_v2` (`30,189,128` params; `mean` clock + `T-NoPE` Vault `hk=0`, `\beta=1.0`, `g_patch` on `hk=0,1,2`)
  5. `jacobian_helical_v2_multiscale` (`30,189,128` params; same as #4 + `multiscale_jacobian_group=2`)
- **Equal-KV `Sink(2f)+Recent(W)` Controls:** Evaluated on BOTH `standard_mrope_w2ruler` and `hope_hybrid_t_w2ruler` (on memory groups `0..2`, with group `3` kept at `W=2`, honest 4-group average retention) matched to the winning `jacobian_helical_v2*` retention on BOTH `144f` and `Pause64`!

---

## 3. Hard Graduate / Pause Gates (Verbatim From Area-Chair Review #2 `343cd02f`)

ALL THREE must pass to graduate to `85M–124M` + 2nd video dataset + closed-loop autoregressive rollout:
- **G1 (Beat Fair `W=2` Baselines — Kills Attack C):** Best `jacobian_helical_v2*` arm is within `<= +0.02` nats of `standard_mrope_w2ruler` & `hope_hybrid_t_w2ruler` on `ID 24f` (`Ov` & `Ch`), does NOT regress `144f Overall` vs `standard_mrope (W=24)` / `standard_mrope_w2ruler` (`<= +0.03` nats), AND beats BOTH `standard_mrope_w2ruler` and `hope_hybrid_t_w2ruler` on `FPS3x Changed` AND `144f f96..143 Changed` (by `>= 0.05` nats on at least one).
- **G2 (Adaptive KV Eviction & Non-Markov `Mid-ReExp 24+` — Kills Attack A):** At `>= 60%` KV evicted on `144f` (`>= 85%` on `Pause64`), best `jacobian_helical_v2*` holds `|ΔChanged| <= 0.02` AND `|ΔOverall| <= 0.03`, beats matched-KV `Sink+W` versions of `standard_mrope_w2ruler` & `hope_hybrid_t_w2ruler` on `Mid-ReExp 24+` by **`>= 0.20` nats**, AND improves dense `Mid-ReExp 24+` substantially over Stage 3B (`3.091`).
- **G3 (Clean Resolution of Naive `\beta=0` vs. Jacobian `\beta=1` — Kills Attack B):** Best `jacobian_helical_v2*` closes the NLL gap to `naive_helical_v2` to **`<= +0.02` nats** across `ID`, `FPS3x`, `144f`, and `Mid-ReExp` (both dense and evicted!), while crushing `naive_helical_v2` on dense `Pause64 f76` (`>= -0.50` nats) AND achieving **`>= 5×` lower** `||log_p_full - log_p_evict||_∞` and `KL(p_full || p_evict)` under KV eviction.

### Hard Pause Trigger
If `standard_mrope_w2ruler` and `hope_hybrid_t_w2ruler` match or beat all Helical v2 arms on `FPS3x`, `144f`, and equal-KV `Mid-ReExp 24+`, **PAUSE immediately** at `~$5.75` spent (`~$24.25` preserved).
