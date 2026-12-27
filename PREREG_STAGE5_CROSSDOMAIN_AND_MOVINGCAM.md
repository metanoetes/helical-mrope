# Pre-Registration: Stage 5 Cross-Domain & Moving-Camera Validation (`PREREG_STAGE5_CROSSDOMAIN_AND_MOVINGCAM.md`)

- **Date:** 2026-12-27
- **Trigger:** Fresh Gemini Neon (XHigh) Area-Chair Review #4 (`e5787313`) Verdict = **EXECUTE OPTION A**
- **Prior Cumulative Modal Spend:** `$18.616 / $30.00` (`$11.384` remaining)
- **Hard Stage 5 Budget Ceiling:** `<= $6.00` incremental (keeping cumulative spend `<= $24.62 / $30.00`, reserving `>= $5.38` for optional final camera-ready DROID closure patch pending Fresh Neon Review #5).

---

## 1. Scientific Questions Directly Addressed
1. **2nd Clean Real-World Exterior Benchmark (Redeeming `abc_smoke`):** Does `naive_helical_mean_rot` (and `jacobian_helical_2tier_w4`) replicate its DROID `FPS`, `6×` horizon, `Mid-ReExp`, `Pause64`, and eviction gains on an independent multi-task real-robot dataset (`lerobot/utaustin_mutex`, `1,500` episodes across 100 real Franka tasks, `20 fps`, `avg 241f/ep`)?
2. **Moving / Egocentric Camera Stress Test (#1 Reviewer Objection):** What happens on continuous camera motion (`lerobot/berkeley_rpt`, `908` episodes of moving wrist-camera `hand_image`, `30 fps`, `avg 432f/ep`) where background patches shift every frame? Does Event-Clock Helical M-RoPE maintain zero degradation (safe fallback) while still winning on `3×` FPS and `Pause64`, and what are its actual `g_frame` and KV retention distributions?
3. **2-Tier Window Confounder Elimination (#2 Reviewer Objection):** Add **`standard_mrope_2tier_w4`** (`hk=2: W=4, hk=3: W=2`, `50%` local sliding-window KV heads, strictly matched to `jacobian_helical_2tier_w4`) across BOTH datasets so `jacobian_helical_2tier_w4` is judged strictly against an architecturally matched 2-tier baseline!

---

## 2. Exact 5 Parameter-Matched Arms (`~30.2M`, `8L, d=512, H=8/4, d_head=64`, `rope_base=10,000`)
1. `standard_mrope_w2ruler` (`hk=3: W=2`) — matched control for `naive_helical_mean_rot`
2. `hope_hybrid_t_w2ruler` (`hk=3: W=2`) — matched hybrid-NoPE control for `naive_helical_mean_rot`
3. **`standard_mrope_2tier_w4`** (`hk=2: W=4, hk=3: W=2`) — **matched control for `jacobian_helical_2tier_w4`**
4. `naive_helical_mean_rot` (`hk=3: W=2`, patch-matched `mean` EMA clock, rotating `T`, 14-bit Dekker)
5. `jacobian_helical_2tier_w4` (`hk=0,1` rotating `\beta=1` Jacobian `\varepsilon: 50 \to 10^{-4}`, `hk=2: W=4, hk=3: W=2`)

---

## 3. Anti-Overfitting Token/Epoch Sizing & Splits
Deterministic episode-hash `85/15` split (`sha256(ep_idx) % 100 >= 85` → strictly held-out val). All arms evaluate `val_id` every `100` steps (after `eps`-anneal ends at step `140`) and **strictly restore the best-`val_ov` checkpoint**!

| Dataset | Camera Type | Native FPS / Eps | Train FPS (`stride`, `24f`) | Step / Token Cap | Raw / Train-FPS Epochs | Zero-Shot Evals |
|---|---|---|---:|---:|---:|---|
| **Stage 5A:** `lerobot/utaustin_mutex` | Static exterior (`image`) | `20 fps` / `1,500` eps (`361.9k` f) | `5 fps` (`s=4`, `4.8s`) | `700` steps (`34.4M` tok) | `1.75×` raw / `7.0×` `5fps` | `ID 24f@5fps`, **`4×` FPS (`96f@20fps`)**, **`6×` Horizon (`144f@20fps`)**, `Pause64`, Eviction (`τ=0.05` vs matched `Sink+W` on BOTH `w2ruler` & `2tier_w4`) |
| **Stage 5B:** `lerobot/berkeley_rpt` | **Moving wrist (`hand_image`)** | `30 fps` / `908` eps (`392.6k` f) | **`10 fps` (`s=3`, `2.4s`)** | `700` steps (`34.4M` tok) | `1.61×` raw / `4.83×` `10fps` | `ID 24f@10fps`, **`3×` FPS (`72f@30fps`)**, **`6×` Horizon (`144f@30fps`)**, `Pause64`, Eviction (`τ=0.05` vs matched `Sink+W`) + full `g_frame` distribution audit |

---

## 4. Pre-Registered Pass / Fail Gates & Hard Stop Conditions
- **Gate 0 (Tokenization Pre-Flight — RUN FIRST, `~$0.22`/dataset):**
  - `vq_psnr > 18.0 dB` (`bfloat16`), `flicker_aba <= 15%`, `>= 48` held-out val episodes with `length >= 160` frames. Abort training on that dataset immediately if Gate 0 fails.
- **Gate 1 (`utaustin_mutex`, Exterior 2nd Real Benchmark):**
  - **Anti-Overfit:** Best `val_ov < 3.0` and `val_ov - train_loss <= 0.6`.
  - **Pass:** `naive_helical_mean_rot` maintains ID parity (`<= +0.025` nats vs best `w2ruler` baseline) AND beats BOTH `w2ruler` baselines on `4× FPS Ch` (`>= -0.10` nats), `144f Ov & Ch` (`>= -0.08` nats), `Pause64 f76` (`>= -0.80` nats), and equal-KV `Evict Mid-ReExp`. `jacobian_helical_2tier_w4` judged strictly against `standard_mrope_2tier_w4` with exact `KL < 0.01`, reporting ALL of `Ov, St, Ch, Mid-ReExp, KL` transparently!
- **Gate 2 (`berkeley_rpt`, Moving Wrist-Camera Stress Test):**
  - **Safety Pass:** Zero regression on ID (`<= +0.03` nats vs `standard_mrope_w2ruler`) AND non-inferior (`<= +0.03` nats) on `144f` dense, while STILL winning on `3× FPS Ch` (`>= -0.05` nats) and `Pause64 f76` (`>= -0.50` nats). Log exact `g_frame` percentiles and KV retention honestly.
  - **Honest Failure Rule:** If moving-camera Helical loses by `> +0.05` nats on ID or `144f`, publish transparently as a scope boundary — NO post-hoc hyperparameter retuning!
- **Hard Budget Stop:** Run Stage 5A first, verify budget + Gate 1, then run Stage 5B. Stop immediately if cumulative spend reaches `$25.00` before convening Fresh Neon Area-Chair Reviewer #5.
