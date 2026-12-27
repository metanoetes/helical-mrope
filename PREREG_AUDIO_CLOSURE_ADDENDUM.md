# Pre-Registration Addendum: Surgical 2-Arm Audio Closure (`<= $3.50` Cap)

- **Parent Pre-Registration:** `PREREG_AUDIO_CODEC_124M.md` (Phase 1 completed at `$8.07` total; literal verdict FAIL `0/5` strict gates)
- **Status:** LOCKED BEFORE CLOSURE GPU COMPUTE
- **Date:** 2026-12-25
- **Hard Spend Cap:** `<= $3.60` USD (`<= $11.70` grand total across all of Phase 1, strictly inside the original `$12.00` ceiling). **ZERO further audio or VLM GPU spend after this run regardless of outcome.**

---

## 1. Motivation From Forensic Autopsy of Phase 1

Our 5-arm pilot (`SUMMARY_AUDIO_CODEC_124M.md`) exposed a sharp mechanistic split between `fox_dekker_scalar` and `helical_gqa_v21[_deadzone]`:
1. `fox_dekker_scalar` learned sub-second forgetting half-lives (`g1=7.5`, `g2=3.3`, `g3=0.4` tok) and sharp `3.60×` mean / `32.12×` max unsupervised word-onset curtains — **but** its stateless linear gate exploded `23.6×` on unseen VoiceBank ambient-noise pauses (`4.604×` vault ratio) and lagged Helical by `+0.082` to `+0.100` nats on OOD `VoiceBank clean_1.0x` and `+0.073` nats on `noisy+2s` onset.
2. `helical_gqa_v21` beat `standard_rope` and Dec 2026 `cd_rope_causal` on every metric and beat FoX on 4/5 OOD VoiceBank regimes — **but** had zero sub-second forgetting heads (`g3` half-life = `19.7` tok = `1.6s`), wasted `hk=3` on Paper 1's `0.85` Python-indentation ruler, and its bounded cosine-EMA could not form impulsive word-onset barriers (`1.06×` lift). Deadzone hurt all 5 VoiceBank transition NLLs.

---

## 2. Two New Strictly Parameter-Matched (`124.82M`, `< 0.05%` Spread) Arms

Trained on the **exact cached** `500,170,752`-token `MLS Mimi RVQ-0` shards (`seed = 0`, `1,908` steps, `T_train = 1024`, identical optimizer & schedule):

- **Arm 6 (`split_ema2_linear_audio`):**
  - `L0–L1`: `clock_mode="ema"` (NO deadzone, `n_zero_floor_groups=1`, `eps_init=[0.0, 0.02, 0.05, 0.10]`, audio-calibrated `λ_init=[0.0005, 0.015, 0.10, 0.60]`).
  - `L2–L11`: `clock_mode="linear"` (`g_{t,k} = sigmoid(u_{t,k} + b_k)`, `b_init=[-4.5, -2.0, -0.5, 1.0]`, `λ_init=[0.0005, 0.015, 0.10, 0.60]`), full Q/K/V rotary phase + 14-bit Dekker `124+4`.
- **Arm 7 (`decoupled_ema_rot_linear_forget`):**
  - All 12 layers decouple the **Rotary Phase Odometer** $C^{\text{rot}}_{t,k}$ from the **Helical Forget Barrier** $D^{\text{forget}}_{t,k}$ inside the same `124+4` FlashAttention head:
    - $C^{\text{rot}}_{t,k} = \sum g^{\text{ema}}_{t,k}$ (distribution-free relational cosine-EMA, `eps_init=[0.0, 0.02, 0.05, 0.10]`, `hk=0` hard-zero floor) drives all Q/K/V rotary phases.
    - $D^{\text{forget}}_{t,k} = \sum f_{t,k}$ drives Dekker channels `124:128`: vault group `hk=0` is EMA-protected (`f_{t,0} = λ_0 g^{\text{ema}}_{t,0}`, `λ_0 = 5e-4`, immune to OOD noise blowup), while `hk=1..3` use unbounded FoX-style linear forget gates `f_{t,k} = softplus(-(u^{\text{forget}}_{t,k} + b_k))` initialized at `[0.015, 0.10, 0.60]` for impulsive sub-second word-onset curtains without stretching rotary wavelengths.

---

## 3. Clean Zero-Probe Long-Context Evaluation Across All 7 Cached Checkpoints

Replaces the under-converged 250-step `<CUE>` probe with **100% Zero-Probe Matched-Control Interleaved Speaker-Chapter Resumption** at `T ∈ {1024, 4096, 8192}` (`48` trials/horizon across disjoint `MLS test` speakers/chapters):
- **Treatment:** `[Chapter_A[0:256], Chapter_B[0:T-512], Chapter_A[256:512]]` (length `T`)
- **Matched Control:** `[Chapter_C[0:256], Chapter_B[0:T-512], Chapter_A[256:512]]` (exact same length `T` and identical `B -> A[256:512]` speaker-switch transition, differing ONLY in whether `Chapter_A[0:256]` was heard `T - 512` tokens earlier!)
- **Metric:** `Resumption_Gain = NLL(A[256:512] | Control) - NLL(A[256:512] | Treatment)` (strictly `> 0` iff the model retains early Speaker A memory across a `5–11` minute Speaker B distractor).

---

## 4. Immutable Closure Decision Gate (Fold Into Paper 1 vs. Archive)

- **Gate C-PASS (Upgrade & Fold Into Paper 1 `state-gated-rope` v0.5):**
  1. Best of `{Arm 6, Arm 7}` reaches `MLS test` ID NLL **`<= 3.744`** (`>= 0.010` nats better than both `helical_gqa_v21_deadzone` `3.7537` and `fox_dekker_scalar` `3.7553`, and `>= 0.030` better than `standard_rope` `3.7737`), **AND**
  2. Beats `fox_dekker_scalar` on `VoiceBank clean 1.0x` (`<= 3.790` tr-NLL) and `noisy+2s` onset while keeping `noisy+2s` vault clock ratio **`< 1.40×`** (vs. FoX `4.604×`), **AND**
  3. Achieves either **`>= 3.0×`** max word-onset lift on non-vault groups OR closes **`>= 50%`** of the `0.5×` slow-speech gap to FoX (`<= 3.710` tr-NLL) OR beats `fox_dekker_scalar` on `T=8192` matched-control speaker resumption gain.
- **Hard Stop Rule:** Regardless of C-PASS or C-FAIL, **pause standalone `helical-mrope` Paper 2 immediately after this run**, fold the complete 7-arm audio cross-modality study into Paper 1 `state-gated-rope` v0.5, and redirect effort to `stet-imprint` (`$0` GPU) + Paper 1 grant scaling.
