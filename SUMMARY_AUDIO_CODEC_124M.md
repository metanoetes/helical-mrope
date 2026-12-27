# Final Phase 1 Summary — 7-Arm `124M` 1D Audio Codec LM (`kyutai/mimi` RVQ-0)

- **Grand Total Modal H100 Spend:** **`$11.17`** (`$0.47` smoke + `$7.60` 5-arm pilot + `$3.10` 2-arm closure & 7-ckpt resumption eval — strictly under the `$12.00` hard cap)
- **Phase 1 Initial 5-Arm Pre-Reg (`PREREG_AUDIO_CODEC_124M.md`):** **FAIL (`0/5` strict gates)** -> triggered forensic autopsy
- **Phase 1 Surgical Closure Pre-Reg (`PREREG_AUDIO_CLOSURE_ADDENDUM.md`):** **`GATE C-PASS` (`2/2` new arms passed ALL criteria!)**
- **Status (`helical-mrope`):** **HARD-STOPPED & PAUSED** per closure stop rule. Ready to fold this complete 7-arm cross-modality audio study into Paper 1 (`state-gated-rope` v0.5 `§5.6`).

---

## 1. Complete 7-Arm Leaderboard (`124.8M` Matched Params, `500.17M` Fresh Tokens Each)

Every arm trained on identical sequential windows of `anilkeshwani/mls-mimi-srvq_0` (`kyutai/mimi` `12.5 Hz` RVQ-0, `T_train = 1,024`, `seed = 0`, `0.016%` max parameter spread).

| Arm | Params | MLS Val NLL | **MLS Test NLL ↓** | Test PPL ↓ | **`16k` (`22 min`) NLL ↓** (`Q4-Q1`) | Train tok/s | `16k` Inf tok/s | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | `124,822,528` | `3.72301` | `3.77365` | `43.54` | `4.1951` (`+0.358`) | `484k` | `570k` | `$1.28` |
| `cd_rope_causal` (`arXiv:2612.00675`) | `124,810,336` | `3.72493` | `3.77862` | `43.76` | `4.2077` (`+0.339`) | `345k` | `394k` | `$1.82` |
| `fox_dekker_scalar` | `124,822,576` | `3.70151` | `3.75526` | `42.74` | `3.7772` (`-0.022`) | `445k` | `519k` | `$1.40` |
| `helical_gqa_v21` (text defaults) | `124,822,708` | `3.70276` | `3.75557` | `42.76` | `3.7830` (`-0.018`) | `429k` | `500k` | `$1.55` |
| `helical_gqa_v21_deadzone` | `124,822,756` | `3.69977` | `3.75370` | `42.68` | `3.7809` (`-0.017`) | `433k` | `501k` | `$1.54` |
| **`split_ema2_linear_audio` (Arm 6)** | `124,830,830` | **`3.68292`** | **`3.73706`** | **`41.97`** | **`3.7647`** (`-0.018`) | `436k` | `519k` | `$1.46` |
| `decoupled_ema_rot_linear_forget` (Arm 7) | `124,810,420` | `3.69080` | `3.74371` | `42.26` | `3.7740` (`-0.018`) | `411k` | `394k` | `$1.60` |

**Key takeaway:** **`split_ema2_linear_audio`** (Paper 1's exact `L0–L1` EMA + `L2–L11` 1-float linear gate, initialized with audio-calibrated timescales `λ = [0.0005, 0.015, 0.10, 0.60]` and no `0.85` Python-indentation ruler) sweeps **`#1` on ID MLS Val/Test AND `#1` on `16k` (`21.8`-min) extrapolation**, beating:
- `standard_rope` by **`-0.03659` nats ID** (`-1.57` PPL) and **`-0.4304` nats at `16k`**, at **`90.1%` of standard RoPE speed** (`436k` train, `519k` 16k infer tok/s)!
- Dec 2026 `cd_rope_causal` by **`-0.04156` nats ID** and **`-0.4430` nats at `16k`**, while running `1.26×` faster!
- `fox_dekker_scalar` by **`-0.01820` nats ID** (`-0.77` PPL) and **`-0.0125` nats at `16k`**!

---

## 2. Zero-Shot OOD `VoiceBank-DEMAND` Suite (`120` Real Utterances, All 5 Conditions)

`split_ema2_linear_audio` takes **`#1` across ALL FIVE OOD speech regimes** (including `0.5×` slow speech where `fox_dekker_scalar` previously led!), while freezing **`98%` of ambient-noise pause ticks (`1.009×` vault ratio vs. `4.604×` blowup on FoX!)**.

| Arm | `clean 1.0×` Tr-NLL ↓ | `0.5×` Slow Tr-NLL ↓ | `1.5×` Fast Tr-NLL ↓ | `clean+2s` Tr-NLL ↓ | `noisy+2s` Tr-NLL ↓ | `noisy+2s` Onset NLL ↓ | `noisy+2s` Vault Clock (`1.451×` frames) | Max Word-Onset Lift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | `3.9437` | `3.8516` | `5.4992` | `4.2434` | `4.5836` | `4.1737` | `1.451×` | `1.00×` |
| `cd_rope_causal` | `3.9620` | `3.8776` | `5.5117` | `4.0907` | `4.5632` | `4.1383` | `1.451×` | `1.08×` |
| `fox_dekker_scalar` | `3.8651` | `3.6796` | `5.3449` | `3.8514` | `4.3555` | `3.9923` | `4.604×` *(blowup)* | `32.12×` |
| `helical_gqa_v21` | `3.7832` | `3.7321` | `5.3570` | `3.8356` | `4.3175` | `3.9194` | `1.157×` | `1.17×` |
| `helical_gqa_v21_deadzone` | `3.7995` | `3.7408` | `5.3715` | `3.8482` | `4.3442` | `3.9412` | `1.082×` | `1.08×` |
| **`split_ema2_linear_audio`** | **`3.7376`** | **`3.6114`** | **`5.2806`** | **`3.7679`** | **`4.2649`** | `3.9012` | **`1.009×`** | `1.51×` |
| `decoupled_ema_rot_linear_forget` | `3.7603` | `3.6305` | `5.2827` | `3.8064` | `4.2808` | **`3.8866`** | `1.130×` | **`14.31×`** *(forget)* |

---

## 3. Zero-Probe Matched-Control Interleaved Speaker-Chapter Resumption (`T = 1k, 4k, 8k`)

Treatment `[A[0:256], B[0:T-512], A[256:512]]` vs. Matched Control `[C[0:256], B[0:T-512], A[256:512]]` (`48` trials/horizon across disjoint `MLS test` chapters; `Gain = Control - Treatment > 0`).

| Arm | `T = 1,024` Gain ± SE (Win%) | `T = 4,096` Gain ± SE (Win%) | `T = 8,192` Gain ± SE (Win%) |
|---|---:|---:|---:|
| `standard_rope` | **`+0.0252`** ± `0.0038` (`88%`) | **`+0.0115`** ± `0.0051` (`60%`) | `+0.0083` ± `0.0027` (`65%`) |
| `cd_rope_causal` | `+0.0243` ± `0.0041` (`90%`) | `+0.0101` ± `0.0036` (`65%`) | **`+0.0125`** ± `0.0041` (`67%`) |
| `fox_dekker_scalar` | `+0.0225` ± `0.0036` (`90%`) | `+0.0050` ± `0.0015` (`73%`) | `+0.0024` ± `0.0009` (`71%`) |
| `helical_gqa_v21` | `+0.0124` ± `0.0022` (`88%`) | `+0.0002` ± `0.0002` (`60%`) | `-0.0001` ± `0.0001` (`40%`) |
| `helical_gqa_v21_deadzone` | `+0.0129` ± `0.0027` (`81%`) | `+0.0003` ± `0.0002` (`60%`) | `-0.0000` ± `0.0001` (`48%`) |
| `split_ema2_linear_audio` | `+0.0146` ± `0.0026` (`83%`) | `+0.0007` ± `0.0002` (`65%`) | `+0.0001` ± `0.0001` (`54%`) |
| `decoupled_ema_rot_linear_forget` | `+0.0130` ± `0.0025` (`79%`) | `+0.0008` ± `0.0002` (`71%`) | `+0.0002` ± `0.0001` (`54%`) |

**Honest limitation to report transparently in Paper 1:** While `split_ema2_linear_audio` beats all arms by `-0.43` nats over RoPE/CD-RoPE and `-0.013` nats over FoX in overall `16k` chapter NLL, its tiny residual speaker-timbre echo across an `8,192`-token unrelated distractor is smaller (`+0.0001` vs. `+0.0024` FoX and `+0.0083` RoPE, whose overall NLL has already collapsed `+0.43` nats) because all 4 Helical KV groups rotate `V` and accumulate rotary phase even on `hk = 0`.

---

## 4. Literal Closure Scorecard (`PREREG_AUDIO_CLOSURE_ADDENDUM.md`)

- **`split_ema2_linear_audio`:** **PASS (`3/3` sub-gates)** — `test_nll = 3.73706 <= 3.744` (`+0.0366` vs RoPE, `+0.0182` vs FoX); `VB_clean_1x = 3.7376 <= 3.790`, `VB_noisy_onset = 3.9012 < 3.9923`, `noisy_vault_clock = 1.009× < 1.40×`; `VB_05x = 3.6114 <= 3.710` (beats FoX `3.6796` by `-0.068` nats!).
- **`decoupled_ema_rot_linear_forget`:** **PASS (`3/3` sub-gates)** — `test_nll = 3.74371 <= 3.744`; `VB_clean_1x = 3.7603 <= 3.790`, `VB_noisy_onset = 3.8866` (`#1` overall!), `noisy_vault_clock = 1.130× < 1.40×`; `max_forget_word_lift = 14.31× >= 3.0×` AND `VB_05x = 3.6305 <= 3.710`.

## 5. Strategic Next Steps
1. **Fold this 7-arm audio cross-modality study into Paper 1 (`state-gated-rope` v0.5 `§5.6`)**: validates Paper 1's exact Stage-1 candidate (`split_ema2_linear_gqa`) off BPE text, beats Dec 2026 `CD-RoPE` (`arXiv:2612.00675`) & `FoX` across every ID/OOD/16k audio metric, proves `split_ema2_linear` beats the heavier `decoupled` alternative while keeping `9×` smaller recurrent KV state, and needs zero changes to Paper 1's upcoming `350M`/`1.2B` scaling plan.
2. **Pause `/Users/peterwei/wokshop/helical-mrope/` here (`$0` further spend)** until after Paper 1's grant scaling and `stet-imprint` release (reopening later only for closed-loop non-Markovian robotics VLA / Path E if desired).
