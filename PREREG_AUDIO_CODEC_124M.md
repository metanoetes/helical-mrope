# Pre-Registration: Phase 1 — 1D Audio Codec LM Pilot (`124M`, `500M` Tokens, 5 Arms)

- **Status:** LOCKED BEFORE ANY PHASE 1 GPU COMPUTE
- **Date:** 2026-12-25
- **Repository:** `/Users/peterwei/wokshop/helical-mrope`
- **Hard Cloud Budget Cap:** `<= $12.00` USD total across all 5 arms + CPU shard prep on Modal (`$4.29/hr` H100; hard per-arm wall cap `1,850s` = `$2.20/arm` -> `<= $11.00` max GPU ceiling)

---

## 1. Scientific Hypothesis & Scope

Following our Phase 0 real `facebook/dinov2-small` visual stream audit (`results/dinov2_real_stream_audit.md`), where per-slot deadzone + Boltzmann smooth-max (`coarse4_slotdz_lse`) passed 5/7 Stage-0 visual gates (`video_idle_room`, `video_walk_pause`, `video_street_cars`, `gui_app_cursor_h264`, `photo_handheld_6px_h264`), we execute **Phase 1** on the cleanest, highest-signal continuous non-text modality: **1D streaming neural audio codec language modeling**.

Core falsifiable claim:
> Replacing chronological index `t` with a **causal novelty-gated cumulative clock + 14-bit Dekker double-`bf16` helical damping + learnable per-KV-group dead-zone** inside unmodified FlashAttention (`124+4 = 128` GQA) improves in-distribution speech codec modeling, cuts speaking-rate (`0.5×/1.5×`) and ambient-noise-pause degradation, and sustains stable `8×–16×` (`11–22` minute) single-chapter audio extrapolation alongside untouched early-utterance recall — beating standard RoPE, a causal adaptation of Dec 2026 Convolutional Dynamic RoPE (`CD-RoPE`, `arXiv:2612.00675`), and 14-bit Dekker FoX at matched parameters and FLOPs.

---

## 2. Dataset, Codec, & Held-Out Evaluation Suites

1. **Codec:** `kyutai/mimi` semantic split-RVQ level 0 (`RVQ-0`, `12.5 Hz` = `80 ms/token`, codebook `0..2047`).
   - Special tokens: `<EOT> = 2048` (chapter boundary), `<CUE> = 2049` (frozen-clock acoustic state probe cue), padded `vocab_size = 2064` (16-aligned for TensorCores).
2. **Pretraining Corpus (Zero Epoch Repetition):**
   - Source: `anilkeshwani/mls-mimi-srvq_0` (Multilingual LibriSpeech English, CC BY 4.0, verified 99.958% exact match to `transformers.MimiModel.from_pretrained("kyutai/mimi")` in `fp32`).
   - Training shards: `train-01-of-22` through `train-06-of-22` (`~545M` tokens), grouped within each shard by `(speaker, book)` and sorted by `int(utterance)` so audiobook chapters remain contiguous, separated by `<EOT>`. Each arm consumes exactly **`500,170,752` fresh tokens** (`1,908` steps × `262,144` tok/step, `< 1.0` epoch).
   - Validation split: Official `validation` split (`3,807` utterances, `62` chapters, `710,632` tokens, `30` chapters `>= 16,384` tokens), chapter-ordered, strictly disjoint speakers/books.
   - Test split: Official `test` split (`3,769` utterances, `60` chapters, `701,326` tokens, `41` chapters `>= 8,192` tokens, `27` chapters `>= 16,384` tokens), chapter-ordered, strictly disjoint speakers/books + word-onset forced-alignment boundary mask (`aligned_token_start_time`).
3. **Held-Out OOD Speaking-Rate & Ambient-Noise Pause Suite (`VoiceBank-DEMAND`):**
   - `120` real held-out testset utterances from local `VoiceBank-DEMAND` (`clean_testset_wav` + `noisy_testset_wav`), resampled to `24 kHz` and encoded once locally with `kyutai/mimi` (`num_quantizers=1`, `fp32`) into `audit_data/voicebank_mimi_eval.npz` under 5 matched conditions (packed into continuous multi-utterance streams with exact binary `speech_mask` separating spoken utterances from inserted pauses):
     - `clean_1.0x`: normal speed + `0.5s` clean pauses
     - `clean_0.5x`: `0.5×` slow speech (`ffmpeg atempo=0.5`) + `0.5s` clean pauses
     - `clean_1.5x`: `1.5×` fast speech (`ffmpeg atempo=1.5`) + `0.5s` clean pauses
     - `clean_pause2s`: `1.0×` clean speech + `2.0s` silence pauses
     - `noisy_pause2s`: `1.0×` noisy speech (`noisy_testset_wav`) + `2.0s` matched ambient-noise pauses

---

## 3. Model Architecture & 5 Strictly Parameter-Matched Arms

Backbone: Llama-3-style `12L` SwiGLU GQA Transformer with RMSNorm and tied embeddings:
- `n_layers = 12`, `d_model = 1024`, `n_heads = 8`, `n_kv_heads = 4`, `d_head = 128`, `d_gate = 32`, `base_d_ff = 2304` (16-aligned per-layer `d_ff` matching holds total parameter spread `< 0.05%` around `~124.8M` params across all 5 arms).
- `rope_base = 10,000.0` (identical across all rotary arms).
- Training schedule (identical across all 5 arms, `seed = 0`): `T_train = 1024`, `micro_batch_size = 32`, `grad_accum = 8` (`262,144` tok/step), `1,908` steps (`500.17M` tokens), `bf16` + `torch.compile`, `AdamW(lr=6e-4 -> 6e-5 cosine, warmup=100, wd=0.1, betas=(0.9, 0.95), grad_clip=1.0)`.

| # | Arm Name | Mechanism |
|---|---|---|
| 1 | `standard_rope` | Standard GQA RoPE (`d_head = 128`, chronological index `t`) |
| 2 | `cd_rope_causal` | Causal depthwise-separable 1D-Conv (`k = 7`, left-padded) Dynamic RoPE predicting per-KV-group shift `Δt` (`p_t = t + Δt`, learnable bounded amplitude, zero-init at step 0), pre-empting Dec 2026 `arXiv:2612.00675` |
| 3 | `fox_dekker_scalar` | 14-bit Dekker Forgetting Transformer (`clock_mode="fox"`, scalar forget gate, no rotary phase) |
| 4 | `helical_gqa_v21` | Paper 1 v2.1 GQA Helical State-Gated RoPE (`124+4` Dekker double-`bf16`, causal L2-normalized EMA novelty, role-split `hk=0` hard-zero floor `eps_0 == 0` vault + `hk=3` `init_eps = 0.85` ruler, temporal Value rotation, `tau = 0`) |
| 5 | `helical_gqa_v21_deadzone` | `helical_gqa_v21` + learnable per-KV-group dead-zone `tau_k = softplus(deadzone_beta_k)` (`init_deadzone = 0.06`, `48` total extra scalars across 12 layers) |

---

## 4. Immutable Go / No-Go Kill Gates

Every gate is evaluated strictly on the unprobed checkpoint (except G-B3b's 100%-frozen-clock readout format probe, verified bitwise `0.0` clock drift):

- **G-B1 — In-Distribution Speech Codec NLL (`MLS test`, `T = 1024`):**
  - **PASS** iff `min(NLL(helical_gqa_v21), NLL(helical_gqa_v21_deadzone)) <= NLL(standard_rope) - 0.020` nats **AND** strictly beats both `cd_rope_causal` and `fox_dekker_scalar`.
- **G-B2 — Zero-Shot Speaking-Rate & Noisy-Pause Invariance (`VoiceBank-DEMAND`):**
  - **G-B2a (Degradation Reduction):** Measure speech-only transition NLL (`speech_mask == 1` and `y_t != x_t`) degradation `Δ_cond = NLL(cond) - NLL(clean_1.0x)` averaged over `{clean_0.5x, clean_1.5x, noisy_pause2s}` (and report each condition individually, plus raw full-sequence NLL). **PASS** iff `helical_gqa_v21_deadzone` reduces mean positive degradation by `>= 30%` relative to BOTH `standard_rope` and `cd_rope_causal` (or strictly beats both in absolute NLL across all 3 perturbed regimes when degradation is near zero).
  - **G-B2b (Clock Rate Invariance):** On `clean_0.5x` vs `clean_1.0x` (`~1.9×` raw frame doubling), `helical_gqa_v21_deadzone`'s mean vault-group (`hk = 0`) cumulative clock advance ratio `C(0.5x) / C(1.0x)` across `L0..L11` is **`< 1.35×`**.
- **G-B3 — Zero-Shot `8×–16×` Long-Audio Extrapolation & Early-Utterance Recall:**
  - **G-B3a (Unprobed Single-Chapter Audiobook Extrapolation on `MLS test`):** Evaluate unprobed per-quarter NLL `Q1..Q4` on contiguous single-speaker chapters at `T ∈ {1024, 4096, 8192, 16384}`. **PASS** iff best helical arm keeps `Q4(16k) - Q1(16k) <= +0.15` nats AND beats both `standard_rope` and `cd_rope_causal` by `>= 0.50` nats at `T = 16,384`.
  - **G-B3b (Untouched Early-Utterance Recall at `T = 8,192`):** On the cloned 100%-frozen-clock multi-key acoustic state benchmark (`250`-step short-context format probe at `T = 1024`, zero-shot OOD eval at `T = 4096, 8192`), best helical arm achieves **`>= +40 pp`** higher untouched early-utterance recall than `fox_dekker_scalar` at `T = 8,192` (while also reporting overwritten-state accuracy and 100%-zero-probe delayed spoken-phrase echo `ΔNLL` at `1k, 4k, 8k`).

### Secondary Diagnostics (Logged, Non-Gating)
- Unsupervised **word-boundary clock lift** (`E[g_t | word_onset] / E[g_t | mid_word]`) on `MLS test` forced alignments.
- Clock advance ratio on `noisy_pause2s` vs `clean_1.0x` and `clean_pause2s` vs `clean_1.0x`.
- End-to-end training & `16k` inference `tokens/sec` on H100.

### Failure Discipline
If **any** of G-B1, G-B2, or G-B3 fails, record the literal FAIL verdict and diagnostic root cause in `SUMMARY_AUDIO_CODEC_124M.md` and stop GPU spend without moving goalposts.
