# Stage 15 & Stage 16 Post-Run Gate Scorecard & Budget Reconciliation (`v2.1.3`)

This standalone post-run scorecard audits every pre-registered gate from the immutably locked pre-registrations [`PREREG_STAGE15_V2_EVENT_EVICT.md`](PREREG_STAGE15_V2_EVENT_EVICT.md) and [`PREREG_STAGE16_V21_NOPE_AND_SYSTEMS.md`](PREREG_STAGE16_V21_NOPE_AND_SYSTEMS.md) against committed raw JSON artifacts in `results/`.

## 1. Formal Gate Scorecard (`H15` & `H16`)

| Gate | Pre-Registered Criterion | Raw JSON Artifact | Measured Outcome | Verdict |
|---|---|---|---|---|
| **H15-A** | Compressed-`t_pos` front-end frame dedup across all 8 thresholds cannot match patch-level `EventEvict` without degrading active `144f` NLL | [`stage15a_dedup_compressed_3seed.json`](results/stage15a_dedup_compressed_3seed.json) | Arch-only stays flat at `DistOnly 4.277–4.306`; Full-Stream explodes `144f Ov` `1.175 → 1.471` (`L1 .040`) / `1.736` (`VQFrac .45`) while `DistOnly` (`3.929–4.128`) still trails `EventEvict` (`3.63–3.66`) | **PASS** |
| **H15-B1 / B2** (`v2.0`) | 2-ch `(7,12,12)` matches 4-ch `(1,0,1)` on `DistOnly` / `Swap128` with `0/96` Exact `Pause64` freezes | [`stage15b_event_evict_2ch_3seed.json`](results/stage15b_event_evict_2ch_3seed.json) | Tightest `KL 0.00029` & `99.96%` `Swap128` retention, but missed distant-memory targets (`DistOnly 3.702` vs `3.628`, `Swap128 +1.402` vs `+1.714`, `1/96` Exact `Pause64` freeze on `s202`) — triggering Stage 16A causal diagnosis | **FAIL** *(disclosed; motivated Stage 16A)* |
| **H16-A1** (`v2.1`) | `2ch+2NoPE` (`(6,12,12)+2NoPE`) beats `v2.0`: mean `DistOnly < 3.67`, mean `Swap128 > +1.55`, `0/96` Exact `Pause64` freezes, `KL(τ=.005) <= 0.0005` | [`stage16a_event_evict_2ch_nope_3seed.json`](results/stage16a_event_evict_2ch_nope_3seed.json) | Mean `DistOnly = 3.658 ± 0.114` (`2/3` seeds vs `v2.0`), `Swap128 = +1.588` dense (`3/3`s) / `+1.579` evicted (`2/3`s), `0/96` Exact `Pause64` freezes, `KL(τ=.005) = 0.000323`, `α_p95 = 0.0115` | **PASS (mean)** *(wider 3s SD & co-equality with `(1,0,1)` disclosed)* |
| **H16-A2** (`v2.1`) | Within `+0.03` nats of 4-ch `(1,0,1)` on `DistOnly` (`<= 3.66`), `Swap128 >= +1.56`, `>= 99.0%` `Swap128` eviction retention at `τ=.005` | [`stage16a_event_evict_2ch_nope_3seed.json`](results/stage16a_event_evict_2ch_nope_3seed.json) | `DistOnly = 3.658` (paired `Δ = +0.0291`, 95% $t$-CI `[-0.361, +0.419]` — passes mean gate, does **not** establish statistical equivalence within `0.03` nats), `Swap128 = +1.588 / +1.579` (`99.44%` retained dense mean log-odds response at `13.83%` KV, `98.18%` dir. sens., `0.78%` preference reversal, `7.81%` top-1 change) | **PASS (mean only)** |
| **H16-B1** | Controlled same-container 5-arm `81.9M` compiled training timing (superseding cross-stage ratios) | [`stage16b_v3_same_container_h100.json`](results/stage16b_v3_same_container_h100.json) | Warmed-up same-H100 (`0.03%` drift): `M-RoPE 121.62 ms`, `(1,0,1) +8.49%`, `v2.1 +8.56%`, `(1,1,1) +9.30%`, `v2.0 +9.72%`; `λ=0` vs `λ>0` gap is `+0.75%` (retracting cross-stage `~14%` estimate) | **PASS** |
| **H16-B2** | `197M d_h=128` 2-ch `-2` sentinel `CUDAGraph` passes 128-step parity (`>= 99.0%`), `0` clamps, matching/beating 4-ch streaming decode | [`stage16b_timing_and_2ch_cudagraph_h100.json`](results/stage16b_timing_and_2ch_cudagraph_h100.json), [`stage16b_v3_same_container_h100.json`](results/stage16b_v3_same_container_h100.json) | `100.0%` top-1 parity (`128` steps across frame boundary, `0` clamps; weight-grafted `197M` explicitly disclosed); same-container vs trained `M-RoPE`: `1.68× / 2.25× / 2.89×` decode, `3.79×–4.20×` VRAM (`-26.82 GiB` at `B=32`) | **PASS** *(weight-grafted scope disclosed)* |

---

## 2. Budget & Checkpoint Audit Trail

| Stage / Run | JSON Artifact | Estimated Modal H100 Spend | Notes |
|---|---|---:|---|
| Stage 15A (`compressed_t_pos` dedup, 3s) | `results/stage15a_dedup_compressed_3seed.json` | `$0.205` | Strictly under Stage 15 cap |
| Stage 15B (`v2.0` 2-ch `(7,12,12)`, 3s) | `results/stage15b_event_evict_2ch_3seed.json` | `$1.152` | 3 checkpoints archived locally (`s42/101/202`) |
| **Stage 15 Subtotal** | — | **`$1.357`** | Under Stage 15 budget |
| Stage 16A (`v2.1` `2ch+2NoPE`, 3s) | `results/stage16a_event_evict_2ch_nope_3seed.json` | `$4.336` | 3 checkpoints archived locally (`s42/101/202`) |
| Stage 16B-v1 (timing + 2-ch `197M` parity) | `results/stage16b_timing_and_2ch_cudagraph_h100.json` | `$0.751` | Logged `100.0%` 128-step parity |
| Stage 16B-v2 (clean systems probe) | `results/stage16b_v2_clean_systems_h100.json` | `$0.683` | Diagnosed 6-step warmup odd-$n_t$ Inductor quirk |
| Stage 16B-v3 (matched-12w + paired `197M` CG) | `results/stage16b_v3_same_container_h100.json` | `$1.041` | Final camera-ready same-container systems closure |
| **Stage 16 Subtotal vs. `$6.00` Cap** | — | **`$6.811`** | **Candid overrun disclosure: `+$0.811` (`+13.5%`) over initial `$6.00` cap** due to running two extra peer-review audit rounds (`16B-v2` and `16B-v3`) |

**Checkpoint Publication Status:** The Hugging Face repository (`huggingface.co/metanoetes/helical-mrope`) currently hosts the `52` Stages 1–14 checkpoints; the `6` newest Stage 15B (`v2.0`, 3 seeds) and Stage 16A (`v2.1`, 3 seeds) checkpoints are preserved locally on the Modal volume pending a batched Hub upload.
