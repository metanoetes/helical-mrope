# Helical M-RoPE: Event-Clock Temporal Indexing & Trainable Physical KV Eviction for Causal Video World Models

**Author:** Peter Wei (`peterwei.org`)  
**Paper & Artifacts:** [`PAPER.md`](PAPER.md) · [`paper/main.tex`](paper/main.tex) · [`paper/helical_mrope.pdf`](paper/helical_mrope.pdf) · [`FINAL_PAPER_SUMMARY.md`](FINAL_PAPER_SUMMARY.md) · **Checkpoints:** [`huggingface.co/metanoetes/helical-mrope`](https://huggingface.co/metanoetes/helical-mrope)  
**Companion Papers:** Paper 1A [`state-gated-rope`](https://github.com/metanoetes/state-gated-rope) (1D event-clock RoPE & TPU JAX/Pallas scaling) · Paper 2 [`gauge-rope`](https://github.com/metanoetes/gauge-rope) (Non-Abelian Graded-Fiber $SO(3)\oplus 1$, `v1.1`)

Causal video Transformers (`M-RoPE`, `VideoRoPE`, `HoPE`) advance temporal phase by wall-clock frame index $t$, causing rotary phase drift, closed-loop visual collapse, and post-pause freezing under variable frame rates (`3×–4×` FPS), idle pauses (`Pause64`), and long-horizon rollouts (`5×–6×` training length). Fixed-window truncation (`StreamingLLM` / `Sink+W`) stabilizes short horizons only by amputating long-range memory.

**Helical M-RoPE** resolves both failure modes inside unmodified FlashAttention and `FlexAttention` (**zero custom attention kernels**, `-0.09%` to `-0.36%` *fewer* parameters than matched `M-RoPE`):

1. **Strictly Raster-Causal `2D+T` Event Clock (`naive_helical_mean_rot`):** Replaces wall-clock $t$ with a 1-frame-lagged, patch-matched causal EMA dead-zone clock $C_{f,k} = \sum_{\tau < f} g_{\tau,k}$ (`0.000000` future-patch leak, pre-$\tanh$ `1/K` FPS-linear mean pooling, exact intra-frame `(H,W)` identity) and 14-bit Dekker double-`bf16` exponential decay (`value_mode="none"`, QK-only).
2. **Zero-Channel-Cost Key-Folded Log-Novelty Bias & 2-Tier Physical KV Eviction (`jacobian_helical_2tier_w4`):** Folds the per-patch key-only scalar log-novelty softmax bias $b_{n,k} = \log(g_{f_n,p_n,k} + \varepsilon)$ (log-linear annealing $\varepsilon: 50 \to 10^{-4}$ via zero-recompile `jacobian_eps_buf`) directly into the 4 existing Dekker key channels on archive KV groups (`hk = 0, 1`) paired with fixed $O(1)$ local sliding-window rulers (`hk = 2: W = 4`, `hk = 3: W = 2`). Near-static patches ($g_{f,p,k} \le \tau$) receive vanishing softmax weight and are **physically evicted in-place from the KV cache** (`attn_mask=None`, `W_prot = 0`, finite `-2048.0` Dekker sentinel for ragged batches).

![Flagship 5 fps 3.2s Zero-Action Pause64 Resumption (81.9M Action-Conditioned DROID)](results/rollout_visuals_stage9d1/stage9d1_5fps_pause64_3p2s_ep0.png)

*Figure 1 (`Stage 9D-1` `s42` ep0, backed by `Stage 11A` 3-seed `96`-rollout closure across `{42, 101, 202}` on `81.9M` action-conditioned DROID, `5 fps 3.2s Zero-Action Pause64 Resumption`, `T=0.85`): `Copy`, `M-RoPE (2-tier)`, `Sink(2)+W(22)`, and authentic `FoX (2-tier)` (ICLR 2025) freeze heavily (`60/96`, `27/96`, and `59/96` exact freezes; `R(2+1)D` FVD `123.7–135.2`, I3D `1092–1205`), while `Jacobian (2-tier)` dense and physically evicted (`5.5%–6.4%` KV) cleanly articulate the arm across all 3 seeds (`0/96` exact `[0,0,0]`, `6–7/96` near freezes; `R(2+1)D` FVD `101.3–104.6`, I3D `850–920`). Under low-temperature `T=0.50` decoding, all models freeze heavily, though `Jacobian (2-tier)` still cuts exact freezes `~3×` vs. `M-RoPE`/`FoX` (`32–37/96` exact / `79–84/96` near vs. `93/96` `M-RoPE`, `87/96` `FoX`, `68/96` `Sink+W`, and parity `33/96` `CoPE`).*

---

## Headline Verified Results

All tables, effect sizes, metric quarantines, and honest limitations are compiled in [`FINAL_PAPER_SUMMARY.md`](FINAL_PAPER_SUMMARY.md) and backed by raw JSON logs in [`results/`](results/).

| Benchmark / Axis | Matched Baseline (`M-RoPE 2-tier` / `Sink+W`) | **Helical / Jacobian M-RoPE** | Source JSON |
|---|---|---|---|
| **DROID `81.8M` Uncond (3 seeds)** | `144f`: `1.253/4.398`, `MidRe`: `3.857`, `Pause64 Δ`: `+1.017` | **Jac 2-tier (`3/3` seeds):** `1.192/4.003`, `MidRe 3.334`, **`+0.058` (`17.5×`↓)**, `89.1%` ev (`KL 0.0012`) | [`stage8c_82m_multiseed.json`](results/stage8c_82m_multiseed.json) |
| **Moving Wrist Cam `berkeley_rpt` (3 seeds, `48` rollouts)** | Dense: `20.66 dB` (`13.36` Mot); `Sink+W`: `21.53 dB` (`14.54` Mot) | **Jac evict (`13.4%` KV):** **`22.74 dB` (`+2.07/+1.20 dB`, 16-clip 95% CI `[+1.34,+2.81]` / `[+0.57,+1.86]`)**, **`14.89` Mot (`+1.09 > copy`)**, `0.8046 SSIM`, `0.1319 LPIPS` | [`stage9c_berkeley_3seed.json`](results/stage9c_berkeley_3seed.json) |
| **Action-Cond `4.05M` DROID `81.9M` (3 seeds) & `197M`** | `82M`: `MidRe 3.244`, `Pause64 Δ +0.977`; `197M`: `AppMMD² 4.67–7.26` | **`82M` (`3/3` seeds):** `MidRe 2.758`, **`20.5×`↓ Pause** (`89.7%` ev); **`197M` (`s42`):** **`#1 AppMMD² 1.80`**, **`#1 Mot 13.36 dB`**, `+14.2%` train overhead | [`stage8b_v2_action_cond_82m.json`](results/stage8b_v2_action_cond_82m.json), [`stage9a_197m_scaling.json`](results/stage9a_197m_scaling.json) |
| **`5 fps 3.2s Pause64` Resumption (`3 seeds`, `96` rollouts, `81.9M`)** | `T=0.85`: `M-RoPE 60/96`, `FoX 59/96`, `Sink+W 27/96`, `CoPE 4/96` exact (`R(2+1)D 116.5–135.2`); `T=0.50`: `93 / 87 / 68 / 33` of `96` | **Jac dense / `6.4%` / `5.5%` KV:** `T=0.85`: **`0/96` exact `[0,0,0]`**, `6–7/96` near, **`R(2+1)D 101.3–104.6`**, **I3D `850–920`**; `T=0.50`: `32–37/96` exact (`79–84/96` near) | [`stage11a_3seed_flagship_rollouts.json`](results/stage11a_3seed_flagship_rollouts.json) |
| **Matched `82M` `FoX` / `EMA-FoX` / `CoPE` Head-to-Head (`3s` Tables 1, 3, & `384` `15 fps` rollouts)** | `FoX`: `59/96` `T=0.85` frz, `MidRe 3.029`, `W_prot=0` 3s-mean `KL 4.20±1.85 / 8.99±3.13`; `EMA-FoX`: `11/32` near, evict `KL 0.09–0.10`; `CoPE`: `Pause64 Δ +0.282`, 3s `AppMMD² 5.48`, `1.83×` VRAM, non-evictable | **Jac 2-tier:** beats `FoX` `3/3` seeds (`MidRe`, `Pause64 Δ`, `1,898×–13,192×`↓ evict KL), beats `CoPE` `3/3` seeds (`Pause64 Δ` `3.5×–5.9×`↓, `Pause64` FVD, 3s `AppMMD² 2.34 vs 5.48`), **`14×–203×`↓** evict KL vs `EMA-FoX` (`CoPE` leads dense `MidRe` & `15 fps` FVD at `1.83×` VRAM / `3.5×` rollout cost) | [`stage10b_fox_cope_3seed.json`](results/stage10b_fox_cope_3seed.json), [`stage11a_3seed_flagship_rollouts.json`](results/stage11a_3seed_flagship_rollouts.json) |
| **Exploratory External `BAIR` `64×64` Anchor (`77M`, `s42`, live `iVideoGPT` `62.13` FVD)** | `1→15 (K=25)`: `FVD_vq 63.1–67.6`; `P64 (T=.85)`: `M-RoPE 291.4 / 18.76 dB`, `FoX 264.6 / 19.21 dB` (`W_prot=0` KL `1.794`), `CoPE 243.7 / 19.39 dB` (`2.16×` tr.), `Sink+W 246.3 / 19.78 dB` | **Jac 2-tier (`76.9M`, `+10.6%` tr.):** `1→15` parity (`64.9–65.0` at `42.2%` KV); `#1 FPS3x`, `#1 P64 Δ` (`9.4×`↓), `906×`↓ evict KL (`0.0020`); **`9.5%` KV (`τ=.05`) sweeps `BAIR Pause64` (`#1 FVD_vq 220.0`, `#1 PSNR 20.32 dB` [`+0.54` to `+1.56 dB` 95% CIs vs. all 4], `#1 Mot 13.89`, `#1 SSIM .7989`, `#1 LPIPS .1057`)** *(exploratory: 2D VQ-8 `rFVD=329.8` vs. temporal `ctx_vq 61.2` disclosed)* | [`stage11b_bair_anchor_results.json`](results/stage11b_bair_anchor_results.json), [`stage11b_bair_gate0_v2.json`](results/stage11b_bair_gate0_v2.json) |
| **Stage 12A/13B–C Causal Distant Memory, Full-Grid `α`, Complete `2×2` Factorial, & Non-Duplicate Robustness (`3s`, `81.9M`)** | `DistOnly` (`4,723` pure tok): `M-RoPE 4.270`, `Sink+W 4.586`, `FoX 4.347`, `PatchChg 3.831`; `Swap128`: `M-RoPE +0.655`, `Sink+W -0.032`; `ExactSkip` breaks on jitter (`100%` KV, `117.9` FVD); `Wall-Clock Jac` collapses OOD (`144f 2.244`, `p95(α)=0.817`, `32/32` static halluc.); Natural pauses: `89.8–92.0` `R(2+1)D` | **Jac 2-tier (`3/3` seeds):** `DistOnly 3.685–3.756` (beats all except dense `CoPE 3.545`), **`98.6%–99.7%` `Swap128` retained at `10.3%–13.0%` KV (`+1.461/+1.478`, `+207–215` rank gain, `≤0.006` compacted parity)**, **`385×–456×`↓ all-64-patch full-grid `p50(α)` vs. `Helical β=0`** (`0.0019 / 0.0163` at `τ=.005`, changed `<` static queries), **proves super-additive clock×bias synergy vs. `Wall-Clock Jac`**, **`83.4%` evict on jittered pauses** (`107.7` FVD; `PatchChg` `24.8%` KV / `16.23 dB`), **sweeps real natural DROID pauses `3/3` (`76.9–78.8` `R(2+1)D`, `705–738` I3D at `10%–12%` KV)**, `97.8%` static agreement | [`stage12a_memory_and_robustness.json`](results/stage12a_memory_and_robustness.json), [`stage13bc_fullgrid_swap_factorial.json`](results/stage13bc_fullgrid_swap_factorial.json) |
| **Stage 13A Exact-Parity, Zero-Clamp Streaming `197M d_head=128` H100 (`65.5k` tok, `0` clamps, `99.2%–100%` top-1 parity)** | Exact valid-prefix `flash_attn_with_kvcache` (`2.88–3.08 TB/s`, `24.7×` faster than masked SDPA): `115.7` (`B=1`), `286.5` (`B=8`), `470.7` (`B=16`, `17.96 GB` decPk), `836.5` (`B=32`, `34.79 GB`) at `gf=16` (`473.3` at `B=16, gf=64`) | Static CG (`B=16`): **`2.15×`**; **Stage 13A Exact-Parity Flash-CG (`τ=.05`, `0` clamps, live `2.5–3.3 ms/f` compaction):** **`1.69×` (`B=8`), `2.29×` (`B=16`, `3.75×` decPk `4.79 GB`), `2.91×` (`B=32`, `3.86×` decPk `9.02 GB`, `-25.8 GB` HBM3)** at `gf=16`; **`gf=64` (`4,096` tok): `1.39×` (`B=8`) & `1.59×` (`B=16`) E2E incl. prefill** *(candid `B=1`: `1.00×` dec / `6.32×` KV vs 2T; un-graphed dyn compile `0.76×`)* | [`stage13a_exact_parity_streaming_197m.json`](results/stage13a_exact_parity_streaming_197m.json), [`stage9d2_197m_closure.json`](results/stage9d2_197m_closure.json) |
| **Native `256×256` (`24.6k` tok) Loss-Gated `ε`-Annealing Rescue (`s42`, uncond)** | Dense `2tier` / `w2`: `96f` `1.636/1.689`, `16.88/13.94 dB`; Stage 9B fixed-`1k` `Jac`: `2.590`, `KL .181`, `16.88 dB` (FAIL) | **Stage 12C Loss-Gated `Jac` (`step 1,800` trigger):** `ID 1.989`, **new `#1 96f` `1.413`**, **new `#1` rollout `21.40 dB` dense / `21.30 dB` at `11.9%` KV (`AppMMD² 4.10–4.40`, beating `Helical 20.90 dB`)**, **new `#1 Pause64` `77.5–77.9`, `0/24` ex/nr**, KL cut `4.7×` to `0.039–0.041` (`G12C-1: PARTIAL` vs `≤ 0.02`) | [`stage9b_highres_256px.json`](results/stage9b_highres_256px.json), [`stage12c_256px_loss_gated.json`](results/stage12c_256px_loss_gated.json) |

---

## Installation & Quickstart

```bash
pip install -e ".[dev]"
```

### Video World Model with Zero-Mask Physical KV Eviction

```python
import torch
from helical_mrope import VideoWorldModel

model = VideoWorldModel(
    arm="jacobian_helical_2tier_w4",
    vocab_size=8192,
    d_model=512,
    n_layers=8,
    n_heads=8,
    n_kv_heads=4,
    d_ff=1568,  # 16-aligned for H100 WGMMA
    grid_hw=(8, 8),
    action_dim=16,  # optional causal proprioceptive conditioning
).eval()

tokens = torch.randint(0, 8192, (1, 4 * 64))
actions = torch.zeros(1, 4, 16)
with torch.no_grad():
    logits, _ = model(tokens, n_frames=4, action_cond=actions)  # (1, 256, 8192)
```

Run the standalone quickstart verifying zero future-patch leak and exact physical KV compaction parity:

```bash
python examples/video_world_model_quickstart.py
```

---

## Public Checkpoints & Verification

All **30** trained artifacts—`81.9M` (3 seeds × 4 core arms + `EMA-FoX` + `Helical (2-tier, β=0)` + `Wall-Clock Jacobian` + `Helical (1-tier)`), `197M` DROID, Stage 12C loss-gated `256×256` `Jacobian`, compact DROID flagship `n=128` / `Pause64` validation splits, all four `77M` BAIR `64×64` checkpoints, the frozen BAIR-train VQ-8 tokenizer (`bair64_vq8x8_v2048.pt`), tokenized official BAIR `256`-clip test splits, and SHA256 `manifest.json`—are publicly released at [`https://huggingface.co/metanoetes/helical-mrope`](https://huggingface.co/metanoetes/helical-mrope). Verify any DROID or BAIR checkpoint end-to-end (SHA256 + `0.000000` future-patch leak + `<1.2e-5` physical KV parity):

```bash
python scripts/verify_hf_checkpoint.py --ckpt checkpoints/droid_82m_act/jacobian_helical_2tier_w4_s3000_seed42.pt
python scripts/verify_hf_checkpoint.py --ckpt checkpoints/bair_77m_act/jacobian_helical_2tier_w4_s4000_seed42.pt
```

Run the full automated unit, causality, and physical KV-cache parity suite (`156 passed` with `transformers` installed; `155 passed, 1 skipped` without optional `transformers` Qwen3-VL diagnostic test):

```bash
pytest -q
```

---

## Repository Map

- [`helical_mrope/`](helical_mrope/) — Core PyTorch package (`mrope_gqa.py` attention & Dekker Jacobian, `video_wm.py` 19-arm world models including `helical_2tier_w4` / `wallclock_jacobian_2tier_w4` / `FoX` / `EMA-FoX` / `CoPE`, strict `strict_distant_only_reexp_mask`, full-grid motion-stratified `audit_removed_attention_mass`, & physical KV cache with `patch_change_evict`, `bair_vq.py` vendored MIT `LlamaGen` VQ-8 tokenizer, `layers.py` / `models.py` / `tasks.py` synthetic kill-gate suite).
- [`tests/`](tests/) — `156` automated tests (`155 passed, 1 skipped` without optional `transformers`) covering raster causality (`0.000000` leak), Dekker precision, `eps` annealing, action conditioning, WGMMA/16-byte alignment, Stage 10 `FoX`/`EMA-FoX`/`CoPE` parity, Stage 11 BAIR VQ-8 + FVD helpers, Stage 12 distant-only mask / removed-mass bound / `helical_2tier_w4` parity, Stage 13 full-grid coverage / `wallclock_jacobian_2tier_w4` / `patch_change_evict` / exact prefix parity, and exact physical KV parity (`1.14×10⁻⁵` `fp32`).
- [`examples/`](examples/) — Runnable [`video_world_model_quickstart.py`](examples/video_world_model_quickstart.py) and [`qwen_vl_retrofit.py`](examples/qwen_vl_retrofit.py) (diagnostic post-hoc VLM helper; see [`CLOSURE_M0_VLM_PAUSE.md`](CLOSURE_M0_VLM_PAUSE.md) for why from-scratch pretraining is required).
- [`scripts/`](scripts/) — [`verify_hf_checkpoint.py`](scripts/verify_hf_checkpoint.py) standalone SHA256 + causality + physical KV parity verifier against Hugging Face Hub (`30` artifacts).
- [`FINAL_PAPER_SUMMARY.md`](FINAL_PAPER_SUMMARY.md) — Complete research dossier (Tables 1–8, exact `$157.53` cumulative Modal spend ledger across Stages M0–13, Figure 1/2 manifest, metric quarantines, and honest limitations).
- [`PAPER.md`](PAPER.md) & [`paper/`](paper/) — Markdown & LaTeX manuscript (`main.tex`, `references.bib`, `generate_figures.py`, compiled `helical_mrope.pdf`).
- [`results/`](results/) — Raw JSON evaluation outputs (`stage11a/b/c`, `stage12a/b/c`, `stage13a/bc` included) and qualitative rollout grids (`rollout_visuals_stage9d1/`, `rollout_visuals_stage8b_v2_act/`, `rollout_visuals_berkeley_rpt/`, `rollout_visuals_stage9b_256px/`).
- `modal_stage*.py` & `PREREG_*.md` — Reproducible Modal H100 experiment scripts and pre-registration documents across Stages M0–13.

## License

MIT License — see [`LICENSE`](LICENSE).
