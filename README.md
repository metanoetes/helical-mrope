# Helical M-RoPE: Event-Clock Temporal Indexing & Trainable Physical KV Eviction for Causal Video World Models

**Author:** Peter Wei (`peterwei.org`)  
**Paper & Artifacts:** [`PAPER.md`](PAPER.md) · [`paper/main.tex`](paper/main.tex) · [`paper/helical_mrope.pdf`](paper/helical_mrope.pdf) · [`FINAL_PAPER_SUMMARY.md`](FINAL_PAPER_SUMMARY.md)  
**Companion Papers:** Paper 1A [`state-gated-rope`](https://github.com/metanoetes/state-gated-rope) (1D event-clock RoPE & TPU JAX/Pallas scaling) · Paper 2 [`gauge-rope`](https://github.com/metanoetes/gauge-rope) (Non-Abelian Graded-Fiber $SO(3)\oplus 1$, `v1.1`)

Causal video Transformers (`M-RoPE`, `VideoRoPE`, `HoPE`) advance temporal phase by wall-clock frame index $t$, causing rotary phase drift, closed-loop visual collapse, and post-pause freezing under variable frame rates (`3×–4×` FPS), idle pauses (`Pause64`), and long-horizon rollouts (`5×–6×` training length). Fixed-window truncation (`StreamingLLM` / `Sink+W`) stabilizes short horizons only by amputating long-range memory.

**Helical M-RoPE** resolves both failure modes inside unmodified FlashAttention and `FlexAttention` (**zero custom attention kernels**, `-0.09%` to `-0.36%` *fewer* parameters than matched `M-RoPE`):

1. **Strictly Raster-Causal `2D+T` Event Clock (`naive_helical_mean_rot`):** Replaces wall-clock $t$ with a 1-frame-lagged, patch-matched causal EMA dead-zone clock $C_{f,k} = \sum_{\tau < f} g_{\tau,k}$ (`0.000000` future-patch leak, exact `1/K` FPS-linear mean pooling, exact intra-frame `(H,W)` identity) and 14-bit Dekker double-`bf16` exponential decay (`value_mode="none"`, QK-only).
2. **Zero-Channel-Cost Key-Folded Log-Novelty Bias & 2-Tier Physical KV Eviction (`jacobian_helical_2tier_w4`):** Folds the per-patch key-only scalar log-novelty softmax bias $b_{n,k} = \log(g_{f_n,p_n,k} + \varepsilon)$ (log-linear annealing $\varepsilon: 50 \to 10^{-4}$ via zero-recompile `jacobian_eps_buf`) directly into the 4 existing Dekker key channels on archive KV groups (`hk = 0, 1`) paired with fixed $O(1)$ local sliding-window rulers (`hk = 2: W = 4`, `hk = 3: W = 2`). Near-static patches ($g_{f,p,k} \le \tau$) receive vanishing softmax weight and are **physically evicted in-place from the KV cache** (`attn_mask=None`, `W_prot = 0`, finite `-2048.0` Dekker sentinel for ragged batches).

![Flagship 5 fps 3.2s Zero-Action Pause64 Resumption (81.9M Action-Conditioned DROID)](results/rollout_visuals_stage9d1/stage9d1_5fps_pause64_3p2s_ep0.png)

*Figure 1 (`Stage 9D-1` & `Stage 10`, `81.9M` action-conditioned DROID, `s42`, `5 fps 3.2s Zero-Action Pause64 Resumption`, `T=0.85`): `Copy`, `M-RoPE (w2)`, `M-RoPE (2-tier)`, `Sink(2)+W(22)`, and authentic `FoX (2-tier)` (ICLR 2025) freeze on `11–26/32` exact (`27–29/32` near) rollouts (`FVD 131.5–134.7`), while `Jacobian (2-tier)` dense and `94.1%`-evicted (`5.9%` KV) cleanly articulate the arm (`0/32` exact freezes, `FVD 100.0–104.3`, `KVD 19.1–24.1`). Under low-temperature `T=0.50` decoding, all models freeze heavily, though `Jacobian (2-tier)` still cuts exact freezes `>2×` (`12–15/32` exact / `27–30/32` near vs. `28–31/32` exact / `32/32` near).*

---

## Headline Verified Results

All tables, effect sizes, metric quarantines, and honest limitations are compiled in [`FINAL_PAPER_SUMMARY.md`](FINAL_PAPER_SUMMARY.md) and backed by raw JSON logs in [`results/`](results/).

| Benchmark / Axis | Matched Baseline (`M-RoPE 2-tier` / `Sink+W`) | **Helical / Jacobian M-RoPE** | Source JSON |
|---|---|---|---|
| **DROID `81.8M` Uncond (3 seeds)** | `144f`: `1.253/4.398`, `MidRe`: `3.857`, `Pause64 Δ`: `+1.017` | **Jac 2-tier (`3/3` seeds):** `1.192/4.003`, `MidRe 3.334`, **`+0.058` (`17.5×`↓)**, `89.1%` ev (`KL 0.0012`) | [`stage8c_82m_multiseed.json`](results/stage8c_82m_multiseed.json) |
| **Moving Wrist Cam `berkeley_rpt` (3 seeds, `48` rollouts)** | Dense: `20.66 dB` (`13.36` Mot); `Sink+W`: `21.53 dB` (`14.54` Mot) | **Jac evict (`13.4%` KV):** **`22.74 dB` (`+2.07/+1.20 dB`, 16-clip 95% CI `[+1.34,+2.81]` / `[+0.57,+1.86]`)**, **`14.89` Mot (`+1.09 > copy`)**, `0.8046 SSIM`, `0.1319 LPIPS` | [`stage9c_berkeley_3seed.json`](results/stage9c_berkeley_3seed.json) |
| **Action-Cond `4.05M` DROID `81.9M` (3 seeds) & `197M`** | `82M`: `MidRe 3.244`, `Pause64 Δ +0.977`; `197M`: `AppMMD² 4.67–7.26` | **`82M` (`3/3` seeds):** `MidRe 2.758`, **`20.5×`↓ Pause** (`89.7%` ev); **`197M` (`s42`):** **`#1 AppMMD² 1.80`**, **`#1 Mot 13.36 dB`**, `+14.2%` train overhead | [`stage8b_v2_action_cond_82m.json`](results/stage8b_v2_action_cond_82m.json), [`stage9a_197m_scaling.json`](results/stage9a_197m_scaling.json) |
| **`5 fps 3.2s Pause64` Resumption (`s42, n=32, 81.9M`)** | `T=0.85`: `FVD 131.5–134.7`, `11–26/32` exact frz; `T=0.50`: `28–31/32` exact (`32/32` near) | **Jac dense / `5.9%` KV:** `T=0.85`: **`FVD 100.0 / 104.3`**, **`0/32` exact frz** (Fisher `p ≤ 3.5×10⁻⁴`); **`T=0.50`**: `12–15/32` exact / `27–30/32` near (Fisher `p ≤ 1.1×10⁻³`) | [`stage9d1_fvd_and_5fps.json`](results/stage9d1_fvd_and_5fps.json), [`stage10a_fox_cope_seed42.json`](results/stage10a_fox_cope_seed42.json) |
| **Matched `82M` `FoX` / `EMA-FoX` / `CoPE` Head-to-Head (`3s` Tables 1 & 3)** | `FoX`: `26/32` `T=0.85` frz, `MidRe 3.029`, evict `KL 4.2–9.0`; `EMA-FoX`: `11/32` near, evict `KL 0.09–0.10`; `CoPE`: `Pause64 Δ +0.282`, `AppMMD² 4.63`, `1.83×` VRAM, non-evictable | **Jac 2-tier:** beats `FoX` on `3/3` seeds (`MidRe`, `Pause64 Δ`), beats `CoPE` on `3/3` seeds (`Pause64 Δ` `3.5×–5.9×`↓) & `s42 AppMMD²` (`2.32 vs 4.63`), **`14×–203×`↓** evict KL vs `EMA-FoX` (`CoPE` leads dense `MidRe` & `15 fps` FVD at `1.83×` VRAM / `3.5×` rollout cost) | [`stage10a_fox_cope_seed42.json`](results/stage10a_fox_cope_seed42.json), [`stage10b_fox_cope_3seed.json`](results/stage10b_fox_cope_3seed.json) |
| **Real Trained `197M d_head=128` H100 (`65.5k` tok)** | Dense `2tier_w4` (`B=16`): `426.8 ms/f`, `16.4 GB` (`32.8 GB` 4-grp) | **`7.5%` live KV:** **`2.15×` measured contig** (`6.47×` VRAM) / `2.70×` sim. paged roofline (`10.28×` VRAM); `B=1`: **`11.02×` VRAM** *(analytical FP8+BF16: `19.5×–28.1×`)* | [`stage9d2_197m_closure.json`](results/stage9d2_197m_closure.json), [`stage7a_systems_benchmark.json`](results/stage7a_systems_benchmark.json) |
| **Native `256×256` (`24.6k–36.9k` tok) Failure Boundary (`s42`, uncond)** | Dense `2tier` / `w2`: `96f` `1.636/1.689`, `16.88/13.94 dB` | **Helical 1-tier:** **`#1 1.465`**, **`20.90 dB` (`+4.03/+6.96 dB`)**; **Jac 2-tier:** **FAILED 256px PASS gate** on `96f` (`KL 0.181`, premature `eps_anneal`), won `#1 Pause64 FVD 86.0` (`4.8%` KV) & `5.83×` VRAM | [`stage9b_highres_256px.json`](results/stage9b_highres_256px.json) |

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

## Verification

Run the full automated unit, causality, and physical KV-cache parity suite (`138 passed, 1 skipped, 0 warnings`):

```bash
pytest -q
```

---

## Repository Map

- [`helical_mrope/`](helical_mrope/) — Core PyTorch package (`mrope_gqa.py` attention & Dekker Jacobian, `video_wm.py` 17-arm world models including `FoX` / `EMA-FoX` / `CoPE` & physical KV cache, `layers.py` / `models.py` / `tasks.py` synthetic kill-gate suite).
- [`tests/`](tests/) — `138` automated tests covering raster causality (`0.000000` leak), Dekker precision, `eps` annealing, action conditioning, WGMMA/16-byte alignment, Stage 10 `FoX`/`EMA-FoX`/`CoPE` parity, and exact physical KV parity (`1.14×10⁻⁵` `fp32`).
- [`examples/`](examples/) — Runnable [`video_world_model_quickstart.py`](examples/video_world_model_quickstart.py) and [`qwen_vl_retrofit.py`](examples/qwen_vl_retrofit.py) (diagnostic post-hoc VLM helper; see [`CLOSURE_M0_VLM_PAUSE.md`](CLOSURE_M0_VLM_PAUSE.md) for why from-scratch pretraining is required).
- [`FINAL_PAPER_SUMMARY.md`](FINAL_PAPER_SUMMARY.md) — Complete research dossier (Tables 1–7, exact `$100.01` cumulative Modal spend ledger across Stages M0–10, Figure 1/2 manifest, metric quarantines, and honest limitations).
- [`PAPER.md`](PAPER.md) & [`paper/`](paper/) — Markdown & LaTeX manuscript (`main.tex`, `references.bib`, `generate_figures.py`, compiled `helical_mrope.pdf`).
- [`results/`](results/) — Raw JSON evaluation outputs and qualitative rollout grids (`rollout_visuals_stage9d1/`, `rollout_visuals_stage8b_v2_act/`, `rollout_visuals_berkeley_rpt/`, `rollout_visuals_stage9b_256px/`).
- `modal_stage*.py` & `PREREG_*.md` — Reproducible Modal H100 experiment scripts and pre-registration documents across Stages M0–10.

## License

MIT License — see [`LICENSE`](LICENSE).
