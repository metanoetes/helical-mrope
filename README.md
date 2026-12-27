# Helical M-RoPE

Event-driven temporal **Helical State-Gated M-RoPE** for streaming video, GUI agents, and 1D speech/audio Transformers—leaving 2D spatial `(H, W)` RoPE deterministic and executing inside unmodified `F.scaled_dot_product_attention(..., enable_gqa=True)` with write-once streaming KV caches.

## Architecture (`helical_mrope/mrope_gqa.py`)

`HelicalMRoPEGQA` combines the validated findings from our local `$0` 54-model `2D+T` kill-gate ([`SUMMARY_2DT_KILLGATE.md`](SUMMARY_2DT_KILLGATE.md)) and real-stream camera-jitter audit ([`results/real_stream_audit.md`](results/real_stream_audit.md)):

1. **Coarse-Grid (`4×4`) Slot-EMA + Learnable Per-Group Dead-Zone (`τ_k = softplus(β_k)`):**
   - Spatially pools patch probes to `4×4 = 16` coarse slots (`1×1` for 1D audio), runs exact chunked causal EMA along the frame axis, pools per-slot cosine novelty via smooth RMS to a single frame scalar $g_{f,k} = \tanh(\kappa_k \operatorname{ReLU}(\bar{\nu}_{f,k} - \tau_k))$, and broadcasts $C_{f,k}^{(T)}$ identically across all patches in frame `f`.
   - Guarantees **Intra-Frame Identity** ($\Delta C = 0$ inside every frame: undistorted 2D `(H, W)` RoPE + $R(0) = I$ Value identity) and **Global Causal Monotonicity** ($C_m \ge C_n$).
   - Silences H.264 compression, blinking GUI cursors, noisy speech floors, `±6px` handheld shake, and smooth panning (`3,775×–6,217×` SNR) while preserving localized object-move detection (`31.8×` SNR vs. `0.8×` global pooling) at `16×` smaller EMA state.
2. **14-Bit Dekker Double-`bf16` Helical Split (`124+4 = 128` or `60+4 = 64`, zero dead weights):**
   - Keeps **100% of `(H, W)` spatial planes intact**, trimming only 2 temporal planes (`(16,24,24) → (14,24,24)` for Qwen2.5/3-VL `d_head = 128`; `(8,12,12) → (6,12,12)` for GLM-5.4 `d_head = 64` MLA RoPE slice) with `_apply`-preserved `fp32` `inv_freq`.
3. **Validated Value Modes (`value_mode`):**
   - `"tslice"` *(canonical GQA VLM)*: rotates ONLY the `T` channels of `V`, leaving `(H, W)` content channels free of clock-jitter distortion.
   - `"none"` *(canonical MLA / GLM-5.4 & step-0 VLM retrofit)*: unrotated `V`—preserves MLA matrix absorption and exact step-0 parity on retrofitted weights.
   - `"full"` *(1D audio / ablation)*: rotates all `d_head` Value channels.
4. **Live Streaming Cache (`HelicalMRoPECache`):**
   - Write-once immutable `(K, V)` cache supporting both frame-by-frame video/GUI ingestion (`step_frame`) and `T = 1` autoregressive decoding (`step_token`), matching parallel prefill to `< 1e-4`.

## Quickstart

```python
import torch
from helical_mrope import HelicalMRoPEGQA

# Video / GUI VLM (Qwen2.5/3-VL GQA style, d_head=128, 124+4 Dekker)
attn = HelicalMRoPEGQA(
    d_model=2048, n_heads=16, n_kv_heads=4, d_head=128,
    mrope_section=(14, 24, 24), coarse_grid=(4, 4), value_mode="tslice",
)
x = torch.randn(1, 4 * 256 + 16, 2048)  # 4 frames (16x16 patches) + 16 suffix text tokens
out, diag = attn(x, n_frames=4, grid_hw=(16, 16), return_diagnostics=True)

# Live frame-by-frame streaming + T=1 text decode
cache = attn.allocate_cache(batch_size=1, max_seq_len=2048)
y_f0 = attn.step_frame(x[:, :256, :], cache=cache, grid_hw=(16, 16))
y_t0 = attn.step_token(x[:, -1:, :], cache=cache, h_coord=7.5, w_coord=7.5)
```

Drop-in Qwen2.5-VL / Qwen3-VL / GLM-5.4 weight retrofitting: [`examples/qwen_vl_retrofit.py`](examples/qwen_vl_retrofit.py).

## Verification

```bash
PYTHONPATH=. /Users/peterwei/wokshop/state-gated-rope/.venv/bin/pytest -v
# 49 passed in ~2.8s
```
