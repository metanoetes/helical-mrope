"""Causal 2D+T Discrete-Video World Model suite (`30M / 82M / 197M`, `d_head = 64 / 128`).

Implements all 14 architectural arms (`VIDEO_WM_ARMS`), including standard `M-RoPE`, `VideoRoPE`-style
low-frequency `T`, `HoPE`, Event-Clock `naive_helical_mean_rot`, and 2-tier `jacobian_helical_2tier_w4`
with matched `standard_mrope_2tier_w4`, optional causal proprioceptive action conditioning (`action_dim`),
`FlexAttention` local rulers, zero-mask in-place physical KV compaction, and eval-time `YaRN-T` / `Sink+W`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mrope_gqa import (
    DEKKER_CONSTANTS,
    HAS_FLEX_ATTENTION,
    USE_FLEX_ATTENTION,
    HelicalMRoPEGQA,
    _HeadRMSNorm,
    _apply_rotary_interleaved,
    _gqa_frame_window_sdpa,
    _gqa_sdpa,
    build_mrope_axis_indices,
)

VIDEO_WM_ARMS: Tuple[str, ...] = (
    "standard_mrope",
    "videorope_lowfreq",
    "hope_hybrid_t",
    "naive_helical_mrope",
    "jacobian_helical_mrope",
    "standard_mrope_w2ruler",
    "videorope_lowfreq_w2ruler",
    "hope_hybrid_t_w2ruler",
    "naive_helical_v2",
    "jacobian_helical_v2",
    "jacobian_helical_v2_multiscale",
    "naive_helical_mean_rot",
    "helical_2tier_w4",
    "jacobian_helical_2tier_w4",
    "wallclock_jacobian_2tier_w4",
    "wallclock_decay_2tier_w4",
    "wallclock_decay_jacobian_2tier_w4",
    "helical_nodecay_2tier_w4",
    "jacobian_nodecay_2tier_w4",
    "event_evict_2ch_2tier_w4",
    "event_evict_2ch_nope_2tier_w4",
    "standard_mrope_2tier_w4",
    "fox_dekker_2tier_w4",
    "ema_fox_2tier_w4",
    "cope_frame_2tier_w4",
)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()).to(orig)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


def build_frame_window_or_sink_mask(
    n_frames: int,
    patches_per_frame: int,
    device: torch.device,
    sliding_window_frames: Optional[int] = None,
    sink_window_frames: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, float]:
    """Build exact `(T, T)` causal boolean mask for `W`-frame window OR `(n_sink, n_recent)` Sink+Window.

    Returns `(mask_bool, mean_kv_retention_frac)`.
    """
    T = n_frames * patches_per_frame
    idx = torch.arange(T, device=device)
    causal = idx.unsqueeze(1) >= idx.unsqueeze(0)  # (T, T)
    fid = torch.arange(n_frames, device=device).repeat_interleave(patches_per_frame)  # (T,)
    f_diff = fid.unsqueeze(1) - fid.unsqueeze(0)  # >= 0 on causal lower triangle

    if sink_window_frames is not None:
        n_sink, n_recent = int(sink_window_frames[0]), int(sink_window_frames[1])
        keep = (fid.unsqueeze(0) < n_sink) | (f_diff < n_recent)
        mask = causal & keep
        ret = min(1.0, float(n_sink + n_recent) / max(1, n_frames))
        return mask, ret

    if sliding_window_frames is not None:
        w = int(sliding_window_frames)
        mask = causal & (f_diff < w)
        ret = min(1.0, float(w) / max(1, n_frames))
        return mask, ret

    return causal, 1.0


class BaselineMRoPEGQA(nn.Module):
    """Standard M-RoPE / VideoRoPE / HoPE GQA block with identical QK-Norm and `rope_base = 10,000`."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_head: int = 64,
        arm: str = "standard_mrope",
        mrope_section: Optional[Tuple[int, int, int]] = None,
        rope_base: float = 10_000.0,
        ruler_window_frames: Optional[int | Tuple[int, ...]] = None,
    ) -> None:
        super().__init__()
        base_arm = arm.replace("_w2ruler", "").replace("_2tier_w4", "")
        if base_arm not in ("standard_mrope", "videorope_lowfreq", "hope_hybrid_t"):
            raise ValueError(f"Invalid baseline arm {arm!r}")
        if mrope_section is None:
            if d_head == 64:
                mrope_section = (8, 12, 12)
            elif d_head == 128:
                mrope_section = (24, 20, 20)
            else:
                raise ValueError(f"Provide explicit mrope_section for d_head={d_head}")
        assert sum(mrope_section) == d_head // 2
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.gqa_groups = n_heads // n_kv_heads
        self.d_head = d_head
        self.arm = arm
        self.base_arm = base_arm
        self.mrope_section = mrope_section
        self.rope_base = float(rope_base)
        if ruler_window_frames is None:
            self.ruler_window_tuple: Optional[Tuple[int, ...]] = None
            self.ruler_window_frames: Optional[int] = None
        elif isinstance(ruler_window_frames, (tuple, list)):
            self.ruler_window_tuple = tuple(int(w) for w in ruler_window_frames)
            self.ruler_window_frames = self.ruler_window_tuple[-1]
        else:
            self.ruler_window_tuple = (int(ruler_window_frames),)
            self.ruler_window_frames = int(ruler_window_frames)

        self.q_dim = n_heads * d_head
        self.kv_dim = n_kv_heads * d_head
        self.qkv = nn.Linear(d_model, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, d_model, bias=False)
        self.q_norm = _HeadRMSNorm(d_head)
        self.k_norm = _HeadRMSNorm(d_head)

        n_pairs = d_head // 2
        inv_freq = 1.0 / (rope_base ** (torch.arange(0, n_pairs, dtype=torch.float32) / float(n_pairs)))
        t_idx, h_idx, w_idx = build_mrope_axis_indices(mrope_section, interleaved=True)

        # Apply arm-specific temporal frequency policy (keeping spatial H, W 100% identical!)
        inv_freq_t = inv_freq[t_idx].clone()
        if base_arm == "videorope_lowfreq":
            # VideoRoPE (Wei et al. 2025): allocate T to 4x lower frequency band (wavelengths 25f .. 10,500f)
            inv_freq_t = inv_freq_t / 4.0
        elif base_arm == "hope_hybrid_t":
            # HoPE (NeurIPS 2025): keep top half (high-freq) T pairs, zero bottom half (NoPE long-range)
            half_t = len(inv_freq_t) // 2
            inv_freq_t[half_t:] = 0.0

        self.register_buffer("inv_freq_t_base", inv_freq_t.clone(), persistent=False)
        self.register_buffer("inv_freq_t", inv_freq_t, persistent=False)
        self.register_buffer("inv_freq_h", inv_freq[h_idx].clone(), persistent=False)
        self.register_buffer("inv_freq_w", inv_freq[w_idx].clone(), persistent=False)
        self.register_buffer("t_pair_idx", t_idx, persistent=False)
        self.register_buffer("h_pair_idx", h_idx, persistent=False)
        self.register_buffer("w_pair_idx", w_idx, persistent=False)
        concat_order = torch.cat([t_idx, h_idx, w_idx], dim=0)
        self.register_buffer("mrope_inv_perm", torch.argsort(concat_order), persistent=False)
        self._yarn_t_scale: float = 1.0
        self._yarn_mscale: float = 1.0

    def _apply(self, fn):
        super()._apply(fn)
        self.inv_freq_t_base = self.inv_freq_t_base.float()
        self.inv_freq_t = self.inv_freq_t.float()
        self.inv_freq_h = self.inv_freq_h.float()
        self.inv_freq_w = self.inv_freq_w.float()
        return self

    def set_yarn_t_scale(
        self,
        scale: float,
        orig_frames: int = 24,
        alpha: float = 1.0,
        beta: float = 32.0,
        apply_mscale: bool = True,
    ) -> None:
        """Eval-time Oracle YaRN temporal-axis-only scaling (`scale=1.0` restores exact base freqs).

        Leaves spatial `(H, W)` frequencies and local sliding-window ruler heads untouched.
        """
        s = float(scale)
        self._yarn_t_scale = s
        if s <= 1.0:
            self.inv_freq_t.copy_(self.inv_freq_t_base)
            self._yarn_mscale = 1.0
            return
        base_f = self.inv_freq_t_base.float()
        # Wavelength lambda = 2*pi / inv_freq; r = orig_frames / lambda = orig_frames * inv_freq / (2*pi)
        r = (float(orig_frames) * base_f) / (2.0 * math.pi)
        gamma = ((r - float(alpha)) / max(1e-6, float(beta - alpha))).clamp(0.0, 1.0)
        # Keep zero frequencies (HoPE NoPE tail) strictly zero
        scaled = (1.0 - gamma) * (base_f / s) + gamma * base_f
        self.inv_freq_t.copy_(torch.where(base_f > 0.0, scaled, torch.zeros_like(base_f)))
        self._yarn_mscale = (0.1 * math.log(s) + 1.0) if apply_mscale else 1.0

    def _compute_cos_sin(
        self,
        t_pos: torch.Tensor,
        h_pos: torch.Tensor,
        w_pos: torch.Tensor,
        use_base_t: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ft = self.inv_freq_t_base if use_base_t else self.inv_freq_t
        if t_pos.ndim == 2:
            B_tp = t_pos.shape[0]
            ang_t = t_pos.unsqueeze(-1) * ft.view(1, 1, -1)
            ang_h = (h_pos.unsqueeze(-1) * self.inv_freq_h.unsqueeze(0)).unsqueeze(0).expand(B_tp, -1, -1)
            ang_w = (w_pos.unsqueeze(-1) * self.inv_freq_w.unsqueeze(0)).unsqueeze(0).expand(B_tp, -1, -1)
            angles = torch.cat([ang_t, ang_h, ang_w], dim=-1).index_select(-1, self.mrope_inv_perm).unsqueeze(1)
            return torch.cos(angles), torch.sin(angles)
        ang_t = t_pos.unsqueeze(-1) * ft.unsqueeze(0)
        ang_h = h_pos.unsqueeze(-1) * self.inv_freq_h.unsqueeze(0)
        ang_w = w_pos.unsqueeze(-1) * self.inv_freq_w.unsqueeze(0)
        angles = torch.cat([ang_t, ang_h, ang_w], dim=-1).index_select(-1, self.mrope_inv_perm).view(1, 1, -1, self.d_head // 2)
        return torch.cos(angles), torch.sin(angles)

    def forward(
        self,
        x: torch.Tensor,
        n_frames: int,
        grid_hw: Tuple[int, int] = (8, 8),
        return_diagnostics: bool = False,
        sliding_window_frames: Optional[int] = None,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        external_evict_mask: Optional[torch.Tensor] = None,
        external_t_pos: Optional[torch.Tensor] = None,
        external_evict_rulers: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        del evict_gate_threshold  # unused for deterministic baselines
        B, T, _ = x.shape
        H_p, W_p = grid_hw
        P = H_p * W_p
        assert T == n_frames * P, f"Expected T={n_frames*P}, got {T}"
        device = x.device

        q_flat, k_flat, v_flat = torch.split(self.qkv(x), [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = self.q_norm(q_flat.reshape(B, T, self.n_heads, self.d_head).transpose(1, 2))
        k = self.k_norm(k_flat.reshape(B, T, self.n_kv_heads, self.d_head).transpose(1, 2))
        v = v_flat.reshape(B, T, self.n_kv_heads, self.d_head).transpose(1, 2).contiguous()

        t_pos = (
            external_t_pos.to(device=device, dtype=torch.float32)
            if external_t_pos is not None
            else torch.arange(n_frames, device=device, dtype=torch.float32).repeat_interleave(P)
        )
        h_pos = torch.arange(H_p, device=device, dtype=torch.float32).repeat_interleave(W_p).repeat(n_frames)
        w_pos = torch.arange(W_p, device=device, dtype=torch.float32).repeat(H_p).repeat(n_frames)

        if self._yarn_t_scale > 1.0 and self.ruler_window_tuple is not None:
            # Apply YaRN-T ONLY to memory heads; keep local sliding-window ruler heads at exact base T freqs!
            n_rul = len(self.ruler_window_tuple)
            n_mem_kv = self.n_kv_heads - n_rul
            G = self.gqa_groups
            cos_m, sin_m = self._compute_cos_sin(t_pos, h_pos, w_pos, use_base_t=False)
            cos_r, sin_r = self._compute_cos_sin(t_pos, h_pos, w_pos, use_base_t=True)
            q_parts, k_parts = [], []
            if n_mem_kv > 0:
                qm = _apply_rotary_interleaved(q[:, : n_mem_kv * G], cos_m, sin_m)
                km = _apply_rotary_interleaved(k[:, :n_mem_kv], cos_m, sin_m)
                if self._yarn_mscale != 1.0:
                    qm = (qm.float() * self._yarn_mscale).to(q.dtype)
                    km = (km.float() * self._yarn_mscale).to(k.dtype)
                q_parts.append(qm)
                k_parts.append(km)
            q_parts.append(_apply_rotary_interleaved(q[:, n_mem_kv * G :], cos_r, sin_r))
            k_parts.append(_apply_rotary_interleaved(k[:, n_mem_kv:], cos_r, sin_r))
            q = torch.cat(q_parts, dim=1)
            k = torch.cat(k_parts, dim=1)
        else:
            cos, sin = self._compute_cos_sin(t_pos, h_pos, w_pos, use_base_t=False)
            q = _apply_rotary_interleaved(q, cos, sin)
            k = _apply_rotary_interleaved(k, cos, sin)
            if self._yarn_mscale != 1.0:
                q = (q.float() * self._yarn_mscale).to(q.dtype)
                k = (k.float() * self._yarn_mscale).to(k.dtype)

        ret_frac = 1.0
        if self.ruler_window_tuple is not None:
            # Trained W-frame sliding window(s) on final KV group(s) (fused FlexAttention on CUDA!)
            n_rul = len(self.ruler_window_tuple)
            n_mem_kv = self.n_kv_heads - n_rul
            G = self.gqa_groups
            out_parts = []
            r_sum = 0.0
            if n_mem_kv > 0:
                q_mem, k_mem, v_mem = q[:, : n_mem_kv * G], k[:, :n_mem_kv], v[:, :n_mem_kv]
                if external_evict_mask is not None:
                    # External heuristic token-eviction mask `(B, T)` bool: True = evict strictly past token in archive groups (`W_prot=0`, frame 0 kept)
                    ev_tok = external_evict_mask.to(device=device, dtype=torch.bool).clone()
                    if n_frames > 0:
                        ev_tok[:, :P] = False
                    tok_fid = torch.arange(n_frames, device=device, dtype=torch.long).repeat_interleave(P)
                    idx_t = torch.arange(T, device=device, dtype=torch.long)
                    base_causal = idx_t.unsqueeze(1) >= idx_t.unsqueeze(0)
                    strictly_past = (tok_fid.unsqueeze(1) - tok_fid.unsqueeze(0)) > 0
                    allowed_mem = base_causal.view(1, 1, T, T) & (~(ev_tok.view(B, 1, 1, T) & strictly_past.view(1, 1, T, T)))
                    out_mem = _gqa_sdpa(
                        q_mem, k_mem, v_mem, is_causal=False, attn_mask=allowed_mem.expand(B, n_mem_kv * G, T, T)
                    )
                    r_mem = float(1.0 - ev_tok.float().mean().item())
                elif sink_window_frames is not None:
                    n_s, n_r = int(sink_window_frames[0]), int(sink_window_frames[1])
                    r_mem = min(1.0, float(n_s + n_r) / max(1, n_frames))
                    out_mem = _gqa_frame_window_sdpa(
                        q_mem, k_mem, v_mem, n_frames=n_frames, P=P, w_frames=n_r, sink_frames=n_s
                    )
                elif sliding_window_frames is not None:
                    w_m = int(sliding_window_frames)
                    r_mem = min(1.0, float(w_m) / max(1, n_frames))
                    out_mem = _gqa_frame_window_sdpa(
                        q_mem, k_mem, v_mem, n_frames=n_frames, P=P, w_frames=w_m, sink_frames=0
                    )
                else:
                    r_mem = 1.0
                    out_mem = _gqa_sdpa(q_mem, k_mem, v_mem, is_causal=True)
                out_parts.append(out_mem)
                r_sum += n_mem_kv * r_mem
            for r_off, w_frames in enumerate(self.ruler_window_tuple):
                kv_i = n_mem_kv + r_off
                if external_evict_mask is not None and external_evict_rulers:
                    ev_r = external_evict_mask.to(device=device, dtype=torch.bool).clone()
                    if n_frames > 0:
                        ev_r[:, :P] = False
                    tok_fid = torch.arange(n_frames, device=device, dtype=torch.long).repeat_interleave(P)
                    idx_t = torch.arange(T, device=device, dtype=torch.long)
                    base_causal = idx_t.unsqueeze(1) >= idx_t.unsqueeze(0)
                    strictly_past = (tok_fid.unsqueeze(1) - tok_fid.unsqueeze(0)) > 0
                    tp_b = t_pos if t_pos.ndim == 2 else t_pos.unsqueeze(0).expand(B, -1)
                    in_win_r = (tp_b.unsqueeze(2) - tp_b.unsqueeze(1)) < float(w_frames)  # (B, T, T)
                    allowed_r = (
                        base_causal.view(1, 1, T, T)
                        & in_win_r.unsqueeze(1)
                        & (~(ev_r.view(B, 1, 1, T) & strictly_past.view(1, 1, T, T)))
                    )
                    out_rul = _gqa_sdpa(
                        q[:, kv_i * G : (kv_i + 1) * G],
                        k[:, kv_i : kv_i + 1],
                        v[:, kv_i : kv_i + 1],
                        is_causal=False,
                        attn_mask=allowed_r.expand(B, G, T, T),
                    )
                    r_rul = min(float(1.0 - ev_r.float().mean().item()), float(w_frames) / max(1, n_frames))
                else:
                    r_rul = min(1.0, float(w_frames) / max(1, n_frames))
                    out_rul = _gqa_frame_window_sdpa(
                        q[:, kv_i * G : (kv_i + 1) * G],
                        k[:, kv_i : kv_i + 1],
                        v[:, kv_i : kv_i + 1],
                        n_frames=n_frames,
                        P=P,
                        w_frames=w_frames,
                        sink_frames=0,
                    )
                out_parts.append(out_rul)
                r_sum += r_rul
            attn_out = torch.cat(out_parts, dim=1) if len(out_parts) > 1 else out_parts[0]
            ret_frac = r_sum / float(self.n_kv_heads)
        elif sink_window_frames is not None:
            n_s, n_r = int(sink_window_frames[0]), int(sink_window_frames[1])
            ret_frac = min(1.0, float(n_s + n_r) / max(1, n_frames))
            attn_out = _gqa_frame_window_sdpa(q, k, v, n_frames=n_frames, P=P, w_frames=n_r, sink_frames=n_s)
        elif sliding_window_frames is not None:
            w_m = int(sliding_window_frames)
            ret_frac = min(1.0, float(w_m) / max(1, n_frames))
            attn_out = _gqa_frame_window_sdpa(q, k, v, n_frames=n_frames, P=P, w_frames=w_m, sink_frames=0)
        else:
            attn_out = _gqa_sdpa(q, k, v, is_causal=True)

        out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T, self.q_dim))
        diag: Optional[Dict[str, torch.Tensor]] = None
        if return_diagnostics:
            diag = {"kv_retention_frac": torch.tensor(ret_frac, device=device)}
        return out, diag


class FoX2TierGQA(nn.Module):
    """Authentic Forgetting Transformer (Lin et al., ICLR 2025) lifted to 2-tier 2D+T video (`fox_dekker_2tier_w4`).

    - Archive KV groups (`hk = 0..n_mem-1`): intact 2D `(H, W)` spatial M-RoPE (`T`-RoPE disabled),
      per-token linear forget gate `f_{t,k} = softplus(-(w_k^T x_t + b_k)) >= 0`, cumulative log-decay
      `F_{m,k} = sum_{t<=m} f_{t,k}` packed exact into 4 Dekker double-bf16 channels (`60+4` / `124+4`)
      inside unmodified FlashAttention (zero custom kernels, write-once KV cache, `0.000000` leak).
    - Local ruler KV groups (`hk = n_mem..H_kv-1`, `(W=4, W=2)`): identical wall-clock `(T, H, W)` M-RoPE
      + fused `FlexAttention` sliding windows (`0.0` Dekker decay).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_head: int = 64,
        mrope_section: Optional[Tuple[int, int, int]] = None,
        rope_base: float = 10_000.0,
        ruler_window_frames: Tuple[int, ...] = (4, 2),
    ) -> None:
        super().__init__()
        if d_head not in DEKKER_CONSTANTS:
            raise ValueError(f"Unsupported d_head={d_head} for FoX2TierGQA")
        if mrope_section is None:
            mrope_section = (6, 12, 12) if d_head == 64 else (22, 20, 20)
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.gqa_groups = n_heads // n_kv_heads
        self.d_head = d_head
        self.d_qk_content = d_head - 4
        self.n_pairs_content = self.d_qk_content // 2
        assert sum(mrope_section) == self.n_pairs_content
        self.mrope_section = mrope_section
        self.rope_base = float(rope_base)
        self.ruler_window_tuple: Tuple[int, ...] = tuple(int(w) for w in ruler_window_frames)
        self.n_ruler_groups = len(self.ruler_window_tuple)
        self.n_mem_kv = n_kv_heads - self.n_ruler_groups
        assert self.n_mem_kv >= 1, f"FoX2TierGQA requires >=1 archive KV group, got n_kv={n_kv_heads}, rulers={ruler_window_frames}"

        self.s_bf16, self.z_scale, self.q_scale = DEKKER_CONSTANTS[d_head]

        self.q_dim = n_heads * self.d_qk_content
        self.k_dim = n_kv_heads * self.d_qk_content
        self.v_dim = n_kv_heads * d_head
        self.u_dim = self.n_mem_kv
        # Keep QKV projection separate from tiny u_dim (=2) so QKV output width is 16-aligned (WGMMA & 16B SDPA stride)
        self.qkv = nn.Linear(d_model, self.q_dim + self.k_dim + self.v_dim, bias=False)
        self.u_proj = nn.Linear(d_model, self.u_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * d_head, d_model, bias=False)
        self.q_norm = _HeadRMSNorm(self.d_qk_content)
        self.k_norm = _HeadRMSNorm(self.d_qk_content)

        # Lin et al. (ICLR 2025) multi-timescale forget-gate bias init calibrated to 24-144f (P=64 tok/f):
        # initial per-token f_0 in [0.0005, 0.005] -> [0.032, 0.32] nats/frame across archive groups.
        init_f = (
            torch.logspace(math.log10(0.0005), math.log10(0.005), steps=self.n_mem_kv, dtype=torch.float32)
            if self.n_mem_kv > 1
            else torch.tensor([0.0015], dtype=torch.float32)
        )
        self.forget_bias = nn.Parameter(-torch.log(torch.expm1(init_f)))

        inv_freq_content = 1.0 / (
            rope_base ** (torch.arange(0, self.n_pairs_content, dtype=torch.float32) / float(self.n_pairs_content))
        )
        t_idx, h_idx, w_idx = build_mrope_axis_indices(mrope_section, interleaved=True)
        self.register_buffer("inv_freq_content", inv_freq_content, persistent=False)
        self.register_buffer("t_pair_idx", t_idx, persistent=False)
        self.register_buffer("h_pair_idx", h_idx, persistent=False)
        self.register_buffer("w_pair_idx", w_idx, persistent=False)
        concat_order = torch.cat([t_idx, h_idx, w_idx], dim=0)
        self.register_buffer("mrope_inv_perm", torch.argsort(concat_order), persistent=False)
        # Disable temporal T-RoPE on archive groups (0..n_mem_kv-1); keep full wall-clock T-RoPE on local rulers
        t_mask = torch.ones((1, n_kv_heads, 1), dtype=torch.float32)
        t_mask[0, : self.n_mem_kv, 0] = 0.0
        self.register_buffer("t_rope_mask", t_mask, persistent=False)

    def _apply(self, fn):
        super()._apply(fn)
        self.inv_freq_content = self.inv_freq_content.float()
        self.t_rope_mask = self.t_rope_mask.float()
        return self

    def _assemble_dekker_qk(
        self,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        f_cum_mem: torch.Tensor,
        t_pos: torch.Tensor,
        h_pos: torch.Tensor,
        w_pos: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = q_raw.shape[0], q_raw.shape[2]
        dtype = q_raw.dtype
        Hk = self.n_kv_heads
        G = self.gqa_groups

        t_kv = t_pos.float().view(1, 1, T).expand(B, Hk, T) * self.t_rope_mask
        freq_t = self.inv_freq_content.index_select(0, self.t_pair_idx).view(1, 1, 1, -1)
        freq_h = self.inv_freq_content.index_select(0, self.h_pair_idx).view(1, 1, 1, -1)
        freq_w = self.inv_freq_content.index_select(0, self.w_pair_idx).view(1, 1, 1, -1)
        ang_t = t_kv.unsqueeze(-1) * freq_t
        ang_h = h_pos.float().view(1, 1, T, 1) * freq_h
        ang_w = w_pos.float().view(1, 1, T, 1) * freq_w
        cos_kv = torch.cat(
            [torch.cos(ang_t), torch.cos(ang_h).expand(B, Hk, T, -1), torch.cos(ang_w).expand(B, Hk, T, -1)], dim=-1
        ).index_select(-1, self.mrope_inv_perm)
        sin_kv = torch.cat(
            [torch.sin(ang_t), torch.sin(ang_h).expand(B, Hk, T, -1), torch.sin(ang_w).expand(B, Hk, T, -1)], dim=-1
        ).index_select(-1, self.mrope_inv_perm)

        q_rot = (
            _apply_rotary_interleaved(
                q_raw.view(B, Hk, G, T, self.d_qk_content),
                cos_kv.unsqueeze(2),
                sin_kv.unsqueeze(2),
            ).reshape(B, self.n_heads, T, self.d_qk_content)
            * self.q_scale
        )
        k_rot = _apply_rotary_interleaved(k_raw, cos_kv, sin_kv)

        # Pad zero decay on local ruler groups so all groups share uniform d_head=64/128 Dekker geometry
        z_mem = f_cum_mem.float() * self.z_scale  # (B, n_mem_kv, T)
        if self.n_ruler_groups > 0:
            z_rul = torch.zeros((B, self.n_ruler_groups, T), device=z_mem.device, dtype=torch.float32)
            z_full = torch.cat([z_mem, z_rul], dim=1)
        else:
            z_full = z_mem

        if dtype == torch.bfloat16:
            z_det = z_full.detach()
            z_hi_val = z_det.to(torch.bfloat16)
            z_lo = (z_det - z_hi_val.float()).to(torch.bfloat16)
            z_hi = (z_hi_val.float() + (z_full - z_det)).to(torch.bfloat16)
        else:
            z_hi = z_full.to(dtype)
            z_lo = (z_full.detach() - z_hi.detach().float()).to(dtype)

        s_const = torch.full_like(z_hi, self.s_bf16)
        k_dek = torch.stack([s_const, z_hi, s_const, z_lo], dim=-1)
        q_dek_kv = torch.stack([-z_hi, s_const, -z_lo, s_const], dim=-1)
        q_dek = q_dek_kv.unsqueeze(2).expand(B, Hk, G, T, 4).reshape(B, self.n_heads, T, 4)

        return torch.cat([q_rot, q_dek], dim=-1), torch.cat([k_rot, k_dek], dim=-1)

    def _project_qkvu(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        q_f, k_f, v_f = torch.split(self.qkv(x), [self.q_dim, self.k_dim, self.v_dim], dim=-1)
        q = self.q_norm(q_f.reshape(B, T, self.n_heads, self.d_qk_content).transpose(1, 2))
        k = self.k_norm(k_f.reshape(B, T, self.n_kv_heads, self.d_qk_content).transpose(1, 2))
        v = v_f.reshape(B, T, self.n_kv_heads, self.d_head).transpose(1, 2).contiguous()
        u_forget = self.u_proj(x).transpose(1, 2)  # (B, n_mem_kv, T)
        return q, k, v, u_forget

    def forward(
        self,
        x: torch.Tensor,
        n_frames: int,
        grid_hw: Tuple[int, int] = (8, 8),
        return_diagnostics: bool = False,
        sliding_window_frames: Optional[int] = None,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        evict_protect_recent_frames: int = 0,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, _ = x.shape
        H_p, W_p = grid_hw
        P = H_p * W_p
        assert T == n_frames * P, f"Expected T={n_frames*P}, got {T}"
        device = x.device
        G = self.gqa_groups

        q_raw, k_raw, v, u_forget = self._project_qkvu(x)
        # Authentic FoX log-forget gate: f_{t,k} = -log sigmoid(w_k^T x_t + b_k) = softplus(-(w_k^T x_t + b_k)) >= 0
        f_tok = F.softplus(-(u_forget.float() + self.forget_bias.float().view(1, self.n_mem_kv, 1)))
        f_cum = torch.cumsum(f_tok, dim=-1)  # (B, n_mem_kv, T) fp32
        g_fox = (1.0 - torch.exp(-f_tok)).clamp(0.0, 1.0)  # forget probability sigmoid(-(w^T x + b))

        t_pos = torch.arange(n_frames, device=device, dtype=torch.float32).repeat_interleave(P)
        h_pos = torch.arange(H_p, device=device, dtype=torch.float32).repeat_interleave(W_p).repeat(n_frames)
        w_pos = torch.arange(W_p, device=device, dtype=torch.float32).repeat(H_p).repeat(n_frames)
        q_full, k_full = self._assemble_dekker_qk(q_raw, k_raw, f_cum, t_pos, h_pos, w_pos)

        out_parts = []
        r_sum = 0.0
        q_mem, k_mem, v_mem = q_full[:, : self.n_mem_kv * G], k_full[:, : self.n_mem_kv], v[:, : self.n_mem_kv]
        if evict_gate_threshold is not None:
            # Gate-threshold KV eviction on FoX archive groups (matching Jacobian W_prot protocol for Gate F3)
            keep_k = g_fox > float(evict_gate_threshold)  # (B, n_mem_kv, T)
            keep_k[:, :, :P] = True  # frame 0 always retained
            tok_idx = torch.arange(T, device=device)
            causal = tok_idx.unsqueeze(1) >= tok_idx.unsqueeze(0)  # (T, T)
            fid = torch.arange(n_frames, device=device).repeat_interleave(P)
            f_diff = fid.unsqueeze(1) - fid.unsqueeze(0)
            evictable = f_diff > int(evict_protect_recent_frames)  # (T, T)
            # allowed[b, hk, qi, ki] = causal & (keep_k[b, hk, ki] | ~evictable[qi, ki])
            allowed_kv = causal.view(1, 1, T, T) & (keep_k.unsqueeze(2) | (~evictable).view(1, 1, T, T))
            allowed_q = allowed_kv.repeat_interleave(G, dim=1)
            out_mem = _gqa_sdpa(q_mem, k_mem, v_mem, is_causal=False, attn_mask=allowed_q)
            r_mem = float(keep_k.float().mean().item())
        elif sink_window_frames is not None:
            n_s, n_r = int(sink_window_frames[0]), int(sink_window_frames[1])
            r_mem = min(1.0, float(n_s + n_r) / max(1, n_frames))
            out_mem = _gqa_frame_window_sdpa(
                q_mem, k_mem, v_mem, n_frames=n_frames, P=P, w_frames=n_r, sink_frames=n_s
            )
        elif sliding_window_frames is not None:
            w_m = int(sliding_window_frames)
            r_mem = min(1.0, float(w_m) / max(1, n_frames))
            out_mem = _gqa_frame_window_sdpa(
                q_mem, k_mem, v_mem, n_frames=n_frames, P=P, w_frames=w_m, sink_frames=0
            )
        else:
            r_mem = 1.0
            out_mem = _gqa_sdpa(q_mem, k_mem, v_mem, is_causal=True)
        out_parts.append(out_mem)
        r_sum += self.n_mem_kv * r_mem

        for r_off, w_frames in enumerate(self.ruler_window_tuple):
            kv_i = self.n_mem_kv + r_off
            r_rul = min(1.0, float(w_frames) / max(1, n_frames))
            out_rul = _gqa_frame_window_sdpa(
                q_full[:, kv_i * G : (kv_i + 1) * G],
                k_full[:, kv_i : kv_i + 1],
                v[:, kv_i : kv_i + 1],
                n_frames=n_frames,
                P=P,
                w_frames=w_frames,
                sink_frames=0,
            )
            out_parts.append(out_rul)
            r_sum += r_rul

        attn_out = torch.cat(out_parts, dim=1) if len(out_parts) > 1 else out_parts[0]
        out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_head))
        diag: Optional[Dict[str, torch.Tensor]] = None
        if return_diagnostics:
            diag = {
                "kv_retention_frac": torch.tensor(r_sum / float(self.n_kv_heads), device=device),
                "f_tok": f_tok.detach(),
                "f_tok_mean": f_tok.detach().mean(dim=(0, 2)),
                "g_fox": g_fox.detach(),
                "f_cum_end": f_cum[:, :, -1].detach().mean(dim=0),
            }
        return out, diag


class CoPEFrame2TierGQA(nn.Module):
    """Strictly Raster-Causal Frame-Level Contextual Position Encoding (Golovneva et al., NeurIPS 2024)
    in the identical 2-tier 2D+T video layout (`cope_frame_2tier_w4`).

    - Archive KV groups (`hk = 0..n_mem-1`): intact 2D `(H, W)` spatial M-RoPE (`T`-RoPE disabled),
      query-conditioned frame gates `g_{m,tau} = sigmoid(<q_cope[m], k_bar[tau]> / sqrt(d_cope))`
      strictly over completed prior frames `tau < f_m` (`0.000000` intra-frame future leak),
      reverse-cumsummed to `p_{m, f_k} in [0, p_max]` (`p_{m, f_m} = 0` intra-frame identity),
      and linearly interpolated into learned CoPE position embeddings via exact inner-product linearity.
    - Local ruler KV groups (`hk = n_mem..H_kv-1`, `(W=4, W=2)`): identical wall-clock `(T, H, W)` M-RoPE
      + fused `FlexAttention` sliding windows.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_head: int = 64,
        mrope_section: Optional[Tuple[int, int, int]] = None,
        rope_base: float = 10_000.0,
        ruler_window_frames: Tuple[int, ...] = (4, 2),
        d_cope: int = 16,
        p_max: int = 32,
    ) -> None:
        super().__init__()
        if mrope_section is None:
            mrope_section = (8, 12, 12) if d_head == 64 else (24, 20, 20)
        assert sum(mrope_section) == d_head // 2
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.gqa_groups = n_heads // n_kv_heads
        self.d_head = d_head
        self.mrope_section = mrope_section
        self.rope_base = float(rope_base)
        self.ruler_window_tuple: Tuple[int, ...] = tuple(int(w) for w in ruler_window_frames)
        self.n_ruler_groups = len(self.ruler_window_tuple)
        self.n_mem_kv = n_kv_heads - self.n_ruler_groups
        self.n_mem_q = self.n_mem_kv * self.gqa_groups
        assert self.n_mem_kv >= 1
        self.d_cope = int(d_cope)
        self.p_max = int(p_max)

        self.q_dim = n_heads * d_head
        self.kv_dim = n_kv_heads * d_head
        self.qkv = nn.Linear(d_model, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, d_model, bias=False)
        self.q_norm = _HeadRMSNorm(d_head)
        self.k_norm = _HeadRMSNorm(d_head)

        # Dedicated CoPE gate projections + learned position embeddings E[0..p_max] (Golovneva et al. 2024)
        self.cope_q = nn.Linear(d_model, self.n_mem_q * self.d_cope, bias=False)
        self.cope_k = nn.Linear(d_model, self.n_mem_kv * self.d_cope, bias=False)
        self.cope_pos_emb = nn.Parameter(torch.randn(self.n_mem_q, self.p_max + 1, self.d_cope) * 0.02)

        n_pairs = d_head // 2
        inv_freq = 1.0 / (rope_base ** (torch.arange(0, n_pairs, dtype=torch.float32) / float(n_pairs)))
        t_idx, h_idx, w_idx = build_mrope_axis_indices(mrope_section, interleaved=True)
        self.register_buffer("inv_freq_t", inv_freq[t_idx].clone(), persistent=False)
        self.register_buffer("inv_freq_h", inv_freq[h_idx].clone(), persistent=False)
        self.register_buffer("inv_freq_w", inv_freq[w_idx].clone(), persistent=False)
        self.register_buffer("t_pair_idx", t_idx, persistent=False)
        self.register_buffer("h_pair_idx", h_idx, persistent=False)
        self.register_buffer("w_pair_idx", w_idx, persistent=False)
        concat_order = torch.cat([t_idx, h_idx, w_idx], dim=0)
        self.register_buffer("mrope_inv_perm", torch.argsort(concat_order), persistent=False)

    def _apply(self, fn):
        super()._apply(fn)
        self.inv_freq_t = self.inv_freq_t.float()
        self.inv_freq_h = self.inv_freq_h.float()
        self.inv_freq_w = self.inv_freq_w.float()
        return self

    def _compute_cos_sin(
        self,
        t_pos: torch.Tensor,
        h_pos: torch.Tensor,
        w_pos: torch.Tensor,
        disable_t: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ang_t = (
            torch.zeros((t_pos.shape[0], self.inv_freq_t.shape[0]), device=t_pos.device, dtype=torch.float32)
            if disable_t
            else (t_pos.unsqueeze(-1) * self.inv_freq_t.unsqueeze(0))
        )
        ang_h = h_pos.unsqueeze(-1) * self.inv_freq_h.unsqueeze(0)
        ang_w = w_pos.unsqueeze(-1) * self.inv_freq_w.unsqueeze(0)
        angles = torch.cat([ang_t, ang_h, ang_w], dim=-1).index_select(-1, self.mrope_inv_perm).view(1, 1, -1, self.d_head // 2)
        return torch.cos(angles), torch.sin(angles)

    def _compute_cope_frame_bias(
        self,
        q_cope: torch.Tensor,
        k_bar: torch.Tensor,
        q_frame_ids: torch.Tensor,
        k_frame_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact strictly raster-causal frame-level CoPE position bias.

        Args:
            q_cope: `(B, n_mem_q, T_q, d_cope)`
            k_bar:  `(B, n_mem_kv, F_k, d_cope)` — completed frame-mean key gate vectors
            q_frame_ids: `(T_q,)` long frame indices for queries
            k_frame_ids: `(F_k,)` long frame indices for keys

        Returns:
            `bias_frame`: `(B, n_mem_q, T_q, F_k)` float32 temporal position bias
            `g_past`:     `(B, n_mem_q, T_q, F_k)` float32 strictly-past gates (for X-ray diagnostics)
        """
        scale = 1.0 / math.sqrt(float(self.d_cope))
        k_bar_q = k_bar.repeat_interleave(self.gqa_groups, dim=1)  # (B, n_mem_q, F_k, d_cope)
        g_logits = torch.einsum("bhqd,bhfd->bhqf", q_cope.float(), k_bar_q.float()) * scale
        g_raw = torch.sigmoid(g_logits)
        strict_past = q_frame_ids.view(1, 1, -1, 1) > k_frame_ids.view(1, 1, 1, -1)
        g_past = g_raw * strict_past.to(g_raw.dtype)
        # Exact reverse cumsum: p[m, f_k] = sum_{tau = f_k}^{f_m - 1} g[m, tau], p[m, f_m] == 0.0
        p_frame = torch.flip(torch.cumsum(torch.flip(g_past, dims=[-1]), dim=-1), dims=[-1]).clamp(max=float(self.p_max))
        e_logits = torch.einsum("bhqd,hpd->bhqp", q_cope.float(), self.cope_pos_emb.float()) * scale
        p_lo = p_frame.floor().long()
        p_hi = (p_lo + 1).clamp(max=self.p_max)
        alpha = p_frame - p_lo.float()
        bias_frame = (1.0 - alpha) * e_logits.gather(-1, p_lo) + alpha * e_logits.gather(-1, p_hi)
        return bias_frame, g_past

    def forward(
        self,
        x: torch.Tensor,
        n_frames: int,
        grid_hw: Tuple[int, int] = (8, 8),
        return_diagnostics: bool = False,
        sliding_window_frames: Optional[int] = None,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        evict_protect_recent_frames: int = 0,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        del evict_gate_threshold, evict_protect_recent_frames  # CoPE has query-dependent positions (non-evictable statically)
        B, T, _ = x.shape
        H_p, W_p = grid_hw
        P = H_p * W_p
        assert T == n_frames * P, f"Expected T={n_frames*P}, got {T}"
        device = x.device
        G = self.gqa_groups

        q_flat, k_flat, v_flat = torch.split(self.qkv(x), [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = self.q_norm(q_flat.reshape(B, T, self.n_heads, self.d_head).transpose(1, 2))
        k = self.k_norm(k_flat.reshape(B, T, self.n_kv_heads, self.d_head).transpose(1, 2))
        v = v_flat.reshape(B, T, self.n_kv_heads, self.d_head).transpose(1, 2).contiguous()

        t_pos = torch.arange(n_frames, device=device, dtype=torch.float32).repeat_interleave(P)
        h_pos = torch.arange(H_p, device=device, dtype=torch.float32).repeat_interleave(W_p).repeat(n_frames)
        w_pos = torch.arange(W_p, device=device, dtype=torch.float32).repeat(H_p).repeat(n_frames)

        # Archive groups: 2D (H, W) spatial RoPE only (T-RoPE disabled); rulers: full wall-clock (T, H, W) M-RoPE
        cos_m, sin_m = self._compute_cos_sin(t_pos, h_pos, w_pos, disable_t=True)
        cos_r, sin_r = self._compute_cos_sin(t_pos, h_pos, w_pos, disable_t=False)
        q_mem = _apply_rotary_interleaved(q[:, : self.n_mem_q], cos_m, sin_m)
        k_mem = _apply_rotary_interleaved(k[:, : self.n_mem_kv], cos_m, sin_m)
        v_mem = v[:, : self.n_mem_kv]
        q_rul = _apply_rotary_interleaved(q[:, self.n_mem_q :], cos_r, sin_r)
        k_rul = _apply_rotary_interleaved(k[:, self.n_mem_kv :], cos_r, sin_r)

        # CoPE gate projections
        q_cope = self.cope_q(x).reshape(B, T, self.n_mem_q, self.d_cope).transpose(1, 2)
        k_cope = self.cope_k(x).reshape(B, T, self.n_mem_kv, self.d_cope).transpose(1, 2)
        k_bar = k_cope.view(B, self.n_mem_kv, n_frames, P, self.d_cope).mean(dim=3)  # (B, n_mem_kv, F, d_cope)

        k_fids = torch.arange(n_frames, device=device)
        k_tids = torch.arange(T, device=device)
        k_tok_fids = k_fids.repeat_interleave(P)

        # Single pass during training (F <= 32) for torch.compile; query-frame chunking during long-horizon eval (F > 32)
        q_chunk_f = n_frames if n_frames <= 32 else 16
        mem_out_chunks = []
        g_past_sum = 0.0
        g_past_sq_sum = 0.0
        g_past_lt005 = 0.0
        g_past_gt95 = 0.0
        g_past_cnt = 0.0
        p_end_mean = 0.0
        r_mem = 1.0
        if sink_window_frames is not None:
            r_mem = min(1.0, float(int(sink_window_frames[0]) + int(sink_window_frames[1])) / max(1, n_frames))
        elif sliding_window_frames is not None:
            r_mem = min(1.0, float(int(sliding_window_frames)) / max(1, n_frames))

        for f0 in range(0, n_frames, q_chunk_f):
            f1 = min(n_frames, f0 + q_chunk_f)
            t0, t1 = f0 * P, f1 * P
            kv_f_end = f1
            kv_t_end = f1 * P
            q_fids_c = torch.arange(f0, f1, device=device).repeat_interleave(P)
            q_tids_c = torch.arange(t0, t1, device=device)
            bias_f, g_p = self._compute_cope_frame_bias(
                q_cope[:, :, t0:t1, :], k_bar[:, :, :kv_f_end, :], q_fids_c, k_fids[:kv_f_end]
            )
            if return_diagnostics:
                past_m = (q_fids_c.view(1, 1, -1, 1) > k_fids[:kv_f_end].view(1, 1, 1, -1)).expand_as(g_p)
                if past_m.any():
                    gp_v = g_p.detach()[past_m]
                    g_past_sum += float(gp_v.sum().item())
                    g_past_sq_sum += float(gp_v.pow(2).sum().item())
                    g_past_lt005 += float((gp_v < 0.05).sum().item())
                    g_past_gt95 += float((gp_v > 0.95).sum().item())
                    g_past_cnt += float(gp_v.numel())
                if f1 == n_frames:
                    # Mean total counted distance from frame 0 to the final frame (clamped at p_max)
                    p_end_mean = float(g_p.detach()[:, :, -P:, :-1].sum(dim=-1).clamp(max=float(self.p_max)).mean().item()) if n_frames > 1 else 0.0

            bias_tok = bias_f.repeat_interleave(P, dim=-1)  # (B, n_mem_q, T_c, kv_t_end)
            allowed = q_tids_c.unsqueeze(1) >= k_tids[:kv_t_end].unsqueeze(0)
            if sink_window_frames is not None:
                n_s, n_r = int(sink_window_frames[0]), int(sink_window_frames[1])
                kf_s = k_tok_fids[:kv_t_end]
                allowed = allowed & ((kf_s.unsqueeze(0) < n_s) | ((q_fids_c.unsqueeze(1) - kf_s.unsqueeze(0)) < n_r))
            elif sliding_window_frames is not None:
                w_m = int(sliding_window_frames)
                kf_s = k_tok_fids[:kv_t_end]
                allowed = allowed & ((q_fids_c.unsqueeze(1) - kf_s.unsqueeze(0)) < w_m)
            neg_inf = torch.tensor(float("-inf"), device=device, dtype=torch.float32)
            attn_bias = torch.where(allowed.view(1, 1, t1 - t0, kv_t_end), bias_tok, neg_inf).to(q_mem.dtype)
            mem_out_chunks.append(
                _gqa_sdpa(
                    q_mem[:, :, t0:t1, :],
                    k_mem[:, :, :kv_t_end, :],
                    v_mem[:, :, :kv_t_end, :],
                    is_causal=False,
                    attn_mask=attn_bias,
                )
            )
        out_parts = [torch.cat(mem_out_chunks, dim=2) if len(mem_out_chunks) > 1 else mem_out_chunks[0]]
        r_sum = self.n_mem_kv * r_mem

        for r_off, w_frames in enumerate(self.ruler_window_tuple):
            kv_i = self.n_mem_kv + r_off
            r_rul = min(1.0, float(w_frames) / max(1, n_frames))
            out_rul = _gqa_frame_window_sdpa(
                q_rul[:, r_off * G : (r_off + 1) * G],
                k_rul[:, r_off : r_off + 1],
                v[:, kv_i : kv_i + 1],
                n_frames=n_frames,
                P=P,
                w_frames=w_frames,
                sink_frames=0,
            )
            out_parts.append(out_rul)
            r_sum += r_rul

        attn_out = torch.cat(out_parts, dim=1) if len(out_parts) > 1 else out_parts[0]
        out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T, self.q_dim))
        diag: Optional[Dict[str, torch.Tensor]] = None
        if return_diagnostics:
            gm = g_past_sum / max(1.0, g_past_cnt)
            gvar = max(0.0, g_past_sq_sum / max(1.0, g_past_cnt) - gm * gm)
            diag = {
                "kv_retention_frac": torch.tensor(r_sum / float(self.n_kv_heads), device=device),
                "cope_gate_mean": torch.tensor(gm, device=device),
                "cope_gate_std": torch.tensor(math.sqrt(gvar), device=device),
                "cope_gate_frac_lt_005": torch.tensor(g_past_lt005 / max(1.0, g_past_cnt), device=device),
                "cope_gate_frac_gt_95": torch.tensor(g_past_gt95 / max(1.0, g_past_cnt), device=device),
                "cope_p_end_mean": torch.tensor(p_end_mean, device=device),
            }
        return out, diag


class VideoWMBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_head: int,
        d_ff: int,
        arm: str,
        grid_hw: Tuple[int, int] = (8, 8),
        rope_base: float = 10_000.0,
        slot_pool_mode: str = "rms",
        ruler_window_frames: int = 2,
        action_dim: int = 0,
    ) -> None:
        super().__init__()
        self.arm = arm
        self.norm1 = RMSNorm(d_model)
        if arm in (
            "standard_mrope",
            "videorope_lowfreq",
            "hope_hybrid_t",
            "standard_mrope_w2ruler",
            "videorope_lowfreq_w2ruler",
            "hope_hybrid_t_w2ruler",
            "standard_mrope_2tier_w4",
        ):
            base_rw: Optional[int | Tuple[int, ...]]
            if arm.endswith("_2tier_w4"):
                base_rw = (4, 2)
            elif arm.endswith("_w2ruler"):
                base_rw = ruler_window_frames
            else:
                base_rw = None
            base_sec = (8, 12, 12) if d_head == 64 else (24, 20, 20)
            self.attn: nn.Module = BaselineMRoPEGQA(
                d_model=d_model,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                d_head=d_head,
                arm=arm,
                mrope_section=base_sec,
                rope_base=rope_base,
                ruler_window_frames=base_rw,
            )
        elif arm in (
            "naive_helical_mrope",
            "jacobian_helical_mrope",
            "naive_helical_v2",
            "jacobian_helical_v2",
            "jacobian_helical_v2_multiscale",
            "naive_helical_mean_rot",
            "helical_2tier_w4",
            "jacobian_helical_2tier_w4",
            "wallclock_jacobian_2tier_w4",
            "wallclock_decay_2tier_w4",
            "wallclock_decay_jacobian_2tier_w4",
            "helical_nodecay_2tier_w4",
            "jacobian_nodecay_2tier_w4",
            "event_evict_2ch_2tier_w4",
            "event_evict_2ch_nope_2tier_w4",
            "ema_fox_2tier_w4",
        ):
            is_v2_tnope = arm in ("naive_helical_v2", "jacobian_helical_v2", "jacobian_helical_v2_multiscale")
            is_2ch_bias = arm in ("event_evict_2ch_2tier_w4", "event_evict_2ch_nope_2tier_w4")
            is_2ch_nope = arm == "event_evict_2ch_nope_2tier_w4"
            use_mean = is_v2_tnope or arm in (
                "naive_helical_mean_rot",
                "helical_2tier_w4",
                "jacobian_helical_2tier_w4",
                "wallclock_jacobian_2tier_w4",
                "wallclock_decay_2tier_w4",
                "wallclock_decay_jacobian_2tier_w4",
                "helical_nodecay_2tier_w4",
                "jacobian_nodecay_2tier_w4",
                "event_evict_2ch_2tier_w4",
                "event_evict_2ch_nope_2tier_w4",
                "ema_fox_2tier_w4",
            )
            eff_pool = "mean" if use_mean else slot_pool_mode
            is_2tier = arm in (
                "helical_2tier_w4",
                "jacobian_helical_2tier_w4",
                "wallclock_jacobian_2tier_w4",
                "wallclock_decay_2tier_w4",
                "wallclock_decay_jacobian_2tier_w4",
                "helical_nodecay_2tier_w4",
                "jacobian_nodecay_2tier_w4",
                "event_evict_2ch_2tier_w4",
                "event_evict_2ch_nope_2tier_w4",
                "ema_fox_2tier_w4",
            )
            is_wc_coord = arm in (
                "wallclock_jacobian_2tier_w4",
                "wallclock_decay_2tier_w4",
                "wallclock_decay_jacobian_2tier_w4",
            )
            is_no_decay = arm in (
                "wallclock_jacobian_2tier_w4",
                "helical_nodecay_2tier_w4",
                "jacobian_nodecay_2tier_w4",
                "event_evict_2ch_2tier_w4",
                "event_evict_2ch_nope_2tier_w4",
            )
            has_jac_bias = (
                arm.startswith("jacobian_")
                or arm
                in (
                    "wallclock_jacobian_2tier_w4",
                    "wallclock_decay_jacobian_2tier_w4",
                    "event_evict_2ch_2tier_w4",
                    "event_evict_2ch_nope_2tier_w4",
                )
            )
            if is_2ch_bias and not is_2ch_nope:
                hel_sec = (7, 12, 12) if d_head == 64 else (23, 20, 20)
            else:
                hel_sec = (6, 12, 12) if d_head == 64 else (22, 20, 20)
            self.attn = HelicalMRoPEGQA(
                d_model=d_model,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                d_head=d_head,
                d_gate=32,
                mrope_section=hel_sec,
                mrope_interleaved=True,
                coarse_grid=grid_hw,  # exact patch-matched EMA (Area-Chair Bug #1 fix!)
                rope_base=rope_base,
                value_mode="none",
                slot_pool_mode=eff_pool,
                qk_norm=True,
                n_zero_floor_groups=(n_kv_heads - 2) if is_2tier else (n_kv_heads - 1),
                has_ruler_group=True,
                ruler_window_frames=(4, 2) if is_2tier else ruler_window_frames,
                init_ruler_eps=0.85,
                enable_jacobian=has_jac_bias,
                jacobian_eps=1e-4,
                init_jacobian_beta=1.0,
                jacobian_beta_mode="fixed",
                ar_raster_causal=True,
                vault_t_nope=is_v2_tnope,
                mem_t_nope=(arm == "ema_fox_2tier_w4"),
                wallclock_t_coord=is_wc_coord,
                disable_dekker_decay=is_no_decay,
                dekker_mode="key_bias_2ch" if is_2ch_bias else "dekker_4ch",
                nope_content_pairs=1 if is_2ch_nope else 0,
                multiscale_jacobian_group=(n_kv_heads - 2) if arm.endswith("_multiscale") else None,
            )
        elif arm == "fox_dekker_2tier_w4":
            fox_sec = (6, 12, 12) if d_head == 64 else (22, 20, 20)
            self.attn = FoX2TierGQA(
                d_model=d_model,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                d_head=d_head,
                mrope_section=fox_sec,
                rope_base=rope_base,
                ruler_window_frames=(4, 2),
            )
        elif arm == "cope_frame_2tier_w4":
            cope_sec = (8, 12, 12) if d_head == 64 else (24, 20, 20)
            self.attn = CoPEFrame2TierGQA(
                d_model=d_model,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                d_head=d_head,
                mrope_section=cope_sec,
                rope_base=rope_base,
                ruler_window_frames=(4, 2),
                d_cope=16,
                p_max=32,
            )
        else:
            raise ValueError(f"Unknown VideoWM arm {arm!r}")

        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        n_frames: int,
        grid_hw: Tuple[int, int] = (8, 8),
        return_diagnostics: bool = False,
        sliding_window_frames: Optional[int] = None,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        evict_protect_recent_frames: int = 0,
        external_evict_mask: Optional[torch.Tensor] = None,
        external_t_pos: Optional[torch.Tensor] = None,
        external_evict_rulers: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        if isinstance(self.attn, HelicalMRoPEGQA):
            h, diag = self.attn(
                self.norm1(x),
                n_frames=n_frames,
                grid_hw=grid_hw,
                return_diagnostics=return_diagnostics,
                evict_gate_threshold=evict_gate_threshold,
                evict_protect_recent_frames=evict_protect_recent_frames,
            )
        elif isinstance(self.attn, FoX2TierGQA):
            h, diag = self.attn(
                self.norm1(x),
                n_frames=n_frames,
                grid_hw=grid_hw,
                return_diagnostics=return_diagnostics,
                sliding_window_frames=sliding_window_frames,
                sink_window_frames=sink_window_frames,
                evict_gate_threshold=evict_gate_threshold,
                evict_protect_recent_frames=evict_protect_recent_frames,
            )
        elif isinstance(self.attn, BaselineMRoPEGQA):
            h, diag = self.attn(
                self.norm1(x),
                n_frames=n_frames,
                grid_hw=grid_hw,
                return_diagnostics=return_diagnostics,
                sliding_window_frames=sliding_window_frames,
                sink_window_frames=sink_window_frames,
                external_evict_mask=external_evict_mask,
                external_t_pos=external_t_pos,
                external_evict_rulers=external_evict_rulers,
            )
        else:
            h, diag = self.attn(
                self.norm1(x),
                n_frames=n_frames,
                grid_hw=grid_hw,
                return_diagnostics=return_diagnostics,
                sliding_window_frames=sliding_window_frames,
                sink_window_frames=sink_window_frames,
            )
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, diag


class VideoWorldModel(nn.Module):
    """~31M parameter-matched 2D+T raster-causal autoregressive discrete-video Transformer."""

    # H100 WGMMA-aligned (`d_ff % 16 == 0`) defaults for all Phase 1-3 trainings.
    # Use `VideoWorldModel.infer_dff_from_state_dict(sd)` when loading legacy Stage 4-6 ckpts (1576 / 2024).
    PARAM_MATCHED_DFF_512 = {
        "standard_mrope": 1600,
        "videorope_lowfreq": 1600,
        "hope_hybrid_t": 1600,
        "naive_helical_mrope": 1568,
        "jacobian_helical_mrope": 1568,
        "standard_mrope_w2ruler": 1600,
        "videorope_lowfreq_w2ruler": 1600,
        "hope_hybrid_t_w2ruler": 1600,
        "naive_helical_v2": 1568,
        "jacobian_helical_v2": 1568,
        "jacobian_helical_v2_multiscale": 1568,
        "naive_helical_mean_rot": 1568,
        "helical_2tier_w4": 1568,
        "jacobian_helical_2tier_w4": 1568,
        "wallclock_jacobian_2tier_w4": 1568,
        "wallclock_decay_2tier_w4": 1568,
        "wallclock_decay_jacobian_2tier_w4": 1568,
        "helical_nodecay_2tier_w4": 1568,
        "jacobian_nodecay_2tier_w4": 1568,
        "event_evict_2ch_2tier_w4": 1568,
        "event_evict_2ch_nope_2tier_w4": 1568,
        "standard_mrope_2tier_w4": 1600,
        "fox_dekker_2tier_w4": 1616,
        "ema_fox_2tier_w4": 1568,
        "cope_frame_2tier_w4": 1568,
    }

    PARAM_MATCHED_DFF_768 = {
        "standard_mrope": 2048,
        "videorope_lowfreq": 2048,
        "hope_hybrid_t": 2048,
        "naive_helical_mrope": 2016,
        "jacobian_helical_mrope": 2016,
        "standard_mrope_w2ruler": 2048,
        "videorope_lowfreq_w2ruler": 2048,
        "hope_hybrid_t_w2ruler": 2048,
        "naive_helical_v2": 2016,
        "jacobian_helical_v2": 2016,
        "jacobian_helical_v2_multiscale": 2016,
        "naive_helical_mean_rot": 2016,
        "helical_2tier_w4": 2016,
        "jacobian_helical_2tier_w4": 2016,
        "wallclock_jacobian_2tier_w4": 2016,
        "wallclock_decay_2tier_w4": 2016,
        "wallclock_decay_jacobian_2tier_w4": 2016,
        "helical_nodecay_2tier_w4": 2016,
        "jacobian_nodecay_2tier_w4": 2016,
        "event_evict_2ch_2tier_w4": 2016,
        "event_evict_2ch_nope_2tier_w4": 2016,
        "standard_mrope_2tier_w4": 2048,
        "fox_dekker_2tier_w4": 2064,
        "ema_fox_2tier_w4": 2016,
        "cope_frame_2tier_w4": 2000,
    }

    PARAM_MATCHED_DFF_1024_D128 = {
        "standard_mrope": 2816,
        "videorope_lowfreq": 2816,
        "hope_hybrid_t": 2816,
        "naive_helical_mrope": 2784,
        "jacobian_helical_mrope": 2784,
        "standard_mrope_w2ruler": 2816,
        "videorope_lowfreq_w2ruler": 2816,
        "hope_hybrid_t_w2ruler": 2816,
        "naive_helical_v2": 2784,
        "jacobian_helical_v2": 2784,
        "jacobian_helical_v2_multiscale": 2784,
        "naive_helical_mean_rot": 2784,
        "helical_2tier_w4": 2784,
        "jacobian_helical_2tier_w4": 2784,
        "wallclock_jacobian_2tier_w4": 2784,
        "wallclock_decay_2tier_w4": 2784,
        "wallclock_decay_jacobian_2tier_w4": 2784,
        "helical_nodecay_2tier_w4": 2784,
        "jacobian_nodecay_2tier_w4": 2784,
        "event_evict_2ch_2tier_w4": 2784,
        "event_evict_2ch_nope_2tier_w4": 2784,
        "standard_mrope_2tier_w4": 2816,
        "fox_dekker_2tier_w4": 2832,
        "ema_fox_2tier_w4": 2784,
        "cope_frame_2tier_w4": 2784,
    }

    def __init__(
        self,
        arm: str,
        vocab_size: int = 8192,
        n_layers: int = 8,
        d_model: int = 512,
        n_heads: int = 8,
        n_kv_heads: int = 4,
        d_head: int = 64,
        d_ff: Optional[int] = None,
        grid_hw: Tuple[int, int] = (8, 8),
        rope_base: float = 10_000.0,
        slot_pool_mode: str = "rms",
        ruler_window_frames: int = 2,
        action_dim: int = 0,
    ) -> None:
        super().__init__()
        if arm not in VIDEO_WM_ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {VIDEO_WM_ARMS}")
        if d_ff is None:
            if d_model == 512 and n_heads == 8 and n_kv_heads == 4 and d_head == 64:
                d_ff = self.PARAM_MATCHED_DFF_512[arm]
            elif d_model == 768 and n_heads == 12 and n_kv_heads == 4 and d_head == 64:
                d_ff = self.PARAM_MATCHED_DFF_768[arm]
            elif d_model == 1024 and n_heads == 8 and n_kv_heads == 4 and d_head == 128:
                d_ff = self.PARAM_MATCHED_DFF_1024_D128[arm]
            else:
                raise ValueError(f"Provide explicit d_ff for (d_model={d_model}, n_heads={n_heads}, n_kv_heads={n_kv_heads}, d_head={d_head})")
        self.arm = arm
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.d_model = d_model
        self.grid_hw = grid_hw
        self.rope_base = rope_base
        self.slot_pool_mode = slot_pool_mode
        self.action_dim = int(action_dim)

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        if self.action_dim > 0:
            act_fc1 = nn.Linear(self.action_dim, 128)
            act_fc2 = nn.Linear(128, d_model)
            nn.init.normal_(act_fc2.weight, mean=0.0, std=0.02)
            nn.init.zeros_(act_fc2.bias)
            act_norm = RMSNorm(d_model)
            # Zero-init RMSNorm scale prevents AdamW step-1 norm explosion from drowning tok_emb (RMS=0.02)!
            nn.init.zeros_(act_norm.weight)
            self.act_proj: Optional[nn.Sequential] = nn.Sequential(
                act_fc1,
                nn.SiLU(),
                act_fc2,
                act_norm,
            )
        else:
            self.act_proj = None

        self.blocks = nn.ModuleList(
            [
                VideoWMBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    d_head=d_head,
                    d_ff=d_ff,
                    arm=arm,
                    grid_hw=grid_hw,
                    rope_base=rope_base,
                    slot_pool_mode=slot_pool_mode,
                    ruler_window_frames=ruler_window_frames,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight-tied

        # Residual output projection scaling (standard GPT-2 / Llama depth init)
        res_std = 0.02 / math.sqrt(2.0 * n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.mlp.w_down.weight, mean=0.0, std=res_std)

    @staticmethod
    def infer_dff_from_state_dict(state_dict: Dict[str, torch.Tensor]) -> int:
        """Infer exact `d_ff` from any saved checkpoint (backward-compatible with Stage 4-6 1576/2024 ckpts)."""
        for k, v in state_dict.items():
            if k.endswith("blocks.0.mlp.w_down.weight") and v.ndim == 2:
                return int(v.shape[1])
        raise KeyError("Could not find 'blocks.0.mlp.w_down.weight' in state_dict to infer d_ff")

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_jacobian_eps(self, eps: float) -> None:
        """Log-linear epsilon annealing helper (`1.0 -> 1e-4` at fixed `beta = 1.0`)."""
        for blk in self.blocks:
            if isinstance(blk.attn, HelicalMRoPEGQA) and blk.attn.enable_jacobian:
                blk.attn.set_jacobian_eps(eps)

    def set_yarn_t_scale(
        self,
        scale: float,
        orig_frames: int = 24,
        alpha: float = 1.0,
        beta: float = 32.0,
        apply_mscale: bool = True,
    ) -> None:
        """Eval-time Oracle YaRN temporal-axis-only scaling for `BaselineMRoPEGQA` arms."""
        for blk in self.blocks:
            if isinstance(blk.attn, BaselineMRoPEGQA):
                blk.attn.set_yarn_t_scale(
                    scale=scale, orig_frames=orig_frames, alpha=alpha, beta=beta, apply_mscale=apply_mscale
                )

    def _build_shifted_action_tok_emb(
        self,
        action_cond: torch.Tensor,
        f_start: int,
        f_end: int,
        P: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Strictly causal `-1`-token shifted action embedding for chunk `[f_start, f_end)`.

        Token at global index `t` predicts token `t + 1` in frame `(t + 1) // P`, so position `t`
        receives `act_proj(action_cond[:, (t + 1) // P])` (zero when `(t + 1) // P >= action_cond.shape[1]`).
        Guarantees exact `0.000000` leak of `action_cond[:, f]` into ALL logits predicting frames `< f`!
        """
        assert self.act_proj is not None, "action_cond passed to model initialized with action_dim=0"
        B, F_act, _ = action_cond.shape
        device = action_cond.device
        t_start = f_start * P
        t_end = f_end * P
        pred_f = (torch.arange(t_start, t_end, device=device) + 1) // P  # (T_c,)
        in_bounds = pred_f < F_act
        pred_f_clamped = pred_f.clamp(max=F_act - 1)
        # Project only the unique frame indices needed for this chunk
        f_lo = int(pred_f_clamped[0].item())
        f_hi = int(pred_f_clamped[-1].item()) + 1
        a_emb = self.act_proj(action_cond[:, f_lo:f_hi, :].to(dtype=dtype))  # (B, f_hi - f_lo, D)
        rel_idx = pred_f_clamped - f_lo
        tok_a = a_emb.index_select(1, rel_idx)  # (B, T_c, D)
        if not bool(in_bounds.all()):
            tok_a = tok_a * in_bounds.view(1, -1, 1).to(dtype=dtype)
        return tok_a

    def forward(
        self,
        idx: torch.Tensor,
        n_frames: int,
        grid_hw: Optional[Tuple[int, int]] = None,
        return_diagnostics: bool = False,
        sliding_window_frames: Optional[int] = None,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        evict_protect_recent_frames: int = 0,
        action_cond: Optional[torch.Tensor] = None,
        external_evict_mask: Optional[torch.Tensor] = None,
        external_t_pos: Optional[torch.Tensor] = None,
        external_evict_rulers: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[Dict[str, torch.Tensor]]]]:
        ghw = grid_hw or self.grid_hw
        P = ghw[0] * ghw[1]
        x = self.tok_emb(idx)
        if action_cond is not None:
            assert self.act_proj is not None, "Model must be created with action_dim > 0 to use action_cond"
            # Causal -1-token shift: position t predicts (t+1)//P! (Inductor-friendly zero-.item() path)
            a_emb = self.act_proj(action_cond[:, :n_frames, :].to(dtype=x.dtype))  # (B, n_frames, D)
            a_rep = a_emb.repeat_interleave(P, dim=1)  # (B, T, D)
            if action_cond.shape[1] > n_frames:
                a_next = self.act_proj(action_cond[:, n_frames : n_frames + 1, :].to(dtype=x.dtype))
            else:
                a_next = torch.zeros_like(a_emb[:, :1, :])
            a_shifted = torch.cat([a_rep[:, 1:, :], a_next], dim=1)
            x = x + a_shifted
        diags: Optional[List[Dict[str, torch.Tensor]]] = [] if return_diagnostics else None
        for blk in self.blocks:
            x, d = blk(
                x,
                n_frames=n_frames,
                grid_hw=ghw,
                return_diagnostics=return_diagnostics,
                sliding_window_frames=sliding_window_frames,
                sink_window_frames=sink_window_frames,
                evict_gate_threshold=evict_gate_threshold,
                evict_protect_recent_frames=evict_protect_recent_frames,
                external_evict_mask=external_evict_mask,
                external_t_pos=external_t_pos,
                external_evict_rulers=external_evict_rulers,
            )
            if diags is not None and d is not None:
                diags.append(d)
        logits = self.lm_head(self.final_norm(x))
        return logits, diags

    @torch.no_grad()
    def generate_frames_cached(
        self,
        prompt_tokens: torch.Tensor,
        prompt_frames: int,
        gen_frames: int,
        grid_hw: Optional[Tuple[int, int]] = None,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        evict_protect_recent_frames: int = 0,
        return_logits: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: Optional[torch.Generator] = None,
        episode_seeds: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Exact `O(T)` KV-cached closed-loop greedy autoregressive frame generator.

        Mathematically identical to dense token-by-token `forward()` across ALL `VideoWorldModel` arms
        (`standard_mrope*`, `hope_hybrid_t*`, `naive_helical_mean_rot`, `jacobian_helical_2tier_w4`,
        including exact `evict_gate_threshold` + `evict_protect_recent_frames` sparse-KV eviction),
        while running ~20-40x faster on long horizons (`120+` prompt frames).

        Args:
            prompt_tokens: `(B, prompt_frames * P)` integer prompt token IDs.
            prompt_frames: Number of prompt frames (`>= 1`).
            gen_frames: Number of frames to generate autoregressively (`>= 1`).
            grid_hw: Spatial patch grid `(H_p, W_p)` (defaults to `self.grid_hw`).
            evict_gate_threshold: Optional causal KV eviction gate threshold `tau`.
            evict_protect_recent_frames: Optional recent-frame protection window `W_protect`.
            return_logits: If True, also returns `(B, gen_frames * P, vocab_size)` step logits.

        Returns:
            `(gen_tokens: (B, gen_frames, P), optional_logits)`
        """
        ghw = grid_hw or self.grid_hw
        H_p, W_p = ghw
        P = H_p * W_p
        B = prompt_tokens.shape[0]
        device = prompt_tokens.device
        pf = int(prompt_frames)
        gf = int(gen_frames)
        assert prompt_tokens.shape[1] == pf * P, f"Expected prompt len {pf * P}, got {prompt_tokens.shape[1]}"
        total_f = pf + gf
        max_T = total_f * P

        # 1) Parallel prefill over all `pf` prompt frames, populating exact per-layer KV + EMA/clock caches
        x = self.tok_emb(prompt_tokens)
        kv_dtype = x.dtype
        caches: List[Dict[str, object]] = []
        r_grid = torch.arange(H_p, device=device, dtype=torch.float32).repeat_interleave(W_p)
        c_grid = torch.arange(W_p, device=device, dtype=torch.float32).repeat(H_p)

        for blk in self.blocks:
            h_in = blk.norm1(x)
            attn = blk.attn
            T_pre = pf * P
            if isinstance(attn, BaselineMRoPEGQA):
                q_flat, k_flat, v_flat = torch.split(attn.qkv(h_in), [attn.q_dim, attn.kv_dim, attn.kv_dim], dim=-1)
                q = attn.q_norm(q_flat.reshape(B, T_pre, attn.n_heads, attn.d_head).transpose(1, 2))
                k = attn.k_norm(k_flat.reshape(B, T_pre, attn.n_kv_heads, attn.d_head).transpose(1, 2))
                v = v_flat.reshape(B, T_pre, attn.n_kv_heads, attn.d_head).transpose(1, 2)

                t_pos = torch.arange(pf, device=device, dtype=torch.float32).repeat_interleave(P)
                h_pos = r_grid.repeat(pf)
                w_pos = c_grid.repeat(pf)
                angles = torch.empty((1, 1, T_pre, attn.d_head // 2), device=device, dtype=torch.float32)
                angles[0, 0, :, attn.t_pair_idx] = t_pos.unsqueeze(-1) * attn.inv_freq_t.unsqueeze(0)
                angles[0, 0, :, attn.h_pair_idx] = h_pos.unsqueeze(-1) * attn.inv_freq_h.unsqueeze(0)
                angles[0, 0, :, attn.w_pair_idx] = w_pos.unsqueeze(-1) * attn.inv_freq_w.unsqueeze(0)
                cos, sin = torch.cos(angles), torch.sin(angles)
                q = _apply_rotary_interleaved(q, cos, sin)
                k = _apply_rotary_interleaved(k, cos, sin)

                k_cache = torch.empty((B, attn.n_kv_heads, max_T, attn.d_head), device=device, dtype=k.dtype)
                v_cache = torch.empty((B, attn.n_kv_heads, max_T, attn.d_head), device=device, dtype=v.dtype)
                k_cache[:, :, :T_pre] = k
                v_cache[:, :, :T_pre] = v

                if attn.ruler_window_tuple is not None:
                    n_rul = len(attn.ruler_window_tuple)
                    n_mem_kv = attn.n_kv_heads - n_rul
                    G = attn.gqa_groups
                    out_parts = []
                    if n_mem_kv > 0:
                        if sink_window_frames is not None:
                            mem_mask, _ = build_frame_window_or_sink_mask(
                                pf, P, device=device, sink_window_frames=sink_window_frames
                            )
                            out_parts.append(
                                _gqa_sdpa(
                                    q[:, : n_mem_kv * G], k[:, :n_mem_kv], v[:, :n_mem_kv], is_causal=False, attn_mask=mem_mask
                                )
                            )
                        else:
                            out_parts.append(_gqa_sdpa(q[:, : n_mem_kv * G], k[:, :n_mem_kv], v[:, :n_mem_kv], is_causal=True))
                    for r_off, w_frames in enumerate(attn.ruler_window_tuple):
                        kv_i = n_mem_kv + r_off
                        rul_mask, _ = build_frame_window_or_sink_mask(pf, P, device=device, sliding_window_frames=w_frames)
                        out_parts.append(
                            _gqa_sdpa(
                                q[:, kv_i * G : (kv_i + 1) * G],
                                k[:, kv_i : kv_i + 1],
                                v[:, kv_i : kv_i + 1],
                                is_causal=False,
                                attn_mask=rul_mask,
                            )
                        )
                    attn_out = torch.cat(out_parts, dim=1) if len(out_parts) > 1 else out_parts[0]
                elif sink_window_frames is not None:
                    sw_mask, _ = build_frame_window_or_sink_mask(pf, P, device=device, sink_window_frames=sink_window_frames)
                    attn_out = _gqa_sdpa(q, k, v, is_causal=False, attn_mask=sw_mask)
                else:
                    attn_out = _gqa_sdpa(q, k, v, is_causal=True)

                h_att = attn.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T_pre, attn.q_dim))
                caches.append({"kind": "baseline", "k": k_cache, "v": v_cache})
            else:
                assert isinstance(attn, HelicalMRoPEGQA)
                assert attn.ar_raster_causal and attn.coarse_grid == ghw and attn.multiscale_jacobian_group is None, (
                    "generate_frames_cached requires ar_raster_causal=True, coarse_grid==grid_hw, multiscale_jacobian_group=None"
                )
                q_raw, k_raw, v_raw, u_flat = attn._project_qkvu(h_in)
                g_frame, last_ema, g_patch = attn._compute_frame_ticks(u_flat, pf, ghw, prev_ema=None, return_patch_g=True)
                assert g_patch is not None
                if attn.wallclock_t_coord:
                    c_frame_lag = torch.arange(pf, device=device, dtype=torch.float32).view(1, 1, pf).expand(B, attn.n_kv_heads, pf)
                    cur_clock = torch.full((B, attn.n_kv_heads), float(pf), device=device, dtype=torch.float32)
                else:
                    zero_pad = torch.zeros_like(g_frame[:, :, :1])
                    c_frame_lag = torch.cumsum(torch.cat([zero_pad, g_frame[:, :, :-1]], dim=-1), dim=-1)
                    cur_clock = c_frame_lag[:, :, -1] + g_frame[:, :, -1]  # exact C_{pf} for frame pf!
                clock_kv = c_frame_lag.repeat_interleave(P, dim=-1)
                g_mass = g_patch

                key_jac_bias: Optional[torch.Tensor] = None
                if attn.enable_jacobian:
                    jac_betas = attn.get_jacobian_betas().view(1, attn.n_kv_heads, 1)
                    key_jac_bias = jac_betas * torch.log(g_mass.clamp(min=0.0) + attn.jacobian_eps)

                h_pos = r_grid.repeat(pf)
                w_pos = c_grid.repeat(pf)
                tok_pos = torch.arange(0, T_pre, device=device)
                q_full, k_full, v_in, v_trig = attn._assemble_dekker_qk_and_rotate_v(
                    q_raw, k_raw, v_raw, clock_kv, h_pos, w_pos, token_positions=tok_pos, key_jacobian_bias=key_jac_bias
                )

                k_cache = torch.empty((B, attn.n_kv_heads, max_T, attn.d_head), device=device, dtype=k_full.dtype)
                v_cache = torch.empty((B, attn.n_kv_heads, max_T, attn.d_head), device=device, dtype=v_in.dtype)
                k_cache[:, :, :T_pre] = k_full
                v_cache[:, :, :T_pre] = v_in

                use_split_ruler = (attn.ruler_window_tuple is not None) and attn.has_ruler_group
                n_rul = len(attn.ruler_window_tuple) if (use_split_ruler and attn.ruler_window_tuple is not None) else 0
                n_mem_kv = attn.n_kv_heads - n_rul
                G = attn.gqa_groups

                ev_tok_cache: Optional[torch.Tensor] = None
                if evict_gate_threshold is not None and n_mem_kv > 0:
                    ev_tok_cache = torch.zeros((B, n_mem_kv, max_T), device=device, dtype=torch.bool)
                    if pf > 1:
                        ev_tok_cache[:, :, P:T_pre] = g_mass[:, :n_mem_kv, P:T_pre] <= float(evict_gate_threshold)

                if not use_split_ruler and evict_gate_threshold is None:
                    attn_out = _gqa_sdpa(q_full, k_full, v_in, is_causal=True)
                else:
                    tok_fid = torch.arange(pf, device=device).repeat_interleave(P)
                    idx_t = torch.arange(T_pre, device=device)
                    base_causal = idx_t.unsqueeze(1) >= idx_t.unsqueeze(0)
                    out_parts = []
                    if n_mem_kv > 0:
                        q_mem, k_mem, v_mem = q_full[:, : n_mem_kv * G], k_full[:, :n_mem_kv], v_in[:, :n_mem_kv]
                        if evict_gate_threshold is None:
                            out_parts.append(_gqa_sdpa(q_mem, k_mem, v_mem, is_causal=True))
                        else:
                            assert ev_tok_cache is not None
                            strictly_past = (tok_fid.unsqueeze(1) - tok_fid.unsqueeze(0)) > int(evict_protect_recent_frames)
                            ev_q = ev_tok_cache[:, :, :T_pre].repeat_interleave(G, dim=1).unsqueeze(2)
                            allowed_mem = base_causal.view(1, 1, T_pre, T_pre) & (~(ev_q & strictly_past.view(1, 1, T_pre, T_pre)))
                            out_parts.append(_gqa_sdpa(q_mem, k_mem, v_mem, is_causal=False, attn_mask=allowed_mem))
                    if use_split_ruler and attn.ruler_window_tuple is not None:
                        f_diff = tok_fid.unsqueeze(1) - tok_fid.unsqueeze(0)
                        for r_off, w_frames in enumerate(attn.ruler_window_tuple):
                            kv_i = n_mem_kv + r_off
                            rul_mask = base_causal & (f_diff < w_frames)
                            out_parts.append(
                                _gqa_sdpa(
                                    q_full[:, kv_i * G : (kv_i + 1) * G],
                                    k_full[:, kv_i : kv_i + 1],
                                    v_in[:, kv_i : kv_i + 1],
                                    is_causal=False,
                                    attn_mask=rul_mask,
                                )
                            )
                    attn_out = torch.cat(out_parts, dim=1) if len(out_parts) > 1 else out_parts[0]

                attn_out = attn._unrotate_attn_out(attn_out, v_trig)
                h_att = attn.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T_pre, attn.n_heads * attn.d_head))
                caches.append(
                    {
                        "kind": "helical",
                        "k": k_cache,
                        "v": v_cache,
                        "ema": last_ema.clone(),         # (B, Hk, P, Dg) fp32
                        "clock": cur_clock.clone(),      # (B, Hk) fp32 = C_{pf}
                        "ev_tok": ev_tok_cache,          # optional (B, n_mem_kv, max_T) bool
                        "n_mem_kv": n_mem_kv,
                        "nu_buf": torch.empty((B, attn.n_kv_heads, P), device=device, dtype=torch.float32),
                        "u_buf": torch.empty((B, attn.n_kv_heads, P, attn.d_gate), device=device, dtype=torch.float32),
                        "gammas": attn.get_gammas().view(1, attn.n_kv_heads, 1, 1),
                        "tau": attn.get_deadzones().view(1, attn.n_kv_heads),
                        "kappa": F.softplus(attn.alpha.float()).view(1, attn.n_kv_heads),
                        "floors": attn.get_floors().view(1, attn.n_kv_heads),
                        "jac_betas": attn.get_jacobian_betas().view(1, attn.n_kv_heads, 1) if attn.enable_jacobian else None,
                    }
                )
            x = x + h_att
            x = x + blk.mlp(blk.norm2(x))

        ep_gens: Optional[List[torch.Generator]] = None
        if episode_seeds is not None:
            if len(episode_seeds) != B:
                raise ValueError(f"len(episode_seeds)={len(episode_seeds)} != batch size B={B}")
            ep_gens = [torch.Generator(device=device).manual_seed(int(s)) for s in episode_seeds]

        def _sample_rows(p_mat: torch.Tensor) -> torch.Tensor:
            if ep_gens is not None:
                return torch.cat(
                    [torch.multinomial(p_mat[bi : bi + 1], num_samples=1, generator=ep_gens[bi]) for bi in range(B)],
                    dim=0,
                ).squeeze(-1)
            return torch.multinomial(p_mat, num_samples=1, generator=generator).squeeze(-1)

        def _pick_next(step_logits: torch.Tensor) -> torch.Tensor:
            if temperature <= 0.0:
                return step_logits.argmax(dim=-1)
            probs = F.softmax(step_logits.float() / float(temperature), dim=-1)
            if top_p < 1.0:
                sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum_p = torch.cumsum(sorted_p, dim=-1)
                remove = (cum_p - sorted_p) > float(top_p)
                sorted_p = sorted_p.masked_fill(remove, 0.0)
                sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                sampled_rel = _sample_rows(sorted_p)
                return sorted_idx.gather(-1, sampled_rel.unsqueeze(-1)).squeeze(-1)
            return _sample_rows(probs)

        # Predict the very first generated token (f = pf, p = 0) from last prompt position
        last_logits = self.lm_head(self.final_norm(x[:, -1:, :]))[:, 0, :]  # (B, V)
        next_tok = _pick_next(last_logits)  # (B,)

        gen_out = torch.empty((B, gf * P), device=device, dtype=torch.long)
        logits_out: Optional[torch.Tensor] = (
            torch.empty((B, gf * P, self.vocab_size), device=device, dtype=last_logits.dtype) if return_logits else None
        )

        # 2) Exact `O(T)` token-by-token autoregressive decode over `gf` frames (`gf * P` steps)
        for f in range(pf, total_f):
            for p in range(P):
                gen_idx = (f - pf) * P + p
                gen_out[:, gen_idx] = next_tok
                if logits_out is not None:
                    logits_out[:, gen_idx, :] = last_logits

                # If this was the very final generated token, no need to run a step for it!
                if gen_idx == gf * P - 1:
                    break

                pos = f * P + p
                h_c = r_grid[p : p + 1]
                w_c = c_grid[p : p + 1]
                pos_t = torch.tensor([pos], device=device, dtype=torch.long)
                xt = self.tok_emb(next_tok).unsqueeze(1)  # (B, 1, D)

                for li, blk in enumerate(self.blocks):
                    h_in = blk.norm1(xt)
                    attn = blk.attn
                    st = caches[li]
                    k_cache = st["k"]  # type: ignore[assignment]
                    v_cache = st["v"]  # type: ignore[assignment]

                    if st["kind"] == "baseline":
                        assert isinstance(attn, BaselineMRoPEGQA)
                        q_f, k_f, v_f = torch.split(attn.qkv(h_in), [attn.q_dim, attn.kv_dim, attn.kv_dim], dim=-1)
                        q = attn.q_norm(q_f.reshape(B, 1, attn.n_heads, attn.d_head).transpose(1, 2))
                        k = attn.k_norm(k_f.reshape(B, 1, attn.n_kv_heads, attn.d_head).transpose(1, 2))
                        v = v_f.reshape(B, 1, attn.n_kv_heads, attn.d_head).transpose(1, 2)

                        angles = torch.empty((1, 1, 1, attn.d_head // 2), device=device, dtype=torch.float32)
                        angles[0, 0, 0, attn.t_pair_idx] = float(f) * attn.inv_freq_t
                        angles[0, 0, 0, attn.h_pair_idx] = h_c[0] * attn.inv_freq_h
                        angles[0, 0, 0, attn.w_pair_idx] = w_c[0] * attn.inv_freq_w
                        cos, sin = torch.cos(angles), torch.sin(angles)
                        q = _apply_rotary_interleaved(q, cos, sin)
                        k = _apply_rotary_interleaved(k, cos, sin)

                        k_cache[:, :, pos : pos + 1] = k  # type: ignore[index]
                        v_cache[:, :, pos : pos + 1] = v  # type: ignore[index]

                        def _slice_sink_or_all(k_t: torch.Tensor, v_t: torch.Tensor, n_kv_slice: int) -> Tuple[torch.Tensor, torch.Tensor]:
                            if sink_window_frames is None:
                                return k_t[:, :n_kv_slice, : pos + 1], v_t[:, :n_kv_slice, : pos + 1]
                            n_sink, n_rec = int(sink_window_frames[0]), int(sink_window_frames[1])
                            sink_end = min(pos + 1, n_sink * P)
                            rec_start = max(0, (f - n_rec + 1) * P)
                            if rec_start <= sink_end:
                                return k_t[:, :n_kv_slice, : pos + 1], v_t[:, :n_kv_slice, : pos + 1]
                            k_cat = torch.cat([k_t[:, :n_kv_slice, :sink_end], k_t[:, :n_kv_slice, rec_start : pos + 1]], dim=2)
                            v_cat = torch.cat([v_t[:, :n_kv_slice, :sink_end], v_t[:, :n_kv_slice, rec_start : pos + 1]], dim=2)
                            return k_cat, v_cat

                        if attn.ruler_window_tuple is not None:
                            n_rul = len(attn.ruler_window_tuple)
                            n_mem_kv = attn.n_kv_heads - n_rul
                            G = attn.gqa_groups
                            out_parts = []
                            if n_mem_kv > 0:
                                km_s, vm_s = _slice_sink_or_all(k_cache, v_cache, n_mem_kv)  # type: ignore[arg-type]
                                out_parts.append(_gqa_sdpa(q[:, : n_mem_kv * G], km_s, vm_s, is_causal=False))
                            for r_off, w_frames in enumerate(attn.ruler_window_tuple):
                                kv_i = n_mem_kv + r_off
                                w_start = max(0, (f - w_frames + 1) * P)
                                out_parts.append(
                                    _gqa_sdpa(
                                        q[:, kv_i * G : (kv_i + 1) * G],
                                        k_cache[:, kv_i : kv_i + 1, w_start : pos + 1],  # type: ignore[index]
                                        v_cache[:, kv_i : kv_i + 1, w_start : pos + 1],  # type: ignore[index]
                                        is_causal=False,
                                    )
                                )
                            attn_out = torch.cat(out_parts, dim=1) if len(out_parts) > 1 else out_parts[0]
                        else:
                            ka_s, va_s = _slice_sink_or_all(k_cache, v_cache, attn.n_kv_heads)  # type: ignore[arg-type]
                            attn_out = _gqa_sdpa(q, ka_s, va_s, is_causal=False)
                        h_att = attn.o_proj(attn_out.transpose(1, 2).contiguous().view(B, 1, attn.q_dim))
                    else:
                        assert isinstance(attn, HelicalMRoPEGQA)
                        q_raw, k_raw, v_raw, u_tok = attn._project_qkvu(h_in)
                        ema_st: torch.Tensor = st["ema"]  # type: ignore[assignment]
                        clk_st: torch.Tensor = st["clock"]  # type: ignore[assignment]
                        tau_1d: torch.Tensor = st["tau"]  # type: ignore[assignment]
                        kap_1d: torch.Tensor = st["kappa"]  # type: ignore[assignment]
                        flr_1d: torch.Tensor = st["floors"]  # type: ignore[assignment]
                        nu_buf: torch.Tensor = st["nu_buf"]  # type: ignore[assignment]
                        u_buf: torch.Tensor = st["u_buf"]  # type: ignore[assignment]

                        u_p = F.normalize(u_tok.reshape(B, attn.n_kv_heads, attn.d_gate).float(), p=2.0, dim=-1, eps=1e-8)
                        s_prev_p = ema_st[:, :, p, :]
                        s_norm_p = torch.sqrt(s_prev_p.pow(2).sum(dim=-1) + 1e-6)
                        cos_p = (u_p * s_prev_p).sum(dim=-1) / s_norm_p
                        nu_p = (1.0 - cos_p).clamp(min=0.0, max=2.0)  # (B, Hk)
                        g_p = flr_1d + (1.0 - flr_1d) * torch.tanh(kap_1d * F.relu(nu_p - tau_1d))  # (B, Hk)
                        nu_buf[:, :, p] = nu_p
                        u_buf[:, :, p, :] = u_p

                        key_jac_bias_1: Optional[torch.Tensor] = None
                        jac_betas_1 = st["jac_betas"]
                        if jac_betas_1 is not None:
                            key_jac_bias_1 = jac_betas_1 * torch.log(g_p.unsqueeze(-1).clamp(min=0.0) + attn.jacobian_eps)  # type: ignore[operator]

                        q_full, k_full, v_in, v_trig = attn._assemble_dekker_qk_and_rotate_v(
                            q_raw,
                            k_raw,
                            v_raw,
                            clk_st.unsqueeze(-1),
                            h_c,
                            w_c,
                            token_positions=pos_t,
                            key_jacobian_bias=key_jac_bias_1,
                        )
                        k_cache[:, :, pos : pos + 1] = k_full  # type: ignore[index]
                        v_cache[:, :, pos : pos + 1] = v_in  # type: ignore[index]

                        n_mem_kv = int(st["n_mem_kv"])  # type: ignore[arg-type]
                        ev_tok_cache_1 = st["ev_tok"]
                        if ev_tok_cache_1 is not None and f >= 1:
                            ev_tok_cache_1[:, :, pos] = g_p[:, :n_mem_kv] <= float(evict_gate_threshold)  # type: ignore[index,arg-type]

                        G = attn.gqa_groups
                        use_split_ruler = (attn.ruler_window_tuple is not None) and attn.has_ruler_group
                        if not use_split_ruler and ev_tok_cache_1 is None:
                            attn_out = _gqa_sdpa(
                                q_full,
                                k_cache[:, :, : pos + 1],  # type: ignore[index]
                                v_cache[:, :, : pos + 1],  # type: ignore[index]
                                is_causal=False,
                            )
                        else:
                            out_parts = []
                            if n_mem_kv > 0:
                                q_m = q_full[:, : n_mem_kv * G]
                                k_m = k_cache[:, :n_mem_kv, : pos + 1]  # type: ignore[index]
                                v_m = v_cache[:, :n_mem_kv, : pos + 1]  # type: ignore[index]
                                if ev_tok_cache_1 is None:
                                    out_parts.append(_gqa_sdpa(q_m, k_m, v_m, is_causal=False))
                                else:
                                    past_cut = max(0, (f - int(evict_protect_recent_frames)) * P)
                                    if past_cut > P:
                                        masked_out = torch.zeros((B, n_mem_kv, pos + 1), device=device, dtype=torch.bool)
                                        masked_out[:, :, P:past_cut] = ev_tok_cache_1[:, :, P:past_cut]  # type: ignore[index]
                                        allowed_m = (~masked_out).repeat_interleave(G, dim=1).unsqueeze(2)
                                        out_parts.append(_gqa_sdpa(q_m, k_m, v_m, is_causal=False, attn_mask=allowed_m))
                                    else:
                                        out_parts.append(_gqa_sdpa(q_m, k_m, v_m, is_causal=False))
                            if use_split_ruler and attn.ruler_window_tuple is not None:
                                for r_off, w_frames in enumerate(attn.ruler_window_tuple):
                                    kv_i = n_mem_kv + r_off
                                    w_start = max(0, (f - w_frames + 1) * P)
                                    out_parts.append(
                                        _gqa_sdpa(
                                            q_full[:, kv_i * G : (kv_i + 1) * G],
                                            k_cache[:, kv_i : kv_i + 1, w_start : pos + 1],  # type: ignore[index]
                                            v_cache[:, kv_i : kv_i + 1, w_start : pos + 1],  # type: ignore[index]
                                            is_causal=False,
                                        )
                                    )
                            attn_out = torch.cat(out_parts, dim=1) if len(out_parts) > 1 else out_parts[0]

                        attn_out = attn._unrotate_attn_out(attn_out, v_trig)
                        h_att = attn.o_proj(attn_out.transpose(1, 2).contiguous().view(B, 1, attn.n_heads * attn.d_head))

                        # End-of-frame exact EMA & frame-clock advance C_f -> C_{f+1}
                        if p == P - 1:
                            ex_f = F.relu(nu_buf - tau_1d.unsqueeze(-1))  # (B, Hk, P)
                            if attn.slot_pool_mode == "mean":
                                eff_f = ex_f.mean(dim=-1)
                            elif attn.slot_pool_mode == "lse":
                                eff_f = (F.softmax(attn.slot_lse_beta * ex_f, dim=-1) * ex_f).sum(dim=-1)
                            elif attn.slot_pool_mode == "multiscale_bg":
                                z_f = attn.slot_lse_beta * ex_f
                                m_f = z_f.max(dim=-1, keepdim=True).values
                                w_f = torch.exp(z_f - m_f) - torch.exp(-m_f)
                                eff_f = (w_f * ex_f).sum(dim=-1) / (w_f.sum(dim=-1) + 1e-6)
                            else:
                                eps_rms = 1e-4
                                nu_f = torch.sqrt(nu_buf.pow(2).mean(dim=-1) + eps_rms * eps_rms) - eps_rms
                                eff_f = F.relu(nu_f - tau_1d)
                            g_frame_f = flr_1d + (1.0 - flr_1d) * torch.tanh(kap_1d * eff_f)
                            if attn.wallclock_t_coord:
                                clk_st.add_(1.0)
                            else:
                                clk_st.add_(g_frame_f)
                            gam: torch.Tensor = st["gammas"]  # type: ignore[assignment]
                            ema_st.mul_(gam).add_(u_buf * (1.0 - gam))

                    xt = xt + h_att
                    xt = xt + blk.mlp(blk.norm2(xt))

                last_logits = self.lm_head(self.final_norm(xt))[:, 0, :]
                next_tok = _pick_next(last_logits)

        return gen_out.view(B, gf, P), logits_out

    @staticmethod
    def _alloc_dekker_kv(
        B: int,
        Hk: int,
        cap: int,
        D: int,
        device: torch.device,
        dtype: torch.dtype,
        sentinel_idx: int = -3,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Allocate `(k_buf, v_buf)` pre-filled with finite Dekker `-2048.0` sentinel on every slot."""
        k_buf = torch.zeros((B, Hk, cap, D), device=device, dtype=dtype)
        k_buf[..., sentinel_idx] = -2048.0
        v_buf = torch.zeros((B, Hk, cap, D), device=device, dtype=dtype)
        return k_buf, v_buf

    @classmethod
    def _ensure_kv_cap(
        cls,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        need: int,
        dekker_sentinel: bool = False,
        sentinel_idx: int = -3,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cur_cap = int(k_buf.shape[2])
        if need <= cur_cap:
            return k_buf, v_buf
        new_cap = max(need, int(cur_cap * 1.5) + 64)
        B, Hk, _, D = k_buf.shape
        if dekker_sentinel:
            nk, nv = cls._alloc_dekker_kv(B, Hk, new_cap, D, k_buf.device, k_buf.dtype, sentinel_idx=sentinel_idx)
        else:
            nk = torch.empty((B, Hk, new_cap, D), device=k_buf.device, dtype=k_buf.dtype)
            nv = torch.empty((B, Hk, new_cap, D), device=v_buf.device, dtype=v_buf.dtype)
        nk[:, :, :cur_cap] = k_buf
        nv[:, :, :cur_cap] = v_buf
        return nk, nv

    @classmethod
    def _compact_mem_group(
        cls,
        mg: Dict[str, Any],
        n_new_frames: int,
        P: int,
        w_prot: int,
        do_evict: bool,
        tighten_hint: bool = False,
    ) -> None:
        """Branchless, ZERO-`.item()`-sync GPU scatter compaction into contiguous archive + Dekker sentinel.

        Every kept token scatters to its unique slot `L_arch_t[b] + rel_dst[b, j]`; every dropped token
        scatters harmlessly into the dedicated trash slot `cap - 1`. When `tighten_hint=False` (live
        decode), updates `L_max_hint` conservatively on CPU with ZERO GPU->CPU synchronization!
        """
        total_uncomp = int(mg["n_rec"]) + int(n_new_frames)
        n_compact = max(0, total_uncomp - int(w_prot))
        if n_compact == 0:
            mg["n_rec"] = total_uncomp
            return

        n_stay = total_uncomp - n_compact  # == w_prot
        old_L_max = int(mg["L_max"])
        L_arch_t: torch.Tensor = mg["L_arch_t"]  # (B,) long on GPU
        keep_q: List[torch.Tensor] = mg["keep_q"]

        if not do_evict:
            add_tok = n_compact * P
            L_arch_t.add_(add_tok)
            mg["L_max"] = old_L_max + add_tok
            mg["n_rec"] = n_stay
            mg["keep_q"] = keep_q[n_compact:]
            return

        k_buf: torch.Tensor = mg["k"]
        v_buf: torch.Tensor = mg["v"]
        B, _, cap, D = k_buf.shape
        n_tok = n_compact * P
        keep_cat = torch.cat(keep_q[:n_compact], dim=1)  # (B, n_tok) bool on GPU

        # Conservative upper bound on new max archive length (zero sync!)
        sent_idx = int(mg.get("sentinel_idx", -3))
        upper_L_max = old_L_max + n_tok
        need_cap = upper_L_max + (int(w_prot) + 1) * P + 1  # +1 dedicated trash slot at index cap - 1
        if need_cap > cap:
            k_buf, v_buf = cls._ensure_kv_cap(k_buf, v_buf, need_cap, dekker_sentinel=True, sentinel_idx=sent_idx)
            mg["k"] = k_buf
            mg["v"] = v_buf
            cap = int(k_buf.shape[2])

        # Copy out source tokens & protected tail before resetting vacated region to Dekker sentinel
        src_k = k_buf[:, 0, old_L_max : old_L_max + n_tok, :].clone()  # (B, n_tok, D)
        src_v = v_buf[:, 0, old_L_max : old_L_max + n_tok, :].clone()
        stay_k = (
            k_buf[:, :, old_L_max + n_tok : old_L_max + total_uncomp * P].clone()
            if n_stay > 0
            else None
        )
        stay_v = (
            v_buf[:, :, old_L_max + n_tok : old_L_max + total_uncomp * P].clone()
            if n_stay > 0
            else None
        )

        # Reset vacated range back to Dekker -2048.0 sentinel so all gaps [L_arch[b] : new_L_max] are masked free!
        vac_end = old_L_max + total_uncomp * P
        k_buf[:, :, old_L_max:vac_end, :] = 0.0
        k_buf[:, :, old_L_max:vac_end, sent_idx] = -2048.0
        v_buf[:, :, old_L_max:vac_end, :] = 0.0

        # Branchless vectorized scatter across ALL (B, n_tok) with ZERO .item() syncs!
        rel_dst = keep_cat.long().cumsum(dim=1) - 1  # (B, n_tok)
        n_kept = keep_cat.long().sum(dim=1)  # (B,)
        trash_slot = torch.full((1, 1), cap - 1, device=k_buf.device, dtype=torch.long)
        dst_slot = torch.where(keep_cat, L_arch_t.unsqueeze(1) + rel_dst.clamp(min=0), trash_slot)  # (B, n_tok)
        idx_exp = dst_slot.unsqueeze(-1).expand(B, n_tok, D)
        k_buf[:, 0].scatter_(1, idx_exp, src_k)
        v_buf[:, 0].scatter_(1, idx_exp, src_v)
        L_arch_t.add_(n_kept)

        if tighten_hint:
            new_L_max = int(L_arch_t.max().item())
        else:
            new_L_max = upper_L_max

        if n_stay > 0:
            assert stay_k is not None and stay_v is not None
            k_buf[:, :, new_L_max : new_L_max + n_stay * P] = stay_k
            v_buf[:, :, new_L_max : new_L_max + n_stay * P] = stay_v

        mg["L_max"] = new_L_max
        mg["n_rec"] = n_stay
        mg["keep_q"] = keep_q[n_compact:]

    @staticmethod
    def kv_cache_stats(cache: Dict[str, Any]) -> Dict[str, Any]:
        """Measure exact allocated KV buffer bytes, live logical KV tokens, and compression vs dense."""
        B = int(cache["B"])
        P = int(cache["P"])
        n_frames_seen = int(cache["n_frames_seen"])
        d_head = int(cache["d_head"])
        n_kv_heads = int(cache["n_kv_heads"])
        elem_bytes = int(cache["elem_bytes"])
        layers: List[Dict[str, Any]] = cache["layers"]
        n_layers = len(layers)

        alloc_bytes = 0
        live_tok_per_group: List[float] = [0.0 for _ in range(n_kv_heads)]
        for st in layers:
            if st["kind"] in ("baseline", "cope") or (st["kind"] == "fox" and "mem_groups" not in st):
                if st["mem_k"] is not None:
                    alloc_bytes += int(st["mem_k"].numel() + st["mem_v"].numel()) * elem_bytes
                    n_mem = int(st["n_mem_kv"])
                    live_m = float(st["mem_live_tok"])
                    for hk in range(n_mem):
                        live_tok_per_group[hk] += live_m
                if st["kind"] == "cope" and st.get("k_bar") is not None:
                    alloc_bytes += int(st["k_bar"].numel()) * 4
                n_mem = int(st["n_mem_kv"])
                for r_off, rs in enumerate(st["rulers"]):
                    alloc_bytes += int(rs["k"].numel() + rs["v"].numel()) * elem_bytes
                    live_tok_per_group[n_mem + r_off] += float(rs["live_tok"])
            else:
                n_mem = int(st["n_mem_kv"])
                for hk, mg in enumerate(st["mem_groups"]):
                    alloc_bytes += int(mg["k"].numel() + mg["v"].numel()) * elem_bytes
                    # Live tokens = mean_b(L_arch_t[b]) + n_rec * P (plus any partial current-frame tokens)
                    live_tok_per_group[hk] += (
                        float(mg["L_arch_t"].float().mean().item()) + float(mg["n_rec"]) * P + float(mg.get("cur_p", 0))
                    )
                for r_off, rs in enumerate(st["rulers"]):
                    alloc_bytes += int(rs["k"].numel() + rs["v"].numel()) * elem_bytes
                    live_tok_per_group[n_mem + r_off] += float(rs["live_tok"])

        live_tok_per_group = [v / max(1, n_layers) for v in live_tok_per_group]
        dense_tok = max(1, n_frames_seen * P)
        dense_bytes = 2 * n_layers * B * n_kv_heads * dense_tok * d_head * elem_bytes
        mean_live_tok = sum(live_tok_per_group) / max(1, n_kv_heads)
        return {
            "allocated_kv_bytes": alloc_bytes,
            "allocated_kv_mb": alloc_bytes / (1024.0 * 1024.0),
            "dense_kv_bytes": dense_bytes,
            "dense_kv_mb": dense_bytes / (1024.0 * 1024.0),
            "vram_compression_ratio": float(dense_bytes) / max(1, alloc_bytes),
            "live_kv_tokens_per_group": live_tok_per_group,
            "mean_live_kv_tokens": mean_live_tok,
            "dense_tokens": dense_tok,
            "kv_retention_frac": mean_live_tok / float(dense_tok),
        }

    @torch.no_grad()
    def prefill_compacted_cache(
        self,
        prompt_tokens: torch.Tensor,
        prompt_frames: int,
        grid_hw: Optional[Tuple[int, int]] = None,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        evict_protect_recent_frames: int = 0,
        prefill_chunk_frames: int = 32,
        gen_frames_hint: int = 8,
        action_cond: Optional[torch.Tensor] = None,
        patch_change_evict: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Chunked streaming prefill producing true physically compacted KV buffers (`O(1)` rulers,
        in-place compacted Helical/Jacobian memory groups, and `O(S+R)` `Sink+W` baseline buffers).

        Never allocates full dense `(B, H_kv, pf*P, d_head)` KV tensors when evicting or windowing!
        Returns `(last_logits: (B, vocab_size), cache_dict)`.
        """
        ghw = grid_hw or self.grid_hw
        H_p, W_p = ghw
        P = H_p * W_p
        B = int(prompt_tokens.shape[0])
        device = prompt_tokens.device
        pf = int(prompt_frames)
        assert prompt_tokens.shape[1] == pf * P, f"Expected prompt len {pf * P}, got {prompt_tokens.shape[1]}"
        chunk_f = max(1, int(prefill_chunk_frames))
        w_prot = int(evict_protect_recent_frames)
        do_evict = evict_gate_threshold is not None
        r_grid = torch.arange(H_p, device=device, dtype=torch.float32).repeat_interleave(W_p)
        c_grid = torch.arange(W_p, device=device, dtype=torch.float32).repeat(H_p)

        sample_emb = self.tok_emb(prompt_tokens[:, :1])
        kv_dtype = sample_emb.dtype
        elem_bytes = sample_emb.element_size()

        first_attn = self.blocks[0].attn
        d_head = int(first_attn.d_head)
        n_kv_heads = int(first_attn.n_kv_heads)

        layers_state: List[Dict[str, Any]] = []
        for blk in self.blocks:
            attn = blk.attn
            if isinstance(attn, BaselineMRoPEGQA):
                rul_tuple = attn.ruler_window_tuple or ()
                n_rul = len(rul_tuple)
                n_mem_kv = attn.n_kv_heads - n_rul
                mem_k: Optional[torch.Tensor] = None
                mem_v: Optional[torch.Tensor] = None
                if n_mem_kv > 0:
                    if sink_window_frames is not None:
                        S_f, R_f = int(sink_window_frames[0]), int(sink_window_frames[1])
                        mem_cap = (S_f + R_f) * P
                    else:
                        mem_cap = (pf + max(1, int(gen_frames_hint))) * P
                    mem_k = torch.empty((B, n_mem_kv, mem_cap, attn.d_head), device=device, dtype=kv_dtype)
                    mem_v = torch.empty((B, n_mem_kv, mem_cap, attn.d_head), device=device, dtype=kv_dtype)
                rulers = []
                for w_f in rul_tuple:
                    rulers.append(
                        {
                            "w_frames": int(w_f),
                            "k": torch.empty((B, 1, int(w_f) * P, attn.d_head), device=device, dtype=kv_dtype),
                            "v": torch.empty((B, 1, int(w_f) * P, attn.d_head), device=device, dtype=kv_dtype),
                            "n_prev_frames": 0,
                            "live_tok": 0,
                        }
                    )
                layers_state.append(
                    {
                        "kind": "baseline",
                        "n_mem_kv": n_mem_kv,
                        "mem_k": mem_k,
                        "mem_v": mem_v,
                        "mem_live_tok": 0,
                        "sink_window": (int(sink_window_frames[0]), int(sink_window_frames[1]))
                        if sink_window_frames is not None
                        else None,
                        "n_sink_held": 0,
                        "n_rec_held": 0,
                        "rulers": rulers,
                    }
                )
            elif isinstance(attn, FoX2TierGQA):
                rul_tuple = attn.ruler_window_tuple
                n_mem_kv = attn.n_mem_kv
                rulers = [
                    {
                        "w_frames": int(w_f),
                        "k": torch.empty((B, 1, int(w_f) * P, attn.d_head), device=device, dtype=kv_dtype),
                        "v": torch.empty((B, 1, int(w_f) * P, attn.d_head), device=device, dtype=kv_dtype),
                        "n_prev_frames": 0,
                        "live_tok": 0,
                    }
                    for w_f in rul_tuple
                ]
                if do_evict:
                    init_mem_cap = (
                        max((w_prot + chunk_f + 4) * P, int(math.ceil((pf + gen_frames_hint) * P * 0.25)) + (w_prot + 2) * P)
                        + 1
                    )
                    mem_groups = []
                    for _ in range(n_mem_kv):
                        k_init, v_init = self._alloc_dekker_kv(B, 1, init_mem_cap, attn.d_head, device, kv_dtype)
                        mem_groups.append(
                            {
                                "k": k_init,
                                "v": v_init,
                                "L_arch_t": torch.zeros((B,), device=device, dtype=torch.long),
                                "L_max": 0,
                                "n_rec": 0,
                                "cur_p": 0,
                                "keep_q": [],
                            }
                        )
                    layers_state.append(
                        {
                            "kind": "fox",
                            "n_mem_kv": n_mem_kv,
                            "mem_groups": mem_groups,
                            "keep_cur": torch.empty((B, n_mem_kv, P), device=device, dtype=torch.bool),
                            "f_cum": torch.zeros((B, n_mem_kv), device=device, dtype=torch.float32),
                            "rulers": rulers,
                        }
                    )
                else:
                    if sink_window_frames is not None:
                        S_f, R_f = int(sink_window_frames[0]), int(sink_window_frames[1])
                        mem_cap = (S_f + R_f) * P
                    else:
                        mem_cap = (pf + max(1, int(gen_frames_hint))) * P
                    layers_state.append(
                        {
                            "kind": "fox",
                            "n_mem_kv": n_mem_kv,
                            "mem_k": torch.empty((B, n_mem_kv, mem_cap, attn.d_head), device=device, dtype=kv_dtype),
                            "mem_v": torch.empty((B, n_mem_kv, mem_cap, attn.d_head), device=device, dtype=kv_dtype),
                            "mem_live_tok": 0,
                            "sink_window": (int(sink_window_frames[0]), int(sink_window_frames[1]))
                            if sink_window_frames is not None
                            else None,
                            "n_sink_held": 0,
                            "n_rec_held": 0,
                            "f_cum": torch.zeros((B, n_mem_kv), device=device, dtype=torch.float32),
                            "rulers": rulers,
                        }
                    )
            elif isinstance(attn, CoPEFrame2TierGQA):
                rul_tuple = attn.ruler_window_tuple
                n_mem_kv = attn.n_mem_kv
                f_cap = pf + max(1, int(gen_frames_hint)) + 2
                mem_cap = f_cap * P
                rulers = [
                    {
                        "w_frames": int(w_f),
                        "k": torch.empty((B, 1, int(w_f) * P, attn.d_head), device=device, dtype=kv_dtype),
                        "v": torch.empty((B, 1, int(w_f) * P, attn.d_head), device=device, dtype=kv_dtype),
                        "n_prev_frames": 0,
                        "live_tok": 0,
                    }
                    for w_f in rul_tuple
                ]
                layers_state.append(
                    {
                        "kind": "cope",
                        "n_mem_kv": n_mem_kv,
                        "mem_k": torch.empty((B, n_mem_kv, mem_cap, attn.d_head), device=device, dtype=kv_dtype),
                        "mem_v": torch.empty((B, n_mem_kv, mem_cap, attn.d_head), device=device, dtype=kv_dtype),
                        "k_bar": torch.zeros((B, n_mem_kv, f_cap, attn.d_cope), device=device, dtype=torch.float32),
                        "k_cur_sum": torch.zeros((B, n_mem_kv, attn.d_cope), device=device, dtype=torch.float32),
                        "mem_live_tok": 0,
                        "sink_window": (int(sink_window_frames[0]), int(sink_window_frames[1]))
                        if sink_window_frames is not None
                        else None,
                        "rulers": rulers,
                    }
                )
            else:
                assert isinstance(attn, HelicalMRoPEGQA)
                assert attn.ar_raster_causal and attn.coarse_grid == ghw and attn.multiscale_jacobian_group is None, (
                    "prefill_compacted_cache requires ar_raster_causal=True, coarse_grid==grid_hw, multiscale_jacobian_group=None"
                )
                use_split_ruler = (attn.ruler_window_tuple is not None) and attn.has_ruler_group
                rul_tuple = attn.ruler_window_tuple if (use_split_ruler and attn.ruler_window_tuple is not None) else ()
                n_rul = len(rul_tuple)
                n_mem_kv = attn.n_kv_heads - n_rul
                # Initial tight capacity (+1 trash slot for branchless scatter; grows dynamically if needed)
                init_mem_cap = (
                    max((w_prot + chunk_f + 4) * P, int(math.ceil((pf + gen_frames_hint) * P * 0.25)) + (w_prot + 2) * P)
                    if do_evict
                    else (pf + max(1, int(gen_frames_hint))) * P
                ) + 1
                mem_groups = []
                sent_idx = int(attn.dekker_sentinel_idx)
                for _ in range(n_mem_kv):
                    k_init, v_init = self._alloc_dekker_kv(
                        B, 1, init_mem_cap, attn.d_head, device, kv_dtype, sentinel_idx=sent_idx
                    )
                    mem_groups.append(
                        {
                            "k": k_init,
                            "v": v_init,
                            "sentinel_idx": sent_idx,
                            "L_arch_t": torch.zeros((B,), device=device, dtype=torch.long),
                            "L_max": 0,
                            "n_rec": 0,
                            "cur_p": 0,
                            "keep_q": [],
                        }
                    )
                rulers = []
                for w_f in rul_tuple:
                    rulers.append(
                        {
                            "w_frames": int(w_f),
                            "k": torch.empty((B, 1, int(w_f) * P, attn.d_head), device=device, dtype=kv_dtype),
                            "v": torch.empty((B, 1, int(w_f) * P, attn.d_head), device=device, dtype=kv_dtype),
                            "n_prev_frames": 0,
                            "live_tok": 0,
                        }
                    )
                layers_state.append(
                    {
                        "kind": "helical",
                        "n_mem_kv": n_mem_kv,
                        "mem_groups": mem_groups,
                        "rulers": rulers,
                        "ema": torch.zeros((B, attn.n_kv_heads, P, attn.d_gate), device=device, dtype=torch.float32),
                        "clock": torch.zeros((B, attn.n_kv_heads), device=device, dtype=torch.float32),
                        "nu_buf": torch.empty((B, attn.n_kv_heads, P), device=device, dtype=torch.float32),
                        "u_buf": torch.empty((B, attn.n_kv_heads, P, attn.d_gate), device=device, dtype=torch.float32),
                        "keep_cur": torch.empty((B, n_mem_kv, P), device=device, dtype=torch.bool) if n_mem_kv > 0 else None,
                        "gammas": attn.get_gammas().view(1, attn.n_kv_heads, 1, 1),
                        "tau": attn.get_deadzones().view(1, attn.n_kv_heads),
                        "kappa": F.softplus(attn.alpha.float()).view(1, attn.n_kv_heads),
                        "floors": attn.get_floors().view(1, attn.n_kv_heads),
                        "jac_betas": attn.get_jacobian_betas().view(1, attn.n_kv_heads, 1) if attn.enable_jacobian else None,
                    }
                )

        # Precompute frame action embeddings once for all prompt + rollout frames if action-conditioned
        act_emb_full: Optional[torch.Tensor] = None
        if action_cond is not None:
            assert self.act_proj is not None, "Model must be created with action_dim > 0 to use action_cond"
            act_emb_full = self.act_proj(action_cond.to(device=device, dtype=kv_dtype))  # (B, F_act, D)

        # Optional closed-loop patch-change-detector eviction state (BaselineMRoPEGQA only)
        pcd_keep: Optional[torch.Tensor] = None
        pcd_prev_f: Optional[torch.Tensor] = None
        pcd_cur_f: Optional[torch.Tensor] = None
        if patch_change_evict:
            pcd_cap = (pf + max(1, int(gen_frames_hint)) + 2) * P
            pcd_keep = torch.ones((B, pcd_cap), device=device, dtype=torch.bool)
            pcd_prev_f = torch.empty((B, P), device=device, dtype=torch.long)
            pcd_cur_f = torch.empty((B, P), device=device, dtype=torch.long)
            for li_s in layers_state:
                if li_s["kind"] == "baseline":
                    li_s["pcd_evict"] = True

        # Stream prompt through all layers in chunks of `chunk_f` frames
        last_x_tok: Optional[torch.Tensor] = None
        for f_start in range(0, pf, chunk_f):
            f_end = min(pf, f_start + chunk_f)
            c_f = f_end - f_start
            T_c = c_f * P
            tok_chunk = prompt_tokens[:, f_start * P : f_end * P]
            if patch_change_evict:
                assert pcd_keep is not None and pcd_prev_f is not None
                tk_cf = tok_chunk.view(B, c_f, P)
                for j_f in range(c_f):
                    gf_idx = f_start + j_f
                    if gf_idx == 0:
                        pcd_keep[:, 0:P] = True
                    else:
                        pcd_keep[:, gf_idx * P : (gf_idx + 1) * P] = (tk_cf[:, j_f, :] != pcd_prev_f)
                    pcd_prev_f.copy_(tk_cf[:, j_f, :])
            x = self.tok_emb(tok_chunk)
            if action_cond is not None:
                x = x + self._build_shifted_action_tok_emb(action_cond.to(device=device), f_start, f_end, P, x.dtype)
            h_pos = r_grid.repeat(c_f)
            w_pos = c_grid.repeat(c_f)
            t_pos = torch.arange(f_start, f_end, device=device, dtype=torch.float32).repeat_interleave(P)
            tok_pos = torch.arange(f_start * P, f_end * P, device=device)

            for li, blk in enumerate(self.blocks):
                h_in = blk.norm1(x)
                attn = blk.attn
                st = layers_state[li]
                G = attn.gqa_groups

                if st["kind"] == "baseline":
                    assert isinstance(attn, BaselineMRoPEGQA)
                    q_flat, k_flat, v_flat = torch.split(attn.qkv(h_in), [attn.q_dim, attn.kv_dim, attn.kv_dim], dim=-1)
                    q = attn.q_norm(q_flat.reshape(B, T_c, attn.n_heads, attn.d_head).transpose(1, 2))
                    k = attn.k_norm(k_flat.reshape(B, T_c, attn.n_kv_heads, attn.d_head).transpose(1, 2))
                    v = v_flat.reshape(B, T_c, attn.n_kv_heads, attn.d_head).transpose(1, 2).contiguous()

                    if attn._yarn_t_scale > 1.0 and attn.ruler_window_tuple is not None:
                        n_mem = int(st["n_mem_kv"])
                        cos_m, sin_m = attn._compute_cos_sin(t_pos, h_pos, w_pos, use_base_t=False)
                        cos_r, sin_r = attn._compute_cos_sin(t_pos, h_pos, w_pos, use_base_t=True)
                        qp, kp = [], []
                        if n_mem > 0:
                            qm = _apply_rotary_interleaved(q[:, : n_mem * G], cos_m, sin_m)
                            km = _apply_rotary_interleaved(k[:, :n_mem], cos_m, sin_m)
                            if attn._yarn_mscale != 1.0:
                                qm = (qm.float() * attn._yarn_mscale).to(q.dtype)
                                km = (km.float() * attn._yarn_mscale).to(k.dtype)
                            qp.append(qm)
                            kp.append(km)
                        qp.append(_apply_rotary_interleaved(q[:, n_mem * G :], cos_r, sin_r))
                        kp.append(_apply_rotary_interleaved(k[:, n_mem:], cos_r, sin_r))
                        q = torch.cat(qp, dim=1)
                        k = torch.cat(kp, dim=1)
                    else:
                        cos, sin = attn._compute_cos_sin(t_pos, h_pos, w_pos, use_base_t=False)
                        q = _apply_rotary_interleaved(q, cos, sin)
                        k = _apply_rotary_interleaved(k, cos, sin)
                        if attn._yarn_mscale != 1.0:
                            q = (q.float() * attn._yarn_mscale).to(q.dtype)
                            k = (k.float() * attn._yarn_mscale).to(k.dtype)

                    out_parts = []
                    n_mem = int(st["n_mem_kv"])
                    if n_mem > 0:
                        q_m, k_m, v_m = q[:, : n_mem * G], k[:, :n_mem], v[:, :n_mem]
                        mem_k = st["mem_k"]
                        mem_v = st["mem_v"]
                        sw = st["sink_window"]
                        if st.get("pcd_evict", False):
                            assert pcd_keep is not None
                            mem_k[:, :, f_start * P : f_end * P] = k_m
                            mem_v[:, :, f_start * P : f_end * P] = v_m
                            qi = torch.arange(f_start * P, f_end * P, device=device)
                            ki = torch.arange(0, f_end * P, device=device)
                            q_fid = qi // P
                            k_fid = ki // P
                            causal_m = (qi.unsqueeze(1) >= ki.unsqueeze(0)).view(1, 1, T_c, f_end * P)
                            same_f = (q_fid.unsqueeze(1) == k_fid.unsqueeze(0)).view(1, 1, T_c, f_end * P)
                            keep_m = pcd_keep[:, : f_end * P].view(B, 1, 1, f_end * P)
                            allowed_pcd = causal_m & (keep_m | same_f)
                            out_parts.append(
                                _gqa_sdpa(
                                    q_m,
                                    mem_k[:, :, : f_end * P],
                                    mem_v[:, :, : f_end * P],
                                    is_causal=False,
                                    attn_mask=allowed_pcd.expand(B, n_mem * G, T_c, f_end * P),
                                )
                            )
                            st["mem_live_tok"] = float(pcd_keep[:, : f_end * P].float().sum(dim=1).mean().item())
                        elif sw is None:
                            mem_k[:, :, f_start * P : f_end * P] = k_m
                            mem_v[:, :, f_start * P : f_end * P] = v_m
                            st["mem_live_tok"] = f_end * P
                            if f_start == 0:
                                out_parts.append(_gqa_sdpa(q_m, mem_k[:, :, :T_c], mem_v[:, :, :T_c], is_causal=True))
                            else:
                                qi = torch.arange(f_start * P, f_end * P, device=device).unsqueeze(1)
                                ki = torch.arange(0, f_end * P, device=device).unsqueeze(0)
                                out_parts.append(
                                    _gqa_sdpa(
                                        q_m,
                                        mem_k[:, :, : f_end * P],
                                        mem_v[:, :, : f_end * P],
                                        is_causal=False,
                                        attn_mask=(qi >= ki),
                                    )
                                )
                        else:
                            S_f, R_f = sw
                            n_sh = int(st["n_sink_held"])
                            n_rh = int(st["n_rec_held"])
                            n_prev = n_sh + n_rh
                            if n_prev > 0:
                                k_cat = torch.cat([mem_k[:, :, : n_prev * P], k_m], dim=2)
                                v_cat = torch.cat([mem_v[:, :, : n_prev * P], v_m], dim=2)
                                fid_prev_parts = []
                                if n_sh > 0:
                                    fid_prev_parts.append(torch.arange(0, n_sh, device=device).repeat_interleave(P))
                                if n_rh > 0:
                                    fid_prev_parts.append(
                                        torch.arange(f_start - n_rh, f_start, device=device).repeat_interleave(P)
                                    )
                                k_fid = torch.cat(
                                    fid_prev_parts + [torch.arange(f_start, f_end, device=device).repeat_interleave(P)], dim=0
                                )
                            else:
                                k_cat, v_cat = k_m, v_m
                                k_fid = torch.arange(f_start, f_end, device=device).repeat_interleave(P)
                            q_fid = torch.arange(f_start, f_end, device=device).repeat_interleave(P)
                            qp_rel = torch.arange(n_prev * P, (n_prev + c_f) * P, device=device)
                            kp_rel = torch.arange(0, (n_prev + c_f) * P, device=device)
                            sw_mask = (qp_rel.unsqueeze(1) >= kp_rel.unsqueeze(0)) & (
                                (k_fid.unsqueeze(0) < S_f) | ((q_fid.unsqueeze(1) - k_fid.unsqueeze(0)) < R_f)
                            )
                            out_parts.append(_gqa_sdpa(q_m, k_cat, v_cat, is_causal=False, attn_mask=sw_mask))

                            # Update compacted Sink+W buffer to hold sink(0..min(f_end, S_f)-1) + recent non-sink (max R_f-1 frames)
                            new_sh = min(f_end, S_f)
                            if new_sh > n_sh:
                                take_s = new_sh - n_sh
                                mem_k[:, :, n_sh * P : new_sh * P] = k_m[:, :, : take_s * P]
                                mem_v[:, :, n_sh * P : new_sh * P] = v_m[:, :, : take_s * P]
                            # Non-sink frames in [S_f .. f_end - 1]: keep last min(f_end - S_f, R_f - 1) frames
                            n_nonsink_total = max(0, f_end - S_f)
                            keep_rec = min(n_nonsink_total, max(0, R_f - 1))
                            if keep_rec > 0:
                                # Extract from k_cat tail (which ends at f_end - 1, contiguous for recent non-sink frames!)
                                mem_k[:, :, new_sh * P : (new_sh + keep_rec) * P] = k_cat[:, :, -keep_rec * P :]
                                mem_v[:, :, new_sh * P : (new_sh + keep_rec) * P] = v_cat[:, :, -keep_rec * P :]
                            st["n_sink_held"] = new_sh
                            st["n_rec_held"] = keep_rec
                            st["mem_live_tok"] = (new_sh + keep_rec) * P

                    for r_off, rs in enumerate(st["rulers"]):
                        kv_i = n_mem + r_off
                        w_f = int(rs["w_frames"])
                        n_prev = int(rs["n_prev_frames"])
                        q_r = q[:, kv_i * G : (kv_i + 1) * G]
                        k_r = k[:, kv_i : kv_i + 1]
                        v_r = v[:, kv_i : kv_i + 1]
                        if n_prev > 0:
                            k_cat = torch.cat([rs["k"][:, :, : n_prev * P], k_r], dim=2)
                            v_cat = torch.cat([rs["v"][:, :, : n_prev * P], v_r], dim=2)
                        else:
                            k_cat, v_cat = k_r, v_r
                        q_fid = torch.arange(f_start, f_end, device=device).repeat_interleave(P)
                        k_fid = torch.arange(f_start - n_prev, f_end, device=device).repeat_interleave(P)
                        qp_rel = torch.arange(n_prev * P, (n_prev + c_f) * P, device=device)
                        kp_rel = torch.arange(0, (n_prev + c_f) * P, device=device)
                        r_mask = (qp_rel.unsqueeze(1) >= kp_rel.unsqueeze(0)) & (
                            (q_fid.unsqueeze(1) - k_fid.unsqueeze(0)) < w_f
                        )
                        out_parts.append(_gqa_sdpa(q_r, k_cat, v_cat, is_causal=False, attn_mask=r_mask))

                        keep_prev = min(f_end, max(0, w_f - 1))
                        if keep_prev > 0:
                            rs["k"][:, :, : keep_prev * P] = k_cat[:, :, -keep_prev * P :]
                            rs["v"][:, :, : keep_prev * P] = v_cat[:, :, -keep_prev * P :]
                        rs["n_prev_frames"] = keep_prev
                        rs["live_tok"] = keep_prev * P

                    attn_out = torch.cat(out_parts, dim=1) if len(out_parts) > 1 else out_parts[0]
                    h_att = attn.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T_c, attn.q_dim))
                elif st["kind"] == "fox":
                    assert isinstance(attn, FoX2TierGQA)
                    q_raw, k_raw, v_raw, u_forget = attn._project_qkvu(h_in)
                    f_tok = F.softplus(-(u_forget.float() + attn.forget_bias.float().view(1, attn.n_mem_kv, 1)))
                    f_cum_chunk = st["f_cum"].unsqueeze(-1) + torch.cumsum(f_tok, dim=-1)
                    st["f_cum"].copy_(f_cum_chunk[:, :, -1])
                    g_fox = (1.0 - torch.exp(-f_tok)).clamp(0.0, 1.0)
                    q_full, k_full = attn._assemble_dekker_qk(q_raw, k_raw, f_cum_chunk, t_pos, h_pos, w_pos)

                    n_mem = int(st["n_mem_kv"])
                    out_parts = []
                    if "mem_groups" in st:
                        for hk in range(n_mem):
                            mg = st["mem_groups"][hk]
                            L_max = int(mg["L_max"])
                            n_rec = int(mg["n_rec"])
                            need_cap = L_max + (n_rec + c_f) * P + 1
                            if need_cap > int(mg["k"].shape[2]):
                                mg["k"], mg["v"] = self._ensure_kv_cap(mg["k"], mg["v"], need_cap, dekker_sentinel=True)
                            k_buf, v_buf = mg["k"], mg["v"]
                            write_off = L_max + n_rec * P
                            k_buf[:, :, write_off : write_off + T_c] = k_full[:, hk : hk + 1]
                            v_buf[:, :, write_off : write_off + T_c] = v_raw[:, hk : hk + 1]
                            q_hk = q_full[:, hk * G : (hk + 1) * G]
                            tot_kv = write_off + T_c
                            k_att, v_att = k_buf[:, :, :tot_kv], v_buf[:, :, :tot_kv]

                            keep_chunk = g_fox[:, hk, :].view(B, c_f, P) > float(evict_gate_threshold)
                            if f_start == 0:
                                keep_chunk[:, 0, :] = True
                            chunk_keep_list = [keep_chunk[:, j, :] for j in range(c_f)]
                            n_tail = (n_rec + c_f) * P
                            qp_rel = torch.arange(n_rec * P, n_tail, device=device)
                            kp_rel = torch.arange(0, n_tail, device=device)
                            causal_tail = qp_rel.unsqueeze(1) >= kp_rel.unsqueeze(0)
                            q_fid = torch.arange(f_start, f_end, device=device).repeat_interleave(P)
                            k_fid = torch.arange(f_start - n_rec, f_end, device=device).repeat_interleave(P)
                            strict_past = (q_fid.unsqueeze(1) - k_fid.unsqueeze(0)) > w_prot
                            keep_tail = torch.cat(mg["keep_q"] + chunk_keep_list, dim=1)
                            ev_tail = (~keep_tail).view(B, 1, 1, n_tail)
                            allowed_tail = causal_tail.view(1, 1, T_c, n_tail) & (~(ev_tail & strict_past.view(1, 1, T_c, n_tail)))
                            if L_max > 0:
                                l_arch_t = mg["L_arch_t"].view(B, 1)
                                arch_ok = (torch.arange(L_max, device=device).view(1, L_max) < l_arch_t).view(B, 1, 1, L_max).expand(B, 1, T_c, L_max)
                                allowed = torch.cat([arch_ok, allowed_tail], dim=-1)
                            else:
                                allowed = allowed_tail
                            out_parts.append(_gqa_sdpa(q_hk, k_att, v_att, is_causal=False, attn_mask=allowed.expand(B, G, T_c, tot_kv)))
                            mg["keep_q"].extend(chunk_keep_list)
                            self._compact_mem_group(mg, n_new_frames=c_f, P=P, w_prot=w_prot, do_evict=True, tighten_hint=True)
                    else:
                        q_m, k_m, v_m = q_full[:, : n_mem * G], k_full[:, :n_mem], v_raw[:, :n_mem]
                        mem_k, mem_v = st["mem_k"], st["mem_v"]
                        sw = st["sink_window"]
                        if sw is None:
                            mem_k[:, :, f_start * P : f_end * P] = k_m
                            mem_v[:, :, f_start * P : f_end * P] = v_m
                            st["mem_live_tok"] = f_end * P
                            if f_start == 0:
                                out_parts.append(_gqa_sdpa(q_m, mem_k[:, :, :T_c], mem_v[:, :, :T_c], is_causal=True))
                            else:
                                qi = torch.arange(f_start * P, f_end * P, device=device).unsqueeze(1)
                                ki = torch.arange(0, f_end * P, device=device).unsqueeze(0)
                                out_parts.append(_gqa_sdpa(q_m, mem_k[:, :, : f_end * P], mem_v[:, :, : f_end * P], is_causal=False, attn_mask=(qi >= ki)))
                        else:
                            S_f, R_f = sw
                            n_sh, n_rh = int(st["n_sink_held"]), int(st["n_rec_held"])
                            n_prev = n_sh + n_rh
                            if n_prev > 0:
                                k_cat = torch.cat([mem_k[:, :, : n_prev * P], k_m], dim=2)
                                v_cat = torch.cat([mem_v[:, :, : n_prev * P], v_m], dim=2)
                                fid_prev_parts = []
                                if n_sh > 0:
                                    fid_prev_parts.append(torch.arange(0, n_sh, device=device).repeat_interleave(P))
                                if n_rh > 0:
                                    fid_prev_parts.append(torch.arange(f_start - n_rh, f_start, device=device).repeat_interleave(P))
                                k_fid = torch.cat(fid_prev_parts + [torch.arange(f_start, f_end, device=device).repeat_interleave(P)], dim=0)
                            else:
                                k_cat, v_cat = k_m, v_m
                                k_fid = torch.arange(f_start, f_end, device=device).repeat_interleave(P)
                            q_fid = torch.arange(f_start, f_end, device=device).repeat_interleave(P)
                            qp_rel = torch.arange(n_prev * P, (n_prev + c_f) * P, device=device)
                            kp_rel = torch.arange(0, (n_prev + c_f) * P, device=device)
                            sw_mask = (qp_rel.unsqueeze(1) >= kp_rel.unsqueeze(0)) & (
                                (k_fid.unsqueeze(0) < S_f) | ((q_fid.unsqueeze(1) - k_fid.unsqueeze(0)) < R_f)
                            )
                            out_parts.append(_gqa_sdpa(q_m, k_cat, v_cat, is_causal=False, attn_mask=sw_mask))
                            new_sh = min(f_end, S_f)
                            if new_sh > n_sh:
                                take_s = new_sh - n_sh
                                mem_k[:, :, n_sh * P : new_sh * P] = k_m[:, :, : take_s * P]
                                mem_v[:, :, n_sh * P : new_sh * P] = v_m[:, :, : take_s * P]
                            keep_rec = min(max(0, f_end - S_f), max(0, R_f - 1))
                            if keep_rec > 0:
                                mem_k[:, :, new_sh * P : (new_sh + keep_rec) * P] = k_cat[:, :, -keep_rec * P :]
                                mem_v[:, :, new_sh * P : (new_sh + keep_rec) * P] = v_cat[:, :, -keep_rec * P :]
                            st["n_sink_held"] = new_sh
                            st["n_rec_held"] = keep_rec
                            st["mem_live_tok"] = (new_sh + keep_rec) * P

                    for r_off, rs in enumerate(st["rulers"]):
                        kv_i = n_mem + r_off
                        w_f = int(rs["w_frames"])
                        n_prev = int(rs["n_prev_frames"])
                        q_r, k_r, v_r = q_full[:, kv_i * G : (kv_i + 1) * G], k_full[:, kv_i : kv_i + 1], v_raw[:, kv_i : kv_i + 1]
                        if n_prev > 0:
                            k_cat = torch.cat([rs["k"][:, :, : n_prev * P], k_r], dim=2)
                            v_cat = torch.cat([rs["v"][:, :, : n_prev * P], v_r], dim=2)
                        else:
                            k_cat, v_cat = k_r, v_r
                        q_fid = torch.arange(f_start, f_end, device=device).repeat_interleave(P)
                        k_fid = torch.arange(f_start - n_prev, f_end, device=device).repeat_interleave(P)
                        qp_rel = torch.arange(n_prev * P, (n_prev + c_f) * P, device=device)
                        kp_rel = torch.arange(0, (n_prev + c_f) * P, device=device)
                        r_mask = (qp_rel.unsqueeze(1) >= kp_rel.unsqueeze(0)) & ((q_fid.unsqueeze(1) - k_fid.unsqueeze(0)) < w_f)
                        out_parts.append(_gqa_sdpa(q_r, k_cat, v_cat, is_causal=False, attn_mask=r_mask))
                        keep_prev = min(f_end, max(0, w_f - 1))
                        if keep_prev > 0:
                            rs["k"][:, :, : keep_prev * P] = k_cat[:, :, -keep_prev * P :]
                            rs["v"][:, :, : keep_prev * P] = v_cat[:, :, -keep_prev * P :]
                        rs["n_prev_frames"] = keep_prev
                        rs["live_tok"] = keep_prev * P

                    attn_out = torch.cat(out_parts, dim=1) if len(out_parts) > 1 else out_parts[0]
                    h_att = attn.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T_c, attn.n_heads * attn.d_head))
                elif st["kind"] == "cope":
                    assert isinstance(attn, CoPEFrame2TierGQA)
                    q_flat, k_flat, v_flat = torch.split(attn.qkv(h_in), [attn.q_dim, attn.kv_dim, attn.kv_dim], dim=-1)
                    q = attn.q_norm(q_flat.reshape(B, T_c, attn.n_heads, attn.d_head).transpose(1, 2))
                    k = attn.k_norm(k_flat.reshape(B, T_c, attn.n_kv_heads, attn.d_head).transpose(1, 2))
                    v = v_flat.reshape(B, T_c, attn.n_kv_heads, attn.d_head).transpose(1, 2).contiguous()
                    n_mem = int(st["n_mem_kv"])
                    cos_m, sin_m = attn._compute_cos_sin(t_pos, h_pos, w_pos, disable_t=True)
                    cos_r, sin_r = attn._compute_cos_sin(t_pos, h_pos, w_pos, disable_t=False)
                    q_m = _apply_rotary_interleaved(q[:, : n_mem * G], cos_m, sin_m)
                    k_m = _apply_rotary_interleaved(k[:, :n_mem], cos_m, sin_m)
                    v_m = v[:, :n_mem]
                    q_rul = _apply_rotary_interleaved(q[:, n_mem * G :], cos_r, sin_r)
                    k_rul = _apply_rotary_interleaved(k[:, n_mem:], cos_r, sin_r)

                    q_cope_c = attn.cope_q(h_in).reshape(B, T_c, attn.n_mem_q, attn.d_cope).transpose(1, 2)
                    k_cope_c = attn.cope_k(h_in).reshape(B, T_c, n_mem, attn.d_cope).transpose(1, 2)
                    k_bar_c = k_cope_c.view(B, n_mem, c_f, P, attn.d_cope).float().mean(dim=3)
                    st["k_bar"][:, :, f_start:f_end, :] = k_bar_c
                    st["mem_k"][:, :, f_start * P : f_end * P] = k_m
                    st["mem_v"][:, :, f_start * P : f_end * P] = v_m
                    st["mem_live_tok"] = f_end * P

                    q_fids_c = torch.arange(f_start, f_end, device=device).repeat_interleave(P)
                    k_fids_all = torch.arange(0, f_end, device=device)
                    bias_f, _ = attn._compute_cope_frame_bias(q_cope_c, st["k_bar"][:, :, :f_end, :], q_fids_c, k_fids_all)
                    bias_tok = bias_f.repeat_interleave(P, dim=-1)
                    qi = torch.arange(f_start * P, f_end * P, device=device).unsqueeze(1)
                    ki = torch.arange(0, f_end * P, device=device).unsqueeze(0)
                    allowed = qi >= ki
                    sw = st["sink_window"]
                    if sw is not None:
                        S_f, R_f = sw
                        k_tok_fids = k_fids_all.repeat_interleave(P)
                        allowed = allowed & ((k_tok_fids.unsqueeze(0) < S_f) | ((q_fids_c.unsqueeze(1) - k_tok_fids.unsqueeze(0)) < R_f))
                    neg_inf = torch.tensor(float("-inf"), device=device, dtype=torch.float32)
                    attn_bias = torch.where(allowed.view(1, 1, T_c, f_end * P), bias_tok, neg_inf).to(q_m.dtype)
                    out_parts = [
                        _gqa_sdpa(q_m, st["mem_k"][:, :, : f_end * P], st["mem_v"][:, :, : f_end * P], is_causal=False, attn_mask=attn_bias)
                    ]

                    for r_off, rs in enumerate(st["rulers"]):
                        kv_i = n_mem + r_off
                        w_f = int(rs["w_frames"])
                        n_prev = int(rs["n_prev_frames"])
                        q_r, k_r, v_r = q_rul[:, r_off * G : (r_off + 1) * G], k_rul[:, r_off : r_off + 1], v[:, kv_i : kv_i + 1]
                        if n_prev > 0:
                            k_cat = torch.cat([rs["k"][:, :, : n_prev * P], k_r], dim=2)
                            v_cat = torch.cat([rs["v"][:, :, : n_prev * P], v_r], dim=2)
                        else:
                            k_cat, v_cat = k_r, v_r
                        q_fid = torch.arange(f_start, f_end, device=device).repeat_interleave(P)
                        k_fid = torch.arange(f_start - n_prev, f_end, device=device).repeat_interleave(P)
                        qp_rel = torch.arange(n_prev * P, (n_prev + c_f) * P, device=device)
                        kp_rel = torch.arange(0, (n_prev + c_f) * P, device=device)
                        r_mask = (qp_rel.unsqueeze(1) >= kp_rel.unsqueeze(0)) & ((q_fid.unsqueeze(1) - k_fid.unsqueeze(0)) < w_f)
                        out_parts.append(_gqa_sdpa(q_r, k_cat, v_cat, is_causal=False, attn_mask=r_mask))
                        keep_prev = min(f_end, max(0, w_f - 1))
                        if keep_prev > 0:
                            rs["k"][:, :, : keep_prev * P] = k_cat[:, :, -keep_prev * P :]
                            rs["v"][:, :, : keep_prev * P] = v_cat[:, :, -keep_prev * P :]
                        rs["n_prev_frames"] = keep_prev
                        rs["live_tok"] = keep_prev * P

                    attn_out = torch.cat(out_parts, dim=1) if len(out_parts) > 1 else out_parts[0]
                    h_att = attn.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T_c, attn.q_dim))
                else:
                    assert isinstance(attn, HelicalMRoPEGQA)
                    q_raw, k_raw, v_raw, u_flat = attn._project_qkvu(h_in)
                    prev_ema = None if f_start == 0 else st["ema"]
                    g_frame, last_ema, g_patch = attn._compute_frame_ticks(
                        u_flat, c_f, ghw, prev_ema=prev_ema, return_patch_g=True
                    )
                    assert g_patch is not None
                    st["ema"].copy_(last_ema)

                    cur_clock = st["clock"]
                    if attn.wallclock_t_coord:
                        c_frame_lag = torch.arange(f_start, f_end, device=device, dtype=torch.float32).view(1, 1, c_f).expand(
                            B, attn.n_kv_heads, c_f
                        )
                        st["clock"].fill_(float(f_end))
                    else:
                        zero_pad = torch.zeros_like(g_frame[:, :, :1])
                        c_frame_lag = cur_clock.unsqueeze(-1) + torch.cumsum(
                            torch.cat([zero_pad, g_frame[:, :, :-1]], dim=-1), dim=-1
                        )
                        st["clock"].copy_(c_frame_lag[:, :, -1] + g_frame[:, :, -1])
                    clock_kv = c_frame_lag.repeat_interleave(P, dim=-1)

                    key_jac_bias: Optional[torch.Tensor] = None
                    if attn.enable_jacobian:
                        key_jac_bias = st["jac_betas"] * torch.log(g_patch.clamp(min=0.0) + attn.jacobian_eps_buf)

                    q_full, k_full, v_in, v_trig = attn._assemble_dekker_qk_and_rotate_v(
                        q_raw, k_raw, v_raw, clock_kv, h_pos, w_pos, token_positions=tok_pos, key_jacobian_bias=key_jac_bias
                    )

                    n_mem = int(st["n_mem_kv"])
                    out_parts = []
                    for hk in range(n_mem):
                        mg = st["mem_groups"][hk]
                        L_max = int(mg["L_max"])
                        n_rec = int(mg["n_rec"])
                        need_cap = L_max + (n_rec + c_f) * P + 1
                        if need_cap > int(mg["k"].shape[2]):
                            mg["k"], mg["v"] = self._ensure_kv_cap(
                                mg["k"], mg["v"], need_cap, dekker_sentinel=True, sentinel_idx=int(mg.get("sentinel_idx", -3))
                            )
                        k_buf = mg["k"]
                        v_buf = mg["v"]
                        write_off = L_max + n_rec * P
                        k_buf[:, :, write_off : write_off + T_c] = k_full[:, hk : hk + 1]
                        v_buf[:, :, write_off : write_off + T_c] = v_in[:, hk : hk + 1]

                        q_hk = q_full[:, hk * G : (hk + 1) * G]
                        tot_kv = write_off + T_c
                        k_att = k_buf[:, :, :tot_kv]
                        v_att = v_buf[:, :, :tot_kv]

                        # Compute per-frame keep masks for this chunk (frame 0 is ALWAYS kept!)
                        if do_evict:
                            keep_chunk = g_patch[:, hk, :].view(B, c_f, P) > float(evict_gate_threshold)
                            if f_start == 0:
                                keep_chunk[:, 0, :] = True
                            chunk_keep_list = [keep_chunk[:, j, :] for j in range(c_f)]
                        else:
                            chunk_keep_list = [torch.ones((B, P), device=device, dtype=torch.bool) for _ in range(c_f)]

                        if not do_evict:
                            if f_start == 0:
                                out_parts.append(_gqa_sdpa(q_hk, k_att, v_att, is_causal=True))
                            else:
                                qi = torch.arange(write_off, tot_kv, device=device).unsqueeze(1)
                                ki = torch.arange(0, tot_kv, device=device).unsqueeze(0)
                                out_parts.append(_gqa_sdpa(q_hk, k_att, v_att, is_causal=False, attn_mask=(qi >= ki)))
                        else:
                            n_tail = (n_rec + c_f) * P
                            qp_rel = torch.arange(n_rec * P, n_tail, device=device)
                            kp_rel = torch.arange(0, n_tail, device=device)
                            causal_tail = qp_rel.unsqueeze(1) >= kp_rel.unsqueeze(0)
                            q_fid = torch.arange(f_start, f_end, device=device).repeat_interleave(P)
                            k_fid = torch.arange(f_start - n_rec, f_end, device=device).repeat_interleave(P)
                            strict_past = (q_fid.unsqueeze(1) - k_fid.unsqueeze(0)) > w_prot
                            keep_tail = torch.cat(mg["keep_q"] + chunk_keep_list, dim=1)  # (B, n_tail)
                            ev_tail = (~keep_tail).view(B, 1, 1, n_tail)
                            allowed_tail = causal_tail.view(1, 1, T_c, n_tail) & (~(ev_tail & strict_past.view(1, 1, T_c, n_tail)))
                            if L_max > 0:
                                l_arch_t = mg["L_arch_t"].view(B, 1)
                                arch_ok = (torch.arange(L_max, device=device).view(1, L_max) < l_arch_t).view(B, 1, 1, L_max).expand(B, 1, T_c, L_max)
                                allowed = torch.cat([arch_ok, allowed_tail], dim=-1)
                            else:
                                allowed = allowed_tail
                            out_parts.append(
                                _gqa_sdpa(q_hk, k_att, v_att, is_causal=False, attn_mask=allowed.expand(B, G, T_c, tot_kv))
                            )

                        mg["keep_q"].extend(chunk_keep_list)
                        self._compact_mem_group(mg, n_new_frames=c_f, P=P, w_prot=w_prot, do_evict=do_evict, tighten_hint=True)

                    for r_off, rs in enumerate(st["rulers"]):
                        kv_i = n_mem + r_off
                        w_f = int(rs["w_frames"])
                        n_prev = int(rs["n_prev_frames"])
                        q_r = q_full[:, kv_i * G : (kv_i + 1) * G]
                        k_r = k_full[:, kv_i : kv_i + 1]
                        v_r = v_in[:, kv_i : kv_i + 1]
                        if n_prev > 0:
                            k_cat = torch.cat([rs["k"][:, :, : n_prev * P], k_r], dim=2)
                            v_cat = torch.cat([rs["v"][:, :, : n_prev * P], v_r], dim=2)
                        else:
                            k_cat, v_cat = k_r, v_r
                        q_fid = torch.arange(f_start, f_end, device=device).repeat_interleave(P)
                        k_fid = torch.arange(f_start - n_prev, f_end, device=device).repeat_interleave(P)
                        qp_rel = torch.arange(n_prev * P, (n_prev + c_f) * P, device=device)
                        kp_rel = torch.arange(0, (n_prev + c_f) * P, device=device)
                        r_mask = (qp_rel.unsqueeze(1) >= kp_rel.unsqueeze(0)) & (
                            (q_fid.unsqueeze(1) - k_fid.unsqueeze(0)) < w_f
                        )
                        out_parts.append(_gqa_sdpa(q_r, k_cat, v_cat, is_causal=False, attn_mask=r_mask))

                        keep_prev = min(f_end, max(0, w_f - 1))
                        if keep_prev > 0:
                            rs["k"][:, :, : keep_prev * P] = k_cat[:, :, -keep_prev * P :]
                            rs["v"][:, :, : keep_prev * P] = v_cat[:, :, -keep_prev * P :]
                        rs["n_prev_frames"] = keep_prev
                        rs["live_tok"] = keep_prev * P

                    attn_out = torch.cat(out_parts, dim=1) if len(out_parts) > 1 else out_parts[0]
                    attn_out = attn._unrotate_attn_out(attn_out, v_trig)
                    h_att = attn.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T_c, attn.n_heads * attn.d_head))

                x = x + h_att
                x = x + blk.mlp(blk.norm2(x))
            last_x_tok = x[:, -1:, :]

        assert last_x_tok is not None
        last_logits = self.lm_head(self.final_norm(last_x_tok))[:, 0, :]
        cache: Dict[str, Any] = {
            "B": B,
            "P": P,
            "grid_hw": ghw,
            "d_head": d_head,
            "n_kv_heads": n_kv_heads,
            "elem_bytes": elem_bytes,
            "n_frames_seen": pf,
            "r_grid": r_grid,
            "c_grid": c_grid,
            "evict_gate_threshold": evict_gate_threshold,
            "evict_protect_recent_frames": w_prot,
            "patch_change_evict": bool(patch_change_evict),
            "pcd_keep": pcd_keep,
            "pcd_prev_f": pcd_prev_f,
            "pcd_cur_f": pcd_cur_f,
            "act_emb_full": act_emb_full,
            "layers": layers_state,
        }
        return last_logits, cache

    @torch.no_grad()
    def decode_step_compacted(
        self,
        tok: torch.Tensor,
        f: int,
        p: int,
        cache: Dict[str, Any],
    ) -> torch.Tensor:
        """Exact `T = 1` zero-mask, zero-`cat` autoregressive decode step against physically compacted KV buffers.

        Uses pure contiguous `attn_mask=None` FlashDecoding for BOTH `B = 1` AND ragged `B > 1`
        (via finite Dekker `-2048.0` sentinel on padded archive slots `[L_arch[b] : L_max]`) plus
        in-place frame-end compaction at `p == P - 1` and `O(W * P)` contiguous ruler buffers.
        """
        B = int(cache["B"])
        P = int(cache["P"])
        device = tok.device
        r_grid: torch.Tensor = cache["r_grid"]
        c_grid: torch.Tensor = cache["c_grid"]
        ev_thr: Optional[float] = cache["evict_gate_threshold"]
        do_evict = ev_thr is not None
        w_prot = int(cache["evict_protect_recent_frames"])

        pos = f * P + p
        h_c = r_grid[p : p + 1]
        w_c = c_grid[p : p + 1]
        t_c = torch.tensor([float(f)], device=device, dtype=torch.float32)
        pos_t = torch.tensor([pos], device=device, dtype=torch.long)

        xt = self.tok_emb(tok).unsqueeze(1)  # (B, 1, D)
        act_emb_full: Optional[torch.Tensor] = cache.get("act_emb_full")
        if act_emb_full is not None:
            pred_f = (pos + 1) // P
            if pred_f < int(act_emb_full.shape[1]):
                xt = xt + act_emb_full[:, pred_f : pred_f + 1, :]
        pcd_evict = bool(cache.get("patch_change_evict", False))
        pcd_mask_1: Optional[torch.Tensor] = None
        if pcd_evict:
            pcd_keep = cache["pcd_keep"]
            pcd_prev_f = cache["pcd_prev_f"]
            pcd_cur_f = cache["pcd_cur_f"]
            if pos + 1 > int(pcd_keep.shape[1]):
                new_cap = max(pos + P + 1, int(pcd_keep.shape[1]) * 2)
                new_k = torch.ones((B, new_cap), device=device, dtype=torch.bool)
                new_k[:, : pcd_keep.shape[1]] = pcd_keep
                pcd_keep = new_k
                cache["pcd_keep"] = pcd_keep
            if f == 0:
                pcd_keep[:, pos] = True
            else:
                pcd_keep[:, pos] = (tok != pcd_prev_f[:, p])
            pcd_cur_f[:, p] = tok
            # Current in-progress frame tokens remain visible until frame completion (W_prot=0 exact parity!)
            pcd_mask_1 = pcd_keep[:, : pos + 1].clone()
            pcd_mask_1[:, f * P : pos + 1] = True
        layers_state: List[Dict[str, Any]] = cache["layers"]

        for li, blk in enumerate(self.blocks):
            h_in = blk.norm1(xt)
            attn = blk.attn
            st = layers_state[li]
            G = attn.gqa_groups

            if st["kind"] == "baseline":
                assert isinstance(attn, BaselineMRoPEGQA)
                q_f, k_f, v_f = torch.split(attn.qkv(h_in), [attn.q_dim, attn.kv_dim, attn.kv_dim], dim=-1)
                q = attn.q_norm(q_f.reshape(B, 1, attn.n_heads, attn.d_head).transpose(1, 2))
                k = attn.k_norm(k_f.reshape(B, 1, attn.n_kv_heads, attn.d_head).transpose(1, 2))
                v = v_f.reshape(B, 1, attn.n_kv_heads, attn.d_head).transpose(1, 2)

                n_mem = int(st["n_mem_kv"])
                if attn._yarn_t_scale > 1.0 and attn.ruler_window_tuple is not None:
                    cos_m, sin_m = attn._compute_cos_sin(t_c, h_c, w_c, use_base_t=False)
                    cos_r, sin_r = attn._compute_cos_sin(t_c, h_c, w_c, use_base_t=True)
                    qp, kp = [], []
                    if n_mem > 0:
                        qm = _apply_rotary_interleaved(q[:, : n_mem * G], cos_m, sin_m)
                        km = _apply_rotary_interleaved(k[:, :n_mem], cos_m, sin_m)
                        if attn._yarn_mscale != 1.0:
                            qm = (qm.float() * attn._yarn_mscale).to(q.dtype)
                            km = (km.float() * attn._yarn_mscale).to(k.dtype)
                        qp.append(qm)
                        kp.append(km)
                    qp.append(_apply_rotary_interleaved(q[:, n_mem * G :], cos_r, sin_r))
                    kp.append(_apply_rotary_interleaved(k[:, n_mem:], cos_r, sin_r))
                    q = torch.cat(qp, dim=1)
                    k = torch.cat(kp, dim=1)
                else:
                    cos, sin = attn._compute_cos_sin(t_c, h_c, w_c, use_base_t=False)
                    q = _apply_rotary_interleaved(q, cos, sin)
                    k = _apply_rotary_interleaved(k, cos, sin)
                    if attn._yarn_mscale != 1.0:
                        q = (q.float() * attn._yarn_mscale).to(q.dtype)
                        k = (k.float() * attn._yarn_mscale).to(k.dtype)

                out_parts = []
                if n_mem > 0:
                    mem_k = st["mem_k"]
                    mem_v = st["mem_v"]
                    sw = st["sink_window"]
                    if st.get("pcd_evict", False):
                        assert pcd_mask_1 is not None
                        if pos + 1 > int(mem_k.shape[2]):
                            mem_k, mem_v = self._ensure_kv_cap(mem_k, mem_v, pos + 1)
                            st["mem_k"], st["mem_v"] = mem_k, mem_v
                        mem_k[:, :, pos : pos + 1] = k[:, :n_mem]
                        mem_v[:, :, pos : pos + 1] = v[:, :n_mem]
                        out_parts.append(
                            _gqa_sdpa(
                                q[:, : n_mem * G],
                                mem_k[:, :, : pos + 1],
                                mem_v[:, :, : pos + 1],
                                is_causal=False,
                                attn_mask=pcd_mask_1.view(B, 1, 1, pos + 1).expand(B, n_mem * G, 1, pos + 1),
                            )
                        )
                        if p == P - 1:
                            st["mem_live_tok"] = float(cache["pcd_keep"][:, : pos + 1].float().sum(dim=1).mean().item())
                        else:
                            st["mem_live_tok"] = float(pcd_mask_1.float().sum(dim=1).mean().item())
                    elif sw is None:
                        if pos + 1 > int(mem_k.shape[2]):
                            mem_k, mem_v = self._ensure_kv_cap(mem_k, mem_v, pos + 1)
                            st["mem_k"], st["mem_v"] = mem_k, mem_v
                        mem_k[:, :, pos : pos + 1] = k[:, :n_mem]
                        mem_v[:, :, pos : pos + 1] = v[:, :n_mem]
                        st["mem_live_tok"] = pos + 1
                        out_parts.append(
                            _gqa_sdpa(q[:, : n_mem * G], mem_k[:, :, : pos + 1], mem_v[:, :, : pos + 1], is_causal=False)
                        )
                    else:
                        S_f, R_f = sw
                        base_off = (int(st["n_sink_held"]) + int(st["n_rec_held"])) * P
                        w_idx = base_off + p
                        mem_k[:, :, w_idx : w_idx + 1] = k[:, :n_mem]
                        mem_v[:, :, w_idx : w_idx + 1] = v[:, :n_mem]
                        st["mem_live_tok"] = w_idx + 1
                        out_parts.append(
                            _gqa_sdpa(q[:, : n_mem * G], mem_k[:, :, : w_idx + 1], mem_v[:, :, : w_idx + 1], is_causal=False)
                        )
                        if p == P - 1:
                            if f < S_f:
                                st["n_sink_held"] = int(st["n_sink_held"]) + 1
                            else:
                                cur_rh = int(st["n_rec_held"]) + 1
                                if cur_rh >= R_f:
                                    keep_r = max(0, R_f - 1)
                                    if keep_r > 0:
                                        s_off = S_f * P
                                        mem_k[:, :, s_off : s_off + keep_r * P].copy_(
                                            mem_k[:, :, s_off + P : s_off + (keep_r + 1) * P].clone()
                                        )
                                        mem_v[:, :, s_off : s_off + keep_r * P].copy_(
                                            mem_v[:, :, s_off + P : s_off + (keep_r + 1) * P].clone()
                                        )
                                    st["n_rec_held"] = keep_r
                                else:
                                    st["n_rec_held"] = cur_rh

                for r_off, rs in enumerate(st["rulers"]):
                    kv_i = n_mem + r_off
                    w_f = int(rs["w_frames"])
                    base_off = int(rs["n_prev_frames"]) * P
                    w_idx = base_off + p
                    rs["k"][:, :, w_idx : w_idx + 1] = k[:, kv_i : kv_i + 1]
                    rs["v"][:, :, w_idx : w_idx + 1] = v[:, kv_i : kv_i + 1]
                    rs["live_tok"] = w_idx + 1
                    out_parts.append(
                        _gqa_sdpa(
                            q[:, kv_i * G : (kv_i + 1) * G],
                            rs["k"][:, :, : w_idx + 1],
                            rs["v"][:, :, : w_idx + 1],
                            is_causal=False,
                        )
                    )
                    if p == P - 1:
                        cur_n = int(rs["n_prev_frames"]) + 1
                        if cur_n >= w_f:
                            keep_p = max(0, w_f - 1)
                            if keep_p > 0:
                                rs["k"][:, :, : keep_p * P].copy_(rs["k"][:, :, P : (keep_p + 1) * P].clone())
                                rs["v"][:, :, : keep_p * P].copy_(rs["v"][:, :, P : (keep_p + 1) * P].clone())
                            rs["n_prev_frames"] = keep_p
                        else:
                            rs["n_prev_frames"] = cur_n

                attn_out = torch.cat(out_parts, dim=1) if len(out_parts) > 1 else out_parts[0]
                h_att = attn.o_proj(attn_out.transpose(1, 2).contiguous().view(B, 1, attn.q_dim))
            elif st["kind"] == "fox":
                assert isinstance(attn, FoX2TierGQA)
                q_raw, k_raw, v_raw, u_tok = attn._project_qkvu(h_in)
                f_tok = F.softplus(-(u_tok.float() + attn.forget_bias.float().view(1, attn.n_mem_kv, 1)))
                st["f_cum"].add_(f_tok[:, :, 0])
                g_fox_p = (1.0 - torch.exp(-f_tok[:, :, 0])).clamp(0.0, 1.0)
                q_full, k_full = attn._assemble_dekker_qk(q_raw, k_raw, st["f_cum"].unsqueeze(-1), t_c, h_c, w_c)
                n_mem = int(st["n_mem_kv"])
                out_parts = []
                if "mem_groups" in st:
                    keep_cur = st["keep_cur"]
                    if f == 0:
                        keep_cur[:, :, p] = True
                    else:
                        keep_cur[:, :, p] = g_fox_p > float(ev_thr)
                    for hk in range(n_mem):
                        mg = st["mem_groups"][hk]
                        w_idx = int(mg["L_max"]) + int(mg["n_rec"]) * P + p
                        if w_idx + 2 > int(mg["k"].shape[2]):
                            mg["k"], mg["v"] = self._ensure_kv_cap(mg["k"], mg["v"], w_idx + P + 2, dekker_sentinel=True)
                        mg["k"][:, :, w_idx : w_idx + 1] = k_full[:, hk : hk + 1]
                        mg["v"][:, :, w_idx : w_idx + 1] = v_raw[:, hk : hk + 1]
                        mg["cur_p"] = p + 1
                        out_parts.append(
                            _gqa_sdpa(q_full[:, hk * G : (hk + 1) * G], mg["k"][:, :, : w_idx + 1], mg["v"][:, :, : w_idx + 1], is_causal=False)
                        )
                        if p == P - 1:
                            mg["cur_p"] = 0
                            mg["keep_q"].append(keep_cur[:, hk, :].clone())
                            tighten_now = ((f + 1) % 16) == 0
                            self._compact_mem_group(mg, n_new_frames=1, P=P, w_prot=w_prot, do_evict=True, tighten_hint=tighten_now)
                else:
                    mem_k, mem_v = st["mem_k"], st["mem_v"]
                    sw = st["sink_window"]
                    if sw is None:
                        if pos + 1 > int(mem_k.shape[2]):
                            mem_k, mem_v = self._ensure_kv_cap(mem_k, mem_v, pos + 1)
                            st["mem_k"], st["mem_v"] = mem_k, mem_v
                        mem_k[:, :, pos : pos + 1] = k_full[:, :n_mem]
                        mem_v[:, :, pos : pos + 1] = v_raw[:, :n_mem]
                        st["mem_live_tok"] = pos + 1
                        out_parts.append(_gqa_sdpa(q_full[:, : n_mem * G], mem_k[:, :, : pos + 1], mem_v[:, :, : pos + 1], is_causal=False))
                    else:
                        S_f, R_f = sw
                        base_off = (int(st["n_sink_held"]) + int(st["n_rec_held"])) * P
                        w_idx = base_off + p
                        mem_k[:, :, w_idx : w_idx + 1] = k_full[:, :n_mem]
                        mem_v[:, :, w_idx : w_idx + 1] = v_raw[:, :n_mem]
                        st["mem_live_tok"] = w_idx + 1
                        out_parts.append(_gqa_sdpa(q_full[:, : n_mem * G], mem_k[:, :, : w_idx + 1], mem_v[:, :, : w_idx + 1], is_causal=False))
                        if p == P - 1:
                            if f < S_f:
                                st["n_sink_held"] = int(st["n_sink_held"]) + 1
                            else:
                                cur_rh = int(st["n_rec_held"]) + 1
                                if cur_rh >= R_f:
                                    keep_r = max(0, R_f - 1)
                                    if keep_r > 0:
                                        s_off = S_f * P
                                        mem_k[:, :, s_off : s_off + keep_r * P].copy_(mem_k[:, :, s_off + P : s_off + (keep_r + 1) * P].clone())
                                        mem_v[:, :, s_off : s_off + keep_r * P].copy_(mem_v[:, :, s_off + P : s_off + (keep_r + 1) * P].clone())
                                    st["n_rec_held"] = keep_r
                                else:
                                    st["n_rec_held"] = cur_rh

                for r_off, rs in enumerate(st["rulers"]):
                    kv_i = n_mem + r_off
                    w_f = int(rs["w_frames"])
                    base_off = int(rs["n_prev_frames"]) * P
                    w_idx = base_off + p
                    rs["k"][:, :, w_idx : w_idx + 1] = k_full[:, kv_i : kv_i + 1]
                    rs["v"][:, :, w_idx : w_idx + 1] = v_raw[:, kv_i : kv_i + 1]
                    rs["live_tok"] = w_idx + 1
                    out_parts.append(_gqa_sdpa(q_full[:, kv_i * G : (kv_i + 1) * G], rs["k"][:, :, : w_idx + 1], rs["v"][:, :, : w_idx + 1], is_causal=False))
                    if p == P - 1:
                        cur_n = int(rs["n_prev_frames"]) + 1
                        if cur_n >= w_f:
                            keep_p = max(0, w_f - 1)
                            if keep_p > 0:
                                rs["k"][:, :, : keep_p * P].copy_(rs["k"][:, :, P : (keep_p + 1) * P].clone())
                                rs["v"][:, :, : keep_p * P].copy_(rs["v"][:, :, P : (keep_p + 1) * P].clone())
                            rs["n_prev_frames"] = keep_p
                        else:
                            rs["n_prev_frames"] = cur_n

                attn_out = torch.cat(out_parts, dim=1) if len(out_parts) > 1 else out_parts[0]
                h_att = attn.o_proj(attn_out.transpose(1, 2).contiguous().view(B, 1, attn.n_heads * attn.d_head))
            elif st["kind"] == "cope":
                assert isinstance(attn, CoPEFrame2TierGQA)
                q_f, k_f, v_f = torch.split(attn.qkv(h_in), [attn.q_dim, attn.kv_dim, attn.kv_dim], dim=-1)
                q = attn.q_norm(q_f.reshape(B, 1, attn.n_heads, attn.d_head).transpose(1, 2))
                k = attn.k_norm(k_f.reshape(B, 1, attn.n_kv_heads, attn.d_head).transpose(1, 2))
                v = v_f.reshape(B, 1, attn.n_kv_heads, attn.d_head).transpose(1, 2)
                n_mem = int(st["n_mem_kv"])
                cos_m, sin_m = attn._compute_cos_sin(t_c, h_c, w_c, disable_t=True)
                cos_r, sin_r = attn._compute_cos_sin(t_c, h_c, w_c, disable_t=False)
                q_m = _apply_rotary_interleaved(q[:, : n_mem * G], cos_m, sin_m)
                k_m = _apply_rotary_interleaved(k[:, :n_mem], cos_m, sin_m)
                v_m = v[:, :n_mem]
                q_rul = _apply_rotary_interleaved(q[:, n_mem * G :], cos_r, sin_r)
                k_rul = _apply_rotary_interleaved(k[:, n_mem:], cos_r, sin_r)

                q_cope_1 = attn.cope_q(h_in).reshape(B, 1, attn.n_mem_q, attn.d_cope).transpose(1, 2)
                k_cope_1 = attn.cope_k(h_in).reshape(B, 1, n_mem, attn.d_cope).transpose(1, 2)  # (B, n_mem, 1, d_cope)
                if p == 0:
                    st["k_cur_sum"].zero_()
                st["k_cur_sum"].add_(k_cope_1[:, :, 0, :].float())

                mem_k, mem_v = st["mem_k"], st["mem_v"]
                if pos + 1 > int(mem_k.shape[2]):
                    mem_k, mem_v = self._ensure_kv_cap(mem_k, mem_v, pos + P + 1)
                    st["mem_k"], st["mem_v"] = mem_k, mem_v
                if f + 1 > int(st["k_bar"].shape[2]):
                    old_kb = st["k_bar"]
                    new_kb = torch.zeros((B, n_mem, max(f + 8, int(old_kb.shape[2]) * 2), attn.d_cope), device=device, dtype=torch.float32)
                    new_kb[:, :, : old_kb.shape[2], :] = old_kb
                    st["k_bar"] = new_kb
                mem_k[:, :, pos : pos + 1] = k_m
                mem_v[:, :, pos : pos + 1] = v_m
                st["mem_live_tok"] = pos + 1

                q_fid_1 = torch.tensor([f], device=device, dtype=torch.long)
                k_fids_1 = torch.arange(0, f + 1, device=device, dtype=torch.long)
                bias_f, _ = attn._compute_cope_frame_bias(q_cope_1, st["k_bar"][:, :, : f + 1, :], q_fid_1, k_fids_1)
                bias_tok = bias_f.repeat_interleave(P, dim=-1)[:, :, :, : pos + 1]
                sw = st["sink_window"]
                if sw is not None:
                    S_f, R_f = sw
                    k_tok_fids = k_fids_1.repeat_interleave(P)[: pos + 1]
                    ok_sw = (k_tok_fids < S_f) | ((f - k_tok_fids) < R_f)
                    neg_inf = torch.tensor(float("-inf"), device=device, dtype=torch.float32)
                    bias_tok = torch.where(ok_sw.view(1, 1, 1, pos + 1), bias_tok, neg_inf)
                out_parts = [
                    _gqa_sdpa(q_m, mem_k[:, :, : pos + 1], mem_v[:, :, : pos + 1], is_causal=False, attn_mask=bias_tok.to(q_m.dtype))
                ]
                if p == P - 1:
                    st["k_bar"][:, :, f, :] = st["k_cur_sum"] / float(P)

                for r_off, rs in enumerate(st["rulers"]):
                    kv_i = n_mem + r_off
                    w_f = int(rs["w_frames"])
                    base_off = int(rs["n_prev_frames"]) * P
                    w_idx = base_off + p
                    rs["k"][:, :, w_idx : w_idx + 1] = k_rul[:, r_off : r_off + 1]
                    rs["v"][:, :, w_idx : w_idx + 1] = v[:, kv_i : kv_i + 1]
                    rs["live_tok"] = w_idx + 1
                    out_parts.append(_gqa_sdpa(q_rul[:, r_off * G : (r_off + 1) * G], rs["k"][:, :, : w_idx + 1], rs["v"][:, :, : w_idx + 1], is_causal=False))
                    if p == P - 1:
                        cur_n = int(rs["n_prev_frames"]) + 1
                        if cur_n >= w_f:
                            keep_p = max(0, w_f - 1)
                            if keep_p > 0:
                                rs["k"][:, :, : keep_p * P].copy_(rs["k"][:, :, P : (keep_p + 1) * P].clone())
                                rs["v"][:, :, : keep_p * P].copy_(rs["v"][:, :, P : (keep_p + 1) * P].clone())
                            rs["n_prev_frames"] = keep_p
                        else:
                            rs["n_prev_frames"] = cur_n

                attn_out = torch.cat(out_parts, dim=1) if len(out_parts) > 1 else out_parts[0]
                h_att = attn.o_proj(attn_out.transpose(1, 2).contiguous().view(B, 1, attn.q_dim))
            else:
                assert isinstance(attn, HelicalMRoPEGQA)
                q_raw, k_raw, v_raw, u_tok = attn._project_qkvu(h_in)
                ema_st: torch.Tensor = st["ema"]
                clk_st: torch.Tensor = st["clock"]
                tau_1d: torch.Tensor = st["tau"]
                kap_1d: torch.Tensor = st["kappa"]
                flr_1d: torch.Tensor = st["floors"]
                nu_buf: torch.Tensor = st["nu_buf"]
                u_buf: torch.Tensor = st["u_buf"]

                u_p = F.normalize(u_tok.reshape(B, attn.n_kv_heads, attn.d_gate).float(), p=2.0, dim=-1, eps=1e-8)
                s_prev_p = ema_st[:, :, p, :]
                s_norm_p = torch.sqrt(s_prev_p.pow(2).sum(dim=-1) + 1e-6)
                cos_p = (u_p * s_prev_p).sum(dim=-1) / s_norm_p
                nu_p = (1.0 - cos_p).clamp(min=0.0, max=2.0)
                g_p = flr_1d + (1.0 - flr_1d) * torch.tanh(kap_1d * F.relu(nu_p - tau_1d))
                nu_buf[:, :, p] = nu_p
                u_buf[:, :, p, :] = u_p

                key_jac_bias_1: Optional[torch.Tensor] = None
                jac_betas_1 = st["jac_betas"]
                if jac_betas_1 is not None:
                    key_jac_bias_1 = jac_betas_1 * torch.log(g_p.unsqueeze(-1).clamp(min=0.0) + attn.jacobian_eps_buf)

                q_full, k_full, v_in, v_trig = attn._assemble_dekker_qk_and_rotate_v(
                    q_raw,
                    k_raw,
                    v_raw,
                    clk_st.unsqueeze(-1),
                    h_c,
                    w_c,
                    token_positions=pos_t,
                    key_jacobian_bias=key_jac_bias_1,
                )

                n_mem = int(st["n_mem_kv"])
                keep_cur = st["keep_cur"]
                if do_evict and keep_cur is not None:
                    assert ev_thr is not None
                    if f == 0:
                        keep_cur[:, :, p] = True
                    else:
                        keep_cur[:, :, p] = g_p[:, :n_mem] > float(ev_thr)

                out_parts = []
                for hk in range(n_mem):
                    mg = st["mem_groups"][hk]
                    w_idx = int(mg["L_max"]) + int(mg["n_rec"]) * P + p
                    if w_idx + 2 > int(mg["k"].shape[2]):
                        mg["k"], mg["v"] = self._ensure_kv_cap(
                            mg["k"], mg["v"], w_idx + P + 2, dekker_sentinel=True, sentinel_idx=int(mg.get("sentinel_idx", -3))
                        )
                    mg["k"][:, :, w_idx : w_idx + 1] = k_full[:, hk : hk + 1]
                    mg["v"][:, :, w_idx : w_idx + 1] = v_in[:, hk : hk + 1]
                    mg["cur_p"] = p + 1
                    # ZERO MASK, ZERO torch.cat, ZERO .item() syncs for BOTH B==1 AND ragged B>1 (Dekker -2048 sentinel)!
                    out_parts.append(
                        _gqa_sdpa(
                            q_full[:, hk * G : (hk + 1) * G],
                            mg["k"][:, :, : w_idx + 1],
                            mg["v"][:, :, : w_idx + 1],
                            is_causal=False,
                        )
                    )
                    if p == P - 1:
                        mg["cur_p"] = 0
                        if do_evict and keep_cur is not None:
                            mg["keep_q"].append(keep_cur[:, hk, :].clone())
                        else:
                            mg["keep_q"].append(torch.ones((B, P), device=device, dtype=torch.bool))
                        # Tighten L_max_hint only every 16 frames (zero sync across 15/16 frames!)
                        tighten_now = bool(do_evict) and (((f + 1) % 16) == 0)
                        self._compact_mem_group(
                            mg, n_new_frames=1, P=P, w_prot=w_prot, do_evict=do_evict, tighten_hint=tighten_now
                        )

                for r_off, rs in enumerate(st["rulers"]):
                    kv_i = n_mem + r_off
                    w_f = int(rs["w_frames"])
                    base_off = int(rs["n_prev_frames"]) * P
                    w_idx = base_off + p
                    rs["k"][:, :, w_idx : w_idx + 1] = k_full[:, kv_i : kv_i + 1]
                    rs["v"][:, :, w_idx : w_idx + 1] = v_in[:, kv_i : kv_i + 1]
                    rs["live_tok"] = w_idx + 1
                    out_parts.append(
                        _gqa_sdpa(
                            q_full[:, kv_i * G : (kv_i + 1) * G],
                            rs["k"][:, :, : w_idx + 1],
                            rs["v"][:, :, : w_idx + 1],
                            is_causal=False,
                        )
                    )
                    if p == P - 1:
                        cur_n = int(rs["n_prev_frames"]) + 1
                        if cur_n >= w_f:
                            keep_p = max(0, w_f - 1)
                            if keep_p > 0:
                                rs["k"][:, :, : keep_p * P].copy_(rs["k"][:, :, P : (keep_p + 1) * P].clone())
                                rs["v"][:, :, : keep_p * P].copy_(rs["v"][:, :, P : (keep_p + 1) * P].clone())
                            rs["n_prev_frames"] = keep_p
                        else:
                            rs["n_prev_frames"] = cur_n

                attn_out = torch.cat(out_parts, dim=1) if len(out_parts) > 1 else out_parts[0]
                attn_out = attn._unrotate_attn_out(attn_out, v_trig)
                h_att = attn.o_proj(attn_out.transpose(1, 2).contiguous().view(B, 1, attn.n_heads * attn.d_head))

                if p == P - 1:
                    ex_f = F.relu(nu_buf - tau_1d.unsqueeze(-1))
                    if attn.slot_pool_mode == "mean":
                        eff_f = ex_f.mean(dim=-1)
                    elif attn.slot_pool_mode == "lse":
                        eff_f = (F.softmax(attn.slot_lse_beta * ex_f, dim=-1) * ex_f).sum(dim=-1)
                    elif attn.slot_pool_mode == "multiscale_bg":
                        z_f = attn.slot_lse_beta * ex_f
                        m_f = z_f.max(dim=-1, keepdim=True).values
                        w_f_b = torch.exp(z_f - m_f) - torch.exp(-m_f)
                        eff_f = (w_f_b * ex_f).sum(dim=-1) / (w_f_b.sum(dim=-1) + 1e-6)
                    else:
                        eps_rms = 1e-4
                        nu_f = torch.sqrt(nu_buf.pow(2).mean(dim=-1) + eps_rms * eps_rms) - eps_rms
                        eff_f = F.relu(nu_f - tau_1d)
                    g_frame_f = flr_1d + (1.0 - flr_1d) * torch.tanh(kap_1d * eff_f)
                    if attn.wallclock_t_coord:
                        clk_st.add_(1.0)
                    else:
                        clk_st.add_(g_frame_f)
                    gam: torch.Tensor = st["gammas"]
                    ema_st.mul_(gam).add_(u_buf * (1.0 - gam))

            xt = xt + h_att
            xt = xt + blk.mlp(blk.norm2(xt))

        if p == P - 1:
            cache["n_frames_seen"] = max(int(cache["n_frames_seen"]), f + 1)
            if pcd_evict:
                cache["pcd_prev_f"].copy_(cache["pcd_cur_f"])
        return self.lm_head(self.final_norm(xt))[:, 0, :]

    @torch.no_grad()
    def generate_frames_compacted(
        self,
        prompt_tokens: torch.Tensor,
        prompt_frames: int,
        gen_frames: int,
        grid_hw: Optional[Tuple[int, int]] = None,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        evict_protect_recent_frames: int = 0,
        prefill_chunk_frames: int = 32,
        return_logits: bool = False,
        return_stats: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: Optional[torch.Generator] = None,
        episode_seeds: Optional[List[int]] = None,
        action_cond: Optional[torch.Tensor] = None,
        patch_change_evict: bool = False,
    ) -> Tuple[Any, ...]:
        """Production physically compacted sparse-KV autoregressive frame generator.

        Bit/numerically identical (`< 1e-4` logits, `100%` identical tokens) to masked
        `generate_frames_cached()` & dense `forward()`, while physically discarding evicted tokens
        in-place, using `O(W * P)` rolling ruler buffers, and running zero-mask FlashDecoding.
        """
        ghw = grid_hw or self.grid_hw
        P = ghw[0] * ghw[1]
        B = int(prompt_tokens.shape[0])
        device = prompt_tokens.device
        pf = int(prompt_frames)
        gf = int(gen_frames)

        last_logits, cache = self.prefill_compacted_cache(
            prompt_tokens=prompt_tokens,
            prompt_frames=pf,
            grid_hw=ghw,
            sink_window_frames=sink_window_frames,
            evict_gate_threshold=evict_gate_threshold,
            evict_protect_recent_frames=evict_protect_recent_frames,
            prefill_chunk_frames=prefill_chunk_frames,
            gen_frames_hint=gf,
            action_cond=action_cond,
            patch_change_evict=patch_change_evict,
        )

        ep_gens: Optional[List[torch.Generator]] = None
        if episode_seeds is not None:
            if len(episode_seeds) != B:
                raise ValueError(f"len(episode_seeds)={len(episode_seeds)} != batch size B={B}")
            ep_gens = [torch.Generator(device=device).manual_seed(int(s)) for s in episode_seeds]

        def _sample_rows(p_mat: torch.Tensor) -> torch.Tensor:
            if ep_gens is not None:
                return torch.cat(
                    [torch.multinomial(p_mat[bi : bi + 1], num_samples=1, generator=ep_gens[bi]) for bi in range(B)],
                    dim=0,
                ).squeeze(-1)
            return torch.multinomial(p_mat, num_samples=1, generator=generator).squeeze(-1)

        def _pick_next(step_logits: torch.Tensor) -> torch.Tensor:
            if temperature <= 0.0:
                return step_logits.argmax(dim=-1)
            probs = F.softmax(step_logits.float() / float(temperature), dim=-1)
            if top_p < 1.0:
                sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum_p = torch.cumsum(sorted_p, dim=-1)
                remove = (cum_p - sorted_p) > float(top_p)
                sorted_p = sorted_p.masked_fill(remove, 0.0)
                sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                sampled_rel = _sample_rows(sorted_p)
                return sorted_idx.gather(-1, sampled_rel.unsqueeze(-1)).squeeze(-1)
            return _sample_rows(probs)

        next_tok = _pick_next(last_logits)
        gen_out = torch.empty((B, gf * P), device=device, dtype=torch.long)
        logits_out: Optional[torch.Tensor] = (
            torch.empty((B, gf * P, self.vocab_size), device=device, dtype=last_logits.dtype) if return_logits else None
        )

        for f in range(pf, pf + gf):
            for p in range(P):
                gen_idx = (f - pf) * P + p
                gen_out[:, gen_idx] = next_tok
                if logits_out is not None:
                    logits_out[:, gen_idx, :] = last_logits
                if gen_idx == gf * P - 1:
                    break
                last_logits = self.decode_step_compacted(next_tok, f=f, p=p, cache=cache)
                next_tok = _pick_next(last_logits)

        out_tokens = gen_out.view(B, gf, P)
        if return_stats:
            return out_tokens, logits_out, self.kv_cache_stats(cache)
        return out_tokens, logits_out


def gaussian_ssim_11x11(
    pred: torch.Tensor,
    gt: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Canonical Wang et al. (2004) `11x11` Gaussian-windowed local SSIM (`data_range = 1.0`).

    Args:
        pred, gt: `(..., C, H, W)` float tensors in `[0, 1]`.

    Returns:
        `(...)` float32 per-frame local SSIM tensor in `[-1, 1]` (`1.0` iff `pred == gt`).
    """
    lead_shape = pred.shape[:-3]
    C, H, W = pred.shape[-3:]
    x = pred.reshape(-1, C, H, W).float()
    y = gt.reshape(-1, C, H, W).float()
    coords = torch.arange(window_size, device=x.device, dtype=torch.float32) - (window_size - 1) / 2.0
    g1 = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g1 = g1 / g1.sum()
    win = (g1.unsqueeze(1) * g1.unsqueeze(0)).view(1, 1, window_size, window_size).repeat(C, 1, 1, 1)

    mu_x = F.conv2d(x, win, groups=C)
    mu_y = F.conv2d(y, win, groups=C)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sig_x2 = (F.conv2d(x * x, win, groups=C) - mu_x2).clamp(min=0.0)
    sig_y2 = (F.conv2d(y * y, win, groups=C) - mu_y2).clamp(min=0.0)
    sig_xy = F.conv2d(x * y, win, groups=C) - mu_xy

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2))
    return ssim_map.mean(dim=(1, 2, 3)).view(lead_shape)


def sobel_sharpness(imgs: torch.Tensor) -> torch.Tensor:
    """Mean luminance Sobel edge-gradient magnitude per frame (`(..., C, H, W)` -> `(...)`)."""
    lead_shape = imgs.shape[:-3]
    C, H, W = imgs.shape[-3:]
    x = imgs.reshape(-1, C, H, W).float()
    lum = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]) if C == 3 else x.mean(dim=1, keepdim=True)
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=x.device).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(lum, kx)
    gy = F.conv2d(lum, ky)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-12)
    return mag.mean(dim=(1, 2, 3)).view(lead_shape)


def strict_mid_reexp_mask(
    clips: torch.Tensor,
    n_frames: int,
    patches_per_frame: int = 64,
    min_gap: int = 24,
    exclude_sink_frames: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strict non-sink, non-flicker `Mid-ReExp` (`>= min_gap`) and `Non-ReExp Changed` masks.

    Matches Stage 4B identically: a token `(f, p)` is `Mid-ReExp` iff it changed vs `f-1` AND `f-2`
    (excluding 1-frame A-B-A flicker) AND previously appeared in strictly non-sink frames
    `[exclude_sink_frames, f - min_gap)`. Prevents `Sink(2)+W` from cheating via frames `0, 1`!
    """
    N = clips.shape[0]
    cf = clips.view(N, n_frames, patches_per_frame)
    mid_m = torch.zeros((N, n_frames, patches_per_frame), dtype=torch.bool)
    ch_m = torch.zeros((N, n_frames, patches_per_frame), dtype=torch.bool)
    ch_m[:, 1:, :] = cf[:, 1:, :] != cf[:, :-1, :]
    start_f = max(min_gap + exclude_sink_frames + 1, 2)
    for f in range(start_f, n_frames):
        cur = cf[:, f, :]
        prev1 = cf[:, f - 1, :]
        prev2 = cf[:, f - 2, :]
        earlier = cf[:, exclude_sink_frames : f - min_gap, :]
        mid_m[:, f, :] = (cur != prev1) & (cur != prev2) & (earlier == cur.unsqueeze(1)).any(dim=1)
    return mid_m, ch_m & (~mid_m)


def strict_distant_only_reexp_mask(
    clips: torch.Tensor,
    n_frames: int,
    patches_per_frame: int = 64,
    min_gap: int = 24,
    exclude_sink_frames: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Restricted distant-only re-exposure mask (closes recent-window and sink-copy loophole).

    A token `(f, p)` is marked `distant_only` iff:
      1. `cur != prev1` and `cur != prev2` (no 1-frame A-B-A flicker),
      2. `cur` previously appeared in `[exclude_sink_frames, f - min_gap)` (distant non-sink memory),
      3. `cur` NEVER appeared in the entire recent window `[f - min_gap, f)` (closing local-ruler copy), AND
      4. `cur` NEVER appeared in the sink frames `[0, exclude_sink_frames)` (closing sink copy).
    """
    N = clips.shape[0]
    cf = clips.view(N, n_frames, patches_per_frame)
    dist_m = torch.zeros((N, n_frames, patches_per_frame), dtype=torch.bool)
    ch_m = torch.zeros((N, n_frames, patches_per_frame), dtype=torch.bool)
    ch_m[:, 1:, :] = cf[:, 1:, :] != cf[:, :-1, :]
    start_f = max(min_gap + exclude_sink_frames + 1, 2)
    for f in range(start_f, n_frames):
        cur = cf[:, f, :]
        prev1 = cf[:, f - 1, :]
        prev2 = cf[:, f - 2, :]
        earlier = cf[:, exclude_sink_frames : f - min_gap, :]
        recent = cf[:, f - min_gap : f, :]
        in_earlier = (earlier == cur.unsqueeze(1)).any(dim=1)
        in_recent = (recent == cur.unsqueeze(1)).any(dim=1)
        if exclude_sink_frames > 0:
            sinks = cf[:, :exclude_sink_frames, :]
            in_sink = (sinks == cur.unsqueeze(1)).any(dim=1)
        else:
            in_sink = torch.zeros_like(in_earlier)
        dist_m[:, f, :] = (cur != prev1) & (cur != prev2) & in_earlier & (~in_recent) & (~in_sink)
    return dist_m, ch_m & (~dist_m)


@torch.no_grad()
def audit_removed_attention_mass(
    model: VideoWorldModel,
    idx: torch.Tensor,
    n_frames: int,
    evict_gate_threshold: float = 0.05,
    evict_protect_recent_frames: int = 0,
    grid_hw: Optional[Tuple[int, int]] = None,
    action_cond: Optional[torch.Tensor] = None,
    query_frame_stride: int = 4,
    query_patch_stride: int = 1,
    query_chunk_size: int = 256,
) -> Dict[str, Any]:
    """Exact single-head audit of removed softmax mass `alpha` and output perturbation bound.

    For each layer's archive KV heads (`HelicalMRoPEGQA` or `FoX2TierGQA`), computes exact dense
    softmax weights across sampled query positions `(f, p)` (default `query_patch_stride=1` covers
    ALL `P = H_p * W_p` spatial patches with zero column aliasing, chunked by `query_chunk_size`
    for bounded VRAM), measures removed attention mass `alpha = sum_{j in evicted} a_{ij}`,
    empirical `||y - y_kept||_2`, the exact analytical bound `2 * alpha * max_j ||v_j||_2`, and
    motion-stratified `alpha` for changed vs. static query patches.
    """
    ghw = grid_hw or model.grid_hw
    H_p, W_p = ghw
    P = H_p * W_p
    B, T = idx.shape
    device = idx.device
    assert T == n_frames * P, f"Expected T={n_frames * P}, got {T}"

    x = model.tok_emb(idx)
    if action_cond is not None:
        assert model.act_proj is not None
        a_emb = model.act_proj(action_cond[:, :n_frames, :].to(dtype=x.dtype))
        a_rep = a_emb.repeat_interleave(P, dim=1)
        a_next = (
            model.act_proj(action_cond[:, n_frames : n_frames + 1, :].to(dtype=x.dtype))
            if action_cond.shape[1] > n_frames
            else torch.zeros_like(a_emb[:, :1, :])
        )
        x = x + torch.cat([a_rep[:, 1:, :], a_next], dim=1)

    tok_fid = torch.arange(n_frames, device=device, dtype=torch.long).repeat_interleave(P)
    q_frames = list(range(max(2, query_frame_stride), n_frames, max(1, query_frame_stride)))
    if not q_frames:
        q_frames = [max(1, n_frames - 1)]
    q_patches = list(range(0, P, max(1, query_patch_stride)))
    q_idx = torch.tensor([f * P + p for f in q_frames for p in q_patches], device=device, dtype=torch.long)
    Q_s = int(q_idx.numel())
    unique_rows = sorted({int(p // W_p) for p in q_patches})
    unique_cols = sorted({int(p % W_p) for p in q_patches})

    # Per-(clip, query_pos) motion indicator: did token at query position change vs previous frame?
    idx_f = idx.view(B, n_frames, P)
    tok_changed = torch.zeros((B, n_frames, P), device=device, dtype=torch.bool)
    if n_frames > 1:
        tok_changed[:, 1:, :] = idx_f[:, 1:, :] != idx_f[:, :-1, :]
    q_changed = tok_changed.view(B, T)[:, q_idx]  # (B, Q_s) bool

    t_pos = torch.arange(n_frames, device=device, dtype=torch.float32).repeat_interleave(P)
    h_pos = torch.arange(H_p, device=device, dtype=torch.float32).repeat_interleave(W_p).repeat(n_frames)
    w_pos = torch.arange(W_p, device=device, dtype=torch.float32).repeat(H_p).repeat(n_frames)
    vis_evictable = torch.zeros((T,), device=device, dtype=torch.bool)
    if n_frames > 1:
        vis_evictable[P:T] = True

    k_idx = torch.arange(T, device=device, dtype=torch.long)
    q_chunk = max(1, int(query_chunk_size))

    all_alphas: List[torch.Tensor] = []
    all_alphas_chg: List[torch.Tensor] = []
    all_alphas_sta: List[torch.Tensor] = []
    all_errs: List[torch.Tensor] = []
    all_bounds: List[torch.Tensor] = []
    per_layer: List[Dict[str, float]] = []
    max_bound_violation = 0.0

    for li, blk in enumerate(model.blocks):
        h_in = blk.norm1(x)
        attn = blk.attn
        if isinstance(attn, HelicalMRoPEGQA):
            q_raw, k_raw, v_raw, u_tok = attn._project_qkvu(h_in)
            g_frame, _, g_patch = attn._compute_frame_ticks(
                u_tok, n_frames, ghw, prev_ema=None, return_patch_g=attn.ar_raster_causal
            )
            if attn.wallclock_t_coord:
                c_clock = t_pos.view(1, 1, T).expand(B, attn.n_kv_heads, T)
                g_mass = g_patch if (attn.ar_raster_causal and g_patch is not None) else g_frame.repeat_interleave(P, dim=-1)
            elif attn.ar_raster_causal:
                zero_pad = torch.zeros_like(g_frame[:, :, :1])
                c_frame_lag = torch.cumsum(torch.cat([zero_pad, g_frame[:, :, :-1]], dim=-1), dim=-1)
                c_clock = c_frame_lag.repeat_interleave(P, dim=-1)
                assert g_patch is not None
                g_mass = g_patch
            else:
                c_clock = torch.cumsum(g_frame, dim=-1).repeat_interleave(P, dim=-1)
                g_mass = g_frame.repeat_interleave(P, dim=-1)
            jac_bias = (
                attn.get_jacobian_betas().view(1, attn.n_kv_heads, 1) * torch.log(g_mass.clamp(min=0.0) + attn.jacobian_eps_buf)
                if attn.enable_jacobian
                else None
            )
            tok_pos = torch.arange(T, device=device)
            q_full, k_full, v_in, _ = attn._assemble_dekker_qk_and_rotate_v(
                q_raw, k_raw, v_raw, c_clock, h_pos, w_pos, token_positions=tok_pos, key_jacobian_bias=jac_bias
            )
            n_rul = len(attn.ruler_window_tuple) if (attn.ruler_window_tuple is not None and attn.has_ruler_group) else 0
            n_mem_kv = attn.n_kv_heads - n_rul
            G = attn.gqa_groups
            g_ev = g_mass[:, :n_mem_kv, :]
            d_head = attn.d_head
        elif isinstance(attn, FoX2TierGQA):
            q_raw, k_raw, v_in, u_forget = attn._project_qkvu(h_in)
            f_tok = F.softplus(-(u_forget.float() + attn.forget_bias.float().view(1, attn.n_mem_kv, 1)))
            f_cum = torch.cumsum(f_tok, dim=-1)
            q_full, k_full = attn._assemble_dekker_qk(q_raw, k_raw, f_cum, t_pos, h_pos, w_pos)
            n_mem_kv = attn.n_mem_kv
            G = attn.gqa_groups
            g_ev = (1.0 - torch.exp(-f_tok)).clamp(0.0, 1.0)
            d_head = attn.d_head
        else:
            x, _ = blk(x, n_frames=n_frames, grid_hw=ghw)
            continue

        ev_tok = (g_ev <= float(evict_gate_threshold)) & vis_evictable.view(1, 1, T)  # (B, n_mem_kv, T)
        ev_tok_hq = ev_tok.repeat_interleave(G, dim=1)  # (B, Hq_mem, T)
        k_mem = k_full[:, :n_mem_kv].repeat_interleave(G, dim=1).float()  # (B, Hq_mem, T, D)
        v_mem = v_in[:, :n_mem_kv].repeat_interleave(G, dim=1).float()  # (B, Hq_mem, T, D)
        v_norms = torch.linalg.norm(v_mem, dim=-1)  # (B, Hq_mem, T)
        v_runmax_all = torch.cummax(v_norms, dim=-1).values  # (B, Hq_mem, T)
        scale_inv = 1.0 / math.sqrt(float(d_head))
        Hq_mem = n_mem_kv * G

        layer_alphas: List[torch.Tensor] = []
        layer_errs: List[torch.Tensor] = []
        layer_bounds: List[torch.Tensor] = []
        layer_chg: List[torch.Tensor] = []
        layer_sta: List[torch.Tensor] = []

        for q0 in range(0, Q_s, q_chunk):
            q1 = min(Q_s, q0 + q_chunk)
            qi_c = q_idx[q0:q1]
            Qc = int(qi_c.numel())
            q_sel = q_full[:, :Hq_mem, qi_c, :].float()  # (B, Hq_mem, Qc, D)
            scores = torch.matmul(q_sel, k_mem.transpose(-2, -1)) * scale_inv
            causal_sub = qi_c.unsqueeze(1) >= k_idx.unsqueeze(0)  # (Qc, T)
            strict_past_sub = (tok_fid[qi_c].unsqueeze(1) - tok_fid.unsqueeze(0)) > int(evict_protect_recent_frames)
            ev_sub = ev_tok_hq.unsqueeze(2) & strict_past_sub.view(1, 1, Qc, T) & causal_sub.view(1, 1, Qc, T)

            scores_dense = scores.masked_fill(~causal_sub.view(1, 1, Qc, T), float("-inf"))
            probs_dense = F.softmax(scores_dense, dim=-1)
            alpha_c = (probs_dense * ev_sub.to(probs_dense.dtype)).sum(dim=-1)  # (B, Hq_mem, Qc)

            scores_kept = scores_dense.masked_fill(ev_sub, float("-inf"))
            probs_kept = F.softmax(scores_kept, dim=-1)
            y_dense = torch.matmul(probs_dense, v_mem)
            y_kept = torch.matmul(probs_kept, v_mem)
            emp_err_c = torch.linalg.norm(y_dense - y_kept, dim=-1)

            bound_c = 2.0 * alpha_c * v_runmax_all[:, :, qi_c]
            viol = float((emp_err_c - bound_c).max().item())
            max_bound_violation = max(max_bound_violation, viol)

            qc_m = q_changed[:, q0:q1].unsqueeze(1).expand(B, Hq_mem, Qc)
            layer_alphas.append(alpha_c.reshape(-1).cpu())
            layer_errs.append(emp_err_c.reshape(-1).cpu())
            layer_bounds.append(bound_c.reshape(-1).cpu())
            if qc_m.any():
                layer_chg.append(alpha_c[qc_m].cpu())
            if (~qc_m).any():
                layer_sta.append(alpha_c[~qc_m].cpu())

        af = torch.cat(layer_alphas)
        ef = torch.cat(layer_errs)
        bf = torch.cat(layer_bounds)
        all_alphas.append(af)
        all_errs.append(ef)
        all_bounds.append(bf)
        if layer_chg:
            all_alphas_chg.append(torch.cat(layer_chg))
        if layer_sta:
            all_alphas_sta.append(torch.cat(layer_sta))
        qs = torch.quantile(af, torch.tensor([0.50, 0.90, 0.95, 0.99])).tolist()
        per_layer.append(
            {
                "layer": li,
                "evict_frac": round(float(ev_tok.float().mean().item()), 4),
                "alpha_mean": round(float(af.mean().item()), 6),
                "alpha_p50": round(float(qs[0]), 6),
                "alpha_p90": round(float(qs[1]), 6),
                "alpha_p95": round(float(qs[2]), 6),
                "alpha_p99": round(float(qs[3]), 6),
                "alpha_max": round(float(af.max().item()), 6),
                "emp_err_mean": round(float(ef.mean().item()), 6),
                "bound_mean": round(float(bf.mean().item()), 6),
            }
        )
        # Advance hidden state with dense forward so layer inputs match dense trajectory
        x, _ = blk(x, n_frames=n_frames, grid_hw=ghw)

    def _summarize_alpha(tensors: List[torch.Tensor]) -> Dict[str, Any]:
        if not tensors:
            return {"n_samples": 0}
        cat = torch.cat(tensors)
        qq = torch.quantile(cat, torch.tensor([0.50, 0.90, 0.95, 0.99])).tolist()
        return {
            "n_samples": int(cat.numel()),
            "alpha_mean": round(float(cat.mean().item()), 6),
            "alpha_p50": round(float(qq[0]), 6),
            "alpha_p90": round(float(qq[1]), 6),
            "alpha_p95": round(float(qq[2]), 6),
            "alpha_p99": round(float(qq[3]), 6),
            "alpha_max": round(float(cat.max().item()), 6),
        }

    cat_a = torch.cat(all_alphas) if all_alphas else torch.zeros(1)
    cat_e = torch.cat(all_errs) if all_errs else torch.zeros(1)
    cat_b = torch.cat(all_bounds) if all_bounds else torch.zeros(1)
    gqs = torch.quantile(cat_a, torch.tensor([0.50, 0.90, 0.95, 0.99])).tolist()
    return {
        "n_samples": int(cat_a.numel()),
        "spatial_coverage": {
            "grid_hw": [H_p, W_p],
            "unique_patches": len(q_patches),
            "unique_rows": len(unique_rows),
            "unique_cols": len(unique_cols),
            "n_query_frames": len(q_frames),
        },
        "alpha_mean": round(float(cat_a.mean().item()), 6),
        "alpha_p50": round(float(gqs[0]), 6),
        "alpha_p90": round(float(gqs[1]), 6),
        "alpha_p95": round(float(gqs[2]), 6),
        "alpha_p99": round(float(gqs[3]), 6),
        "alpha_max": round(float(cat_a.max().item()), 6),
        "changed_query_alpha": _summarize_alpha(all_alphas_chg),
        "static_query_alpha": _summarize_alpha(all_alphas_sta),
        "emp_err_mean": round(float(cat_e.mean().item()), 6),
        "emp_err_p95": round(float(torch.quantile(cat_e, 0.95).item()), 6),
        "emp_err_max": round(float(cat_e.max().item()), 6),
        "bound_mean": round(float(cat_b.mean().item()), 6),
        "max_bound_violation": round(max_bound_violation, 8),
        "per_layer": per_layer,
    }
