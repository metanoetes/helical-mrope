"""2D+T Multimodal RoPE & Helical M-RoPE attention arms for the local M1 kill-gate."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tasks import GRID_H, GRID_W, PATCHES_PER_FRAME

ALL_ARMS: Tuple[str, ...] = (
    "standard_mrope",
    "videorope_lowfreq",
    "hope_hybrid_t",
    "temporal_fox",
    "helical_gate_thw",
    "helical_mrope_frame_qk",
    "helical_mrope_frame_tslicev",
    "helical_mrope_frame_fullv",
    "helical_mrope_slot_fullv",
    "jacobian_helical_frame_qk",
    "jacobian_helical_frame_tslicev",
)


def parallel_ema_scan(u: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """Exact O(log T) Kogge-Stone associative parallel prefix scan for causal linear EMA.

    Computes S_t = gamma * S_{t-1} + (1 - gamma) * u_t with S_{-1} = 0 along dim=-2.

    Args:
        u: (..., T, D) projected input vectors.
        gamma: broadcastable to (..., 1, 1) decay factor in (0, 1).
    """
    T = u.shape[-2]
    s = (1.0 - gamma) * u
    a = gamma.expand(*u.shape[:-1], 1)

    step = 1
    while step < T:
        s_prev = s[..., :-step, :]
        a_prev = a[..., :-step, :]
        s_hi = a[..., step:, :] * s_prev + s[..., step:, :]
        a_hi = a[..., step:, :] * a_prev
        s = torch.cat([s[..., :step, :], s_hi], dim=-2)
        a = torch.cat([a[..., :step, :], a_hi], dim=-2)
        step <<= 1
    return s


def sequential_ema_reference(u: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """O(T) step-by-step reference implementation for unit testing."""
    T = u.shape[-2]
    s_prev = torch.zeros_like(u[..., 0, :])
    g = gamma.squeeze(-2)  # (..., 1)
    outs = []
    for t in range(T):
        s_prev = g * s_prev + (1.0 - g) * u[..., t, :]
        outs.append(s_prev)
    return torch.stack(outs, dim=-2)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 2D planar rotations R(phi) across paired last-dimension channels."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack([out_even, out_odd], dim=-1).flatten(-2)


def build_2dt_coords(
    n_frames: int,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
    grid_h: int = GRID_H,
    grid_w: int = GRID_W,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build deterministic (t_pos, h_pos, w_pos) of shape (seq_len,) for `n_frames` + text query tail.

    - Visual patches in frame f at (r, c) receive (f, r, c).
    - Text query tokens after visual frames receive VRoPE-style frame-centered spatial coords
      ((grid_h - 1)/2, (grid_w - 1)/2) and t = n_frames + q_idx.
    """
    p = grid_h * grid_w
    vis_len = n_frames * p
    tail_len = seq_len - vis_len
    assert tail_len >= 0

    f_idx = torch.arange(n_frames, device=device, dtype=dtype).repeat_interleave(p)
    r_grid = torch.arange(grid_h, device=device, dtype=dtype).repeat_interleave(grid_w)
    c_grid = torch.arange(grid_w, device=device, dtype=dtype).repeat(grid_h)
    h_vis = r_grid.repeat(n_frames)
    w_vis = c_grid.repeat(n_frames)

    if tail_len == 0:
        return f_idx, h_vis, w_vis

    t_tail = n_frames + torch.arange(tail_len, device=device, dtype=dtype)
    h_tail = torch.full((tail_len,), 0.5 * (grid_h - 1), device=device, dtype=dtype)
    w_tail = torch.full((tail_len,), 0.5 * (grid_w - 1), device=device, dtype=dtype)
    return (
        torch.cat([f_idx, t_tail], dim=0),
        torch.cat([h_vis, h_tail], dim=0),
        torch.cat([w_vis, w_tail], dim=0),
    )


def flash_spiral_sdpa(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    clock: torch.Tensor,
    lambdas: torch.Tensor,
    key_bias: Optional[torch.Tensor] = None,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """100% unmodified is_causal=True SDPA with exact `-lambda_h * (C_m - C_n) + key_bias_n`."""
    B, H, T, D = q_rot.shape
    D_aug = D + 2
    scale_fix = math.sqrt(D_aug / D)
    s = D_aug ** 0.25  # s^2 / sqrt(D_aug) == 1.0

    lam = lambdas.view(1, H, 1, 1)
    c = clock.unsqueeze(-1)
    ones = torch.full_like(c, s)
    k_coord = lam * c
    if key_bias is not None:
        k_coord = k_coord + key_bias.unsqueeze(-1)

    q_aug = torch.cat([q_rot * scale_fix, -lam * c * s, ones], dim=-1)
    k_aug = torch.cat([k_rot, ones, k_coord * s], dim=-1)
    v_pad = F.pad(v_rot, (0, 2), value=0.0)

    if attn_mask is None:
        out_aug = F.scaled_dot_product_attention(q_aug, k_aug, v_pad, is_causal=True)
    else:
        out_aug = F.scaled_dot_product_attention(q_aug, k_aug, v_pad, attn_mask=attn_mask, is_causal=False)
    return out_aug[..., :D]


def build_causal_kv_eviction_mask(
    g_frame: torch.Tensor,
    n_frames: int,
    seq_len: int,
    threshold: float,
    patches_per_frame: int = PATCHES_PER_FRAME,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build exact streaming causal whole-frame KV eviction mask `(B, 1, T, T)` (True = attend).

    Any visual frame `f >= 1` with `max_h g_{f, h} <= threshold` is discarded after frame `f`
    completes (so tokens within frame `f` still see frame `f`, while strictly later frames `f' > f`
    and query tail tokens cannot attend to evicted frame `f`). Frame 0 is never evicted.
    Returns `(allowed_mask, retention_frac)`.
    """
    B = g_frame.shape[0]
    device = g_frame.device
    vis_len = n_frames * patches_per_frame
    g_max = g_frame.max(dim=1).values  # (B, F)
    evicted_frame = g_max <= float(threshold)
    evicted_frame[:, 0] = False  # never evict initial frame
    retention_frac = (1.0 - evicted_frame.float().mean()).detach()

    # Token -> frame_id (query tail gets frame_id = n_frames > all visual frames)
    tok_fid = torch.full((seq_len,), n_frames, device=device, dtype=torch.long)
    tok_fid[:vis_len] = torch.arange(n_frames, device=device).repeat_interleave(patches_per_frame)

    evicted_tok = torch.zeros((B, seq_len), device=device, dtype=torch.bool)
    evicted_tok[:, :vis_len] = evicted_frame.repeat_interleave(patches_per_frame, dim=1)

    idx = torch.arange(seq_len, device=device)
    causal = (idx.unsqueeze(1) >= idx.unsqueeze(0)).unsqueeze(0).unsqueeze(0)  # (1, 1, T, T)
    strictly_past_frame = (tok_fid.unsqueeze(1) > tok_fid.unsqueeze(0)).unsqueeze(0).unsqueeze(0)  # (1, 1, T, T)
    evicted_key = evicted_tok.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T)
    blocked = evicted_key & strictly_past_frame
    allowed = causal & (~blocked)
    return allowed, retention_frac


class SlotEMANoveltyGate(nn.Module):
    """Per-head causal per-spatial-slot EMA novelty gate over video frames (or 1D tokens).

    For video frames (B, F, P, d_model):
      - Projects each patch to unit vector u_{f, p, h} in R^{d_gate}.
      - Runs causal linear EMA along frame axis f independently per spatial slot p:
          S_{f, p, h} = gamma_h * S_{f-1, p, h} + (1 - gamma_h) * u_{f, p, h}
      - Computes smooth per-slot cosine novelty nu_{f, p, h} = clip(1 - cos(u, S_{f-1}), 0, 2).
      - If `pool_frames=True` (canonical frame-level Helical M-RoPE): pools via smooth RMS
        across spatial slots p in frame f -> single scalar g_{f, h} per frame, preserving
        intra-frame Delta C == 0 and global causal monotonicity C_m >= C_n.
      - If `pool_frames=False` (per-slot ablation): outputs g_{f, p, h} per spatial slot.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_gate: int = 16,
        max_gamma: float = 0.88,
        pool_frames: bool = True,
        flat_1d: bool = False,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_gate = d_gate
        self.max_gamma = max_gamma
        self.pool_frames = pool_frames
        self.flat_1d = flat_1d

        self.u_proj = nn.Linear(d_model, n_heads * d_gate, bias=False)

        if n_heads == 1:
            init_gammas = torch.tensor([0.50])
        else:
            init_gammas = torch.linspace(0.20, min(0.82, max_gamma * 0.92), steps=n_heads)
        scaled_init = (init_gammas / max_gamma).clamp(1e-3, 1.0 - 1e-3)
        self.gamma_logit = nn.Parameter(torch.log(scaled_init / (1.0 - scaled_init)))

        # Init kappa so a typical scene change (nu_rms ~ 0.65 for frame-pooled, or 1.0 for 1D/slot)
        # starts near g ~ 0.60
        ref_nu = 0.65 if (pool_frames and not flat_1d) else 1.0
        target_kappa = math.atanh(0.60) / ref_nu
        init_alpha = math.log(math.exp(target_kappa) - 1.0)
        self.alpha = nn.Parameter(torch.full((n_heads,), init_alpha))

    def get_gammas(self) -> torch.Tensor:
        return self.max_gamma * torch.sigmoid(self.gamma_logit)

    def _ema_prev(self, u: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        """Compute S_{t-1} along dim=-2 for u of shape (..., T, D_g)."""
        T = u.shape[-2]
        if T <= 512:
            idx = torch.arange(T, device=u.device)
            dt = (idx.view(T, 1) - 1 - idx.view(1, T)).to(u.dtype)
            strict_lower = (idx.view(T, 1) > idx.view(1, T))
            # gamma has shape (1, H, ..., 1, 1)
            log_g = torch.log(gamma.clamp(min=1e-7))
            shape_prefix = gamma.shape[:-2]
            dt_clamped = dt.clamp(min=0.0).view(*([1] * len(shape_prefix)), T, T)
            sl_mask = strict_lower.view(*([1] * len(shape_prefix)), T, T)
            w = torch.where(
                sl_mask,
                (1.0 - gamma) * torch.exp(log_g * dt_clamped),
                torch.zeros(*shape_prefix, T, T, dtype=u.dtype, device=u.device),
            )
            return torch.matmul(w, u)
        s = parallel_ema_scan(u, gamma)
        zero_s = torch.zeros_like(s[..., :1, :])
        return torch.cat([zero_s, s[..., :-1, :]], dim=-2)

    def forward_1d(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Flat 1D token novelty scan (for `helical_gate_thw` control)."""
        B, T, _ = x.shape
        H, Dg = self.n_heads, self.d_gate
        u = self.u_proj(x).view(B, T, H, Dg).transpose(1, 2)  # (B, H, T, Dg)
        u = F.normalize(u, p=2.0, dim=-1, eps=1e-8)

        gamma = self.get_gammas().view(1, H, 1, 1)
        s_prev = self._ema_prev(u, gamma)  # (B, H, T, Dg)
        # Smooth soft-norm cosine similarity (matches Paper 1 v2.1)
        s_norm = torch.sqrt(s_prev.pow(2).sum(dim=-1) + 1e-6)
        cos_sim = (u * s_prev).sum(dim=-1) / s_norm
        novelty = (1.0 - cos_sim).clamp(min=0.0, max=2.0)

        kappa = F.softplus(self.alpha).view(1, H, 1)
        scaled = kappa * novelty
        g = torch.tanh(scaled)
        log_one_minus_g = math.log(2.0) - F.softplus(2.0 * scaled)
        return g, log_one_minus_g

    def forward_frames(
        self,
        x_vis: torch.Tensor,
        n_frames: int,
        patches_per_frame: int = PATCHES_PER_FRAME,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Causal slot-EMA over `n_frames` visual frames.

        Args:
            x_vis: (B, n_frames * P, d_model)

        Returns:
            If `pool_frames=True`:  g, log_one_minus_g of shape (B, H, n_frames)
            If `pool_frames=False`: g, log_one_minus_g of shape (B, H, n_frames, P)
        """
        B, T_vis, _ = x_vis.shape
        P = patches_per_frame
        assert T_vis == n_frames * P
        H, Dg = self.n_heads, self.d_gate

        # Reshape to (B, H, P, F, Dg) so EMA runs along frame axis dim=-2
        u = self.u_proj(x_vis).view(B, n_frames, P, H, Dg).permute(0, 3, 2, 1, 4).contiguous()
        u = F.normalize(u, p=2.0, dim=-1, eps=1e-8)

        gamma = self.get_gammas().view(1, H, 1, 1, 1)
        s_prev = self._ema_prev(u, gamma)  # (B, H, P, F, Dg)

        s_norm = torch.sqrt(s_prev.pow(2).sum(dim=-1) + 1e-6)
        cos_sim = (u * s_prev).sum(dim=-1) / s_norm  # (B, H, P, F)
        nu = (1.0 - cos_sim).clamp(min=0.0, max=2.0)  # (B, H, P, F)

        if self.pool_frames:
            # Smooth RMS across spatial slots P -> (B, H, F)
            eps = 1e-4
            nu_frame = torch.sqrt(nu.pow(2).mean(dim=2) + eps * eps) - eps  # (B, H, F)
            kappa = F.softplus(self.alpha).view(1, H, 1)
            scaled = kappa * nu_frame
            g = torch.tanh(scaled)
            log_one_minus_g = math.log(2.0) - F.softplus(2.0 * scaled)
            return g, log_one_minus_g
        else:
            # Unpooled per-slot novelty -> (B, H, F, P)
            nu_slot = nu.transpose(2, 3).contiguous()  # (B, H, F, P)
            kappa = F.softplus(self.alpha).view(1, H, 1, 1)
            scaled = kappa * nu_slot
            g = torch.tanh(scaled)
            log_one_minus_g = math.log(2.0) - F.softplus(2.0 * scaled)
            return g, log_one_minus_g


class CausalMultimodalAttentionArm(nn.Module):
    """Unified 2D+T causal multi-head self-attention covering all 9 pre-registered kill-gate arms."""

    VALID_ARMS = ALL_ARMS

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        arm: str,
        rope_base: float = 500.0,
    ) -> None:
        super().__init__()
        if arm not in self.VALID_ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {self.VALID_ARMS}")
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        assert self.d_head == 16, "2D+T kill-gate assumes d_head = 16 ([T=4, H=2, W=2] pairs)"
        self.arm = arm
        self.rope_base = rope_base

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Shared symmetric 2D spatial frequencies (2 pairs each for H and W)
        inv_freq_hw = torch.tensor([1.0, 0.25], dtype=torch.float32)
        self.register_buffer("inv_freq_hw", inv_freq_hw, persistent=False)

        # Temporal frequencies (4 pairs = 8 dims)
        if arm == "videorope_lowfreq":
            # VideoRoPE-style low-frequency temporal allocation
            inv_freq_t = torch.tensor([0.15, 0.045, 0.013, 0.004], dtype=torch.float32)
        elif arm == "hope_hybrid_t":
            # HoPE (NeurIPS 2025) Hybrid Frequency Allocation: keep top 2 high-freq T-pairs for
            # local precision and zero the bottom 2 lowest-freq T-pairs (NoPE-like long-range).
            std_t = 1.0 / (rope_base ** (torch.arange(4, dtype=torch.float32) / 4.0))
            inv_freq_t = torch.tensor([float(std_t[0]), float(std_t[1]), 0.0, 0.0], dtype=torch.float32)
        else:
            inv_freq_t = 1.0 / (rope_base ** (torch.arange(4, dtype=torch.float32) / 4.0))
        self.register_buffer("inv_freq_t", inv_freq_t, persistent=False)

        # Full 8-pair geometric frequency ladder (for full-V temporal rotation and 1D helical_gate_thw)
        inv_freq_full = 1.0 / (rope_base ** (torch.arange(8, dtype=torch.float32) / 8.0))
        self.register_buffer("inv_freq_full", inv_freq_full, persistent=False)

        # Gating modules & decay parameters (strictly identical param count across all 6 gated arms)
        if arm == "helical_gate_thw":
            self.gate = SlotEMANoveltyGate(
                d_model, n_heads, d_gate=self.d_head, max_gamma=0.88, pool_frames=False, flat_1d=True
            )
            init_lambdas = torch.logspace(math.log10(0.008), math.log10(0.12), steps=n_heads)
            self.decay_eta = nn.Parameter(torch.log(torch.expm1(init_lambdas)))
        elif arm == "temporal_fox":
            self.gate = SlotEMANoveltyGate(
                d_model, n_heads, d_gate=self.d_head, max_gamma=0.88, pool_frames=True, flat_1d=False
            )
            init_lambdas = torch.logspace(math.log10(0.08), math.log10(1.60), steps=n_heads)
            self.decay_eta = nn.Parameter(torch.log(torch.expm1(init_lambdas)))
        elif arm in (
            "helical_mrope_frame_qk",
            "helical_mrope_frame_tslicev",
            "helical_mrope_frame_fullv",
            "jacobian_helical_frame_qk",
            "jacobian_helical_frame_tslicev",
        ):
            self.gate = SlotEMANoveltyGate(
                d_model, n_heads, d_gate=self.d_head, max_gamma=0.88, pool_frames=True, flat_1d=False
            )
            init_lambdas = torch.logspace(math.log10(0.008), math.log10(0.12), steps=n_heads)
            self.decay_eta = nn.Parameter(torch.log(torch.expm1(init_lambdas)))
            if arm.startswith("jacobian_"):
                # Exact continuous-time Riemannian measure beta = 1.0 across all heads:
                # 0 extra params, exact K-subframe reparameterization invariance, and exact
                # cancellation of the 1/(g + eps) gradient pole as g -> 0.
                self.jacobian_eps = 1e-4
                self.jacobian_beta = 1.0
            else:
                self.jacobian_eps = 0.0
                self.jacobian_beta = 0.0
        elif arm == "helical_mrope_slot_fullv":
            self.gate = SlotEMANoveltyGate(
                d_model, n_heads, d_gate=self.d_head, max_gamma=0.88, pool_frames=False, flat_1d=False
            )
            init_lambdas = torch.logspace(math.log10(0.008), math.log10(0.12), steps=n_heads)
            self.decay_eta = nn.Parameter(torch.log(torch.expm1(init_lambdas)))

    def _assemble_mrope_angles(
        self,
        t_clock: torch.Tensor,
        h_pos: torch.Tensor,
        w_pos: torch.Tensor,
        use_t_rope: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Combine (T=4, H=2, W=2) rotary cos/sin of shape (B, H, T_seq, 8)."""
        # t_clock: (B, H, T_seq) or (1, 1, T_seq)
        B, H, T_seq = t_clock.shape
        if use_t_rope:
            ang_t = t_clock.unsqueeze(-1) * self.inv_freq_t.view(1, 1, 1, 4)
        else:
            ang_t = torch.zeros(B, H, T_seq, 4, device=t_clock.device, dtype=t_clock.dtype)
        ang_h = (h_pos.view(1, 1, T_seq, 1) * self.inv_freq_hw.view(1, 1, 1, 2)).expand(B, H, T_seq, 2)
        ang_w = (w_pos.view(1, 1, T_seq, 1) * self.inv_freq_hw.view(1, 1, 1, 2)).expand(B, H, T_seq, 2)
        angles = torch.cat([ang_t, ang_h, ang_w], dim=-1)  # (B, H, T_seq, 8)
        return torch.cos(angles), torch.sin(angles)

    def _build_frame_clock(
        self,
        x: torch.Tensor,
        n_frames: int,
        patches_per_frame: int = PATCHES_PER_FRAME,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute frame-level clock C_{f,h} broadcast to all visual patches + text tail."""
        B, T_seq, _ = x.shape
        vis_len = n_frames * patches_per_frame
        tail_len = T_seq - vis_len
        g_frame, log_1mg_frame = self.gate.forward_frames(x[:, :vis_len, :], n_frames, patches_per_frame)
        # g_frame: (B, H, F)
        c_frame = torch.cumsum(g_frame, dim=-1)  # (B, H, F)
        c_vis = c_frame.repeat_interleave(patches_per_frame, dim=-1)  # (B, H, F*P)

        cum_log_frame = torch.cumsum(log_1mg_frame, dim=-1)
        cum_log_vis = cum_log_frame.repeat_interleave(patches_per_frame, dim=-1)

        if tail_len > 0:
            step = torch.arange(1, tail_len + 1, device=x.device, dtype=x.dtype).view(1, 1, tail_len)
            c_tail = c_frame[:, :, -1:] + step
            clock = torch.cat([c_vis, c_tail], dim=-1)
            # For FoX scalar decay, query tokens sit at the end of the video (step 0 extra decay
            # so queries don't prematurely attenuate the final frame)
            cum_log_tail = cum_log_frame[:, :, -1:].expand(B, self.n_heads, tail_len)
            cum_log = torch.cat([cum_log_vis, cum_log_tail], dim=-1)
        else:
            clock = c_vis
            cum_log = cum_log_vis
        return g_frame, clock, cum_log

    def _build_slot_clock(
        self,
        x: torch.Tensor,
        n_frames: int,
        patches_per_frame: int = PATCHES_PER_FRAME,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute unpooled per-spatial-slot clock C_{f,r,c,h} (ablation arm)."""
        B, T_seq, _ = x.shape
        vis_len = n_frames * patches_per_frame
        tail_len = T_seq - vis_len
        g_slot, _ = self.gate.forward_frames(x[:, :vis_len, :], n_frames, patches_per_frame)
        # g_slot: (B, H, F, P)
        c_slot = torch.cumsum(g_slot, dim=2)  # (B, H, F, P)
        c_vis = c_slot.reshape(B, self.n_heads, vis_len)
        if tail_len > 0:
            step = torch.arange(1, tail_len + 1, device=x.device, dtype=x.dtype).view(1, 1, tail_len)
            c_last_mean = c_slot[:, :, -1, :].mean(dim=-1, keepdim=True)  # (B, H, 1)
            c_tail = c_last_mean + step
            clock = torch.cat([c_vis, c_tail], dim=-1)
        else:
            clock = c_vis
        return g_slot, clock

    def forward(
        self,
        x: torch.Tensor,
        n_frames: int,
        return_diagnostics: bool = False,
        evict_gate_threshold: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T_seq, D = x.shape
        qkv = self.qkv(x).view(B, T_seq, 3, self.n_heads, self.d_head)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, T_seq, 16)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        diag: Optional[Dict[str, torch.Tensor]] = {} if return_diagnostics else None
        t_pos, h_pos, w_pos = build_2dt_coords(n_frames, T_seq, x.device, x.dtype)

        if self.arm in ("standard_mrope", "videorope_lowfreq", "hope_hybrid_t"):
            t_clock = t_pos.view(1, 1, T_seq).expand(B, self.n_heads, T_seq)
            cos, sin = self._assemble_mrope_angles(t_clock, h_pos, w_pos, use_t_rope=True)
            q = apply_rotary(q, cos, sin)
            k = apply_rotary(k, cos, sin)
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            if diag is not None:
                diag["clock"] = t_clock.detach()

        elif self.arm == "temporal_fox":
            g_frame, clock, cum_log = self._build_frame_clock(x, n_frames)
            # Keep deterministic 2D (H, W) RoPE, replace T-RoPE with monotonic scalar decay
            cos, sin = self._assemble_mrope_angles(clock, h_pos, w_pos, use_t_rope=False)
            q = apply_rotary(q, cos, sin)
            k = apply_rotary(k, cos, sin)

            lambdas = F.softplus(self.decay_eta).view(1, self.n_heads, 1, 1)
            diff = lambdas * (cum_log.unsqueeze(-1) - cum_log.unsqueeze(-2))  # (B, H, T, T) <= 0 for causal
            if evict_gate_threshold is not None:
                allowed, ret_frac = build_causal_kv_eviction_mask(
                    g_frame, n_frames, T_seq, threshold=evict_gate_threshold
                )
                attn_bias = diff.masked_fill(~allowed, float("-inf"))
                if diag is not None:
                    diag["kv_retention_frac"] = ret_frac
            else:
                causal_mask = torch.triu(
                    torch.ones(T_seq, T_seq, dtype=torch.bool, device=x.device), diagonal=1
                )
                attn_bias = diff.masked_fill(causal_mask.view(1, 1, T_seq, T_seq), float("-inf"))
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, is_causal=False)
            if diag is not None:
                diag["g_frame"] = g_frame.detach()
                diag["clock"] = clock.detach()
                diag["cum_log_decay"] = cum_log.detach()

        elif self.arm == "helical_gate_thw":
            # Naive 1D Helical State-Gated RoPE over flattened tokens (gates T, H, W together)
            g, _ = self.gate.forward_1d(x)  # (B, H, T_seq)
            clock = torch.cumsum(g, dim=-1)
            angles = clock.unsqueeze(-1) * self.inv_freq_full.view(1, 1, 1, 8)
            cos, sin = torch.cos(angles), torch.sin(angles)
            q = apply_rotary(q, cos, sin)
            k = apply_rotary(k, cos, sin)
            v_rot = apply_rotary(v, cos, -sin)
            lambdas = F.softplus(self.decay_eta)
            attn_out = flash_spiral_sdpa(q, k, v_rot, clock, lambdas)
            attn_out = apply_rotary(attn_out, cos, sin)
            if diag is not None:
                diag["g"] = g.detach()
                diag["clock"] = clock.detach()

        elif self.arm in (
            "helical_mrope_frame_qk",
            "helical_mrope_frame_tslicev",
            "helical_mrope_frame_fullv",
            "jacobian_helical_frame_qk",
            "jacobian_helical_frame_tslicev",
        ):
            g_frame, clock, _ = self._build_frame_clock(x, n_frames)
            cos_qk, sin_qk = self._assemble_mrope_angles(clock, h_pos, w_pos, use_t_rope=True)
            q = apply_rotary(q, cos_qk, sin_qk)
            k = apply_rotary(k, cos_qk, sin_qk)
            lambdas = F.softplus(self.decay_eta)

            key_bias: Optional[torch.Tensor] = None
            if self.arm.startswith("jacobian_") and self.jacobian_beta > 0.0:
                vis_len = n_frames * PATCHES_PER_FRAME
                tail_len = T_seq - vis_len
                g_vis_tok = g_frame.repeat_interleave(PATCHES_PER_FRAME, dim=-1)  # (B, H, F*P)
                if tail_len > 0:
                    g_all = torch.cat(
                        [g_vis_tok, torch.ones((B, self.n_heads, tail_len), device=x.device, dtype=x.dtype)],
                        dim=-1,
                    )
                else:
                    g_all = g_vis_tok
                key_bias = self.jacobian_beta * torch.log(g_all.clamp(min=0.0) + self.jacobian_eps)

            evict_mask: Optional[torch.Tensor] = None
            if evict_gate_threshold is not None:
                evict_mask, ret_frac = build_causal_kv_eviction_mask(
                    g_frame, n_frames, T_seq, threshold=evict_gate_threshold
                )
                if diag is not None:
                    diag["kv_retention_frac"] = ret_frac

            if self.arm in ("helical_mrope_frame_qk", "jacobian_helical_frame_qk"):
                attn_out = flash_spiral_sdpa(q, k, v, clock, lambdas, key_bias=key_bias, attn_mask=evict_mask)
            elif self.arm in ("helical_mrope_frame_tslicev", "jacobian_helical_frame_tslicev"):
                # Rotate only T-slice (channels 0..7) of V
                ang_vt = clock.unsqueeze(-1) * self.inv_freq_t.view(1, 1, 1, 4)
                cos_vt, sin_vt = torch.cos(ang_vt), torch.sin(ang_vt)
                v_t_rot = apply_rotary(v[..., :8], cos_vt, -sin_vt)
                v_in = torch.cat([v_t_rot, v[..., 8:]], dim=-1)
                out_raw = flash_spiral_sdpa(q, k, v_in, clock, lambdas, key_bias=key_bias, attn_mask=evict_mask)
                out_t_rot = apply_rotary(out_raw[..., :8], cos_vt, sin_vt)
                attn_out = torch.cat([out_t_rot, out_raw[..., 8:]], dim=-1)
            else:
                # Canonical full-V temporal phase transport (zero intra-frame distortion by Delta C == 0)
                ang_v = clock.unsqueeze(-1) * self.inv_freq_full.view(1, 1, 1, 8)
                cos_v, sin_v = torch.cos(ang_v), torch.sin(ang_v)
                v_rot = apply_rotary(v, cos_v, -sin_v)
                out_raw = flash_spiral_sdpa(q, k, v_rot, clock, lambdas, key_bias=key_bias, attn_mask=evict_mask)
                attn_out = apply_rotary(out_raw, cos_v, sin_v)

            if diag is not None:
                diag["g_frame"] = g_frame.detach()
                diag["clock"] = clock.detach()
                diag["spiral_lambdas"] = lambdas.detach()
                if key_bias is not None:
                    diag["key_bias"] = key_bias.detach()

        elif self.arm == "helical_mrope_slot_fullv":
            g_slot, clock = self._build_slot_clock(x, n_frames)
            cos_qk, sin_qk = self._assemble_mrope_angles(clock, h_pos, w_pos, use_t_rope=True)
            q = apply_rotary(q, cos_qk, sin_qk)
            k = apply_rotary(k, cos_qk, sin_qk)
            lambdas = F.softplus(self.decay_eta)

            ang_v = clock.unsqueeze(-1) * self.inv_freq_full.view(1, 1, 1, 8)
            cos_v, sin_v = torch.cos(ang_v), torch.sin(ang_v)
            v_rot = apply_rotary(v, cos_v, -sin_v)
            out_raw = flash_spiral_sdpa(q, k, v_rot, clock, lambdas)
            attn_out = apply_rotary(out_raw, cos_v, sin_v)
            if diag is not None:
                diag["g_slot"] = g_slot.detach()
                diag["clock"] = clock.detach()
                diag["spiral_lambdas"] = lambdas.detach()

        out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T_seq, D))
        return out, diag
