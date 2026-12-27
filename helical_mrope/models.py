"""2-layer strictly parameter-matched causal Transformer for the 2D+T Helical M-RoPE kill-gate."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .layers import CausalMultimodalAttentionArm


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class MultimodalTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        arm: str,
        rope_base: float = 500.0,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalMultimodalAttentionArm(
            d_model=d_model, n_heads=n_heads, arm=arm, rope_base=rope_base
        )
        self.norm2 = RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.GELU(),
            nn.Linear(d_ff, d_model, bias=False),
        )

    def forward(
        self,
        x: torch.Tensor,
        n_frames: int,
        return_diagnostics: bool = False,
        evict_gate_threshold: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        attn_out, diag = self.attn(
            self.norm1(x),
            n_frames=n_frames,
            return_diagnostics=return_diagnostics,
            evict_gate_threshold=evict_gate_threshold,
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, diag


class ToyMultimodalTransformer(nn.Module):
    """Parameter-matched 2-layer causal Transformer across all 9 2D+T arms (<0.05% spread)."""

    PARAM_MATCHED_DFF_64 = {
        "standard_mrope": 160,
        "videorope_lowfreq": 160,
        "hope_hybrid_t": 160,
        "temporal_fox": 128,
        "helical_gate_thw": 128,
        "helical_mrope_frame_qk": 128,
        "helical_mrope_frame_tslicev": 128,
        "helical_mrope_frame_fullv": 128,
        "helical_mrope_slot_fullv": 128,
        "jacobian_helical_frame_qk": 128,
        "jacobian_helical_frame_tslicev": 128,
    }

    def __init__(
        self,
        vocab_size: int,
        n_classes: int,
        arm: str,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: Optional[int] = None,
        rope_base: float = 500.0,
    ) -> None:
        super().__init__()
        if d_ff is None:
            assert d_model == 64 and n_layers == 2
            d_ff = self.PARAM_MATCHED_DFF_64[arm]
        self.vocab_size = vocab_size
        self.n_classes = n_classes
        self.arm = arm
        self.d_ff = d_ff

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=1.0 / (d_model ** 0.5))

        self.blocks = nn.ModuleList(
            [
                MultimodalTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    arm=arm,
                    rope_base=rope_base,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, n_classes, bias=False)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        idx: torch.Tensor,
        n_frames: int,
        query_positions: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
        evict_gate_threshold: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Optional[List[Dict[str, torch.Tensor]]]]:
        x = self.tok_emb(idx)
        diags: Optional[List[Dict[str, torch.Tensor]]] = [] if return_diagnostics else None
        for blk in self.blocks:
            x, d = blk(
                x,
                n_frames=n_frames,
                return_diagnostics=return_diagnostics,
                evict_gate_threshold=evict_gate_threshold,
            )
            if diags is not None and d is not None:
                diags.append(d)
        if query_positions is None:
            return self.head(self.final_norm(x[:, -1, :])), diags
        if query_positions.dim() == 1:
            x_sel = self.final_norm(x[:, query_positions, :])
        else:
            gather_idx = query_positions.unsqueeze(-1).expand(-1, -1, x.shape[-1])
            x_sel = self.final_norm(torch.gather(x, dim=1, index=gather_idx))
        return self.head(x_sel), diags
