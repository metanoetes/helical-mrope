"""Stage 14 evaluation utilities:
1. Causal approximate perceptual / VQ-patch-fraction frame deduplication (`select_dedup_frame_indices`).
2. Dense optical-flow trajectory & directional motion accuracy (`compute_flow_trajectory_metrics`).
3. Complete 2x2x2 (`Clock x Decay x Bias`) orthogonal factorial contrast decomposition (`compute_2x2x2_contrasts`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


def select_dedup_frame_indices(
    mode: str,
    threshold: float,
    prompt_tokens: Optional[torch.Tensor] = None,
    prompt_rgb: Optional[torch.Tensor] = None,
    prompt_embeds: Optional[torch.Tensor] = None,
    always_keep_last: bool = False,
) -> List[int]:
    """Select causal kept prompt frame indices by comparing each frame against the **last kept frame**.

    Args:
        mode: One of:
            - ``"exact"``: drop frame ``f`` iff all VQ patches equal the last kept frame.
            - ``"vq_frac"``: drop frame ``f`` iff fraction of changed VQ patches ``< threshold``.
            - ``"pixel_l1"``: drop frame ``f`` iff mean absolute RGB difference ``< threshold`` (in ``[0, 1]``).
            - ``"cos_dist"``: drop frame ``f`` iff ``1 - cos(emb_f, emb_last) < threshold``.
        threshold: Similarity threshold (ignored for ``"exact"``).
        prompt_tokens: ``(F, P)`` integer tokens (required for ``"exact"`` / ``"vq_frac"``).
        prompt_rgb: ``(F, 3, H, W)`` float RGB in ``[0, 1]`` (required for ``"pixel_l1"``).
        prompt_embeds: ``(F, D)`` float frame embeddings (required for ``"cos_dist"``).
        always_keep_last: If True, ensure the final prompt frame ``F - 1`` is present if distinct
            from ``keep[-1]`` (usually False so front-end dedup matches streaming causality).

    Returns:
        Strictly increasing list of kept frame indices starting at ``0``.
    """
    if mode in ("exact", "vq_frac"):
        if prompt_tokens is None or prompt_tokens.ndim != 2:
            raise ValueError(f"mode={mode!r} requires prompt_tokens of shape (F, P)")
        n_frames = int(prompt_tokens.shape[0])
    elif mode == "pixel_l1":
        if prompt_rgb is None or prompt_rgb.ndim != 4:
            raise ValueError("mode='pixel_l1' requires prompt_rgb of shape (F, 3, H, W)")
        n_frames = int(prompt_rgb.shape[0])
    elif mode == "cos_dist":
        if prompt_embeds is None or prompt_embeds.ndim != 2:
            raise ValueError("mode='cos_dist' requires prompt_embeds of shape (F, D)")
        n_frames = int(prompt_embeds.shape[0])
        emb_norm = F.normalize(prompt_embeds.float(), p=2.0, dim=-1, eps=1e-8)
    else:
        raise ValueError(f"Unknown dedup mode {mode!r}")

    if n_frames <= 0:
        return []

    kept = [0]
    last_i = 0
    for f in range(1, n_frames):
        if mode == "exact":
            assert prompt_tokens is not None
            is_dup = bool((prompt_tokens[f] == prompt_tokens[last_i]).all().item())
        elif mode == "vq_frac":
            assert prompt_tokens is not None
            chg = float((prompt_tokens[f] != prompt_tokens[last_i]).float().mean().item())
            is_dup = chg < float(threshold)
        elif mode == "pixel_l1":
            assert prompt_rgb is not None
            l1 = float((prompt_rgb[f].float() - prompt_rgb[last_i].float()).abs().mean().item())
            is_dup = l1 < float(threshold)
        else:
            cos_sim = float((emb_norm[f] * emb_norm[last_i]).sum().item())
            cos_dist = max(0.0, 1.0 - cos_sim)
            is_dup = cos_dist < float(threshold)

        if not is_dup:
            kept.append(f)
            last_i = f

    if always_keep_last and kept[-1] != n_frames - 1:
        kept.append(n_frames - 1)
    return kept


def build_dedup_compressed_t_pos(
    keep_indices: List[int],
    n_frames: int,
    patches_per_frame: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build exact causal `(evict_mask_flat, compressed_t_pos_flat)` for front-end frame dedup.

    Under causal front-end frame deduplication, kept frames receive consecutive indices
    `0, 1, 2, ...` (`t_pos[f] = sum_{tau < f} 1[tau in keep_indices]`), while each skipped frame
    `f not in keep_indices` sits directly after the most recent kept frame (`t_pos[f] = c[f]`,
    giving `Delta t = 1` without artificial wall-clock drift) and is marked evicted for all strictly
    later frames (`evict_mask[f] = True`, frame 0 always kept).
    """
    keep_set = set(int(i) for i in keep_indices)
    keep_set.add(0)
    evict_f = torch.zeros((n_frames,), dtype=torch.bool)
    t_pos_f = torch.zeros((n_frames,), dtype=torch.float32)
    cur_kept = 0
    for f in range(n_frames):
        t_pos_f[f] = float(cur_kept)
        if f in keep_set:
            cur_kept += 1
        else:
            evict_f[f] = True
    return (
        evict_f.repeat_interleave(patches_per_frame),
        t_pos_f.repeat_interleave(patches_per_frame),
    )


def compute_flow_trajectory_metrics(
    flow_pred: torch.Tensor,
    flow_gt: torch.Tensor,
    motion_thresh_px: float = 0.75,
    min_active_mag_px: float = 0.10,
) -> Dict[str, Any]:
    """Compute trajectory-level optical-flow accuracy from predicted & GT dense flows.

    Args:
        flow_pred: ``(B, T, 2, H, W)`` float tensor of predicted dense optical flow (dx, dy in px).
        flow_gt: ``(B, T, 2, H, W)`` float tensor of ground-truth dense optical flow (dx, dy in px).
        motion_thresh_px: Pixel threshold defining the GT motion-active region (robot arm / moving object).
        min_active_mag_px: Minimum predicted dominant-vector magnitude to count as non-frozen motion;
            below this, directional cosine similarity is scored as ``0.0`` (penalizing static freezing
            without rewarding undefined angle noise).

    Returns:
        Dict of aggregate metrics plus per-episode arrays for paired clip-level bootstrapping:
        - ``epe_all`` / ``epe_all_ep``: Mean pixel-wise End-Point Error (↓).
        - ``epe_motion`` / ``epe_motion_ep``: Mean End-Point Error restricted to GT active-motion pixels (↓).
        - ``dir_cos`` / ``dir_cos_ep``: Mean cosine similarity between predicted & GT dominant motion
          vectors on active transitions (↑, in ``[-1, 1]``; ``0`` if frozen, negative if wrong direction).
        - ``dir_acc_60deg`` / ``dir_acc_60deg_ep``: Fraction of active transitions with ``dir_cos > 0.5``
          (predicted arm motion within ``±60°`` of ground-truth direction, ↑).
        - ``mag_ratio`` / ``mag_ratio_ep``: Ratio ``||v_pred|| / ||v_gt||`` on active transitions
          (``1.0`` ideal; ``≈0`` frozen; ``>1`` over-moving / noisy hallucination).
        - ``cum_disp_err_px`` / ``cum_disp_err_ep``: Endpoint error of the 16-frame cumulative dominant
          motion displacement vector ``sum_t v_t`` (↓).
    """
    if flow_pred.shape != flow_gt.shape or flow_pred.ndim != 5 or flow_pred.shape[2] != 2:
        raise ValueError(f"Expected matching (B, T, 2, H, W) flows, got {tuple(flow_pred.shape)} vs {tuple(flow_gt.shape)}")

    fp = flow_pred.float()
    fg = flow_gt.float()
    B, T, _, H, W = fg.shape

    # Pixel-wise End-Point Error: (B, T, H, W)
    epe_map = torch.linalg.vector_norm(fp - fg, dim=2)
    gt_mag = torch.linalg.vector_norm(fg, dim=2)  # (B, T, H, W)
    pred_mag = torch.linalg.vector_norm(fp, dim=2)

    epe_all_ep: List[float] = []
    epe_mot_ep: List[float] = []
    dir_cos_ep: List[float] = []
    dir_acc_ep: List[float] = []
    mag_ratio_ep: List[float] = []
    cum_disp_err_ep: List[float] = []
    n_active_trans = 0

    for b in range(B):
        epe_all_ep.append(float(epe_map[b].mean().item()))

        mot_mask_b = gt_mag[b] > float(motion_thresh_px)  # (T, H, W)
        if mot_mask_b.any():
            epe_mot_ep.append(float(epe_map[b][mot_mask_b].mean().item()))
        else:
            # Fallback to top-10% GT flow pixels in the episode so metric is always defined
            flat_m = gt_mag[b].reshape(-1)
            k_top = max(1, flat_m.numel() // 10)
            top_idx = torch.topk(flat_m, k=k_top).indices
            epe_mot_ep.append(float(epe_map[b].reshape(-1)[top_idx].mean().item()))

        cos_list: List[float] = []
        acc_list: List[float] = []
        rat_list: List[float] = []
        cum_gt = torch.zeros(2, dtype=torch.float32, device=fg.device)
        cum_pred = torch.zeros(2, dtype=torch.float32, device=fg.device)

        for t in range(T):
            m_t = gt_mag[b, t] > float(motion_thresh_px)
            if int(m_t.sum().item()) < 8:
                # Use top-5% GT flow pixels for this frame if above tiny floor
                flat_mt = gt_mag[b, t].reshape(-1)
                k5 = max(8, flat_mt.numel() // 20)
                top_vals, top_i = torch.topk(flat_mt, k=k5)
                if float(top_vals.mean().item()) < float(min_active_mag_px):
                    continue
                v_gt = fg[b, t].reshape(2, -1)[:, top_i].mean(dim=-1)
                v_pr = fp[b, t].reshape(2, -1)[:, top_i].mean(dim=-1)
            else:
                v_gt = fg[b, t, :, m_t].mean(dim=-1)
                v_pr = fp[b, t, :, m_t].mean(dim=-1)

            n_gt = float(torch.linalg.vector_norm(v_gt).item())
            if n_gt < float(min_active_mag_px):
                continue

            n_active_trans += 1
            n_pr = float(torch.linalg.vector_norm(v_pr).item())
            cum_gt = cum_gt + v_gt
            cum_pred = cum_pred + v_pr

            if n_pr < float(min_active_mag_px):
                c_val = 0.0
            else:
                c_val = float(torch.dot(v_pr, v_gt).item() / max(n_pr * n_gt, 1e-8))
                c_val = max(-1.0, min(1.0, c_val))
            cos_list.append(c_val)
            acc_list.append(1.0 if c_val > 0.5 else 0.0)
            rat_list.append(n_pr / max(n_gt, 1e-8))

        if cos_list:
            dir_cos_ep.append(float(sum(cos_list) / len(cos_list)))
            dir_acc_ep.append(float(sum(acc_list) / len(acc_list)))
            mag_ratio_ep.append(float(sum(rat_list) / len(rat_list)))
            cum_disp_err_ep.append(float(torch.linalg.vector_norm(cum_pred - cum_gt).item()))
        else:
            dir_cos_ep.append(0.0)
            dir_acc_ep.append(0.0)
            mag_ratio_ep.append(0.0)
            cum_disp_err_ep.append(0.0)

    def _mean(xs: List[float]) -> float:
        return float(sum(xs) / max(1, len(xs)))

    return {
        "epe_all": round(_mean(epe_all_ep), 4),
        "epe_motion": round(_mean(epe_mot_ep), 4),
        "dir_cos": round(_mean(dir_cos_ep), 4),
        "dir_acc_60deg": round(_mean(dir_acc_ep), 4),
        "mag_ratio": round(_mean(mag_ratio_ep), 4),
        "cum_disp_err_px": round(_mean(cum_disp_err_ep), 4),
        "mean_gt_flow_mag_px": round(float(gt_mag.mean().item()), 4),
        "mean_pred_flow_mag_px": round(float(pred_mag.mean().item()), 4),
        "n_active_transitions": int(n_active_trans),
        "epe_all_ep": [round(v, 4) for v in epe_all_ep],
        "epe_motion_ep": [round(v, 4) for v in epe_mot_ep],
        "dir_cos_ep": [round(v, 4) for v in dir_cos_ep],
        "dir_acc_60deg_ep": [round(v, 4) for v in dir_acc_ep],
        "mag_ratio_ep": [round(v, 4) for v in mag_ratio_ep],
        "cum_disp_err_ep": [round(v, 4) for v in cum_disp_err_ep],
    }


def compute_2x2x2_contrasts(cell_values: Dict[Tuple[int, int, int], float]) -> Dict[str, float]:
    """Compute exact Yates orthogonal main effects and 2-/3-way interactions for a 2x2x2 factorial.

    Keys in ``cell_values`` are ``(C, D, B)`` in ``{0, 1}^3``:
      - ``C`` = Event Clock (0=wall-clock, 1=event-clock)
      - ``D`` = Dekker Decay (0=disabled λ=0, 1=learned λ>0)
      - ``B`` = Novelty Key Bias (0=off β=0, 1=on β=1)

    Main effect of factor X is ``mean(Y | X=1) - mean(Y | X=0)``.
    Two-way interaction X*Z is ``0.5 * [(mean(Y|X=1,Z=1) - mean(Y|X=0,Z=1)) - (mean(Y|X=1,Z=0) - mean(Y|X=0,Z=0))]``
    (standard Yates factorial contrast scale: average difference in X's simple effect across levels of Z).
    """
    required = [(c, d, b) for c in (0, 1) for d in (0, 1) for b in (0, 1)]
    missing = [k for k in required if k not in cell_values]
    if missing:
        raise ValueError(f"Missing 2x2x2 cells: {missing}")

    def _y(c: int, d: int, b: int) -> float:
        return float(cell_values[(c, d, b)])

    grand_mean = sum(_y(c, d, b) for c, d, b in required) / 8.0
    eff_C = sum((1 if c else -1) * _y(c, d, b) for c, d, b in required) / 4.0
    eff_D = sum((1 if d else -1) * _y(c, d, b) for c, d, b in required) / 4.0
    eff_B = sum((1 if b else -1) * _y(c, d, b) for c, d, b in required) / 4.0

    # Interaction contrasts (Yates /2 convention so simple effect = eff_X +/- 0.5*eff_XZ):
    eff_CD = sum(((1 if c else -1) * (1 if d else -1)) * _y(c, d, b) for c, d, b in required) / 4.0
    eff_CB = sum(((1 if c else -1) * (1 if b else -1)) * _y(c, d, b) for c, d, b in required) / 4.0
    eff_DB = sum(((1 if d else -1) * (1 if b else -1)) * _y(c, d, b) for c, d, b in required) / 4.0
    eff_CDB = sum(((1 if c else -1) * (1 if d else -1) * (1 if b else -1)) * _y(c, d, b) for c, d, b in required) / 4.0

    return {
        "grand_mean": round(grand_mean, 5),
        "main_Clock": round(eff_C, 5),
        "main_Decay": round(eff_D, 5),
        "main_Bias": round(eff_B, 5),
        "inter_Clock_x_Decay": round(eff_CD, 5),
        "inter_Clock_x_Bias": round(eff_CB, 5),
        "inter_Decay_x_Bias": round(eff_DB, 5),
        "inter_Clock_x_Decay_x_Bias": round(eff_CDB, 5),
    }
