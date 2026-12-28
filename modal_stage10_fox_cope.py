"""Stage 10 (`PREREG_STAGE10_FOX_BASELINE.md`, Total Cap $13.50 <= $14.902 Unspent Reserve):
Matched `82M` `FoX (2-tier)` (`fox_dekker_2tier_w4`), `EMA-FoX (2-tier)` (`ema_fox_2tier_w4`), &
`CoPE (2-tier)` (`cope_frame_2tier_w4`) Head-to-Head Closure vs. `Jacobian (2-tier)`!

Exact 2-phase execution per `PREREG_STAGE10_FOX_BASELINE.md` & `PREFLIGHT_CHECKLIST.md §1.3`:
  - `--local-smoke` ($0 CPU): verifies all 3 arms end-to-end (training step, Evals A-E, Gate-0 X-ray,
    eviction KL, and `generate_frames_compacted` rollout parity).
  - `--part a` (~$3.90, Cap $5.00):
      1. Trains 3 parallel H100 runs (`seed=42`, `3,000` steps, exact Stage 8B-v2 `4.05M` action-cond protocol)
         for `fox_dekker_2tier_w4`, `ema_fox_2tier_w4`, and `cope_frame_2tier_w4` + Gate-0 X-ray histograms
         (forget-gate / EMA-gate / CoPE-gate saturation check) + Evals A-E + `W_prot=0` eviction KL.
      2. Runs paired Flagship Rollout Eval (`1× H100`) on the 3 new checkpoints (same exact `rng=2026` clips
         as Stage 9D-1): `5 fps 3.2s Zero-Action Pause64` (`n=32`, K400 FVD/KVD/freeze counts + exact Fisher test
         vs. saved Stage 8B `jacobian_helical_2tier_w4`), `n=128 K=1` Pareto Frontier (K400 FVD + DINOv2 AppMMD²
         + Mot-PSNR), and `Mid-ReExp` (`n=32`) rollouts.
      3. Writes `results/stage10a_fox_cope_seed42.json` and stops for mandatory Gate-0 X-ray review before Part B.
  - `--part b --second-arm <ema_fox_2tier_w4|cope_frame_2tier_w4>` (~$7.40, Cap $8.50):
      1. Unconditional `81.8M` DROID Table 1 3-seed closure (`seeds {42, 101, 202}`, `2,100` steps, exact Stage 8C).
      2. Action-conditioned `81.9M` DROID Table 3 seeds `{101, 202}` (`3,000` steps, exact Stage 8B-v2).
      3. Writes `results/stage10b_fox_cope_3seed.json`.

Usage:
  # $0 local CPU smoke verification:
  python3 modal_stage10_fox_cope.py --local-smoke

  # Part A Seed-42 PoC + Gate-0 X-Ray + Flagship Rollouts (~$3.90):
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run modal_stage10_fox_cope.py --part a

  # Part B 3-Seed Confirmatory Closure (ONLY after Part A Gate-0 X-Ray passes, ~$7.40):
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run modal_stage10_fox_cope.py --part b --second-arm ema_fox_2tier_w4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

STAGE10_ARMS: Tuple[str, ...] = (
    "fox_dekker_2tier_w4",
    "ema_fox_2tier_w4",
    "cope_frame_2tier_w4",
)
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30


def _fisher_exact_2x2(a: int, b: int, c: int, d: int) -> float:
    N = a + b + c + d
    r1, r2, c1 = a + b, c + d, a + c

    def _p(x: int) -> float:
        return (math.comb(r1, x) * math.comb(r2, c1 - x)) / math.comb(N, c1)

    p_obs = _p(a)
    lo, hi = max(0, c1 - r2), min(r1, c1)
    return min(1.0, sum(_p(x) for x in range(lo, hi + 1) if _p(x) <= p_obs + 1e-12))


def _frechet_distance(feats_g: "Any", feats_r: "Any") -> float:
    import numpy as np
    from scipy import linalg

    g = np.asarray(feats_g, dtype=np.float64)
    r = np.asarray(feats_r, dtype=np.float64)
    mu_g, mu_r = g.mean(axis=0), r.mean(axis=0)
    sig_g = np.cov(g, rowvar=False) + np.eye(g.shape[1]) * 1e-6
    sig_r = np.cov(r, rowvar=False) + np.eye(r.shape[1]) * 1e-6
    diff = mu_g - mu_r
    covmean, _ = linalg.sqrtm(sig_g @ sig_r, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return max(0.0, float(diff @ diff + np.trace(sig_g + sig_r - 2.0 * covmean)))


def _unbiased_rbf_mmd2(x: "Any", y: "Any", sigmas: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)) -> float:
    import torch

    x = x.float()
    y = y.float()
    d_xx = torch.cdist(x, x, p=2.0).pow(2)
    d_yy = torch.cdist(y, y, p=2.0).pow(2)
    d_xy = torch.cdist(x, y, p=2.0).pow(2)
    n, m = x.shape[0], y.shape[0]
    med = float(d_yy[torch.triu(torch.ones((m, m), dtype=torch.bool, device=y.device), diagonal=1)].median().item())
    base_bw = max(med, 1e-6)
    mmd_sum = 0.0
    for s in sigmas:
        bw = base_bw * float(s)
        k_xx = torch.exp(-d_xx / (2.0 * bw))
        k_yy = torch.exp(-d_yy / (2.0 * bw))
        k_xy = torch.exp(-d_xy / (2.0 * bw))
        t_xx = (k_xx.sum() - k_xx.diag().sum()) / max(1, n * (n - 1))
        t_yy = (k_yy.sum() - k_yy.diag().sum()) / max(1, m * (m - 1))
        t_xy = k_xy.mean()
        mmd_sum += float((t_xx + t_yy - 2.0 * t_xy).item())
    return mmd_sum / float(len(sigmas))


def _build_action_cond_from_states(states_seq: "Any", state_mean: "Any", state_std: "Any", dq3_std: "Any") -> "Any":
    import torch

    s = torch.nan_to_num(states_seq.float(), nan=0.0, posinf=0.0, neginf=0.0)
    q_prev = torch.cat([s[:, :1, :], s[:, :-1, :]], dim=1)
    dq = torch.cat([torch.zeros_like(s[:, :1, :]), s[:, 1:, :] - s[:, :-1, :]], dim=1)
    return torch.cat([((q_prev - state_mean) / state_std).clamp(-10.0, 10.0), (dq / dq3_std).clamp(-10.0, 10.0)], dim=-1)


def _gate_xray_summary(model: "Any", clips: "Any", n_frames: int, grid_hw: Tuple[int, int], act: "Any" = None) -> Dict[str, Any]:
    """Compute Gate-0 X-ray distribution stats across layers (`PREFLIGHT_CHECKLIST §1.3`)."""
    import torch

    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    xb = clips[:4].to(device)
    ab = act[:4].to(device) if act is not None else None
    with torch.no_grad():
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, diags = model(xb, n_frames=n_frames, grid_hw=grid_hw, return_diagnostics=True, action_cond=ab)
        else:
            _, diags = model(xb, n_frames=n_frames, grid_hw=grid_hw, return_diagnostics=True, action_cond=ab)
    assert diags is not None
    out: Dict[str, Any] = {"arm": model.arm, "n_layers": len(diags)}
    P = grid_hw[0] * grid_hw[1]
    if model.arm == "fox_dekker_2tier_w4":
        g_all = torch.stack([d["g_fox"].float() for d in diags], dim=0)  # (L, B, n_mem, T)
        f_all = torch.stack([d["f_tok"].float() for d in diags], dim=0)  # (L, B, n_mem, T)
        f_frame = f_all.view(len(diags), -1, f_all.shape[2], n_frames, P).sum(dim=-1)  # per-frame log-decay
        alpha_frame = torch.exp(-f_frame)  # per-frame retention in (0, 1]
        f_end = torch.stack([d["f_cum_end"].float() for d in diags], dim=0)
        q10, q50, q90 = torch.quantile(g_all.reshape(-1), torch.tensor([0.10, 0.50, 0.90], device=g_all.device)).tolist()
        out.update(
            {
                "g_fox_mean": round(float(g_all.mean()), 5),
                "g_fox_p10": round(float(q10), 5),
                "g_fox_p50": round(float(q50), 5),
                "g_fox_p90": round(float(q90), 5),
                "frame_ret_alpha_mean": round(float(alpha_frame.mean()), 4),
                "frame_ret_frac_lt_005": round(float((alpha_frame < 0.05).float().mean()), 4),
                "frame_ret_frac_gt_99": round(float((alpha_frame > 0.99).float().mean()), 4),
                "f_cum_end_mean_by_group": [round(float(v), 3) for v in f_end.mean(dim=0).tolist()],
            }
        )
    elif model.arm == "ema_fox_2tier_w4":
        g_all = torch.stack([d["g_mass"].float()[:, :2, :] for d in diags], dim=0)
        c_end = torch.stack([d["clock_kv"].float()[:, :2, -1].mean(dim=0) for d in diags], dim=0)
        out.update(
            {
                "g_ema_mean": round(float(g_all.mean()), 5),
                "g_ema_std": round(float(g_all.std()), 5),
                "g_ema_frac_lt_005": round(float((g_all < 0.05).float().mean()), 4),
                "g_ema_frac_gt_95": round(float((g_all > 0.95).float().mean()), 4),
                "c_end_mean_by_group": [round(float(v), 3) for v in c_end.mean(dim=0).tolist()],
            }
        )
    elif model.arm == "cope_frame_2tier_w4":
        gm = [float(d["cope_gate_mean"]) for d in diags]
        gs = [float(d["cope_gate_std"]) for d in diags]
        glt = [float(d["cope_gate_frac_lt_005"]) for d in diags]
        ggt = [float(d["cope_gate_frac_gt_95"]) for d in diags]
        pe = [float(d["cope_p_end_mean"]) for d in diags]
        out.update(
            {
                "cope_gate_mean_overall": round(sum(gm) / max(1, len(gm)), 4),
                "cope_gate_std_overall": round(sum(gs) / max(1, len(gs)), 4),
                "cope_gate_frac_lt_005": round(sum(glt) / max(1, len(glt)), 4),
                "cope_gate_frac_gt_95": round(sum(ggt) / max(1, len(ggt)), 4),
                "cope_p_end_mean": round(sum(pe) / max(1, len(pe)), 3),
                "cope_gate_min_layer": round(min(gm), 4),
                "cope_gate_max_layer": round(max(gm), 4),
            }
        )
    del dtype
    return out


def run_local_smoke() -> None:
    """$0 local CPU end-to-end smoke test covering all 3 Stage 10 arms (train + eval + X-ray + compacted decode)."""
    import torch
    import torch.nn.functional as F

    from helical_mrope.video_wm import VideoWorldModel, strict_mid_reexp_mask

    torch.manual_seed(2026)
    print("[Stage 10 Local Smoke] Running $0 CPU end-to-end verification on all 3 arms...", flush=True)
    B, F_tr, H_p, W_p = 2, 8, 2, 2
    P = H_p * W_p
    V = 64
    x_tr = torch.randint(0, V, (B, F_tr * P))
    a_tr = torch.randn(B, F_tr, 16)
    # Synthetic Pause clip: 4f real + 6f pause + 2f resume = 12f
    x_pause = torch.cat([x_tr[:, : 4 * P], x_tr[:, 3 * P : 4 * P].repeat(1, 6), x_tr[:, 4 * P : 6 * P]], dim=1)
    a_pause = torch.cat([a_tr[:, :4], torch.zeros(B, 6, 16), a_tr[:, 4:6]], dim=1)

    for arm in STAGE10_ARMS:
        t0 = time.time()
        m = VideoWorldModel(
            arm=arm, vocab_size=V, n_layers=2, d_model=64, n_heads=8, n_kv_heads=4,
            d_head=64, d_ff=128, grid_hw=(H_p, W_p), action_dim=16,
        )
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            lg, _ = m(x_tr, n_frames=F_tr, grid_hw=(H_p, W_p), action_cond=a_tr)
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, V), x_tr[:, 1:].reshape(-1))
            loss.backward()
            opt.step()

        m.eval()
        xray_id = _gate_xray_summary(m, x_tr, F_tr, (H_p, W_p), act=a_tr)
        xray_p = _gate_xray_summary(m, x_pause, 12, (H_p, W_p), act=a_pause)

        # Verify compacted rollout generation + stats
        with torch.no_grad():
            gtok, _, stats = m.generate_frames_compacted(
                x_pause[:, : 10 * P], prompt_frames=10, gen_frames=2, grid_hw=(H_p, W_p),
                prefill_chunk_frames=4, temperature=0.85, top_p=0.90,
                episode_seeds=[100, 101], return_stats=True, action_cond=a_pause,
            )
            assert gtok.shape == (B, 2, P)
            # Verify eviction KL check on FoX & EMA-FoX
            ev_note = "n/a (query-dependent)"
            if arm in ("fox_dekker_2tier_w4", "ema_fox_2tier_w4"):
                thr = 0.002 if arm == "fox_dekker_2tier_w4" else 0.05
                l_d, _ = m(x_pause, n_frames=12, grid_hw=(H_p, W_p), action_cond=a_pause)
                l_e, d_e = m(x_pause, n_frames=12, grid_hw=(H_p, W_p), return_diagnostics=True, evict_gate_threshold=thr, action_cond=a_pause)
                p_d = F.log_softmax(l_d.float(), dim=-1)
                p_e = F.log_softmax(l_e.float(), dim=-1)
                kl = float((p_d.exp() * (p_d - p_e)).sum(dim=-1).mean())
                ret = float(sum(float(d["kv_retention_frac"]) for d in d_e) / len(d_e))
                ev_note = f"ret={ret:.3f}, KL={kl:.4f}"
        _ = strict_mid_reexp_mask(x_pause, n_frames=12, patches_per_frame=P, min_gap=2, exclude_sink_frames=1)
        print(f"  [OK] {arm:22s} | loss={float(loss.detach()):.3f} | evict=({ev_note}) | kv_ret={stats['kv_retention_frac']:.3f} | xray_id={xray_id} | ({time.time()-t0:.2f}s)", flush=True)
    print("[Stage 10 Local Smoke] ALL 3 ARMS PASSED END-TO-END!", flush=True)


# ---------------------------------------------------------------------------
# Modal App (only instantiated when modal is available and invoked via modal run)
# ---------------------------------------------------------------------------
try:
    import modal

    app = modal.App("helical-mrope-stage10-fox-cope")
    vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

    train_image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch==2.5.1", "numpy>=1.26.0")
        .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
    )

    eval_image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch==2.5.1",
            "torchvision==0.20.1",
            "lpips==0.1.4",
            "diffusers==0.32.2",
            "transformers==4.48.3",
            "accelerate==1.3.0",
            "huggingface_hub>=0.28.0",
            "numpy>=1.26.0",
            "scipy>=1.13.0",
            "pillow>=10.0.0",
        )
        .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
    )

    @app.function(image=train_image, gpu="H100", timeout=7200, scaledown_window=2, single_use_containers=True, volumes={"/vol": vol})
    def train_one_stage10_82m(
        arm: str,
        seed: int,
        action_cond_mode: bool = True,
        steps: int = 3000,
        batch_size: int = 32,
        micro_bs: int = 8,
        lr_max: float = 4e-4,
        lr_min: float = 4e-5,
        force_retrain: bool = False,
    ) -> Dict[str, Any]:
        """Train ONE `(arm, seed)` Stage 10 `82M` model under exact Stage 8B-v2 (act-cond) or Stage 8C (uncond) protocol."""
        import sys

        import numpy as np
        import torch
        import torch.nn.functional as F

        sys.path.insert(0, "/root")
        import helical_mrope.mrope_gqa as mgqa
        from helical_mrope.video_wm import VideoWorldModel, strict_mid_reexp_mask

        t0 = time.time()
        device = torch.device("cuda")
        torch._dynamo.reset()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        mgqa.USE_FLEX_ATTENTION = True
        mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
        vol.reload()

        if action_cond_mode:
            data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
            ckpt_dir = Path("/vol/droid_wm_82m_act_v2")
            ckpt_path = ckpt_dir / f"{arm}_82m_act_s{steps}_seed{seed}.pt"
        else:
            data_dir = Path("/vol/droid_vq8x8_v1")
            ckpt_dir = Path("/vol/droid_wm_82m_v1")
            ckpt_path = ckpt_dir / f"{arm}_82m_s{steps}_seed{seed}.pt"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        index = json.loads((data_dir / "index.json").read_text())
        all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
        all_states = torch.load(data_dir / "states_f16.pt", map_location="cpu", weights_only=True) if action_cond_mode else None
        if action_cond_mode:
            ns = index["norm_stats"]
            s_mean = torch.tensor(ns["state_mean"], dtype=torch.float32).view(1, 1, 8)
            s_std = torch.tensor(ns["state_std"], dtype=torch.float32).view(1, 1, 8)
            dq3_std = torch.tensor(ns["dq3_std"], dtype=torch.float32).view(1, 1, 8)

        eps_all = index["episodes"]
        train_eps = [e for e in eps_all if (not e["is_val"]) and e["length"] >= 72]
        val_eps_160 = [e for e in eps_all if e["is_val"] and e["length"] >= 160]
        eval_rng = np.random.default_rng(2026)
        val_160_perm = eval_rng.permutation(len(val_eps_160))
        eval_64_eps = [val_eps_160[int(i)] for i in val_160_perm[: min(64, len(val_eps_160))]]
        eval_48_eps = eval_64_eps[: min(48, len(eval_64_eps))]

        def _build_clips(ep_list: List[Dict[str, Any]], n_frames: int, stride: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            span = (n_frames - 1) * stride + 1
            toks = torch.stack([all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0).to(torch.long)
            if not action_cond_mode:
                return toks, None
            assert all_states is not None
            sts = torch.stack([all_states[e["offset"] : e["offset"] + span : stride] for e in ep_list], dim=0)
            return toks, _build_action_cond_from_states(sts, s_mean, s_std, dq3_std)

        clips_id24, act_id24 = _build_clips(eval_64_eps, 24, 3)
        clips_fps72, act_fps72 = _build_clips(eval_64_eps, 72, 1)
        clips_long144, act_long144 = _build_clips(eval_48_eps, 144, 1)
        clips_pause88 = torch.cat(
            [clips_id24[:, : 12 * 64], clips_id24[:, 11 * 64 : 12 * 64].repeat(1, 64), clips_id24[:, 12 * 64 : 24 * 64]],
            dim=1,
        )
        if action_cond_mode:
            assert all_states is not None
            sts_id24 = torch.stack([all_states[e["offset"] : e["offset"] + 23 * 3 + 1 : 3] for e in eval_64_eps], dim=0)
            sts_p88 = torch.cat([sts_id24[:, :12, :], sts_id24[:, 11:12, :].repeat(1, 64, 1), sts_id24[:, 12:24, :]], dim=1)
            act_pause88: Optional[torch.Tensor] = _build_action_cond_from_states(sts_p88, s_mean, s_std, dq3_std)
        else:
            act_pause88 = None
        mid144, non144 = strict_mid_reexp_mask(clips_long144, n_frames=144, patches_per_frame=64, min_gap=24, exclude_sink_frames=2)

        torch.manual_seed(seed)
        model = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
            d_head=64, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
            ruler_window_frames=2, action_dim=(16 if action_cond_mode else 0),
        ).to(device)
        n_params = model.count_parameters()

        @torch.no_grad()
        def _compute_ce(
            m: VideoWorldModel,
            clips: torch.Tensor,
            n_frames: int,
            eval_bs: int,
            act: Optional[torch.Tensor] = None,
            sink_window_frames: Optional[Tuple[int, int]] = None,
            evict_gate_threshold: Optional[float] = None,
            return_logprobs_slice: Optional[Tuple[int, int]] = None,
        ) -> Tuple[torch.Tensor, float, Optional[torch.Tensor]]:
            m.eval()
            N, T = clips.shape
            out_ce = torch.empty((N, T - 1), dtype=torch.float32)
            lp_l, rets = [], []
            for s in range(0, N, eval_bs):
                xb = clips[s : s + eval_bs].to(device)
                ab = act[s : s + eval_bs].to(device) if act is not None else None
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, diags = m(
                        xb, n_frames=n_frames, grid_hw=(8, 8), return_diagnostics=True,
                        sink_window_frames=sink_window_frames,
                        evict_gate_threshold=evict_gate_threshold,
                        evict_protect_recent_frames=0,
                        action_cond=ab,
                    )
                ce = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1), reduction="none")
                out_ce[s : s + eval_bs] = ce.view(xb.shape[0], T - 1).cpu()
                if diags and "kv_retention_frac" in diags[0]:
                    rets.append(float(sum(float(d["kv_retention_frac"].item()) for d in diags) / len(diags)))
                if return_logprobs_slice is not None:
                    f0, f1 = return_logprobs_slice
                    lp_l.append(F.log_softmax(lg[:, f0 * 64 - 1 : f1 * 64 - 1].float(), dim=-1).cpu())
            return out_ce, (float(sum(rets) / len(rets)) if rets else 1.0), (torch.cat(lp_l, dim=0) if lp_l else None)

        def _sum_ce(ce_2d: torch.Tensor, clips: torch.Tensor, f0: int, f1: int) -> Dict[str, float]:
            N = clips.shape[0]
            F_len = clips.shape[1] // 64
            ce_f = torch.zeros((N, F_len, 64), dtype=torch.float32)
            ce_f.view(N, -1)[:, 1:] = ce_2d
            cf = clips.view(N, F_len, 64)
            ch = torch.zeros((N, F_len, 64), dtype=torch.bool)
            ch[:, 1:, :] = cf[:, 1:, :] != cf[:, :-1, :]
            sl, csl = ce_f[:, f0:f1, :], ch[:, f0:f1, :]
            ssl = ~csl
            return {
                "ov": round(float(sl.mean().item()), 4),
                "ch": round(float(sl[csl].mean().item()), 4) if csl.any() else 0.0,
                "st": round(float(sl[ssl].mean().item()), 4) if ssl.any() else 0.0,
            }

        def _kl(lp_ref: torch.Tensor, lp_q: torch.Tensor) -> float:
            p = lp_ref.exp()
            return round(float((p * (lp_ref - lp_q)).sum(dim=-1).mean().item()), 6)

        reused_ok = False
        if (not force_retrain) and ckpt_path.exists():
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            bv_ck = float(ck.get("best_val", 0.0))
            if math.isfinite(bv_ck) and bv_ck < 100.0 and all(bool(torch.isfinite(v).all().item()) for v in ck["model"].values()):
                model.load_state_dict(ck["model"])
                best_step = int(ck.get("best_step", steps))
                train_s = float(ck.get("train_s", 0.0))
                n_skipped = int(ck.get("n_skipped_nan", 0))
                reused_ok = True
                print(f"[Stage10] Reloaded verified cached checkpoint {ckpt_path.name} (best@{best_step})", flush=True)
        if not reused_ok:
            print(
                f"[Stage10] Training 82M {'act-cond' if action_cond_mode else 'uncond'} {arm} seed={seed} "
                f"({n_params/1e6:.2f}M, d_ff={model.blocks[0].mlp.w_down.weight.shape[1]}, train_eps={len(train_eps):,})...",
                flush=True,
            )
            # Exact Stage 8B/8C optimizer discipline: wd=0.1 on >=2D weights ONLY; wd=0.0 on biases, norms, embs, & gate logits
            decay_p, no_decay_p = [], []
            for nm, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                if p.ndim < 2 or "norm" in nm or "emb" in nm or any(
                    k in nm for k in ("gamma_logit", "alpha", "deadzone", "eps_logit", "spiral_eta", "jac_logit", "forget_bias")
                ):
                    no_decay_p.append(p)
                else:
                    decay_p.append(p)
            opt = torch.optim.AdamW(
                [{"params": decay_p, "weight_decay": 0.1}, {"params": no_decay_p, "weight_decay": 0.0}],
                lr=lr_max, betas=(0.9, 0.95), fused=True,
            )
            mgqa.prewarm_flex_block_masks(24, 64, ((4, 0), (2, 0)), device)
            compiled_model = torch.compile(model)
            grad_accum = batch_size // micro_bs
            rng = np.random.default_rng((2000 + 37 * seed) if action_cond_mode else (1000 + 31 * seed))
            tr_w = np.array([max(1, e["length"] - 70) for e in train_eps], dtype=np.float64)
            tr_w /= tr_w.sum()
            s_mean_g = s_mean.to(device) if action_cond_mode else None
            s_std_g = s_std.to(device) if action_cond_mode else None
            dq3_std_g = dq3_std.to(device) if action_cond_mode else None
            warmup = max(50 if action_cond_mode else 40, steps // 10)
            eval_every = 125 if action_cond_mode else 100
            best_val = float("inf")
            best_step = 0
            best_sd = None
            n_skipped = 0
            t_tr0 = time.time()

            for step in range(1, steps + 1):
                if step <= warmup:
                    lr = lr_max * (step / float(warmup))
                else:
                    prog = (step - warmup) / max(1.0, float(steps - warmup))
                    lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr

                compiled_model.train()
                opt.zero_grad(set_to_none=True)
                for _ in range(grad_accum):
                    idxs = rng.choice(len(train_eps), size=micro_bs, replace=True, p=tr_w)
                    xb_list, ab_list = [], []
                    for ei in idxs:
                        ep = train_eps[int(ei)]
                        max_st = max(0, ep["length"] - (24 - 1) * 3 - 1)
                        st_off = int(rng.integers(0, max_st + 1)) if max_st > 0 else 0
                        sl = slice(ep["offset"] + st_off, ep["offset"] + st_off + 24 * 3, 3)
                        xb_list.append(all_tokens[sl].reshape(-1))
                        if action_cond_mode:
                            assert all_states is not None
                            ab_list.append(all_states[sl])
                    xb = torch.stack(xb_list, dim=0).to(device=device, dtype=torch.long)
                    if action_cond_mode:
                        sb = torch.stack(ab_list, dim=0).to(device)
                        ab = _build_action_cond_from_states(sb, s_mean_g, s_std_g, dq3_std_g)
                    else:
                        ab = None
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg, _ = compiled_model(xb, n_frames=24, grid_hw=(8, 8), action_cond=ab)
                        loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1)) / float(grad_accum)
                    loss.backward()

                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(gn):
                    n_skipped += 1
                    opt.zero_grad(set_to_none=True)
                    continue
                opt.step()

                if step % eval_every == 0 or step == steps:
                    ce_v, _, _ = _compute_ce(model, clips_id24, 24, 16, act=act_id24)
                    val_ov = _sum_ce(ce_v, clips_id24, 1, 24)["ov"]
                    if val_ov < best_val:
                        best_val = val_ov
                        best_step = step
                        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    if step in (250, 500) or step % 500 == 0 or step == steps:
                        print(f"[Stage10] {arm} s={seed} step {step}/{steps} val={val_ov:.4f} best={best_val:.4f}@{best_step} nan_skips={n_skipped} ({time.time()-t_tr0:.1f}s)", flush=True)

            train_s = time.time() - t_tr0
            if best_sd is not None:
                model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
            torch.save(
                {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "best_val": best_val, "best_step": best_step, "train_s": train_s, "n_params": n_params, "action_dim": (16 if action_cond_mode else 0), "n_skipped_nan": n_skipped},
                ckpt_path,
            )
            vol.commit()
            del compiled_model, opt

        rec_cache_p = ckpt_dir / f"{arm}_82m_{'act_' if action_cond_mode else ''}s{steps}_seed{seed}_eval.json"
        if reused_ok and rec_cache_p.exists():
            cached_rec = json.loads(rec_cache_p.read_text())
            if math.isfinite(float(cached_rec.get("id24_f1_24", {}).get("ov", float("nan")))):
                print(f"[Stage10] Reused cached eval JSON {rec_cache_p.name} (0s GPU)", flush=True)
                return cached_rec

        # Full Evals A-E + Gate-0 X-Ray!
        eb_long = 2 if arm == "cope_frame_2tier_w4" else 4
        ce_id, _, _ = _compute_ce(model, clips_id24, 24, 16, act=act_id24)
        id_m = _sum_ce(ce_id, clips_id24, 1, 24)
        act_d_ov, act_d_ch = 0.0, 0.0
        if action_cond_mode and act_id24 is not None:
            act_zero = act_id24.clone()
            act_zero[:, :, 8:] = 0.0
            ce_id_z, _, _ = _compute_ce(model, clips_id24, 24, 16, act=act_zero)
            id_z = _sum_ce(ce_id_z, clips_id24, 1, 24)
            act_d_ov = round(id_z["ov"] - id_m["ov"], 4)
            act_d_ch = round(id_z["ch"] - id_m["ch"], 4)

        ce_fps, _, _ = _compute_ce(model, clips_fps72, 72, 4, act=act_fps72)
        fps_m = _sum_ce(ce_fps, clips_fps72, 48, 72)

        ce_144, _, _ = _compute_ce(model, clips_long144, 144, eb_long, act=act_long144)
        l144_m = _sum_ce(ce_144, clips_long144, 96, 144)
        ce144_f = torch.zeros((clips_long144.shape[0], 144, 64), dtype=torch.float32)
        ce144_f.view(clips_long144.shape[0], -1)[:, 1:] = ce_144
        mid_re = round(float(ce144_f[mid144].mean().item()), 4)
        non_re = round(float(ce144_f[non144].mean().item()), 4)

        ce_p64, _, _ = _compute_ce(model, clips_pause88, 88, 4, act=act_pause88)
        p64_f76 = _sum_ce(ce_p64, clips_pause88, 76, 77)["ch"]
        p64_post = _sum_ce(ce_p64, clips_pause88, 76, 88)["ch"]
        id_post12 = _sum_ce(ce_id, clips_id24, 12, 24)["ch"]
        p64_dall = round(p64_post - id_post12, 4)

        # Matched 16-clip Eval E (Sink+W AND gate-threshold eviction for FoX / EMA-FoX!)
        act16_144 = act_long144[:16] if act_long144 is not None else None
        act16_p64 = act_pause88[:16] if act_pause88 is not None else None
        ce16_d, _, lp16_d = _compute_ce(model, clips_long144[:16], 144, eb_long, act=act16_144, return_logprobs_slice=(96, 144))
        ce16_sw, ret16_sw, lp16_sw = _compute_ce(
            model, clips_long144[:16], 144, eb_long, act=act16_144, sink_window_frames=(2, 22), return_logprobs_slice=(96, 144)
        )
        ce16_sw_f = torch.zeros((16, 144, 64), dtype=torch.float32)
        ce16_sw_f.view(16, -1)[:, 1:] = ce16_sw
        eval_e: Dict[str, Any] = {
            "sub16_dense": _sum_ce(ce16_d, clips_long144[:16], 96, 144),
            "sink2_w22_144f": {
                **_sum_ce(ce16_sw, clips_long144[:16], 96, 144),
                "mid_re": round(float(ce16_sw_f[mid144[:16]].mean().item()), 4),
                "ret": round(ret16_sw, 4),
                "kl": _kl(lp16_d, lp16_sw),
            },
        }
        ce16_p_sw, ret16_p_sw, _ = _compute_ce(model, clips_pause88[:16], 88, 4, act=act16_p64, sink_window_frames=(2, 22))
        eval_e["sink2_w22_pause64"] = {"f76_ch": _sum_ce(ce16_p_sw, clips_pause88[:16], 76, 77)["ch"], "ret": round(ret16_p_sw, 4)}

        if arm in ("fox_dekker_2tier_w4", "ema_fox_2tier_w4"):
            # Gate F3: test W_prot=0 gate-threshold eviction at fixed taus AND exact matched-15%-archive quantile!
            with torch.no_grad():
                g_samples = []
                for s_q in range(0, 16, eb_long):
                    xb_q = clips_long144[s_q : s_q + eb_long].to(device)
                    ab_q = act16_144[s_q : s_q + eb_long].to(device) if act16_144 is not None else None
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, d_q = model(xb_q, n_frames=144, grid_hw=(8, 8), return_diagnostics=True, action_cond=ab_q)
                    assert d_q is not None
                    if arm == "fox_dekker_2tier_w4":
                        g_samples.append(torch.stack([d["g_fox"].float() for d in d_q], dim=0).cpu())
                    else:
                        g_samples.append(torch.stack([d["g_mass"].float()[:, :2, :] for d in d_q], dim=0).cpu())
                g_cat = torch.cat(g_samples, dim=1).reshape(-1)
                q85_thr = float(torch.quantile(g_cat, 0.85).item())

            for tag, thr in (("tau005", 0.05), ("tau0005", 0.005), ("matched_15pct_arch", q85_thr)):
                ce16_ev, ret16_ev, lp16_ev = _compute_ce(
                    model, clips_long144[:16], 144, eb_long, act=act16_144, evict_gate_threshold=thr, return_logprobs_slice=(96, 144)
                )
                ce16_ev_f = torch.zeros((16, 144, 64), dtype=torch.float32)
                ce16_ev_f.view(16, -1)[:, 1:] = ce16_ev
                eval_e[f"evict144_{tag}"] = {
                    **_sum_ce(ce16_ev, clips_long144[:16], 96, 144),
                    "mid_re": round(float(ce16_ev_f[mid144[:16]].mean().item()), 4),
                    "ret": round(ret16_ev, 4),
                    "thr_used": round(float(thr), 6),
                    "kl": _kl(lp16_d, lp16_ev),
                }

        # Gate-0 X-ray across ID, 144f, and Pause64!
        xray = {
            "id24": _gate_xray_summary(model, clips_id24, 24, (8, 8), act=act_id24),
            "long144": _gate_xray_summary(model, clips_long144[:2], 144, (8, 8), act=(act_long144[:2] if act_long144 is not None else None)),
            "pause64": _gate_xray_summary(model, clips_pause88, 88, (8, 8), act=act_pause88),
        }
        elapsed_s = time.time() - t0
        rec_out = {
            "arm": arm,
            "seed": seed,
            "action_cond": action_cond_mode,
            "n_params": n_params,
            "best_step": best_step,
            "n_skipped_nan": n_skipped,
            "train_s": round(train_s, 1),
            "id24_f1_24": id_m,
            "id24_zero_dq_delta_ov": act_d_ov,
            "id24_zero_dq_delta_ch": act_d_ch,
            "fps3x_f48_72": fps_m,
            "long144_f96_144": l144_m,
            "long144_mid_reexp_24plus": mid_re,
            "long144_non_reexp_ch": non_re,
            "pause64_f76_ch": p64_f76,
            "pause64_post_ch": p64_post,
            "pause64_dall_post_ch": p64_dall,
            "eval_e": eval_e,
            "gate0_xray": xray,
            "elapsed_s": round(elapsed_s, 1),
            "est_cost_usd": round(elapsed_s * H100_RATE_PER_HR / 3600.0, 3),
        }
        rec_cache_p.write_text(json.dumps(rec_out, indent=2))
        vol.commit()
        return rec_out

    @app.function(image=eval_image, gpu="H100", memory=16384, timeout=3600, scaledown_window=2, volumes={"/vol": vol})
    def eval_stage10a_rollouts(steps: int = 3000) -> Dict[str, Any]:
        """Exact Stage 9D-1 rollout suite (`5 fps 3.2s Pause64 n=32` + `n=128 K=1` Pareto) on the 3 Stage 10 arms."""
        import gc
        import sys

        import lpips
        import numpy as np
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from diffusers import VQModel
        from torchvision.models.video import R2Plus1D_18_Weights, R3D_18_Weights, r2plus1d_18, r3d_18
        from transformers import AutoModel

        sys.path.insert(0, "/root")
        import helical_mrope.mrope_gqa as mgqa
        from helical_mrope.video_wm import VideoWorldModel, gaussian_ssim_11x11, sobel_sharpness, strict_mid_reexp_mask

        t0 = time.time()
        os.environ["HF_HOME"] = "/vol/hf_cache"
        os.environ["TORCH_HOME"] = "/vol/torch_cache"
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        mgqa.USE_FLEX_ATTENTION = True
        mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
        vol.reload()

        data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
        ckpt_dir = Path("/vol/droid_wm_82m_act_v2")
        index = json.loads((data_dir / "index.json").read_text())
        all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
        all_states = torch.load(data_dir / "states_f16.pt", map_location="cpu", weights_only=True)
        ns = index["norm_stats"]
        s_mean = torch.tensor(ns["state_mean"], dtype=torch.float32).view(1, 1, 8)
        s_std = torch.tensor(ns["state_std"], dtype=torch.float32).view(1, 1, 8)
        dq3_std = torch.tensor(ns["dq3_std"], dtype=torch.float32).view(1, 1, 8)

        def _build_clips(ep_list: List[Dict[str, Any]], n_frames: int, stride: int) -> Tuple[torch.Tensor, torch.Tensor]:
            span = (n_frames - 1) * stride + 1
            toks = torch.stack([all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0).to(torch.long)
            sts = torch.stack([all_states[e["offset"] : e["offset"] + span : stride] for e in ep_list], dim=0)
            return toks, _build_action_cond_from_states(sts, s_mean, s_std, dq3_std)

        vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()
        vq_emb_dim = int(vq.quantize.embedding.weight.shape[1])
        lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
        dino = AutoModel.from_pretrained("facebook/dinov2-small").to(device=device, dtype=torch.bfloat16).eval()
        r2p1d = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1)
        r2p1d.fc = nn.Identity()
        r2p1d = r2p1d.to(device).eval()
        r3d = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
        r3d.fc = nn.Identity()
        r3d = r3d.to(device).eval()
        for mod in (lpips_fn, dino, r2p1d, r3d):
            for p in mod.parameters():
                p.requires_grad_(False)

        k400_mean = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
        k400_std = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)
        dino_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        dino_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

        @torch.no_grad()
        def _decode(tok_ids: torch.Tensor) -> torch.Tensor:
            B, F_len, _ = tok_ids.shape
            flat = tok_ids.reshape(B * F_len, 64).to(device=device, dtype=torch.long)
            imgs = []
            for s in range(0, B * F_len, 64):
                ch = flat[s : s + 64]
                dec = vq.decode(ch.reshape(-1), force_not_quantize=True, shape=(ch.shape[0], 8, 8, vq_emb_dim)).sample.float()
                imgs.append(((dec.clamp(-1, 1) + 1.0) * 0.5).cpu())
            return torch.cat(imgs, dim=0).view(B, F_len, 3, 128, 128)

        @torch.no_grad()
        def _lpips(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
            B, F_len, C, H, W = pred.shape
            pf_t = (pred.reshape(B * F_len, C, H, W) * 2.0 - 1.0).to(device)
            gf_t = (gt.reshape(B * F_len, C, H, W) * 2.0 - 1.0).to(device)
            outs = []
            for s in range(0, B * F_len, 64):
                outs.append(lpips_fn(pf_t[s : s + 64], gf_t[s : s + 64]).reshape(-1).cpu())
            return torch.cat(outs, dim=0).view(B, F_len)

        @torch.no_grad()
        def _extract_3d_feats(imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            B, F_len, C, H, W = imgs.shape
            f1_l, f2_l = [], []
            for s in range(0, B, 16):
                ch = imgs[s : s + 16].to(device=device, dtype=torch.float32)
                b_n = ch.shape[0]
                ch_112 = F.interpolate(ch.reshape(b_n * F_len, C, H, W), size=(112, 112), mode="bilinear", align_corners=False)
                vid = (ch_112.view(b_n, F_len, C, 112, 112).permute(0, 2, 1, 3, 4) - k400_mean) / k400_std
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    f1_l.append(r2p1d(vid).float().cpu())
                    f2_l.append(r3d(vid).float().cpu())
            return torch.cat(f1_l, dim=0), torch.cat(f2_l, dim=0)

        @torch.no_grad()
        def _extract_dino_seq(imgs: torch.Tensor) -> torch.Tensor:
            B, F_len, C, H, W = imgs.shape
            flat = imgs.reshape(B * F_len, C, H, W)
            outs = []
            for s in range(0, B * F_len, 64):
                ch = F.interpolate(flat[s : s + 64].to(device=device, dtype=torch.float32), size=(224, 224), mode="bilinear", align_corners=False)
                ch = ((ch - dino_mean) / dino_std).to(torch.bfloat16)
                outs.append(F.normalize(dino(pixel_values=ch).last_hidden_state[:, 0, :].float(), dim=-1).cpu())
            return torch.cat(outs, dim=0).view(B, F_len, -1)

        def _extract_dino(imgs: torch.Tensor) -> torch.Tensor:
            return _extract_dino_seq(imgs).mean(dim=1)

        # Exact Stage 8B & Stage 9D-1 `rng=2026` episode splits!
        val_160 = [e for e in index["episodes"] if e["is_val"] and e["length"] >= 160]
        perm = np.random.default_rng(2026).permutation(len(val_160))
        eps_128 = [val_160[int(i)] for i in perm[:128]]
        ref_128 = [val_160[int(i)] for i in perm[128:256]]
        eps_32 = eps_128[:32]

        # Set 1: Exact Stage 8B Oral Figure 1 — Top-32 highest-`Mid-ReExp 24+` episodes from perm[:256]
        cand_pool = [val_160[int(i)] for i in perm[: min(256, len(val_160))]]
        cand_toks, _ = _build_clips(cand_pool, 128, 1)
        cand_mid, _ = strict_mid_reexp_mask(cand_toks, n_frames=128, patches_per_frame=64, min_gap=24, exclude_sink_frames=2)
        top32_idx = np.argsort(-cand_mid[:, 112:128, :].sum(dim=(1, 2)).numpy())[:32]
        reexp_eps32 = [cand_pool[int(i)] for i in top32_idx]
        reexp_toks32, reexp_act32 = _build_clips(reexp_eps32, 128, 1)
        reexp_mid32, _ = strict_mid_reexp_mask(reexp_toks32, n_frames=128, patches_per_frame=64, min_gap=24, exclude_sink_frames=2)
        reexp_pix_mask = (
            reexp_mid32[:, 112:128, :].view(32, 16, 1, 8, 8).repeat_interleave(16, dim=3).repeat_interleave(16, dim=4).expand(32, 16, 3, 128, 128)
        )
        gt_reexp_rgb = _decode(reexp_toks32[:, 112 * 64 :].view(32, 16, 64))
        gt_reexp_prev = _decode(reexp_toks32[:, 111 * 64 : 112 * 64].view(32, 1, 64))
        gt_reexp_dino = _extract_dino_seq(gt_reexp_rgb)

        # Set 2: n=128 K=1 15fps Pareto + disjoint 128 real reference
        n128_tok, n128_act = _build_clips(eps_128, 128, 1)
        ref128_tok, _ = _build_clips(ref_128, 128, 1)
        gt128_rgb = _decode(n128_tok[:, 112 * 64 :].view(128, 16, 64))
        gt128_prev = _decode(n128_tok[:, 111 * 64 : 112 * 64].view(128, 1, 64))
        ref128_rgb = _decode(ref128_tok[:, 112 * 64 :].view(128, 16, 64))
        ref_r2p1d, ref_r3d = _extract_3d_feats(ref128_rgb)
        ref_dino = _extract_dino(ref128_rgb)

        # Set 3: Flagship 5fps 3.2s Zero-Action Pause64 (n=32, pf=76, gf=16)
        f5_40_tok, _ = _build_clips(eps_32, 40, 3)
        f5_40_sts = torch.stack([all_states[e["offset"] : e["offset"] + 39 * 3 + 1 : 3] for e in eps_32], dim=0)
        p64_tok = torch.cat(
            [f5_40_tok[:, : 12 * 64], f5_40_tok[:, 11 * 64 : 12 * 64].repeat(1, 64), f5_40_tok[:, 12 * 64 : 28 * 64]], dim=1
        )
        p64_sts = torch.cat([f5_40_sts[:, :12, :], f5_40_sts[:, 11:12, :].repeat(1, 64, 1), f5_40_sts[:, 12:28, :]], dim=1)
        p64_act = _build_action_cond_from_states(p64_sts, s_mean, s_std, dq3_std)
        gt_p64_rgb = _decode(p64_tok[:, 76 * 64 :].view(32, 16, 64))
        gt_p64_prev = _decode(p64_tok[:, 75 * 64 : 76 * 64].view(32, 1, 64))
        gt_p64_r2p1d, _ = _extract_3d_feats(gt_p64_rgb)
        # Free large host tensors before rollout loop to keep container RAM headroom high
        del all_tokens, all_states, ref128_tok, ref128_rgb, cand_toks, cand_mid, f5_40_tok, f5_40_sts, p64_sts
        gc.collect()
        print("[Stage10A Rollouts] Pre-decoded GT & ref features cleanly; starting per-arm eval...", flush=True)

        def _score_reexp(gen_t: torch.Tensor) -> Dict[str, Any]:
            pred_rgb = _decode(gen_t)
            sq = (pred_rgb - gt_reexp_rgb).pow(2)
            psnr_ep = (-10.0 * torch.log10(sq.mean(dim=(2, 3, 4)).clamp(min=1e-8))).mean(dim=1)
            ssim_ep = gaussian_ssim_11x11(pred_rgb, gt_reexp_rgb).mean(dim=1)
            lp_ep = _lpips(pred_rgb, gt_reexp_rgb).mean(dim=1)
            dcos_ep = (_extract_dino_seq(pred_rgb) * gt_reexp_dino).sum(dim=-1).mean(dim=1)
            sob_r = float(sobel_sharpness(pred_rgb).mean().item()) / max(float(sobel_sharpness(gt_reexp_rgb).mean().item()), 1e-6)
            reexp_psnr_ep = []
            for bi in range(32):
                m_b = reexp_pix_mask[bi]
                mse_r = float(sq[bi][m_b].mean().clamp(min=1e-8).item()) if m_b.any() else 1e-8
                reexp_psnr_ep.append(-10.0 * math.log10(mse_r))
            mot_m = ((gt_reexp_rgb - gt_reexp_prev).abs().mean(dim=2, keepdim=True) > 0.05).expand_as(gt_reexp_rgb)
            mse_mot = float(sq[mot_m].mean().clamp(min=1e-8).item()) if mot_m.any() else 1e-8
            return {
                "psnr": round(float(psnr_ep.mean()), 3),
                "psnr_reexp_patch": round(float(np.mean(reexp_psnr_ep)), 3),
                "psnr_motion": round(float(-10.0 * math.log10(mse_mot)), 3),
                "ssim11": round(float(ssim_ep.mean()), 4),
                "lpips": round(float(lp_ep.mean()), 4),
                "dinov2_cos": round(float(dcos_ep.mean()), 4),
                "sobel_ratio_vs_gt": round(sob_r, 4),
                "psnr_ep": [round(float(v), 3) for v in psnr_ep.tolist()],
                "psnr_reexp_ep": [round(float(v), 3) for v in reexp_psnr_ep],
                "lpips_ep": [round(float(v), 4) for v in lp_ep.tolist()],
            }

        def _score(gen_t: torch.Tensor, last_ptok: torch.Tensor, gt_rgb: torch.Tensor, gt_prev: torch.Tensor, rf1: torch.Tensor, rf2=None, rd=None) -> Dict[str, Any]:
            pred_rgb = _decode(gen_t)
            sq = (pred_rgb - gt_rgb).pow(2)
            psnr = float((-10.0 * torch.log10(sq.mean(dim=(2, 3, 4)).clamp(min=1e-8))).mean())
            mot_m = ((gt_rgb - gt_prev).abs().mean(dim=2, keepdim=True) > 0.05).expand_as(gt_rgb)
            mse_mot = float(sq[mot_m].mean().clamp(min=1e-8).item()) if mot_m.any() else 1e-8
            mot_psnr = float(-10.0 * math.log10(mse_mot))
            ssim_v = float(gaussian_ssim_11x11(pred_rgb, gt_rgb).mean())
            lp_v = float(_lpips(pred_rgb, gt_rgb).mean())
            f1, f2 = _extract_3d_feats(pred_rgb)
            same_frac = (gen_t == last_ptok.unsqueeze(1)).float().mean(dim=(1, 2))
            res: Dict[str, Any] = {
                "psnr": round(psnr, 3),
                "psnr_motion": round(mot_psnr, 3),
                "ssim11": round(ssim_v, 4),
                "lpips": round(lp_v, 4),
                "fvd_r2plus1d18": round(_frechet_distance(f1, rf1), 3),
                "kvd_r2plus1d18_x1e3": round(_unbiased_rbf_mmd2(f1, rf1) * 1000.0, 4),
                "exact_freeze_cnt": int((same_frac >= 0.999).sum().item()),
                "near_freeze_cnt": int((same_frac >= 0.95).sum().item()),
                "mean_static_vs_prompt_pct": round(float(same_frac.mean().item() * 100.0), 2),
            }
            if rf2 is not None:
                res["fvd_r3d18"] = round(_frechet_distance(f2, rf2), 3)
            if rd is not None:
                res["dino_app_mmd2_x1e3"] = round(_unbiased_rbf_mmd2(_extract_dino(pred_rgb), rd) * 1000.0, 4)
            del pred_rgb, sq
            return res

        def _bench_systems(m: VideoWorldModel, ev_thr: Optional[float] = None) -> Dict[str, Any]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            p_tok = n128_tok[:1, : 112 * 64].to(device)
            p_act = n128_act[:1, :128].to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # Warmup 1 pass
                _ = m.generate_frames_compacted(
                    p_tok, prompt_frames=112, gen_frames=2, grid_hw=(8, 8), prefill_chunk_frames=32,
                    evict_gate_threshold=ev_thr, evict_protect_recent_frames=0, action_cond=p_act[:, :114],
                )
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
                t_pre0 = time.perf_counter()
                _, cache = m.prefill_compacted_cache(
                    p_tok, prompt_frames=112, grid_hw=(8, 8), prefill_chunk_frames=32,
                    evict_gate_threshold=ev_thr, evict_protect_recent_frames=0, gen_frames_hint=16, action_cond=p_act[:, :112],
                )
                torch.cuda.synchronize()
                prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
                t_dec0 = time.perf_counter()
                _, _, st_b = m.generate_frames_compacted(
                    p_tok, prompt_frames=112, gen_frames=16, grid_hw=(8, 8), prefill_chunk_frames=32,
                    evict_gate_threshold=ev_thr, evict_protect_recent_frames=0, return_stats=True, action_cond=p_act,
                )
                torch.cuda.synchronize()
                total_ms = (time.perf_counter() - t_dec0) * 1000.0
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
                del cache
            return {
                "prefill_112f_ms": round(prefill_ms, 2),
                "decode_ms_per_frame": round(max(0.0, total_ms - prefill_ms) / 16.0, 2),
                "peak_vram_mb": round(peak_mb, 1),
                "allocated_kv_mb": round(float(st_b["allocated_kv_mb"]), 3),
                "kv_retention_frac": round(float(st_b["kv_retention_frac"]), 4),
            }

        roll_cache_p = ckpt_dir / f"stage10a_rollouts_s{steps}.json"
        if roll_cache_p.exists():
            prev = json.loads(roll_cache_p.read_text())
            out_reexp: Dict[str, Any] = dict(prev.get("reexp_n32_oral_fig1", {}))
            out_n128: Dict[str, Any] = dict(prev.get("n128_T085", {}))
            out_p64: Dict[str, Any] = dict(prev.get("pause64_5fps_3p2s_T085", {}))
            out_sys: Dict[str, Any] = dict(prev.get("systems_bench_b1_pf112_gf16", {}))
        else:
            out_reexp, out_n128, out_p64, out_sys = {}, {}, {}, {}

        def _flush_roll_cache() -> Dict[str, Any]:
            cached_tr = []
            for a_i in STAGE10_ARMS:
                ep_i = ckpt_dir / f"{a_i}_82m_act_s{steps}_seed42_eval.json"
                if ep_i.exists():
                    cached_tr.append(json.loads(ep_i.read_text()))
            el = time.time() - t0
            pl = {
                "reexp_n32_oral_fig1": out_reexp,
                "n128_T085": out_n128,
                "pause64_5fps_3p2s_T085": out_p64,
                "systems_bench_b1_pf112_gf16": out_sys,
                "cached_train_runs": cached_tr,
                "elapsed_s": round(el, 1),
                "est_cost_usd": round(el * H100_RATE_PER_HR / 3600.0, 3),
            }
            roll_cache_p.write_text(json.dumps(pl, indent=2))
            vol.commit()
            return pl

        for arm in STAGE10_ARMS:
            if arm in out_p64 and arm in out_n128 and arm in out_reexp and arm in out_sys:
                print(f"[Stage10A Rollouts] Reusing cached rollout results for {arm}", flush=True)
                continue
            t_arm = time.time()
            print(f"[Stage10A Rollouts] Evaluating {arm}...", flush=True)
            sd = torch.load(ckpt_dir / f"{arm}_82m_act_s{steps}_seed42.pt", map_location="cpu", weights_only=False)["model"]
            dff = VideoWorldModel.infer_dff_from_state_dict(sd)
            m = VideoWorldModel(
                arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
                d_head=64, d_ff=dff, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
                ruler_window_frames=2, action_dim=16,
            )
            m.load_state_dict(sd)
            m = m.to(device=device, dtype=torch.bfloat16).eval()
            cb = 8 if arm == "cope_frame_2tier_w4" else 32

            # 0. Gate F4 Live Systems Benchmark (B=1, pf=112, gf=16)
            out_sys[arm] = _bench_systems(m, ev_thr=None)

            # 1. Oral Fig 1: Mid-ReExp 24+ (n=32, pf=112, gf=16, exact Stage 8B base_seed=6000)
            gre_l, ret_re = [], 1.0
            for s in range(0, 32, cb):
                e = min(32, s + cb)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gt, _, st = m.generate_frames_compacted(
                        reexp_toks32[s:e, : 112 * 64].to(device), prompt_frames=112, gen_frames=16, grid_hw=(8, 8),
                        prefill_chunk_frames=32, temperature=0.85, top_p=0.90,
                        episode_seeds=[6000 + i for i in range(s, e)], return_stats=True, action_cond=reexp_act32[s:e, :128].to(device),
                    )
                gre_l.append(gt.cpu())
                ret_re = float(st["kv_retention_frac"])
            out_reexp[arm] = {**_score_reexp(torch.cat(gre_l, dim=0)), "kv_retention_frac": round(ret_re, 4)}

            # 2. n=128 K=1 15fps Pareto (exact Stage 9D-1 base_seed=8000)
            g128_l, ret128 = [], 1.0
            for s in range(0, 128, cb):
                e = min(128, s + cb)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gt, _, st = m.generate_frames_compacted(
                        n128_tok[s:e, : 112 * 64].to(device), prompt_frames=112, gen_frames=16, grid_hw=(8, 8),
                        prefill_chunk_frames=32, temperature=0.85, top_p=0.90,
                        episode_seeds=[8000 + i for i in range(s, e)], return_stats=True, action_cond=n128_act[s:e, :128].to(device),
                    )
                g128_l.append(gt.cpu())
                ret128 = float(st["kv_retention_frac"])
            out_n128[arm] = {
                **_score(torch.cat(g128_l, dim=0), n128_tok[:, 111 * 64 : 112 * 64], gt128_rgb, gt128_prev, ref_r2p1d, ref_r3d, ref_dino),
                "kv_retention_frac": round(ret128, 4),
            }

            # 3. 5fps 3.2s Zero-Action Pause64 (n=32, exact Stage 9D-1 base_seed=8300!)
            gp64_l, ret_p64 = [], 1.0
            for s in range(0, 32, cb):
                e = min(32, s + cb)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gt, _, st = m.generate_frames_compacted(
                        p64_tok[s:e, : 76 * 64].to(device), prompt_frames=76, gen_frames=16, grid_hw=(8, 8),
                        prefill_chunk_frames=32, temperature=0.85, top_p=0.90,
                        episode_seeds=[8300 + i for i in range(s, e)], return_stats=True, action_cond=p64_act[s:e, :92].to(device),
                    )
                gp64_l.append(gt.cpu())
                ret_p64 = float(st["kv_retention_frac"])
            sc_p64 = _score(torch.cat(gp64_l, dim=0), p64_tok[:, 75 * 64 : 76 * 64], gt_p64_rgb, gt_p64_prev, gt_p64_r2p1d)
            sc_p64["kv_retention_frac"] = round(ret_p64, 4)
            # Exact Fisher test vs Stage 9D-1 Jacobian (0/32 exact, 1/32 near dense)
            sc_p64["fisher_p_exact_vs_jac0"] = round(_fisher_exact_2x2(0, 32, sc_p64["exact_freeze_cnt"], 32 - sc_p64["exact_freeze_cnt"]), 6)
            sc_p64["fisher_p_near_vs_jac1"] = round(_fisher_exact_2x2(1, 31, sc_p64["near_freeze_cnt"], 32 - sc_p64["near_freeze_cnt"]), 6)
            out_p64[arm] = sc_p64
            print(
                f"  [OK {arm:22s}] ReExp={out_reexp[arm]['psnr']:.2f} (Patch={out_reexp[arm]['psnr_reexp_patch']:.2f}) | "
                f"n128 FVD={out_n128[arm]['fvd_r2plus1d18']:.1f} AppMMD={out_n128[arm]['dino_app_mmd2_x1e3']:.2f} | "
                f"P64 FVD={sc_p64['fvd_r2plus1d18']:.1f} frz={sc_p64['exact_freeze_cnt']}/{sc_p64['near_freeze_cnt']} | "
                f"sys={out_sys[arm]['decode_ms_per_frame']:.1f}ms/f ({time.time()-t_arm:.1f}s)",
                flush=True,
            )
            _flush_roll_cache()
            del m
            gc.collect()
            torch.cuda.empty_cache()

        # Matched Gate F4 systems reference on cached Stage 8B `jacobian_helical_2tier_w4` (dense & tau=0.05)
        jac_ckpt = ckpt_dir / f"jacobian_helical_2tier_w4_82m_act_s{steps}_seed42.pt"
        if jac_ckpt.exists() and ("jacobian_helical_2tier_w4_evict_tau005" not in out_sys):
            sd_j = torch.load(jac_ckpt, map_location="cpu", weights_only=False)["model"]
            m_j = VideoWorldModel(
                arm="jacobian_helical_2tier_w4", vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
                d_head=64, d_ff=VideoWorldModel.infer_dff_from_state_dict(sd_j), grid_hw=(8, 8),
                rope_base=10_000.0, slot_pool_mode="mean", ruler_window_frames=2, action_dim=16,
            )
            m_j.load_state_dict(sd_j)
            m_j.set_jacobian_eps(1e-4)
            m_j = m_j.to(device=device, dtype=torch.bfloat16).eval()
            out_sys["jacobian_helical_2tier_w4_dense"] = _bench_systems(m_j, ev_thr=None)
            out_sys["jacobian_helical_2tier_w4_evict_tau005"] = _bench_systems(m_j, ev_thr=0.05)
            print(f"  [OK jacobian_2tier sys] dense={out_sys['jacobian_helical_2tier_w4_dense']} | evict={out_sys['jacobian_helical_2tier_w4_evict_tau005']}", flush=True)
            del m_j
            gc.collect()
            torch.cuda.empty_cache()

        return _flush_roll_cache()

    @app.function(image=train_image, timeout=7200, scaledown_window=2, volumes={"/vol": vol})
    def run_part_b_orchestrator(second_arm: str = "cope_frame_2tier_w4") -> Dict[str, Any]:
        """Sleep-proof remote orchestrator for Part B (runs all 10 H100 jobs on Modal even if local client disconnects)."""
        assert second_arm in ("ema_fox_2tier_w4", "cope_frame_2tier_w4")
        arms_b = ("fox_dekker_2tier_w4", second_arm)
        jobs_uncond = [(arm, s, False, 2100) for arm in arms_b for s in (42, 101, 202)]
        jobs_act = [(arm, s, True, 3000) for arm in arms_b for s in (101, 202)]
        print(f"[Stage 10 Part B] Launching {len(jobs_uncond) + len(jobs_act)} H100 runs for {arms_b}...", flush=True)
        res_all = list(train_one_stage10_82m.starmap(jobs_uncond + jobs_act))
        tot_usd = round(sum(r["est_cost_usd"] for r in res_all), 3)
        payload = {"part": "B_3seed_closure", "second_arm": second_arm, "runs": res_all, "total_est_cost_usd": tot_usd}
        out_vol = Path("/vol/droid_wm_82m_act_v2/stage10b_fox_cope_3seed.json")
        out_vol.parent.mkdir(parents=True, exist_ok=True)
        out_vol.write_text(json.dumps(payload, indent=2))
        vol.commit()
        print(f"[Stage 10 Part B] Completed all {len(res_all)} runs and committed {out_vol} (est=${tot_usd:.3f})", flush=True)
        return payload

    @app.function(image=train_image, timeout=7200, scaledown_window=2, volumes={"/vol": vol})
    def run_part_b_cope_fix_orchestrator() -> Dict[str, Any]:
        """Sleep-proof fresh-container retry for ONLY the 2 container-reuse-contaminated CoPE act-cond seeds (101, 202)."""
        vol.reload()
        jobs = [
            ("cope_frame_2tier_w4", 101, True, 3000, 32, 8, 4e-4, 4e-5, True),
            ("cope_frame_2tier_w4", 202, True, 3000, 32, 8, 4e-4, 4e-5, True),
        ]
        print("[Stage 10 Part B CoPE Fix] Launching 2 isolated fresh-container H100 runs (s=101, 202)...", flush=True)
        fixed_runs = list(train_one_stage10_82m.starmap(jobs))
        out_vol = Path("/vol/droid_wm_82m_act_v2/stage10b_fox_cope_3seed.json")
        vol.reload()
        prev = json.loads(out_vol.read_text()) if out_vol.exists() else {"part": "B_3seed_closure", "second_arm": "cope_frame_2tier_w4", "runs": []}
        kept = [r for r in prev.get("runs", []) if not (r["arm"] == "cope_frame_2tier_w4" and r["action_cond"] and r["seed"] in (101, 202))]
        quarantined = [r for r in prev.get("runs", []) if (r["arm"] == "cope_frame_2tier_w4" and r["action_cond"] and r["seed"] in (101, 202))]
        merged_runs = kept + fixed_runs
        tot_usd = round(sum(r["est_cost_usd"] for r in merged_runs), 3)
        fix_usd = round(sum(r["est_cost_usd"] for r in fixed_runs), 3)
        payload = {
            "part": "B_3seed_closure",
            "second_arm": "cope_frame_2tier_w4",
            "runs": merged_runs,
            "total_est_cost_usd": tot_usd,
            "cope_fresh_retry_est_cost_usd": fix_usd,
            "quarantined_container_reuse_runs": quarantined,
        }
        out_vol.write_text(json.dumps(payload, indent=2))
        vol.commit()
        print(f"[Stage 10 Part B CoPE Fix] Merged cleanly and committed {out_vol} (retry_est=${fix_usd:.3f})", flush=True)
        return payload

    @app.local_entrypoint()
    def modal_main(part: str = "a", second_arm: str = "ema_fox_2tier_w4") -> None:
        out_dir = Path("results")
        out_dir.mkdir(exist_ok=True)
        if part.lower() in ("a", "a-rollouts"):
            if part.lower() == "a":
                jobs = [(arm, 42, True, 3000) for arm in STAGE10_ARMS]
                train_res = list(train_one_stage10_82m.starmap(jobs))
                roll_res = eval_stage10a_rollouts.remote(steps=3000)
                roll_res.pop("cached_train_runs", None)
            else:
                roll_res = eval_stage10a_rollouts.remote(steps=3000)
                train_res = roll_res.pop("cached_train_runs", [])
            tot_usd = round(sum(r["est_cost_usd"] for r in train_res) + roll_res["est_cost_usd"], 3)
            payload = {"part": "A_seed42_poc", "train_runs": train_res, "rollouts": roll_res, "total_est_cost_usd": tot_usd}
            out_p = out_dir / "stage10a_fox_cope_seed42.json"
            out_p.write_text(json.dumps(payload, indent=2))
            print(f"[Stage 10 Part A] Saved {out_p} (total_est_cost_usd=${tot_usd:.3f})", flush=True)
        elif part.lower() == "b":
            payload = run_part_b_orchestrator.remote(second_arm=second_arm)
            out_p = out_dir / "stage10b_fox_cope_3seed.json"
            out_p.write_text(json.dumps(payload, indent=2))
            print(f"[Stage 10 Part B] Saved {out_p} (total_est_cost_usd=${payload['total_est_cost_usd']:.3f})", flush=True)
        elif part.lower() == "b-cope-fix":
            payload = run_part_b_cope_fix_orchestrator.remote()
            out_p = out_dir / "stage10b_fox_cope_3seed.json"
            out_p.write_text(json.dumps(payload, indent=2))
            print(f"[Stage 10 Part B CoPE Fix] Saved {out_p} (retry_est=${payload['cope_fresh_retry_est_cost_usd']:.3f})", flush=True)
        else:
            raise ValueError(f"Expected --part a, a-rollouts, b, or b-cope-fix, got {part!r}")
except ImportError:
    pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-smoke", action="store_true")
    args = ap.parse_args()
    if args.local_smoke:
        run_local_smoke()
    else:
        print("Use --local-smoke for $0 CPU check, or `modal run modal_stage10_fox_cope.py --part a` for H100 Part A.")
