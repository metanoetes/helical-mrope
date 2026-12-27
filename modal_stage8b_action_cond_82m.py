"""Stage 8B (Cap: $9.50, expected ~$7.50-$8.20 H100): Flagship `4.05M`-Frame Action-Conditioned `82M`
World Model + Deterministic Occlusion-Re-Exposure (`Mid-ReExp 24+`) Oral Figure 1 + True `n=128 K=1` Realism!

Pre-registered in `PREREG_STAGE8_PHASE2_ACTION_COND_AND_MULTISEED.md` Section 2:
  Part 1 (`train_one_act_82m`, 3-way parallel `.starmap` across 9 compiled runs):
    - Corpus: `/vol/droid_vq8x8_4m_act_v1/` (`~4.0M` real `15 fps` frames, zero-overfit `< 0.09` epochs!).
    - Causal FPS-invariant 16-DoF action conditioning `a_cond(f) = [norm(q_{f-1}), norm(q_f - q_{f-1})]`
      (`a_cond(0) = [norm(q_0), 0]`), shifted `-1` token in `VideoWorldModel` (exact `0.000000` leak).
    - `2,500` steps (`B=32, micro_bs=8, 24f @ stride=3 = 5 fps`, `122.9M` tok/arm), compiled + FlexAttention,
      WGMMA `d_ff = 2048/2016`, canonical `eps_anneal = 0.20 * steps` (`500` steps).
    - All 5 core arms @ `seed=42` (`standard_mrope_w2ruler`, `hope_hybrid_t_w2ruler`, `standard_mrope_2tier_w4`,
      `naive_helical_mean_rot`, `jacobian_helical_2tier_w4`) + 3-seed CIs (`seeds {101, 202}`) on the top 2 arms
      (`standard_mrope_2tier_w4` & `jacobian_helical_2tier_w4`).
    - Full canonical Table-2 Evals A-E (`id24`, `fps3x`, `144f` Ov/Ch/St + strict `Mid-ReExp 24+`, zero-action
      `Pause64`, compaction vs matched `Sink(2)+W`, PLUS action controllability delta `CE_zero_act - CE_true_act`).

  Part 2 (`eval_stage8b_rollouts_and_oral_fig1`, 1 H100, ~$1.00):
    - Evaluates all 5 `seed=42` action-conditioned `82M` arms + matched `Sink(2)+W(22)` baselines +
      physically compacted `jacobian_2tier_evict_tau005` & `tau0005` + `copy_last_frame`:
      1. **Oral Figure 1 — Deterministic Occlusion-Re-Exposure (`Mid-ReExp 24+`) Closed-Loop Rollouts**
         (`n=32` highest-`Mid-ReExp` held-out episodes, `pf=112, gf=16`, commanded GT `a_cond`, `T=0.85, p=0.90`):
         Full-frame & Re-Exposed-Patch PSNR / `11x11` SSIM / LPIPS / DINOv2-cos + paired win rates + 6 PNG strips.
      2. **Zero-Action `Pause64` Closed-Loop Rollouts** (`n=32`, `pf=76, gf=8`, `dq=0` during 64f pause then real
         resumption `dq`): PSNR / SSIM11 / LPIPS + 4 PNG strips.
      3. **True Unbiased Distributional Realism (`n=128, K=1` DISTINCT held-out episodes)** vs `128` DISJOINT real
         held-out episodes using NON-TELESCOPING `[mean_t(f_t), 4*rms_t(f_{t+1}-f_t)]` DINOv2 RBF-MMD^2 + paired
         action-following metrics (cleanly replacing Stage 7C's quarantined metric!).

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run modal_stage8b_action_cond_82m.py
"""

from __future__ import annotations

import io
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage8b-action-cond-82m"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

app = modal.App(APP_NAME)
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
        "pillow>=10.0.0",
    )
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)


def _build_action_cond_from_states(
    states_seq: "Any",
    state_mean: "Any",
    state_std: "Any",
    dq3_std: "Any",
) -> "Any":
    """Build strictly causal FPS-invariant `(B, F, 16)` action conditioning `[norm(q_{f-1}), norm(q_f - q_{f-1})]`."""
    import torch

    s = torch.nan_to_num(states_seq.float(), nan=0.0, posinf=0.0, neginf=0.0)  # (B, F, 8)
    q_prev = torch.cat([s[:, :1, :], s[:, :-1, :]], dim=1)
    dq = torch.cat([torch.zeros_like(s[:, :1, :]), s[:, 1:, :] - s[:, :-1, :]], dim=1)
    q_norm = ((q_prev - state_mean) / state_std).clamp(-10.0, 10.0)
    dq_norm = (dq / dq3_std).clamp(-10.0, 10.0)
    return torch.cat([q_norm, dq_norm], dim=-1)


def _unbiased_rbf_mmd2(x: "Any", y: "Any", sigmas: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)) -> float:
    """Multi-scale unbiased diagonal-free RBF-kernel MMD^2 (U-statistic)."""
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


@app.function(
    image=train_image,
    gpu="H100",
    timeout=7200,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def train_one_act_82m(
    arm: str,
    seed: int,
    steps: int = 3000,
    batch_size: int = 32,
    micro_bs: int = 8,
    lr_max: float = 4e-4,
    lr_min: float = 4e-5,
) -> Dict[str, Any]:
    """Train and run canonical Evals A-E for ONE `(arm, seed)` action-conditioned `82M` DROID model."""
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.video_wm import VideoWorldModel, strict_mid_reexp_mask

    t0 = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    mgqa.USE_FLEX_ATTENTION = True
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()

    data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_act_v2")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    all_states = torch.load(data_dir / "states_f16.pt", map_location="cpu", weights_only=True)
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

    def _build_clips_and_act(ep_list: List[Dict[str, Any]], n_frames: int, stride: int) -> Tuple[torch.Tensor, torch.Tensor]:
        span = (n_frames - 1) * stride + 1
        toks = torch.stack([all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0).to(torch.long)
        sts = torch.stack([all_states[e["offset"] : e["offset"] + span : stride] for e in ep_list], dim=0)
        act = _build_action_cond_from_states(sts, s_mean, s_std, dq3_std)
        return toks, act

    clips_id24, act_id24 = _build_clips_and_act(eval_64_eps, 24, 3)
    clips_fps72, act_fps72 = _build_clips_and_act(eval_64_eps, 72, 1)
    clips_long144, act_long144 = _build_clips_and_act(eval_48_eps, 144, 1)

    # Zero-action Pause64: state freezes for 64 frames (dq == 0 during pause!), then resumes real motion at f=76!
    st_id24 = torch.stack([all_states[e["offset"] : e["offset"] + 23 * 3 + 1 : 3] for e in eval_64_eps], dim=0)
    st_pause88 = torch.cat([st_id24[:, :12, :], st_id24[:, 11:12, :].repeat(1, 64, 1), st_id24[:, 12:24, :]], dim=1)
    act_pause88 = _build_action_cond_from_states(st_pause88, s_mean, s_std, dq3_std)
    clips_pause88 = torch.cat(
        [clips_id24[:, : 12 * 64], clips_id24[:, 11 * 64 : 12 * 64].repeat(1, 64), clips_id24[:, 12 * 64 : 24 * 64]],
        dim=1,
    )
    mid144, non144 = strict_mid_reexp_mask(clips_long144, n_frames=144, patches_per_frame=64, min_gap=24, exclude_sink_frames=2)

    @torch.no_grad()
    def _compute_ce(
        m: VideoWorldModel,
        clips: torch.Tensor,
        act: torch.Tensor,
        n_frames: int,
        eval_bs: int,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        evict_protect_recent_frames: int = 0,
        return_logprobs_slice: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, float, Optional[torch.Tensor]]:
        m.eval()
        N, T = clips.shape
        out_ce = torch.empty((N, T - 1), dtype=torch.float32)
        lp_l, rets = [], []
        for s in range(0, N, eval_bs):
            xb = clips[s : s + eval_bs].to(device)
            ab = act[s : s + eval_bs].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, diags = m(
                    xb, n_frames=n_frames, grid_hw=(8, 8), return_diagnostics=True,
                    sink_window_frames=sink_window_frames,
                    evict_gate_threshold=evict_gate_threshold,
                    evict_protect_recent_frames=evict_protect_recent_frames,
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
        sl = ce_f[:, f0:f1, :]
        csl = ch[:, f0:f1, :]
        ssl = ~csl
        return {
            "ov": round(float(sl.mean().item()), 4),
            "ch": round(float(sl[csl].mean().item()), 4) if csl.any() else 0.0,
            "st": round(float(sl[ssl].mean().item()), 4) if ssl.any() else 0.0,
        }

    def _kl(lp_ref: torch.Tensor, lp_q: torch.Tensor) -> float:
        p = lp_ref.exp()
        return round(float((p * (lp_ref - lp_q)).sum(dim=-1).mean().item()), 6)

    torch.manual_seed(seed)
    model = VideoWorldModel(
        arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
        d_head=64, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
        ruler_window_frames=2, action_dim=16,
    ).to(device)
    n_params = model.count_parameters()
    is_hel = arm in ("naive_helical_mean_rot", "jacobian_helical_2tier_w4")
    is_jac = arm.startswith("jacobian_")
    ckpt_path = ckpt_dir / f"{arm}_82m_act_s{steps}_seed{seed}.pt"

    reused_ok = False
    if ckpt_path.exists():
        st_ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        bv_ck = float(st_ck.get("best_val", float("nan")))
        if math.isfinite(bv_ck) and bv_ck < 100.0 and all(bool(torch.isfinite(v).all().item()) for v in st_ck["model"].values()):
            model.load_state_dict(st_ck["model"])
            if is_jac:
                model.set_jacobian_eps(1e-4)
            train_s = float(st_ck.get("train_s", 0.0))
            best_step = int(st_ck.get("best_step", steps))
            reused_ok = True
            print(f"[Stage 8B] Reused verified cached {ckpt_path.name} (best={bv_ck:.4f}@{best_step})", flush=True)
        else:
            print(f"[Stage 8B] Ignoring corrupt/NaN cached {ckpt_path.name} (best_val={bv_ck}); retraining cleanly!", flush=True)
    if not reused_ok:
        print(
            f"[Stage 8B] Training 82M action-cond {arm} seed={seed} "
            f"({n_params/1e6:.2f}M, d_ff={model.blocks[0].mlp.w_down.weight.shape[1]}, train_eps={len(train_eps):,})...",
            flush=True,
        )
        decay_p, no_decay_p = [], []
        for nm, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "norm" in nm or "emb" in nm or any(
                k in nm for k in ("gamma_logit", "alpha", "deadzone", "eps_logit", "spiral_eta", "jac_logit")
            ):
                no_decay_p.append(p)
            else:
                decay_p.append(p)
        opt = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": 0.1}, {"params": no_decay_p, "weight_decay": 0.0}],
            lr=lr_max, betas=(0.9, 0.95), fused=True,
        )
        mgqa.prewarm_flex_block_masks(24, 64, ((2, 0), (4, 0)), device)
        run_m = torch.compile(model)
        rng_tr = np.random.default_rng(2000 + 37 * seed)
        tr_w = np.array([max(1, e["length"] - 70) for e in train_eps], dtype=np.float64)
        tr_w /= tr_w.sum()

        s_mean_g = s_mean.to(device)
        s_std_g = s_std.to(device)
        dq3_std_g = dq3_std.to(device)

        def _sample_batch(bs: int) -> Tuple[torch.Tensor, torch.Tensor]:
            ch = rng_tr.choice(len(train_eps), size=bs, replace=True, p=tr_w)
            t_rows, s_rows = [], []
            for ci in ch:
                e = train_eps[int(ci)]
                max_st = max(0, e["length"] - (24 - 1) * 3 - 1)
                st_f = int(rng_tr.integers(0, max_st + 1)) if max_st > 0 else 0
                sl = slice(e["offset"] + st_f, e["offset"] + st_f + 24 * 3, 3)
                t_rows.append(all_tokens[sl].reshape(-1))
                s_rows.append(all_states[sl])
            xb = torch.stack(t_rows, dim=0).to(device=device, dtype=torch.long)
            sb = torch.stack(s_rows, dim=0).to(device=device)
            ab = _build_action_cond_from_states(sb, s_mean_g, s_std_g, dq3_std_g)
            return xb, ab

        grad_accum = batch_size // micro_bs
        warmup_st = max(50, steps // 10)
        eps_ann_st = max(50, steps // 5)  # canonical 20% = 500 steps
        best_val, best_step, best_sd = 1e9, 0, None
        n_skipped_nan = 0
        t_tr0 = time.time()
        for step in range(1, steps + 1):
            if step <= warmup_st:
                lr = lr_max * (step / float(warmup_st))
            else:
                prog = (step - warmup_st) / max(1.0, float(steps - warmup_st))
                lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr
            if is_jac:
                frac = min(1.0, step / float(eps_ann_st))
                model.set_jacobian_eps(50.0 * ((1e-4 / 50.0) ** frac))
            model.train()
            opt.zero_grad(set_to_none=True)
            for _ in range(grad_accum):
                xb, ab = _sample_batch(micro_bs)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, _ = run_m(xb, n_frames=24, grid_hw=(8, 8), action_cond=ab)
                    loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1)) / float(grad_accum)
                loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(grad_norm):
                opt.step()
            else:
                n_skipped_nan += 1
                opt.zero_grad(set_to_none=True)

            if step % 125 == 0 or step == steps:
                ce_v, _, _ = _compute_ce(model, clips_id24, act_id24, 24, eval_bs=16)
                v_ov = _sum_ce(ce_v, clips_id24, 1, 24)["ov"]
                if (not is_jac or step >= eps_ann_st) and v_ov < best_val:
                    best_val = v_ov
                    best_step = step
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if step in (250, 500) or step % 500 == 0 or step == steps:
                    with torch.no_grad():
                        ae_r = float(model.act_proj(act_id24[:4].to(device)).float().pow(2).mean().sqrt().item())
                        te_r = float(model.tok_emb(clips_id24[:4].to(device)).float().pow(2).mean().sqrt().item())
                    print(
                        f"  [8Bv2 {arm:24s} s{seed}] step {step:4d}/{steps} | val={v_ov:.4f} (best={best_val:.4f}@{best_step}) "
                        f"| act/tok={ae_r:.4f}/{te_r:.4f} | {time.time()-t_tr0:.1f}s",
                        flush=True,
                    )

        train_s = time.time() - t_tr0
        if best_sd is not None:
            model.load_state_dict(best_sd)
        if is_jac:
            model.set_jacobian_eps(1e-4)
        torch.save(
            {"model": model.state_dict(), "best_val": best_val, "best_step": best_step, "train_s": train_s, "n_params": n_params, "action_dim": 16, "n_skipped_nan": n_skipped_nan},
            ckpt_path,
        )
        print(f"  [8Bv2 {arm:24s} s{seed}] saved ckpt (best={best_val:.4f}@{best_step}, skipped_nan_steps={n_skipped_nan})", flush=True)
        vol.commit()
        del run_m, opt

    # Check cached eval result on /vol too so transient disconnects never lose completed evals!
    rec_cache_p = ckpt_dir / f"{arm}_82m_act_s{steps}_seed{seed}_eval.json"
    if reused_ok and rec_cache_p.exists():
        cached_rec = json.loads(rec_cache_p.read_text())
        if math.isfinite(float(cached_rec.get("id24_f1_24", {}).get("ov", float("nan")))):
            print(f"[Stage 8B] Reused cached eval JSON {rec_cache_p.name} (0s GPU)", flush=True)
            return cached_rec

    # Full canonical Table-2 Evals A-E + action controllability delta
    ce_id, _, _ = _compute_ce(model, clips_id24, act_id24, 24, eval_bs=16)
    act_zero_dq = act_id24.clone()
    act_zero_dq[:, :, 8:] = 0.0
    ce_id_zero_dq, _, _ = _compute_ce(model, clips_id24, act_zero_dq, 24, eval_bs=16)
    ce_fps, _, _ = _compute_ce(model, clips_fps72, act_fps72, 72, eval_bs=8)
    ce_144, _, _ = _compute_ce(model, clips_long144, act_long144, 144, eval_bs=4)
    ce_p88, _, _ = _compute_ce(model, clips_pause88, act_pause88, 88, eval_bs=8)

    ce_144_f = torch.zeros((48, 144, 64), dtype=torch.float32)
    ce_144_f.view(48, -1)[:, 1:] = ce_144
    id_s = _sum_ce(ce_id, clips_id24, 1, 24)
    id_z = _sum_ce(ce_id_zero_dq, clips_id24, 1, 24)
    unp_post_ch = _sum_ce(ce_id, clips_id24, 12, 24)["ch"]
    p_f76 = _sum_ce(ce_p88, clips_pause88, 76, 77)
    p_post = _sum_ce(ce_p88, clips_pause88, 76, 88)

    rec: Dict[str, Any] = {
        "arm": arm,
        "seed": seed,
        "n_params": n_params,
        "best_step": best_step,
        "train_s": round(train_s, 1),
        "id24_f1_24": id_s,
        "id24_zero_dq_delta_ov": round(id_z["ov"] - id_s["ov"], 4),
        "id24_zero_dq_delta_ch": round(id_z["ch"] - id_s["ch"], 4),
        "fps3x_f48_72": _sum_ce(ce_fps, clips_fps72, 48, 72),
        "long144_f96_144": _sum_ce(ce_144, clips_long144, 96, 144),
        "long144_mid_reexp_24plus": round(float(ce_144_f[mid144].mean().item()), 4),
        "long144_non_reexp_ch": round(float(ce_144_f[non144].mean().item()), 4),
        "pause64_f76_ch": p_f76["ch"],
        "pause64_post_ch": p_post["ch"],
        "pause64_dall_post_ch": round(p_post["ch"] - unp_post_ch, 4),
    }

    sub144, sub_a144 = clips_long144[:16], act_long144[:16]
    sub_p, sub_ap = clips_pause88[:16], act_pause88[:16]
    if is_hel:
        wp = 0 if is_jac else 4
        _, _, lp_r144 = _compute_ce(model, sub144, sub_a144, 144, eval_bs=2, return_logprobs_slice=(96, 144))
        ce_ev144, ret144, lp_ev144 = _compute_ce(
            model, sub144, sub_a144, 144, eval_bs=2, evict_gate_threshold=0.05, evict_protect_recent_frames=wp, return_logprobs_slice=(96, 144)
        )
        assert lp_r144 is not None and lp_ev144 is not None
        ce_ev144_f = torch.zeros((16, 144, 64), dtype=torch.float32)
        ce_ev144_f.view(16, -1)[:, 1:] = ce_ev144
        rec["evict144_tau005"] = {
            "w_protect": wp,
            "evict_pct": round((1.0 - ret144) * 100.0, 2),
            "f96_144": _sum_ce(ce_ev144, sub144, 96, 144),
            "mid_reexp_24plus": round(float(ce_ev144_f[mid144[:16]].mean().item()), 4),
            "kl": _kl(lp_r144, lp_ev144),
        }
        if is_jac:
            ce_ev0005, ret0005, lp_ev0005 = _compute_ce(
                model, sub144, sub_a144, 144, eval_bs=2, evict_gate_threshold=0.005, evict_protect_recent_frames=0, return_logprobs_slice=(96, 144)
            )
            assert lp_ev0005 is not None
            ce_ev0005_f = torch.zeros((16, 144, 64), dtype=torch.float32)
            ce_ev0005_f.view(16, -1)[:, 1:] = ce_ev0005
            rec["evict144_tau0005"] = {
                "w_protect": 0,
                "evict_pct": round((1.0 - ret0005) * 100.0, 2),
                "f96_144": _sum_ce(ce_ev0005, sub144, 96, 144),
                "mid_reexp_24plus": round(float(ce_ev0005_f[mid144[:16]].mean().item()), 4),
                "kl": _kl(lp_r144, lp_ev0005),
            }
        _, _, lp_rp = _compute_ce(model, sub_p, sub_ap, 88, eval_bs=4, return_logprobs_slice=(76, 88))
        ce_evp, retp, lp_evp = _compute_ce(
            model, sub_p, sub_ap, 88, eval_bs=4, evict_gate_threshold=0.05, evict_protect_recent_frames=wp, return_logprobs_slice=(76, 88)
        )
        assert lp_rp is not None and lp_evp is not None
        rec["evict_pause64_tau005"] = {
            "evict_pct": round((1.0 - retp) * 100.0, 2),
            "f76_ch": _sum_ce(ce_evp, sub_p, 76, 77)["ch"],
            "post_ch": _sum_ce(ce_evp, sub_p, 76, 88)["ch"],
            "kl": _kl(lp_rp, lp_evp),
        }
    else:
        ce_sw, ret_sw, _ = _compute_ce(model, sub144, sub_a144, 144, eval_bs=2, sink_window_frames=(2, 22))
        ce_sw_f = torch.zeros((16, 144, 64), dtype=torch.float32)
        ce_sw_f.view(16, -1)[:, 1:] = ce_sw
        rec["sink2_w22_144f"] = {
            "kv_retention_frac": round(ret_sw, 4),
            "f96_144": _sum_ce(ce_sw, sub144, 96, 144),
            "mid_reexp_24plus": round(float(ce_sw_f[mid144[:16]].mean().item()), 4),
        }
        ce_psw, ret_psw, _ = _compute_ce(model, sub_p, sub_ap, 88, eval_bs=4, sink_window_frames=(2, 22))
        rec["sink2_w22_pause64"] = {
            "kv_retention_frac": round(ret_psw, 4),
            "f76_ch": _sum_ce(ce_psw, sub_p, 76, 77)["ch"],
            "post_ch": _sum_ce(ce_psw, sub_p, 76, 88)["ch"],
        }

    elapsed_s = time.time() - t0
    rec["elapsed_s"] = round(elapsed_s, 1)
    rec["est_cost_usd"] = round(elapsed_s / 3600.0 * H100_RATE_PER_HR, 3)
    print(
        f"[Stage 8B TRAIN DONE {arm:24s} s{seed}] ID={id_s['ov']:.4f} (act_dCh=+{rec['id24_zero_dq_delta_ch']:.3f}) | "
        f"FPS3x={rec['fps3x_f48_72']['ov']:.4f}/{rec['fps3x_f48_72']['ch']:.4f} | "
        f"144f={rec['long144_f96_144']['ov']:.4f}/{rec['long144_f96_144']['ch']:.4f} Mid={rec['long144_mid_reexp_24plus']:.4f} | "
        f"P64 f76_ch={rec['pause64_f76_ch']:.4f} dall={rec['pause64_dall_post_ch']:+.4f} | ${rec['est_cost_usd']:.3f}",
        flush=True,
    )
    rec_cache_p.write_text(json.dumps(rec, indent=2))
    vol.commit()
    return rec


@app.function(
    image=eval_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def eval_stage8b_rollouts_and_oral_fig1(steps: int = 3000) -> Dict[str, Any]:
    """Part 2: Oral Figure 1 (`Mid-ReExp 24+` closed-loop rollouts), Zero-Action `Pause64` rollouts,
    and True Unbiased `n=128, K=1` DISTINCT-episode Spatiotemporal DINOv2 RBF-MMD^2!
    """
    import gc
    import sys

    import lpips
    import numpy as np
    import torch
    import torch.nn.functional as F
    from diffusers import VQModel
    from PIL import Image, ImageDraw
    from transformers import AutoModel

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.video_wm import (
        VideoWorldModel,
        gaussian_ssim_11x11,
        sobel_sharpness,
        strict_mid_reexp_mask,
    )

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

    val_160 = [e for e in index["episodes"] if e["is_val"] and e["length"] >= 160]
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(val_160))

    def _build_clips_and_act(ep_list: List[Dict[str, Any]], n_frames: int, stride: int) -> Tuple[torch.Tensor, torch.Tensor]:
        span = (n_frames - 1) * stride + 1
        toks = torch.stack([all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0).to(torch.long)
        sts = torch.stack([all_states[e["offset"] : e["offset"] + span : stride] for e in ep_list], dim=0)
        act = _build_action_cond_from_states(sts, s_mean, s_std, dq3_std)
        return toks, act

    # Shared vision scorers
    print("[Stage 8B Eval] Loading VQ-VAE, AlexNet LPIPS, and DINOv2-small...", flush=True)
    vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()
    vq_emb_dim = int(vq.quantize.embedding.weight.shape[1])
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)
    dino_model = AutoModel.from_pretrained("facebook/dinov2-small").to(device=device, dtype=torch.bfloat16).eval()
    for p in dino_model.parameters():
        p.requires_grad_(False)
    dino_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    dino_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def _decode_frames(tok_ids: torch.Tensor) -> torch.Tensor:
        B, F_len, _ = tok_ids.shape
        flat = tok_ids.reshape(B * F_len, 64).to(device=device, dtype=torch.long)
        imgs = []
        for s in range(0, B * F_len, 64):
            ch = flat[s : s + 64]
            dec = vq.decode(ch.reshape(-1), force_not_quantize=True, shape=(ch.shape[0], 8, 8, vq_emb_dim)).sample.float()
            imgs.append(((dec.clamp(-1, 1) + 1.0) * 0.5).cpu())
        return torch.cat(imgs, dim=0).view(B, F_len, 3, 128, 128)

    @torch.no_grad()
    def _compute_lpips(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        B, F_len, C, H, W = pred.shape
        p_flat = (pred.reshape(B * F_len, C, H, W) * 2.0 - 1.0).to(device)
        g_flat = (gt.reshape(B * F_len, C, H, W) * 2.0 - 1.0).to(device)
        outs = []
        for s in range(0, B * F_len, 64):
            outs.append(lpips_fn(p_flat[s : s + 64], g_flat[s : s + 64]).reshape(-1).cpu())
        return torch.cat(outs, dim=0).view(B, F_len)

    @torch.no_grad()
    def _extract_dinov2(imgs: torch.Tensor) -> torch.Tensor:
        B, F_len, C, H, W = imgs.shape
        flat = imgs.reshape(B * F_len, C, H, W)
        outs = []
        for s in range(0, B * F_len, 64):
            ch = flat[s : s + 64].to(device=device, dtype=torch.float32)
            ch = F.interpolate(ch, size=(224, 224), mode="bilinear", align_corners=False)
            ch = ((ch - dino_mean) / dino_std).to(torch.bfloat16)
            cls_tok = dino_model(pixel_values=ch).last_hidden_state[:, 0, :].float()
            outs.append(F.normalize(cls_tok, dim=-1).cpu())
        return torch.cat(outs, dim=0).view(B, F_len, -1)

    def _clip_spatiotemporal_emb(f_dino: torch.Tensor) -> torch.Tensor:
        """NON-TELESCOPING spatiotemporal DINOv2 clip descriptor: `[mean_t(f_t), 4 * rms_t(f_{t+1} - f_t)]` (768-d)."""
        mean_f = f_dino.mean(dim=1)
        rms_mot = (f_dino[:, 1:] - f_dino[:, :-1]).pow(2).mean(dim=1).clamp(min=1e-12).sqrt() * 4.0
        return torch.cat([mean_f, rms_mot], dim=-1)

    def _load_act_ckpt(arm: str, seed: int = 42) -> VideoWorldModel:
        sd = torch.load(ckpt_dir / f"{arm}_82m_act_s{steps}_seed{seed}.pt", map_location="cpu", weights_only=False)["model"]
        dff = VideoWorldModel.infer_dff_from_state_dict(sd)
        m = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
            d_head=64, d_ff=dff, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
            ruler_window_frames=2, action_dim=16,
        )
        m.load_state_dict(sd)
        if arm.startswith("jacobian_"):
            m.set_jacobian_eps(1e-4)
        return m.to(device=device, dtype=torch.bfloat16).eval()

    @torch.no_grad()
    def _run_rollout(
        model: VideoWorldModel,
        gt_seq: torch.Tensor,
        act_seq: torch.Tensor,
        prompt_frames: int,
        gen_frames: int,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        evict_protect_recent_frames: int = 0,
        temperature: float = 0.85,
        top_p: float = 0.90,
        base_seed: int = 2026,
        chunk_bs: int = 32,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        B_tot = gt_seq.shape[0]
        outs = []
        last_stats: Dict[str, Any] = {}
        for s in range(0, B_tot, chunk_bs):
            e = min(B_tot, s + chunk_bs)
            pr = gt_seq[s:e, : prompt_frames * 64].to(device=device, dtype=torch.long)
            ab = act_seq[s:e, : prompt_frames + gen_frames, :].to(device=device)
            ep_seeds = [base_seed + idx for idx in range(s, e)]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                g_toks, _, st = model.generate_frames_compacted(
                    pr, prompt_frames=prompt_frames, gen_frames=gen_frames, grid_hw=(8, 8),
                    sink_window_frames=sink_window_frames, evict_gate_threshold=evict_gate_threshold,
                    evict_protect_recent_frames=evict_protect_recent_frames, prefill_chunk_frames=32,
                    temperature=temperature, top_p=top_p, episode_seeds=ep_seeds,
                    return_stats=True, action_cond=ab,
                )
            outs.append(g_toks.cpu())
            last_stats = st
        return torch.cat(outs, dim=0), last_stats

    # =========================================================================
    # Build the 3 clean held-out evaluation episode sets (strictly zero-peeking!)
    # =========================================================================
    # Set 1: Oral Figure 1 — Top-32 highest-`Mid-ReExp 24+` episodes (ranked purely on GT VQ tokens in frames 112..128)
    cand_pool = [val_160[int(i)] for i in perm[: min(256, len(val_160))]]
    cand_toks, _ = _build_clips_and_act(cand_pool, 128, 1)
    cand_mid, _ = strict_mid_reexp_mask(cand_toks, n_frames=128, patches_per_frame=64, min_gap=24, exclude_sink_frames=2)
    cand_mid_counts = cand_mid[:, 112:128, :].sum(dim=(1, 2)).numpy()
    top32_idx = np.argsort(-cand_mid_counts)[:32]
    reexp_eps32 = [cand_pool[int(i)] for i in top32_idx]
    reexp_toks32, reexp_act32 = _build_clips_and_act(reexp_eps32, 128, 1)
    reexp_mid32, _ = strict_mid_reexp_mask(reexp_toks32, n_frames=128, patches_per_frame=64, min_gap=24, exclude_sink_frames=2)
    reexp_patch_mask = reexp_mid32[:, 112:128, :]  # (32, 16, 64) bool
    # Expand (32, 16, 8, 8) patch mask to exact (32, 16, 3, 128, 128) pixel mask!
    reexp_pix_mask = (
        reexp_patch_mask.view(32, 16, 1, 8, 8)
        .repeat_interleave(16, dim=3)
        .repeat_interleave(16, dim=4)
        .expand(32, 16, 3, 128, 128)
    )
    print(
        f"[Stage 8B Eval] Selected top-32 Mid-ReExp episodes: mean {reexp_patch_mask.float().sum(dim=(1,2)).mean().item():.1f} "
        f"strict Mid-ReExp patches/ep in f112..128 (min={int(reexp_patch_mask.sum(dim=(1,2)).min().item())}, "
        f"max={int(reexp_patch_mask.sum(dim=(1,2)).max().item())})",
        flush=True,
    )

    # Set 2: Zero-Action Pause64 Rollouts (n=32, pf=76, gf=8)
    p64_eps32 = [val_160[int(i)] for i in perm[:32]]
    p64_id_toks, _ = _build_clips_and_act(p64_eps32, 24, 3)
    p64_id_sts = torch.stack([all_states[e["offset"] : e["offset"] + 23 * 3 + 1 : 3] for e in p64_eps32], dim=0)
    p64_toks = torch.cat(
        [p64_id_toks[:, : 12 * 64], p64_id_toks[:, 11 * 64 : 12 * 64].repeat(1, 64), p64_id_toks[:, 12 * 64 : 20 * 64]],
        dim=1,
    )  # 84 frames total: pf=76, gf=8!
    p64_sts = torch.cat([p64_id_sts[:, :12, :], p64_id_sts[:, 11:12, :].repeat(1, 64, 1), p64_id_sts[:, 12:20, :]], dim=1)
    p64_act = _build_action_cond_from_states(p64_sts, s_mean, s_std, dq3_std)

    # Set 3: True Unbiased n=128 K=1 DISTINCT episodes + 128 DISJOINT real reference episodes!
    assert len(val_160) >= 256, f"Need >=256 val_160 eps for disjoint n=128+128, got {len(val_160)}"
    n128_gen_eps = [val_160[int(i)] for i in perm[:128]]
    n128_ref_eps = [val_160[int(i)] for i in perm[128:256]]
    n128_toks, n128_act = _build_clips_and_act(n128_gen_eps, 128, 1)  # pf=112, gf=16
    ref128_toks, _ = _build_clips_and_act(n128_ref_eps, 128, 1)

    # Pre-decode GT RGB & DINOv2 for all 3 sets
    gt_reexp_rgb = _decode_frames(reexp_toks32[:, 112 * 64 :].view(32, 16, 64))
    gt_reexp_prev = _decode_frames(reexp_toks32[:, 111 * 64 : 112 * 64].view(32, 1, 64))
    gt_reexp_dino = _extract_dinov2(gt_reexp_rgb)

    gt_p64_rgb = _decode_frames(p64_toks[:, 76 * 64 :].view(32, 8, 64))
    gt_p64_prev = _decode_frames(p64_toks[:, 75 * 64 : 76 * 64].view(32, 1, 64))

    gt_128_rgb = _decode_frames(n128_toks[:, 112 * 64 :].view(128, 16, 64))
    gt_128_prev = _decode_frames(n128_toks[:, 111 * 64 : 112 * 64].view(128, 1, 64))
    gt_128_dino = _extract_dinov2(gt_128_rgb)
    gt_128_mot = gt_128_dino[:, 1:] - gt_128_dino[:, :-1]

    ref_128_rgb = _decode_frames(ref128_toks[:, 112 * 64 :].view(128, 16, 64))
    ref_128_dino = _extract_dinov2(ref_128_rgb)
    ref_128_app = ref_128_dino.mean(dim=1)
    ref_128_st = _clip_spatiotemporal_emb(ref_128_dino)
    # Real-vs-Real noise floor (paired 128 GT vs disjoint 128 Ref!)
    real_vs_real_app_mmd2 = _unbiased_rbf_mmd2(gt_128_dino.mean(dim=1), ref_128_app)
    real_vs_real_st_mmd2 = _unbiased_rbf_mmd2(_clip_spatiotemporal_emb(gt_128_dino), ref_128_st)
    print(
        f"[Stage 8B Eval] Disjoint Real-vs-Real n=128 noise floor: "
        f"app_MMD2*1e3={real_vs_real_app_mmd2*1000:.3f}, st_MMD2*1e3={real_vs_real_st_mmd2*1000:.3f}",
        flush=True,
    )

    def _score_reexp(gen_t: torch.Tensor) -> Tuple[Dict[str, Any], torch.Tensor]:
        pred_rgb = _decode_frames(gen_t)
        mse_bf = (pred_rgb - gt_reexp_rgb).pow(2).mean(dim=(2, 3, 4)).clamp(min=1e-8)
        psnr_ep = (-10.0 * torch.log10(mse_bf)).mean(dim=1)
        ssim_ep = gaussian_ssim_11x11(pred_rgb, gt_reexp_rgb).mean(dim=1)
        lpips_ep = _compute_lpips(pred_rgb, gt_reexp_rgb).mean(dim=1)
        pred_dino = _extract_dinov2(pred_rgb)
        dcos_ep = (pred_dino * gt_reexp_dino).sum(dim=-1).mean(dim=1)
        sob_r = float(sobel_sharpness(pred_rgb).mean().item()) / max(float(sobel_sharpness(gt_reexp_rgb).mean().item()), 1e-6)
        # Re-exposed patch pixel PSNR per episode!
        sq_err = (pred_rgb - gt_reexp_rgb).pow(2)
        reexp_psnr_ep = []
        for bi in range(32):
            m_b = reexp_pix_mask[bi]
            mse_r = float(sq_err[bi][m_b].mean().clamp(min=1e-8).item()) if m_b.any() else 1e-8
            reexp_psnr_ep.append(-10.0 * math.log10(mse_r))
        # Motion-region PSNR
        pix_diff = (gt_reexp_rgb - gt_reexp_prev).abs().mean(dim=2, keepdim=True)
        mot_m = (pix_diff > 0.05).expand_as(gt_reexp_rgb)
        mse_mot = float(sq_err[mot_m].mean().clamp(min=1e-8).item()) if mot_m.any() else 1e-8
        return {
            "psnr": round(float(psnr_ep.mean().item()), 3),
            "psnr_reexp_patch": round(float(np.mean(reexp_psnr_ep)), 3),
            "psnr_motion": round(float(-10.0 * math.log10(mse_mot)), 3),
            "ssim11": round(float(ssim_ep.mean().item()), 4),
            "lpips": round(float(lpips_ep.mean().item()), 4),
            "dinov2_cos": round(float(dcos_ep.mean().item()), 4),
            "sobel_ratio_vs_gt": round(sob_r, 4),
            "psnr_ep": [round(float(v), 3) for v in psnr_ep.tolist()],
            "psnr_reexp_ep": [round(float(v), 3) for v in reexp_psnr_ep],
            "ssim11_ep": [round(float(v), 4) for v in ssim_ep.tolist()],
            "lpips_ep": [round(float(v), 4) for v in lpips_ep.tolist()],
        }, pred_rgb

    def _score_p64(gen_t: torch.Tensor) -> Tuple[Dict[str, Any], torch.Tensor]:
        pred_rgb = _decode_frames(gen_t)
        sq_err = (pred_rgb - gt_p64_rgb).pow(2)
        mse_bf = sq_err.mean(dim=(2, 3, 4)).clamp(min=1e-8)
        psnr_ep = (-10.0 * torch.log10(mse_bf)).mean(dim=1)
        ssim_ep = gaussian_ssim_11x11(pred_rgb, gt_p64_rgb).mean(dim=1)
        lpips_ep = _compute_lpips(pred_rgb, gt_p64_rgb).mean(dim=1)
        pix_diff = (gt_p64_rgb - gt_p64_prev).abs().mean(dim=2, keepdim=True)
        mot_m = (pix_diff > 0.05).expand_as(gt_p64_rgb)
        mse_mot = float(sq_err[mot_m].mean().clamp(min=1e-8).item()) if mot_m.any() else 1e-8
        return {
            "psnr": round(float(psnr_ep.mean().item()), 3),
            "psnr_motion": round(float(-10.0 * math.log10(mse_mot)), 3),
            "ssim11": round(float(ssim_ep.mean().item()), 4),
            "lpips": round(float(lpips_ep.mean().item()), 4),
            "psnr_ep": [round(float(v), 3) for v in psnr_ep.tolist()],
            "lpips_ep": [round(float(v), 4) for v in lpips_ep.tolist()],
        }, pred_rgb

    def _score_n128(gen_t: torch.Tensor) -> Dict[str, Any]:
        pred_rgb = _decode_frames(gen_t)
        sq_err = (pred_rgb - gt_128_rgb).pow(2)
        mse_bf = sq_err.mean(dim=(2, 3, 4)).clamp(min=1e-8)
        psnr_ep = (-10.0 * torch.log10(mse_bf)).mean(dim=1)
        ssim_ep = gaussian_ssim_11x11(pred_rgb, gt_128_rgb).mean(dim=1)
        lpips_ep = _compute_lpips(pred_rgb, gt_128_rgb).mean(dim=1)
        pix_diff = (gt_128_rgb - gt_128_prev).abs().mean(dim=2, keepdim=True)
        mot_m = (pix_diff > 0.05).expand_as(gt_128_rgb)
        mse_mot = float(sq_err[mot_m].mean().clamp(min=1e-8).item()) if mot_m.any() else 1e-8
        pred_dino = _extract_dinov2(pred_rgb)
        dcos_ep = (pred_dino * gt_128_dino).sum(dim=-1).mean(dim=1)
        pmot = pred_dino[:, 1:] - pred_dino[:, :-1]
        dmot_ep = (pmot - gt_128_mot).pow(2).sum(dim=-1).sqrt().mean(dim=1)
        pred_mot_norm = pmot.pow(2).sum(dim=-1).sqrt().mean().item()
        gt_mot_norm = gt_128_mot.pow(2).sum(dim=-1).sqrt().mean().item()
        app_mmd2 = _unbiased_rbf_mmd2(pred_dino.mean(dim=1), ref_128_app)
        st_mmd2 = _unbiased_rbf_mmd2(_clip_spatiotemporal_emb(pred_dino), ref_128_st)
        return {
            "psnr": round(float(psnr_ep.mean().item()), 3),
            "psnr_motion": round(float(-10.0 * math.log10(mse_mot)), 3),
            "ssim11": round(float(ssim_ep.mean().item()), 4),
            "lpips": round(float(lpips_ep.mean().item()), 4),
            "dinov2_cos": round(float(dcos_ep.mean().item()), 4),
            "dinov2_motion_l2": round(float(dmot_ep.mean().item()), 4),
            "pred_motion_norm_ratio_vs_gt": round(float(pred_mot_norm / max(gt_mot_norm, 1e-8)), 4),
            "dinov2_app_mmd2_n128_x1e3": round(app_mmd2 * 1000.0, 4),
            "dinov2_spatiotemporal_mmd2_n128_x1e3": round(st_mmd2 * 1000.0, 4),
        }

    # Copy-last-frame anchors
    copy_reexp_t = reexp_toks32[:, 111 * 64 : 112 * 64].view(32, 1, 64).repeat(1, 16, 1)
    copy_p64_t = p64_toks[:, 75 * 64 : 76 * 64].view(32, 1, 64).repeat(1, 8, 1)
    copy_128_t = n128_toks[:, 111 * 64 : 112 * 64].view(128, 1, 64).repeat(1, 16, 1)

    copy_reexp_sc, copy_reexp_rgb = _score_reexp(copy_reexp_t)
    copy_p64_sc, copy_p64_rgb = _score_p64(copy_p64_t)
    copy_128_sc = _score_n128(copy_128_t)

    print(
        f"  [copy_last_frame] ReExp PSNR={copy_reexp_sc['psnr']:.2f} (ReExpPatch={copy_reexp_sc['psnr_reexp_patch']:.2f}, LPIPS={copy_reexp_sc['lpips']:.4f}) | "
        f"P64 PSNR={copy_p64_sc['psnr']:.2f} | n128 PSNR={copy_128_sc['psnr']:.2f} ST-MMD2*1e3={copy_128_sc['dinov2_spatiotemporal_mmd2_n128_x1e3']:.3f}",
        flush=True,
    )

    eval_specs = [
        ("standard_mrope_w2ruler", "standard_mrope_w2ruler", None, None, 0),
        ("standard_mrope_w2ruler_sink2_w22", "standard_mrope_w2ruler", (2, 22), None, 0),
        ("hope_hybrid_t_w2ruler", "hope_hybrid_t_w2ruler", None, None, 0),
        ("hope_hybrid_t_w2ruler_sink2_w22", "hope_hybrid_t_w2ruler", (2, 22), None, 0),
        ("standard_mrope_2tier_w4", "standard_mrope_2tier_w4", None, None, 0),
        ("standard_mrope_2tier_w4_sink2_w22", "standard_mrope_2tier_w4", (2, 22), None, 0),
        ("naive_helical_mean_rot", "naive_helical_mean_rot", None, None, 0),
        ("jacobian_helical_2tier_w4", "jacobian_helical_2tier_w4", None, None, 0),
        ("jacobian_2tier_evict_tau005", "jacobian_helical_2tier_w4", None, 0.05, 0),
        ("jacobian_2tier_evict_tau0005", "jacobian_helical_2tier_w4", None, 0.005, 0),
    ]

    reexp_res: Dict[str, Any] = {"copy_last_frame": copy_reexp_sc, "arms": {}}
    p64_res: Dict[str, Any] = {"copy_last_frame": copy_p64_sc, "arms": {}}
    n128_res: Dict[str, Any] = {
        "n_distinct_gen_eps": 128,
        "n_disjoint_real_ref_eps": 128,
        "K_samples_per_ep": 1,
        "real_vs_real_app_mmd2_x1e3": round(real_vs_real_app_mmd2 * 1000.0, 4),
        "real_vs_real_st_mmd2_x1e3": round(real_vs_real_st_mmd2 * 1000.0, 4),
        "copy_last_frame": copy_128_sc,
        "arms": {},
    }

    vis_reexp: Dict[str, torch.Tensor] = {"GT": gt_reexp_rgb[:6], "copy_last_frame": copy_reexp_rgb[:6]}
    vis_p64: Dict[str, torch.Tensor] = {"GT": gt_p64_rgb[:4], "copy_last_frame": copy_p64_rgb[:4]}
    vis_keep = {
        "standard_mrope_w2ruler",
        "standard_mrope_2tier_w4",
        "standard_mrope_2tier_w4_sink2_w22",
        "jacobian_helical_2tier_w4",
        "jacobian_2tier_evict_tau005",
    }

    loaded_arm: Optional[str] = None
    cur_m: Optional[VideoWorldModel] = None
    for label, ck_arm, sw, ev, wp in eval_specs:
        if loaded_arm != ck_arm:
            if cur_m is not None:
                del cur_m
                gc.collect()
                torch.cuda.empty_cache()
            cur_m = _load_act_ckpt(ck_arm, seed=42)
            loaded_arm = ck_arm
        assert cur_m is not None

        # 1) Oral Fig 1: Mid-ReExp 24+ (n=32, pf=112, gf=16)
        g_re, st_re = _run_rollout(
            cur_m, reexp_toks32, reexp_act32, prompt_frames=112, gen_frames=16,
            sink_window_frames=sw, evict_gate_threshold=ev, evict_protect_recent_frames=wp,
            temperature=0.85, top_p=0.90, base_seed=6000, chunk_bs=32,
        )
        sc_re, rgb_re = _score_reexp(g_re)
        sc_re["kv_retention_frac"] = round(float(st_re["kv_retention_frac"]), 4)
        reexp_res["arms"][label] = sc_re
        if label in vis_keep:
            vis_reexp[label] = rgb_re[:6]

        # 2) Zero-Action Pause64 Rollouts (n=32, pf=76, gf=8)
        g_p64, st_p64 = _run_rollout(
            cur_m, p64_toks, p64_act, prompt_frames=76, gen_frames=8,
            sink_window_frames=sw, evict_gate_threshold=ev, evict_protect_recent_frames=wp,
            temperature=0.85, top_p=0.90, base_seed=7000, chunk_bs=32,
        )
        sc_p64, rgb_p64 = _score_p64(g_p64)
        sc_p64["kv_retention_frac"] = round(float(st_p64["kv_retention_frac"]), 4)
        p64_res["arms"][label] = sc_p64
        if label in vis_keep:
            vis_p64[label] = rgb_p64[:4]

        # 3) True Unbiased n=128 K=1 DISTINCT episodes (pf=112, gf=16)
        g_128, st_128 = _run_rollout(
            cur_m, n128_toks, n128_act, prompt_frames=112, gen_frames=16,
            sink_window_frames=sw, evict_gate_threshold=ev, evict_protect_recent_frames=wp,
            temperature=0.85, top_p=0.90, base_seed=8000, chunk_bs=32,
        )
        sc_128 = _score_n128(g_128)
        sc_128["kv_retention_frac"] = round(float(st_128["kv_retention_frac"]), 4)
        n128_res["arms"][label] = sc_128

        print(
            f"  [{label:33s}] ReExp PSNR={sc_re['psnr']:.2f} (Patch={sc_re['psnr_reexp_patch']:.2f} SSIM={sc_re['ssim11']:.4f} LPIPS={sc_re['lpips']:.4f}) | "
            f"P64 PSNR={sc_p64['psnr']:.2f} LPIPS={sc_p64['lpips']:.4f} | "
            f"n128 PSNR={sc_128['psnr']:.2f} Mot={sc_128['psnr_motion']:.2f} LPIPS={sc_128['lpips']:.4f} "
            f"ST-MMD2*1e3={sc_128['dinov2_spatiotemporal_mmd2_n128_x1e3']:.3f} ret={sc_128['kv_retention_frac']*100:.1f}%",
            flush=True,
        )

    # Paired win-rate table on Oral Fig 1 (n=32 Mid-ReExp episodes)
    def _wins(a_l: List[float], b_l: List[float], hi: bool = True) -> int:
        return sum(1 for x, y in zip(a_l, b_l) if (x > y if hi else x < y))

    paired_reexp_wins: Dict[str, Any] = {}
    for cmp_arm in ("jacobian_helical_2tier_w4", "jacobian_2tier_evict_tau005", "jacobian_2tier_evict_tau0005", "naive_helical_mean_rot"):
        a_r = reexp_res["arms"][cmp_arm]
        paired_reexp_wins[cmp_arm] = {}
        for ref_name, b_r in [
            ("copy_last_frame", copy_reexp_sc),
            ("standard_mrope_w2ruler", reexp_res["arms"]["standard_mrope_w2ruler"]),
            ("standard_mrope_2tier_w4", reexp_res["arms"]["standard_mrope_2tier_w4"]),
            ("standard_mrope_2tier_w4_sink2_w22", reexp_res["arms"]["standard_mrope_2tier_w4_sink2_w22"]),
        ]:
            paired_reexp_wins[cmp_arm][f"vs_{ref_name}"] = {
                "psnr_wins_of_32": _wins(a_r["psnr_ep"], b_r["psnr_ep"], True),
                "reexp_patch_psnr_wins_of_32": _wins(a_r["psnr_reexp_ep"], b_r["psnr_reexp_ep"], True),
                "ssim11_wins_of_32": _wins(a_r["ssim11_ep"], b_r["ssim11_ep"], True),
                "lpips_wins_of_32": _wins(a_r["lpips_ep"], b_r["lpips_ep"], False),
            }
    reexp_res["paired_wins_n32"] = paired_reexp_wins

    # Render crisp side-by-side PNG visual strips (Oral Figure 1 + Pause64!)
    png_strips: Dict[str, bytes] = {}
    row_order = [
        ("GT (ReExp boxed)", "GT"),
        ("Copy Last Frame", "copy_last_frame"),
        ("w2ruler (dense)", "standard_mrope_w2ruler"),
        ("2tier_w4 (dense)", "standard_mrope_2tier_w4"),
        ("2tier+Sink+W(22)", "standard_mrope_2tier_w4_sink2_w22"),
        ("Jac-2tier (dense)", "jacobian_helical_2tier_w4"),
        ("Jac-2tier (evict)", "jacobian_2tier_evict_tau005"),
    ]
    cols_reexp = [0, 2, 4, 6, 8, 10, 12, 15]  # 8 frames spanning t=112..127!
    for ep_i in range(6):
        cell, pad, lbl_w = 128, 4, 155
        canvas = Image.new("RGB", (lbl_w + len(cols_reexp) * (cell + pad), len(row_order) * (cell + pad) + 26), (18, 18, 22))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (8, 5),
            f"Stage 8B Action-Cond 82M Oral Fig 1: Mid-ReExp 24+ Rollout (ep {ep_i}, pf=112, gf=16, T=0.85, p=0.90)",
            fill=(242, 242, 242),
        )
        for ri, (rlabel, rkey) in enumerate(row_order):
            y0 = 26 + ri * (cell + pad)
            draw.text((8, y0 + 52), rlabel, fill=(235, 235, 235))
            fr_t = vis_reexp[rkey][ep_i]  # (16, 3, 128, 128)
            for ci, fi in enumerate(cols_reexp):
                x0 = lbl_w + ci * (cell + pad)
                arr = (fr_t[fi].permute(1, 2, 0).clamp(0, 1).numpy() * 255.0).astype(np.uint8)
                canvas.paste(Image.fromarray(arr), (x0, y0))
                if rkey == "GT":
                    # Outline strict Mid-ReExp 24+ 16x16 patches in bright yellow on GT row!
                    pm = reexp_patch_mask[ep_i, fi].view(8, 8)
                    for rr in range(8):
                        for cc in range(8):
                            if bool(pm[rr, cc].item()):
                                draw.rectangle([x0 + cc * 16, y0 + rr * 16, x0 + (cc + 1) * 16 - 1, y0 + (rr + 1) * 16 - 1], outline=(255, 230, 0), width=1)
        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        png_strips[f"stage8b_act_reexp_ep{ep_i}.png"] = buf.getvalue()

    for ep_i in range(4):
        cell, pad, lbl_w = 128, 4, 155
        canvas = Image.new("RGB", (lbl_w + 8 * (cell + pad), len(row_order) * (cell + pad) + 26), (18, 18, 22))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (8, 5),
            f"Stage 8B Action-Cond 82M Zero-Action Pause64 Resumption (ep {ep_i}, pf=76, gf=8, T=0.85, p=0.90)",
            fill=(242, 242, 242),
        )
        for ri, (rlabel, rkey) in enumerate(row_order):
            y0 = 26 + ri * (cell + pad)
            draw.text((8, y0 + 52), rlabel.replace(" (ReExp boxed)", ""), fill=(235, 235, 235))
            fr_t = vis_p64[rkey][ep_i]  # (8, 3, 128, 128)
            for ci in range(8):
                arr = (fr_t[ci].permute(1, 2, 0).clamp(0, 1).numpy() * 255.0).astype(np.uint8)
                canvas.paste(Image.fromarray(arr), (lbl_w + ci * (cell + pad), y0))
        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        png_strips[f"stage8b_act_pause64_ep{ep_i}.png"] = buf.getvalue()

    elapsed_s = time.time() - t0
    est_cost = elapsed_s / 3600.0 * H100_RATE_PER_HR
    print(f"\n[Stage 8B Eval DONE] elapsed={elapsed_s:.1f}s (~${est_cost:.3f})", flush=True)
    out_eval = {
        "reexp_n32_oral_fig1": reexp_res,
        "pause64_n32_rollouts": p64_res,
        "unbiased_n128_k1_realism": n128_res,
        "png_strips": png_strips,
        "elapsed_s": round(elapsed_s, 1),
        "est_cost_usd": round(est_cost, 3),
    }
    torch.save(out_eval, ckpt_dir / f"stage8b_v2_eval_s{steps}.pt")
    vol.commit()
    return out_eval


@app.local_entrypoint()
def main(eval_only: bool = False) -> None:
    train_runs: List[Dict[str, Any]] = []
    train_cost = 0.0
    if not eval_only:
        jobs: List[Tuple[str, int]] = [
            ("standard_mrope_w2ruler", 42),
            ("hope_hybrid_t_w2ruler", 42),
            ("standard_mrope_2tier_w4", 42),
            ("naive_helical_mean_rot", 42),
            ("jacobian_helical_2tier_w4", 42),
            ("standard_mrope_2tier_w4", 101),
            ("standard_mrope_2tier_w4", 202),
            ("jacobian_helical_2tier_w4", 101),
            ("jacobian_helical_2tier_w4", 202),
        ]
        for s in range(0, len(jobs), 3):
            batch = jobs[s : s + 3]
            print(f"Launching Stage 8B parallel training batch: {batch}", flush=True)
            for res in train_one_act_82m.starmap(batch):
                train_runs.append(res)
        train_cost = round(sum(r["est_cost_usd"] for r in train_runs), 3)

    eval_res = eval_stage8b_rollouts_and_oral_fig1.remote()
    strips = eval_res.pop("png_strips", {})
    vis_dir = Path("results/rollout_visuals_stage8b_v2_act")
    vis_dir.mkdir(parents=True, exist_ok=True)
    for fname, data in strips.items():
        (vis_dir / fname).write_bytes(data)

    tot_cost = round(train_cost + float(eval_res["est_cost_usd"]), 3)
    out = {
        "train_runs": train_runs,
        "train_total_est_cost_usd": train_cost,
        "rollout_and_realism_eval": eval_res,
        "total_est_cost_usd": tot_cost,
    }
    out_p = Path("results/stage8b_v2_action_cond_82m.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p} + {len(strips)} PNGs in {vis_dir} | total_cost=${tot_cost}")
