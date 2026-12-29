"""Stage 12C (Est $1.80, Cap $3.00 H100): Loss-Gated `ε`-Annealing Retry on Native `256×256` (`16×16 = 256` tok/f).

Pre-registered in `PREREG_STAGE12_MEMORY_ROBUSTNESS_STREAMING_256PX.md`:
  - Reuses already-tokenized `/vol/droid_vq16x16_256px_v1` ($0 data prep!).
  - Retrains ONLY the 1 failed Stage 9B arm (`jacobian_helical_2tier_w4`, 81.9M, 3,600 steps, s42)
    with identical optimizer/LR/batch hyperparameters EXCEPT **loss-gated `ε`-annealing**:
      * Hold `ε = 50.0` until `step >= 1,200` AND `val_ov <= 2.40` (fallback trigger at `step == 2,000`),
      * Then anneal log-linearly `50.0 -> 1e-4` over `800` steps,
      * Hold `ε = 1e-4` for the remaining `>= 800` steps!
  - Evaluates bit-identical Stage 9B Evals A-E (including `strict_distant_only_reexp_mask` and `96f` eviction KL
    vs `<= 0.02` gate) AND closed-loop native `256×256` RGB rollouts (`96f n=64 T=0.50` + `Pause64 3.2s n=24 T=0.85`).

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run --detach modal_stage12c_256px_loss_gated.py
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage12c-256px-loss-gated"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

run_image = (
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
    )
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)


def _build_act(states_seq: "Any", s_mean: "Any", s_std: "Any", dq3_std: "Any") -> "Any":
    import torch

    s = torch.nan_to_num(states_seq.float(), nan=0.0, posinf=0.0, neginf=0.0)
    q_prev = torch.cat([s[:, :1, :], s[:, :-1, :]], dim=1)
    dq = torch.cat([torch.zeros_like(s[:, :1, :]), s[:, 1:, :] - s[:, :-1, :]], dim=1)
    return torch.cat([((q_prev - s_mean) / s_std).clamp(-10.0, 10.0), (dq / dq3_std).clamp(-10.0, 10.0)], dim=-1)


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

    x, y = x.float(), y.float()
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
        mmd_sum += float((t_xx + t_yy - 2.0 * k_xy.mean()).item())
    return mmd_sum / float(len(sigmas))


@app.function(
    image=run_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    single_use_containers=True,
    volumes={"/vol": vol},
)
def run_stage12c_256px_loss_gated(
    steps: int = 3600,
    seed: int = 42,
    val_gate_threshold: float = 2.40,
    min_gate_step: int = 1200,
    fallback_gate_step: int = 2000,
    anneal_duration: int = 800,
) -> Dict[str, Any]:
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
    from helical_mrope.video_wm import (
        VideoWorldModel,
        audit_removed_attention_mass,
        gaussian_ssim_11x11,
        strict_distant_only_reexp_mask,
        strict_mid_reexp_mask,
    )

    t0 = time.time()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["TORCH_HOME"] = "/vol/torch_cache"
    device = torch.device("cuda")
    torch._dynamo.reset()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    mgqa.USE_FLEX_ATTENTION = True
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()

    P = 256
    data_dir = Path("/vol/droid_vq16x16_256px_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_256px_act_v2")
    ckpt_path = ckpt_dir / f"jacobian_helical_2tier_w4_lossgated_82m_256px_s{steps}_seed{seed}.pt"

    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    all_states = torch.load(data_dir / "states_f16.pt", map_location="cpu", weights_only=True)
    ns = index["norm_stats"]
    s_mean = torch.tensor(ns["state_mean"], dtype=torch.float32).view(1, 1, 8)
    s_std = torch.tensor(ns["state_std"], dtype=torch.float32).view(1, 1, 8)
    dq3_std = torch.tensor(ns["dq3_std"], dtype=torch.float32).view(1, 1, 8)

    eps_all = index["episodes"]
    train_eps = [e for e in eps_all if (not e["is_val"]) and e["length"] >= 48]
    val_160 = [e for e in eps_all if e["is_val"] and e["length"] >= 160]
    perm = np.random.default_rng(2026).permutation(len(val_160))
    eps_64 = [val_160[int(i)] for i in perm[:64]]
    ref_64 = [val_160[int(i)] for i in perm[64:128]]
    eval_48 = eps_64[:48]
    eval_32 = eps_64[:32]
    eps_24 = eps_64[:24]

    def _build_ca(ep_list: List[Dict[str, Any]], nf: int, stride: int) -> Tuple[torch.Tensor, torch.Tensor]:
        span = (nf - 1) * stride + 1
        toks = torch.stack([all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0).to(torch.long)
        sts = torch.stack([all_states[e["offset"] : e["offset"] + span : stride] for e in ep_list], dim=0)
        return toks, _build_act(sts, s_mean, s_std, dq3_std)

    clips_id16, act_id16 = _build_ca(eval_48, 16, 3)
    clips_fps48, act_fps48 = _build_ca(eval_32, 48, 1)
    clips_long96, act_long96 = _build_ca(eval_32, 96, 1)
    st_id16 = torch.stack([all_states[e["offset"] : e["offset"] + 15 * 3 + 1 : 3] for e in eval_32], dim=0)
    st_p80 = torch.cat([st_id16[:, :8, :], st_id16[:, 7:8, :].repeat(1, 64, 1), st_id16[:, 8:16, :]], dim=1)
    act_p80 = _build_act(st_p80, s_mean, s_std, dq3_std)
    clips_p80 = torch.cat([clips_id16[:32, : 8 * P], clips_id16[:32, 7 * P : 8 * P].repeat(1, 64), clips_id16[:32, 8 * P : 16 * P]], dim=1)
    mid96, _ = strict_mid_reexp_mask(clips_long96, n_frames=96, patches_per_frame=P, min_gap=24, exclude_sink_frames=2)
    dist96, _ = strict_distant_only_reexp_mask(clips_long96, n_frames=96, patches_per_frame=P, min_gap=24, exclude_sink_frames=2)

    @torch.no_grad()
    def _compute_ce(
        m: VideoWorldModel, clips: torch.Tensor, act: torch.Tensor, nf: int, eval_bs: int,
        ev: Optional[float] = None, lp_slice: Optional[Tuple[int, int]] = None,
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
                    xb, n_frames=nf, grid_hw=(16, 16), return_diagnostics=True,
                    evict_gate_threshold=ev, evict_protect_recent_frames=0, action_cond=ab,
                )
            ce = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1), reduction="none")
            out_ce[s : s + eval_bs] = ce.view(xb.shape[0], T - 1).cpu()
            if diags and "kv_retention_frac" in diags[0]:
                rets.append(float(sum(float(d["kv_retention_frac"].item()) for d in diags) / len(diags)))
            if lp_slice is not None:
                f0, f1 = lp_slice
                lp_l.append(F.log_softmax(lg[:, f0 * P - 1 : f1 * P - 1].float(), dim=-1).cpu())
        return out_ce, (float(sum(rets) / len(rets)) if rets else 1.0), (torch.cat(lp_l, dim=0) if lp_l else None)

    def _sum_ce(ce_2d: torch.Tensor, clips: torch.Tensor, f0: int, f1: int) -> Dict[str, float]:
        N = clips.shape[0]
        F_len = clips.shape[1] // P
        ce_f = torch.zeros((N, F_len, P), dtype=torch.float32)
        ce_f.view(N, -1)[:, 1:] = ce_2d
        cf = clips.view(N, F_len, P)
        ch = torch.zeros((N, F_len, P), dtype=torch.bool)
        ch[:, 1:, :] = cf[:, 1:, :] != cf[:, :-1, :]
        sl, csl = ce_f[:, f0:f1, :], ch[:, f0:f1, :]
        ssl = ~csl
        return {
            "ov": round(float(sl.mean().item()), 4),
            "ch": round(float(sl[csl].mean().item()), 4) if csl.any() else 0.0,
            "st": round(float(sl[ssl].mean().item()), 4) if ssl.any() else 0.0,
        }

    def _kl(lp_ref: torch.Tensor, lp_q: torch.Tensor) -> float:
        return round(float((lp_ref.exp() * (lp_ref - lp_q)).sum(dim=-1).mean().item()), 6)

    torch.manual_seed(seed)
    model = VideoWorldModel(
        arm="jacobian_helical_2tier_w4", vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
        d_head=64, grid_hw=(16, 16), rope_base=10_000.0, slot_pool_mode="mean",
        ruler_window_frames=2, action_dim=16,
    ).to(device)
    n_params = model.count_parameters()

    anneal_start_step: Optional[int] = None
    val_curve: List[Dict[str, Any]] = []
    n_skipped_nan = 0

    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        model.set_jacobian_eps(1e-4)
        train_s = float(ck.get("train_s", 0.0))
        best_step = int(ck.get("best_step", steps))
        anneal_start_step = ck.get("anneal_start_step")
        val_curve = ck.get("val_curve", [])
        print(f"[Stage 12C] Reused cached {ckpt_path.name}", flush=True)
    else:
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
        lr_max, lr_min = 6e-4, 6e-5
        opt = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": 0.1}, {"params": no_decay_p, "weight_decay": 0.0}],
            lr=lr_max, betas=(0.9, 0.95), fused=True,
        )
        mgqa.prewarm_flex_block_masks(16, P, ((2, 0), (4, 0)), device)
        run_m = torch.compile(model)
        rng_tr = np.random.default_rng(3000 + 37 * seed)
        tr_w = np.array([max(1, e["length"] - 46) for e in train_eps], dtype=np.float64)
        tr_w /= tr_w.sum()
        s_mean_g, s_std_g, dq3_std_g = s_mean.to(device), s_std.to(device), dq3_std.to(device)

        def _sample_batch(bs: int) -> Tuple[torch.Tensor, torch.Tensor]:
            ch = rng_tr.choice(len(train_eps), size=bs, replace=True, p=tr_w)
            t_rows, s_rows = [], []
            for ci in ch:
                e = train_eps[int(ci)]
                max_st = max(0, e["length"] - 15 * 3 - 1)
                st_f = int(rng_tr.integers(0, max_st + 1)) if max_st > 0 else 0
                sl = slice(e["offset"] + st_f, e["offset"] + st_f + 16 * 3, 3)
                t_rows.append(all_tokens[sl].reshape(-1))
                s_rows.append(all_states[sl])
            xb = torch.stack(t_rows, dim=0).to(device=device, dtype=torch.long)
            ab = _build_act(torch.stack(s_rows, dim=0).to(device), s_mean_g, s_std_g, dq3_std_g)
            return xb, ab

        warmup_st = 200
        best_val, best_step, best_sd = 1e9, 0, None
        t_tr0 = time.time()
        model.set_jacobian_eps(50.0)
        print(
            f"[Stage 12C] Training loss-gated 256×256 Jacobian (2-tier) ({n_params/1e6:.2f}M, "
            f"gate: step>={min_gate_step} & val<={val_gate_threshold}, fallback={fallback_gate_step}, dur={anneal_duration})...",
            flush=True,
        )
        for step in range(1, steps + 1):
            if step <= warmup_st:
                lr = lr_max * (step / float(warmup_st))
            else:
                prog = (step - warmup_st) / max(1.0, float(steps - warmup_st))
                lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr

            # Loss-gated epsilon schedule!
            if anneal_start_step is None and step >= fallback_gate_step:
                anneal_start_step = step
                print(f"  [12C Gate] Fallback trigger at step {step}!", flush=True)
            if anneal_start_step is None:
                cur_eps = 50.0
            else:
                frac = min(1.0, max(0.0, (step - anneal_start_step) / float(anneal_duration)))
                cur_eps = 50.0 * ((1e-4 / 50.0) ** frac)
            model.set_jacobian_eps(cur_eps)

            model.train()
            opt.zero_grad(set_to_none=True)
            for _ in range(2):  # BS=16, micro_bs=8
                xb, ab = _sample_batch(8)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, _ = run_m(xb, n_frames=16, grid_hw=(16, 16), action_cond=ab)
                    loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1)) / 2.0
                loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(gn):
                opt.step()
            else:
                n_skipped_nan += 1
                opt.zero_grad(set_to_none=True)

            if step % 200 == 0 or step == steps:
                ce_v, _, _ = _compute_ce(model, clips_id16, act_id16, 16, eval_bs=8)
                v_ov = _sum_ce(ce_v, clips_id16, 1, 16)["ov"]
                val_curve.append({"step": step, "val_ov": v_ov, "eps": round(cur_eps, 6)})
                if anneal_start_step is None and step >= min_gate_step and v_ov <= val_gate_threshold:
                    anneal_start_step = step
                    print(f"  [12C Gate] Loss-gate TRIGGERED at step {step} (val_ov={v_ov:.4f} <= {val_gate_threshold})!", flush=True)
                anneal_done = (anneal_start_step is not None) and (step >= anneal_start_step + anneal_duration)
                if anneal_done and v_ov < best_val:
                    best_val, best_step = v_ov, step
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if step % 400 == 0 or step == steps or step == anneal_start_step:
                    print(
                        f"  [12C 256px loss-gated] step {step:4d}/{steps} | val={v_ov:.4f} (best={best_val:.4f}@{best_step}) "
                        f"| eps={cur_eps:.2e} | nan={n_skipped_nan} | {time.time()-t_tr0:.1f}s",
                        flush=True,
                    )

        train_s = time.time() - t_tr0
        if best_sd is not None:
            model.load_state_dict(best_sd)
        model.set_jacobian_eps(1e-4)
        torch.save(
            {
                "model": model.state_dict(),
                "best_val": best_val,
                "best_step": best_step,
                "train_s": train_s,
                "n_params": n_params,
                "action_dim": 16,
                "grid_hw": [16, 16],
                "n_skipped_nan": n_skipped_nan,
                "anneal_start_step": anneal_start_step,
                "val_curve": val_curve,
            },
            ckpt_path,
        )
        vol.commit()
        del run_m, opt
        gc.collect()
        torch.cuda.empty_cache()

    # Exact Stage 9B Evals A-E (teacher-forced + eviction KL)
    mgqa.USE_FLEX_ATTENTION = False
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    ce_id, _, _ = _compute_ce(model, clips_id16, act_id16, 16, eval_bs=8)
    act_z = act_id16.clone()
    act_z[:, :, 8:] = 0.0
    ce_idz, _, _ = _compute_ce(model, clips_id16, act_z, 16, eval_bs=8)
    ce_fps, _, _ = _compute_ce(model, clips_fps48, act_fps48, 48, eval_bs=2)
    ce_96, _, _ = _compute_ce(model, clips_long96, act_long96, 96, eval_bs=1)
    ce_p80, _, _ = _compute_ce(model, clips_p80, act_p80, 80, eval_bs=1)

    # Matched sub16 eviction KL at 96f (24.6k tok)
    ce_96_s16, _, lp_96_s16 = _compute_ce(model, clips_long96[:16], act_long96[:16], 96, eval_bs=1, lp_slice=(64, 96))
    ce_96_t05, ret_t05, lp_96_t05 = _compute_ce(model, clips_long96[:16], act_long96[:16], 96, eval_bs=1, ev=0.05, lp_slice=(64, 96))
    ce_96_t005, ret_t005, lp_96_t005 = _compute_ce(model, clips_long96[:16], act_long96[:16], 96, eval_bs=1, ev=0.005, lp_slice=(64, 96))

    id_m = _sum_ce(ce_id, clips_id16, 1, 16)
    idz_m = _sum_ce(ce_idz, clips_id16, 1, 16)
    fps_m = _sum_ce(ce_fps, clips_fps48, 1, 48)
    l96_m = _sum_ce(ce_96, clips_long96, 1, 96)
    p80_f72 = _sum_ce(ce_p80, clips_p80, 72, 73)
    p80_post = _sum_ce(ce_p80, clips_p80, 72, 80)
    id_post = _sum_ce(ce_id[:32], clips_id16[:32], 8, 16)

    ce96_f = torch.zeros((32, 96, P))
    ce96_f.view(32, -1)[:, 1:] = ce_96
    tf_out = {
        "id16": id_m,
        "act_dCh": round(idz_m["ch"] - id_m["ch"], 4),
        "fps3x_48f": fps_m,
        "long96_24p6k": l96_m,
        "mid_reexp_old": round(float(ce96_f[mid96].mean().item()), 4) if mid96.any() else 0.0,
        "mid_reexp_distant_only": round(float(ce96_f[dist96].mean().item()), 4) if dist96.any() else 0.0,
        "pause64_f72_ch": p80_f72["ch"],
        "pause64_dall": round(p80_post["ov"] - id_post["ov"], 4),
        "sub16_dense_96f_ov": _sum_ce(ce_96_s16, clips_long96[:16], 64, 96)["ov"],
        "evict96_tau005": {
            "evict_pct": round((1.0 - ret_t05) * 100.0, 2),
            "f64_96": _sum_ce(ce_96_t05, clips_long96[:16], 64, 96),
            "kl": _kl(lp_96_s16, lp_96_t05),
        },
        "evict96_tau0005": {
            "evict_pct": round((1.0 - ret_t005) * 100.0, 2),
            "f64_96": _sum_ce(ce_96_t005, clips_long96[:16], 64, 96),
            "kl": _kl(lp_96_s16, lp_96_t005),
        },
    }
    print(f"[Stage 12C TF] {json.dumps(tf_out)}", flush=True)

    # Exact Stage 9B Closed-Loop Native 256×256 RGB Rollouts (96f n=64 T=0.50 + Pause64 3.2s n=24 T=0.85)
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
    for mod in (vq, lpips_fn, dino, r2p1d, r3d):
        for p in mod.parameters():
            p.requires_grad_(False)

    k400_mean = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
    k400_std = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)
    dino_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    dino_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def _decode256(tok_ids: torch.Tensor) -> torch.Tensor:
        B, F_len, _ = tok_ids.shape
        flat = tok_ids.reshape(B * F_len, P).to(device=device, dtype=torch.long)
        imgs = []
        for s in range(0, B * F_len, 32):
            ch = flat[s : s + 32]
            dec = vq.decode(ch.reshape(-1), force_not_quantize=True, shape=(ch.shape[0], 16, 16, vq_emb_dim)).sample.float()
            imgs.append(((dec.clamp(-1, 1) + 1.0) * 0.5).cpu())
        return torch.cat(imgs, dim=0).view(B, F_len, 3, 256, 256)

    @torch.no_grad()
    def _lpips(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        B, F_len, C, H, W = pred.shape
        pf_t = (pred.reshape(B * F_len, C, H, W) * 2.0 - 1.0).to(device)
        gf_t = (gt.reshape(B * F_len, C, H, W) * 2.0 - 1.0).to(device)
        outs = []
        for s in range(0, B * F_len, 32):
            outs.append(lpips_fn(pf_t[s : s + 32], gf_t[s : s + 32]).reshape(-1).cpu())
        return torch.cat(outs, dim=0).view(B, F_len)

    @torch.no_grad()
    def _extract_3d(imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, F_len, C, H, W = imgs.shape
        f1_l, f2_l = [], []
        for s in range(0, B, 16):
            ch = imgs[s : s + 16].to(device=device, dtype=torch.float32)
            bn = ch.shape[0]
            ch112 = F.interpolate(ch.reshape(bn * F_len, C, H, W), size=(112, 112), mode="bilinear", align_corners=False)
            vid = (ch112.view(bn, F_len, C, 112, 112).permute(0, 2, 1, 3, 4) - k400_mean) / k400_std
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                f1_l.append(r2p1d(vid).float().cpu())
                f2_l.append(r3d(vid).float().cpu())
        return torch.cat(f1_l, dim=0), torch.cat(f2_l, dim=0)

    @torch.no_grad()
    def _extract_dino(imgs: torch.Tensor) -> torch.Tensor:
        B, F_len, C, H, W = imgs.shape
        flat = imgs.reshape(B * F_len, C, H, W)
        outs = []
        for s in range(0, B * F_len, 32):
            ch = F.interpolate(flat[s : s + 32].to(device=device, dtype=torch.float32), size=(224, 224), mode="bilinear", align_corners=False)
            ch = ((ch - dino_mean) / dino_std).to(torch.bfloat16)
            outs.append(F.normalize(dino(pixel_values=ch).last_hidden_state[:, 0, :].float(), dim=-1).cpu())
        return torch.cat(outs, dim=0).view(B, F_len, -1).mean(dim=1)

    l96_tok, l96_act = _build_ca(eps_64, 96, 1)
    ref96_tok, _ = _build_ca(ref_64, 96, 1)
    gt96_rgb = _decode256(l96_tok[:, 80 * P :].view(64, 16, P))
    gt96_prev = _decode256(l96_tok[:, 79 * P : 80 * P].view(64, 1, P))
    ref96_rgb = _decode256(ref96_tok[:, 80 * P :].view(64, 16, P))
    ref_r2p1d, ref_r3d = _extract_3d(ref96_rgb)
    ref_dino = _extract_dino(ref96_rgb)

    f5_24_tok, _ = _build_ca(eps_24, 24, 3)
    f5_24_sts = torch.stack([all_states[e["offset"] : e["offset"] + 23 * 3 + 1 : 3] for e in eps_24], dim=0)
    p64_tok = torch.cat([f5_24_tok[:, : 8 * P], f5_24_tok[:, 7 * P : 8 * P].repeat(1, 64), f5_24_tok[:, 8 * P : 24 * P]], dim=1)
    p64_sts = torch.cat([f5_24_sts[:, :8, :], f5_24_sts[:, 7:8, :].repeat(1, 64, 1), f5_24_sts[:, 8:24, :]], dim=1)
    p64_act = _build_act(p64_sts, s_mean, s_std, dq3_std)
    gt_p64_rgb = _decode256(p64_tok[:, 72 * P :].view(24, 16, P))
    gt_p64_prev = _decode256(p64_tok[:, 71 * P : 72 * P].view(24, 1, P))
    gt_p64_r2p1d, _ = _extract_3d(gt_p64_rgb)

    @torch.no_grad()
    def _rollout(gt_s: torch.Tensor, act_s: torch.Tensor, pf: int, gf: int, ev=None, temp: float = 0.50, base_seed: int = 9000, chunk_bs: int = 16) -> Tuple[torch.Tensor, float]:
        outs = []
        tot_l, tot_d = 0.0, 0.0
        for s in range(0, gt_s.shape[0], chunk_bs):
            e = min(gt_s.shape[0], s + chunk_bs)
            pr = gt_s[s:e, : pf * P].to(device=device, dtype=torch.long)
            ab = act_s[s:e, : pf + gf].to(device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gtok, _, st = model.generate_frames_compacted(
                    pr, prompt_frames=pf, gen_frames=gf, grid_hw=(16, 16),
                    evict_gate_threshold=ev, evict_protect_recent_frames=0,
                    prefill_chunk_frames=16, temperature=temp, top_p=0.90,
                    episode_seeds=[base_seed + i for i in range(s, e)], return_stats=True, action_cond=ab,
                )
            outs.append(gtok.cpu())
            tot_l += float(st["mean_live_kv_tokens"]) * float(e - s)
            tot_d += float(st["dense_tokens"]) * float(e - s)
        return torch.cat(outs, dim=0), (tot_l / max(1.0, tot_d))

    def _score(gen_t: torch.Tensor, last_pt: torch.Tensor, gt_rgb: torch.Tensor, gt_prev: torch.Tensor, rf1, rf2=None, rd=None) -> Dict[str, Any]:
        pred_rgb = _decode256(gen_t)
        sq = (pred_rgb - gt_rgb).pow(2)
        psnr_ep = (-10.0 * torch.log10(sq.mean(dim=(2, 3, 4)).clamp(min=1e-8))).mean(dim=1)
        ssim_ep = gaussian_ssim_11x11(pred_rgb, gt_rgb).mean(dim=1)
        lp_ep = _lpips(pred_rgb, gt_rgb).mean(dim=1)
        mot_m = ((gt_rgb - gt_prev).abs().mean(dim=2, keepdim=True) > 0.05).expand_as(gt_rgb)
        mse_mot = float(sq[mot_m].mean().clamp(min=1e-8).item()) if mot_m.any() else 1e-8
        same_f = (gen_t == last_pt.unsqueeze(1).expand_as(gen_t)).float().mean(dim=(1, 2))
        f1, f2 = _extract_3d(pred_rgb)
        out: Dict[str, Any] = {
            "psnr": round(float(psnr_ep.mean().item()), 3),
            "psnr_motion": round(float(-10.0 * math.log10(mse_mot)), 3),
            "ssim11": round(float(ssim_ep.mean().item()), 4),
            "lpips": round(float(lp_ep.mean().item()), 4),
            "fvd_r2plus1d18": round(_frechet_distance(f1, rf1), 3),
            "kvd_r2plus1d18_x1e3": round(_unbiased_rbf_mmd2(f1, rf1) * 1000.0, 4),
            "exact_freeze_cnt": int((same_f >= 0.999).sum().item()),
            "near_freeze_cnt": int((same_f >= 0.95).sum().item()),
        }
        if rf2 is not None:
            out["fvd_r3d18"] = round(_frechet_distance(f2, rf2), 3)
        if rd is not None:
            out["dino_app_mmd2_x1e3"] = round(_unbiased_rbf_mmd2(_extract_dino(pred_rgb), rd) * 1000.0, 4)
        return out

    ro_96, ro_p64 = {}, {}
    for lbl, ev_v in (("dense", None), ("evict_tau005", 0.05), ("evict_tau0005", 0.005)):
        g96, ret96 = _rollout(l96_tok, l96_act, 80, 16, ev=ev_v, temp=0.50, base_seed=9000, chunk_bs=16)
        s96 = _score(g96, l96_tok[:, 79 * P : 80 * P], gt96_rgb, gt96_prev, ref_r2p1d, ref_r3d, ref_dino)
        s96["kv_retention_frac"] = round(ret96, 4)
        ro_96[lbl] = s96

        gp64, retp = _rollout(p64_tok, p64_act, 72, 16, ev=ev_v, temp=0.85, base_seed=9100, chunk_bs=12)
        sp64 = _score(gp64, p64_tok[:, 71 * P : 72 * P], gt_p64_rgb, gt_p64_prev, gt_p64_r2p1d)
        sp64["kv_retention_frac"] = round(retp, 4)
        ro_p64[lbl] = sp64
        print(
            f"  [12C 256px {lbl:13s}] 96f PSNR={s96['psnr']:.2f} AppMMD={s96['dino_app_mmd2_x1e3']:.2f} FVD={s96['fvd_r2plus1d18']:.1f} ret={ret96*100:.1f}% | "
            f"P64 FVD={sp64['fvd_r2plus1d18']:.1f} KVD={sp64['kvd_r2plus1d18_x1e3']:.2f} frz={sp64['exact_freeze_cnt']}/{sp64['near_freeze_cnt']}",
            flush=True,
        )

    # Evaluate pre-registered G12C-1 gates verbatim
    gates = {
        "id16_le_2p013": bool(tf_out["id16"]["ov"] <= 2.013),
        "long96_le_1p636": bool(tf_out["long96_24p6k"]["ov"] <= 1.636),
        "evict_kl_le_0p02_tau005": bool(tf_out["evict96_tau005"]["kl"] <= 0.02 and tf_out["evict96_tau005"]["evict_pct"] >= 75.0),
        "evict_kl_le_0p02_tau0005": bool(tf_out["evict96_tau0005"]["kl"] <= 0.02 and tf_out["evict96_tau0005"]["evict_pct"] >= 75.0),
        "rollout_96f_psnr_ge_19p0_dense": bool(ro_96["dense"]["psnr"] >= 19.0),
        "rollout_96f_psnr_ge_19p0_evict005": bool(ro_96["evict_tau005"]["psnr"] >= 19.0),
    }
    gates["G12C_1_ALL_PASS"] = bool(
        gates["id16_le_2p013"]
        and gates["long96_le_1p636"]
        and (gates["evict_kl_le_0p02_tau005"] or gates["evict_kl_le_0p02_tau0005"])
        and gates["rollout_96f_psnr_ge_19p0_dense"]
    )
    elapsed = time.time() - t0
    out_obj = {
        "stage": "12C_256px_loss_gated",
        "arm": "jacobian_helical_2tier_w4_lossgated",
        "seed": seed,
        "steps": steps,
        "n_params": n_params,
        "train_s": round(train_s, 1),
        "best_step": best_step,
        "n_skipped_nan": n_skipped_nan,
        "anneal_start_step": anneal_start_step,
        "anneal_duration": anneal_duration,
        "val_curve": val_curve,
        "teacher_forced": tf_out,
        "rollout_96f_T050_n64": ro_96,
        "rollout_pause64_3p2s_T085_n24": ro_p64,
        "gates": gates,
        "elapsed_s": round(elapsed, 1),
        "est_cost_usd": round((elapsed / 3600.0) * H100_RATE_PER_HR, 3),
    }
    out_vol = Path("/vol/stage12_results")
    out_vol.mkdir(parents=True, exist_ok=True)
    (out_vol / "stage12c_256px_loss_gated.json").write_text(json.dumps(out_obj, indent=2))
    vol.commit()
    return out_obj


@app.local_entrypoint()
def main() -> None:
    res = run_stage12c_256px_loss_gated.remote()
    out_p = Path("results/stage12c_256px_loss_gated.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"[Stage 12C] DONE! Est cost = ${res['est_cost_usd']:.3f} | GATES={json.dumps(res['gates'])} (saved {out_p})", flush=True)
