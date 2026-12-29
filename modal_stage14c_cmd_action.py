"""Stage 14C (Est ~$5.30 H100, Cap $7.50): Strictly Command-Conditioned DROID 3-Seed Validation
(`actions_f16.pt` ONLY — zero realized `states_f16.pt` during training or open-loop rollout).

Pre-registered in `PREREG_STAGE14_FACTORIAL_DEDUP_FLOW_CMDACT.md`:
  Directly addresses Reviewer Concern 5 (Priority 3: commanded controller actions vs. realized states).
  Uses ONLY `/vol/droid_vq8x8_4m_act_v1/actions_f16.pt` (8-DoF commanded target joint/gripper pose `u_t`,
  issued at step `t` to drive transition `t -> t+1`, verified via probe `|u_t - q_{t+1}| < |u_t - q_t|`):
    For predicting frame `f` (given observed frames `0..f-1`):
      u_drive[0] = u[0],       du_cmd[0] = 0
      u_drive[f] = u[f - 1],   du_cmd[f] = u_drive[f] - u_drive[f - 1]   (for f >= 1)
    Normalized strictly using TRAIN-only action mean/std & 5fps command-delta std!
    During Pause64 (`12f + 64f pause + 16f resume`):
      Pause frames `12..75` receive held command `u_drive = u[10]` (`du_cmd = 0`);
      Resume frames `76..91` receive the real future commanded setpoints `u[11..26]`!
  Trains 3 seeds `{42, 101, 202}` x 2 matched arms (`standard_mrope_2tier_w4` vs. `jacobian_helical_2tier_w4`)
  at 81.9M (`3,000` steps), then evaluates full TF (incl. `Δ_cmd_act`), eviction KL, `n=128` swap, and
  open-loop Exact/Jittered/Natural/Static rollouts WITH RAFT-Small optical-flow trajectory accuracy.

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run --detach modal_stage14c_cmd_action.py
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

APP_NAME = "helical-mrope-stage14c-cmd-action"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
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


def _compute_cmd_norm_stats(all_actions: "Any", train_eps: List[Dict[str, Any]]) -> Tuple["Any", "Any", "Any"]:
    import torch

    sample_a = torch.cat(
        [torch.nan_to_num(all_actions[e["offset"] : e["offset"] + e["length"]].float()) for e in train_eps[:1000]],
        dim=0,
    )
    sample_du3 = torch.cat(
        [
            torch.nan_to_num(all_actions[e["offset"] + 3 : e["offset"] + e["length"] : 3].float())
            - torch.nan_to_num(all_actions[e["offset"] : e["offset"] + e["length"] - 3 : 3].float())
            for e in train_eps[:1000]
            if e["length"] >= 10
        ],
        dim=0,
    )
    a_mean = sample_a.mean(dim=0).view(1, 1, 8)
    a_std = sample_a.std(dim=0).clamp(min=1e-4).view(1, 1, 8)
    du3_std = sample_du3.std(dim=0).clamp(min=1e-4).view(1, 1, 8)
    return a_mean, a_std, du3_std


def _build_cmd_act(u_drive_seq: "Any", a_mean: "Any", a_std: "Any", du3_std: "Any", zero_delta: bool = False) -> "Any":
    """Build strictly causal 16-d command vector `[norm(u_drive[f]), norm(u_drive[f] - u_drive[f-1])]`."""
    import torch

    u = torch.nan_to_num(u_drive_seq.float(), nan=0.0, posinf=0.0, neginf=0.0)
    if zero_delta:
        du = torch.zeros_like(u)
    else:
        du = torch.cat([torch.zeros_like(u[:, :1, :]), u[:, 1:, :] - u[:, :-1, :]], dim=1)
    return torch.cat([((u - a_mean) / a_std).clamp(-10.0, 10.0), (du / du3_std).clamp(-10.0, 10.0)], dim=-1)


def _seq_to_u_drive(actions_seq: "Any") -> "Any":
    """Shift sampled action stream by 1 frame: `u_drive[f] = actions_seq[f - 1]` (command issued at `f-1` -> frame `f`)."""
    import torch

    return torch.cat([actions_seq[:, :1, :], actions_seq[:, :-1, :]], dim=1)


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


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    single_use_containers=True,
    volumes={"/vol": vol},
)
def train_cmd_action_arm(arm: str, seed: int, steps: int = 3000) -> Dict[str, Any]:
    """Train 81.9M DROID arm conditioned STRICTLY on commanded actions (`actions_f16.pt` only)."""
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.video_wm import VideoWorldModel

    t0 = time.time()
    device = torch.device("cuda")
    torch._dynamo.reset()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    mgqa.USE_FLEX_ATTENTION = True
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()

    data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_cmd_act_v1")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{arm}_82m_cmdact_s{steps}_seed{seed}.pt"

    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        bv_ck = float(ck.get("best_val", float("nan")))
        if math.isfinite(bv_ck) and bv_ck < 100.0:
            print(f"[14C Train] Reusing cached {ckpt_path.name} (best={bv_ck:.4f})", flush=True)
            return {
                "arm": arm,
                "seed": seed,
                "reused": True,
                "n_params": ck.get("n_params", 0),
                "best_val": round(bv_ck, 4),
                "best_step": ck.get("best_step", steps),
                "train_s": ck.get("train_s", 0.0),
                "n_skipped_nan": ck.get("n_skipped_nan", 0),
                "est_cost_usd": 0.0,
            }

    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    all_actions = torch.load(data_dir / "actions_f16.pt", map_location="cpu", weights_only=True)

    eps_all = index["episodes"]
    train_eps = [e for e in eps_all if (not e["is_val"]) and e["length"] >= 72]
    val_160 = [e for e in eps_all if e["is_val"] and e["length"] >= 160]
    a_mean, a_std, du3_std = _compute_cmd_norm_stats(all_actions, train_eps)

    perm = np.random.default_rng(2026).permutation(len(val_160))
    eval_64 = [val_160[int(i)] for i in perm[:64]]

    clips_id24 = torch.stack(
        [all_tokens[e["offset"] : e["offset"] + 23 * 3 + 1 : 3].reshape(-1) for e in eval_64], dim=0
    ).to(torch.long)
    u_id24 = _seq_to_u_drive(
        torch.stack([all_actions[e["offset"] : e["offset"] + 23 * 3 + 1 : 3] for e in eval_64], dim=0)
    )
    act_id24 = _build_cmd_act(u_id24, a_mean, a_std, du3_std)

    torch.manual_seed(seed)
    model = VideoWorldModel(
        arm=arm,
        vocab_size=8192,
        n_layers=12,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_head=64,
        grid_hw=(8, 8),
        rope_base=10_000.0,
        slot_pool_mode="mean",
        ruler_window_frames=2,
        action_dim=16,
    ).to(device)
    n_params = model.count_parameters()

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
    lr_max, lr_min = 4e-4, 4e-5
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": no_decay_p, "weight_decay": 0.0}],
        lr=lr_max,
        betas=(0.9, 0.95),
        fused=True,
    )
    mgqa.prewarm_flex_block_masks(24, 64, ((2, 0), (4, 0)), device)
    run_m = torch.compile(model)

    rng_tr = np.random.default_rng(3000 + 37 * seed)
    tr_w = np.array([max(1, e["length"] - 70) for e in train_eps], dtype=np.float64)
    tr_w /= tr_w.sum()
    a_mean_g, a_std_g, du3_std_g = a_mean.to(device), a_std.to(device), du3_std.to(device)

    def _sample_batch(bs: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ch = rng_tr.choice(len(train_eps), size=bs, replace=True, p=tr_w)
        t_rows, a_rows = [], []
        for ci in ch:
            e = train_eps[int(ci)]
            max_st = max(0, e["length"] - 23 * 3 - 1)
            st_f = int(rng_tr.integers(0, max_st + 1)) if max_st > 0 else 0
            sl = slice(e["offset"] + st_f, e["offset"] + st_f + 24 * 3, 3)
            t_rows.append(all_tokens[sl].reshape(-1))
            a_rows.append(all_actions[sl])
        xb = torch.stack(t_rows, dim=0).to(device=device, dtype=torch.long)
        u_dr = _seq_to_u_drive(torch.stack(a_rows, dim=0).to(device))
        ab = _build_cmd_act(u_dr, a_mean_g, a_std_g, du3_std_g)
        return xb, ab

    is_jac = arm == "jacobian_helical_2tier_w4"
    warmup_st = max(50, steps // 10)
    eps_ann_st = max(50, steps // 5)
    best_val, best_step, best_sd = 1e9, 0, None
    n_skipped_nan = 0
    t_tr0 = time.time()
    print(f"[14C Train] {arm} CMD-ACTION ONLY ({n_params/1e6:.2f}M, s{steps}, seed={seed})...", flush=True)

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
            cur_eps = 50.0 * ((1e-4 / 50.0) ** frac)
            model.set_jacobian_eps(cur_eps)
        else:
            cur_eps = 0.0

        model.train()
        opt.zero_grad(set_to_none=True)
        for _ in range(4):
            xb, ab = _sample_batch(8)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = run_m(xb, n_frames=24, grid_hw=(8, 8), action_cond=ab)
                loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1)) / 4.0
            loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
        else:
            n_skipped_nan += 1
            opt.zero_grad(set_to_none=True)

        if step % 250 == 0 or step == steps:
            model.eval()
            ce_sum, n_tok = 0.0, 0
            with torch.no_grad():
                for s in range(0, 64, 16):
                    xb = clips_id24[s : s + 16].to(device)
                    ab = act_id24[s : s + 16].to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg, _ = model(xb, n_frames=24, grid_hw=(8, 8), action_cond=ab)
                    ce = F.cross_entropy(lg[:, 63:-1].float().reshape(-1, 8192), xb[:, 64:].reshape(-1), reduction="sum")
                    ce_sum += float(ce.item())
                    n_tok += int(xb[:, 64:].numel())
            v_ov = ce_sum / max(1, n_tok)
            if ((not is_jac) or step >= eps_ann_st) and v_ov < best_val:
                best_val, best_step = v_ov, step
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if step in (500, 1000, 2000, steps):
                print(
                    f"  [14C {arm} s{seed}] step {step:4d}/{steps} | eps={cur_eps:.5f} | val={v_ov:.4f} "
                    f"(best={best_val:.4f}@{best_step}) | nan={n_skipped_nan} | {time.time()-t_tr0:.1f}s",
                    flush=True,
                )

    train_s = time.time() - t_tr0
    if best_sd is not None:
        model.load_state_dict(best_sd)
    if is_jac:
        model.set_jacobian_eps(1e-4)
    torch.save(
        {
            "model": model.state_dict(),
            "best_val": best_val,
            "best_step": best_step,
            "train_s": train_s,
            "n_params": n_params,
            "action_dim": 16,
            "conditioning": "commanded_action_only_actions_f16",
            "n_skipped_nan": n_skipped_nan,
        },
        ckpt_path,
    )
    vol.commit()
    elapsed = time.time() - t0
    return {
        "arm": arm,
        "seed": seed,
        "reused": False,
        "n_params": n_params,
        "best_val": round(best_val, 4),
        "best_step": best_step,
        "train_s": round(train_s, 1),
        "n_skipped_nan": n_skipped_nan,
        "est_cost_usd": round((elapsed / 3600.0) * H100_RATE_PER_HR, 3),
    }


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    single_use_containers=True,
    volumes={"/vol": vol},
)
def eval_stage14c_seed(seed: int, steps: int = 3000) -> Dict[str, Any]:
    """Evaluate strictly command-conditioned M-RoPE vs. Jacobian on ONE seed (TF + swap + open-loop rollouts w/ RAFT)."""
    import sys

    import lpips
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from diffusers import VQModel
    from huggingface_hub import hf_hub_download
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.eval_metrics import compute_flow_trajectory_metrics
    from helical_mrope.video_wm import VideoWorldModel, gaussian_ssim_11x11, strict_distant_only_reexp_mask

    t0 = time.time()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["TORCH_HOME"] = "/vol/torch_cache"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    mgqa.USE_FLEX_ATTENTION = False
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()

    out_vol = Path("/vol/stage14_results")
    out_vol.mkdir(parents=True, exist_ok=True)
    seed_cache = out_vol / f"stage14c_seed_{seed}.json"
    if seed_cache.exists():
        print(f"[Stage 14C s{seed}] Reusing cached {seed_cache.name}", flush=True)
        return json.loads(seed_cache.read_text())

    data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_cmd_act_v1")
    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    all_actions = torch.load(data_dir / "actions_f16.pt", map_location="cpu", weights_only=True)
    all_states = torch.load(data_dir / "states_f16.pt", map_location="cpu", weights_only=True)  # ONLY for natural pause mining match!

    train_eps = [e for e in index["episodes"] if (not e["is_val"]) and e["length"] >= 72]
    a_mean, a_std, du3_std = _compute_cmd_norm_stats(all_actions, train_eps)

    val_160 = [e for e in index["episodes"] if e["is_val"] and e["length"] >= 160]
    perm = np.random.default_rng(2026).permutation(len(val_160))
    eps_64 = [val_160[int(i)] for i in perm[:64]]
    eps_48 = eps_64[:48]
    eps_32 = eps_64[:32]

    def _build_cmd_clips(ep_list: List[Dict[str, Any]], nf: int, stride: int, zero_delta: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        span = (nf - 1) * stride + 1
        toks = torch.stack(
            [all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0
        ).to(torch.long)
        acts_raw = torch.stack([all_actions[e["offset"] : e["offset"] + span : stride] for e in ep_list], dim=0)
        return toks, _build_cmd_act(_seq_to_u_drive(acts_raw), a_mean, a_std, du3_std, zero_delta=zero_delta)

    # Load evaluators
    vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()
    vq_emb_dim = int(vq.quantize.embedding.weight.shape[1])
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    r2p1d = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1)
    r2p1d.fc = nn.Identity()
    r2p1d = r2p1d.to(device).eval()
    i3d_p = hf_hub_download("flateon/FVD-I3D-torchscript", "i3d_torchscript.pt")
    i3d = torch.jit.load(i3d_p, map_location=device).eval()
    raft = raft_small(weights=Raft_Small_Weights.DEFAULT).to(device).eval()
    for mod in (vq, lpips_fn, r2p1d, i3d, raft):
        for p in mod.parameters():
            p.requires_grad_(False)

    k400_mean = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
    k400_std = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)

    @torch.no_grad()
    def _decode(tok_ids: torch.Tensor) -> torch.Tensor:
        B, F_len, _ = tok_ids.shape
        flat = tok_ids.reshape(B * F_len, 64).to(device=device, dtype=torch.long)
        imgs = []
        for s in range(0, B * F_len, 128):
            ch = flat[s : s + 128]
            dec = vq.decode(ch.reshape(-1), force_not_quantize=True, shape=(ch.shape[0], 8, 8, vq_emb_dim)).sample.float()
            imgs.append(((dec.clamp(-1, 1) + 1.0) * 0.5).cpu())
        return torch.cat(imgs, dim=0).view(B, F_len, 3, 128, 128)

    @torch.no_grad()
    def _encode_rgb_128(imgs: torch.Tensor) -> torch.Tensor:
        B, F_len, C, H, W = imgs.shape
        flat = imgs.reshape(B * F_len, C, H, W)
        toks = []
        for s in range(0, B * F_len, 128):
            ch = flat[s : s + 128].to(device=device, dtype=torch.bfloat16) * 2.0 - 1.0
            lat = vq.encode(ch).latents
            _, _, (_, _, indices) = vq.quantize(lat)
            toks.append(indices.reshape(ch.shape[0], 64).long().cpu())
        return torch.cat(toks, dim=0).view(B, F_len, 64)

    @torch.no_grad()
    def _extract_k400(imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, F_len, C, H, W = imgs.shape
        r2_l, i3_l = [], []
        for s in range(0, B, 16):
            ch = imgs[s : s + 16].to(device=device, dtype=torch.float32)
            bn = ch.shape[0]
            ch112 = F.interpolate(ch.reshape(bn * F_len, C, H, W), size=(112, 112), mode="bilinear", align_corners=False)
            vid_r2 = (ch112.view(bn, F_len, C, 112, 112).permute(0, 2, 1, 3, 4) - k400_mean) / k400_std
            vid_i3 = (ch.permute(0, 2, 1, 3, 4) * 255.0).contiguous()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                r2_l.append(r2p1d(vid_r2).float().cpu())
            i3_l.append(i3d(vid_i3, rescale=True, resize=True, return_features=True).float().cpu())
        return torch.cat(r2_l, dim=0), torch.cat(i3_l, dim=0)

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
    def _compute_raft_flows(prev_frame: torch.Tensor, gen_frames: torch.Tensor) -> torch.Tensor:
        seq = torch.cat([prev_frame, gen_frames], dim=1)
        B, Fp1, C, H, W = seq.shape
        T_tr = Fp1 - 1
        img1 = (seq[:, :-1].reshape(B * T_tr, C, H, W) * 2.0 - 1.0).contiguous()
        img2 = (seq[:, 1:].reshape(B * T_tr, C, H, W) * 2.0 - 1.0).contiguous()
        flows = []
        for s in range(0, B * T_tr, 64):
            i1 = img1[s : s + 64].to(device=device, dtype=torch.float32)
            i2 = img2[s : s + 64].to(device=device, dtype=torch.float32)
            flows.append(raft(i1, i2)[-1].float().cpu())
        return torch.cat(flows, dim=0).view(B, T_tr, 2, H, W)

    def _load(arm: str) -> VideoWorldModel:
        p = ckpt_dir / f"{arm}_82m_cmdact_s{steps}_seed{seed}.pt"
        sd = torch.load(p, map_location="cpu", weights_only=False)["model"]
        dff = VideoWorldModel.infer_dff_from_state_dict(sd)
        m = VideoWorldModel(
            arm=arm,
            vocab_size=8192,
            n_layers=12,
            d_model=768,
            n_heads=12,
            n_kv_heads=4,
            d_head=64,
            d_ff=dff,
            grid_hw=(8, 8),
            rope_base=10_000.0,
            slot_pool_mode="mean",
            ruler_window_frames=2,
            action_dim=16,
        )
        m.load_state_dict(sd)
        if arm == "jacobian_helical_2tier_w4":
            m.set_jacobian_eps(1e-4)
        return m.to(device=device, dtype=torch.bfloat16).eval()

    # Build strictly commanded-action splits
    clips_id24, act_id24 = _build_cmd_clips(eps_64, 24, 3, zero_delta=False)
    _, act_id24_zero = _build_cmd_clips(eps_64, 24, 3, zero_delta=True)
    clips_fps, act_fps = _build_cmd_clips(eps_64, 72, 1)
    clips_144, act_144 = _build_cmd_clips(eps_48, 144, 1)
    dist_mid144, _ = strict_distant_only_reexp_mask(
        clips_144, n_frames=144, patches_per_frame=64, min_gap=24, exclude_sink_frames=2
    )
    cf144 = clips_144.view(48, 144, 64)

    # n=128 counterfactual swap cases (same RNG=12000)
    rng_sw = np.random.default_rng(12000)
    cand_coords = torch.nonzero(dist_mid144, as_tuple=False)
    valid_idx = [i for i in range(cand_coords.shape[0]) if 32 <= int(cand_coords[i, 1]) <= 136]
    rng_sw.shuffle(valid_idx)
    swap_cases: List[Dict[str, Any]] = []
    used_cf = set()
    for idx_i in valid_idx:
        c_i, f_i, p_i = int(cand_coords[idx_i, 0]), int(cand_coords[idx_i, 1]), int(cand_coords[idx_i, 2])
        if (c_i, f_i) in used_cf:
            continue
        tok_a = int(cf144[c_i, f_i, p_i].item())
        prefix_p = cf144[c_i, :f_i, p_i]
        if (prefix_p[:2] == tok_a).any() or (prefix_p[f_i - 24 : f_i] == tok_a).any() or not (prefix_p[2 : f_i - 24] == tok_a).any():
            continue
        tok_ap = None
        for off_c in range(1, 48):
            cand_tok = int(cf144[(c_i + off_c) % 48, 10, p_i].item())
            if cand_tok != tok_a and not (prefix_p == cand_tok).any():
                tok_ap = cand_tok
                break
        if tok_ap is None:
            continue
        used_cf.add((c_i, f_i))
        swap_cases.append({"c": c_i, "f": f_i, "p": p_i, "A": tok_a, "A_prime": tok_ap})
        if len(swap_cases) >= 128:
            break

    # Commanded-action Pause64: frames 0..11 driven by u[0..10]; pause frames 12..75 hold u[10] (du=0); resume 76..91 driven by u[11..26]!
    f5_40_tok, _ = _build_cmd_clips(eps_32, 40, 3)
    f5_40_u = _seq_to_u_drive(torch.stack([all_actions[e["offset"] : e["offset"] + 39 * 3 + 1 : 3] for e in eps_32], dim=0))
    p64_tok = torch.cat(
        [f5_40_tok[:, : 12 * 64], f5_40_tok[:, 11 * 64 : 12 * 64].repeat(1, 64), f5_40_tok[:, 12 * 64 : 28 * 64]], dim=1
    )
    p64_u = torch.cat([f5_40_u[:, :12, :], f5_40_u[:, 11:12, :].repeat(1, 64, 1), f5_40_u[:, 12:28, :]], dim=1)
    p64_act = _build_cmd_act(p64_u, a_mean, a_std, du3_std)
    gt_p64_rgb = _decode(p64_tok[:, 76 * 64 :].view(32, 16, 64))
    gt_p64_prev = _decode(p64_tok[:, 75 * 64 : 76 * 64].view(32, 1, 64))
    gt_p64_r2, gt_p64_i3 = _extract_k400(gt_p64_rgb)
    gt_p64_flow = _compute_raft_flows(gt_p64_prev, gt_p64_rgb)

    f11_rgb = _decode(f5_40_tok[:, 11 * 64 : 12 * 64].view(32, 1, 64))[:, 0]
    g_jit = torch.Generator().manual_seed(12123)
    jit_frames = torch.empty((32, 64, 3, 128, 128), dtype=torch.float32)
    for fi in range(64):
        dx = torch.randint(-1, 2, (32,), generator=g_jit)
        dy = torch.randint(-1, 2, (32,), generator=g_jit)
        noise = torch.randn((32, 3, 128, 128), generator=g_jit) * (4.0 / 255.0)
        for bi in range(32):
            sx, sy = int(dx[bi].item()), int(dy[bi].item())
            padded = F.pad(f11_rgb[bi : bi + 1], (1, 1, 1, 1), mode="replicate")
            shifted = padded[0, :, 1 + sy : 1 + sy + 128, 1 + sx : 1 + sx + 128]
            jit_frames[bi, fi] = (shifted + noise[bi]).clamp(0.0, 1.0)
    jit_pause_tok = _encode_rgb_128(jit_frames)
    p64_jit_tok = torch.cat(
        [f5_40_tok[:, : 12 * 64], jit_pause_tok.reshape(32, 64 * 64), f5_40_tok[:, 12 * 64 : 28 * 64]], dim=1
    )
    gt_jit_prev = _decode(p64_jit_tok[:, 75 * 64 : 76 * 64].view(32, 1, 64))

    # Static zero-command-change negative control
    stat_tok = torch.cat([f5_40_tok[:, : 12 * 64], f5_40_tok[:, 11 * 64 : 12 * 64].repeat(1, 80)], dim=1)
    stat_u = torch.cat([f5_40_u[:, :12, :], f5_40_u[:, 11:12, :].repeat(1, 80, 1)], dim=1)
    stat_act = _build_cmd_act(stat_u, a_mean, a_std, du3_std)
    gt_stat_rgb = _decode(stat_tok[:, 76 * 64 :].view(32, 16, 64))

    # Exact same 32 Natural DROID Pause episodes as Stage 12A, conditioned ONLY on `actions_f16.pt`!
    nat_candidates = []
    for e in val_160:
        n5 = (e["length"] - 1) // 3 + 1
        if n5 < 64:
            continue
        tk5 = all_tokens[e["offset"] : e["offset"] + (n5 - 1) * 3 + 1 : 3].to(torch.long)
        st5 = all_states[e["offset"] : e["offset"] + (n5 - 1) * 3 + 1 : 3].float()
        dq5 = torch.zeros(n5)
        dq5[1:] = (st5[1:] - st5[:-1]).norm(dim=-1)
        chg5 = torch.zeros(n5)
        chg5[1:] = (tk5[1:] != tk5[:-1]).float().mean(dim=-1)
        best_score, best_fres = -1e9, -1
        for f_res in range(48, n5 - 16):
            pause_dq = float(dq5[f_res - 24 : f_res].mean().item())
            pause_chg = float(chg5[f_res - 24 : f_res].mean().item())
            post_dq = float(dq5[f_res : f_res + 16].mean().item())
            post_chg = float(chg5[f_res : f_res + 16].mean().item())
            if pause_dq < 0.025 and pause_chg < 0.20 and post_dq > 0.05 and post_chg > 0.12:
                sc = post_dq - 5.0 * pause_dq - 2.0 * pause_chg
                if sc > best_score:
                    best_score, best_fres = sc, f_res
        if best_fres >= 48:
            nat_candidates.append((best_score, e, best_fres))
    nat_candidates.sort(key=lambda r: r[0], reverse=True)
    nat_sel = nat_candidates[:32]
    nat_tok = torch.stack(
        [all_tokens[r[1]["offset"] + (r[2] - 48) * 3 : r[1]["offset"] + (r[2] + 16) * 3 : 3].reshape(-1) for r in nat_sel],
        dim=0,
    ).to(torch.long)
    nat_u = _seq_to_u_drive(
        torch.stack(
            [all_actions[r[1]["offset"] + (r[2] - 48) * 3 : r[1]["offset"] + (r[2] + 16) * 3 : 3] for r in nat_sel],
            dim=0,
        )
    )
    nat_act = _build_cmd_act(nat_u, a_mean, a_std, du3_std)
    gt_nat_rgb = _decode(nat_tok[:, 48 * 64 :].view(32, 16, 64))
    gt_nat_prev = _decode(nat_tok[:, 47 * 64 : 48 * 64].view(32, 1, 64))
    gt_nat_r2, gt_nat_i3 = _extract_k400(gt_nat_rgb)
    gt_nat_flow = _compute_raft_flows(gt_nat_prev, gt_nat_rgb)

    @torch.no_grad()
    def _ce_and_lp(m: VideoWorldModel, clips: torch.Tensor, act: torch.Tensor, nf: int, bs: int, sw=None, ev=None, lp_slice=None):
        N, T = clips.shape
        out_ce = torch.empty((N, T - 1), dtype=torch.float32)
        lp_l, rets = [], []
        for s in range(0, N, bs):
            xb = clips[s : s + bs].to(device)
            ab = act[s : s + bs].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, diags = m(
                    xb,
                    n_frames=nf,
                    grid_hw=(8, 8),
                    return_diagnostics=True,
                    sink_window_frames=sw,
                    evict_gate_threshold=ev,
                    evict_protect_recent_frames=0,
                    action_cond=ab,
                )
            ce = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1), reduction="none")
            out_ce[s : s + bs] = ce.view(xb.shape[0], T - 1).cpu()
            if diags and "kv_retention_frac" in diags[0]:
                rets.append(float(sum(float(d["kv_retention_frac"].item()) for d in diags) / len(diags)))
            if lp_slice is not None:
                f0, f1 = lp_slice
                lp_l.append(F.log_softmax(lg[:, f0 * 64 - 1 : f1 * 64 - 1].float(), dim=-1).cpu())
        return out_ce, (float(sum(rets) / len(rets)) if rets else 1.0), (torch.cat(lp_l, dim=0) if lp_l else None)

    def _kl(lp_ref: torch.Tensor, lp_q: torch.Tensor) -> float:
        return round(float((lp_ref.exp() * (lp_ref - lp_q)).sum(dim=-1).mean().item()), 6)

    def _mask_nll(ce_2d: torch.Tensor, mask_3d: torch.Tensor) -> float:
        N, F_len, P = mask_3d.shape
        ce_f = torch.zeros((N, F_len, P), dtype=torch.float32)
        ce_f.view(N, -1)[:, 1:] = ce_2d
        return round(float(ce_f[mask_3d].mean().item()), 4) if mask_3d.any() else 0.0

    @torch.no_grad()
    def _eval_swap128(m: VideoWorldModel, sw=None, ev=None) -> Dict[str, Any]:
        d_swaps, dir_sens, r_gain_l = [], [], []
        for sc in swap_cases:
            c_i, f_i, p_i, tok_a, tok_ap = sc["c"], sc["f"], sc["p"], sc["A"], sc["A_prime"]
            nf = f_i + 1
            x_orig = clips_144[c_i : c_i + 1, : nf * 64].clone()
            x_swap = x_orig.clone()
            xf_sw = x_swap.view(1, nf, 64)
            dist_mask = xf_sw[0, 2 : f_i - 24, p_i] == tok_a
            xf_sw[0, 2 : f_i - 24, p_i] = torch.where(
                dist_mask, torch.tensor(tok_ap, dtype=torch.long), xf_sw[0, 2 : f_i - 24, p_i]
            )
            pair_x = torch.cat([x_orig, x_swap], dim=0).to(device)
            pair_a = act_144[c_i : c_i + 1, :nf].repeat(2, 1, 1).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = m(
                    pair_x,
                    n_frames=nf,
                    grid_hw=(8, 8),
                    sink_window_frames=sw,
                    evict_gate_threshold=ev,
                    evict_protect_recent_frames=0,
                    action_cond=pair_a,
                )
            pred_pos = f_i * 64 + p_i - 1
            lp = F.log_softmax(lg[:, pred_pos, :].float(), dim=-1)
            lp_a0, lp_a1 = float(lp[0, tok_a].item()), float(lp[1, tok_a].item())
            lp_p0, lp_p1 = float(lp[0, tok_ap].item()), float(lp[1, tok_ap].item())
            d_swaps.append((lp_a0 - lp_a1) + (lp_p1 - lp_p0))
            dir_sens.append(1.0 if (lp_p1 - lp_a1) > (lp_p0 - lp_a0) else 0.0)
            r0 = int((lp[0] > lp_p0).sum().item()) + 1
            r1 = int((lp[1] > lp_p1).sum().item()) + 1
            r_gain_l.append(r0 - r1)
        return {
            "n_cases": len(swap_cases),
            "delta_swap_mean": round(float(np.mean(d_swaps)), 4),
            "directional_sensitivity": round(float(np.mean(dir_sens)), 4),
            "Aprime_rank_gain_median": round(float(np.median(r_gain_l)), 1),
        }

    @torch.no_grad()
    def _rollout_and_score(
        m: VideoWorldModel, gt_seq: torch.Tensor, act_seq: torch.Tensor, pf: int, gf: int,
        gt_rgb: torch.Tensor, gt_prev: torch.Tensor, rf_r2, rf_i3, gt_flow,
        sw=None, ev=None, base_seed: int = 8300, static_neg_ctrl: bool = False,
    ) -> Dict[str, Any]:
        N = gt_seq.shape[0]
        pr = gt_seq[:, : pf * 64].to(device=device, dtype=torch.long)
        ab = act_seq[:, : pf + gf].to(device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen_t, _, st = m.generate_frames_compacted(
                pr,
                prompt_frames=pf,
                gen_frames=gf,
                grid_hw=(8, 8),
                sink_window_frames=sw,
                evict_gate_threshold=ev,
                evict_protect_recent_frames=0,
                prefill_chunk_frames=32,
                temperature=0.85,
                top_p=0.90,
                episode_seeds=[base_seed + i for i in range(N)],
                return_stats=True,
                action_cond=ab,
            )
        gen_t = gen_t.cpu()
        last_pt = gt_seq[:, (pf - 1) * 64 : pf * 64]
        same_f = (gen_t == last_pt.unsqueeze(1).expand_as(gen_t)).float().mean(dim=(1, 2))
        pred_rgb = _decode(gen_t)
        sq = (pred_rgb - gt_rgb).pow(2)
        psnr_ep = (-10.0 * torch.log10(sq.mean(dim=(2, 3, 4)).clamp(min=1e-8))).mean(dim=1)
        out: Dict[str, Any] = {
            "psnr": round(float(psnr_ep.mean().item()), 3),
            "psnr_ep": [round(float(v), 4) for v in psnr_ep.tolist()],
            "mean_same_frac": round(float(same_f.mean().item()), 4),
            "exact_freeze_cnt": int((same_f >= 0.999).sum().item()),
            "near_freeze_cnt": int((same_f >= 0.95).sum().item()),
            "kv_retention_frac": round(float(st["mean_live_kv_tokens"]) / max(1.0, float(st["dense_tokens"])), 4),
        }
        if static_neg_ctrl:
            out["spurious_move_frac"] = round(float((1.0 - same_f).mean().item()), 4)
            out["rgb_l1_vs_static"] = round(float((pred_rgb - gt_rgb).abs().mean().item()), 5)
        else:
            ssim_ep = gaussian_ssim_11x11(pred_rgb, gt_rgb).mean(dim=1)
            lp_ep = _lpips(pred_rgb, gt_rgb).mean(dim=1)
            mot_m = ((gt_rgb - gt_prev).abs().mean(dim=2, keepdim=True) > 0.05).expand_as(gt_rgb)
            mse_mot = float(sq[mot_m].mean().clamp(min=1e-8).item()) if mot_m.any() else 1e-8
            r2_p, i3_p = _extract_k400(pred_rgb)
            out.update(
                {
                    "psnr_motion": round(float(-10.0 * math.log10(mse_mot)), 3),
                    "ssim11": round(float(ssim_ep.mean().item()), 4),
                    "lpips": round(float(lp_ep.mean().item()), 4),
                    "fvd_r2plus1d18": round(_frechet_distance(r2_p, rf_r2), 3),
                    "fvd_i3d": round(_frechet_distance(i3_p, rf_i3), 3),
                }
            )
            if gt_flow is not None:
                pred_flow = _compute_raft_flows(gt_prev, pred_rgb)
                out["raft_flow"] = compute_flow_trajectory_metrics(pred_flow, gt_flow)
        return out

    cf_id = clips_id24.view(64, 24, 64)
    ch_id = torch.zeros((64, 24, 64), dtype=torch.bool)
    ch_id[:, 1:, :] = cf_id[:, 1:, :] != cf_id[:, :-1, :]
    cf_fps = clips_fps.view(64, 72, 64)
    ch_fps = torch.zeros((64, 72, 64), dtype=torch.bool)
    ch_fps[:, 1:, :] = cf_fps[:, 1:, :] != cf_fps[:, :-1, :]
    ch_144 = torch.zeros((48, 144, 64), dtype=torch.bool)
    ch_144[:, 1:, :] = cf144[:, 1:, :] != cf144[:, :-1, :]
    cf_p = p64_tok.view(32, 92, 64)
    ch_p = torch.zeros((32, 92, 64), dtype=torch.bool)
    ch_p[:, 1:, :] = cf_p[:, 1:, :] != cf_p[:, :-1, :]

    res: Dict[str, Any] = {"seed": seed, "arms": {}}
    for arm in ("standard_mrope_2tier_w4", "jacobian_helical_2tier_w4"):
        m = _load(arm)
        arm_out: Dict[str, Any] = {}
        ce_id, _, _ = _ce_and_lp(m, clips_id24, act_id24, 24, 16)
        ce_id_z, _, _ = _ce_and_lp(m, clips_id24, act_id24_zero, 24, 16)
        ce_fps, _, _ = _ce_and_lp(m, clips_fps, act_fps, 72, 8)
        ce_144, _, lp_144_d = _ce_and_lp(m, clips_144, act_144, 144, 4, lp_slice=(120, 144))
        ce_p64, _, _ = _ce_and_lp(m, p64_tok, p64_act, 92, 4)

        ce_idf = torch.zeros((64, 24, 64))
        ce_idf.view(64, -1)[:, 1:] = ce_id
        ce_pf = torch.zeros((32, 92, 64))
        ce_pf.view(32, -1)[:, 1:] = ce_p64
        id_ch = _mask_nll(ce_id, ch_id)
        id_ch_z = _mask_nll(ce_id_z, ch_id)
        arm_out["tf_dense"] = {
            "id24_ov": round(float(ce_idf[:, 1:, :].mean().item()), 4),
            "id24_ch": id_ch,
            "delta_cmd_act_ch": round(id_ch_z - id_ch, 4),
            "fps3x_ov": round(float(ce_fps.mean().item()), 4),
            "fps3x_ch": _mask_nll(ce_fps, ch_fps),
            "f144_ov": round(float(ce_144.mean().item()), 4),
            "f144_ch": _mask_nll(ce_144, ch_144),
            "distant_only_reexp": _mask_nll(ce_144, dist_mid144),
            "pause64_f76_ch": round(float(ce_pf[:, 76, :][ch_p[:, 76, :]].mean().item()), 4),
            "pause64_dall": round(float(ce_pf[:, 76:88, :].mean().item()) - float(ce_idf[:32, 12:24, :].mean().item()), 4),
        }
        arm_out["swap128_dense"] = _eval_swap128(m)
        if arm == "standard_mrope_2tier_w4":
            ce_sw, ret_sw, lp_sw = _ce_and_lp(m, clips_144, act_144, 144, 4, sw=(2, 22), lp_slice=(120, 144))
            arm_out["tf_144f_sink2_w22"] = {
                "ret": round(ret_sw, 4),
                "distant_only_reexp": _mask_nll(ce_sw, dist_mid144),
                "kl": _kl(lp_144_d, lp_sw),
            }
            arm_out["swap128_sink2_w22"] = _eval_swap128(m, sw=(2, 22))
            variants = [("dense", None, None), ("sink2_w22", (2, 22), None)]
        else:
            for thr_s, thr_v in (("tau005", 0.05), ("tau0005", 0.005)):
                ce_ev, ret_ev, lp_ev = _ce_and_lp(m, clips_144, act_144, 144, 4, ev=thr_v, lp_slice=(120, 144))
                arm_out[f"tf_144f_evict_{thr_s}"] = {
                    "ov": round(float(ce_ev.mean().item()), 4),
                    "ret": round(ret_ev, 4),
                    "distant_only_reexp": _mask_nll(ce_ev, dist_mid144),
                    "kl": _kl(lp_144_d, lp_ev),
                }
                arm_out[f"swap128_evict_{thr_s}"] = _eval_swap128(m, ev=thr_v)
            variants = [("dense", None, None), ("evict_tau0005", None, 0.005), ("evict_tau005", None, 0.05)]

        for v_lbl, sw_v, ev_v in variants:
            arm_out[f"exact_pause64_{v_lbl}"] = _rollout_and_score(
                m, p64_tok, p64_act, 76, 16, gt_p64_rgb, gt_p64_prev, gt_p64_r2, gt_p64_i3, gt_p64_flow,
                sw=sw_v, ev=ev_v, base_seed=8300,
            )
            arm_out[f"jittered_pause64_{v_lbl}"] = _rollout_and_score(
                m, p64_jit_tok, p64_act, 76, 16, gt_p64_rgb, gt_jit_prev, gt_p64_r2, gt_p64_i3, gt_p64_flow,
                sw=sw_v, ev=ev_v, base_seed=12400,
            )
            arm_out[f"natural_pause_{v_lbl}"] = _rollout_and_score(
                m, nat_tok, nat_act, 48, 16, gt_nat_rgb, gt_nat_prev, gt_nat_r2, gt_nat_i3, gt_nat_flow,
                sw=sw_v, ev=ev_v, base_seed=12500,
            )
            arm_out[f"static_neg_ctrl_{v_lbl}"] = _rollout_and_score(
                m, stat_tok, stat_act, 76, 16, gt_stat_rgb, gt_p64_prev, None, None, None,
                sw=sw_v, ev=ev_v, base_seed=12600, static_neg_ctrl=True,
            )

        tf = arm_out["tf_dense"]
        p64 = arm_out["exact_pause64_dense"]
        print(
            f"  [14C s{seed} {arm:26s}] ID={tf['id24_ov']:.4f} Δcmd={tf['delta_cmd_act_ch']:+.4f} "
            f"FPS3x={tf['fps3x_ov']:.4f} Dist={tf['distant_only_reexp']:.4f} P64Δ={tf['pause64_dall']:+.4f} | "
            f"ExactP64 frz={p64['exact_freeze_cnt']}/32 FVD={p64['fvd_r2plus1d18']:.1f} cos={p64['raft_flow']['dir_cos']:+.3f}",
            flush=True,
        )
        res["arms"][arm] = arm_out
        del m
        gc.collect()
        torch.cuda.empty_cache()

    elapsed = time.time() - t0
    res["elapsed_s"] = round(elapsed, 1)
    res["est_cost_usd"] = round((elapsed / 3600.0) * H100_RATE_PER_HR, 3)
    seed_cache.write_text(json.dumps(res, indent=2))
    vol.commit()
    return res


@app.function(
    image=image,
    timeout=7200,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def orchestrate_stage14c(steps: int = 3000) -> Dict[str, Any]:
    """Train all 6 strictly command-conditioned checkpoints in parallel, then run 3-seed eval in parallel."""
    handles = []
    for arm in ("standard_mrope_2tier_w4", "jacobian_helical_2tier_w4"):
        for sd in (42, 101, 202):
            handles.append((arm, sd, train_cmd_action_arm.spawn(arm=arm, seed=sd, steps=steps)))
    train_res = {}
    for arm, sd, h in handles:
        r = h.get()
        train_res[f"{arm}_s{sd}"] = r
        print(f"[14C Orchestrator] Finished {arm} s{sd}: best={r['best_val']} cost=${r['est_cost_usd']:.3f}", flush=True)

    h42 = eval_stage14c_seed.spawn(seed=42, steps=steps)
    h101 = eval_stage14c_seed.spawn(seed=101, steps=steps)
    h202 = eval_stage14c_seed.spawn(seed=202, steps=steps)
    r42, r101, r202 = h42.get(), h101.get(), h202.get()

    tot_cost = sum(float(r.get("est_cost_usd", 0.0)) for r in train_res.values()) + sum(
        float(r.get("est_cost_usd", 0.0)) for r in (r42, r101, r202)
    )
    out = {
        "stage": "14C_command_conditioned_droid_3seed",
        "train_results": train_res,
        "seeds": {"42": r42, "101": r101, "202": r202},
        "total_est_cost_usd": round(tot_cost, 3),
    }
    out_vol = Path("/vol/stage14_results")
    out_vol.mkdir(parents=True, exist_ok=True)
    (out_vol / "stage14c_cmd_action.json").write_text(json.dumps(out, indent=2))
    vol.commit()
    return out


@app.local_entrypoint()
def main() -> None:
    out = orchestrate_stage14c.remote(steps=3000)
    out_p = Path("results/stage14c_cmd_action.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[Stage 14C] DONE! Total est cost = ${out['total_est_cost_usd']:.3f} (saved {out_p})", flush=True)
