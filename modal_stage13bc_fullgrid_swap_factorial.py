"""Stage 13B + 13C (Est $2.50 H100, Cap $4.70): Full-Grid Removed-Attention-Mass Audit,
Upgraded `n=128` Counterfactual Distant-History Swap + Compacted-Cache Parity,
Closed-Loop Jittered `PatchChangeEvict`, & Complete `2x2` Factorial (`wallclock_jacobian_2tier_w4`).

Pre-registered in `PREREG_STAGE13_PARITY_FULLGRID_FACTORIAL.md`:
  - Function 1 (`train_wallclock_jacobian_2tier_w4`, ~$0.85, ~11 min):
      Trains the missing 4th cell of `{Wall-Clock, Event-Clock} x {β=0, β=1}`:
      `wallclock_jacobian_2tier_w4` (`81.62M`, 2-tier `(W=4,W=2)`, wall-clock frame index `t = f`,
      zero helical decay `λ=0`, identical causal patch-matched EMA novelty detector driving
      `β*log(g + ε)` key bias with canonical 20% log-linear `ε: 50 -> 1e-4` annealing, 3,000 steps, s42).
  - Function 2 (`eval_stage13b_seed`, 3 parallel H100s across seeds `{42, 101, 202}`, ~$1.50 total):
      1. Full-grid (`query_patch_stride=1`, ALL 64 patches, `unique_rows=8, unique_cols=8`, `n=8` clips)
         motion-stratified (changed vs. static queries) removed attention-mass `alpha` audit (`p50/p90/p95/p99/max`)
         on BOTH `144f` (`626,688` samples/seed) AND `Pause64` (`811,008` samples/seed) at BOTH `τ=0.05` & `τ=0.005`.
      2. Upgraded Counterfactual Distant-History Swap (`n=128` paired interventions across 48 clips):
         reports `delta_swap_mean/median`, `directional_sensitivity`, `preference_reversal_rate`
         (`z_orig < 0 < z_swap`), `cond_preference_reversal_rate`, `top1_changed_rate`,
         `top1_became_Aprime_rate`, `Aprime_rank_orig/swap_median`, `Aprime_rank_gain_mean/median`,
         `Aprime_rank_improved_rate`, BOTH `τ=0.05` AND `τ=0.005` rows, PLUS compacted-cache parity check
         (`prefill_compacted_cache + decode_step_compacted` on exact interventions for `Jacobian` s42).
      3. 3-seed closed-loop Jittered `Pause64` rollout for `M-RoPE + PatchChangeEvict` (closing G12A-3 gap).
      4. Full Stage 12A + 13B evaluation suite for `wallclock_jacobian_2tier_w4` (s42): ID24, 3x FPS,
         144f dense & distant-only, Pause64 TF + exact/jittered/natural/static closed-loop rollouts,
         eviction KL (`τ=0.05`, `τ=0.005`), full-grid `alpha`, and `n=128` counterfactual swap.
  - Sleep-proof remote orchestrator (`orchestrate_stage13bc`) saves directly to `/vol/stage13_results/`.

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run --detach modal_stage13bc_fullgrid_swap_factorial.py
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

APP_NAME = "helical-mrope-stage13bc-fullgrid-factorial"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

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


@app.function(
    image=eval_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    single_use_containers=True,
    volumes={"/vol": vol},
)
def train_wallclock_jacobian_2tier_w4(seed: int = 42, steps: int = 3000) -> Dict[str, Any]:
    """Train missing 2x2 factorial arm `wallclock_jacobian_2tier_w4` (Wall-Clock T-RoPE + β=1 novelty bias)."""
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

    arm = "wallclock_jacobian_2tier_w4"
    data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_act_v2")
    ckpt_path = ckpt_dir / f"{arm}_82m_act_s{steps}_seed{seed}.pt"

    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        bv_ck = float(ck.get("best_val", float("nan")))
        if math.isfinite(bv_ck) and bv_ck < 100.0:
            print(f"[Stage 13C Train] Reusing verified cached {ckpt_path.name} (best={bv_ck:.4f})", flush=True)
            return {
                "arm": arm, "seed": seed, "reused": True,
                "n_params": ck.get("n_params", 0), "best_val": round(bv_ck, 4),
                "best_step": ck.get("best_step", steps), "train_s": ck.get("train_s", 0.0),
                "est_cost_usd": 0.0,
            }

    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    all_states = torch.load(data_dir / "states_f16.pt", map_location="cpu", weights_only=True)
    ns = index["norm_stats"]
    s_mean = torch.tensor(ns["state_mean"], dtype=torch.float32).view(1, 1, 8)
    s_std = torch.tensor(ns["state_std"], dtype=torch.float32).view(1, 1, 8)
    dq3_std = torch.tensor(ns["dq3_std"], dtype=torch.float32).view(1, 1, 8)

    eps_all = index["episodes"]
    train_eps = [e for e in eps_all if (not e["is_val"]) and e["length"] >= 72]
    val_160 = [e for e in eps_all if e["is_val"] and e["length"] >= 160]
    perm = np.random.default_rng(2026).permutation(len(val_160))
    eval_64 = [val_160[int(i)] for i in perm[:64]]

    clips_id24 = torch.stack([all_tokens[e["offset"] : e["offset"] + 23 * 3 + 1 : 3].reshape(-1) for e in eval_64], dim=0).to(torch.long)
    act_id24 = _build_act(torch.stack([all_states[e["offset"] : e["offset"] + 23 * 3 + 1 : 3] for e in eval_64], dim=0), s_mean, s_std, dq3_std)

    torch.manual_seed(seed)
    model = VideoWorldModel(
        arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
        d_head=64, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
        ruler_window_frames=2, action_dim=16,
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
        lr=lr_max, betas=(0.9, 0.95), fused=True,
    )
    mgqa.prewarm_flex_block_masks(24, 64, ((2, 0), (4, 0)), device)
    run_m = torch.compile(model)

    # Identical RNG seed & canonical 20% log-linear epsilon annealing (50.0 -> 1e-4) as Stage 8B-v2!
    rng_tr = np.random.default_rng(2000 + 37 * seed)
    tr_w = np.array([max(1, e["length"] - 70) for e in train_eps], dtype=np.float64)
    tr_w /= tr_w.sum()
    s_mean_g, s_std_g, dq3_std_g = s_mean.to(device), s_std.to(device), dq3_std.to(device)

    def _sample_batch(bs: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ch = rng_tr.choice(len(train_eps), size=bs, replace=True, p=tr_w)
        t_rows, s_rows = [], []
        for ci in ch:
            e = train_eps[int(ci)]
            max_st = max(0, e["length"] - 23 * 3 - 1)
            st_f = int(rng_tr.integers(0, max_st + 1)) if max_st > 0 else 0
            sl = slice(e["offset"] + st_f, e["offset"] + st_f + 24 * 3, 3)
            t_rows.append(all_tokens[sl].reshape(-1))
            s_rows.append(all_states[sl])
        xb = torch.stack(t_rows, dim=0).to(device=device, dtype=torch.long)
        ab = _build_act(torch.stack(s_rows, dim=0).to(device), s_mean_g, s_std_g, dq3_std_g)
        return xb, ab

    warmup_st = max(50, steps // 10)  # 300
    eps_ann_st = max(50, steps // 5)  # 600 (canonical 20% log-linear annealing 50.0 -> 1e-4)
    best_val, best_step, best_sd = 1e9, 0, None
    n_skipped_nan = 0
    t_tr0 = time.time()
    print(f"[Stage 13C Train] Training {arm} ({n_params/1e6:.2f}M, s{steps}, eps_ann={eps_ann_st}, seed={seed})...", flush=True)

    for step in range(1, steps + 1):
        if step <= warmup_st:
            lr = lr_max * (step / float(warmup_st))
        else:
            prog = (step - warmup_st) / max(1.0, float(steps - warmup_st))
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr
        frac = min(1.0, step / float(eps_ann_st))
        cur_eps = 50.0 * ((1e-4 / 50.0) ** frac)
        model.set_jacobian_eps(cur_eps)

        model.train()
        opt.zero_grad(set_to_none=True)
        for _ in range(4):  # BS=32, micro_bs=8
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
            if step >= eps_ann_st and v_ov < best_val:
                best_val, best_step = v_ov, step
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if step in (250, 500, 600) or step % 500 == 0 or step == steps:
                print(
                    f"  [13C {arm}] step {step:4d}/{steps} | eps={cur_eps:.5f} | val={v_ov:.4f} "
                    f"(best={best_val:.4f}@{best_step}) | nan={n_skipped_nan} | {time.time()-t_tr0:.1f}s",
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
            "n_skipped_nan": n_skipped_nan,
        },
        ckpt_path,
    )
    vol.commit()
    elapsed = time.time() - t0
    return {
        "arm": arm,
        "seed": seed,
        "n_params": n_params,
        "best_val": round(best_val, 4),
        "best_step": best_step,
        "train_s": round(train_s, 1),
        "n_skipped_nan": n_skipped_nan,
        "est_cost_usd": round((elapsed / 3600.0) * H100_RATE_PER_HR, 3),
    }


@app.function(
    image=eval_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    single_use_containers=True,
    volumes={"/vol": vol},
)
def eval_stage13bc_seed(seed: int, steps: int = 3000) -> Dict[str, Any]:
    """Run Stage 13B (full-grid α, n=128 upgraded swap + compacted parity, closed-loop jittered PCD)
    and (on s42) full Stage 13C evaluation of `wallclock_jacobian_2tier_w4`."""
    import sys

    import lpips
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from diffusers import VQModel
    from huggingface_hub import hf_hub_download
    from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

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
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    mgqa.USE_FLEX_ATTENTION = False
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()
    out_vol = Path("/vol/stage13_results")
    out_vol.mkdir(parents=True, exist_ok=True)
    seed_cache = out_vol / f"stage13bc_seed_{seed}.json"
    if seed_cache.exists():
        print(f"[Stage 13BC s{seed}] Reusing cached {seed_cache.name}", flush=True)
        return json.loads(seed_cache.read_text())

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
    perm = np.random.default_rng(2026).permutation(len(val_160))
    eps_64 = [val_160[int(i)] for i in perm[:64]]
    eps_48 = eps_64[:48]
    eps_32 = eps_64[:32]

    def _build_clips(ep_list: List[Dict[str, Any]], nf: int, stride: int) -> Tuple[torch.Tensor, torch.Tensor]:
        span = (nf - 1) * stride + 1
        toks = torch.stack([all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0).to(torch.long)
        sts = torch.stack([all_states[e["offset"] : e["offset"] + span : stride] for e in ep_list], dim=0)
        return toks, _build_act(sts, s_mean, s_std, dq3_std)

    # Load VQ-VAE + K400 evaluators
    vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()
    vq_emb_dim = int(vq.quantize.embedding.weight.shape[1])
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    r2p1d = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1)
    r2p1d.fc = nn.Identity()
    r2p1d = r2p1d.to(device).eval()
    i3d_p = hf_hub_download("flateon/FVD-I3D-torchscript", "i3d_torchscript.pt")
    i3d = torch.jit.load(i3d_p, map_location=device).eval()
    for mod in (vq, lpips_fn, r2p1d, i3d):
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
            ch = (flat[s : s + 128].to(device=device, dtype=torch.bfloat16) * 2.0 - 1.0)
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

    def _load(arm: str) -> VideoWorldModel:
        p = ckpt_dir / f"{arm}_82m_act_s{steps}_seed{seed}.pt"
        sd = torch.load(p, map_location="cpu", weights_only=False)["model"]
        dff = VideoWorldModel.infer_dff_from_state_dict(sd)
        m = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
            d_head=64, d_ff=dff, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
            ruler_window_frames=2, action_dim=16,
        )
        m.load_state_dict(sd)
        if arm.startswith("jacobian_") or arm == "wallclock_jacobian_2tier_w4":
            m.set_jacobian_eps(1e-4)
        return m.to(device=device, dtype=torch.bfloat16).eval()

    # =========================================================================
    # Build shared datasets (identical seeds to Stage 12A for apples-to-apples!)
    # =========================================================================
    clips_id24, act_id24 = _build_clips(eps_64, 24, 3)
    clips_144, act_144 = _build_clips(eps_48, 144, 1)
    old_mid144, _ = strict_mid_reexp_mask(clips_144, n_frames=144, patches_per_frame=64, min_gap=24, exclude_sink_frames=2)
    dist_mid144, _ = strict_distant_only_reexp_mask(clips_144, n_frames=144, patches_per_frame=64, min_gap=24, exclude_sink_frames=2)
    cf144 = clips_144.view(48, 144, 64)

    # Build n=128 Controlled Counterfactual Distant-History Swap Interventions (exact Stage 12 PREREG count!)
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
        if (prefix_p[:2] == tok_a).any() or (prefix_p[f_i - 24 : f_i] == tok_a).any():
            continue
        dist_occ = (prefix_p[2 : f_i - 24] == tok_a)
        if not dist_occ.any():
            continue
        tok_aprime: Optional[int] = None
        for off_c in range(1, 48):
            cand_tok = int(cf144[(c_i + off_c) % 48, 10, p_i].item())
            if cand_tok != tok_a and not (prefix_p == cand_tok).any():
                tok_aprime = cand_tok
                break
        if tok_aprime is None:
            continue
        used_cf.add((c_i, f_i))
        swap_cases.append({"c": c_i, "f": f_i, "p": p_i, "A": tok_a, "A_prime": tok_aprime, "n_dist_occ": int(dist_occ.sum().item())})
        if len(swap_cases) >= 128:
            break
    print(f"[13B s{seed}] Constructed {len(swap_cases)} strict counterfactual distant-history swap cases (unique (clip, frame)).", flush=True)

    # Exact Pause64, Jittered Pause64, Static Neg Ctrl, & Natural DROID Pauses (bit-identical to Stage 12A!)
    f5_40_tok, _ = _build_clips(eps_32, 40, 3)
    f5_40_sts = torch.stack([all_states[e["offset"] : e["offset"] + 39 * 3 + 1 : 3] for e in eps_32], dim=0)
    p64_tok = torch.cat([f5_40_tok[:, : 12 * 64], f5_40_tok[:, 11 * 64 : 12 * 64].repeat(1, 64), f5_40_tok[:, 12 * 64 : 28 * 64]], dim=1)
    p64_sts = torch.cat([f5_40_sts[:, :12, :], f5_40_sts[:, 11:12, :].repeat(1, 64, 1), f5_40_sts[:, 12:28, :]], dim=1)
    p64_act = _build_act(p64_sts, s_mean, s_std, dq3_std)
    gt_p64_rgb = _decode(p64_tok[:, 76 * 64 :].view(32, 16, 64))
    gt_p64_prev = _decode(p64_tok[:, 75 * 64 : 76 * 64].view(32, 1, 64))
    gt_p64_r2, gt_p64_i3 = _extract_k400(gt_p64_rgb)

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
    p64_jit_tok = torch.cat([f5_40_tok[:, : 12 * 64], jit_pause_tok.reshape(32, 64 * 64), f5_40_tok[:, 12 * 64 : 28 * 64]], dim=1)
    p64_jit_act = p64_act.clone()

    stat_tok = torch.cat([f5_40_tok[:, : 12 * 64], f5_40_tok[:, 11 * 64 : 12 * 64].repeat(1, 80)], dim=1)
    stat_sts = torch.cat([f5_40_sts[:, :12, :], f5_40_sts[:, 11:12, :].repeat(1, 80, 1)], dim=1)
    stat_act = _build_act(stat_sts, s_mean, s_std, dq3_std)
    gt_stat_rgb = _decode(stat_tok[:, 76 * 64 :].view(32, 16, 64))

    # Natural DROID pauses (needed on s42 for wallclock_jacobian_2tier_w4)
    nat_tok = nat_act = gt_nat_rgb = gt_nat_prev = gt_nat_r2 = gt_nat_i3 = None
    if seed == 42:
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
            [all_tokens[r[1]["offset"] + (r[2] - 48) * 3 : r[1]["offset"] + (r[2] + 16) * 3 : 3].reshape(-1) for r in nat_sel], dim=0
        ).to(torch.long)
        nat_sts = torch.stack(
            [all_states[r[1]["offset"] + (r[2] - 48) * 3 : r[1]["offset"] + (r[2] + 16) * 3 : 3] for r in nat_sel], dim=0
        )
        nat_act = _build_act(nat_sts, s_mean, s_std, dq3_std)
        gt_nat_rgb = _decode(nat_tok[:, 48 * 64 :].view(len(nat_sel), 16, 64))
        gt_nat_prev = _decode(nat_tok[:, 47 * 64 : 48 * 64].view(len(nat_sel), 1, 64))
        gt_nat_r2, gt_nat_i3 = _extract_k400(gt_nat_rgb)

    @torch.no_grad()
    def _ce_and_lp(
        m: VideoWorldModel, clips: torch.Tensor, act: torch.Tensor, nf: int, bs: int,
        sw=None, ev=None, ext_ev=None, lp_slice=None
    ) -> Tuple[torch.Tensor, float, Optional[torch.Tensor]]:
        m.eval()
        N, T = clips.shape
        out_ce = torch.empty((N, T - 1), dtype=torch.float32)
        lp_l, rets = [], []
        for s in range(0, N, bs):
            xb = clips[s : s + bs].to(device)
            ab = act[s : s + bs].to(device)
            em = ext_ev[s : s + bs].to(device) if ext_ev is not None else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, diags = m(
                    xb, n_frames=nf, grid_hw=(8, 8), return_diagnostics=True,
                    sink_window_frames=sw, evict_gate_threshold=ev, evict_protect_recent_frames=0,
                    action_cond=ab, external_evict_mask=em,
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

    def _patch_change_evict_mask(clips: torch.Tensor, nf: int) -> torch.Tensor:
        cf = clips.view(clips.shape[0], nf, 64)
        ev = torch.zeros_like(cf, dtype=torch.bool)
        ev[:, 1:, :] = (cf[:, 1:, :] == cf[:, :-1, :])
        return ev.view(clips.shape[0], nf * 64)

    # Upgraded n=128 Counterfactual Distant-History Swap Evaluator (deep preference/top-1/rank metrics!)
    @torch.no_grad()
    def _eval_counterfactual_swap_v2(
        m: VideoWorldModel, sw=None, ev=None, ext_mode: Optional[str] = None, cases: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        m.eval()
        use_cases = cases if cases is not None else swap_cases
        d_swaps, drops, gains, dir_sens = [], [], [], []
        pref_rev, orig_pref_a, cond_pref_rev = [], [], []
        top1_chg, top1_to_ap, top1_was_a = [], [], []
        r_orig_l, r_swap_l, r_gain_l, r_impr_l = [], [], [], []

        for sc in use_cases:
            c_i, f_i, p_i, tok_a, tok_ap = sc["c"], sc["f"], sc["p"], sc["A"], sc["A_prime"]
            nf = f_i + 1
            x_orig = clips_144[c_i : c_i + 1, : nf * 64].clone()
            x_swap = x_orig.clone()
            xf_sw = x_swap.view(1, nf, 64)
            dist_mask = (xf_sw[0, 2 : f_i - 24, p_i] == tok_a)
            xf_sw[0, 2 : f_i - 24, p_i] = torch.where(dist_mask, torch.tensor(tok_ap, dtype=torch.long), xf_sw[0, 2 : f_i - 24, p_i])
            ab = act_144[c_i : c_i + 1, :nf].to(device)
            pair_x = torch.cat([x_orig, x_swap], dim=0).to(device)
            pair_a = ab.repeat(2, 1, 1)
            ext_m = _patch_change_evict_mask(pair_x.cpu(), nf).to(device) if ext_mode == "pcd" else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = m(
                    pair_x, n_frames=nf, grid_hw=(8, 8), sink_window_frames=sw,
                    evict_gate_threshold=ev, evict_protect_recent_frames=0,
                    action_cond=pair_a, external_evict_mask=ext_m,
                )
            pred_pos = f_i * 64 + p_i - 1
            lp = F.log_softmax(lg[:, pred_pos, :].float(), dim=-1)  # (2, V)
            lp_a_orig = float(lp[0, tok_a].item())
            lp_a_swap = float(lp[1, tok_a].item())
            lp_ap_orig = float(lp[0, tok_ap].item())
            lp_ap_swap = float(lp[1, tok_ap].item())

            z_orig = lp_ap_orig - lp_a_orig
            z_swap = lp_ap_swap - lp_a_swap
            drop_a = lp_a_orig - lp_a_swap
            gain_ap = lp_ap_swap - lp_ap_orig

            d_swaps.append(drop_a + gain_ap)
            drops.append(drop_a)
            gains.append(gain_ap)
            dir_sens.append(1.0 if z_swap > z_orig else 0.0)
            is_orig_a = z_orig < 0.0
            is_rev = (z_orig < 0.0) and (z_swap > 0.0)
            orig_pref_a.append(1.0 if is_orig_a else 0.0)
            pref_rev.append(1.0 if is_rev else 0.0)
            if is_orig_a:
                cond_pref_rev.append(1.0 if is_rev else 0.0)

            t1_orig = int(lp[0].argmax().item())
            t1_swap = int(lp[1].argmax().item())
            top1_chg.append(1.0 if t1_swap != t1_orig else 0.0)
            top1_to_ap.append(1.0 if t1_swap == tok_ap else 0.0)
            top1_was_a.append(1.0 if t1_orig == tok_a else 0.0)

            # 1-indexed rank of A' in original vs swapped distribution
            rank_orig = int((lp[0] > lp_ap_orig).sum().item()) + 1
            rank_swap = int((lp[1] > lp_ap_swap).sum().item()) + 1
            r_orig_l.append(rank_orig)
            r_swap_l.append(rank_swap)
            r_gain_l.append(rank_orig - rank_swap)
            r_impr_l.append(1.0 if rank_swap < rank_orig else 0.0)

        return {
            "n_cases": len(use_cases),
            "delta_swap_mean": round(float(np.mean(d_swaps)), 4),
            "delta_swap_median": round(float(np.median(d_swaps)), 4),
            "logp_A_drop": round(float(np.mean(drops)), 4),
            "logp_Aprime_gain": round(float(np.mean(gains)), 4),
            "directional_sensitivity": round(float(np.mean(dir_sens)), 4),
            "orig_prefers_A_rate": round(float(np.mean(orig_pref_a)), 4),
            "preference_reversal_rate": round(float(np.mean(pref_rev)), 4),
            "cond_preference_reversal_rate": round(float(np.mean(cond_pref_rev)), 4) if cond_pref_rev else 0.0,
            "top1_was_A_rate": round(float(np.mean(top1_was_a)), 4),
            "top1_changed_rate": round(float(np.mean(top1_chg)), 4),
            "top1_became_Aprime_rate": round(float(np.mean(top1_to_ap)), 4),
            "Aprime_rank_orig_median": round(float(np.median(r_orig_l)), 1),
            "Aprime_rank_swap_median": round(float(np.median(r_swap_l)), 1),
            "Aprime_rank_gain_mean": round(float(np.mean(r_gain_l)), 1),
            "Aprime_rank_gain_median": round(float(np.median(r_gain_l)), 1),
            "Aprime_rank_improved_rate": round(float(np.mean(r_impr_l)), 4),
        }

    # Compacted-cache parity verification on exact counterfactual swaps (physically deleted KV buffers!)
    @torch.no_grad()
    def _eval_swap_compacted_cache_parity(
        m: VideoWorldModel, ev: float, cases: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Run the exact same swap cases through `prefill_compacted_cache` + `decode_step_compacted`
        (physically compacted KV cache, zero 4D mask at decode) and compare against masked teacher-forced."""
        m.eval()
        d_comp, d_tf, abs_diffs = [], [], []
        for sc in cases:
            c_i, f_i, p_i, tok_a, tok_ap = sc["c"], sc["f"], sc["p"], sc["A"], sc["A_prime"]
            nf = f_i + 1
            x_orig = clips_144[c_i : c_i + 1, : nf * 64].clone()
            x_swap = x_orig.clone()
            xf_sw = x_swap.view(1, nf, 64)
            dist_mask = (xf_sw[0, 2 : f_i - 24, p_i] == tok_a)
            xf_sw[0, 2 : f_i - 24, p_i] = torch.where(dist_mask, torch.tensor(tok_ap, dtype=torch.long), xf_sw[0, 2 : f_i - 24, p_i])
            pair_x = torch.cat([x_orig, x_swap], dim=0).to(device)
            pair_a = act_144[c_i : c_i + 1, : nf + 1].repeat(2, 1, 1).to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # 1) Teacher-forced masked eviction
                lg_tf, _ = m(
                    pair_x, n_frames=nf, grid_hw=(8, 8), evict_gate_threshold=ev,
                    evict_protect_recent_frames=0, action_cond=pair_a[:, :nf],
                )
                pred_pos = f_i * 64 + p_i - 1
                lp_tf = F.log_softmax(lg_tf[:, pred_pos, :].float(), dim=-1)

                # 2) Physically compacted KV cache: prefill [0..f_i-1], then decode tokens 0..p_i-1 of frame f_i!
                last_lg, cache = m.prefill_compacted_cache(
                    pair_x[:, : f_i * 64], prompt_frames=f_i, grid_hw=(8, 8),
                    evict_gate_threshold=ev, evict_protect_recent_frames=0,
                    prefill_chunk_frames=32, gen_frames_hint=2, action_cond=pair_a,
                )
                cur_lg = last_lg  # predicts (f_i, p=0)
                for pp in range(p_i):
                    cur_lg = m.decode_step_compacted(pair_x[:, f_i * 64 + pp], f=f_i, p=pp, cache=cache)
                lp_cp = F.log_softmax(cur_lg.float(), dim=-1)

            ds_tf = float((lp_tf[0, tok_a] - lp_tf[1, tok_a]) + (lp_tf[1, tok_ap] - lp_tf[0, tok_ap]))
            ds_cp = float((lp_cp[0, tok_a] - lp_cp[1, tok_a]) + (lp_cp[1, tok_ap] - lp_cp[0, tok_ap]))
            d_tf.append(ds_tf)
            d_comp.append(ds_cp)
            abs_diffs.append(abs(ds_tf - ds_cp))

        return {
            "n_cases": len(cases),
            "tf_delta_swap_mean": round(float(np.mean(d_tf)), 4),
            "compacted_delta_swap_mean": round(float(np.mean(d_comp)), 4),
            "mean_abs_delta_diff": round(float(np.mean(abs_diffs)), 5),
            "max_abs_delta_diff": round(float(np.max(abs_diffs)), 5),
        }

    @torch.no_grad()
    def _rollout_and_score(
        m: VideoWorldModel, gt_seq: torch.Tensor, act_seq: torch.Tensor, pf: int, gf: int,
        gt_rgb: torch.Tensor, gt_prev: torch.Tensor, rf_r2, rf_i3,
        sw=None, ev=None, patch_change_evict: bool = False,
        temp: float = 0.85, base_seed: int = 12300, chunk_bs: int = 32, static_neg_ctrl: bool = False,
    ) -> Dict[str, Any]:
        N = gt_seq.shape[0]
        outs = []
        tot_live, tot_dense = 0.0, 0.0
        for s in range(0, N, chunk_bs):
            e = min(N, s + chunk_bs)
            pr = gt_seq[s:e, : pf * 64].to(device=device, dtype=torch.long)
            ab = act_seq[s:e, : pf + gf].to(device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gtok, _, st = m.generate_frames_compacted(
                    pr, prompt_frames=pf, gen_frames=gf, grid_hw=(8, 8),
                    sink_window_frames=sw, evict_gate_threshold=ev, evict_protect_recent_frames=0,
                    prefill_chunk_frames=32, temperature=temp, top_p=0.90,
                    episode_seeds=[base_seed + i for i in range(s, e)], return_stats=True,
                    action_cond=ab, patch_change_evict=patch_change_evict,
                )
            outs.append(gtok.cpu())
            tot_live += float(st["mean_live_kv_tokens"]) * float(e - s)
            tot_dense += float(st["dense_tokens"]) * float(e - s)
        gen_t = torch.cat(outs, dim=0)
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
            "kv_retention_frac": round(tot_live / max(1.0, tot_dense), 4),
        }
        if static_neg_ctrl:
            out["spurious_move_frac"] = round(float((1.0 - same_f).mean().item()), 4)
            out["spurious_ep_lt90pct"] = int((same_f < 0.90).sum().item())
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
        return out

    arm_list = ["standard_mrope_2tier_w4", "fox_dekker_2tier_w4", "cope_frame_2tier_w4", "jacobian_helical_2tier_w4"]
    if seed == 42:
        arm_list.extend(["ema_fox_2tier_w4", "helical_2tier_w4", "wallclock_jacobian_2tier_w4"])

    res: Dict[str, Any] = {
        "seed": seed,
        "n_swap_cases": len(swap_cases),
        "alpha_audit_spec": {"n_clips": 8, "query_patch_stride": 1, "all_64_patches": True},
        "arms": {},
    }

    for arm in arm_list:
        print(f"\n[Stage 13BC s{seed}] === Evaluating {arm} ===", flush=True)
        m = _load(arm)
        arm_out: Dict[str, Any] = {}

        # (1) Upgraded n=128 Counterfactual Swap (all arms + evicted rows + compacted parity on s42!)
        arm_out["swap128_dense"] = _eval_counterfactual_swap_v2(m)
        if arm == "standard_mrope_2tier_w4":
            arm_out["swap128_sink2_w22"] = _eval_counterfactual_swap_v2(m, sw=(2, 22))
            arm_out["swap128_patch_change_evict"] = _eval_counterfactual_swap_v2(m, ext_mode="pcd")
            # Closed-loop Jittered Pause64 for PatchChangeEvict (closes G12A-3!)
            arm_out["jittered_pause64_patch_change_evict"] = _rollout_and_score(
                m, p64_jit_tok, p64_jit_act, 76, 16, gt_p64_rgb, gt_p64_prev, gt_p64_r2, gt_p64_i3,
                patch_change_evict=True, temp=0.85, base_seed=12400, chunk_bs=16,
            )
            print(
                f"  [13B s{seed} PatchChangeEvict Jittered P64] FVD_r2={arm_out['jittered_pause64_patch_change_evict']['fvd_r2plus1d18']:.1f}, "
                f"I3D={arm_out['jittered_pause64_patch_change_evict']['fvd_i3d']:.1f}, "
                f"PSNR={arm_out['jittered_pause64_patch_change_evict']['psnr']:.3f}, "
                f"KV={arm_out['jittered_pause64_patch_change_evict']['kv_retention_frac']*100:.1f}%",
                flush=True,
            )

        elif arm in ("jacobian_helical_2tier_w4", "helical_2tier_w4", "wallclock_jacobian_2tier_w4", "ema_fox_2tier_w4", "fox_dekker_2tier_w4"):
            if arm in ("jacobian_helical_2tier_w4", "helical_2tier_w4", "wallclock_jacobian_2tier_w4"):
                arm_out["swap128_evict_tau005"] = _eval_counterfactual_swap_v2(m, ev=0.05)
                arm_out["swap128_evict_tau0005"] = _eval_counterfactual_swap_v2(m, ev=0.005)
            if arm == "jacobian_helical_2tier_w4" and seed == 42:
                arm_out["swap_compacted_parity_tau005"] = _eval_swap_compacted_cache_parity(m, ev=0.05, cases=swap_cases[:32])
                arm_out["swap_compacted_parity_tau0005"] = _eval_swap_compacted_cache_parity(m, ev=0.005, cases=swap_cases[:32])
                print(
                    f"  [13B s42 Compacted Swap Parity] tau005={arm_out['swap_compacted_parity_tau005']} | "
                    f"tau0005={arm_out['swap_compacted_parity_tau0005']}",
                    flush=True,
                )

            # (2) FULL-GRID (ALL 64 PATCHES, n=8 clips, motion-stratified) Removed Attention-Mass `alpha` Audit!
            for thr_s, thr_v in (("tau005", 0.05), ("tau0005", 0.005)):
                if arm in ("fox_dekker_2tier_w4", "ema_fox_2tier_w4") and thr_s == "tau0005":
                    continue
                a144 = audit_removed_attention_mass(
                    m, clips_144[:8].to(device), n_frames=144, evict_gate_threshold=thr_v,
                    evict_protect_recent_frames=0, action_cond=act_144[:8].to(device),
                    query_frame_stride=8, query_patch_stride=1, query_chunk_size=128,
                )
                assert a144["spatial_coverage"]["unique_patches"] == 64
                assert a144["spatial_coverage"]["unique_cols"] == 8
                arm_out[f"alpha_fullgrid_144f_{thr_s}"] = a144

                ap64 = audit_removed_attention_mass(
                    m, p64_tok[:8].to(device), n_frames=92, evict_gate_threshold=thr_v,
                    evict_protect_recent_frames=0, action_cond=p64_act[:8].to(device),
                    query_frame_stride=4, query_patch_stride=1, query_chunk_size=128,
                )
                assert ap64["spatial_coverage"]["unique_patches"] == 64
                assert ap64["spatial_coverage"]["unique_cols"] == 8
                arm_out[f"alpha_fullgrid_p64_{thr_s}"] = ap64
                print(
                    f"  [13B s{seed} {arm:26s} {thr_s}] 144f full-grid p50={a144['alpha_p50']:.5f} p95={a144['alpha_p95']:.5f} "
                    f"p99={a144['alpha_p99']:.5f} max={a144['alpha_max']:.4f} (chg_p50={a144['changed_query_alpha']['alpha_p50']:.5f} "
                    f"sta_p50={a144['static_query_alpha']['alpha_p50']:.5f}) | "
                    f"P64 p50={ap64['alpha_p50']:.5f} p95={ap64['alpha_p95']:.5f}",
                    flush=True,
                )

        # (3) Stage 13C Complete 2x2 Factorial Evaluation for `wallclock_jacobian_2tier_w4` (s42)
        if arm == "wallclock_jacobian_2tier_w4":
            ce144_d, _, lp144_d = _ce_and_lp(m, clips_144, act_144, 144, 4, lp_slice=(120, 144))
            arm_out["tf_144f_dense"] = {
                "ov": round(float(ce144_d.mean().item()), 4),
                "old_mid_reexp": _mask_nll(ce144_d, old_mid144),
                "distant_only_reexp": _mask_nll(ce144_d, dist_mid144),
            }
            for thr_s, thr_v in (("tau005", 0.05), ("tau0005", 0.005)):
                ce_ev, ret_ev, lp_ev = _ce_and_lp(m, clips_144, act_144, 144, 4, ev=thr_v, lp_slice=(120, 144))
                arm_out[f"tf_144f_evict_{thr_s}"] = {
                    "ov": round(float(ce_ev.mean().item()), 4),
                    "ret": round(ret_ev, 4),
                    "old_mid_reexp": _mask_nll(ce_ev, old_mid144),
                    "distant_only_reexp": _mask_nll(ce_ev, dist_mid144),
                    "kl": _kl(lp144_d, lp_ev),
                }

            ce_id, _, _ = _ce_and_lp(m, clips_id24, act_id24, 24, 16)
            clips_fps, act_fps = _build_clips(eps_64, 72, 1)
            ce_fps, _, _ = _ce_and_lp(m, clips_fps, act_fps, 72, 8)
            ce_p64_tf, _, _ = _ce_and_lp(m, p64_tok, p64_act, 92, 4)
            cf_p = p64_tok.view(32, 92, 64)
            ce_pf = torch.zeros((32, 92, 64))
            ce_pf.view(32, -1)[:, 1:] = ce_p64_tf
            ch_p = torch.zeros((32, 92, 64), dtype=torch.bool)
            ch_p[:, 1:, :] = cf_p[:, 1:, :] != cf_p[:, :-1, :]
            ce_idf = torch.zeros((64, 24, 64))
            ce_idf.view(64, -1)[:, 1:] = ce_id
            id_post_ov = float(ce_idf[:32, 12:24, :].mean().item())
            p64_post_ov = float(ce_pf[:, 76:88, :].mean().item())
            arm_out["tf_2x2_full"] = {
                "id24_ov": round(float(ce_idf[:, 1:, :].mean().item()), 4),
                "fps3x_ov": round(float(ce_fps.mean().item()), 4),
                "pause64_f76_ch": round(float(ce_pf[:, 76, :][ch_p[:, 76, :]].mean().item()), 4),
                "pause64_dall": round(p64_post_ov - id_post_ov, 4),
            }

            for v_lbl, ev_v in (("dense", None), ("evict_tau005", 0.05), ("evict_tau0005", 0.005)):
                arm_out[f"exact_pause64_T085_{v_lbl}"] = _rollout_and_score(
                    m, p64_tok, p64_act, 76, 16, gt_p64_rgb, gt_p64_prev, gt_p64_r2, gt_p64_i3,
                    ev=ev_v, temp=0.85, base_seed=8300, chunk_bs=32,
                )
                arm_out[f"jittered_pause64_{v_lbl}"] = _rollout_and_score(
                    m, p64_jit_tok, p64_jit_act, 76, 16, gt_p64_rgb, gt_p64_prev, gt_p64_r2, gt_p64_i3,
                    ev=ev_v, temp=0.85, base_seed=12400, chunk_bs=32,
                )
                assert nat_tok is not None and nat_act is not None
                arm_out[f"natural_pause_{v_lbl}"] = _rollout_and_score(
                    m, nat_tok, nat_act, 48, 16, gt_nat_rgb, gt_nat_prev, gt_nat_r2, gt_nat_i3,
                    ev=ev_v, temp=0.85, base_seed=12500, chunk_bs=32,
                )
                arm_out[f"static_neg_ctrl_{v_lbl}"] = _rollout_and_score(
                    m, stat_tok, stat_act, 76, 16, gt_stat_rgb, gt_p64_prev, None, None,
                    ev=ev_v, temp=0.85, base_seed=12600, chunk_bs=32, static_neg_ctrl=True,
                )
            print(
                f"  [13C s42 wallclock_jacobian] TF={arm_out['tf_2x2_full']} | "
                f"144f_dist={arm_out['tf_144f_dense']['distant_only_reexp']:.4f} | "
                f"KL(.05)={arm_out['tf_144f_evict_tau005']['kl']:.6f} KL(.005)={arm_out['tf_144f_evict_tau0005']['kl']:.6f} | "
                f"ExactP64 frz(d/.05)={arm_out['exact_pause64_T085_dense']['exact_freeze_cnt']}/{arm_out['exact_pause64_T085_evict_tau005']['exact_freeze_cnt']} "
                f"FVD={arm_out['exact_pause64_T085_evict_tau005']['fvd_r2plus1d18']:.1f} | "
                f"NatP(.05) FVD={arm_out['natural_pause_evict_tau005']['fvd_r2plus1d18']:.1f}",
                flush=True,
            )

        res["arms"][arm] = arm_out
        sw_d = arm_out["swap128_dense"]
        print(
            f"  [13B s{seed} {arm:26s}] swap128 dense: Δ={sw_d['delta_swap_mean']:+.3f} "
            f"dir={sw_d['directional_sensitivity']*100:.1f}% rev={sw_d['preference_reversal_rate']*100:.1f}% "
            f"top1chg={sw_d['top1_changed_rate']*100:.1f}% rGain={sw_d['Aprime_rank_gain_median']:+.0f}",
            flush=True,
        )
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
    image=eval_image,
    timeout=7200,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def orchestrate_stage13bc(steps: int = 3000) -> Dict[str, Any]:
    """Sleep-proof remote orchestrator: trains 13C (s42) in parallel with 13B (s101 & s202), then runs s42."""
    h_tr = train_wallclock_jacobian_2tier_w4.spawn(seed=42, steps=steps)
    h_101 = eval_stage13bc_seed.spawn(seed=101, steps=steps)
    h_202 = eval_stage13bc_seed.spawn(seed=202, steps=steps)

    tr_res = h_tr.get()
    print(f"[Stage 13BC] wallclock_jacobian_2tier_w4 trained: {json.dumps(tr_res)}", flush=True)
    h_42 = eval_stage13bc_seed.spawn(seed=42, steps=steps)

    r42, r101, r202 = h_42.get(), h_101.get(), h_202.get()
    tot_cost = float(tr_res.get("est_cost_usd", 0.0)) + sum(float(r["est_cost_usd"]) for r in (r42, r101, r202))
    out = {
        "stage": "13BC_fullgrid_swap128_wallclock_factorial",
        "train_wallclock_jacobian_2tier_w4": tr_res,
        "seeds": {"42": r42, "101": r101, "202": r202},
        "total_est_cost_usd": round(tot_cost, 3),
    }
    out_vol = Path("/vol/stage13_results")
    out_vol.mkdir(parents=True, exist_ok=True)
    (out_vol / "stage13bc_fullgrid_swap_factorial.json").write_text(json.dumps(out, indent=2))
    vol.commit()
    return out


@app.local_entrypoint()
def main() -> None:
    out = orchestrate_stage13bc.remote(steps=3000)
    out_p = Path("results/stage13bc_fullgrid_swap_factorial.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[Stage 13BC] DONE! Total est cost = ${out['total_est_cost_usd']:.3f} (saved {out_p})", flush=True)
