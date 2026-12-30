"""Stage 17 (`PREREG_STAGE17_TMLR_FRESH_TEST.md`): Locked Single-Config Fresh Held-Out DROID Test
& Unified Trained-Checkpoint Quality–Systems Benchmark for TMLR Submission.

Parts:
  --part train_v21      (~$2.60 H100): Train 3 seeds `{42, 101, 202}` of strictly command-only
                        `event_evict_2ch_nope_2tier_w4` (81.91M, `actions_f16.pt` only, 3,000 steps)
                        into `/vol/droid_wm_82m_cmd_act_v1/`.
  --part eval_fresh     (~$3.00 H100): Evaluate all 3 seeds on `fresh_test_64` (`perm[64:128]`) and
                        `fresh_nat_32` (mined strictly from `perm[64:]`, zero overlap with train
                        or prior Val-64) across:
                          (1) Continuous 144f / 3x FPS + eviction KL at locked `tau = 0.005`
                          (2) Coherent 2x2 occluded-region swap (`RegionSwap64`) + `Swap128`
                          (3) Abrupt scene/camera cuts (`SceneChange32`)
                          (4) Fresh Natural Pauses (`FreshNatPause32`, open-loop RAFT + FVD)
                          (5) Fresh Exact/Jittered Pause64 + Static Zero-Command controls
                        Reports BOTH 3-seed mean+-SD AND per-episode paired bootstrap 95% CIs.
  --part bench_systems  (~$0.75 H100): Same-container live H100 `CUDAGraph` benchmark on the EXACT
                        trained `81.9M` command-only `seed=42` `v2.1` checkpoint at locked `tau=0.005`
                        (ZERO weight grafting!) vs. trained `81.9M` command-only `M-RoPE (2-tier)`:
                          - Batched `B in {1, 8, 16, 32}` at `pf=1024 -> gf=16` (`65.5k` tok)
                          - Explicit `B=1` crossover sweep `pf in {256, 512, 1024, 2048}` (`16k..131k`)
                          - Live 128-step top-1 exact parity check (`>= 99.0%`, `0` clamps).
  --part all            Runs `train_v21` -> `eval_fresh` -> `bench_systems` and writes
                        `results/stage17_tmlr_fresh_test.json`.

Usage:
  caffeinate -i env MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml \\
    ../state-gated-rope/.venv/bin/modal run modal_stage17_tmlr_fresh_test.py --part all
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

APP_NAME = "helical-mrope-stage17-tmlr-fresh-test"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30
LOCKED_TAU = 0.005
LOCKED_ARM = "event_evict_2ch_nope_2tier_w4"

FLASH_ATTN_WHL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/"
    "v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

train_eval_image = (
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

bench_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential")
    .pip_install(
        "torch==2.5.1+cu124",
        "numpy>=1.26,<2.1",
        "packaging",
        "ninja",
        "wheel",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(FLASH_ATTN_WHL)
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)


def _compute_cmd_norm_stats(all_actions: Any, train_eps: List[Dict[str, Any]]) -> Tuple[Any, Any, Any]:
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


def _build_cmd_act(u_drive_seq: Any, a_mean: Any, a_std: Any, du3_std: Any, zero_delta: bool = False) -> Any:
    import torch

    u = torch.nan_to_num(u_drive_seq.float(), nan=0.0, posinf=0.0, neginf=0.0)
    if zero_delta:
        du = torch.zeros_like(u)
    else:
        du = torch.cat([torch.zeros_like(u[:, :1, :]), u[:, 1:, :] - u[:, :-1, :]], dim=1)
    return torch.cat([((u - a_mean) / a_std).clamp(-10.0, 10.0), (du / du3_std).clamp(-10.0, 10.0)], dim=-1)


def _seq_to_u_drive(actions_seq: Any) -> Any:
    import torch

    return torch.cat([actions_seq[:, :1, :], actions_seq[:, :-1, :]], dim=1)


def _frechet_distance(feats_g: Any, feats_r: Any) -> float:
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
    image=train_eval_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    single_use_containers=True,
    volumes={"/vol": vol},
)
def train_cmd_v21_seed(seed: int, steps: int = 3000, force_retrain: bool = False) -> Dict[str, Any]:
    """Train 81.91M command-only `event_evict_2ch_nope_2tier_w4` (`v2.1`) for ONE seed (zero test leakage)."""
    import sys
    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.stage17_eval import build_fresh_disjoint_split
    from helical_mrope.video_wm import VideoWorldModel

    t0 = time.time()
    arm = LOCKED_ARM
    device = torch.device("cuda")
    torch._dynamo.reset()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    # PyTorch 2.5.1 fused FlexAttention GQA backward silently corrupts gradients; compiled CUTLASS SDPA
    # matches eager gradients bit-closely (gn 11.0557 vs 11.0580, 0 NaNs, 0 graph breaks).
    mgqa.USE_FLEX_ATTENTION = False
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()

    data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_cmd_act_v1")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{arm}_82m_cmdact_s{steps}_seed{seed}.pt"

    if (not force_retrain) and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        bv_ck = float(ck.get("best_val", float("nan")))
        if math.isfinite(bv_ck) and bv_ck < 2.2:
            print(f"[Stage 17 Train] Reusing healthy cached {ckpt_path.name} (best={bv_ck:.4f})", flush=True)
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
        print(
            f"[Stage 17 Train] Rejecting degraded cached {ckpt_path.name} (best={bv_ck:.4f} >= 2.2); retraining cleanly.",
            flush=True,
        )

    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    all_actions = torch.load(data_dir / "actions_f16.pt", map_location="cpu", weights_only=True)

    eps_all = index["episodes"]
    train_eps = [e for e in eps_all if (not e["is_val"]) and e["length"] >= 72]
    split = build_fresh_disjoint_split(eps_all)
    # Checkpoint selection uses ONLY prior_val64 (NEVER touches fresh_pool / fresh_test_64!)
    val_sel_64 = split["prior_val64"]
    a_mean, a_std, du3_std = _compute_cmd_norm_stats(all_actions, train_eps)

    clips_id24 = torch.stack(
        [all_tokens[e["offset"] : e["offset"] + 23 * 3 + 1 : 3].reshape(-1) for e in val_sel_64], dim=0
    ).to(torch.long)
    u_id24 = _seq_to_u_drive(
        torch.stack([all_actions[e["offset"] : e["offset"] + 23 * 3 + 1 : 3] for e in val_sel_64], dim=0)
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
    d_ff_actual = int(model.blocks[0].mlp.w_down.in_features)
    assert d_ff_actual % 16 == 0, f"Unaligned d_ff={d_ff_actual}"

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

    warmup_st = max(50, steps // 10)
    eps_ann_st = max(50, steps // 5)
    best_val, best_step, best_sd = 1e9, 0, None
    n_skipped_nan = 0
    t_tr0 = time.time()
    print(f"[Stage 17 Train] {arm} CMD-ONLY ({n_params/1e6:.2f}M, s{steps}, seed={seed})...", flush=True)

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
            if step >= eps_ann_st and v_ov < best_val:
                best_val, best_step = v_ov, step
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if step in (500, 1000, 2000, steps):
                print(
                    f"  [17 {arm} s{seed}] step {step:4d}/{steps} | eps={cur_eps:.5f} | val={v_ov:.4f} "
                    f"(best={best_val:.4f}@{best_step}) | nan={n_skipped_nan} | {time.time()-t_tr0:.1f}s",
                    flush=True,
                )
            if step == 1000 and (not math.isfinite(v_ov) or v_ov > 2.8 or n_skipped_nan > 20):
                raise RuntimeError(
                    f"[Stage 17 Fail-Fast] Unhealthy training at step 1000 for seed={seed}: "
                    f"val={v_ov:.4f}, n_skipped_nan={n_skipped_nan}"
                )

    train_s = time.time() - t_tr0
    if not (math.isfinite(best_val) and best_val < 2.2):
        raise RuntimeError(
            f"[Stage 17 Health Guard] Refusing to save degraded checkpoint for seed={seed}: best_val={best_val:.4f}"
        )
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
    image=train_eval_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    single_use_containers=True,
    volumes={"/vol": vol},
)
def eval_stage17_fresh_seed(seed: int, steps: int = 3000) -> Dict[str, Any]:
    """Evaluate locked v2.1 (tau=0.005) + matched command-only baselines on strictly FRESH held-out DROID episodes."""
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
    from helical_mrope.stage17_eval import (
        apply_coherent_region_swap,
        build_fresh_disjoint_split,
        build_scene_change_clips,
        mine_coherent_region_swaps,
        patch_change_evict_mask,
    )
    from helical_mrope.video_wm import (
        VideoWorldModel,
        audit_removed_attention_mass,
        gaussian_ssim_11x11,
        strict_distant_only_reexp_mask,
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

    out_vol = Path("/vol/stage17_results")
    out_vol.mkdir(parents=True, exist_ok=True)
    seed_cache = out_vol / f"stage17_fresh_seed_{seed}.json"
    if seed_cache.exists():
        print(f"[Stage 17 Eval s{seed}] Reusing cached {seed_cache.name}", flush=True)
        return json.loads(seed_cache.read_text())

    data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_cmd_act_v1")
    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    all_actions = torch.load(data_dir / "actions_f16.pt", map_location="cpu", weights_only=True)
    all_states = torch.load(data_dir / "states_f16.pt", map_location="cpu", weights_only=True)  # ONLY for natural-pause mining!

    eps_all = index["episodes"]
    train_eps = [e for e in eps_all if (not e["is_val"]) and e["length"] >= 72]
    a_mean, a_std, du3_std = _compute_cmd_norm_stats(all_actions, train_eps)

    split = build_fresh_disjoint_split(eps_all, n_prior_val=64, n_fresh_test=64, min_length=160, perm_seed=2026)
    fresh_pool = split["fresh_pool"]
    fresh_64 = split["fresh_test_64"]
    fresh_48 = fresh_64[:48]
    fresh_32 = fresh_64[:32]
    prior_val64_ids = set(split["manifest"]["prior_val64_ep_indices"])

    def _build_cmd_clips(ep_list: List[Dict[str, Any]], nf: int, stride: int, zero_delta: bool = False):
        span = (nf - 1) * stride + 1
        toks = torch.stack(
            [all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0
        ).to(torch.long)
        acts_raw = torch.stack([all_actions[e["offset"] : e["offset"] + span : stride] for e in ep_list], dim=0)
        return toks, _build_cmd_act(_seq_to_u_drive(acts_raw), a_mean, a_std, du3_std, zero_delta=zero_delta)

    # Load frozen perceptual/video/flow evaluators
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
        if arm in ("jacobian_helical_2tier_w4", LOCKED_ARM):
            m.set_jacobian_eps(1e-4)
        return m.to(device=device, dtype=torch.bfloat16).eval()

    # Build strictly fresh command-only splits
    clips_id24, act_id24 = _build_cmd_clips(fresh_64, 24, 3, zero_delta=False)
    _, act_id24_zero = _build_cmd_clips(fresh_64, 24, 3, zero_delta=True)
    clips_fps, act_fps = _build_cmd_clips(fresh_64, 72, 1)
    clips_144, act_144 = _build_cmd_clips(fresh_48, 144, 1)
    dist_mid144, _ = strict_distant_only_reexp_mask(
        clips_144, n_frames=144, patches_per_frame=64, min_gap=24, exclude_sink_frames=2
    )
    cf144 = clips_144.view(48, 144, 64)

    # Axis 2a: Coherent 2x2 occluded-region swaps (`RegionSwap64`)
    region_cases = mine_coherent_region_swaps(
        clips_144, n_cases=64, grid_hw=(8, 8), block_hw=(2, 2), min_active_patches=3, seed=17000
    )

    # Axis 2b: Standard single-patch `Swap128` on fresh episodes
    rng_sw = np.random.default_rng(17128)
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

    # Axis 3: Abrupt Scene / Camera Changes (`SceneChange32`: 48f A + 32f B + 16f A = 96f)
    sc_tok, sc_u, sc_pair_ids = build_scene_change_clips(fresh_64, all_tokens, all_actions, n_pairs=32, f_a1=48, f_b=32, f_a2=16, stride=1)
    sc_act = _build_cmd_act(sc_u, a_mean, a_std, du3_std)
    # Zero du_cmd cleanly at the two scene-cut frames (f=48, f=80)
    sc_act[:, 48, 8:] = 0.0
    sc_act[:, 80, 8:] = 0.0

    # Axis 4: Fresh Natural Pauses mined STRICTLY from `fresh_pool` (`perm[64:]`, zero overlap with `prior_val64`)
    nat_candidates = []
    for e in fresh_pool:
        assert int(e["episode_index"]) not in prior_val64_ids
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
    fresh_nat_ep_ids = [int(r[1]["episode_index"]) for r in nat_sel]
    assert set(fresh_nat_ep_ids).isdisjoint(prior_val64_ids), "FreshNat32 overlaps prior Val-64!"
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

    # Axis 5: Fresh Exact & Jittered Pause64 + Static Zero-Command controls (`fresh_32`)
    f5_40_tok, _ = _build_cmd_clips(fresh_32, 40, 3)
    f5_40_u = _seq_to_u_drive(torch.stack([all_actions[e["offset"] : e["offset"] + 39 * 3 + 1 : 3] for e in fresh_32], dim=0))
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
    g_jit = torch.Generator().manual_seed(17123)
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

    stat_tok = torch.cat([f5_40_tok[:, : 12 * 64], f5_40_tok[:, 11 * 64 : 12 * 64].repeat(1, 80)], dim=1)
    stat_u = torch.cat([f5_40_u[:, :12, :], f5_40_u[:, 11:12, :].repeat(1, 80, 1)], dim=1)
    stat_act = _build_cmd_act(stat_u, a_mean, a_std, du3_std)
    gt_stat_rgb = _decode(stat_tok[:, 76 * 64 :].view(32, 16, 64))

    @torch.no_grad()
    def _ce_and_lp(m: VideoWorldModel, clips: torch.Tensor, act: torch.Tensor, nf: int, bs: int, sw=None, ev=None, patch_chg=False, lp_slice=None):
        N, T = clips.shape
        out_ce = torch.empty((N, T - 1), dtype=torch.float32)
        lp_l, rets = [], []
        for s in range(0, N, bs):
            xb = clips[s : s + bs].to(device)
            ab = act[s : s + bs].to(device)
            ext_m = patch_change_evict_mask(xb, nf, 64) if patch_chg else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, diags = m(
                    xb,
                    n_frames=nf,
                    grid_hw=(8, 8),
                    return_diagnostics=True,
                    sink_window_frames=sw,
                    evict_gate_threshold=ev,
                    evict_protect_recent_frames=0,
                    external_evict_mask=ext_m,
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

    def _mask_nll(ce_2d: torch.Tensor, mask_3d: torch.Tensor) -> Tuple[float, List[float]]:
        N, F_len, P = mask_3d.shape
        ce_f = torch.zeros((N, F_len, P), dtype=torch.float32)
        ce_f.view(N, -1)[:, 1:] = ce_2d
        ep_vals = [
            round(float(ce_f[i][mask_3d[i]].mean().item()), 5) if bool(mask_3d[i].any().item()) else float("nan")
            for i in range(N)
        ]
        overall = round(float(ce_f[mask_3d].mean().item()), 4) if mask_3d.any() else 0.0
        return overall, ep_vals

    @torch.no_grad()
    def _eval_swap128(m: VideoWorldModel, sw=None, ev=None, patch_chg=False) -> Dict[str, Any]:
        d_swaps, dir_sens, pref_rev, top1_chg = [], [], [], []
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
            ext_m = patch_change_evict_mask(pair_x, nf, 64) if patch_chg else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = m(
                    pair_x, n_frames=nf, grid_hw=(8, 8), sink_window_frames=sw,
                    evict_gate_threshold=ev, evict_protect_recent_frames=0,
                    external_evict_mask=ext_m, action_cond=pair_a,
                )
            pred_pos = f_i * 64 + p_i - 1
            lp = F.log_softmax(lg[:, pred_pos, :].float(), dim=-1)
            lp_a0, lp_a1 = float(lp[0, tok_a].item()), float(lp[1, tok_a].item())
            lp_p0, lp_p1 = float(lp[0, tok_ap].item()), float(lp[1, tok_ap].item())
            d_swaps.append((lp_a0 - lp_a1) + (lp_p1 - lp_p0))
            dir_sens.append(1.0 if (lp_p1 - lp_a1) > (lp_p0 - lp_a0) else 0.0)
            pref_rev.append(1.0 if (lp_a0 > lp_p0 and lp_p1 > lp_a1) else 0.0)
            top1_chg.append(1.0 if int(lp[0].argmax().item()) != int(lp[1].argmax().item()) else 0.0)
        return {
            "n_cases": len(swap_cases),
            "delta_swap_mean": round(float(np.mean(d_swaps)), 4),
            "delta_swap_per_case": [round(float(v), 4) for v in d_swaps],
            "directional_sensitivity": round(float(np.mean(dir_sens)), 4),
            "preference_reversal_rate": round(float(np.mean(pref_rev)), 4),
            "top1_changed_rate": round(float(np.mean(top1_chg)), 4),
        }

    @torch.no_grad()
    def _eval_region_swap64(m: VideoWorldModel, sw=None, ev=None, patch_chg=False) -> Dict[str, Any]:
        d_reg, dir_sens, pref_rev, any_top1 = [], [], [], []
        for rc in region_cases:
            c_i, f_i = int(rc["c"]), int(rc["f"])
            nf = f_i + 1
            x_orig, x_swap = apply_coherent_region_swap(clips_144[c_i], rc, patches_per_frame=64)
            pair_x = torch.stack([x_orig, x_swap], dim=0).to(device)
            pair_a = act_144[c_i : c_i + 1, :nf].repeat(2, 1, 1).to(device)
            ext_m = patch_change_evict_mask(pair_x, nf, 64) if patch_chg else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = m(
                    pair_x, n_frames=nf, grid_hw=(8, 8), sink_window_frames=sw,
                    evict_gate_threshold=ev, evict_protect_recent_frames=0,
                    external_evict_mask=ext_m, action_cond=pair_a,
                )
            # Joint log-probability across all active patches in the coherent 2x2 block
            ja0 = ja1 = jp0 = jp1 = 0.0
            t1_changed = False
            for p_i, tok_a, tok_ap in zip(rc["patches"], rc["A_tokens"], rc["A_prime_tokens"]):
                pred_pos = f_i * 64 + int(p_i) - 1
                lp = F.log_softmax(lg[:, pred_pos, :].float(), dim=-1)
                ja0 += float(lp[0, tok_a].item())
                ja1 += float(lp[1, tok_a].item())
                jp0 += float(lp[0, tok_ap].item())
                jp1 += float(lp[1, tok_ap].item())
                if int(lp[0].argmax().item()) != int(lp[1].argmax().item()):
                    t1_changed = True
            d_reg.append(0.5 * ((ja0 - ja1) + (jp1 - jp0)))
            dir_sens.append(1.0 if (jp1 - ja1) > (jp0 - ja0) else 0.0)
            pref_rev.append(1.0 if (ja0 > jp0 and jp1 > ja1) else 0.0)
            any_top1.append(1.0 if t1_changed else 0.0)
        return {
            "n_cases": len(region_cases),
            "delta_region_mean": round(float(np.mean(d_reg)), 4) if d_reg else 0.0,
            "delta_region_per_case": [round(float(v), 4) for v in d_reg],
            "directional_sensitivity": round(float(np.mean(dir_sens)), 4) if dir_sens else 0.0,
            "preference_reversal_rate": round(float(np.mean(pref_rev)), 4) if pref_rev else 0.0,
            "any_patch_top1_changed_rate": round(float(np.mean(any_top1)), 4) if any_top1 else 0.0,
        }

    @torch.no_grad()
    def _rollout_and_score(
        m: VideoWorldModel, gt_seq: torch.Tensor, act_seq: torch.Tensor, pf: int, gf: int,
        gt_rgb: torch.Tensor, gt_prev: torch.Tensor, rf_r2, rf_i3, gt_flow,
        sw=None, ev=None, base_seed: int = 17300, static_neg_ctrl: bool = False,
    ) -> Dict[str, Any]:
        N = gt_seq.shape[0]
        pr = gt_seq[:, : pf * 64].to(device=device, dtype=torch.long)
        ab = act_seq[:, : pf + gf].to(device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen_t, _, st = m.generate_frames_compacted(
                pr, prompt_frames=pf, gen_frames=gf, grid_hw=(8, 8),
                sink_window_frames=sw, evict_gate_threshold=ev, evict_protect_recent_frames=0,
                prefill_chunk_frames=32, temperature=0.85, top_p=0.90,
                episode_seeds=[base_seed + i for i in range(N)], return_stats=True, action_cond=ab,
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
        else:
            ssim_ep = gaussian_ssim_11x11(pred_rgb, gt_rgb).mean(dim=1)
            lp_ep = _lpips(pred_rgb, gt_rgb).mean(dim=1)
            r2_p, i3_p = _extract_k400(pred_rgb)
            out.update(
                {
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
    sc_ret_mask = torch.zeros((32, 96, 64), dtype=torch.bool)
    sc_ret_mask[:, 80:, :] = True

    res: Dict[str, Any] = {
        "seed": seed,
        "locked_tau": LOCKED_TAU,
        "split_manifest": split["manifest"],
        "fresh_nat32_ep_indices": fresh_nat_ep_ids,
        "scene_change_pair_ep_indices": sc_pair_ids,
        "n_region_swap_cases": len(region_cases),
        "arms": {},
    }

    for arm in ("standard_mrope_2tier_w4", "jacobian_helical_2tier_w4", LOCKED_ARM):
        m = _load(arm)
        arm_out: Dict[str, Any] = {}
        ce_id, _, _ = _ce_and_lp(m, clips_id24, act_id24, 24, 16)
        ce_id_z, _, _ = _ce_and_lp(m, clips_id24, act_id24_zero, 24, 16)
        ce_fps, _, _ = _ce_and_lp(m, clips_fps, act_fps, 72, 8)
        ce_144, _, lp_144_d = _ce_and_lp(m, clips_144, act_144, 144, 4, lp_slice=(120, 144))
        ce_sc, _, lp_sc_d = _ce_and_lp(m, sc_tok, sc_act, 96, 4, lp_slice=(80, 96))

        id_ch, _ = _mask_nll(ce_id, ch_id)
        id_ch_z, _ = _mask_nll(ce_id_z, ch_id)
        dist_d, dist_ep_d = _mask_nll(ce_144, dist_mid144)
        sc_ret_d, sc_ret_ep_d = _mask_nll(ce_sc, sc_ret_mask)
        arm_out["tf_dense"] = {
            "id24_ov": round(float(ce_id.mean().item()), 4),
            "delta_cmd_act_ch": round(id_ch_z - id_ch, 4),
            "fps3x_ov": round(float(ce_fps.mean().item()), 4),
            "f144_ov": round(float(ce_144.mean().item()), 4),
            "f144_ov_ep": [round(float(ce_144[i].mean().item()), 5) for i in range(48)],
            "distant_only_reexp": dist_d,
            "distant_only_reexp_ep": dist_ep_d,
            "scene_change_return_nll": sc_ret_d,
            "scene_change_return_ep": sc_ret_ep_d,
        }
        arm_out["swap128_dense"] = _eval_swap128(m)
        arm_out["region_swap64_dense"] = _eval_region_swap64(m)

        if arm == "standard_mrope_2tier_w4":
            ce_sw, ret_sw, lp_sw = _ce_and_lp(m, clips_144, act_144, 144, 4, sw=(2, 22), lp_slice=(120, 144))
            ce_sc_sw, ret_sc_sw, lp_sc_sw = _ce_and_lp(m, sc_tok, sc_act, 96, 4, sw=(2, 22), lp_slice=(80, 96))
            d_sw, d_ep_sw = _mask_nll(ce_sw, dist_mid144)
            s_sw, s_ep_sw = _mask_nll(ce_sc_sw, sc_ret_mask)
            arm_out["tf_144f_sink2_w22"] = {
                "ov": round(float(ce_sw.mean().item()), 4),
                "ret": round(ret_sw, 4),
                "distant_only_reexp": d_sw,
                "distant_only_reexp_ep": d_ep_sw,
                "kl": _kl(lp_144_d, lp_sw),
                "scene_change_return_nll": s_sw,
                "scene_change_return_ep": s_ep_sw,
                "scene_change_kl": _kl(lp_sc_d, lp_sc_sw),
                "scene_change_ret": round(ret_sc_sw, 4),
            }
            arm_out["swap128_sink2_w22"] = _eval_swap128(m, sw=(2, 22))
            arm_out["region_swap64_sink2_w22"] = _eval_region_swap64(m, sw=(2, 22))

            # Matched heuristic baseline: PatchChangeEvict
            ce_pc, ret_pc, lp_pc = _ce_and_lp(m, clips_144, act_144, 144, 4, patch_chg=True, lp_slice=(120, 144))
            d_pc, d_ep_pc = _mask_nll(ce_pc, dist_mid144)
            arm_out["tf_144f_patch_change"] = {
                "ov": round(float(ce_pc.mean().item()), 4),
                "ret": round(ret_pc, 4),
                "distant_only_reexp": d_pc,
                "distant_only_reexp_ep": d_ep_pc,
                "kl": _kl(lp_144_d, lp_pc),
            }
            arm_out["region_swap64_patch_change"] = _eval_region_swap64(m, patch_chg=True)
            variants = [("dense", None, None), ("sink2_w22", (2, 22), None)]
        else:
            ce_ev, ret_ev, lp_ev = _ce_and_lp(m, clips_144, act_144, 144, 4, ev=LOCKED_TAU, lp_slice=(120, 144))
            ce_sc_ev, ret_sc_ev, lp_sc_ev = _ce_and_lp(m, sc_tok, sc_act, 96, 4, ev=LOCKED_TAU, lp_slice=(80, 96))
            d_ev, d_ep_ev = _mask_nll(ce_ev, dist_mid144)
            s_ev, s_ep_ev = _mask_nll(ce_sc_ev, sc_ret_mask)
            with torch.no_grad():
                alpha_stat = audit_removed_attention_mass(
                    m, clips_144[:8].to(device), n_frames=144, grid_hw=(8, 8),
                    evict_gate_threshold=LOCKED_TAU, evict_protect_recent_frames=0,
                    action_cond=act_144[:8].to(device),
                    query_frame_stride=8, query_patch_stride=1, query_chunk_size=128,
                )
            assert alpha_stat["spatial_coverage"]["unique_patches"] == 64
            arm_out["tf_144f_evict_tau0005"] = {
                "ov": round(float(ce_ev.mean().item()), 4),
                "ov_ep": [round(float(ce_ev[i].mean().item()), 5) for i in range(48)],
                "ret": round(ret_ev, 4),
                "distant_only_reexp": d_ev,
                "distant_only_reexp_ep": d_ep_ev,
                "kl": _kl(lp_144_d, lp_ev),
                "alpha_p50": round(float(alpha_stat["alpha_p50"]), 5),
                "alpha_p95": round(float(alpha_stat["alpha_p95"]), 5),
                "scene_change_return_nll": s_ev,
                "scene_change_return_ep": s_ep_ev,
                "scene_change_kl": _kl(lp_sc_d, lp_sc_ev),
                "scene_change_ret": round(ret_sc_ev, 4),
            }
            arm_out["swap128_evict_tau0005"] = _eval_swap128(m, ev=LOCKED_TAU)
            arm_out["region_swap64_evict_tau0005"] = _eval_region_swap64(m, ev=LOCKED_TAU)
            variants = [("dense", None, None), ("evict_tau0005", None, LOCKED_TAU)]

        for v_lbl, sw_v, ev_v in variants:
            arm_out[f"natural_pause_{v_lbl}"] = _rollout_and_score(
                m, nat_tok, nat_act, 48, 16, gt_nat_rgb, gt_nat_prev, gt_nat_r2, gt_nat_i3, gt_nat_flow,
                sw=sw_v, ev=ev_v, base_seed=17500,
            )
            arm_out[f"exact_pause64_{v_lbl}"] = _rollout_and_score(
                m, p64_tok, p64_act, 76, 16, gt_p64_rgb, gt_p64_prev, gt_p64_r2, gt_p64_i3, gt_p64_flow,
                sw=sw_v, ev=ev_v, base_seed=17300,
            )
            arm_out[f"jittered_pause64_{v_lbl}"] = _rollout_and_score(
                m, p64_jit_tok, p64_act, 76, 16, gt_p64_rgb, gt_jit_prev, gt_p64_r2, gt_p64_i3, gt_p64_flow,
                sw=sw_v, ev=ev_v, base_seed=17400,
            )
            arm_out[f"static_neg_ctrl_{v_lbl}"] = _rollout_and_score(
                m, stat_tok, stat_act, 76, 16, gt_stat_rgb, gt_p64_prev, None, None, None,
                sw=sw_v, ev=ev_v, base_seed=17600, static_neg_ctrl=True,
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


@app.function(image=bench_image, gpu="H100", timeout=2400, volumes={"/vol": vol})
def bench_trained_82m_systems_h100(seed: int = 42, steps: int = 3000) -> Dict[str, Any]:
    """Same-container live H100 `CUDAGraph` benchmark on the EXACT trained 81.9M command-only `v2.1`
    checkpoint at locked `tau = 0.005` (ZERO weight grafting!) vs. trained `M-RoPE (2-tier)`.

    Measures BOTH:
      (1) Batched `B in {1, 8, 16, 32}` at `pf = 1,024 -> gf = 16` (`65.5k` tokens)
      (2) Explicit `B = 1` crossover sweep `pf in {256, 512, 1024, 2048}` (`16.4k -> 131.1k` tokens, `gf = 8`)
      (3) 128-step exact top-1 parity against eager reference (`0` clamps).
    """
    import sys
    import numpy as np
    import torch
    import torch.nn.functional as F
    from flash_attn import flash_attn_with_kvcache

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.mrope_gqa import _apply_rotary_interleaved
    from helical_mrope.stage17_eval import build_fresh_disjoint_split
    from helical_mrope.video_wm import VideoWorldModel

    t0 = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    mgqa.USE_FLEX_ATTENTION = False
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()

    # Warm H100 boost clocks
    w_a = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
    for _ in range(20):
        w_a = torch.mm(w_a, w_a) * 1e-4
    torch.cuda.synchronize()
    del w_a
    torch.cuda.empty_cache()

    data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_cmd_act_v1")
    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    all_actions = torch.load(data_dir / "actions_f16.pt", map_location="cpu", weights_only=True)

    train_eps = [e for e in index["episodes"] if (not e["is_val"]) and e["length"] >= 72]
    a_mean, a_std, du3_std = _compute_cmd_norm_stats(all_actions, train_eps)
    split = build_fresh_disjoint_split(index["episodes"])
    eps_pool = split["fresh_test_64"]

    def _make_fresh_stream(B: int, pf: int, gf: int) -> Tuple[torch.Tensor, torch.Tensor]:
        need_f = pf + gf + 2
        t_rows, a_rows = [], []
        for bi in range(B):
            tk_parts, a_parts = [], []
            acc, cur_i = 0, bi * 3
            while acc < need_f:
                e = eps_pool[cur_i % len(eps_pool)]
                tk_parts.append(all_tokens[e["offset"] : e["offset"] + e["length"]])
                a_parts.append(all_actions[e["offset"] : e["offset"] + e["length"]])
                acc += int(e["length"])
                cur_i += 1
            t_rows.append(torch.cat(tk_parts, dim=0)[: pf + gf].reshape(-1))
            a_rows.append(torch.cat(a_parts, dim=0)[:need_f])
        pr = torch.stack(t_rows, dim=0)[:, : pf * 64].contiguous().to(device=device, dtype=torch.long)
        ab = _build_cmd_act(_seq_to_u_drive(torch.stack(a_rows, dim=0)), a_mean, a_std, du3_std).to(device=device)
        return pr, ab

    @torch.no_grad()
    def _autotune_ns(B: int, H_q: int, H_kv: int, seq_len: int, D: int) -> Tuple[int, float]:
        q = torch.randn((B, 1, H_q, D), device=device, dtype=torch.bfloat16)
        k = torch.randn((B, seq_len, H_kv, D), device=device, dtype=torch.bfloat16)
        v = torch.randn((B, seq_len, H_kv, D), device=device, dtype=torch.bfloat16)
        sl = torch.full((B,), seq_len, device=device, dtype=torch.int32)
        cands = [n for n in (1, 2, 4, 8, 16, 32, 64, 128) if n == 1 or seq_len >= n * 64]
        best_ns, best_ms = 1, 1e9
        for n in cands:
            for _ in range(5):
                _ = flash_attn_with_kvcache(q, k, v, cache_seqlens=sl, causal=False, num_splits=n)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(25):
                _ = flash_attn_with_kvcache(q, k, v, cache_seqlens=sl, causal=False, num_splits=n)
            e1.record()
            torch.cuda.synchronize()
            ms = float(e0.elapsed_time(e1)) / 25.0
            if ms < best_ms:
                best_ms, best_ns = ms, n
        kv_bytes = 2.0 * B * seq_len * H_kv * D * 2.0
        tb_s = (kv_bytes / (best_ms * 1e-3)) / 1e12
        del q, k, v, sl
        torch.cuda.empty_cache()
        return best_ns, round(tb_s, 2)

    def _rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).to(x.dtype)

    def _load_82m(arm: str) -> VideoWorldModel:
        p = ckpt_dir / f"{arm}_82m_cmdact_s{steps}_seed{seed}.pt"
        sd = torch.load(p, map_location="cpu", weights_only=False)["model"]
        dff = VideoWorldModel.infer_dff_from_state_dict(sd)
        m = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
            d_head=64, d_ff=dff, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
            ruler_window_frames=2, action_dim=16,
        )
        m.load_state_dict(sd)
        if arm == LOCKED_ARM:
            m.set_jacobian_eps(1e-4)
        return m.to(device=device, dtype=torch.bfloat16).eval()

    # ---- Trained 81.9M M-RoPE (2-tier) ----
    m_mrope = _load_82m("standard_mrope_2tier_w4")

    @torch.no_grad()
    def _bench_mrope_82m(B: int, pf: int, gf: int) -> Dict[str, Any]:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        pr, ab = _make_fresh_stream(B, pf, gf)
        P, n_L, D_m, H_q, H_kv, D_h = 64, m_mrope.n_layers, 768, 12, 4, 64
        G_b = H_q // H_kv  # 3

        e_pf0, e_pf1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e_pf0.record()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            last_lg, cache = m_mrope.prefill_compacted_cache(
                pr, prompt_frames=pf, grid_hw=(8, 8), evict_gate_threshold=None,
                evict_protect_recent_frames=0, prefill_chunk_frames=32, gen_frames_hint=gf, action_cond=ab,
            )
        e_pf1.record()
        torch.cuda.synchronize()
        prefill_ms = float(e_pf0.elapsed_time(e_pf1))

        act_emb_full = cache["act_emb_full"]
        r0_prev = int(cache["layers"][0]["rulers"][0]["n_prev_frames"])
        r1_prev = int(cache["layers"][0]["rulers"][1]["n_prev_frames"])
        r0_ks, r0_vs, r1_ks, r1_vs, m_ks, m_vs = [], [], [], [], [], []
        for st in cache["layers"]:
            r0_ks.append(st["rulers"][0]["k"].transpose(1, 2).contiguous())
            r0_vs.append(st["rulers"][0]["v"].transpose(1, 2).contiguous())
            r1_ks.append(st["rulers"][1]["k"].transpose(1, 2).contiguous())
            r1_vs.append(st["rulers"][1]["v"].transpose(1, 2).contiguous())
            m_ks.append(st["mem_k"].transpose(1, 2).contiguous())
            m_vs.append(st["mem_v"].transpose(1, 2).contiguous())
        del cache
        gc.collect()
        torch.cuda.empty_cache()

        eff_ns, eff_bw = _autotune_ns(B, 2 * G_b, 2, pf * P, D_h)
        s_tok = torch.zeros((B,), device=device, dtype=torch.long)
        s_act = torch.zeros((B, 1, D_m), device=device, dtype=torch.bfloat16)
        s_tf = torch.zeros((1,), device=device, dtype=torch.float32)
        s_hp = torch.zeros((1,), device=device, dtype=torch.float32)
        s_wp = torch.zeros((1,), device=device, dtype=torch.float32)
        s_w_mem = torch.zeros((1,), device=device, dtype=torch.long)
        s_w_r0 = torch.zeros((1,), device=device, dtype=torch.long)
        s_w_r1 = torch.zeros((1,), device=device, dtype=torch.long)
        s_len_m_vec = torch.zeros((B,), device=device, dtype=torch.int32)
        s_len_r0_vec = torch.zeros((B,), device=device, dtype=torch.int32)
        s_len_r1_vec = torch.zeros((B,), device=device, dtype=torch.int32)

        attn0 = m_mrope.blocks[0].attn
        inv_ft, inv_fh, inv_fw = attn0.inv_freq_t, attn0.inv_freq_h, attn0.inv_freq_w
        m_inv_perm = attn0.mrope_inv_perm
        q_dim_b, kv_dim_b = attn0.q_dim, attn0.kv_dim
        w_n1 = [b.norm1.weight for b in m_mrope.blocks]
        w_qkv = [b.attn.qkv.weight for b in m_mrope.blocks]
        w_qn = [b.attn.q_norm.weight for b in m_mrope.blocks]
        w_kn = [b.attn.k_norm.weight for b in m_mrope.blocks]
        w_o = [b.attn.o_proj.weight for b in m_mrope.blocks]
        w_n2 = [b.norm2.weight for b in m_mrope.blocks]
        w_gu = [b.mlp.w_gate_up.weight for b in m_mrope.blocks]
        w_d = [b.mlp.w_down.weight for b in m_mrope.blocks]

        @torch.compile(fullgraph=True)
        def _pre(xt, wn1, wqkv, wqn, wkn):
            h_in = _rmsnorm(xt, wn1)
            q_f, k_f, v_f = torch.split(F.linear(h_in, wqkv), [q_dim_b, kv_dim_b, kv_dim_b], dim=-1)
            q = _rmsnorm(q_f.reshape(B, 1, H_q, D_h).transpose(1, 2), wqn)
            k = _rmsnorm(k_f.reshape(B, 1, H_kv, D_h).transpose(1, 2), wkn)
            v = v_f.reshape(B, 1, H_kv, D_h)
            ang = torch.cat(
                [s_tf.unsqueeze(-1) * inv_ft.unsqueeze(0), s_hp.unsqueeze(-1) * inv_fh.unsqueeze(0), s_wp.unsqueeze(-1) * inv_fw.unsqueeze(0)],
                dim=-1,
            ).index_select(-1, m_inv_perm).view(1, 1, 1, D_h // 2)
            cos, sin = torch.cos(ang), torch.sin(ang)
            q = _apply_rotary_interleaved(q, cos, sin).transpose(1, 2)
            k = _apply_rotary_interleaved(k, cos, sin).transpose(1, 2)
            return (
                q[:, :, : 2 * G_b, :].contiguous(), q[:, :, 2 * G_b : 3 * G_b, :].contiguous(), q[:, :, 3 * G_b : 4 * G_b, :].contiguous(),
                k[:, :, :2, :].contiguous(), v[:, :, :2, :].contiguous(),
                k[:, :, 2:3, :].contiguous(), v[:, :, 2:3, :].contiguous(),
                k[:, :, 3:4, :].contiguous(), v[:, :, 3:4, :].contiguous(),
            )

        @torch.compile(fullgraph=True)
        def _post(xt, om, or0, or1, wo, wn2, wgu, wd):
            ao = torch.cat([om, or0, or1], dim=2).reshape(B, 1, D_m)
            xt = xt + F.linear(ao, wo)
            gate, up = F.linear(_rmsnorm(xt, wn2), wgu).chunk(2, dim=-1)
            return xt + F.linear(F.silu(gate) * up, wd)

        @torch.compile(fullgraph=True)
        def _emb():
            return m_mrope.tok_emb(s_tok).unsqueeze(1) + s_act

        @torch.compile(fullgraph=True)
        def _head(xt):
            return m_mrope.lm_head(m_mrope.final_norm(xt))[:, 0, :]

        def step_fn():
            xt = _emb()
            for li in range(n_L):
                qm, qr0, qr1, km, vm, kr0, vr0, kr1, vr1 = _pre(xt, w_n1[li], w_qkv[li], w_qn[li], w_kn[li])
                m_ks[li].index_copy_(1, s_w_mem, km)
                m_vs[li].index_copy_(1, s_w_mem, vm)
                r0_ks[li].index_copy_(1, s_w_r0, kr0)
                r0_vs[li].index_copy_(1, s_w_r0, vr0)
                r1_ks[li].index_copy_(1, s_w_r1, kr1)
                r1_vs[li].index_copy_(1, s_w_r1, vr1)
                om = flash_attn_with_kvcache(qm, m_ks[li], m_vs[li], cache_seqlens=s_len_m_vec, causal=False, num_splits=eff_ns)
                or0 = flash_attn_with_kvcache(qr0, r0_ks[li], r0_vs[li], cache_seqlens=s_len_r0_vec, causal=False, num_splits=1)
                or1 = flash_attn_with_kvcache(qr1, r1_ks[li], r1_vs[li], cache_seqlens=s_len_r1_vec, causal=False, num_splits=1)
                xt = _post(xt, om, or0, or1, w_o[li], w_n2[li], w_gu[li], w_d[li])
            return _head(xt)

        s_w_mem.fill_(pf * P)
        s_len_m_vec.fill_(pf * P + 1)
        s_w_r0.fill_(r0_prev * P)
        s_w_r1.fill_(r1_prev * P)
        s_len_r0_vec.fill_(r0_prev * P + 1)
        s_len_r1_vec.fill_(r1_prev * P + 1)
        s_tf.fill_(float(pf))

        st_s = torch.cuda.Stream()
        st_s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st_s):
            for _ in range(3):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = step_fn()
        torch.cuda.current_stream().wait_stream(st_s)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_logits = step_fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

        r_grid = torch.arange(8, device=device, dtype=torch.float32).repeat_interleave(8)
        c_grid = torch.arange(8, device=device, dtype=torch.float32).repeat(8)
        gen_rng = torch.Generator(device=device).manual_seed(42)
        next_tok = torch.multinomial(torch.softmax(last_lg.float() / 0.85, dim=-1), num_samples=1, generator=gen_rng).squeeze(-1)

        frame_ms_list = []
        for f_step in range(gf):
            f = pf + f_step
            ef0, ef1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ef0.record()
            s_tf.fill_(float(f))
            for p in range(P):
                pos = f * P + p
                pred_f = min(f + (1 if p == P - 1 else 0), act_emb_full.shape[1] - 1)
                s_tok.copy_(next_tok)
                s_act.copy_(act_emb_full[:, pred_f : pred_f + 1, :])
                s_hp.copy_(r_grid[p : p + 1])
                s_wp.copy_(c_grid[p : p + 1])
                s_w_mem.fill_(pos)
                s_len_m_vec.fill_(pos + 1)
                s_w_r0.fill_(r0_prev * P + p)
                s_w_r1.fill_(r1_prev * P + p)
                s_len_r0_vec.fill_(r0_prev * P + p + 1)
                s_len_r1_vec.fill_(r1_prev * P + p + 1)
                cg.replay()
                next_tok = torch.multinomial(torch.softmax(s_logits.float() / 0.85, dim=-1), num_samples=1, generator=gen_rng).squeeze(-1)
            for r_ks, r_vs, r_prev_v, r_wf in ((r0_ks, r0_vs, r0_prev, 4), (r1_ks, r1_vs, r1_prev, 2)):
                kp_r = min(r_prev_v + 1, r_wf - 1)
                if kp_r > 0:
                    tot = (r_prev_v + 1) * P
                    for li in range(n_L):
                        r_ks[li][:, : kp_r * P] = r_ks[li][:, tot - kp_r * P : tot].clone()
                        r_vs[li][:, : kp_r * P] = r_vs[li][:, tot - kp_r * P : tot].clone()
            r0_prev = min(r0_prev + 1, 3)
            r1_prev = min(r1_prev + 1, 1)
            ef1.record()
            torch.cuda.synchronize()
            frame_ms_list.append(float(ef0.elapsed_time(ef1)))

        pk_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        del cg, m_ks, m_vs, r0_ks, r0_vs, r1_ks, r1_vs
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "arm": "standard_mrope_2tier_w4",
            "trained_ckpt": f"standard_mrope_2tier_w4_82m_cmdact_s{steps}_seed{seed}.pt",
            "B": B, "pf": pf, "gf": gf,
            "num_splits": eff_ns, "kernel_bw_tbs": eff_bw,
            "prefill_ms": round(prefill_ms, 1),
            "decode_ms_mean": round(float(np.mean(frame_ms_list)), 2),
            "decode_ms_median": round(float(np.median(frame_ms_list)), 2),
            "decode_peak_mib": round(pk_mib, 1),
            "decode_peak_gib": round(pk_mib / 1024.0, 2),
        }

    mrope_batch = [_bench_mrope_82m(b, 1024, 16) for b in (1, 8, 16, 32)]
    mrope_b1 = [_bench_mrope_82m(1, pf_i, 8) for pf_i in (256, 512, 1024, 2048)]
    del m_mrope
    gc.collect()
    torch.cuda.empty_cache()

    # ---- Trained 81.9M Command-Only v2.1 at LOCKED tau = 0.005 (ZERO grafting!) ----
    m_v21 = _load_82m(LOCKED_ARM)

    # 128-step parity check on trained v2.1 at tau=0.005
    pr_par, ab_par = _make_fresh_stream(1, 32, 2)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        g_comp, lg_comp, _ = m_v21.generate_frames_compacted(
            pr_par, prompt_frames=32, gen_frames=2, grid_hw=(8, 8),
            evict_gate_threshold=LOCKED_TAU, evict_protect_recent_frames=0,
            temperature=0.0, top_p=1.0, episode_seeds=[17], return_logits=True, return_stats=True, action_cond=ab_par,
        )
        full_par = torch.cat([pr_par, g_comp.reshape(1, -1)], dim=1)
        lg_ref, _ = m_v21(
            full_par, n_frames=34, grid_hw=(8, 8), evict_gate_threshold=LOCKED_TAU,
            evict_protect_recent_frames=0, action_cond=ab_par[:, :34],
        )
    ref_slice = lg_ref[:, 32 * 64 - 1 : 34 * 64 - 1].float()
    comp_slice = lg_comp.reshape(1, 128, -1).float()
    parity_top1 = float((ref_slice.argmax(dim=-1) == comp_slice.argmax(dim=-1)).float().mean().item())
    parity_mad = float((ref_slice - comp_slice).abs().mean().item())

    @torch.no_grad()
    def _bench_v21_82m(B: int, pf: int, gf: int) -> Dict[str, Any]:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        pr, ab = _make_fresh_stream(B, pf, gf)
        P, n_L, D_m, H_q, H_kv, D_h = 64, m_v21.n_layers, 768, 12, 4, 64
        G_h = H_q // H_kv  # 3
        sent_idx = int(m_v21.blocks[0].attn.dekker_sentinel_idx)
        assert sent_idx == -2

        e_pf0, e_pf1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e_pf0.record()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            last_lg, cache = m_v21.prefill_compacted_cache(
                pr, prompt_frames=pf, grid_hw=(8, 8), evict_gate_threshold=LOCKED_TAU,
                evict_protect_recent_frames=0, prefill_chunk_frames=32, gen_frames_hint=gf, action_cond=ab,
            )
        e_pf1.record()
        torch.cuda.synchronize()
        prefill_ms = float(e_pf0.elapsed_time(e_pf1))

        act_emb_full = cache["act_emb_full"]
        r0_prev = int(cache["layers"][0]["rulers"][0]["n_prev_frames"])
        r1_prev = int(cache["layers"][0]["rulers"][1]["n_prev_frames"])
        r0_ks, r0_vs, r1_ks, r1_vs = [], [], [], []
        l_archs_all = torch.zeros((n_L, 2, B), device=device, dtype=torch.long)
        headroom = (gf + 1) * P
        m_ks_g, m_vs_g, m_base_g, m_caps_g, lm_list = [], [], [], [], []
        for li, st in enumerate(cache["layers"]):
            r0_ks.append(st["rulers"][0]["k"].transpose(1, 2).contiguous())
            r0_vs.append(st["rulers"][0]["v"].transpose(1, 2).contiguous())
            r1_ks.append(st["rulers"][1]["k"].transpose(1, 2).contiguous())
            r1_vs.append(st["rulers"][1]["v"].transpose(1, 2).contiguous())
            rk, rv, rb, rc = [], [], [], []
            for hk, mg in enumerate(st["mem_groups"]):
                lm = int(mg["L_max"])
                lm_list.append(lm)
                cap = int(((lm + headroom + 63) // 64) * 64) + 1
                kp = torch.zeros((B, cap, 1, D_h), device=device, dtype=torch.bfloat16)
                kp[:, :, :, sent_idx] = -2048.0
                vp = torch.zeros((B, cap, 1, D_h), device=device, dtype=torch.bfloat16)
                if lm > 0:
                    kp[:, :lm, 0, :] = mg["k"][:, 0, :lm, :]
                    vp[:, :lm, 0, :] = mg["v"][:, 0, :lm, :]
                l_archs_all[li, hk] = mg["L_arch_t"]
                rk.append(kp)
                rv.append(vp)
                rb.append(lm)
                rc.append(cap)
            m_ks_g.append(rk)
            m_vs_g.append(rv)
            m_base_g.append(rb)
            m_caps_g.append(rc)
        mean_lm = max(64, int(round(float(np.mean(lm_list)))))
        eff_ns, eff_bw = _autotune_ns(B, G_h, 1, mean_lm, D_h)

        emas_all = torch.stack([st["ema"] for st in cache["layers"]], dim=0)
        clks_all = torch.stack([st["clock"] for st in cache["layers"]], dim=0)
        taus_all = torch.stack([st["tau"] for st in cache["layers"]], dim=0)
        kaps_all = torch.stack([st["kappa"] for st in cache["layers"]], dim=0)
        flrs_all = torch.stack([st["floors"] for st in cache["layers"]], dim=0)
        jacbs_all = torch.stack([st["jac_betas"] for st in cache["layers"]], dim=0)
        g_sums_all = torch.zeros_like(clks_all)
        keep_all = torch.zeros((n_L, B, 2, P), device=device, dtype=torch.bool)
        del cache
        gc.collect()
        torch.cuda.empty_cache()

        s_tok = torch.zeros((B,), device=device, dtype=torch.long)
        s_act = torch.zeros((B, 1, D_m), device=device, dtype=torch.bfloat16)
        s_hp = torch.zeros((1,), device=device, dtype=torch.float32)
        s_wp = torch.zeros((1,), device=device, dtype=torch.float32)
        s_pidx = torch.zeros((1,), device=device, dtype=torch.long)
        s_w_mem_g = torch.zeros((n_L, 2, 1), device=device, dtype=torch.long)
        s_w_r0 = torch.zeros((1,), device=device, dtype=torch.long)
        s_w_r1 = torch.zeros((1,), device=device, dtype=torch.long)
        s_len_m_g = torch.zeros((n_L, 2, B), device=device, dtype=torch.int32)
        s_len_r0_vec = torch.zeros((B,), device=device, dtype=torch.int32)
        s_len_r1_vec = torch.zeros((B,), device=device, dtype=torch.int32)

        attn0 = m_v21.blocks[0].attn
        inv_freq_c = attn0.inv_freq_content
        t_pidx, h_pidx, w_pidx = attn0.t_pair_idx, attn0.h_pair_idx, attn0.w_pair_idx
        m_inv_perm = attn0.mrope_inv_perm
        q_scale, z_scale, s_bf16 = float(attn0.q_scale), float(attn0.z_scale), float(attn0.s_bf16)
        d_qk_c, d_qk_rot = int(attn0.d_qk_content), int(attn0.d_qk_rot)
        q_dim_h, k_dim_h, v_dim_h, u_dim_h = attn0.q_dim, attn0.k_dim, attn0.v_dim, attn0.u_dim

        w_n1 = [b.norm1.weight for b in m_v21.blocks]
        w_qkvu = [b.attn.qkvu.weight for b in m_v21.blocks]
        w_qn = [b.attn.q_norm.weight for b in m_v21.blocks]
        w_kn = [b.attn.k_norm.weight for b in m_v21.blocks]
        gam_l = [b.attn.get_gammas().detach().view(1, H_kv, 1) for b in m_v21.blocks]
        jeps_l = [b.attn.jacobian_eps_buf for b in m_v21.blocks]
        w_o = [b.attn.o_proj.weight for b in m_v21.blocks]
        w_n2 = [b.norm2.weight for b in m_v21.blocks]
        w_gu = [b.mlp.w_gate_up.weight for b in m_v21.blocks]
        w_d = [b.mlp.w_down.weight for b in m_v21.blocks]

        @torch.compile(fullgraph=True)
        def _pre(xt, wn1, wqkvu, wqn, wkn, gam, jeps, ema_li, clk_li, tau_li, kap_li, flr_li, jacb_li, gsum_li, keep_li):
            h_in = _rmsnorm(xt, wn1)
            q_f, k_f, v_f, u_tok = torch.split(F.linear(h_in, wqkvu), [q_dim_h, k_dim_h, v_dim_h, u_dim_h], dim=-1)
            q_raw = _rmsnorm(q_f.reshape(B, 1, H_q, d_qk_c).transpose(1, 2), wqn)
            k_raw = _rmsnorm(k_f.reshape(B, 1, H_kv, d_qk_c).transpose(1, 2), wkn)
            v_in = v_f.reshape(B, 1, H_kv, D_h).transpose(1, 2)

            u_p = F.normalize(u_tok.reshape(B, H_kv, 32).float(), p=2.0, dim=-1, eps=1e-8)
            s_prev = ema_li.index_select(2, s_pidx).squeeze(2)
            nu_p = (1.0 - (u_p * s_prev).sum(dim=-1) / torch.sqrt(s_prev.pow(2).sum(dim=-1) + 1e-6)).clamp(min=0.0, max=2.0)
            ema_li.index_copy_(2, s_pidx, (gam * s_prev + (1.0 - gam) * u_p).unsqueeze(2))

            rel_p = F.relu(nu_p - tau_li)
            gsum_li.add_(rel_p)
            g_p = flr_li + (1.0 - flr_li) * torch.tanh(kap_li * rel_p)
            jb = jacb_li * torch.log(g_p.unsqueeze(-1).clamp(min=0.0) + jeps)
            keep_li.index_copy_(2, s_pidx, (g_p[:, :2] > LOCKED_TAU).unsqueeze(2))

            ct = clk_li.unsqueeze(-1)
            ang_t = ct.unsqueeze(-1) * inv_freq_c.index_select(0, t_pidx).view(1, 1, 1, -1)
            ang_h = s_hp.view(1, 1, 1, 1) * inv_freq_c.index_select(0, h_pidx).view(1, 1, 1, -1)
            ang_w = s_wp.view(1, 1, 1, 1) * inv_freq_c.index_select(0, w_pidx).view(1, 1, 1, -1)
            cos_kv = torch.cat(
                [torch.cos(ang_t), torch.cos(ang_h).expand(B, H_kv, 1, -1), torch.cos(ang_w).expand(B, H_kv, 1, -1)], dim=-1
            ).index_select(-1, m_inv_perm)
            sin_kv = torch.cat(
                [torch.sin(ang_t), torch.sin(ang_h).expand(B, H_kv, 1, -1), torch.sin(ang_w).expand(B, H_kv, 1, -1)], dim=-1
            ).index_select(-1, m_inv_perm)

            q_r = _apply_rotary_interleaved(
                q_raw[..., :d_qk_rot].view(B, H_kv, G_h, 1, d_qk_rot), cos_kv.unsqueeze(2), sin_kv.unsqueeze(2)
            ).reshape(B, H_q, 1, d_qk_rot)
            q_rot = torch.cat([q_r, q_raw[..., d_qk_rot:]], dim=-1) * q_scale
            k_rot = torch.cat([_apply_rotary_interleaved(k_raw[..., :d_qk_rot], cos_kv, sin_kv), k_raw[..., d_qk_rot:]], dim=-1)

            bk_full = jb.float() * z_scale
            bk_hi = bk_full.to(torch.bfloat16)
            bk_lo = (bk_full - bk_hi.float()).to(torch.bfloat16)
            s_c = torch.full_like(bk_hi, s_bf16)
            k_dek = torch.stack([bk_hi, bk_lo], dim=-1)
            q_dek = torch.stack([s_c, s_c], dim=-1).unsqueeze(2).expand(B, H_kv, G_h, 1, 2).reshape(B, H_q, 1, 2)
            qf_t = torch.cat([q_rot, q_dek], dim=-1).transpose(1, 2)
            kf_t = torch.cat([k_rot, k_dek], dim=-1).transpose(1, 2)
            vf_t = v_in.transpose(1, 2)
            return (
                qf_t[:, :, :G_h, :].contiguous(), qf_t[:, :, G_h : 2 * G_h, :].contiguous(),
                qf_t[:, :, 2 * G_h : 3 * G_h, :].contiguous(), qf_t[:, :, 3 * G_h : 4 * G_h, :].contiguous(),
                kf_t[:, :, 0:1, :].contiguous(), vf_t[:, :, 0:1, :].contiguous(),
                kf_t[:, :, 1:2, :].contiguous(), vf_t[:, :, 1:2, :].contiguous(),
                kf_t[:, :, 2:3, :].contiguous(), vf_t[:, :, 2:3, :].contiguous(),
                kf_t[:, :, 3:4, :].contiguous(), vf_t[:, :, 3:4, :].contiguous(),
            )

        @torch.compile(fullgraph=True)
        def _post(xt, om0, om1, or0, or1, wo, wn2, wgu, wd):
            ao = torch.cat([om0, om1, or0, or1], dim=2).reshape(B, 1, D_m)
            xt = xt + F.linear(ao, wo)
            gate, up = F.linear(_rmsnorm(xt, wn2), wgu).chunk(2, dim=-1)
            return xt + F.linear(F.silu(gate) * up, wd)

        @torch.compile(fullgraph=True)
        def _emb():
            return m_v21.tok_emb(s_tok).unsqueeze(1) + s_act

        @torch.compile(fullgraph=True)
        def _head(xt):
            return m_v21.lm_head(m_v21.final_norm(xt))[:, 0, :]

        def step_fn():
            xt = _emb()
            for li in range(n_L):
                qm0, qm1, qr0, qr1, km0, vm0, km1, vm1, kr0, vr0, kr1, vr1 = _pre(
                    xt, w_n1[li], w_qkvu[li], w_qn[li], w_kn[li], gam_l[li], jeps_l[li],
                    emas_all[li], clks_all[li], taus_all[li], kaps_all[li], flrs_all[li],
                    jacbs_all[li], g_sums_all[li], keep_all[li],
                )
                m_ks_g[li][0].index_copy_(1, s_w_mem_g[li, 0], km0)
                m_vs_g[li][0].index_copy_(1, s_w_mem_g[li, 0], vm0)
                m_ks_g[li][1].index_copy_(1, s_w_mem_g[li, 1], km1)
                m_vs_g[li][1].index_copy_(1, s_w_mem_g[li, 1], vm1)
                r0_ks[li].index_copy_(1, s_w_r0, kr0)
                r0_vs[li].index_copy_(1, s_w_r0, vr0)
                r1_ks[li].index_copy_(1, s_w_r1, kr1)
                r1_vs[li].index_copy_(1, s_w_r1, vr1)
                om0 = flash_attn_with_kvcache(qm0, m_ks_g[li][0], m_vs_g[li][0], cache_seqlens=s_len_m_g[li, 0], causal=False, num_splits=eff_ns)
                om1 = flash_attn_with_kvcache(qm1, m_ks_g[li][1], m_vs_g[li][1], cache_seqlens=s_len_m_g[li, 1], causal=False, num_splits=eff_ns)
                or0 = flash_attn_with_kvcache(qr0, r0_ks[li], r0_vs[li], cache_seqlens=s_len_r0_vec, causal=False, num_splits=1)
                or1 = flash_attn_with_kvcache(qr1, r1_ks[li], r1_vs[li], cache_seqlens=s_len_r1_vec, causal=False, num_splits=1)
                xt = _post(xt, om0, om1, or0, or1, w_o[li], w_n2[li], w_gu[li], w_d[li])
            return _head(xt)

        emas_save, g_sums_save, keep_save = emas_all.clone(), g_sums_all.clone(), keep_all.clone()
        for li in range(n_L):
            for hk in range(2):
                s_w_mem_g[li, hk, 0] = m_caps_g[li][hk] - 1
                s_len_m_g[li, hk].fill_(m_base_g[li][hk] + 1)
        s_w_r0.fill_(r0_prev * P)
        s_w_r1.fill_(r1_prev * P)
        s_len_r0_vec.fill_(r0_prev * P + 1)
        s_len_r1_vec.fill_(r1_prev * P + 1)

        st_s = torch.cuda.Stream()
        st_s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st_s):
            for _ in range(3):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = step_fn()
        torch.cuda.current_stream().wait_stream(st_s)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_logits = step_fn()
        torch.cuda.synchronize()
        emas_all.copy_(emas_save)
        g_sums_all.copy_(g_sums_save)
        keep_all.copy_(keep_save)
        del emas_save, g_sums_save, keep_save
        for li in range(n_L):
            for hk in range(2):
                c_h = m_caps_g[li][hk]
                m_ks_g[li][hk][:, c_h - 1, :, :] = 0
                m_ks_g[li][hk][:, c_h - 1, :, sent_idx] = -2048.0
                m_vs_g[li][hk][:, c_h - 1, :, :] = 0
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

        r_grid = torch.arange(8, device=device, dtype=torch.float32).repeat_interleave(8)
        c_grid = torch.arange(8, device=device, dtype=torch.float32).repeat(8)
        gen_rng = torch.Generator(device=device).manual_seed(42)
        next_tok = torch.multinomial(torch.softmax(last_lg.float() / 0.85, dim=-1), num_samples=1, generator=gen_rng).squeeze(-1)

        frame_ms_list, compact_ms_list = [], []
        ovf_gpu = torch.zeros((), device=device, dtype=torch.long)
        overflow_clamps = 0

        for f_step in range(gf):
            f = pf + f_step
            ef0, ef1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ef0.record()
            g_sums_all.zero_()
            w_mem_base_g_t = torch.tensor(m_base_g, device=device, dtype=torch.long).unsqueeze(2)
            len_m_base_g_i32 = torch.tensor(m_base_g, device=device, dtype=torch.int32).unsqueeze(2)
            for p in range(P):
                pred_f = min(f + (1 if p == P - 1 else 0), act_emb_full.shape[1] - 1)
                s_tok.copy_(next_tok)
                s_act.copy_(act_emb_full[:, pred_f : pred_f + 1, :])
                s_hp.copy_(r_grid[p : p + 1])
                s_wp.copy_(c_grid[p : p + 1])
                s_pidx.fill_(p)
                s_w_mem_g.copy_(w_mem_base_g_t + p)
                s_len_m_g.copy_(len_m_base_g_i32.expand(n_L, 2, B) + (p + 1))
                s_w_r0.fill_(r0_prev * P + p)
                s_w_r1.fill_(r1_prev * P + p)
                s_len_r0_vec.fill_(r0_prev * P + p + 1)
                s_len_r1_vec.fill_(r1_prev * P + p + 1)
                cg.replay()
                next_tok = torch.multinomial(torch.softmax(s_logits.float() / 0.85, dim=-1), num_samples=1, generator=gen_rng).squeeze(-1)

            ec0, ec1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ec0.record()
            for r_ks, r_vs, r_prev_v, r_wf in ((r0_ks, r0_vs, r0_prev, 4), (r1_ks, r1_vs, r1_prev, 2)):
                kp_r = min(r_prev_v + 1, r_wf - 1)
                if kp_r > 0:
                    tot = (r_prev_v + 1) * P
                    for li in range(n_L):
                        r_ks[li][:, : kp_r * P] = r_ks[li][:, tot - kp_r * P : tot].clone()
                        r_vs[li][:, : kp_r * P] = r_vs[li][:, tot - kp_r * P : tot].clone()
            r0_prev = min(r0_prev + 1, 3)
            r1_prev = min(r1_prev + 1, 1)

            g_frame = flrs_all + (1.0 - flrs_all) * torch.tanh(kaps_all * (g_sums_all / float(P)))
            clks_all.add_(g_frame)
            for li in range(n_L):
                for hk in range(2):
                    src_off = m_base_g[li][hk]
                    cap_li = m_caps_g[li][hk]
                    mk = m_ks_g[li][hk].squeeze(2)
                    mv = m_vs_g[li][hk].squeeze(2)
                    km = keep_all[li, :, hk, :]
                    k_src = mk[:, src_off : src_off + P, :].clone()
                    v_src = mv[:, src_off : src_off + P, :].clone()
                    mk[:, src_off : src_off + P, :] = 0
                    mk[:, src_off : src_off + P, sent_idx] = -2048.0
                    mv[:, src_off : src_off + P, :] = 0
                    pos_in_f = km.to(torch.long).cumsum(dim=1) - 1
                    nk_b = km.to(torch.long).sum(dim=1)
                    la = l_archs_all[li, hk]
                    dst_idx = la.unsqueeze(1) + pos_in_f
                    safe_dst = torch.where(km & (dst_idx < cap_li - 1), dst_idx, torch.full_like(dst_idx, cap_li - 1))
                    idx_exp = safe_dst.unsqueeze(-1).expand(-1, -1, D_h)
                    mk.scatter_(1, idx_exp, k_src)
                    mv.scatter_(1, idx_exp, v_src)
                    mk[:, cap_li - 1, :] = 0
                    mk[:, cap_li - 1, sent_idx] = -2048.0
                    mv[:, cap_li - 1, :] = 0
                    new_la = la + nk_b
                    ovf_gpu.add_((new_la > cap_li - P - 1).any().long())
                    la.copy_(new_la.clamp(max=cap_li - P - 1))
            max_la_g = l_archs_all.amax(dim=2).tolist()
            for li in range(n_L):
                for hk in range(2):
                    val = int(max_la_g[li][hk])
                    if val + P > m_caps_g[li][hk] - 1:
                        overflow_clamps += 1
                        val = m_caps_g[li][hk] - P - 1
                    m_base_g[li][hk] = val
            ec1.record()
            ef1.record()
            torch.cuda.synchronize()
            frame_ms_list.append(float(ef0.elapsed_time(ef1)))
            compact_ms_list.append(float(ec0.elapsed_time(ec1)))

        overflow_clamps += int(ovf_gpu.item())
        pk_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        mean_arch_live = float(l_archs_all.float().mean().item())
        live_kv_pct = 100.0 * (mean_arch_live * 2.0 + float(4 * P)) / (4.0 * float((pf + gf) * P))
        del cg, m_ks_g, m_vs_g, r0_ks, r0_vs, r1_ks, r1_vs
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "arm": LOCKED_ARM,
            "trained_ckpt": f"{LOCKED_ARM}_82m_cmdact_s{steps}_seed{seed}.pt",
            "weight_grafted": False,
            "ev_thr": LOCKED_TAU,
            "B": B, "pf": pf, "gf": gf,
            "num_splits": eff_ns, "kernel_bw_tbs": eff_bw,
            "prefill_ms": round(prefill_ms, 1),
            "decode_ms_mean": round(float(np.mean(frame_ms_list)), 2),
            "decode_ms_median": round(float(np.median(frame_ms_list)), 2),
            "compact_ms_mean": round(float(np.mean(compact_ms_list)), 2),
            "decode_peak_mib": round(pk_mib, 1),
            "decode_peak_gib": round(pk_mib / 1024.0, 2),
            "live_kv_pct": round(live_kv_pct, 2),
            "overflow_clamps": overflow_clamps,
        }

    v21_batch = [_bench_v21_82m(b, 1024, 16) for b in (1, 8, 16, 32)]
    v21_b1 = [_bench_v21_82m(1, pf_i, 8) for pf_i in (256, 512, 1024, 2048)]

    paired_batch = [
        {
            "B": rb["B"],
            "pf": rb["pf"],
            "mrope_ms_mean": rm["decode_ms_mean"],
            "v21_ms_mean": rb["decode_ms_mean"],
            "speedup_mean_x": round(rm["decode_ms_mean"] / rb["decode_ms_mean"], 3),
            "mrope_peak_gib": rm["decode_peak_gib"],
            "v21_peak_gib": rb["decode_peak_gib"],
            "mem_reduction_x": round(rm["decode_peak_mib"] / rb["decode_peak_mib"], 3),
            "v21_live_kv_pct": rb["live_kv_pct"],
        }
        for rm, rb in zip(mrope_batch, v21_batch)
    ]
    paired_b1 = [
        {
            "B": 1,
            "pf": rb["pf"],
            "ctx_tokens": rb["pf"] * 64,
            "mrope_ms_mean": rm["decode_ms_mean"],
            "v21_ms_mean": rb["decode_ms_mean"],
            "speedup_mean_x": round(rm["decode_ms_mean"] / rb["decode_ms_mean"], 3),
            "mrope_peak_mib": rm["decode_peak_mib"],
            "v21_peak_mib": rb["decode_peak_mib"],
            "mem_reduction_x": round(rm["decode_peak_mib"] / rb["decode_peak_mib"], 3),
            "v21_live_kv_pct": rb["live_kv_pct"],
        }
        for rm, rb in zip(mrope_b1, v21_b1)
    ]

    elapsed = round(time.time() - t0, 1)
    out = {
        "experiment": "stage17_trained_82m_cmdonly_v21_tau0005_systems",
        "weight_grafted": False,
        "locked_tau": LOCKED_TAU,
        "parity_128step_top1": round(parity_top1, 4),
        "parity_128step_mad": round(parity_mad, 5),
        "batched_pf1024_gf16": paired_batch,
        "b1_crossover_sweep": paired_b1,
        "raw_mrope_batch": mrope_batch,
        "raw_v21_batch": v21_batch,
        "raw_mrope_b1": mrope_b1,
        "raw_v21_b1": v21_b1,
        "elapsed_s": elapsed,
        "est_cost_usd": round((elapsed / 3600.0) * H100_RATE_PER_HR, 3),
    }
    out_vol = Path("/vol/stage17_results")
    out_vol.mkdir(parents=True, exist_ok=True)
    (out_vol / "stage17_systems_trained_82m.json").write_text(json.dumps(out, indent=2))
    vol.commit()
    return out


@app.local_entrypoint()
def main(part: str = "all", steps: int = 3000, force_retrain: bool = False) -> None:
    import numpy as np
    from helical_mrope.stage17_eval import paired_episode_bootstrap_ci, seed_mean_sd_ci

    out: Dict[str, Any] = {"stage": "17_tmlr_fresh_heldout_test", "locked_arm": LOCKED_ARM, "locked_tau": LOCKED_TAU}
    total_cost = 0.0

    if part == "train_seed42":
        r42 = train_cmd_v21_seed.remote(seed=42, steps=steps, force_retrain=force_retrain)
        print(f"[Stage 17 Seed-42 Preflight] {json.dumps(r42, indent=2)}", flush=True)
        return

    if part in ("train_v21", "all"):
        handles = [
            (sd, train_cmd_v21_seed.spawn(seed=sd, steps=steps, force_retrain=force_retrain))
            for sd in (42, 101, 202)
        ]
        tr_res = {}
        for sd, h in handles:
            r = h.get()
            tr_res[f"s{sd}"] = r
            total_cost += float(r.get("est_cost_usd", 0.0))
        out["train_v21_cmdonly"] = tr_res

    if part in ("eval_fresh", "all"):
        handles = [(sd, eval_stage17_fresh_seed.spawn(seed=sd, steps=steps)) for sd in (42, 101, 202)]
        seeds_res = {}
        for sd, h in handles:
            r = h.get()
            seeds_res[str(sd)] = r
            total_cost += float(r.get("est_cost_usd", 0.0))
        out["seeds"] = seeds_res

        # Aggregate seed-level AND episode-level paired bootstrap 95% CIs (filtering any empty-mask NaN episodes)
        def _finite_boot(arr_a, arr_b):
            a_v = np.asarray(arr_a, dtype=np.float64)
            b_v = np.asarray(arr_b, dtype=np.float64)
            ok = np.isfinite(a_v) & np.isfinite(b_v)
            return paired_episode_bootstrap_ci(a_v[ok], b_v[ok])

        s_list = [seeds_res[str(sd)] for sd in (42, 101, 202)]
        ep_dist_v21 = np.nanmean([r["arms"][LOCKED_ARM]["tf_144f_evict_tau0005"]["distant_only_reexp_ep"] for r in s_list], axis=0)
        ep_dist_mrope = np.nanmean([r["arms"]["standard_mrope_2tier_w4"]["tf_dense"]["distant_only_reexp_ep"] for r in s_list], axis=0)
        ep_dist_sw = np.nanmean([r["arms"]["standard_mrope_2tier_w4"]["tf_144f_sink2_w22"]["distant_only_reexp_ep"] for r in s_list], axis=0)
        ep_dist_pc = np.nanmean([r["arms"]["standard_mrope_2tier_w4"]["tf_144f_patch_change"]["distant_only_reexp_ep"] for r in s_list], axis=0)
        ep_sc_v21 = np.nanmean([r["arms"][LOCKED_ARM]["tf_144f_evict_tau0005"]["scene_change_return_ep"] for r in s_list], axis=0)
        ep_sc_mrope = np.nanmean([r["arms"]["standard_mrope_2tier_w4"]["tf_dense"]["scene_change_return_ep"] for r in s_list], axis=0)
        ep_nat_psnr_v21 = np.nanmean([r["arms"][LOCKED_ARM]["natural_pause_evict_tau0005"]["psnr_ep"] for r in s_list], axis=0)
        ep_nat_psnr_mrope = np.nanmean([r["arms"]["standard_mrope_2tier_w4"]["natural_pause_dense"]["psnr_ep"] for r in s_list], axis=0)

        out["dual_uncertainty_summary"] = {
            "v21_evict_distonly_3seed": seed_mean_sd_ci([r["arms"][LOCKED_ARM]["tf_144f_evict_tau0005"]["distant_only_reexp"] for r in s_list]),
            "mrope_dense_distonly_3seed": seed_mean_sd_ci([r["arms"]["standard_mrope_2tier_w4"]["tf_dense"]["distant_only_reexp"] for r in s_list]),
            "v21_evict_kl_3seed": seed_mean_sd_ci([r["arms"][LOCKED_ARM]["tf_144f_evict_tau0005"]["kl"] for r in s_list]),
            "v21_evict_kv_ret_3seed": seed_mean_sd_ci([r["arms"][LOCKED_ARM]["tf_144f_evict_tau0005"]["ret"] for r in s_list]),
            "v21_region_swap64_evict_3seed": seed_mean_sd_ci([r["arms"][LOCKED_ARM]["region_swap64_evict_tau0005"]["delta_region_mean"] for r in s_list]),
            "mrope_region_swap64_dense_3seed": seed_mean_sd_ci([r["arms"]["standard_mrope_2tier_w4"]["region_swap64_dense"]["delta_region_mean"] for r in s_list]),
            "ep_boot_distonly_v21_minus_mrope": _finite_boot(ep_dist_v21, ep_dist_mrope),
            "ep_boot_distonly_v21_minus_sinkw": _finite_boot(ep_dist_v21, ep_dist_sw),
            "ep_boot_distonly_v21_minus_patchchg": _finite_boot(ep_dist_v21, ep_dist_pc),
            "ep_boot_scene_return_v21_minus_mrope": _finite_boot(ep_sc_v21, ep_sc_mrope),
            "ep_boot_natpause_psnr_v21_minus_mrope": _finite_boot(ep_nat_psnr_v21, ep_nat_psnr_mrope),
        }

    if part in ("bench_systems", "all"):
        sys_res = bench_trained_82m_systems_h100.remote(seed=42, steps=steps)
        total_cost += float(sys_res.get("est_cost_usd", 0.0))
        out["systems_trained_82m_tau0005"] = sys_res

    out["total_est_cost_usd"] = round(total_cost, 3)
    out_p = Path("results/stage17_tmlr_fresh_test.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[Stage 17 ({part})] DONE! Total est cost = ${total_cost:.3f} -> {out_p}", flush=True)
