"""Stage 16 (`PREREG_STAGE16_V21_NOPE_AND_SYSTEMS.md`):
1. `--part stage16a_nope` (~$4.20 H100): 3-seed (`42, 101, 202`) train + bit-identical Stage-14A/15B eval
   of `event_evict_2ch_nope_2tier_w4` (`lambda=0`, 2-ch key-bias, `mrope_section=(6,12,12)` + 2 unrotated
   `NoPE` content channels, `d_ff=2016` -> `81.91M` params).
2. `--part stage16b_systems` (~$1.00 H100):
   (a) Same-container compiled training throughput benchmark across all 5 `82M` arms on ONE H100;
   (b) Live `197M d_head=128` H100 `CUDAGraph` streaming parity + latency/VRAM check directly exercising
       `event_evict_2ch_nope_2tier_w4` (`dekker_sentinel_idx=-2`, `nope_content_pairs=1`) vs
       `base_flash_kvcache` (`pf=1024 -> gf=16`, `B in {1, 8, 16, 32}`, `0` clamps, 128-step parity gate).

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml \\
    ../state-gated-rope/.venv/bin/modal run modal_stage16_v21_nope_and_systems.py --part stage16a_nope
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml \\
    ../state-gated-rope/.venv/bin/modal run modal_stage16_v21_nope_and_systems.py --part stage16b_systems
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

APP_NAME = "helical-mrope-stage16-v21-nope-systems"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

FLASH_ATTN_WHL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/"
    "v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

train_image = (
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
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy>=1.26.0", "einops>=0.8.0")
    .pip_install(FLASH_ATTN_WHL)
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
    image=train_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    single_use_containers=True,
    volumes={"/vol": vol},
)
def train_and_eval_stage16a_seed(seed: int, steps: int = 3000) -> Dict[str, Any]:
    """Stage 16A: Train + bit-identical Stage-14A/15B eval of `event_evict_2ch_nope_2tier_w4` for ONE seed."""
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
    from helical_mrope.video_wm import (
        VideoWorldModel,
        audit_removed_attention_mass,
        gaussian_ssim_11x11,
        strict_distant_only_reexp_mask,
        strict_mid_reexp_mask,
    )

    arm = "event_evict_2ch_nope_2tier_w4"
    t0 = time.time()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["TORCH_HOME"] = "/vol/torch_cache"
    device = torch.device("cuda")
    torch._dynamo.reset()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    vol.reload()

    out_vol = Path("/vol/stage16_results")
    out_vol.mkdir(parents=True, exist_ok=True)
    eval_cache = out_vol / f"stage16a_{arm}_s{seed}.json"
    if eval_cache.exists():
        print(f"[Stage 16A s{seed}] Reusing cached {eval_cache.name}", flush=True)
        return json.loads(eval_cache.read_text())

    data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_act_v2")
    ckpt_path = ckpt_dir / f"{arm}_82m_act_s{steps}_seed{seed}.pt"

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
    eps_64 = [val_160[int(i)] for i in perm[:64]]
    eps_48 = eps_64[:48]
    eps_32 = eps_64[:32]

    def _build_clips(ep_list: List[Dict[str, Any]], nf: int, stride: int) -> Tuple[torch.Tensor, torch.Tensor]:
        span = (nf - 1) * stride + 1
        toks = torch.stack(
            [all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0
        ).to(torch.long)
        sts = torch.stack([all_states[e["offset"] : e["offset"] + span : stride] for e in ep_list], dim=0)
        return toks, _build_act(sts, s_mean, s_std, dq3_std)

    clips_id24, act_id24 = _build_clips(eps_64, 24, 3)

    # 1) Train (or load cached checkpoint)
    train_info: Dict[str, Any]
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        train_info = {
            "reused": True,
            "n_params": ck.get("n_params", 0),
            "best_val": round(float(ck.get("best_val", 0.0)), 4),
            "best_step": ck.get("best_step", steps),
            "train_s": round(float(ck.get("train_s", 0.0)), 1),
            "n_skipped_nan": ck.get("n_skipped_nan", 0),
        }
        print(f"[16A Train s{seed}] Reusing cached {ckpt_path.name} (best={train_info['best_val']:.4f})", flush=True)
    else:
        mgqa.USE_FLEX_ATTENTION = True
        mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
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

        warmup_st = max(50, steps // 10)
        eps_ann_st = max(50, steps // 5)
        best_val, best_step, best_sd = 1e9, 0, None
        n_skipped_nan = 0
        t_tr0 = time.time()
        print(f"[16A Train s{seed}] {arm} ({n_params/1e6:.2f}M, s{steps})...", flush=True)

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
                        f"  [16A {arm} s{seed}] step {step:4d}/{steps} | eps={cur_eps:.5f} | val={v_ov:.4f} "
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
        train_info = {
            "reused": False,
            "n_params": n_params,
            "best_val": round(best_val, 4),
            "best_step": best_step,
            "train_s": round(train_s, 1),
            "n_skipped_nan": n_skipped_nan,
        }
        del model, run_m, opt
        gc.collect()
        torch.cuda.empty_cache()

    # 2) Bit-identical Stage-14A/15B full evaluation harness
    mgqa.USE_FLEX_ATTENTION = False
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]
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
    m.set_jacobian_eps(1e-4)
    m = m.to(device=device, dtype=torch.bfloat16).eval()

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

    clips_fps, act_fps = _build_clips(eps_64, 72, 1)
    clips_144, act_144 = _build_clips(eps_48, 144, 1)
    old_mid144, _ = strict_mid_reexp_mask(clips_144, n_frames=144, patches_per_frame=64, min_gap=24, exclude_sink_frames=2)
    dist_mid144, _ = strict_distant_only_reexp_mask(
        clips_144, n_frames=144, patches_per_frame=64, min_gap=24, exclude_sink_frames=2
    )
    cf144 = clips_144.view(48, 144, 64)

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
        if not (prefix_p[2 : f_i - 24] == tok_a).any():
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
        swap_cases.append({"c": c_i, "f": f_i, "p": p_i, "A": tok_a, "A_prime": tok_aprime})
        if len(swap_cases) >= 128:
            break

    f5_40_tok, _ = _build_clips(eps_32, 40, 3)
    f5_40_sts = torch.stack([all_states[e["offset"] : e["offset"] + 39 * 3 + 1 : 3] for e in eps_32], dim=0)
    p64_tok = torch.cat(
        [f5_40_tok[:, : 12 * 64], f5_40_tok[:, 11 * 64 : 12 * 64].repeat(1, 64), f5_40_tok[:, 12 * 64 : 28 * 64]], dim=1
    )
    p64_sts = torch.cat([f5_40_sts[:, :12, :], f5_40_sts[:, 11:12, :].repeat(1, 64, 1), f5_40_sts[:, 12:28, :]], dim=1)
    p64_act = _build_act(p64_sts, s_mean, s_std, dq3_std)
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
    p64_jit_act = p64_act.clone()
    gt_jit_prev = _decode(p64_jit_tok[:, 75 * 64 : 76 * 64].view(32, 1, 64))

    stat_tok = torch.cat([f5_40_tok[:, : 12 * 64], f5_40_tok[:, 11 * 64 : 12 * 64].repeat(1, 80)], dim=1)
    stat_sts = torch.cat([f5_40_sts[:, :12, :], f5_40_sts[:, 11:12, :].repeat(1, 80, 1)], dim=1)
    stat_act = _build_act(stat_sts, s_mean, s_std, dq3_std)
    gt_stat_rgb = _decode(stat_tok[:, 76 * 64 :].view(32, 16, 64))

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
    nat_sts = torch.stack(
        [all_states[r[1]["offset"] + (r[2] - 48) * 3 : r[1]["offset"] + (r[2] + 16) * 3 : 3] for r in nat_sel],
        dim=0,
    )
    nat_act = _build_act(nat_sts, s_mean, s_std, dq3_std)
    gt_nat_rgb = _decode(nat_tok[:, 48 * 64 :].view(32, 16, 64))
    gt_nat_prev = _decode(nat_tok[:, 47 * 64 : 48 * 64].view(32, 1, 64))
    gt_nat_r2, gt_nat_i3 = _extract_k400(gt_nat_rgb)
    gt_nat_flow = _compute_raft_flows(gt_nat_prev, gt_nat_rgb)

    @torch.no_grad()
    def _ce_and_lp(clips: torch.Tensor, act: torch.Tensor, nf: int, bs: int, ev=None, lp_slice=None):
        N, T = clips.shape
        out_ce = torch.empty((N, T - 1), dtype=torch.float32)
        lp_l, rets = [], []
        for s in range(0, N, bs):
            xb = clips[s : s + bs].to(device)
            ab = act[s : s + bs].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, diags = m(
                    xb, n_frames=nf, grid_hw=(8, 8), return_diagnostics=True,
                    evict_gate_threshold=ev, evict_protect_recent_frames=0, action_cond=ab,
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
    def _eval_swap128(ev=None) -> Dict[str, Any]:
        d_swaps, dir_sens, pref_rev, top1_chg, r_gain_l = [], [], [], [], []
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
                    pair_x, n_frames=nf, grid_hw=(8, 8),
                    evict_gate_threshold=ev, evict_protect_recent_frames=0, action_cond=pair_a,
                )
            pred_pos = f_i * 64 + p_i - 1
            lp = F.log_softmax(lg[:, pred_pos, :].float(), dim=-1)
            lp_a0, lp_a1 = float(lp[0, tok_a].item()), float(lp[1, tok_a].item())
            lp_p0, lp_p1 = float(lp[0, tok_ap].item()), float(lp[1, tok_ap].item())
            z0, z1 = lp_p0 - lp_a0, lp_p1 - lp_a1
            d_swaps.append((lp_a0 - lp_a1) + (lp_p1 - lp_p0))
            dir_sens.append(1.0 if z1 > z0 else 0.0)
            pref_rev.append(1.0 if (z0 < 0.0 and z1 > 0.0) else 0.0)
            top1_chg.append(1.0 if int(lp[1].argmax().item()) != int(lp[0].argmax().item()) else 0.0)
            r0 = int((lp[0] > lp_p0).sum().item()) + 1
            r1 = int((lp[1] > lp_p1).sum().item()) + 1
            r_gain_l.append(r0 - r1)
        return {
            "n_cases": len(swap_cases),
            "delta_swap_mean": round(float(np.mean(d_swaps)), 4),
            "directional_sensitivity": round(float(np.mean(dir_sens)), 4),
            "preference_reversal_rate": round(float(np.mean(pref_rev)), 4),
            "top1_changed_rate": round(float(np.mean(top1_chg)), 4),
            "Aprime_rank_gain_median": round(float(np.median(r_gain_l)), 1),
        }

    @torch.no_grad()
    def _rollout_and_score(
        gt_seq, act_seq, pf, gf, gt_rgb, gt_prev, rf_r2, rf_i3, gt_flow, ev=None, base_seed=8300, static_neg_ctrl=False
    ) -> Dict[str, Any]:
        N = gt_seq.shape[0]
        pr = gt_seq[:, : pf * 64].to(device=device, dtype=torch.long)
        ab = act_seq[:, : pf + gf].to(device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen_t, _, st = m.generate_frames_compacted(
                pr, prompt_frames=pf, gen_frames=gf, grid_hw=(8, 8),
                evict_gate_threshold=ev, evict_protect_recent_frames=0,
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
            "mean_same_frac": round(float(same_f.mean().item()), 4),
            "exact_freeze_cnt": int((same_f >= 0.999).sum().item()),
            "near_freeze_cnt": int((same_f >= 0.95).sum().item()),
            "kv_retention_frac": round(float(st["mean_live_kv_tokens"]) / max(1.0, float(st["dense_tokens"])), 4),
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
            if gt_flow is not None:
                out["raft_flow"] = compute_flow_trajectory_metrics(_compute_raft_flows(gt_prev, pred_rgb), gt_flow)
        return out

    cf_fps = clips_fps.view(64, 72, 64)
    ch_fps = torch.zeros((64, 72, 64), dtype=torch.bool)
    ch_fps[:, 1:, :] = cf_fps[:, 1:, :] != cf_fps[:, :-1, :]
    ch_144 = torch.zeros((48, 144, 64), dtype=torch.bool)
    ch_144[:, 1:, :] = cf144[:, 1:, :] != cf144[:, :-1, :]
    cf_p = p64_tok.view(32, 92, 64)
    ch_p = torch.zeros((32, 92, 64), dtype=torch.bool)
    ch_p[:, 1:, :] = cf_p[:, 1:, :] != cf_p[:, :-1, :]

    ce_id, _, _ = _ce_and_lp(clips_id24, act_id24, 24, 16)
    ce_fps, _, _ = _ce_and_lp(clips_fps, act_fps, 72, 8)
    ce_144, _, lp_144_d = _ce_and_lp(clips_144, act_144, 144, 4, lp_slice=(120, 144))
    ce_p64, _, _ = _ce_and_lp(p64_tok, p64_act, 92, 4)

    ce_idf = torch.zeros((64, 24, 64))
    ce_idf.view(64, -1)[:, 1:] = ce_id
    ce_pf = torch.zeros((32, 92, 64))
    ce_pf.view(32, -1)[:, 1:] = ce_p64
    id_post_ov = float(ce_idf[:32, 12:24, :].mean().item())
    p64_post_ov = float(ce_pf[:, 76:88, :].mean().item())

    arm_out: Dict[str, Any] = {
        "arm": arm,
        "seed": seed,
        "train": train_info,
        "tf_dense": {
            "id24_ov": round(float(ce_idf[:, 1:, :].mean().item()), 4),
            "fps3x_ov": round(float(ce_fps.mean().item()), 4),
            "fps3x_ch": _mask_nll(ce_fps, ch_fps),
            "f144_ov": round(float(ce_144.mean().item()), 4),
            "f144_ch": _mask_nll(ce_144, ch_144),
            "old_mid_reexp": _mask_nll(ce_144, old_mid144),
            "distant_only_reexp": _mask_nll(ce_144, dist_mid144),
            "pause64_f76_ch": round(float(ce_pf[:, 76, :][ch_p[:, 76, :]].mean().item()), 4),
            "pause64_dall": round(p64_post_ov - id_post_ov, 4),
        },
        "swap128_dense": _eval_swap128(),
    }

    for thr_s, thr_v in (("tau005", 0.05), ("tau0005", 0.005)):
        ce_ev, ret_ev, lp_ev = _ce_and_lp(clips_144, act_144, 144, 4, ev=thr_v, lp_slice=(120, 144))
        arm_out[f"tf_144f_evict_{thr_s}"] = {
            "ov": round(float(ce_ev.mean().item()), 4),
            "ret": round(ret_ev, 4),
            "distant_only_reexp": _mask_nll(ce_ev, dist_mid144),
            "kl": _kl(lp_144_d, lp_ev),
        }
        arm_out[f"swap128_evict_{thr_s}"] = _eval_swap128(ev=thr_v)
        a144 = audit_removed_attention_mass(
            m,
            clips_144[:8].to(device),
            n_frames=144,
            evict_gate_threshold=thr_v,
            evict_protect_recent_frames=0,
            action_cond=act_144[:8].to(device),
            query_frame_stride=8,
            query_patch_stride=1,
            query_chunk_size=128,
        )
        assert a144["spatial_coverage"]["unique_patches"] == 64
        arm_out[f"alpha_fullgrid_144f_{thr_s}"] = a144

    for v_lbl, ev_v in (("dense", None), ("evict_tau005", 0.05)):
        arm_out[f"exact_pause64_{v_lbl}"] = _rollout_and_score(
            p64_tok, p64_act, 76, 16, gt_p64_rgb, gt_p64_prev, gt_p64_r2, gt_p64_i3, gt_p64_flow, ev=ev_v, base_seed=8300
        )
        arm_out[f"jittered_pause64_{v_lbl}"] = _rollout_and_score(
            p64_jit_tok, p64_jit_act, 76, 16, gt_p64_rgb, gt_jit_prev, gt_p64_r2, gt_p64_i3, gt_p64_flow, ev=ev_v, base_seed=12400
        )
        arm_out[f"natural_pause_{v_lbl}"] = _rollout_and_score(
            nat_tok, nat_act, 48, 16, gt_nat_rgb, gt_nat_prev, gt_nat_r2, gt_nat_i3, gt_nat_flow, ev=ev_v, base_seed=12500
        )
        arm_out[f"static_neg_ctrl_{v_lbl}"] = _rollout_and_score(
            stat_tok, stat_act, 76, 16, gt_stat_rgb, gt_p64_prev, None, None, None, ev=ev_v, base_seed=12600, static_neg_ctrl=True
        )

    elapsed = time.time() - t0
    arm_out["elapsed_s"] = round(elapsed, 1)
    arm_out["est_cost_usd"] = round((elapsed / 3600.0) * H100_RATE_PER_HR, 4)
    eval_cache.write_text(json.dumps(arm_out, indent=2) + "\n")
    vol.commit()
    tf = arm_out["tf_dense"]
    print(
        f"  [16A DONE {arm} s{seed}] ID={tf['id24_ov']:.4f} 144f={tf['f144_ov']:.4f} Dist={tf['distant_only_reexp']:.4f} | "
        f"Swap128={arm_out['swap128_dense']['delta_swap_mean']:+.4f} "
        f"(0005={arm_out['swap128_evict_tau0005']['delta_swap_mean']:+.4f}, 005={arm_out['swap128_evict_tau005']['delta_swap_mean']:+.4f}) | "
        f"KL(0005)={arm_out['tf_144f_evict_tau0005']['kl']:.5f} a_p95={arm_out['alpha_fullgrid_144f_tau0005']['alpha_p95']:.5f} | "
        f"EP64_frz={arm_out['exact_pause64_dense']['exact_freeze_cnt']} | "
        f"NatP_R2={arm_out['natural_pause_dense']['fvd_r2plus1d18']:.1f} (ev={arm_out['natural_pause_evict_tau005']['fvd_r2plus1d18']:.1f}) | "
        f"Stat={arm_out['static_neg_ctrl_dense']['mean_same_frac']*100:.1f}%",
        flush=True,
    )
    return arm_out


@app.function(
    image=bench_image,
    gpu="H100",
    timeout=1800,
    scaledown_window=2,
    single_use_containers=True,
    volumes={"/vol": vol},
)
def bench_stage16b_systems_h100() -> Dict[str, Any]:
    """Stage 16B: Same-container 5-arm 82M training timing + 197M d_head=128 2-ch `-2` sentinel CUDAGraph check."""
    import sys
    import numpy as np
    import torch
    import torch.nn.functional as F
    from flash_attn import flash_attn_with_kvcache

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.mrope_gqa import _apply_rotary_interleaved
    from helical_mrope.video_wm import VideoWorldModel

    t0 = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    vol.reload()

    # =========================================================================
    # Part B1: Same-container matched 82M compiled training step timing (5 arms)
    # =========================================================================
    mgqa.USE_FLEX_ATTENTION = True
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    mgqa.prewarm_flex_block_masks(24, 64, ((2, 0), (4, 0)), device)

    torch.manual_seed(0)
    xb_fix = torch.randint(0, 8192, (8, 24 * 64), device=device, dtype=torch.long)
    ab_fix = torch.randn(8, 24, 16, device=device, dtype=torch.float32)

    arms_timing = [
        "standard_mrope_2tier_w4",
        "jacobian_nodecay_2tier_w4",
        "jacobian_helical_2tier_w4",
        "event_evict_2ch_2tier_w4",
        "event_evict_2ch_nope_2tier_w4",
    ]
    timing_rows: Dict[str, Any] = {}
    base_ms: Optional[float] = None
    for arm in arms_timing:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        m = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
            d_head=64, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
            ruler_window_frames=2, action_dim=16,
        ).to(device)
        n_p = m.count_parameters()
        opt = torch.optim.AdamW(m.parameters(), lr=4e-4, betas=(0.9, 0.95), fused=True)
        run_m = torch.compile(m)

        # 12 warmup optimizer steps (4 microbatches x B=8 = 49,152 tok/step, matching Stage 14A/15B!)
        for _ in range(12):
            opt.zero_grad(set_to_none=True)
            for _mb in range(4):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, _ = run_m(xb_fix, n_frames=24, grid_hw=(8, 8), action_cond=ab_fix)
                    loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb_fix[:, 1:].reshape(-1)) / 4.0
                loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()

        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        n_meas = 40
        e0.record()
        for _ in range(n_meas):
            opt.zero_grad(set_to_none=True)
            for _mb in range(4):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, _ = run_m(xb_fix, n_frames=24, grid_hw=(8, 8), action_cond=ab_fix)
                    loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb_fix[:, 1:].reshape(-1)) / 4.0
                loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        e1.record()
        torch.cuda.synchronize()
        ms_step = float(e0.elapsed_time(e1)) / n_meas
        if base_ms is None:
            base_ms = ms_step
        tok_s = (32 * 24 * 64) * 1000.0 / ms_step
        timing_rows[arm] = {
            "n_params": n_p,
            "ms_per_step": round(ms_step, 3),
            "tok_per_s": round(tok_s, 1),
            "overhead_pct_vs_mrope": round(100.0 * (ms_step / base_ms - 1.0), 2),
            "est_3000step_s": round(ms_step * 3.0, 1),
        }
        print(
            f"  [16B Timing] {arm:30s} | {ms_step:7.3f} ms/step ({tok_s:8.1f} tok/s) | "
            f"vs M-RoPE: {timing_rows[arm]['overhead_pct_vs_mrope']:+.2f}%",
            flush=True,
        )
        del m, run_m, opt
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # Part B2: Live 197M d_head=128 2-ch `-2` sentinel + 2 NoPE CUDAGraph Check
    # =========================================================================
    mgqa.USE_FLEX_ATTENTION = False
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    ckpt_dir = Path("/vol/droid_wm_197m_act_v1")
    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    all_states = torch.load(data_dir / "states_f16.pt", map_location="cpu", weights_only=True)
    ns = index["norm_stats"]
    s_mean = torch.tensor(ns["state_mean"], dtype=torch.float32).view(1, 1, 8)
    s_std = torch.tensor(ns["state_std"], dtype=torch.float32).view(1, 1, 8)
    dq3_std = torch.tensor(ns["dq3_std"], dtype=torch.float32).view(1, 1, 8)
    val_160 = [e for e in index["episodes"] if e["is_val"] and e["length"] >= 160]
    perm = np.random.default_rng(2026).permutation(len(val_160))
    eps_pool = [val_160[int(i)] for i in perm[:64]]

    def _make_stream(B: int, pf: int, gf: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        need_f = pf + gf + 2
        t_rows, s_rows = [], []
        for bi in range(B):
            tk_parts, st_parts = [], []
            acc, cur_i = 0, bi * 3
            while acc < need_f:
                e = eps_pool[cur_i % len(eps_pool)]
                tk_parts.append(all_tokens[e["offset"] : e["offset"] + e["length"]])
                st_parts.append(all_states[e["offset"] : e["offset"] + e["length"]])
                acc += int(e["length"])
                cur_i += 1
            t_rows.append(torch.cat(tk_parts, dim=0)[: pf + gf].reshape(-1))
            s_rows.append(torch.cat(st_parts, dim=0)[:need_f])
        full_tok = torch.stack(t_rows, dim=0).to(device=device, dtype=torch.long)
        pr = full_tok[:, : pf * 64].contiguous()
        ab = _build_act(torch.stack(s_rows, dim=0), s_mean, s_std, dq3_std).to(device=device)
        return pr, ab, full_tok

    # Transfer trained 197M (1,1,1) weights into 197M `event_evict_2ch_nope_2tier_w4` (`[0:124]` rotary identical,
    # `[124:126]` non-trivial small random NoPE weights, `-2` sentinel) so eviction rate matches real trained 197M DROID!
    sd_4ch = torch.load(ckpt_dir / "jacobian_helical_2tier_w4_197m_act_s3500_seed42.pt", map_location="cpu", weights_only=False)["model"]
    dff_197 = VideoWorldModel.infer_dff_from_state_dict(sd_4ch)
    torch.manual_seed(1616)
    m_2ch = VideoWorldModel(
        arm="event_evict_2ch_nope_2tier_w4", vocab_size=8192, n_layers=16, d_model=1024, n_heads=8, n_kv_heads=4,
        d_head=128, d_ff=dff_197, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
        ruler_window_frames=2, action_dim=16,
    )
    sd_new = m_2ch.state_dict()
    for k, v in sd_4ch.items():
        if k not in sd_new:
            continue
        if sd_new[k].shape == v.shape:
            sd_new[k] = v.clone()
        elif k.endswith(".qkvu.weight"):
            # 4ch: q(8*124=992), k(4*124=496), v(512), u(128) -> 2ch: q(8*126=1008), k(4*126=504), v(512), u(128)
            q4, k4, v4, u4 = torch.split(v, [8 * 124, 4 * 124, 512, 128], dim=0)
            q2 = torch.randn(8, 126, 1024) * 0.01
            k2 = torch.randn(4, 126, 1024) * 0.01
            q2[:, :124, :] = q4.view(8, 124, 1024)
            k2[:, :124, :] = k4.view(4, 124, 1024)
            sd_new[k] = torch.cat([q2.reshape(-1, 1024), k2.reshape(-1, 1024), v4, u4], dim=0)
        elif k.endswith(".q_norm.weight") or k.endswith(".k_norm.weight"):
            w2 = torch.ones(126, dtype=v.dtype)
            w2[:124] = v
            sd_new[k] = w2
    m_2ch.load_state_dict(sd_new)
    m_2ch.set_jacobian_eps(1e-4)
    m_2ch = m_2ch.to(device=device, dtype=torch.bfloat16).eval()

    @torch.no_grad()
    def _run_2ch_cg(
        B: int, pf: int, gf: int, ev_thr: float = 0.05, forced_full: Optional[torch.Tensor] = None, collect_lg: bool = False
    ) -> Dict[str, Any]:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        pr, ab, full_tok = _make_stream(B, pf, gf)
        if forced_full is not None:
            full_tok = forced_full
            pr = full_tok[:, : pf * 64].contiguous()
        P = 64
        n_L = m_2ch.n_layers
        sent_idx = int(m_2ch.blocks[0].attn.dekker_sentinel_idx)
        assert sent_idx == -2

        e_pf0, e_pf1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e_pf0.record()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            last_lg, cache = m_2ch.prefill_compacted_cache(
                pr, prompt_frames=pf, grid_hw=(8, 8), evict_gate_threshold=ev_thr,
                evict_protect_recent_frames=0, prefill_chunk_frames=32, gen_frames_hint=gf, action_cond=ab,
            )
        e_pf1.record()
        torch.cuda.synchronize()
        prefill_ms = float(e_pf0.elapsed_time(e_pf1))

        act_emb_full = cache["act_emb_full"]
        r0_prev = int(cache["layers"][0]["rulers"][0]["n_prev_frames"])
        r1_prev = int(cache["layers"][0]["rulers"][1]["n_prev_frames"])
        r0_wf, r1_wf = 4, 2
        r0_ks, r0_vs, r1_ks, r1_vs = [], [], [], []
        l_archs_all = torch.zeros((n_L, 2, B), device=device, dtype=torch.long)
        headroom = (gf + 1) * P
        m_ks_g, m_vs_g, m_base_g, m_caps_g = [], [], [], []
        for li, st in enumerate(cache["layers"]):
            r0_ks.append(st["rulers"][0]["k"].transpose(1, 2).contiguous())
            r0_vs.append(st["rulers"][0]["v"].transpose(1, 2).contiguous())
            r1_ks.append(st["rulers"][1]["k"].transpose(1, 2).contiguous())
            r1_vs.append(st["rulers"][1]["v"].transpose(1, 2).contiguous())
            row_k, row_v, row_b, row_c = [], [], [], []
            for hk, mg in enumerate(st["mem_groups"]):
                lm = int(mg["L_max"])
                cap = int(((lm + headroom + 63) // 64) * 64) + 1
                kp = torch.zeros((B, cap, 1, 128), device=device, dtype=torch.bfloat16)
                kp[:, :, :, sent_idx] = -2048.0
                vp = torch.zeros((B, cap, 1, 128), device=device, dtype=torch.bfloat16)
                if lm > 0:
                    kp[:, :lm, 0, :] = mg["k"][:, 0, :lm, :]
                    vp[:, :lm, 0, :] = mg["v"][:, 0, :lm, :]
                l_archs_all[li, hk] = mg["L_arch_t"]
                row_k.append(kp)
                row_v.append(vp)
                row_b.append(lm)
                row_c.append(cap)
            m_ks_g.append(row_k)
            m_vs_g.append(row_v)
            m_base_g.append(row_b)
            m_caps_g.append(row_c)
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
        s_act = torch.zeros((B, 1, 1024), device=device, dtype=torch.bfloat16)
        s_hp = torch.zeros((1,), device=device, dtype=torch.float32)
        s_wp = torch.zeros((1,), device=device, dtype=torch.float32)
        s_pidx = torch.zeros((1,), device=device, dtype=torch.long)
        s_w_mem_g = torch.zeros((n_L, 2, 1), device=device, dtype=torch.long)
        s_w_r0 = torch.zeros((1,), device=device, dtype=torch.long)
        s_w_r1 = torch.zeros((1,), device=device, dtype=torch.long)
        s_len_m_g = torch.zeros((n_L, 2, B), device=device, dtype=torch.int32)
        s_len_r0_vec = torch.zeros((B,), device=device, dtype=torch.int32)
        s_len_r1_vec = torch.zeros((B,), device=device, dtype=torch.int32)

        attn0 = m_2ch.blocks[0].attn
        G_h = attn0.gqa_groups
        inv_freq_c = attn0.inv_freq_content
        t_pidx, h_pidx, w_pidx = attn0.t_pair_idx, attn0.h_pair_idx, attn0.w_pair_idx
        m_inv_perm = attn0.mrope_inv_perm
        q_scale, z_scale, s_bf16 = float(attn0.q_scale), float(attn0.z_scale), float(attn0.s_bf16)
        d_qk_c, d_qk_rot = int(attn0.d_qk_content), int(attn0.d_qk_rot)
        q_dim_h, k_dim_h, v_dim_h, u_dim_h = attn0.q_dim, attn0.k_dim, attn0.v_dim, attn0.u_dim

        w_norm1_l = [blk.norm1.weight for blk in m_2ch.blocks]
        w_qkvu_l = [blk.attn.qkvu.weight for blk in m_2ch.blocks]
        w_qn_l = [blk.attn.q_norm.weight for blk in m_2ch.blocks]
        w_kn_l = [blk.attn.k_norm.weight for blk in m_2ch.blocks]
        gam_l = [blk.attn.get_gammas().detach().view(1, 4, 1) for blk in m_2ch.blocks]
        jeps_l = [blk.attn.jacobian_eps_buf for blk in m_2ch.blocks]
        w_o_l = [blk.attn.o_proj.weight for blk in m_2ch.blocks]
        w_norm2_l = [blk.norm2.weight for blk in m_2ch.blocks]
        w_gu_l = [blk.mlp.w_gate_up.weight for blk in m_2ch.blocks]
        w_d_l = [blk.mlp.w_down.weight for blk in m_2ch.blocks]

        def _rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).to(x.dtype)

        @torch.compile(fullgraph=True)
        def _pre_2ch_nope(
            xt, w_n1, w_qkvu, w_qn, w_kn, gam, jeps, ema_li, clk_li, tau_li, kap_li, flr_li, jacb_li, gsum_li, keep_li
        ):
            h_in = _rmsnorm(xt, w_n1)
            proj = F.linear(h_in, w_qkvu)
            q_f, k_f, v_f, u_tok = torch.split(proj, [q_dim_h, k_dim_h, v_dim_h, u_dim_h], dim=-1)
            q_raw = _rmsnorm(q_f.reshape(B, 1, 8, d_qk_c).transpose(1, 2), w_qn)
            k_raw = _rmsnorm(k_f.reshape(B, 1, 4, d_qk_c).transpose(1, 2), w_kn)
            v_in = v_f.reshape(B, 1, 4, 128).transpose(1, 2)

            u_p = F.normalize(u_tok.reshape(B, 4, 32).float(), p=2.0, dim=-1, eps=1e-8)
            s_prev = ema_li.index_select(2, s_pidx).squeeze(2)
            nu_p = (1.0 - (u_p * s_prev).sum(dim=-1) / torch.sqrt(s_prev.pow(2).sum(dim=-1) + 1e-6)).clamp(min=0.0, max=2.0)
            ema_li.index_copy_(2, s_pidx, (gam * s_prev + (1.0 - gam) * u_p).unsqueeze(2))

            rel_p = F.relu(nu_p - tau_li)
            gsum_li.add_(rel_p)
            g_p = flr_li + (1.0 - flr_li) * torch.tanh(kap_li * rel_p)
            jb = jacb_li * torch.log(g_p.unsqueeze(-1).clamp(min=0.0) + jeps)
            keep_li.index_copy_(2, s_pidx, (g_p[:, :2] > ev_thr).unsqueeze(2))

            ct = clk_li.unsqueeze(-1)
            ang_t = ct.unsqueeze(-1) * inv_freq_c.index_select(0, t_pidx).view(1, 1, 1, -1)
            ang_h = s_hp.view(1, 1, 1, 1) * inv_freq_c.index_select(0, h_pidx).view(1, 1, 1, -1)
            ang_w = s_wp.view(1, 1, 1, 1) * inv_freq_c.index_select(0, w_pidx).view(1, 1, 1, -1)
            cos_kv = torch.cat(
                [torch.cos(ang_t), torch.cos(ang_h).expand(B, 4, 1, -1), torch.cos(ang_w).expand(B, 4, 1, -1)], dim=-1
            ).index_select(-1, m_inv_perm)
            sin_kv = torch.cat(
                [torch.sin(ang_t), torch.sin(ang_h).expand(B, 4, 1, -1), torch.sin(ang_w).expand(B, 4, 1, -1)], dim=-1
            ).index_select(-1, m_inv_perm)

            q_r = _apply_rotary_interleaved(
                q_raw[..., :d_qk_rot].view(B, 4, G_h, 1, d_qk_rot), cos_kv.unsqueeze(2), sin_kv.unsqueeze(2)
            ).reshape(B, 8, 1, d_qk_rot)
            q_rot = torch.cat([q_r, q_raw[..., d_qk_rot:]], dim=-1) * q_scale
            k_rot = torch.cat([_apply_rotary_interleaved(k_raw[..., :d_qk_rot], cos_kv, sin_kv), k_raw[..., d_qk_rot:]], dim=-1)

            bk_full = jb.float() * z_scale
            bk_hi = bk_full.to(torch.bfloat16)
            bk_lo = (bk_full - bk_hi.float()).to(torch.bfloat16)
            s_c = torch.full_like(bk_hi, s_bf16)
            k_dek = torch.stack([bk_hi, bk_lo], dim=-1)
            q_dek = torch.stack([s_c, s_c], dim=-1).unsqueeze(2).expand(B, 4, G_h, 1, 2).reshape(B, 8, 1, 2)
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
        def _post_shared(xt, o_m0, o_m1, o_r0, o_r1, w_o, w_n2, w_gu, w_d):
            ao = torch.cat([o_m0, o_m1, o_r0, o_r1], dim=2).reshape(B, 1, 1024)
            xt = xt + F.linear(ao, w_o)
            h2 = _rmsnorm(xt, w_n2)
            gate, up = F.linear(h2, w_gu).chunk(2, dim=-1)
            return xt + F.linear(F.silu(gate) * up, w_d)

        @torch.compile(fullgraph=True)
        def _emb_fn():
            return m_2ch.tok_emb(s_tok).unsqueeze(1) + s_act

        @torch.compile(fullgraph=True)
        def _head_fn(xt):
            return m_2ch.lm_head(m_2ch.final_norm(xt))[:, 0, :]

        # Pick optimal FlashDecoding splits for archive groups
        eff_ns = 1 if B >= 16 else (4 if B >= 8 else 16)

        def step_fn():
            xt = _emb_fn()
            for li in range(n_L):
                qm0, qm1, qr0, qr1, km0, vm0, km1, vm1, kr0, vr0, kr1, vr1 = _pre_2ch_nope(
                    xt, w_norm1_l[li], w_qkvu_l[li], w_qn_l[li], w_kn_l[li], gam_l[li], jeps_l[li],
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
                o_m0 = flash_attn_with_kvcache(qm0, m_ks_g[li][0], m_vs_g[li][0], cache_seqlens=s_len_m_g[li, 0], causal=False, num_splits=eff_ns)
                o_m1 = flash_attn_with_kvcache(qm1, m_ks_g[li][1], m_vs_g[li][1], cache_seqlens=s_len_m_g[li, 1], causal=False, num_splits=eff_ns)
                o_r0 = flash_attn_with_kvcache(qr0, r0_ks[li], r0_vs[li], cache_seqlens=s_len_r0_vec, causal=False, num_splits=1)
                o_r1 = flash_attn_with_kvcache(qr1, r1_ks[li], r1_vs[li], cache_seqlens=s_len_r1_vec, causal=False, num_splits=1)
                xt = _post_shared(xt, o_m0, o_m1, o_r0, o_r1, w_o_l[li], w_norm2_l[li], w_gu_l[li], w_d_l[li])
            return _head_fn(xt)

        emas_save, g_sums_save, keep_save = emas_all.clone(), g_sums_all.clone(), keep_all.clone()
        for li in range(n_L):
            for hk in range(2):
                s_w_mem_g[li, hk, 0] = m_caps_g[li][hk] - 1
                s_len_m_g[li, hk].fill_(m_base_g[li][hk] + 1)
        s_w_r0.fill_(r0_prev * P)
        s_w_r1.fill_(r1_prev * P)
        s_len_r0_vec.fill_(r0_prev * P + 1)
        s_len_r1_vec.fill_(r1_prev * P + 1)

        s_stream = torch.cuda.Stream()
        s_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_stream):
            for _ in range(3):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = step_fn()
        torch.cuda.current_stream().wait_stream(s_stream)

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
        next_tok = full_tok[:, pf * P] if forced_full is not None else torch.multinomial(
            torch.softmax(last_lg.float() / 0.85, dim=-1), num_samples=1, generator=gen_rng
        ).squeeze(-1)

        frame_ms_list, compact_ms_list, logits_log = [], [], []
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
                pos = f * P + p
                pred_f = min(f + (1 if p == P - 1 else 0), act_emb_full.shape[1] - 1)
                s_tok.copy_(full_tok[:, pos] if forced_full is not None else next_tok)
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
                if collect_lg:
                    logits_log.append(s_logits.float().cpu().clone())
                if forced_full is None:
                    next_tok = torch.multinomial(torch.softmax(s_logits.float() / 0.85, dim=-1), num_samples=1, generator=gen_rng).squeeze(-1)

            ec0, ec1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ec0.record()
            keep_r0 = min(r0_prev + 1, r0_wf - 1)
            if keep_r0 > 0:
                tot_r0 = (r0_prev + 1) * P
                for li in range(n_L):
                    r0_ks[li][:, : keep_r0 * P] = r0_ks[li][:, tot_r0 - keep_r0 * P : tot_r0].clone()
                    r0_vs[li][:, : keep_r0 * P] = r0_vs[li][:, tot_r0 - keep_r0 * P : tot_r0].clone()
            r0_prev = keep_r0
            keep_r1 = min(r1_prev + 1, r1_wf - 1)
            if keep_r1 > 0:
                tot_r1 = (r1_prev + 1) * P
                for li in range(n_L):
                    r1_ks[li][:, : keep_r1 * P] = r1_ks[li][:, tot_r1 - keep_r1 * P : tot_r1].clone()
                    r1_vs[li][:, : keep_r1 * P] = r1_vs[li][:, tot_r1 - keep_r1 * P : tot_r1].clone()
            r1_prev = keep_r1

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
                    idx_exp = safe_dst.unsqueeze(-1).expand(-1, -1, 128)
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
        decode_peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        mean_arch_live = float(l_archs_all.float().mean().item())
        live_kv_pct = 100.0 * (mean_arch_live * 2.0 + float(4 * P)) / (4.0 * float((pf + gf) * P))
        del cg, m_ks_g, m_vs_g, r0_ks, r0_vs, r1_ks, r1_vs
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "B": B,
            "pf": pf,
            "gf": gf,
            "ev_thr": ev_thr,
            "sentinel_idx": sent_idx,
            "prefill_ms": round(prefill_ms, 1),
            "decode_ms_per_frame_median": round(float(np.median(frame_ms_list)), 2),
            "compact_ms_per_frame_median": round(float(np.median(compact_ms_list)), 2),
            "decode_peak_mb": round(decode_peak_mb, 1),
            "live_kv_pct": round(live_kv_pct, 2),
            "overflow_clamps": overflow_clamps,
            "logits": logits_log if collect_lg else None,
        }

    # Mandatory 128-step B=2 frame-boundary parity gate vs reference VideoWorldModel.decode_step_compacted!
    pr_p, ab_p, full_p = _make_stream(2, 16, 2)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, ref_cache = m_2ch.prefill_compacted_cache(
            pr_p, prompt_frames=16, grid_hw=(8, 8), evict_gate_threshold=0.05,
            evict_protect_recent_frames=0, prefill_chunk_frames=16, gen_frames_hint=2, action_cond=ab_p,
        )
        ref_lgs = []
        for f in (16, 17):
            for p in range(64):
                ref_lgs.append(m_2ch.decode_step_compacted(full_p[:, f * 64 + p], f=f, p=p, cache=ref_cache).float().cpu())
    cg_par = _run_2ch_cg(2, 16, 2, ev_thr=0.05, forced_full=full_p, collect_lg=True)
    ref_t = torch.stack(ref_lgs, dim=0)
    cg_t = torch.stack(cg_par["logits"], dim=0)
    diffs = (ref_t - cg_t).abs()
    top1_match = float((ref_t.argmax(dim=-1) == cg_t.argmax(dim=-1)).float().mean().item()) * 100.0
    parity_2ch = {
        "steps_checked": 128,
        "B": 2,
        "max_abs_logit_diff": round(float(diffs.max().item()), 4),
        "mean_abs_logit_diff": round(float(diffs.mean().item()), 4),
        "p99_abs_logit_diff": round(float(torch.quantile(diffs.flatten(), 0.99).item()), 4),
        "top1_match_pct": round(top1_match, 2),
        "overflow_clamps": cg_par["overflow_clamps"],
        "passed_99pct": bool(top1_match >= 99.0 and cg_par["overflow_clamps"] == 0),
    }
    print(f"[16B 2ch-NoPE CUDAGraph Parity] {parity_2ch}", flush=True)
    assert parity_2ch["passed_99pct"], f"2ch-NoPE CUDAGraph parity gate FAILED: {parity_2ch}"

    # Streaming sweep at pf=1024, gf=16 across B in {1, 8, 16, 32}
    stream_rows = []
    for B_s in (1, 8, 16, 32):
        r = _run_2ch_cg(B_s, 1024, 16, ev_thr=0.05, forced_full=None, collect_lg=False)
        r.pop("logits", None)
        stream_rows.append(r)
        print(
            f"  [16B 197M 2ch-NoPE CG] B={B_s:2d} pf=1024 gf=16 | {r['decode_ms_per_frame_median']:6.2f} ms/f "
            f"(compact={r['compact_ms_per_frame_median']:4.2f} ms/f) | decPk={r['decode_peak_mb']:7.1f} MB | "
            f"liveKV={r['live_kv_pct']:5.2f}% | clamps={r['overflow_clamps']}",
            flush=True,
        )

    elapsed = round(time.time() - t0, 1)
    return {
        "experiment": "stage16b_timing_and_2ch_cudagraph_h100",
        "same_container_82m_training_timing": timing_rows,
        "cudagraph_197m_2ch_nope_parity": parity_2ch,
        "cudagraph_197m_2ch_nope_streaming_pf1024_gf16": stream_rows,
        "elapsed_s": elapsed,
        "est_cost_usd": round((elapsed / 3600.0) * H100_RATE_PER_HR, 4),
    }


@app.local_entrypoint()
def main(part: str = "stage16a_nope", seeds: str = "42,101,202", steps: int = 3000) -> None:
    import numpy as np

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_list = [int(x.strip()) for x in seeds.split(",") if x.strip()]

    if part in ("all", "stage16a_nope"):
        per_seed = list(train_and_eval_stage16a_seed.map(seed_list, kwargs={"steps": steps}))

        def _m(path_fn) -> float:
            return round(float(np.mean([path_fn(r) for r in per_seed])), 4)

        summary = {
            "arm": "event_evict_2ch_nope_2tier_w4",
            "seeds": seed_list,
            "n_params": per_seed[0]["train"]["n_params"],
            "train_s_mean": round(float(np.mean([r["train"]["train_s"] for r in per_seed])), 1),
            "tf_dense": {k: _m(lambda r, k_=k: r["tf_dense"][k_]) for k in per_seed[0]["tf_dense"]},
            "swap128_dense": {
                "delta_swap_mean": _m(lambda r: r["swap128_dense"]["delta_swap_mean"]),
                "directional_sensitivity": _m(lambda r: r["swap128_dense"]["directional_sensitivity"]),
                "preference_reversal_rate": _m(lambda r: r["swap128_dense"]["preference_reversal_rate"]),
            },
            "swap128_evict_tau0005": {
                "delta_swap_mean": _m(lambda r: r["swap128_evict_tau0005"]["delta_swap_mean"]),
                "directional_sensitivity": _m(lambda r: r["swap128_evict_tau0005"]["directional_sensitivity"]),
                "preference_reversal_rate": _m(lambda r: r["swap128_evict_tau0005"]["preference_reversal_rate"]),
            },
            "swap128_evict_tau005": {
                "delta_swap_mean": _m(lambda r: r["swap128_evict_tau005"]["delta_swap_mean"]),
                "directional_sensitivity": _m(lambda r: r["swap128_evict_tau005"]["directional_sensitivity"]),
                "preference_reversal_rate": _m(lambda r: r["swap128_evict_tau005"]["preference_reversal_rate"]),
            },
            "tf_144f_evict_tau0005": {
                k: _m(lambda r, k_=k: r["tf_144f_evict_tau0005"][k_]) for k in ("ov", "ret", "distant_only_reexp", "kl")
            },
            "tf_144f_evict_tau005": {
                k: _m(lambda r, k_=k: r["tf_144f_evict_tau005"][k_]) for k in ("ov", "ret", "distant_only_reexp", "kl")
            },
            "alpha_fullgrid_144f_tau0005_p50": _m(lambda r: r["alpha_fullgrid_144f_tau0005"]["alpha_p50"]),
            "alpha_fullgrid_144f_tau0005_p95": _m(lambda r: r["alpha_fullgrid_144f_tau0005"]["alpha_p95"]),
            "exact_pause64_dense": {
                "fvd_r2plus1d18": round(float(np.mean([r["exact_pause64_dense"]["fvd_r2plus1d18"] for r in per_seed])), 2),
                "fvd_i3d": round(float(np.mean([r["exact_pause64_dense"]["fvd_i3d"] for r in per_seed])), 2),
                "psnr": round(float(np.mean([r["exact_pause64_dense"]["psnr"] for r in per_seed])), 3),
                "dir_cos": _m(lambda r: r["exact_pause64_dense"]["raft_flow"]["dir_cos"]),
                "dir_acc_60deg": _m(lambda r: r["exact_pause64_dense"]["raft_flow"]["dir_acc_60deg"]),
                "epe_motion": _m(lambda r: r["exact_pause64_dense"]["raft_flow"]["epe_motion"]),
                "exact_freeze_cnt_sum": int(sum(r["exact_pause64_dense"]["exact_freeze_cnt"] for r in per_seed)),
            },
            "jittered_pause64_dense": {
                "fvd_r2plus1d18": round(float(np.mean([r["jittered_pause64_dense"]["fvd_r2plus1d18"] for r in per_seed])), 2),
                "fvd_i3d": round(float(np.mean([r["jittered_pause64_dense"]["fvd_i3d"] for r in per_seed])), 2),
                "psnr": round(float(np.mean([r["jittered_pause64_dense"]["psnr"] for r in per_seed])), 3),
                "dir_cos": _m(lambda r: r["jittered_pause64_dense"]["raft_flow"]["dir_cos"]),
                "epe_motion": _m(lambda r: r["jittered_pause64_dense"]["raft_flow"]["epe_motion"]),
                "mag_ratio": _m(lambda r: r["jittered_pause64_dense"]["raft_flow"]["mag_ratio"]),
                "exact_freeze_cnt_sum": int(sum(r["jittered_pause64_dense"]["exact_freeze_cnt"] for r in per_seed)),
            },
            "natural_pause_dense": {
                "fvd_r2plus1d18": round(float(np.mean([r["natural_pause_dense"]["fvd_r2plus1d18"] for r in per_seed])), 2),
                "fvd_i3d": round(float(np.mean([r["natural_pause_dense"]["fvd_i3d"] for r in per_seed])), 2),
                "psnr": round(float(np.mean([r["natural_pause_dense"]["psnr"] for r in per_seed])), 3),
                "dir_cos": _m(lambda r: r["natural_pause_dense"]["raft_flow"]["dir_cos"]),
                "epe_motion": _m(lambda r: r["natural_pause_dense"]["raft_flow"]["epe_motion"]),
            },
            "exact_pause64_evict_tau005": {
                "fvd_r2plus1d18": round(float(np.mean([r["exact_pause64_evict_tau005"]["fvd_r2plus1d18"] for r in per_seed])), 2),
                "fvd_i3d": round(float(np.mean([r["exact_pause64_evict_tau005"]["fvd_i3d"] for r in per_seed])), 2),
                "dir_cos": _m(lambda r: r["exact_pause64_evict_tau005"]["raft_flow"]["dir_cos"]),
                "kv_ret_pct": round(100.0 * float(np.mean([r["exact_pause64_evict_tau005"]["kv_retention_frac"] for r in per_seed])), 2),
            },
            "jittered_pause64_evict_tau005": {
                "fvd_r2plus1d18": round(float(np.mean([r["jittered_pause64_evict_tau005"]["fvd_r2plus1d18"] for r in per_seed])), 2),
                "fvd_i3d": round(float(np.mean([r["jittered_pause64_evict_tau005"]["fvd_i3d"] for r in per_seed])), 2),
                "dir_cos": _m(lambda r: r["jittered_pause64_evict_tau005"]["raft_flow"]["dir_cos"]),
                "kv_ret_pct": round(100.0 * float(np.mean([r["jittered_pause64_evict_tau005"]["kv_retention_frac"] for r in per_seed])), 2),
            },
            "natural_pause_evict_tau005": {
                "fvd_r2plus1d18": round(float(np.mean([r["natural_pause_evict_tau005"]["fvd_r2plus1d18"] for r in per_seed])), 2),
                "fvd_i3d": round(float(np.mean([r["natural_pause_evict_tau005"]["fvd_i3d"] for r in per_seed])), 2),
                "psnr": round(float(np.mean([r["natural_pause_evict_tau005"]["psnr"] for r in per_seed])), 3),
                "dir_cos": _m(lambda r: r["natural_pause_evict_tau005"]["raft_flow"]["dir_cos"]),
                "kv_ret_pct": round(100.0 * float(np.mean([r["natural_pause_evict_tau005"]["kv_retention_frac"] for r in per_seed])), 2),
            },
            "static_neg_ctrl_dense_same_frac": _m(lambda r: r["static_neg_ctrl_dense"]["mean_same_frac"]),
            "static_neg_ctrl_evict_same_frac": _m(lambda r: r["static_neg_ctrl_evict_tau005"]["mean_same_frac"]),
            "static_neg_ctrl_dense_spurious": _m(lambda r: r["static_neg_ctrl_dense"]["spurious_move_frac"]),
            "total_est_cost_usd": round(sum(r["est_cost_usd"] for r in per_seed), 4),
            "per_seed": per_seed,
        }
        out_p = out_dir / "stage16a_event_evict_2ch_nope_3seed.json"
        out_p.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Saved {out_p} (~${summary['total_est_cost_usd']:.3f})")

    if part in ("all", "stage16b_systems"):
        res_b = bench_stage16b_systems_h100.remote()
        out_b = out_dir / "stage16b_timing_and_2ch_cudagraph_h100.json"
        out_b.write_text(json.dumps(res_b, indent=2) + "\n")
        print(f"Saved {out_b} ({res_b['elapsed_s']}s, ~${res_b['est_cost_usd']:.3f})")
