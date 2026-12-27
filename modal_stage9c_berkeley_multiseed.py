"""Stage 9C (Est $1.85, Cap $2.40 H100): `berkeley_rpt` Moving Wrist-Camera 3-Seed Closure + 3-Seed Rollout CIs!

Pre-registered in `PREREG_STAGE9_PHASE3_SCALING_AND_HIGHRES.md` Section 1:
  - Exact Stage 5 corpus (`/vol/stage5_berkeley_rpt_vq8x8_v1/`), identical `eval_rng=2026` clip selection so
    `seeds {101, 202}` combine 1:1 with `results/stage5_berkeley_rpt_s1400.json` (`seed=42`).
  - Trains `seeds {101, 202}` x 4 core `30.2M` arms (`standard_mrope_w2ruler`, `standard_mrope_2tier_w4`,
    `naive_helical_mean_rot`, `jacobian_helical_2tier_w4`), `1,400` steps compiled + FlexAttention,
    `B=32, micro_bs=16, lr_max=6e-4`, canonical `eps_anneal=0.20*steps=280`, finite-grad guard, best-val every 100 st.
  - Strict 16-clip vs 48-clip subset hygiene: reports BOTH 48-clip dense AND matched 16-clip dense alongside
    16-clip `evict144` / `sink2_w22_144f`.
  - Runs full 3-seed (`{42, 101, 202}`) `long_120to128` closed-loop RGB rollouts (`n=16` eps x 3 seeds, `T=0.85, p=0.90`)
    across `copy_last_frame`, 4 dense arms, `2tier_w4+Sink(2)+W(22)`, `jac_2tier_evict_tau005`, & `tau0005`!

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run --detach modal_stage9c_berkeley_multiseed.py
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage9c-berkeley-3seed"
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
    )
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)


@app.function(
    image=train_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def train_one_berkeley_30m(
    arm: str,
    seed: int,
    steps: int = 1400,
    batch_size: int = 32,
    micro_bs: int = 16,
    lr_max: float = 6e-4,
    lr_min: float = 6e-5,
) -> Dict[str, Any]:
    """Train & evaluate ONE `(arm, seed)` `30.2M` `berkeley_rpt` model (parallelizable via `.starmap`)."""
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

    data_dir = Path("/vol/stage5_berkeley_rpt_vq8x8_v1")
    ckpt_dir = Path("/vol/stage5_berkeley_rpt_wm30m_v1")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    episodes = index["episodes"]
    train_stride = 3
    min_tr_span = (24 - 1) * train_stride + 1
    train_eps = [e for e in episodes if (not e["is_val"]) and e["length"] >= min_tr_span]
    val_eps_tr = [e for e in episodes if e["is_val"] and e["length"] >= min_tr_span]
    val_eps_160 = [e for e in episodes if e["is_val"] and e["length"] >= 160]

    # Exact bit-identical Stage 5 `eval_rng=2026` clip selection!
    eval_rng = np.random.default_rng(2026)

    def _build_eval_clips(ep_list: List[Dict[str, Any]], n_clips: int, n_frames: int, stride: int) -> torch.Tensor:
        span = (n_frames - 1) * stride + 1
        n_use = min(n_clips, len(ep_list))
        perm = eval_rng.permutation(len(ep_list))
        out = torch.empty((n_use, n_frames * 64), dtype=torch.long)
        for i in range(n_use):
            e = ep_list[int(perm[i])]
            out[i] = all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1).to(torch.long)
        return out

    clips_id24 = _build_eval_clips(val_eps_tr, 64, 24, train_stride)
    clips_fps72 = _build_eval_clips(val_eps_160, 64, 72, 1)
    clips_long144 = _build_eval_clips(val_eps_160, 48, 144, 1)
    clips_pause88 = torch.cat(
        [clips_id24[:, : 12 * 64], clips_id24[:, 11 * 64 : 12 * 64].repeat(1, 64), clips_id24[:, 12 * 64 : 24 * 64]],
        dim=1,
    )
    mid144, non144 = strict_mid_reexp_mask(clips_long144, n_frames=144, patches_per_frame=64, min_gap=24, exclude_sink_frames=2)

    @torch.no_grad()
    def _compute_ce(
        m: VideoWorldModel,
        clips: torch.Tensor,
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
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, diags = m(
                    xb, n_frames=n_frames, grid_hw=(8, 8), return_diagnostics=True,
                    sink_window_frames=sink_window_frames,
                    evict_gate_threshold=evict_gate_threshold,
                    evict_protect_recent_frames=evict_protect_recent_frames,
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
        arm=arm, vocab_size=8192, n_layers=8, d_model=512, n_heads=8, n_kv_heads=4,
        d_head=64, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean", ruler_window_frames=2,
    ).to(device)
    n_params = model.count_parameters()
    is_hel = arm in ("naive_helical_mean_rot", "jacobian_helical_2tier_w4")
    is_jac = arm.startswith("jacobian_")
    ckpt_path = ckpt_dir / f"{arm}_s{steps}_seed{seed}.pt"
    eval_cache = ckpt_dir / f"{arm}_s{steps}_seed{seed}_stage9c_eval.json"

    reused_ok = False
    n_skipped_nan = 0
    if ckpt_path.exists():
        st_ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd_ck = st_ck["model"] if "model" in st_ck else st_ck
        dff_ck = VideoWorldModel.infer_dff_from_state_dict(sd_ck)
        if dff_ck != int(model.blocks[0].mlp.w_down.weight.shape[1]):
            model = VideoWorldModel(
                arm=arm, vocab_size=8192, n_layers=8, d_model=512, n_heads=8, n_kv_heads=4,
                d_head=64, d_ff=dff_ck, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean", ruler_window_frames=2,
            ).to(device)
            n_params = model.count_parameters()
        if all(bool(torch.isfinite(v).all().item()) for v in sd_ck.values()):
            model.load_state_dict(sd_ck)
            if is_jac:
                model.set_jacobian_eps(1e-4)
            train_s = float(st_ck.get("train_s", 0.0)) if isinstance(st_ck, dict) else 0.0
            best_step = int(st_ck.get("best_step", steps)) if isinstance(st_ck, dict) else steps
            reused_ok = True
            print(f"[Stage 9C] Reused cached {ckpt_path.name} (best@{best_step})", flush=True)

    if reused_ok and eval_cache.exists():
        return json.loads(eval_cache.read_text())

    if not reused_ok:
        print(f"[Stage 9C] Training 30.2M berkeley_rpt {arm} seed={seed} ({n_params/1e6:.2f}M)...", flush=True)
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
        rng_tr = np.random.default_rng(1000 + 31 * seed)
        tr_w = np.array([e["length"] - min_tr_span + 1 for e in train_eps], dtype=np.float64)
        tr_w /= tr_w.sum()

        def _sample_batch(bs: int) -> torch.Tensor:
            ch = rng_tr.choice(len(train_eps), size=bs, replace=True, p=tr_w)
            rows = []
            for ci in ch:
                e = train_eps[int(ci)]
                st_f = int(rng_tr.integers(0, e["length"] - min_tr_span + 1))
                rows.append(all_tokens[e["offset"] + st_f : e["offset"] + st_f + min_tr_span : train_stride].reshape(-1))
            return torch.stack(rows, dim=0).to(device=device, dtype=torch.long)

        grad_accum = batch_size // micro_bs
        warmup_st = max(40, steps // 10)
        eps_ann_st = max(40, steps // 5)  # canonical 20% = 280 steps
        best_val, best_step, best_sd = 1e9, 0, None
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
                xb = _sample_batch(micro_bs)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, _ = run_m(xb, n_frames=24, grid_hw=(8, 8))
                    loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1)) / float(grad_accum)
                loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(grad_norm):
                opt.step()
            else:
                n_skipped_nan += 1
                opt.zero_grad(set_to_none=True)

            if step % 100 == 0 or step == steps:
                ce_v, _, _ = _compute_ce(model, clips_id24, 24, eval_bs=16)
                v_ov = _sum_ce(ce_v, clips_id24, 1, 24)["ov"]
                if (not is_jac or step >= eps_ann_st) and v_ov < best_val:
                    best_val = v_ov
                    best_step = step
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if step % 350 == 0 or step == steps:
                    print(f"  [9C {arm:24s} s{seed}] step {step:4d}/{steps} | val={v_ov:.4f} (best={best_val:.4f}@{best_step}) | {time.time()-t_tr0:.1f}s", flush=True)

        train_s = time.time() - t_tr0
        if best_sd is not None:
            model.load_state_dict(best_sd)
        if is_jac:
            model.set_jacobian_eps(1e-4)
        torch.save(
            {"model": model.state_dict(), "best_val": best_val, "best_step": best_step, "train_s": train_s, "n_params": n_params, "n_skipped_nan": n_skipped_nan},
            ckpt_path,
        )
        vol.commit()
        del run_m, opt

    # Full canonical Evals A-E (strict 16-vs-48 subset hygiene!)
    ce_id, _, _ = _compute_ce(model, clips_id24, 24, eval_bs=16)
    ce_fps, _, _ = _compute_ce(model, clips_fps72, 72, eval_bs=8)
    ce_144, _, _ = _compute_ce(model, clips_long144, 144, eval_bs=4)
    ce_p88, _, _ = _compute_ce(model, clips_pause88, 88, eval_bs=8)

    ce_144_f = torch.zeros((clips_long144.shape[0], 144, 64), dtype=torch.float32)
    ce_144_f.view(clips_long144.shape[0], -1)[:, 1:] = ce_144
    unp_post_ch = _sum_ce(ce_id, clips_id24, 12, 24)["ch"]
    p_f76 = _sum_ce(ce_p88, clips_pause88, 76, 77)
    p_post = _sum_ce(ce_p88, clips_pause88, 76, 88)

    rec: Dict[str, Any] = {
        "arm": arm,
        "seed": seed,
        "n_params": n_params,
        "best_step": best_step,
        "n_skipped_nan": n_skipped_nan,
        "train_s": round(train_s, 1),
        "id24_f1_24": _sum_ce(ce_id, clips_id24, 1, 24),
        "fps3x_f48_72": _sum_ce(ce_fps, clips_fps72, 48, 72),
        "long144_f96_144": _sum_ce(ce_144, clips_long144, 96, 144),
        "long144_mid_reexp_24plus": round(float(ce_144_f[mid144].mean().item()), 4),
        "long144_non_reexp_ch": round(float(ce_144_f[non144].mean().item()), 4),
        # Matched 16-clip dense anchor (Gate #9 16-vs-48 subset hygiene!)
        "sub16_dense_144f": {
            "f96_144": _sum_ce(ce_144[:16], clips_long144[:16], 96, 144),
            "mid_reexp_24plus": round(float(ce_144_f[:16][mid144[:16]].mean().item()), 4),
        },
        "pause64_f76_ch": p_f76["ch"],
        "pause64_post_ch": p_post["ch"],
        "pause64_dall_post_ch": round(p_post["ch"] - unp_post_ch, 4),
    }

    sub144, sub_p = clips_long144[:16], clips_pause88[:16]
    if is_hel:
        wp = 0 if is_jac else 4
        _, _, lp_r144 = _compute_ce(model, sub144, 144, eval_bs=4, return_logprobs_slice=(96, 144))
        ce_ev144, ret144, lp_ev144 = _compute_ce(
            model, sub144, 144, eval_bs=4, evict_gate_threshold=0.05, evict_protect_recent_frames=wp, return_logprobs_slice=(96, 144)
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
                model, sub144, 144, eval_bs=4, evict_gate_threshold=0.005, evict_protect_recent_frames=0, return_logprobs_slice=(96, 144)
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
        _, _, lp_rp = _compute_ce(model, sub_p, 88, eval_bs=4, return_logprobs_slice=(76, 88))
        ce_evp, retp, lp_evp = _compute_ce(
            model, sub_p, 88, eval_bs=4, evict_gate_threshold=0.05, evict_protect_recent_frames=wp, return_logprobs_slice=(76, 88)
        )
        assert lp_rp is not None and lp_evp is not None
        rec["evict_pause64_tau005"] = {
            "evict_pct": round((1.0 - retp) * 100.0, 2),
            "f76_ch": _sum_ce(ce_evp, sub_p, 76, 77)["ch"],
            "post_ch": _sum_ce(ce_evp, sub_p, 76, 88)["ch"],
            "kl": _kl(lp_rp, lp_evp),
        }
    else:
        ce_sw, ret_sw, _ = _compute_ce(model, sub144, 144, eval_bs=4, sink_window_frames=(2, 22))
        ce_sw_f = torch.zeros((16, 144, 64), dtype=torch.float32)
        ce_sw_f.view(16, -1)[:, 1:] = ce_sw
        rec["sink2_w22_144f"] = {
            "kv_retention_frac": round(ret_sw, 4),
            "f96_144": _sum_ce(ce_sw, sub144, 96, 144),
            "mid_reexp_24plus": round(float(ce_sw_f[mid144[:16]].mean().item()), 4),
        }
        ce_psw, ret_psw, _ = _compute_ce(model, sub_p, 88, eval_bs=4, sink_window_frames=(2, 22))
        rec["sink2_w22_pause64"] = {
            "kv_retention_frac": round(ret_psw, 4),
            "f76_ch": _sum_ce(ce_psw, sub_p, 76, 77)["ch"],
            "post_ch": _sum_ce(ce_psw, sub_p, 76, 88)["ch"],
        }

    elapsed_s = time.time() - t0
    rec["elapsed_s"] = round(elapsed_s, 1)
    rec["est_cost_usd"] = round(elapsed_s / 3600.0 * H100_RATE_PER_HR, 3)
    eval_cache.write_text(json.dumps(rec, indent=2))
    vol.commit()
    print(
        f"[Stage 9C DONE {arm:24s} s{seed}] ID={rec['id24_f1_24']['ov']:.4f} | "
        f"FPS3x={rec['fps3x_f48_72']['ov']:.4f}/{rec['fps3x_f48_72']['ch']:.4f} | "
        f"144f={rec['long144_f96_144']['ov']:.4f}/{rec['long144_f96_144']['ch']:.4f} Mid={rec['long144_mid_reexp_24plus']:.4f} | "
        f"P64={rec['pause64_f76_ch']:.4f} dall={rec['pause64_dall_post_ch']:+.4f} | ${rec['est_cost_usd']:.3f}",
        flush=True,
    )
    return rec


@app.function(
    image=eval_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def eval_berkeley_3seed_rollouts(steps: int = 1400) -> Dict[str, Any]:
    """Full 3-seed (`{42, 101, 202}`) `berkeley_rpt` `long_120to128` closed-loop rollout CIs (`n=16` eps/seed)."""
    import gc
    import sys

    import lpips
    import numpy as np
    import torch
    from diffusers import VQModel

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.video_wm import VideoWorldModel, gaussian_ssim_11x11, sobel_sharpness

    t0 = time.time()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["TORCH_HOME"] = "/vol/torch_cache"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    mgqa.USE_FLEX_ATTENTION = True
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()

    data_dir = Path("/vol/stage5_berkeley_rpt_vq8x8_v1")
    ckpt_dir = Path("/vol/stage5_berkeley_rpt_wm30m_v1")
    index = json.loads((data_dir / "index.json").read_text())
    all_tok = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    val160 = [e for e in index["episodes"] if e["is_val"] and e["length"] >= 160]
    rng_b = np.random.default_rng(2026)
    eps16 = [val160[int(i)] for i in rng_b.permutation(len(val160))[:16]]
    gt_seq = torch.stack([all_tok[e["offset"] : e["offset"] + 128].reshape(-1) for e in eps16], dim=0).to(torch.long)

    vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()
    vq_emb_dim = int(vq.quantize.embedding.weight.shape[1])
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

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

    gt_rgb = _decode(gt_seq[:, 120 * 64 :].view(16, 8, 64))
    gt_prev = _decode(gt_seq[:, 119 * 64 : 120 * 64].view(16, 1, 64))
    pix_diff = (gt_rgb - gt_prev).abs().mean(dim=2, keepdim=True)
    mot_m = (pix_diff > 0.05).expand_as(gt_rgb)
    sob_gt = float(sobel_sharpness(gt_rgb).mean().item())

    def _score(gen_t: torch.Tensor) -> Dict[str, Any]:
        pred_rgb = _decode(gen_t)
        sq = (pred_rgb - gt_rgb).pow(2)
        psnr_ep = (-10.0 * torch.log10(sq.mean(dim=(2, 3, 4)).clamp(min=1e-8))).mean(dim=1)
        ssim_ep = gaussian_ssim_11x11(pred_rgb, gt_rgb).mean(dim=1)
        lp_ep = _lpips(pred_rgb, gt_rgb).mean(dim=1)
        mse_mot = float(sq[mot_m].mean().clamp(min=1e-8).item()) if mot_m.any() else 1e-8
        return {
            "psnr": round(float(psnr_ep.mean().item()), 3),
            "psnr_motion": round(float(-10.0 * math.log10(mse_mot)), 3),
            "ssim11": round(float(ssim_ep.mean().item()), 4),
            "lpips": round(float(lp_ep.mean().item()), 4),
            "sobel_ratio_vs_gt": round(float(sobel_sharpness(pred_rgb).mean().item()) / max(sob_gt, 1e-6), 4),
            "psnr_ep": [round(float(v), 3) for v in psnr_ep.tolist()],
            "ssim11_ep": [round(float(v), 4) for v in ssim_ep.tolist()],
            "lpips_ep": [round(float(v), 4) for v in lp_ep.tolist()],
        }

    copy_t = gt_seq[:, 119 * 64 : 120 * 64].view(16, 1, 64).repeat(1, 8, 1)
    res: Dict[str, Any] = {"copy_last_frame": _score(copy_t), "by_seed": {}}
    specs = [
        ("standard_mrope_w2ruler", "standard_mrope_w2ruler", None, None),
        ("standard_mrope_2tier_w4", "standard_mrope_2tier_w4", None, None),
        ("standard_mrope_2tier_w4_sink2_w22", "standard_mrope_2tier_w4", (2, 22), None),
        ("naive_helical_mean_rot", "naive_helical_mean_rot", None, None),
        ("jacobian_helical_2tier_w4", "jacobian_helical_2tier_w4", None, None),
        ("jacobian_2tier_evict_tau005", "jacobian_helical_2tier_w4", None, 0.05),
        ("jacobian_2tier_evict_tau0005", "jacobian_helical_2tier_w4", None, 0.005),
    ]

    pr = gt_seq[:, : 120 * 64].to(device=device, dtype=torch.long)
    for seed in (42, 101, 202):
        res["by_seed"][str(seed)] = {}
        loaded_arm: Optional[str] = None
        cur_m: Optional[VideoWorldModel] = None
        for label, ck_arm, sw, ev in specs:
            if loaded_arm != ck_arm:
                if cur_m is not None:
                    del cur_m
                    gc.collect()
                    torch.cuda.empty_cache()
                ck = torch.load(ckpt_dir / f"{ck_arm}_s{steps}_seed{seed}.pt", map_location="cpu", weights_only=False)
                sd = ck["model"] if "model" in ck else ck
                dff = VideoWorldModel.infer_dff_from_state_dict(sd)
                cur_m = VideoWorldModel(
                    arm=ck_arm, vocab_size=8192, n_layers=8, d_model=512, n_heads=8, n_kv_heads=4,
                    d_head=64, d_ff=dff, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean", ruler_window_frames=2,
                )
                cur_m.load_state_dict(sd)
                if ck_arm.startswith("jacobian_"):
                    cur_m.set_jacobian_eps(1e-4)
                cur_m = cur_m.to(device=device, dtype=torch.bfloat16).eval()
                loaded_arm = ck_arm
            assert cur_m is not None
            ep_seeds = [3000 + 100 * seed + i for i in range(16)]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                g_t, _, st = cur_m.generate_frames_compacted(
                    pr, prompt_frames=120, gen_frames=8, grid_hw=(8, 8),
                    sink_window_frames=sw, evict_gate_threshold=ev, evict_protect_recent_frames=0,
                    prefill_chunk_frames=32, temperature=0.85, top_p=0.90, episode_seeds=ep_seeds, return_stats=True,
                )
            sc = _score(g_t.cpu())
            sc["kv_retention_frac"] = round(float(st["kv_retention_frac"]), 4)
            res["by_seed"][str(seed)][label] = sc
            print(
                f"  [9C Rollout s{seed:3d} {label:33s}] PSNR={sc['psnr']:.2f} Mot={sc['psnr_motion']:.2f} "
                f"SSIM11={sc['ssim11']:.4f} LPIPS={sc['lpips']:.4f} ret={sc['kv_retention_frac']*100:.1f}%",
                flush=True,
            )
        if cur_m is not None:
            del cur_m
            gc.collect()
            torch.cuda.empty_cache()

    elapsed_s = time.time() - t0
    est_cost = elapsed_s / 3600.0 * H100_RATE_PER_HR
    res["elapsed_s"] = round(elapsed_s, 1)
    res["est_cost_usd"] = round(est_cost, 3)
    print(f"[Stage 9C Rollouts DONE] {elapsed_s:.1f}s (~${est_cost:.3f})", flush=True)
    return res


@app.local_entrypoint()
def main() -> None:
    jobs: List[Tuple[str, int]] = [
        ("standard_mrope_w2ruler", 42),
        ("standard_mrope_2tier_w4", 42),
        ("naive_helical_mean_rot", 42),
        ("jacobian_helical_2tier_w4", 42),
        ("standard_mrope_w2ruler", 101),
        ("standard_mrope_w2ruler", 202),
        ("standard_mrope_2tier_w4", 101),
        ("standard_mrope_2tier_w4", 202),
        ("naive_helical_mean_rot", 101),
        ("naive_helical_mean_rot", 202),
        ("jacobian_helical_2tier_w4", 101),
        ("jacobian_helical_2tier_w4", 202),
    ]
    all_runs: List[Dict[str, Any]] = []
    # Run in parallel batches of 4 H100s (seed=42 cached -> instant eval, 8 new seeds in 2 fast batches!)
    for s in range(0, len(jobs), 4):
        batch = jobs[s : s + 4]
        print(f"Launching Stage 9C parallel batch: {batch}", flush=True)
        for r in train_one_berkeley_30m.starmap(batch):
            all_runs.append(r)

    rollout_res = eval_berkeley_3seed_rollouts.remote()
    tot_cost = round(sum(r["est_cost_usd"] for r in all_runs) + float(rollout_res["est_cost_usd"]), 3)
    out = {"train_runs": all_runs, "rollouts_3seed": rollout_res, "total_est_cost_usd": tot_cost}
    out_p = Path("results/stage9c_berkeley_3seed.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p} | total_cost=${tot_cost}")
