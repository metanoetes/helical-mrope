"""Stage 6 Camera-Ready DROID 82M Closure (Patches 1 + 2 from `PREREG_STAGE6_FINAL_CLOSURE.md`).

Patch 1 (`~$1.35`):
  - Train `81.81M standard_mrope_2tier_w4` (`hk=2: W=4, hk=3: W=2`) on DROID for 2,100 steps
    (100% identical data, hyperparams, seed=42, and best-val protocol to Stage 4B!).
  - Run full Evals A-E on `standard_mrope_2tier_w4` + evaluate `Pause64 Sink(2)+W(22)` on ALL 3 cached
    `82M` baselines (`standard_mrope_w2ruler`, `hope_hybrid_t_w2ruler`, `standard_mrope_2tier_w4`).

Patch 2 (`~$1.05`):
  - Re-run Stage 4D closed-loop AR rollouts (`n=16` held-out episodes, `greedy` + `sampled T=0.85, p=0.90`
    + `copy_last_frame`) across ALL 8 specs:
      1. standard_mrope_w2ruler
      2. standard_mrope_w2ruler_sink2_w22
      3. standard_mrope_2tier_w4
      4. standard_mrope_2tier_w4_sink2_w22
      5. hope_hybrid_t_w2ruler
      6. naive_helical_mean_rot
      7. jacobian_helical_2tier_w4
      8. jacobian_2tier_evict_tau005 (89% sparse KV)
  - Canonical `11x11` Gaussian-windowed SSIM (`sigma=1.5`), real LPIPS (AlexNet), PSNR, Sobel sharpness,
    strictly per-episode deterministic RNG (`episode_seeds`), raw `gen_toks` saved, and PNG strips!

Usage:
  modal run modal_stage6_droid82m_closure.py --steps 2100
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage6-droid82m-closure"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy>=1.26.0")
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)

rollout_image = (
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


def _make_82m_model(arm: str):
    from helical_mrope.video_wm import VideoWorldModel

    return VideoWorldModel(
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
    )


@app.function(
    image=train_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage6_patch1_82m_2tier(
    steps: int = 2100,
    batch_size: int = 32,
    micro_bs: int = 8,
    lr_max: float = 4e-4,
    lr_min: float = 4e-5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train 82M `standard_mrope_2tier_w4` identically to Stage 4B + eval Pause64 Sink+W on all 3 baselines."""
    import sys
    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root")
    t_global = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    data_dir = Path("/vol/droid_vq8x8_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_v1")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    eps_all = index["episodes"]
    train_eps = [e for e in eps_all if (not e["is_val"]) and e["length"] >= 72]
    val_eps_160 = [e for e in eps_all if e["is_val"] and e["length"] >= 160]

    # Exact bit-identical eval clip selection to modal_stage4b_82m_and_rollout.py!
    eval_rng = np.random.default_rng(2026)
    val_160_perm = eval_rng.permutation(len(val_eps_160))
    eval_64_eps = [val_eps_160[int(i)] for i in val_160_perm[: min(64, len(val_eps_160))]]
    eval_48_eps = eval_64_eps[: min(48, len(eval_64_eps))]

    def _build_clips(ep_list: List[Dict[str, Any]], n_frames: int, stride: int) -> torch.Tensor:
        span = (n_frames - 1) * stride + 1
        return torch.stack([all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0).to(torch.long)

    clips_id24 = _build_clips(eval_64_eps, 24, 3)
    clips_fps72 = _build_clips(eval_64_eps, 72, 1)
    clips_long144 = _build_clips(eval_48_eps, 144, 1)
    clips_pause88 = torch.cat(
        [clips_id24[:, : 12 * 64], clips_id24[:, 11 * 64 : 12 * 64].repeat(1, 64), clips_id24[:, 12 * 64 : 24 * 64]],
        dim=1,
    )

    def _precompute_masks_144(clips_2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        N, F_len = clips_2d.shape[0], 144
        arr = clips_2d.view(N, F_len, 64).numpy()
        m_mid = np.zeros((N, F_len, 64), dtype=bool)
        m_non = np.zeros((N, F_len, 64), dtype=bool)
        for bi in range(N):
            for p in range(64):
                col = arr[bi, :, p]
                seen_all, seen_mid = set(), set()
                for f in range(24, F_len):
                    seen_all.add(int(col[f - 24]))
                    if f - 24 >= 2:
                        seen_mid.add(int(col[f - 24]))
                    c = int(col[f])
                    if c != int(col[f - 1]):
                        if c != int(col[f - 2]) and c in seen_all:
                            if c in seen_mid:
                                m_mid[bi, f, p] = True
                        else:
                            m_non[bi, f, p] = True
        return torch.from_numpy(m_mid), torch.from_numpy(m_non)

    mid_mask144, non_mask144 = _precompute_masks_144(clips_long144)
    sub144 = clips_long144[:16]
    sub144_mid = mid_mask144[:16]
    sub_p = clips_pause88[:16]

    train_weights = np.array([max(1, e["length"] - 72) for e in train_eps], dtype=np.float64)
    train_probs = train_weights / train_weights.sum()

    def _sample_batch(bs: int, rng: np.random.Generator) -> torch.Tensor:
        chosen = rng.choice(len(train_eps), size=bs, replace=True, p=train_probs)
        out = torch.empty((bs, 24 * 64), dtype=torch.long)
        for bi, idx_e in enumerate(chosen):
            e = train_eps[int(idx_e)]
            st = int(rng.integers(0, max(1, e["length"] - 70)))
            out[bi] = all_tokens[e["offset"] + st : e["offset"] + st + 72 : 3].reshape(-1)
        return out

    @torch.no_grad()
    def _compute_ce(
        model,
        clips: torch.Tensor,
        n_frames: int,
        eval_bs: int = 8,
        sink_window_frames: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, float]:
        N = clips.shape[0]
        ce_all = torch.zeros((N, n_frames, 64), dtype=torch.float32)
        rets: List[float] = []
        for s in range(0, N, eval_bs):
            xb = clips[s : s + eval_bs].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, diags = model(
                    xb,
                    n_frames=n_frames,
                    return_diagnostics=(sink_window_frames is not None),
                    sink_window_frames=sink_window_frames,
                )
            lf = logits[:, :-1, :].float()
            ce = F.cross_entropy(lf.reshape(-1, model.vocab_size), xb[:, 1:].reshape(-1), reduction="none").view(xb.shape[0], -1)
            ce_pad = torch.zeros((xb.shape[0], n_frames * 64), device=device, dtype=torch.float32)
            ce_pad[:, 1:] = ce
            ce_all[s : s + xb.shape[0]] = ce_pad.view(xb.shape[0], n_frames, 64).cpu()
            if diags and "kv_retention_frac" in diags[0]:
                rets.append(float(np.mean([float(d["kv_retention_frac"].item()) for d in diags if "kv_retention_frac" in d])))
        return ce_all, (round(float(np.mean(rets)), 4) if rets else 1.0)

    def _sum_ce(ce_bfp: torch.Tensor, clips: torch.Tensor, f0: int, f1: int, mask: Optional[torch.Tensor] = None) -> Dict[str, float]:
        N, F_tot, _ = ce_bfp.shape
        cf = clips.view(N, F_tot, 64)
        sl = ce_bfp[:, f0:f1, :]
        if mask is not None:
            m = mask[:, f0:f1, :]
            return {"masked": round(float(sl[m].mean().item()), 4) if m.any() else float("nan"), "count": int(m.sum().item())}
        ch = cf[:, f0:f1, :] != cf[:, f0 - 1 : f1 - 1, :]
        st = ~ch
        return {
            "ov": round(float(sl.mean().item()), 4),
            "ch": round(float(sl[ch].mean().item()), 4) if ch.any() else float("nan"),
            "st": round(float(sl[st].mean().item()), 4) if st.any() else float("nan"),
        }

    # 1) Train 82M standard_mrope_2tier_w4 identically to Stage 4B!
    arm = "standard_mrope_2tier_w4"
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    model = _make_82m_model(arm).to(device)
    n_params = model.count_parameters()
    ckpt_path = ckpt_dir / f"{arm}_82m_s{steps}.pt"
    val_curve: List[Dict[str, Any]] = []
    grad_accum = batch_size // micro_bs
    best_step = steps

    if ckpt_path.exists():
        print(f"[Stage6 Patch1] Loading cached {ckpt_path.name}...", flush=True)
        st = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        val_curve = st.get("val_curve", [])
        train_s = st.get("train_s", 0.0)
        best_step = st.get("best_step", steps)
    else:
        print(f"[Stage6 Patch1] === Training {arm} ({n_params:,} params) for {steps} steps (103.2M tok) ===", flush=True)
        decay_p, nodecay_p = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            (nodecay_p if (p.dim() < 2 or "tok_emb" in name or "norm" in name) else decay_p).append(p)
        opt = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
            lr=lr_max, betas=(0.9, 0.95), fused=True,
        )
        warmup_steps = max(40, steps // 10)
        eps_anneal_steps = max(40, steps // 5)
        model.train()
        t_tr = time.time()
        best_val_ov = float("inf")
        best_state: Optional[Dict[str, torch.Tensor]] = None
        best_step = 0

        for step in range(1, steps + 1):
            if step <= warmup_steps:
                lr = lr_max * (step / warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, steps - warmup_steps)
                lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(grad_accum):
                xb = _sample_batch(micro_bs, rng).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model(xb, n_frames=24)
                    loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, model.vocab_size), xb[:, 1:].reshape(-1)) / float(grad_accum)
                loss.backward()
                step_loss += float(loss.item())
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()

            if step == 1 or step % 350 == 0 or step == steps:
                ce_v, _ = _compute_ce(model, clips_id24[:32], 24, eval_bs=8)
                vs = _sum_ce(ce_v, clips_id24[:32], 1, 24)
                tok_s = (step * batch_size * 1536) / max(time.time() - t_tr, 1e-3)
                val_curve.append({"step": step, "tr": round(step_loss, 4), "val_ov": vs["ov"], "val_ch": vs["ch"], "gn": round(gn, 3)})
                if step >= eps_anneal_steps and vs["ov"] < best_val_ov:
                    best_val_ov = vs["ov"]
                    best_step = step
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(
                    f"  [82M {arm:26s}] step {step:4d}/{steps} | tr={step_loss:.4f} "
                    f"val={vs['ov']:.4f}/{vs['ch']:.4f} (best={best_val_ov:.4f}@{best_step}) gn={gn:.2f} ({tok_s/1e3:.1f}k tok/s)",
                    flush=True,
                )
                model.train()

        train_s = round(time.time() - t_tr, 1)
        if best_state is not None:
            model.load_state_dict(best_state)
        torch.save({"model": model.state_dict(), "val_curve": val_curve, "train_s": train_s, "n_params": n_params, "best_step": best_step}, ckpt_path)
        vol.commit()

    # Full Evals A-E on 82M standard_mrope_2tier_w4
    model.eval()
    ce_id, _ = _compute_ce(model, clips_id24, 24, eval_bs=8)
    ea = _sum_ce(ce_id, clips_id24, 1, 24)
    unp_f12 = _sum_ce(ce_id, clips_id24, 12, 13)["ch"]
    unp_post = _sum_ce(ce_id, clips_id24, 12, 24)["ch"]

    ce_fps, _ = _compute_ce(model, clips_fps72, 72, eval_bs=2)
    eb = _sum_ce(ce_fps, clips_fps72, 48, 72)

    ce_144, _ = _compute_ce(model, clips_long144, 144, eval_bs=1)
    b1_23 = _sum_ce(ce_144, clips_long144, 1, 24)
    b48_95 = _sum_ce(ce_144, clips_long144, 48, 96)
    b96_143 = _sum_ce(ce_144, clips_long144, 96, 144)
    mid_re = _sum_ce(ce_144, clips_long144, 24, 144, mask=mid_mask144)["masked"]
    non_re = _sum_ce(ce_144, clips_long144, 24, 144, mask=non_mask144)["masked"]

    ce_p, _ = _compute_ce(model, clips_pause88, 88, eval_bs=2)
    pf76 = _sum_ce(ce_p, clips_pause88, 76, 77)["ch"]
    ppost = _sum_ce(ce_p, clips_pause88, 76, 88)["ch"]

    # Equal-KV Sink+W controls on 2tier_w4 matching Stage 4B Naive (0.2026), Jacobian (0.1088), AND Sink(2)+W(22) (=24f train len!)
    ev_2t: Dict[str, Any] = {}
    for label_sw, w_rec in [
        ("sink_matched_naive_helical_mean_rot", max(1, int(round((4.0 * 0.2026 * 144.0 - 6.0) / 2.0 - 2.0)))),
        ("sink_matched_jacobian_helical_2tier_w4", max(1, int(round((4.0 * 0.1088 * 144.0 - 6.0) / 2.0 - 2.0)))),
        ("sink2_w22_trainlen", 22),
    ]:
        ce_sw, ret_sw = _compute_ce(model, sub144, 144, eval_bs=1, sink_window_frames=(2, w_rec))
        sw96 = _sum_ce(ce_sw, sub144, 96, 144)
        ev_2t[label_sw] = {
            "sink_w": [2, w_rec],
            "kv_ret": ret_sw,
            **sw96,
            "mid_re": _sum_ce(ce_sw, sub144, 24, 144, mask=sub144_mid)["masked"],
        }

    arm_2t_out: Dict[str, Any] = {
        "params": n_params,
        "train_s": train_s,
        "best_step": best_step,
        "val_curve": val_curve,
        "id24": ea,
        "fps3x_72f": eb,
        "long144f": {"b1_23": b1_23, "b48_95": b48_95, "b96_143": b96_143, "mid_re": mid_re, "non_re": non_re},
        "pause64": {"f76_ch": pf76, "df76": round(pf76 - unp_f12, 4), "post_ch": ppost, "dall": round(ppost - unp_post, 4)},
        "eviction": ev_2t,
    }
    print(
        f"[Stage6 Patch1] Done 82M standard_mrope_2tier_w4 (best@{best_step}) | "
        f"ID={ea['ov']:.3f}/{ea['ch']:.3f} FPS3x={eb['ov']:.3f}/{eb['ch']:.3f} "
        f"L144={b96_143['ov']:.3f}/{b96_143['ch']:.3f}(St={b96_143['st']:.3f}) "
        f"MidRe={mid_re:.3f} NonRe={non_re:.3f} Pause_f76={pf76:.3f}(Δall={arm_2t_out['pause64']['dall']:+.3f})",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()

    # 2) Evaluate Pause64 Sink(2)+W(22) AND 144f Sink(2)+W(22) across ALL 3 cached 82M baselines!
    sink_audit_all_baselines: Dict[str, Any] = {}
    for base_arm in ("standard_mrope_w2ruler", "hope_hybrid_t_w2ruler", "standard_mrope_2tier_w4"):
        m = _make_82m_model(base_arm).to(device)
        m.load_state_dict(torch.load(ckpt_dir / f"{base_arm}_82m_s{steps}.pt", map_location=device, weights_only=False)["model"])
        m.eval()
        ce_id_b, _ = _compute_ce(m, clips_id24[:16], 24, eval_bs=8)
        unp16_f12 = _sum_ce(ce_id_b, clips_id24[:16], 12, 13)["ch"]
        unp16_post = _sum_ce(ce_id_b, clips_id24[:16], 12, 24)["ch"]

        ce_p_dense, _ = _compute_ce(m, sub_p, 88, eval_bs=2)
        ce_p_sw22, ret_p_sw22 = _compute_ce(m, sub_p, 88, eval_bs=2, sink_window_frames=(2, 22))
        ce_144_sw22, ret_144_sw22 = _compute_ce(m, sub144, 144, eval_bs=1, sink_window_frames=(2, 22))
        sw144_96 = _sum_ce(ce_144_sw22, sub144, 96, 144)

        p_d_f76 = _sum_ce(ce_p_dense, sub_p, 76, 77)["ch"]
        p_d_post = _sum_ce(ce_p_dense, sub_p, 76, 88)["ch"]
        p_sw_f76 = _sum_ce(ce_p_sw22, sub_p, 76, 77)["ch"]
        p_sw_post = _sum_ce(ce_p_sw22, sub_p, 76, 88)["ch"]

        sink_audit_all_baselines[base_arm] = {
            "pause64_sub16_dense": {
                "f76_ch": p_d_f76, "df76": round(p_d_f76 - unp16_f12, 4),
                "post_ch": p_d_post, "dall": round(p_d_post - unp16_post, 4),
            },
            "pause64_sub16_sink2_w22": {
                "kv_ret": ret_p_sw22,
                "f76_ch": p_sw_f76, "df76": round(p_sw_f76 - unp16_f12, 4),
                "post_ch": p_sw_post, "dall": round(p_sw_post - unp16_post, 4),
            },
            "long144_sub16_sink2_w22": {
                "kv_ret": ret_144_sw22,
                **sw144_96,
                "mid_re": _sum_ce(ce_144_sw22, sub144, 24, 144, mask=sub144_mid)["masked"],
            },
        }
        print(
            f"  [Sink2+W22 Audit {base_arm:26s}] 144f Ov={sw144_96['ov']:.3f} Ch={sw144_96['ch']:.3f} "
            f"MidRe={sink_audit_all_baselines[base_arm]['long144_sub16_sink2_w22']['mid_re']:.3f} | "
            f"Pause64 dense={p_d_f76:.3f} -> sink2_w22={p_sw_f76:.3f} (Δall={p_sw_post-unp16_post:+.3f})",
            flush=True,
        )
        del m
        torch.cuda.empty_cache()

    elapsed = round(time.time() - t_global, 1)
    est_cost = round((elapsed / 3600.0) * H100_RATE_PER_HR, 4)
    print(f"[Stage6 Patch1] COMPLETE in {elapsed}s (~${est_cost:.3f}).", flush=True)
    return {
        "steps": steps,
        "elapsed_s": elapsed,
        "est_cost_usd": est_cost,
        "standard_mrope_2tier_w4": arm_2t_out,
        "sink2_w22_baseline_audit": sink_audit_all_baselines,
    }


@app.function(
    image=rollout_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage6_patch2_82m_rollouts(steps: int = 2100, n_episodes: int = 16) -> Dict[str, Any]:
    """Patch 2: Full 8-spec closed-loop 82M AR rollouts with canonical 11x11 Gaussian SSIM, LPIPS, Sobel, & per-episode RNG."""
    import io
    import sys
    import lpips
    import numpy as np
    import torch
    from diffusers import VQModel
    from PIL import Image

    sys.path.insert(0, "/root")
    from helical_mrope.video_wm import gaussian_ssim_11x11, sobel_sharpness

    t0 = time.time()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["TORCH_HOME"] = "/vol/torch_cache"
    device = torch.device("cuda")

    data_dir = Path("/vol/droid_vq8x8_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_v1")
    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    val_eps_160 = [e for e in index["episodes"] if e["is_val"] and e["length"] >= 160]

    eval_rng = np.random.default_rng(2026)
    perm = eval_rng.permutation(len(val_eps_160))
    roll_eps = [val_eps_160[int(i)] for i in perm[:n_episodes]]

    def _build(n_frames: int, stride: int) -> torch.Tensor:
        span = (n_frames - 1) * stride + 1
        return torch.stack([all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in roll_eps], dim=0).to(torch.long)

    gt_fps3x = _build(56, 1)
    gt_long128 = _build(128, 1)
    id24 = _build(24, 3)
    gt_pause84 = torch.cat([id24[:, : 12 * 64], id24[:, 11 * 64 : 12 * 64].repeat(1, 64), id24[:, 12 * 64 : 20 * 64]], dim=1)
    gt_pause_res85 = torch.cat([id24[:, : 12 * 64], id24[:, 11 * 64 : 12 * 64].repeat(1, 64), id24[:, 12 * 64 : 21 * 64]], dim=1)

    regimes = [
        ("rollout_fps3x_48to56", gt_fps3x, 48, 8),
        ("rollout_long_120to128", gt_long128, 120, 8),
        ("rollout_pause64_76to84", gt_pause84, 76, 8),
        ("rollout_pause64_res_77to85", gt_pause_res85, 77, 8),
    ]

    vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()
    vq_emb_dim = int(vq.quantize.embedding.weight.shape[1])
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def _decode_frames(tok_ids: torch.Tensor) -> torch.Tensor:
        B, F_len, _ = tok_ids.shape
        flat = tok_ids.reshape(B * F_len, 64).to(device=device, dtype=torch.long)
        imgs = []
        for s in range(0, B * F_len, 64):
            chunk = flat[s : s + 64]
            nb = chunk.shape[0]
            dec = vq.decode(chunk.reshape(-1), force_not_quantize=True, shape=(nb, 8, 8, vq_emb_dim)).sample.float()
            imgs.append(((dec.clamp(-1, 1) + 1.0) * 0.5).cpu())
        return torch.cat(imgs, dim=0).view(B, F_len, 3, 128, 128)

    @torch.no_grad()
    def _compute_lpips(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """Compute exact AlexNet LPIPS per frame: `(B, F, 3, H, W)` in `[0, 1]` -> `(B, F)`."""
        B, F_len, C, H, W = pred.shape
        p_flat = (pred.reshape(B * F_len, C, H, W) * 2.0 - 1.0).to(device)
        g_flat = (gt.reshape(B * F_len, C, H, W) * 2.0 - 1.0).to(device)
        outs = []
        for s in range(0, B * F_len, 64):
            d = lpips_fn(p_flat[s : s + 64], g_flat[s : s + 64]).reshape(-1).cpu()
            outs.append(d)
        return torch.cat(outs, dim=0).view(B, F_len)

    def _score_rollout(gen_toks: torch.Tensor, gt_seq: torch.Tensor, rname: str, pf: int, gf: int) -> Tuple[Dict[str, Any], torch.Tensor]:
        gt_toks = gt_seq[:, pf * 64 :].view(n_episodes, gf, 64)
        eq = (gen_toks == gt_toks).float()
        tok_acc = round(float(eq.mean().item()), 4)
        prompt_last = gt_seq[:, (pf - 1) * 64 : pf * 64].view(n_episodes, 1, 64)
        ch_mask = gt_toks != prompt_last
        ch_tok_acc = round(float((gen_toks[ch_mask] == gt_toks[ch_mask]).float().mean().item()), 4) if ch_mask.any() else 0.0
        pred_ch_rate = round(float((gen_toks != prompt_last).float().mean().item()), 4)

        pred_rgb = _decode_frames(gen_toks)
        gt_rgb = gt_decoded[rname]

        mse_bf = (pred_rgb - gt_rgb).pow(2).mean(dim=(2, 3, 4)).clamp(min=1e-8)
        psnr_bf = -10.0 * torch.log10(mse_bf)
        psnr_ep = psnr_bf.mean(dim=1)

        ssim11_bf = gaussian_ssim_11x11(pred_rgb, gt_rgb, window_size=11, sigma=1.5)
        ssim11_ep = ssim11_bf.mean(dim=1)

        lpips_bf = _compute_lpips(pred_rgb, gt_rgb)
        lpips_ep = lpips_bf.mean(dim=1)

        sob_pred = float(sobel_sharpness(pred_rgb).mean().item())
        sob_gt = float(sobel_sharpness(gt_rgb).mean().item())

        pix_diff = (gt_rgb - gt_prev_decoded[rname]).abs().mean(dim=2, keepdim=True)
        mot_m = (pix_diff > 0.05).expand_as(gt_rgb)
        stat_m = ~mot_m
        mse_mot = float(((pred_rgb - gt_rgb).pow(2)[mot_m]).mean().clamp(min=1e-8).item()) if mot_m.any() else 1e-8
        mse_stat = float(((pred_rgb - gt_rgb).pow(2)[stat_m]).mean().clamp(min=1e-8).item()) if stat_m.any() else 1e-8

        out_m = {
            "psnr": round(float(psnr_ep.mean().item()), 3),
            "psnr_std": round(float(psnr_ep.std(unbiased=False).item()), 3),
            "psnr_ep": [round(float(v), 3) for v in psnr_ep.tolist()],
            "psnr_by_frame": [round(float(v), 3) for v in psnr_bf.mean(dim=0).tolist()],
            "psnr_motion": round(float(-10.0 * math.log10(mse_mot)), 3),
            "psnr_static": round(float(-10.0 * math.log10(mse_stat)), 3),
            "ssim11": round(float(ssim11_ep.mean().item()), 4),
            "ssim11_std": round(float(ssim11_ep.std(unbiased=False).item()), 4),
            "ssim11_ep": [round(float(v), 4) for v in ssim11_ep.tolist()],
            "ssim11_by_frame": [round(float(v), 4) for v in ssim11_bf.mean(dim=0).tolist()],
            "lpips": round(float(lpips_ep.mean().item()), 4),
            "lpips_std": round(float(lpips_ep.std(unbiased=False).item()), 4),
            "lpips_ep": [round(float(v), 4) for v in lpips_ep.tolist()],
            "lpips_by_frame": [round(float(v), 4) for v in lpips_bf.mean(dim=0).tolist()],
            "sobel_sharpness": round(sob_pred, 4),
            "sobel_ratio_vs_gt": round(sob_pred / max(sob_gt, 1e-6), 4),
            "tok_acc": tok_acc,
            "ch_tok_acc": ch_tok_acc,
            "pred_ch_rate": pred_ch_rate,
        }
        return out_m, pred_rgb

    @torch.no_grad()
    def _run_rollout(
        model,
        gt_seq: torch.Tensor,
        prompt_frames: int,
        gen_frames: int,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        base_seed: int = 2026,
    ) -> torch.Tensor:
        """Exact `O(T)` KV-cached rollout with strictly per-episode deterministic RNG (`chunk_bs`-invariant!)."""
        B_tot = gt_seq.shape[0]
        chunk_bs = 4 if (evict_gate_threshold is not None or sink_window_frames is not None) else B_tot
        outs = []
        for s in range(0, B_tot, chunk_bs):
            e = min(B_tot, s + chunk_bs)
            prompt_toks = gt_seq[s:e, : prompt_frames * 64].to(device=device, dtype=torch.long)
            ep_seeds = [base_seed + idx for idx in range(s, e)]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen_toks, _ = model.generate_frames_cached(
                    prompt_toks,
                    prompt_frames=prompt_frames,
                    gen_frames=gen_frames,
                    grid_hw=(8, 8),
                    sink_window_frames=sink_window_frames,
                    evict_gate_threshold=evict_gate_threshold,
                    evict_protect_recent_frames=0,
                    temperature=temperature,
                    top_p=top_p,
                    episode_seeds=ep_seeds,
                )
            outs.append(gen_toks.cpu())
        return torch.cat(outs, dim=0)

    gt_decoded: Dict[str, torch.Tensor] = {}
    gt_prev_decoded: Dict[str, torch.Tensor] = {}
    copy_baseline: Dict[str, Any] = {}
    for rname, gt_seq, pf, gf in regimes:
        gt_decoded[rname] = _decode_frames(gt_seq[:, pf * 64 :].view(n_episodes, gf, 64))
        gt_prev_decoded[rname] = _decode_frames(gt_seq[:, (pf - 1) * 64 : pf * 64].view(n_episodes, 1, 64))
        copy_toks = gt_seq[:, (pf - 1) * 64 : pf * 64].view(n_episodes, 1, 64).repeat(1, gf, 1)
        cm, _ = _score_rollout(copy_toks, gt_seq, rname, pf, gf)
        copy_baseline[rname] = cm
        print(
            f"  [copy_last_frame               {rname:26s}] | "
            f"PSNR={cm['psnr']:.2f} SSIM11={cm['ssim11']:.4f} LPIPS={cm['lpips']:.4f} Sob={cm['sobel_ratio_vs_gt']:.3f}",
            flush=True,
        )

    # All 8 pre-registered closure specs: (label, ckpt_arm, sink_window_frames, evict_gate_threshold)
    eval_specs: List[Tuple[str, str, Optional[Tuple[int, int]], Optional[float]]] = [
        ("standard_mrope_w2ruler", "standard_mrope_w2ruler", None, None),
        ("standard_mrope_w2ruler_sink2_w22", "standard_mrope_w2ruler", (2, 22), None),
        ("standard_mrope_2tier_w4", "standard_mrope_2tier_w4", None, None),
        ("standard_mrope_2tier_w4_sink2_w22", "standard_mrope_2tier_w4", (2, 22), None),
        ("hope_hybrid_t_w2ruler", "hope_hybrid_t_w2ruler", None, None),
        ("naive_helical_mean_rot", "naive_helical_mean_rot", None, None),
        ("jacobian_helical_2tier_w4", "jacobian_helical_2tier_w4", None, None),
        ("jacobian_2tier_evict_tau005", "jacobian_helical_2tier_w4", None, 0.05),
    ]

    decode_modes: List[Tuple[str, float, float]] = [
        ("greedy", 0.0, 1.0),
        ("sampled_t085_p090", 0.85, 0.90),
    ]

    metrics: Dict[str, Dict[str, Any]] = {dm[0]: {} for dm in decode_modes}
    decoded_by_mode: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {dm[0]: {} for dm in decode_modes}
    saved_tokens: Dict[str, Dict[str, Dict[str, Any]]] = {dm[0]: {} for dm in decode_modes}

    loaded_arm: Optional[str] = None
    cur_model = None

    for label, arm, sw_frames, evict_thr in eval_specs:
        if loaded_arm != arm:
            if cur_model is not None:
                del cur_model
                torch.cuda.empty_cache()
            cur_model = _make_82m_model(arm).to(device)
            cp = ckpt_dir / f"{arm}_82m_s{steps}.pt"
            cur_model.load_state_dict(torch.load(cp, map_location=device, weights_only=False)["model"])
            if arm.startswith("jacobian_"):
                cur_model.set_jacobian_eps(1e-4)
            cur_model.eval()
            loaded_arm = arm

        for mode_name, temp, tp in decode_modes:
            metrics[mode_name][label] = {}
            decoded_by_mode[mode_name][label] = {}
            saved_tokens[mode_name][label] = {}
            for rname, gt_seq, pf, gf in regimes:
                t_r = time.time()
                gen_toks = _run_rollout(
                    cur_model,
                    gt_seq,
                    pf,
                    gf,
                    sink_window_frames=sw_frames,
                    evict_gate_threshold=evict_thr,
                    temperature=temp,
                    top_p=tp,
                    base_seed=2026,
                )
                sc, pred_rgb = _score_rollout(gen_toks, gt_seq, rname, pf, gf)
                sc["elapsed_s"] = round(time.time() - t_r, 1)
                metrics[mode_name][label][rname] = sc
                decoded_by_mode[mode_name][label][rname] = pred_rgb[:2]
                saved_tokens[mode_name][label][rname] = gen_toks.to(torch.int16)
                print(
                    f"  [{mode_name:17s} {label:33s} {rname:26s}] ({sc['elapsed_s']:4.1f}s) | "
                    f"PSNR={sc['psnr']:.2f} (m={sc['psnr_motion']:.2f} s={sc['psnr_static']:.2f}) "
                    f"SSIM11={sc['ssim11']:.4f} LPIPS={sc['lpips']:.4f} tok={sc['tok_acc']:.3f}",
                    flush=True,
                )

    if cur_model is not None:
        del cur_model
        torch.cuda.empty_cache()

    # Paired win rates vs BOTH `standard_mrope_w2ruler` AND `standard_mrope_2tier_w4` across PSNR, SSIM11, LPIPS
    win_rates: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for ref_arm in ("standard_mrope_w2ruler", "standard_mrope_2tier_w4"):
        win_rates[ref_arm] = {}
        for mode_name, _, _ in decode_modes:
            win_rates[ref_arm][mode_name] = {}
            for label, _, _, _ in eval_specs:
                if label == ref_arm:
                    continue
                win_rates[ref_arm][mode_name][label] = {}
                for rname, _, _, _ in regimes:
                    bp = np.array(metrics[mode_name][ref_arm][rname]["psnr_ep"])
                    cp_a = np.array(metrics[mode_name][label][rname]["psnr_ep"])
                    bs = np.array(metrics[mode_name][ref_arm][rname]["ssim11_ep"])
                    cs = np.array(metrics[mode_name][label][rname]["ssim11_ep"])
                    bl = np.array(metrics[mode_name][ref_arm][rname]["lpips_ep"])
                    cl = np.array(metrics[mode_name][label][rname]["lpips_ep"])
                    win_rates[ref_arm][mode_name][label][rname] = {
                        "psnr_wins": int((cp_a > bp).sum()),
                        "mean_dpsnr": round(float((cp_a - bp).mean()), 3),
                        "ssim11_wins": int((cs > bs).sum()),
                        "mean_dssim11": round(float((cs - bs).mean()), 4),
                        "lpips_wins": int((cl < bl).sum()),
                        "mean_dlpips": round(float((cl - bl).mean()), 4),
                        "n_ep": int(len(bp)),
                    }

    # Build 9-row side-by-side PNG strips for sampled_t085_p090 (ep0 & ep1 on long_120to128 and fps3x)
    png_bytes: Dict[str, bytes] = {}
    row_labels = [s[0] for s in eval_specs]
    for rname in ("rollout_long_120to128", "rollout_fps3x_48to56", "rollout_pause64_res_77to85"):
        gf = 8
        for ei in range(min(2, n_episodes)):
            prompt_img = gt_prev_decoded[rname][ei]
            rows_rgb = [torch.cat([prompt_img, gt_decoded[rname][ei]], dim=0)] + [
                torch.cat([prompt_img, decoded_by_mode["sampled_t085_p090"][lbl][rname][ei]], dim=0) for lbl in row_labels
            ]
            ncols = gf + 1
            pad = 2
            H_tot = len(rows_rgb) * 128 + (len(rows_rgb) - 1) * pad
            W_tot = ncols * 128 + (ncols - 1) * pad
            grid = np.full((H_tot, W_tot, 3), 255, dtype=np.uint8)
            for ri, row_t in enumerate(rows_rgb):
                y0 = ri * (128 + pad)
                for ci in range(ncols):
                    x0 = ci * (128 + pad)
                    img_u8 = (row_t[ci].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
                    grid[y0 : y0 + 128, x0 : x0 + 128] = img_u8
            buf_io = io.BytesIO()
            Image.fromarray(grid).save(buf_io, format="PNG")
            png_bytes[f"sampled_{rname}_ep{ei}.png"] = buf_io.getvalue()

    tok_buf = io.BytesIO()
    torch.save(saved_tokens, tok_buf)

    elapsed = round(time.time() - t0, 1)
    est_cost = round((elapsed / 3600.0) * H100_RATE_PER_HR, 4)
    print(f"[Stage6 Patch2] COMPLETE in {elapsed}s (~${est_cost:.3f}).", flush=True)
    return {
        "n_episodes": n_episodes,
        "row_order": ["GT"] + row_labels,
        "elapsed_s": elapsed,
        "est_cost_usd": est_cost,
        "copy_last_frame": copy_baseline,
        "metrics": metrics,
        "win_rates": win_rates,
        "pngs": png_bytes,
        "tokens_pt": tok_buf.getvalue(),
    }


@app.local_entrypoint()
def main(steps: int = 2100, skip_patch1: bool = False, skip_patch2: bool = False):
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not skip_patch1:
        p1 = run_stage6_patch1_82m_2tier.remote(steps=steps)
        (out_dir / "stage6_patch1_82m_2tier.json").write_text(json.dumps(p1, indent=2))
        print(f"Saved results/stage6_patch1_82m_2tier.json (cost~${p1['est_cost_usd']:.3f})")
    if not skip_patch2:
        p2 = run_stage6_patch2_82m_rollouts.remote(steps=steps)
        vis_dir = out_dir / "rollout_visuals_v2"
        vis_dir.mkdir(parents=True, exist_ok=True)
        for fname, bts in p2.pop("pngs", {}).items():
            (vis_dir / fname).write_bytes(bts)
        tok_bts = p2.pop("tokens_pt", None)
        if tok_bts:
            (out_dir / "stage6_82m_rollout_tokens.pt").write_bytes(tok_bts)
        (out_dir / "stage6_patch2_82m_rollouts_v2.json").write_text(json.dumps(p2, indent=2))
        print(f"Saved results/stage6_patch2_82m_rollouts_v2.json + PNGs + raw tokens (cost~${p2['est_cost_usd']:.3f})")
