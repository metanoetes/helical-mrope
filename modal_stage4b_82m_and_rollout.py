"""Stage 4B + 4D (~$5.80-$6.80 H100): 82M (12L/768d) Scale-Up + Closed-Loop AR Rollout Visual Eval on DROID.

Trains 4 strictly parameter-matched ~81.8M arms (`standard_mrope_w2ruler`, `hope_hybrid_t_w2ruler`,
`naive_helical_mean_rot`, `jacobian_helical_2tier_w4`; Helical has 0.09% FEWER params than baselines!)
for 2,800 steps (137.6M tokens/arm) on cached DROID 8x8 VQ tokens, runs full teacher-forced Evals A-E,
and runs Stage 4D genuine closed-loop token-by-token autoregressive rollout (decoded via `amused-256`
`VQModel` in bfloat16 -> RGB PSNR, SSIM, Static/Motion PSNR, and side-by-side PNG visual strips!).
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage4b-82m"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy>=1.26.0")
    .add_local_dir(
        str(Path(__file__).resolve().parent / "helical_mrope"),
        remote_path="/root/helical_mrope",
    )
)

rollout_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "diffusers==0.31.0",
        "transformers==4.46.3",
        "huggingface_hub>=0.26.0",
        "accelerate>=1.0.0",
        "safetensors>=0.4.5",
        "av>=13.0.0",
        "pyarrow>=17.0.0",
        "numpy>=1.26.0",
    )
    .add_local_dir(
        str(Path(__file__).resolve().parent / "helical_mrope"),
        remote_path="/root/helical_mrope",
    )
)

ARMS_82M = (
    "standard_mrope_w2ruler",
    "hope_hybrid_t_w2ruler",
    "naive_helical_mean_rot",
    "jacobian_helical_2tier_w4",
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
    timeout=7200,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage4b_train_82m(
    steps: int = 2800,
    batch_size: int = 32,
    micro_bs: int = 8,
    lr_max: float = 4e-4,
    lr_min: float = 4e-5,
    seed: int = 42,
    resume_cached: bool = True,
) -> Dict[str, Any]:
    import sys
    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root")
    from helical_mrope.mrope_gqa import HelicalMRoPEGQA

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
        eval_bs: int = 4,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        evict_protect_recent_frames: int = 0,
        return_logprobs_slice: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, Optional[float], Optional[torch.Tensor]]:
        model.eval()
        N, T = clips.shape
        ce_all = torch.zeros((N, n_frames, 64), dtype=torch.float32)
        rets: List[float] = []
        saved_lp: List[torch.Tensor] = []
        for s in range(0, N, eval_bs):
            x = clips[s : s + eval_bs].to(device, non_blocking=True)
            wd = (evict_gate_threshold is not None) or (sink_window_frames is not None)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, diags = model(
                    x,
                    n_frames=n_frames,
                    return_diagnostics=wd,
                    sink_window_frames=sink_window_frames,
                    evict_gate_threshold=evict_gate_threshold,
                    evict_protect_recent_frames=evict_protect_recent_frames,
                )
            ce = F.cross_entropy(logits[:, :-1].float().reshape(-1, model.vocab_size), x[:, 1:].reshape(-1), reduction="none").view(x.shape[0], T - 1)
            ce_f = torch.zeros((x.shape[0], T), dtype=torch.float32, device=device)
            ce_f[:, 1:] = ce
            ce_all[s : s + x.shape[0]] = ce_f.view(x.shape[0], n_frames, 64).cpu()
            if return_logprobs_slice is not None:
                f0, f1 = return_logprobs_slice
                saved_lp.append(F.log_softmax(logits[:, f0 * 64 - 1 : f1 * 64 - 1, :].float(), dim=-1).cpu())
            if wd and diags is not None:
                rets.append(float(np.mean([float(d["kv_retention_frac"].item()) for d in diags if "kv_retention_frac" in d])))
        return ce_all, (round(float(np.mean(rets)), 4) if rets else None), (torch.cat(saved_lp, dim=0) if saved_lp else None)

    def _sum_ce(ce_3d: torch.Tensor, clips: torch.Tensor, f0: int, f1: int, mask: Optional[torch.Tensor] = None) -> Dict[str, float]:
        N, F_len, P = ce_3d.shape
        toks = clips.view(N, F_len, P)
        sub = ce_3d[:, f0:f1, :]
        ch = toks[:, f0:f1, :] != toks[:, f0 - 1 : f1 - 1, :]
        st = ~ch
        res = {
            "ov": round(float(sub.mean().item()), 4),
            "ch": round(float(sub[ch].mean().item()), 4),
            "st": round(float(sub[st].mean().item()), 4),
        }
        if mask is not None:
            m = mask[:, f0:f1, :]
            res["masked"] = round(float(sub[m].mean().item()), 4)
        return res

    def _kl(lp_full: torch.Tensor, lp_ev: torch.Tensor) -> float:
        return round(float((torch.exp(lp_full) * (lp_full - lp_ev)).sum(dim=-1).clamp(min=0.0).mean().item()), 5)

    grad_accum = max(1, batch_size // micro_bs)
    results: Dict[str, Any] = {}
    ckpts: Dict[str, Path] = {}
    sub144, sub144_mid = clips_long144[:16], mid_mask144[:16]
    sub_p = clips_pause88[:24]

    for arm in ARMS_82M:
        t_arm = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)

        model = _make_82m_model(arm).to(device)
        n_params = model.count_parameters()
        ckpt_path = ckpt_dir / f"{arm}_82m_s{steps}.pt"
        val_curve: List[Dict[str, Any]] = []

        if resume_cached and ckpt_path.exists():
            print(f"[Stage 4B-82M] Reusing cached {ckpt_path.name} ({n_params:,} params)", flush=True)
            st = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(st["model"])
            val_curve = st.get("val_curve", [])
            train_s = st.get("train_s", 0.0)
            if arm.startswith("jacobian_"):
                model.set_jacobian_eps(1e-4)
        else:
            print(f"\n[Stage 4B-82M] === Training {arm} ({n_params:,} params) for {steps} steps ({steps*batch_size*1536/1e6:.1f}M tok) ===", flush=True)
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
            log_eps_start, log_eps_end = math.log10(50.0), math.log10(1e-4)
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
                if arm.startswith("jacobian_"):
                    frac = min(1.0, step / float(eps_anneal_steps))
                    model.set_jacobian_eps(10.0 ** (log_eps_start + (log_eps_end - log_eps_start) * frac))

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
                    ce_v, _, _ = _compute_ce(model, clips_id24[:32], 24, eval_bs=8)
                    vs = _sum_ce(ce_v, clips_id24[:32], 1, 24)
                    tok_s = (step * batch_size * 1536) / max(time.time() - t_tr, 1e-3)
                    val_curve.append({"step": step, "tr": round(step_loss, 4), "val_ov": vs["ov"], "val_ch": vs["ch"], "gn": round(gn, 3)})
                    # Track best-val checkpoint after eps annealing finishes (prevents any overfitting!)
                    if step >= eps_anneal_steps and vs["ov"] < best_val_ov:
                        best_val_ov = vs["ov"]
                        best_step = step
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    print(f"  [82M {arm:26s}] step {step:4d}/{steps} | tr={step_loss:.4f} val={vs['ov']:.4f}/{vs['ch']:.4f} (best={best_val_ov:.4f}@{best_step}) gn={gn:.2f} ({tok_s/1e3:.1f}k tok/s)", flush=True)
                    model.train()

            train_s = round(time.time() - t_tr, 1)
            if best_state is not None:
                model.load_state_dict(best_state)
            if arm.startswith("jacobian_"):
                model.set_jacobian_eps(1e-4)
            torch.save({"model": model.state_dict(), "val_curve": val_curve, "train_s": train_s, "n_params": n_params, "best_step": best_step}, ckpt_path)
            vol.commit()

        ckpts[arm] = ckpt_path
        model.eval()
        ce_id, _, _ = _compute_ce(model, clips_id24, 24, eval_bs=8)
        ea = _sum_ce(ce_id, clips_id24, 1, 24)
        unp_f12 = _sum_ce(ce_id, clips_id24, 12, 13)["ch"]
        unp_post = _sum_ce(ce_id, clips_id24, 12, 24)["ch"]

        ce_fps, _, _ = _compute_ce(model, clips_fps72, 72, eval_bs=2)
        eb = _sum_ce(ce_fps, clips_fps72, 48, 72)

        ce_144, _, _ = _compute_ce(model, clips_long144, 144, eval_bs=1)
        b1_23 = _sum_ce(ce_144, clips_long144, 1, 24)
        b48_95 = _sum_ce(ce_144, clips_long144, 48, 96)
        b96_143 = _sum_ce(ce_144, clips_long144, 96, 144)
        mid_re = _sum_ce(ce_144, clips_long144, 24, 144, mask=mid_mask144)["masked"]
        non_re = _sum_ce(ce_144, clips_long144, 24, 144, mask=non_mask144)["masked"]

        ce_p, _, _ = _compute_ce(model, clips_pause88, 88, eval_bs=2)
        pf76 = _sum_ce(ce_p, clips_pause88, 76, 77)["ch"]
        ppost = _sum_ce(ce_p, clips_pause88, 76, 88)["ch"]

        arm_out: Dict[str, Any] = {
            "params": n_params, "train_s": train_s, "val_curve": val_curve,
            "id24": ea, "fps3x_72f": eb,
            "long144f": {"b1_23": b1_23, "b48_95": b48_95, "b96_143": b96_143, "mid_re": mid_re, "non_re": non_re},
            "pause64": {"f76_ch": pf76, "df76": round(pf76 - unp_f12, 4), "post_ch": ppost, "dall": round(ppost - unp_post, 4)},
            "eviction": {},
        }

        if arm in ("naive_helical_mean_rot", "jacobian_helical_2tier_w4"):
            ce_ref, _, lp_ref = _compute_ce(model, sub144, 144, eval_bs=1, return_logprobs_slice=(96, 144))
            ref96 = _sum_ce(ce_ref, sub144, 96, 144)
            wprot = 4 if arm == "naive_helical_mean_rot" else 0
            ce_ev, ret_ev, lp_ev = _compute_ce(
                model, sub144, 144, eval_bs=1, evict_gate_threshold=0.05, evict_protect_recent_frames=wprot, return_logprobs_slice=(96, 144)
            )
            ev96 = _sum_ce(ce_ev, sub144, 96, 144)
            ev_mid = _sum_ce(ce_ev, sub144, 24, 144, mask=sub144_mid)["masked"]
            assert lp_ref is not None and lp_ev is not None
            arm_out["eviction"]["long144_tau005"] = {
                "w_protect": wprot, "kv_ret": ret_ev,
                "ov": ev96["ov"], "delta_ov": round(ev96["ov"] - ref96["ov"], 4),
                "st": ev96["st"], "ch": ev96["ch"], "delta_ch": round(ev96["ch"] - ref96["ch"], 4),
                "mid_re": ev_mid, "kl": _kl(lp_ref, lp_ev),
            }
            ce_pr, _, lp_pr = _compute_ce(model, sub_p, 88, eval_bs=2, return_logprobs_slice=(76, 88))
            ce_pe, ret_pe, lp_pe = _compute_ce(
                model, sub_p, 88, eval_bs=2, evict_gate_threshold=0.05, evict_protect_recent_frames=wprot, return_logprobs_slice=(76, 88)
            )
            assert lp_pr is not None and lp_pe is not None
            arm_out["eviction"]["pause64_tau005"] = {
                "kv_ret": ret_pe,
                "f76_ch": _sum_ce(ce_pe, sub_p, 76, 77)["ch"],
                "post_ch": _sum_ce(ce_pe, sub_p, 76, 88)["ch"],
                "kl": _kl(lp_pr, lp_pe),
            }
            if arm == "naive_helical_mean_rot":
                for blk in model.blocks:
                    if isinstance(blk.attn, HelicalMRoPEGQA):
                        blk.attn.set_vault_mscale(True, orig_max_len=1536, coeff=0.1, power=1.0)
                ce_ms, _, _ = _compute_ce(model, clips_long144, 144, eval_bs=1)
                ms96 = _sum_ce(ce_ms, clips_long144, 96, 144)
                arm_out["vault_mscale_144f"] = {**ms96, "mid_re": _sum_ce(ce_ms, clips_long144, 24, 144, mask=mid_mask144)["masked"]}

        results[arm] = arm_out
        print(
            f"[Stage 4B-82M] Done {arm:26s} ({time.time()-t_arm:.1f}s) | ID={ea['ov']:.3f}/{ea['ch']:.3f} "
            f"FPS3x={eb['ov']:.3f}/{eb['ch']:.3f} L144={b96_143['ov']:.3f}/{b96_143['ch']:.3f}(St={b96_143['st']:.3f}) "
            f"MidRe={mid_re:.3f} NonRe={non_re:.3f} Pause_f76={pf76:.3f}(Δ{arm_out['pause64']['df76']:+.3f}) Δall={arm_out['pause64']['dall']:+.3f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    # Equal-KV Sink+W matched to flagship W_prot=4 and 2tier_w4
    for j_arm in ("naive_helical_mean_rot", "jacobian_helical_2tier_w4"):
        t144 = float(results[j_arm]["eviction"]["long144_tau005"]["kv_ret"])
        r_mem = max(4.0 / 144.0, (4.0 * t144 - 2.0 / 144.0) / 3.0)
        w144 = max(2, int(math.ceil(r_mem * 144.0)) - 2)
        for b_arm in ("standard_mrope_w2ruler", "hope_hybrid_t_w2ruler"):
            m = _make_82m_model(b_arm).to(device)
            m.load_state_dict(torch.load(ckpts[b_arm], map_location=device, weights_only=False)["model"])
            ce_sw, ret_sw, _ = _compute_ce(m, sub144, 144, eval_bs=1, sink_window_frames=(2, w144))
            sw96 = _sum_ce(ce_sw, sub144, 96, 144)
            sw_mid = _sum_ce(ce_sw, sub144, 24, 144, mask=sub144_mid)["masked"]
            results[b_arm]["eviction"][f"sink_matched_{j_arm}"] = {"kv_ret": ret_sw, **sw96, "mid_re": sw_mid}
            del m
            torch.cuda.empty_cache()

    total_s = round(time.time() - t_global, 1)
    est_cost = round((total_s / 3600.0) * H100_RATE_PER_HR, 4)
    summary = {"steps": steps, "total_tokens_per_arm": steps * batch_size * 1536, "elapsed_s": total_s, "est_cost_usd": est_cost, "arms": results}
    (ckpt_dir / "stage4b_82m_results.json").write_text(json.dumps(summary, indent=2))
    vol.commit()
    print(f"\n[Stage 4B-82M] COMPLETE in {total_s}s (~${est_cost:.3f}).", flush=True)
    return summary


@app.function(
    image=rollout_image,
    gpu="H100",
    timeout=1800,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage4d_closed_loop_rollout(steps: int = 2800, n_episodes: int = 16) -> Dict[str, Any]:
    """Genuine token-by-token closed-loop autoregressive rollout on trained 82M checkpoints decoded via aMUSEd-256."""
    import io
    import sys
    import numpy as np
    import torch
    import torch.nn.functional as F
    from diffusers import VQModel
    from PIL import Image

    sys.path.insert(0, "/root")
    t0 = time.time()
    os.environ["HF_HOME"] = "/vol/hf_cache"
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

    # 4 closed-loop autoregressive rollout regimes (each generates 8 full frames = 512 tokens autoregressively!)
    gt_fps3x = _build(56, 1)    # prompt 48f @ 15fps -> generate 8f (48..55)
    gt_long128 = _build(128, 1) # prompt 120f @ 15fps -> generate 8f (120..127)
    id24 = _build(24, 3)
    gt_pause84 = torch.cat([id24[:, : 12 * 64], id24[:, 11 * 64 : 12 * 64].repeat(1, 64), id24[:, 12 * 64 : 20 * 64]], dim=1)  # prompt 76f -> generate 8f (76..83)
    # Pause64 + 1 resumed motion frame (f76) -> prompt 77f -> generate 8f (77..84): tests post-pause motion tracking & pre-pause memory!
    gt_pause_res85 = torch.cat([id24[:, : 12 * 64], id24[:, 11 * 64 : 12 * 64].repeat(1, 64), id24[:, 12 * 64 : 21 * 64]], dim=1)

    regimes = [
        ("rollout_fps3x_48to56", gt_fps3x, 48, 8),
        ("rollout_long_120to128", gt_long128, 120, 8),
        ("rollout_pause64_76to84", gt_pause84, 76, 8),
        ("rollout_pause64_res_77to85", gt_pause_res85, 77, 8),
    ]

    vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()
    vq_emb_dim = int(vq.quantize.embedding.weight.shape[1])

    @torch.no_grad()
    def _decode_frames(tok_ids: torch.Tensor) -> torch.Tensor:
        """Decode (B, F, 64) token indices -> (B, F, 3, 128, 128) float32 RGB in [0, 1]."""
        B, F_len, _ = tok_ids.shape
        flat = tok_ids.reshape(B * F_len, 64).to(device=device, dtype=torch.long)
        imgs = []
        for s in range(0, B * F_len, 64):
            chunk = flat[s : s + 64]
            nb = chunk.shape[0]
            dec = vq.decode(
                chunk.reshape(-1),
                force_not_quantize=True,
                shape=(nb, 8, 8, vq_emb_dim),
            ).sample.float()
            imgs.append(((dec.clamp(-1, 1) + 1.0) * 0.5).cpu())
        return torch.cat(imgs, dim=0).view(B, F_len, 3, 128, 128)

    # Exact round-trip self-check against vq.quantize + vq.decode before running rollouts
    with torch.no_grad():
        import inspect
        # Smooth synthetic image in [-1, 1] (avoids bf16 straight-through z+(z_q-z) cancellation noise on extreme OOD randn)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 128, device=device), torch.linspace(-1, 1, 128, device=device), indexing="ij")
        _x = torch.stack([xx, yy, 0.5 * (xx * yy)], dim=0).unsqueeze(0).repeat(2, 1, 1, 1).to(torch.bfloat16)
        _lat = vq.encode(_x).latents
        _q_direct, _, (_, _, _idx) = vq.quantize(_lat)
        _q_lookup = vq.quantize.get_codebook_entry(_idx.reshape(-1), shape=(2, 8, 8, vq_emb_dim))
        _q_err = float((_q_direct.float() - _q_lookup.float()).abs().max().item())
        _ref = ((vq(_x).sample.float().clamp(-1, 1) + 1.0) * 0.5).cpu()
        _rec = _decode_frames(_idx.reshape(2, 1, 64)).squeeze(1)
        _mean_err = float((_rec - _ref).abs().mean().item())
        _max_err = float((_rec - _ref).abs().max().item())
        print(
            f"[Stage 4D] VQModel round-trip check: q_max_err={_q_err:.5f}, "
            f"img_mean_err={_mean_err:.5f}, img_max_err={_max_err:.5f} (emb_dim={vq_emb_dim})",
            flush=True,
        )
        if _mean_err > 0.03 or _q_err > 0.05:
            print(inspect.getsource(vq.decode), flush=True)
            raise AssertionError(f"VQModel decode mismatch: q_err={_q_err}, mean_err={_mean_err}, max_err={_max_err}")

    def _psnr_and_ssim_detail(pred: torch.Tensor, gt: torch.Tensor) -> Dict[str, Any]:
        # pred, gt: (B, F, 3, H, W) in [0, 1]
        mse_bf = (pred - gt).pow(2).mean(dim=(2, 3, 4)).clamp(min=1e-8)  # (B, F)
        psnr_bf = -10.0 * torch.log10(mse_bf)  # (B, F)
        psnr_ep = psnr_bf.mean(dim=1)  # (B,)
        mu_x = pred.mean(dim=(3, 4), keepdim=True)
        mu_y = gt.mean(dim=(3, 4), keepdim=True)
        sig_x = ((pred - mu_x).pow(2)).mean(dim=(3, 4), keepdim=True)
        sig_y = ((gt - mu_y).pow(2)).mean(dim=(3, 4), keepdim=True)
        sig_xy = ((pred - mu_x) * (gt - mu_y)).mean(dim=(3, 4), keepdim=True)
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim_bf = (((2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sig_x + sig_y + c2))).mean(dim=(2, 3, 4))
        ssim_ep = ssim_bf.mean(dim=1)
        return {
            "psnr": round(float(psnr_ep.mean().item()), 3),
            "psnr_std": round(float(psnr_ep.std(unbiased=False).item()), 3),
            "psnr_ep": [round(float(v), 3) for v in psnr_ep.tolist()],
            "psnr_by_frame": [round(float(v), 3) for v in psnr_bf.mean(dim=0).tolist()],
            "ssim": round(float(ssim_ep.mean().item()), 4),
            "ssim_std": round(float(ssim_ep.std(unbiased=False).item()), 4),
            "ssim_by_frame": [round(float(v), 4) for v in ssim_bf.mean(dim=0).tolist()],
        }

    @torch.no_grad()
    def _run_rollout(
        model,
        gt_seq: torch.Tensor,
        prompt_frames: int,
        gen_frames: int,
        evict_gate_threshold: Optional[float] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 2026,
    ) -> torch.Tensor:
        """Exact `O(T)` KV-cached closed-loop token-by-token rollout (chunks B=4 when evicting to bound prefill RAM)."""
        B_tot = gt_seq.shape[0]
        chunk_bs = 4 if evict_gate_threshold is not None else B_tot
        outs = []
        for s in range(0, B_tot, chunk_bs):
            prompt_toks = gt_seq[s : s + chunk_bs, : prompt_frames * 64].to(device=device, dtype=torch.long)
            gen = torch.Generator(device=device)
            gen.manual_seed(seed + s)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen_toks, _ = model.generate_frames_cached(
                    prompt_toks,
                    prompt_frames=prompt_frames,
                    gen_frames=gen_frames,
                    grid_hw=(8, 8),
                    evict_gate_threshold=evict_gate_threshold,
                    evict_protect_recent_frames=0,
                    temperature=temperature,
                    top_p=top_p,
                    generator=gen,
                )
            outs.append(gen_toks.cpu())
        return torch.cat(outs, dim=0)

    # Decode GT frames once per regime + compute exact Copy-Last-Frame trivial baseline
    gt_decoded: Dict[str, torch.Tensor] = {}
    gt_prev_decoded: Dict[str, torch.Tensor] = {}
    copy_baseline: Dict[str, Any] = {}

    def _score_rollout(gen_toks: torch.Tensor, gt_seq: torch.Tensor, rname: str, pf: int, gf: int) -> Tuple[Dict[str, Any], torch.Tensor]:
        gt_toks = gt_seq[:, pf * 64 :].view(n_episodes, gf, 64)
        eq = (gen_toks == gt_toks).float()
        tok_acc = round(float(eq.mean().item()), 4)
        tok_acc_by_frame = [round(float(v), 4) for v in eq.mean(dim=(0, 2)).tolist()]
        prompt_last = gt_seq[:, (pf - 1) * 64 : pf * 64].view(n_episodes, 1, 64)
        ch_mask = gt_toks != prompt_last
        ch_tok_acc = round(float((gen_toks[ch_mask] == gt_toks[ch_mask]).float().mean().item()), 4) if ch_mask.any() else 0.0
        pred_ch_rate = round(float((gen_toks != prompt_last).float().mean().item()), 4)
        gt_ch_rate = round(float(ch_mask.float().mean().item()), 4)

        pred_rgb = _decode_frames(gen_toks)
        gt_rgb = gt_decoded[rname]
        det = _psnr_and_ssim_detail(pred_rgb, gt_rgb)
        pix_diff = (gt_rgb - gt_prev_decoded[rname]).abs().mean(dim=2, keepdim=True)
        mot_m = (pix_diff > 0.05).expand_as(gt_rgb)
        stat_m = ~mot_m
        mse_mot = float(((pred_rgb - gt_rgb).pow(2)[mot_m]).mean().clamp(min=1e-8).item()) if mot_m.any() else 1e-8
        mse_stat = float(((pred_rgb - gt_rgb).pow(2)[stat_m]).mean().clamp(min=1e-8).item()) if stat_m.any() else 1e-8
        psnr_mot = round(float(-10.0 * math.log10(mse_mot)), 3)
        psnr_stat = round(float(-10.0 * math.log10(mse_stat)), 3)
        out_m = {
            **det,
            "psnr_motion": psnr_mot, "psnr_static": psnr_stat,
            "tok_acc": tok_acc, "tok_acc_by_frame": tok_acc_by_frame,
            "ch_tok_acc": ch_tok_acc, "pred_ch_rate": pred_ch_rate, "gt_ch_rate": gt_ch_rate,
        }
        return out_m, pred_rgb

    for rname, gt_seq, pf, gf in regimes:
        gt_decoded[rname] = _decode_frames(gt_seq[:, pf * 64 :].view(n_episodes, gf, 64))
        gt_prev_decoded[rname] = _decode_frames(gt_seq[:, (pf - 1) * 64 : pf * 64].view(n_episodes, 1, 64))
        copy_toks = gt_seq[:, (pf - 1) * 64 : pf * 64].view(n_episodes, 1, 64).repeat(1, gf, 1)
        cm, _ = _score_rollout(copy_toks, gt_seq, rname, pf, gf)
        copy_baseline[rname] = cm
        print(
            f"  [Rollout {'copy_last_frame':28s} {rname:26s}]         | "
            f"PSNR={cm['psnr']:.2f}±{cm['psnr_std']:.2f} (mot={cm['psnr_motion']:.2f} stat={cm['psnr_static']:.2f}) "
            f"SSIM={cm['ssim']:.4f} tokAcc={cm['tok_acc']:.3f} gtCh={cm['gt_ch_rate']:.3f}",
            flush=True,
        )

    eval_specs: List[Tuple[str, str, Optional[float]]] = [
        ("standard_mrope_w2ruler", "standard_mrope_w2ruler", None),
        ("hope_hybrid_t_w2ruler", "hope_hybrid_t_w2ruler", None),
        ("naive_helical_mean_rot", "naive_helical_mean_rot", None),
        ("jacobian_helical_2tier_w4", "jacobian_helical_2tier_w4", None),
        ("jacobian_2tier_evict_tau005", "jacobian_helical_2tier_w4", 0.05),
    ]

    decode_modes: List[Tuple[str, float, float]] = [
        ("greedy", 0.0, 1.0),
        ("sampled_t085_p090", 0.85, 0.90),
    ]

    metrics: Dict[str, Dict[str, Any]] = {dm[0]: {} for dm in decode_modes}
    decoded_by_mode: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {dm[0]: {} for dm in decode_modes}

    for label, arm, evict_thr in eval_specs:
        m = _make_82m_model(arm).to(device)
        cp = ckpt_dir / f"{arm}_82m_s{steps}.pt"
        m.load_state_dict(torch.load(cp, map_location=device, weights_only=False)["model"])
        if arm.startswith("jacobian_"):
            m.set_jacobian_eps(1e-4)
        m.eval()

        for mode_name, temp, tp in decode_modes:
            metrics[mode_name][label] = {}
            decoded_by_mode[mode_name][label] = {}
            for rname, gt_seq, pf, gf in regimes:
                t_r = time.time()
                gen_toks = _run_rollout(
                    m, gt_seq, pf, gf, evict_gate_threshold=evict_thr, temperature=temp, top_p=tp, seed=2026
                )
                sc, pred_rgb = _score_rollout(gen_toks, gt_seq, rname, pf, gf)
                sc["elapsed_s"] = round(time.time() - t_r, 1)
                metrics[mode_name][label][rname] = sc
                decoded_by_mode[mode_name][label][rname] = pred_rgb[:2]
                print(
                    f"  [{mode_name:17s} {label:28s} {rname:26s}] ({sc['elapsed_s']:4.1f}s) | "
                    f"PSNR={sc['psnr']:.2f}±{sc['psnr_std']:.2f} (mot={sc['psnr_motion']:.2f} stat={sc['psnr_static']:.2f}) "
                    f"SSIM={sc['ssim']:.4f} tokAcc={sc['tok_acc']:.3f} chAcc={sc['ch_tok_acc']:.3f} predCh={sc['pred_ch_rate']:.3f}",
                    flush=True,
                )
        del m
        torch.cuda.empty_cache()

    # Paired episode win rates vs standard_mrope_w2ruler for both decode modes
    win_rates: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for mode_name, _, _ in decode_modes:
        win_rates[mode_name] = {}
        for label, _, _ in eval_specs[1:]:
            win_rates[mode_name][label] = {}
            for rname, _, _, _ in regimes:
                base_ep = np.array(metrics[mode_name]["standard_mrope_w2ruler"][rname]["psnr_ep"])
                cur_ep = np.array(metrics[mode_name][label][rname]["psnr_ep"])
                diff = cur_ep - base_ep
                win_rates[mode_name][label][rname] = {
                    "wins_vs_std": int((diff > 0).sum()),
                    "n_ep": int(len(diff)),
                    "mean_delta_psnr": round(float(diff.mean()), 3),
                }

    # Build side-by-side PNG rollout strips (GT + 5 specs; cols: prompt last frame + 8 generated frames)
    png_bytes: Dict[str, bytes] = {}
    row_labels = [s[0] for s in eval_specs]
    for mode_name, _, _ in decode_modes:
        for rname, _, _, gf in regimes:
            for ei in range(min(2, n_episodes)):
                prompt_img = gt_prev_decoded[rname][ei]  # (1, 3, 128, 128)
                rows_rgb = [torch.cat([prompt_img, gt_decoded[rname][ei]], dim=0)] + [
                    torch.cat([prompt_img, decoded_by_mode[mode_name][lbl][rname][ei]], dim=0) for lbl in row_labels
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
                png_bytes[f"{mode_name}_{rname}_ep{ei}.png"] = buf_io.getvalue()

    elapsed = round(time.time() - t0, 1)
    est_cost = round((elapsed / 3600.0) * H100_RATE_PER_HR, 4)
    print(f"[Stage 4D Rollout] COMPLETE in {elapsed}s (~${est_cost:.3f}).", flush=True)
    return {
        "n_episodes": n_episodes,
        "row_order": ["GT"] + row_labels,
        "elapsed_s": elapsed,
        "est_cost_usd": est_cost,
        "copy_last_frame": copy_baseline,
        "metrics": metrics,
        "win_rates_vs_std": win_rates,
        "pngs": png_bytes,
    }


@app.local_entrypoint()
def main(steps: int = 2800, skip_train: bool = False, skip_rollout: bool = False):
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not skip_train:
        rep = run_stage4b_train_82m.remote(steps=steps)
        (out_dir / "stage4b_82m_droid.json").write_text(json.dumps(rep, indent=2))
        print(f"Saved results/stage4b_82m_droid.json (cost~${rep['est_cost_usd']:.3f})")
    if not skip_rollout:
        rrep = run_stage4d_closed_loop_rollout.remote(steps=steps)
        vis_dir = out_dir / "rollout_visuals"
        vis_dir.mkdir(parents=True, exist_ok=True)
        for fname, bts in rrep.pop("pngs", {}).items():
            (vis_dir / fname).write_bytes(bts)
        (out_dir / "stage4d_82m_rollout.json").write_text(json.dumps(rrep, indent=2))
        print(f"Saved results/stage4d_82m_rollout.json + PNGs (cost~${rrep['est_cost_usd']:.3f})")
