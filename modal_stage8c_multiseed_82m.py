"""Stage 8C (Cap: $6.20, expected ~$4.60 H100): `82M` Unconditional DROID Multi-Seed Closure + `82M` VideoRoPE!

Pre-registered in `PREREG_STAGE8_PHASE2_ACTION_COND_AND_MULTISEED.md` Section 3:
  - Exact Stage 4B/6 corpus (`/vol/droid_vq8x8_v1/`, `836k` real `15 fps` frames, identical eval clips `rng=2026`).
  - Trains `2,100` steps (`compiled + FlexAttention`, WGMMA `d_ff = 2048 / 2016`, canonical `eps_anneal = 0.20 * steps`
    = `420` steps, `best-val` on `clips_id24` every `100` steps) for:
      1. `seeds {101, 202}` x 4 core arms (`standard_mrope_w2ruler`, `standard_mrope_2tier_w4`,
         `naive_helical_mean_rot`, `jacobian_helical_2tier_w4`) -> 8 runs (`~7 min/run`, `~$0.52/run`).
      2. `seed = 42` for `videorope_lowfreq_w2ruler` (`82M` VideoRoPE baseline completing all 6 families!).
  - Full canonical Table-2 Evals A-E (`id24 f1..24`, `fps3x f48..72`, `long144 f96..144` Ov/Ch/St + strict
    `Mid-ReExp 24+` + `Non-ReExp`, `Pause64 f76_ch & dall`, eviction `tau=0.05` on `144f` & `Pause64` vs
    matched `Sink(2)+W` on baselines + `naive+vault_mscale`).
  - Saves checkpoints to `/vol/droid_wm_82m_v1/{arm}_82m_s2100_seed{seed}.pt` and writes complete JSON to
    `results/stage8c_82m_multiseed.json`.

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run modal_stage8c_multiseed_82m.py
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage8c-82m-multiseed"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy>=1.26.0")
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)


@app.function(
    image=image,
    gpu="H100",
    timeout=7200,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_one_82m_arm_seed(
    arm: str,
    seed: int,
    steps: int = 2100,
    batch_size: int = 32,
    micro_bs: int = 8,
    lr_max: float = 4e-4,
    lr_min: float = 4e-5,
) -> Dict[str, Any]:
    """Train and run full canonical Evals A-E for ONE `(arm, seed)` `82M` DROID model (parallelizable via `.starmap`!)."""
    import gc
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

    data_dir = Path("/vol/droid_vq8x8_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_v1")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    eps_all = index["episodes"]
    train_eps = [e for e in eps_all if (not e["is_val"]) and e["length"] >= 72]
    val_eps_160 = [e for e in eps_all if e["is_val"] and e["length"] >= 160]

    # Exact bit-identical eval clip selection to Stage 4B & Stage 6!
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

    # Support `videorope_lowfreq_w2ruler` cleanly via BaselineMRoPEGQA!
    torch.manual_seed(seed)
    model = VideoWorldModel(
        arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
        d_head=64, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean", ruler_window_frames=2,
    ).to(device)
    n_params = model.count_parameters()
    is_hel = arm in ("naive_helical_mean_rot", "jacobian_helical_2tier_w4")
    is_jac = arm.startswith("jacobian_")
    ckpt_path = ckpt_dir / f"{arm}_82m_s{steps}_seed{seed}.pt"

    if ckpt_path.exists():
        st_ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        dff_ck = VideoWorldModel.infer_dff_from_state_dict(st_ck["model"])
        if dff_ck != int(model.blocks[0].mlp.w_down.weight.shape[1]):
            model = VideoWorldModel(
                arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
                d_head=64, d_ff=dff_ck, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean", ruler_window_frames=2,
            ).to(device)
        model.load_state_dict(st_ck["model"])
        if is_jac:
            model.set_jacobian_eps(1e-4)
        train_s = float(st_ck.get("train_s", 0.0))
        best_step = int(st_ck.get("best_step", steps))
        print(f"[Stage 8C] Reused cached {ckpt_path.name} (best@{best_step})", flush=True)
    else:
        print(f"[Stage 8C] Training 82M {arm} seed={seed} ({n_params/1e6:.2f}M, d_ff={model.blocks[0].mlp.w_down.weight.shape[1]})...", flush=True)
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
        tr_w = np.array([max(1, e["length"] - 70) for e in train_eps], dtype=np.float64)
        tr_w /= tr_w.sum()

        def _sample_batch(bs: int) -> torch.Tensor:
            ch = rng_tr.choice(len(train_eps), size=bs, replace=True, p=tr_w)
            rows = []
            for ci in ch:
                e = train_eps[int(ci)]
                max_st = max(0, e["length"] - (24 - 1) * 3 - 1)
                st_f = int(rng_tr.integers(0, max_st + 1)) if max_st > 0 else 0
                rows.append(all_tokens[e["offset"] + st_f : e["offset"] + st_f + 24 * 3 : 3].reshape(-1))
            return torch.stack(rows, dim=0).to(device=device, dtype=torch.long)

        grad_accum = batch_size // micro_bs
        warmup_st = max(40, steps // 10)
        eps_ann_st = max(40, steps // 5)  # canonical 20% = 420 steps!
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % 100 == 0 or step == steps:
                ce_v, _, _ = _compute_ce(model, clips_id24, 24, eval_bs=16)
                v_ov = _sum_ce(ce_v, clips_id24, 1, 24)["ov"]
                if (not is_jac or step >= eps_ann_st) and v_ov < best_val:
                    best_val = v_ov
                    best_step = step
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if step % 350 == 0 or step == steps:
                    print(f"  [8C {arm:24s} s{seed}] step {step:4d}/{steps} | val={v_ov:.4f} (best={best_val:.4f}@{best_step}) | {time.time()-t_tr0:.1f}s", flush=True)

        train_s = time.time() - t_tr0
        if best_sd is not None:
            model.load_state_dict(best_sd)
        if is_jac:
            model.set_jacobian_eps(1e-4)
        torch.save({"model": model.state_dict(), "best_val": best_val, "best_step": best_step, "train_s": train_s, "n_params": n_params}, ckpt_path)
        vol.commit()
        del run_m, opt

    # Full canonical Table-2 Evals A-E
    ce_id, _, _ = _compute_ce(model, clips_id24, 24, eval_bs=16)
    ce_fps, _, _ = _compute_ce(model, clips_fps72, 72, eval_bs=8)
    ce_144, _, _ = _compute_ce(model, clips_long144, 144, eval_bs=4)
    ce_p88, _, _ = _compute_ce(model, clips_pause88, 88, eval_bs=8)

    ce_144_f = torch.zeros((48, 144, 64), dtype=torch.float32)
    ce_144_f.view(48, -1)[:, 1:] = ce_144
    unp_post_ch = _sum_ce(ce_id, clips_id24, 12, 24)["ch"]
    p_f76 = _sum_ce(ce_p88, clips_pause88, 76, 77)
    p_post = _sum_ce(ce_p88, clips_pause88, 76, 88)

    rec: Dict[str, Any] = {
        "arm": arm,
        "seed": seed,
        "n_params": n_params,
        "best_step": best_step,
        "train_s": round(train_s, 1),
        "id24_f1_24": _sum_ce(ce_id, clips_id24, 1, 24),
        "fps3x_f48_72": _sum_ce(ce_fps, clips_fps72, 48, 72),
        "long144_f96_144": _sum_ce(ce_144, clips_long144, 96, 144),
        "long144_mid_reexp_24plus": round(float(ce_144_f[mid144].mean().item()), 4),
        "long144_non_reexp_ch": round(float(ce_144_f[non144].mean().item()), 4),
        "pause64_f76_ch": p_f76["ch"],
        "pause64_post_ch": p_post["ch"],
        "pause64_dall_post_ch": round(p_post["ch"] - unp_post_ch, 4),
    }

    sub144, sub_p = clips_long144[:16], clips_pause88[:16]
    if is_hel:
        wp = 0 if is_jac else 4
        _, _, lp_r144 = _compute_ce(model, sub144, 144, eval_bs=2, return_logprobs_slice=(96, 144))
        ce_ev144, ret144, lp_ev144 = _compute_ce(
            model, sub144, 144, eval_bs=2, evict_gate_threshold=0.05, evict_protect_recent_frames=wp, return_logprobs_slice=(96, 144)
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
                model, sub144, 144, eval_bs=2, evict_gate_threshold=0.005, evict_protect_recent_frames=0, return_logprobs_slice=(96, 144)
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
        if arm == "naive_helical_mean_rot":
            for blk in model.blocks:
                blk.attn.set_vault_mscale(True, orig_max_len=24 * 64, coeff=0.10, power=1.0)
            ce_ms, _, _ = _compute_ce(model, clips_long144, 144, eval_bs=4)
            ce_ms_f = torch.zeros((48, 144, 64), dtype=torch.float32)
            ce_ms_f.view(48, -1)[:, 1:] = ce_ms
            rec["vault_mscale_144f"] = {
                "f96_144": _sum_ce(ce_ms, clips_long144, 96, 144),
                "mid_reexp_24plus": round(float(ce_ms_f[mid144].mean().item()), 4),
            }
    else:
        ce_sw, ret_sw, _ = _compute_ce(model, sub144, 144, eval_bs=2, sink_window_frames=(2, 22))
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
    print(
        f"[Stage 8C DONE {arm:24s} s{seed}] ID={rec['id24_f1_24']['ov']:.4f} | "
        f"FPS3x={rec['fps3x_f48_72']['ov']:.4f}/{rec['fps3x_f48_72']['ch']:.4f} | "
        f"144f={rec['long144_f96_144']['ov']:.4f}/{rec['long144_f96_144']['ch']:.4f} Mid={rec['long144_mid_reexp_24plus']:.4f} | "
        f"P64 f76_ch={rec['pause64_f76_ch']:.4f} dall={rec['pause64_dall_post_ch']:+.4f} | ${rec['est_cost_usd']:.3f}",
        flush=True,
    )
    return rec


@app.local_entrypoint()
def main() -> None:
    jobs: List[Tuple[str, int]] = [
        ("standard_mrope_w2ruler", 101),
        ("standard_mrope_w2ruler", 202),
        ("standard_mrope_2tier_w4", 101),
        ("standard_mrope_2tier_w4", 202),
        ("naive_helical_mean_rot", 101),
        ("naive_helical_mean_rot", 202),
        ("jacobian_helical_2tier_w4", 101),
        ("jacobian_helical_2tier_w4", 202),
        ("videorope_lowfreq_w2ruler", 42),
    ]
    # Run in parallel batches of 3 H100s (same total GPU-seconds, 3x faster wall clock!)
    all_runs: List[Dict[str, Any]] = []
    for s in range(0, len(jobs), 3):
        batch = jobs[s : s + 3]
        print(f"Launching Stage 8C parallel batch: {batch}", flush=True)
        for res in run_one_82m_arm_seed.starmap(batch):
            all_runs.append(res)

    tot_cost = round(sum(r["est_cost_usd"] for r in all_runs), 3)
    out = {"runs": all_runs, "total_est_cost_usd": tot_cost}
    out_p = Path("results/stage8c_82m_multiseed.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p} | {len(all_runs)} runs | total_cost=${tot_cost}")
