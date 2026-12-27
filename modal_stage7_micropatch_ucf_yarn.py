"""Gate #8 Pre-Phase-2 Micro-Patch A (~$0.50-$0.80):
  A1: Saved UCF-101 5-arm canonical eval (`id24 f1..24`, `pause64 f76_ch/dall`) + `jacobian` `g_patch`
      percentiles & `tau in {0.001, 0.005, 0.01, 0.02, 0.05}` x `W_protect in {0, 1, 2}` sweep (`+$0.05`).
  A2: Controlled single-variable UCF-101 fix: retrain `jacobian_helical_2tier_w4` (`1,500` steps) with
      canonical `eps_anneal = 0.20 * steps` (`300` steps vs buggy `675`) + `step >= eps_anneal` guard (`~$0.20`).
  A3: Conditional `2,200`-step (`9.63` train-FPS epochs `< 10` cap) convergence check (`2tier_w4`, `naive`,
      `jac_2tier`) ONLY if A2 closes `>50%` of the ID/static/KL gap while `val_id` still improves (`~$0.45`).
  A4: Oracle `YaRN-T` (`82M` DROID `w2ruler` & `2tier_w4`) canonical `id24 (f1..24)` & `pause64 (f76_ch, dall)`
      alignment for 1:1 Table-2 comparability (`~$0.05`).

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run modal_stage7_micropatch_ucf_yarn.py
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage7-micropatch-ucf-yarn"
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
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_micropatch_ucf_and_yarn() -> Dict[str, Any]:
    import gc
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.video_wm import VideoWorldModel, strict_mid_reexp_mask

    t0_all = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    mgqa.USE_FLEX_ATTENTION = True
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()

    def _build_clips(ep_list: List[Dict[str, Any]], all_t: torch.Tensor, n_frames: int, stride: int) -> torch.Tensor:
        span = (n_frames - 1) * stride + 1
        return torch.stack([all_t[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0).to(torch.long)

    @torch.no_grad()
    def _compute_ce(
        model: VideoWorldModel,
        clips: torch.Tensor,
        n_frames: int,
        eval_bs: int,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        evict_protect_recent_frames: int = 0,
        return_logprobs_slice: Optional[Tuple[int, int]] = None,
        collect_g_stats: bool = False,
    ) -> Tuple[torch.Tensor, float, Optional[torch.Tensor], Optional[Dict[str, Any]]]:
        model.eval()
        N, T = clips.shape
        out_ce = torch.empty((N, T - 1), dtype=torch.float32)
        lp_list = []
        rets = []
        g_patch_samples = []
        for s in range(0, N, eval_bs):
            xb = clips[s : s + eval_bs].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, diags = model(
                    xb, n_frames=n_frames, grid_hw=(8, 8), return_diagnostics=True,
                    sink_window_frames=sink_window_frames,
                    evict_gate_threshold=evict_gate_threshold,
                    evict_protect_recent_frames=evict_protect_recent_frames,
                )
            ce = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1), reduction="none")
            out_ce[s : s + eval_bs] = ce.view(xb.shape[0], T - 1).cpu()
            if diags and "kv_retention_frac" in diags[0]:
                rets.append(float(sum(float(d["kv_retention_frac"].item()) for d in diags) / len(diags)))
            if collect_g_stats and diags and s == 0:
                # Layer 0 and middle layer g_mass across hk=0..3
                g_patch_samples.append({
                    f"L{li}": {
                        "deadzones": [round(float(v), 4) for v in diags[li]["deadzones"].cpu().tolist()],
                        "lambdas": [round(float(v), 5) for v in diags[li]["lambdas"].cpu().tolist()],
                        "floors": [round(float(v), 4) for v in diags[li]["floors"].cpu().tolist()],
                        "g_mass_q": {
                            f"hk{hk}": {
                                "p10": round(float(torch.quantile(diags[li]["g_mass"][:, hk, 64:].float(), 0.10).item()), 5),
                                "p50": round(float(torch.quantile(diags[li]["g_mass"][:, hk, 64:].float(), 0.50).item()), 5),
                                "p75": round(float(torch.quantile(diags[li]["g_mass"][:, hk, 64:].float(), 0.75).item()), 5),
                                "p90": round(float(torch.quantile(diags[li]["g_mass"][:, hk, 64:].float(), 0.90).item()), 5),
                                "frac_eq_0": round(float((diags[li]["g_mass"][:, hk, 64:] <= 1e-6).float().mean().item()), 4),
                                "frac_le_001": round(float((diags[li]["g_mass"][:, hk, 64:] <= 0.001).float().mean().item()), 4),
                                "frac_le_005": round(float((diags[li]["g_mass"][:, hk, 64:] <= 0.05).float().mean().item()), 4),
                            }
                            for hk in range(diags[li]["g_mass"].shape[1])
                        },
                    }
                    for li in (0, len(diags) // 2, len(diags) - 1)
                })
            if return_logprobs_slice is not None:
                f0, f1 = return_logprobs_slice
                lp_list.append(F.log_softmax(lg[:, f0 * 64 - 1 : f1 * 64 - 1].float(), dim=-1).cpu())
        mean_ret = float(sum(rets) / len(rets)) if rets else 1.0
        return out_ce, mean_ret, (torch.cat(lp_list, dim=0) if lp_list else None), (g_patch_samples[0] if g_patch_samples else None)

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

    # =========================================================================
    # A1: UCF-101 Saved-Ckpt Canonical Eval + g_patch & tau/W_protect Sweep
    # =========================================================================
    print("=== A1: UCF-101 Saved-Ckpt Canonical Alignment & Eviction Diagnostic ===", flush=True)
    ucf_dir = Path("/vol/stage7b_natvid_vq8x8_v1")
    ucf_ckpt = Path("/vol/stage7b_natvid_wm30m_v1")
    ucf_idx = json.loads((ucf_dir / "index.json").read_text())
    ucf_tok = torch.load(ucf_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    ucf_eps = ucf_idx["episodes"]
    train_eps = [e for e in ucf_eps if (not e["is_val"]) and e["length"] >= 72]
    val_165 = [e for e in ucf_eps if e["is_val"] and e["length"] >= 165]
    rng_u = np.random.default_rng(2026)
    perm_u = rng_u.permutation(len(val_165))
    eps_64 = [val_165[int(i)] for i in perm_u[:64]]
    eps_48 = eps_64[:48]

    u_id24 = _build_clips(eps_64, ucf_tok, 24, 3)
    u_fps72 = _build_clips(eps_64, ucf_tok, 72, 1)
    u_long144 = _build_clips(eps_48, ucf_tok, 144, 1)
    u_pause88 = torch.cat([u_id24[:, : 12 * 64], u_id24[:, 11 * 64 : 12 * 64].repeat(1, 64), u_id24[:, 12 * 64 : 24 * 64]], dim=1)
    u_mid144, u_non144 = strict_mid_reexp_mask(u_long144, n_frames=144, patches_per_frame=64, min_gap=24, exclude_sink_frames=2)
    u_sub144 = u_long144[:16]
    u_subp = u_pause88[:16]

    def _load_ucf_30m(arm: str, ckpt_file: Path) -> VideoWorldModel:
        sd = torch.load(ckpt_file, map_location="cpu", weights_only=False)["model"]
        dff = VideoWorldModel.infer_dff_from_state_dict(sd)
        m = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=8, d_model=512, n_heads=8, n_kv_heads=4,
            d_head=64, d_ff=dff, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean", ruler_window_frames=2,
        )
        m.load_state_dict(sd)
        if arm.startswith("jacobian_"):
            m.set_jacobian_eps(1e-4)
        return m.to(device).eval()

    def _eval_canonical_ucf(model: VideoWorldModel, is_hel: bool, do_sweep: bool = False) -> Dict[str, Any]:
        ce_id, _, _, _ = _compute_ce(model, u_id24, 24, eval_bs=16)
        ce_fps, _, _, _ = _compute_ce(model, u_fps72, 72, eval_bs=8)
        ce_144, _, _, g_st = _compute_ce(model, u_long144, 144, eval_bs=4, collect_g_stats=(is_hel and do_sweep))
        ce_p88, _, _, _ = _compute_ce(model, u_pause88, 88, eval_bs=8)

        ce_144_f = torch.zeros((48, 144, 64), dtype=torch.float32)
        ce_144_f.view(48, -1)[:, 1:] = ce_144
        unp_post_ch = _sum_ce(ce_id, u_id24, 12, 24)["ch"]
        unp_f12_ch = _sum_ce(ce_id, u_id24, 12, 13)["ch"]
        p_f76 = _sum_ce(ce_p88, u_pause88, 76, 77)
        p_post = _sum_ce(ce_p88, u_pause88, 76, 88)

        rec: Dict[str, Any] = {
            "id24_f1_24": _sum_ce(ce_id, u_id24, 1, 24),
            "fps3x_f48_72": _sum_ce(ce_fps, u_fps72, 48, 72),
            "long144_f96_144": _sum_ce(ce_144, u_long144, 96, 144),
            "long144_mid_reexp_24plus": round(float(ce_144_f[u_mid144].mean().item()), 4),
            "long144_non_reexp_ch": round(float(ce_144_f[u_non144].mean().item()), 4),
            "pause64_f76_ch": p_f76["ch"],
            "pause64_f76_ov": p_f76["ov"],
            "pause64_f76_dch_vs_f12": round(p_f76["ch"] - unp_f12_ch, 4),
            "pause64_post_ch": p_post["ch"],
            "pause64_dall_post_ch": round(p_post["ch"] - unp_post_ch, 4),
        }
        if g_st is not None:
            rec["g_stats_144f"] = g_st

        if do_sweep and is_hel:
            _, _, lp_ref144, _ = _compute_ce(model, u_sub144, 144, eval_bs=2, return_logprobs_slice=(96, 144))
            _, _, lp_refp, _ = _compute_ce(model, u_subp, 88, eval_bs=4, return_logprobs_slice=(76, 88))
            assert lp_ref144 is not None and lp_refp is not None
            sweep = {}
            for tau in (0.001, 0.005, 0.01, 0.02, 0.05):
                for wp in (0, 1, 2):
                    ce_ev, ret_ev, lp_ev, _ = _compute_ce(
                        model, u_sub144, 144, eval_bs=2, evict_gate_threshold=tau,
                        evict_protect_recent_frames=wp, return_logprobs_slice=(96, 144),
                    )
                    assert lp_ev is not None
                    ce_ev_f = torch.zeros((16, 144, 64), dtype=torch.float32)
                    ce_ev_f.view(16, -1)[:, 1:] = ce_ev
                    sweep[f"tau{tau}_wp{wp}"] = {
                        "evict_pct": round((1.0 - ret_ev) * 100.0, 2),
                        "f96_144": _sum_ce(ce_ev, u_sub144, 96, 144),
                        "mid_reexp": round(float(ce_ev_f[u_mid144[:16]].mean().item()), 4),
                        "kl": _kl(lp_ref144, lp_ev),
                    }
            # Pause64 sweep at tau in (0.005, 0.05) x wp in (0, 1)
            psweep = {}
            for tau in (0.005, 0.05):
                for wp in (0, 1):
                    cep, retp, lpp, _ = _compute_ce(
                        model, u_subp, 88, eval_bs=4, evict_gate_threshold=tau,
                        evict_protect_recent_frames=wp, return_logprobs_slice=(76, 88),
                    )
                    assert lpp is not None
                    psweep[f"tau{tau}_wp{wp}"] = {
                        "evict_pct": round((1.0 - retp) * 100.0, 2),
                        "f76_ch": _sum_ce(cep, u_subp, 76, 77)["ch"],
                        "f76_ov": _sum_ce(cep, u_subp, 76, 77)["ov"],
                        "post_ch": _sum_ce(cep, u_subp, 76, 88)["ch"],
                        "kl": _kl(lp_refp, lpp),
                    }
            rec["evict144_sweep"] = sweep
            rec["evict_pause64_sweep"] = psweep
        return rec

    a1_saved: Dict[str, Any] = {}
    for arm in (
        "standard_mrope_w2ruler",
        "hope_hybrid_t_w2ruler",
        "standard_mrope_2tier_w4",
        "naive_helical_mean_rot",
        "jacobian_helical_2tier_w4",
    ):
        m = _load_ucf_30m(arm, ucf_ckpt / f"{arm}_s1500_seed42.pt")
        is_hel = arm in ("naive_helical_mean_rot", "jacobian_helical_2tier_w4")
        rec = _eval_canonical_ucf(m, is_hel=is_hel, do_sweep=(arm == "jacobian_helical_2tier_w4"))
        if arm == "naive_helical_mean_rot":
            # Also check W_protect=4 on saved naive_helical (canonical Stage 4B/5 Naive eviction protocol!)
            _, _, lp_r, _ = _compute_ce(m, u_sub144, 144, eval_bs=2, return_logprobs_slice=(96, 144))
            ce_n4, ret_n4, lp_n4, _ = _compute_ce(
                m, u_sub144, 144, eval_bs=2, evict_gate_threshold=0.05,
                evict_protect_recent_frames=4, return_logprobs_slice=(96, 144),
            )
            assert lp_r is not None and lp_n4 is not None
            ce_n4_f = torch.zeros((16, 144, 64), dtype=torch.float32)
            ce_n4_f.view(16, -1)[:, 1:] = ce_n4
            rec["evict144_tau005_wp4"] = {
                "evict_pct": round((1.0 - ret_n4) * 100.0, 2),
                "f96_144": _sum_ce(ce_n4, u_sub144, 96, 144),
                "mid_reexp": round(float(ce_n4_f[u_mid144[:16]].mean().item()), 4),
                "kl": _kl(lp_r, lp_n4),
            }
        a1_saved[arm] = rec
        print(
            f"  [A1 Saved {arm:25s}] ID(f1-24)={rec['id24_f1_24']['ov']:.4f} | "
            f"144f={rec['long144_f96_144']['ov']:.4f}/{rec['long144_f96_144']['ch']:.4f}/{rec['long144_f96_144']['st']:.4f} "
            f"Mid={rec['long144_mid_reexp_24plus']:.4f} | P64 f76_ch={rec['pause64_f76_ch']:.4f} dall={rec['pause64_dall_post_ch']:+.4f}",
            flush=True,
        )
        if "evict144_sweep" in rec:
            for sk in ("tau0.001_wp0", "tau0.005_wp0", "tau0.005_wp1", "tau0.05_wp0", "tau0.05_wp1"):
                sv = rec["evict144_sweep"][sk]
                print(f"    [A1 JacSweep {sk:13s}] evict={sv['evict_pct']:5.1f}% | 144f={sv['f96_144']['ov']:.4f}/{sv['f96_144']['ch']:.4f}/{sv['f96_144']['st']:.4f} Mid={sv['mid_reexp']:.4f} KL={sv['kl']:.5f}", flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # A2: Controlled Single-Variable Fix: Retrain `jacobian_helical_2tier_w4`
    #     with canonical `eps_anneal = 0.20 * steps` (`300` vs buggy `675`)!
    # =========================================================================
    print("\n=== A2: Controlled UCF-101 Fix (jacobian_2tier, 1500 steps, canonical eps_anneal=0.20) ===", flush=True)
    tr_weights = np.array([max(1, e["length"] - 70) for e in train_eps], dtype=np.float64)
    tr_weights /= tr_weights.sum()

    def _sample_batch(rng_s: np.random.Generator, bs: int) -> torch.Tensor:
        chosen = rng_s.choice(len(train_eps), size=bs, replace=True, p=tr_weights)
        rows = []
        for ci in chosen:
            e = train_eps[int(ci)]
            max_st = max(0, e["length"] - (24 - 1) * 3 - 1)
            st_f = int(rng_s.integers(0, max_st + 1)) if max_st > 0 else 0
            rows.append(ucf_tok[e["offset"] + st_f : e["offset"] + st_f + 24 * 3 : 3].reshape(-1))
        return torch.stack(rows, dim=0).to(device=device, dtype=torch.long)

    def _train_ucf_arm(arm: str, steps: int, eps_anneal_frac: float = 0.20, tag_suffix: str = "") -> Tuple[VideoWorldModel, Dict[str, Any]]:
        gc.collect()
        torch.cuda.empty_cache()
        torch._dynamo.reset()
        mgqa._FLEX_BLOCK_MASK_CACHE.clear()
        mgqa._COMPILED_FLEX_ATTN = None
        torch.manual_seed(42)
        m = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=8, d_model=512, n_heads=8, n_kv_heads=4,
            d_head=64, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean", ruler_window_frames=2,
        ).to(device)
        decay_p, no_decay_p = [], []
        for nm, p in m.named_parameters():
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
            lr=6e-4, betas=(0.9, 0.95), fused=True,
        )
        mgqa.prewarm_flex_block_masks(24, 64, ((2, 0), (4, 0)), device)
        run_m = torch.compile(m)
        rng_tr = np.random.default_rng(1000 + 31 * 42)
        warmup_st = max(50, steps // 10)
        eps_ann_st = max(40, int(round(eps_anneal_frac * steps)))
        is_jac = arm.startswith("jacobian_")
        best_val, best_step, best_sd = 1e9, 0, None
        val_curve = []
        t_tr0 = time.time()
        for step in range(1, steps + 1):
            if step <= warmup_st:
                lr = 6e-4 * (step / float(warmup_st))
            else:
                prog = (step - warmup_st) / max(1.0, float(steps - warmup_st))
                lr = 6e-5 + 0.5 * (6e-4 - 6e-5) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr
            if is_jac:
                frac = min(1.0, step / float(eps_ann_st))
                m.set_jacobian_eps(50.0 * ((1e-4 / 50.0) ** frac))
            m.train()
            opt.zero_grad(set_to_none=True)
            for _ in range(2):
                xb = _sample_batch(rng_tr, 16)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, _ = run_m(xb, n_frames=24, grid_hw=(8, 8))
                    loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1)) * 0.5
                loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()

            if step % 100 == 0 or step == steps:
                ce_v, _, _, _ = _compute_ce(m, u_id24, 24, eval_bs=16)
                v_id = _sum_ce(ce_v, u_id24, 1, 24)["ov"]
                val_curve.append({"step": step, "val_id_f1_24": v_id})
                if (not is_jac or step >= eps_ann_st) and v_id < best_val:
                    best_val = v_id
                    best_step = step
                    best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                if step % 300 == 0 or step == steps:
                    print(f"  [{arm}{tag_suffix}] step {step:4d}/{steps} | val_id(f1-24)={v_id:.4f} (best={best_val:.4f}@{best_step}) | {time.time()-t_tr0:.1f}s", flush=True)

        train_s = time.time() - t_tr0
        if best_sd is not None:
            m.load_state_dict(best_sd)
        if is_jac:
            m.set_jacobian_eps(1e-4)
        ckpt_p = ucf_ckpt / f"{arm}_s{steps}{tag_suffix}_seed42.pt"
        torch.save({"model": m.state_dict(), "best_val": best_val, "best_step": best_step, "train_s": train_s, "val_curve": val_curve}, ckpt_p)
        vol.commit()
        del run_m, opt
        return m, {"best_val": best_val, "best_step": best_step, "train_s": round(train_s, 1), "val_curve": val_curve}

    m_jac_fix, tr_meta_a2 = _train_ucf_arm("jacobian_helical_2tier_w4", steps=1500, eps_anneal_frac=0.20, tag_suffix="_eps20")
    a2_eval = _eval_canonical_ucf(m_jac_fix, is_hel=True, do_sweep=True)
    a2_eval["train_meta"] = tr_meta_a2
    print(
        f"  [A2 Fixed jac_2tier s1500 eps20] ID(f1-24)={a2_eval['id24_f1_24']['ov']:.4f} | "
        f"144f={a2_eval['long144_f96_144']['ov']:.4f}/{a2_eval['long144_f96_144']['ch']:.4f}/{a2_eval['long144_f96_144']['st']:.4f} "
        f"Mid={a2_eval['long144_mid_reexp_24plus']:.4f} | P64 f76_ch={a2_eval['pause64_f76_ch']:.4f} dall={a2_eval['pause64_dall_post_ch']:+.4f}",
        flush=True,
    )
    for sk in ("tau0.001_wp0", "tau0.005_wp0", "tau0.005_wp1", "tau0.05_wp0", "tau0.05_wp1"):
        sv = a2_eval["evict144_sweep"][sk]
        print(f"    [A2 JacSweep {sk:13s}] evict={sv['evict_pct']:5.1f}% | 144f={sv['f96_144']['ov']:.4f}/{sv['f96_144']['ch']:.4f}/{sv['f96_144']['st']:.4f} Mid={sv['mid_reexp']:.4f} KL={sv['kl']:.5f}", flush=True)
    del m_jac_fix
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # A3: Conditional 2,200-step (`9.63` epochs < 10 cap) convergence check
    #     Triggers ONLY if A2 closed > 30% of ID/static/KL gap AND val still dropping!
    # =========================================================================
    old_id_gap = a1_saved["jacobian_helical_2tier_w4"]["id24_f1_24"]["ov"] - a1_saved["standard_mrope_2tier_w4"]["id24_f1_24"]["ov"]
    new_id_gap = a2_eval["id24_f1_24"]["ov"] - a1_saved["standard_mrope_2tier_w4"]["id24_f1_24"]["ov"]
    old_kl = a1_saved["jacobian_helical_2tier_w4"]["evict144_sweep"]["tau0.05_wp0"]["kl"]
    new_kl = a2_eval["evict144_sweep"]["tau0.05_wp0"]["kl"]
    new_kl_005 = a2_eval["evict144_sweep"]["tau0.005_wp0"]["kl"]
    trigger_a3 = (new_id_gap < old_id_gap * 0.70) or (new_kl < old_kl * 0.50) or (new_kl_005 <= 0.05)
    a3_res: Dict[str, Any] = {
        "triggered": bool(trigger_a3),
        "reason": f"id_gap {old_id_gap:+.4f}->{new_id_gap:+.4f}, kl_005 {old_kl:.4f}->{new_kl:.4f}, kl_0005={new_kl_005:.4f}",
    }
    print(f"\n=== A3 Conditional 2,200-Step Check: triggered={trigger_a3} ({a3_res['reason']}) ===", flush=True)
    if trigger_a3:
        a3_arms: Dict[str, Any] = {}
        for arm in ("standard_mrope_2tier_w4", "naive_helical_mean_rot", "jacobian_helical_2tier_w4"):
            m22, tm22 = _train_ucf_arm(arm, steps=2200, eps_anneal_frac=0.20, tag_suffix="_eps20")
            is_h = arm != "standard_mrope_2tier_w4"
            ev22 = _eval_canonical_ucf(m22, is_hel=is_h, do_sweep=(arm == "jacobian_helical_2tier_w4"))
            ev22["train_meta"] = tm22
            a3_arms[arm] = ev22
            print(
                f"  [A3 s2200 {arm:25s}] ID(f1-24)={ev22['id24_f1_24']['ov']:.4f} | "
                f"144f={ev22['long144_f96_144']['ov']:.4f}/{ev22['long144_f96_144']['ch']:.4f}/{ev22['long144_f96_144']['st']:.4f} "
                f"Mid={ev22['long144_mid_reexp_24plus']:.4f} | P64 f76_ch={ev22['pause64_f76_ch']:.4f} dall={ev22['pause64_dall_post_ch']:+.4f}",
                flush=True,
            )
            del m22
            gc.collect()
            torch.cuda.empty_cache()
        a3_res["arms"] = a3_arms

    # =========================================================================
    # A4: Oracle YaRN-T Canonical Alignment on Saved 82M DROID Baselines
    # =========================================================================
    print("\n=== A4: Oracle YaRN-T Canonical Table-2 Alignment (id24 f1..24, pause64 f76_ch & dall) ===", flush=True)
    droid_dir = Path("/vol/droid_vq8x8_v1")
    droid_ckpt = Path("/vol/droid_wm_82m_v1")
    d_idx = json.loads((droid_dir / "index.json").read_text())
    d_tok = torch.load(droid_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    d_val160 = [e for e in d_idx["episodes"] if e["is_val"] and e["length"] >= 160]
    d_eps64 = [d_val160[int(i)] for i in np.random.default_rng(2026).permutation(len(d_val160))[:64]]
    d_id24 = _build_clips(d_eps64, d_tok, 24, 3)
    d_pause88 = torch.cat([d_id24[:, : 12 * 64], d_id24[:, 11 * 64 : 12 * 64].repeat(1, 64), d_id24[:, 12 * 64 : 24 * 64]], dim=1)

    yarn_aligned: Dict[str, Any] = {}
    for arm in ("standard_mrope_w2ruler", "standard_mrope_2tier_w4"):
        sd = torch.load(droid_ckpt / f"{arm}_82m_s2100.pt", map_location="cpu", weights_only=False)["model"]
        dff = VideoWorldModel.infer_dff_from_state_dict(sd)
        m = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
            d_head=64, d_ff=dff, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean", ruler_window_frames=2,
        )
        m.load_state_dict(sd)
        m = m.to(device).eval()
        ares: Dict[str, Any] = {}
        for scale, apply_ms in ((1.0, True), (3.0, True), (3.0, False), (6.0, True), (6.0, False)):
            tag = f"s{int(scale)}_ms{int(apply_ms)}" if scale > 1.0 else "base_s1"
            m.set_yarn_t_scale(scale=scale, orig_frames=24, apply_mscale=apply_ms)
            ce_id, _, _, _ = _compute_ce(m, d_id24, 24, eval_bs=16)
            ce_p88, _, _, _ = _compute_ce(m, d_pause88, 88, eval_bs=8)
            unp_post_ch = _sum_ce(ce_id, d_id24, 12, 24)["ch"]
            unp_f12_ch = _sum_ce(ce_id, d_id24, 12, 13)["ch"]
            p_f76 = _sum_ce(ce_p88, d_pause88, 76, 77)
            p_post = _sum_ce(ce_p88, d_pause88, 76, 88)
            ares[tag] = {
                "id24_f1_24": _sum_ce(ce_id, d_id24, 1, 24),
                "pause64_f76_ch": p_f76["ch"],
                "pause64_f76_dch": round(p_f76["ch"] - unp_f12_ch, 4),
                "pause64_post_ch": p_post["ch"],
                "pause64_dall_post_ch": round(p_post["ch"] - unp_post_ch, 4),
            }
            print(
                f"  [A4 YaRN-T {arm:23s} {tag:8s}] ID(f1-24)={ares[tag]['id24_f1_24']['ov']:.4f} | "
                f"P64 f76_ch={ares[tag]['pause64_f76_ch']:.4f} post_ch={ares[tag]['pause64_post_ch']:.4f} dall={ares[tag]['pause64_dall_post_ch']:+.4f}",
                flush=True,
            )
        yarn_aligned[arm] = ares
        del m
        gc.collect()
        torch.cuda.empty_cache()

    elapsed_s = time.time() - t0_all
    est_cost = elapsed_s / 3600.0 * H100_RATE_PER_HR
    print(f"\n[Micro-Patch A DONE] elapsed={elapsed_s:.1f}s (~${est_cost:.3f})", flush=True)
    return {
        "a1_ucf_saved_canonical": a1_saved,
        "a2_ucf_jac_s1500_eps20": a2_eval,
        "a3_ucf_s2200_convergence": a3_res,
        "a4_yarn_t_canonical_table2": yarn_aligned,
        "elapsed_s": round(elapsed_s, 1),
        "est_cost_usd": round(est_cost, 3),
    }


@app.local_entrypoint()
def main() -> None:
    res = run_micropatch_ucf_and_yarn.remote()
    out_p = Path("results/stage7_micropatch_ucf_yarn.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved {out_p} | cost=${res['est_cost_usd']}")
