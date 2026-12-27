"""Stage 9A (Est $8.80, Cap $10.50 H100): `197M d_head=128` Scaling Law on `4.05M` Action-Conditioned DROID!

Pre-registered in `PREREG_STAGE9_PHASE3_SCALING_AND_HIGHRES.md` Section 4 (Gate #9 approved):
  - Architecture: `16L, d_model=1024, H=8, H_kv=4, d_head=128, d_ff=2816/2784` (WGMMA-aligned, `22/24` T-pairs,
    action_dim=16 with zero-init `RMSNorm(1024)` `act_proj`).
  - Corpus: `/vol/droid_vq8x8_4m_act_v1/` (`4,047,843` frames, exact Stage 8B-v2 `eval_rng=2026` clips so
    `82M -> 197M` is an exact apples-to-apples scaling curve!).
  - 4 core arms (`seed=42`): `standard_mrope_w2ruler`, `standard_mrope_2tier_w4`, `naive_helical_mean_rot`,
    `jacobian_helical_2tier_w4`.
  - Mandatory 50-step smoke gate (`smoke_only=True`, ~$0.08): verifies 0 NaN, peak VRAM, and exact `ms/st` at
    `B=32 (micro_bs=16, ga=2), lr_max=3e-4` before launching all 4 arms.
  - Full run: `3,500` steps @ `B=32` (`172.0M` tok/arm), saving & running full canonical Evals A-E (with strict
    Gate #9 `sub16_dense_144f` subset hygiene!) at BOTH `step 3,000` (exact iso-token `82M -> 197M` point!) AND
    `step 3,500`!

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run modal_stage9a_197m_scaling.py --smoke-only
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run --detach modal_stage9a_197m_scaling.py
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage9a-197m-scaling"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy>=1.26.0")
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)


def _build_action_cond(states_seq: "Any", s_mean: "Any", s_std: "Any", dq3_std: "Any") -> "Any":
    import torch

    s = torch.nan_to_num(states_seq.float(), nan=0.0, posinf=0.0, neginf=0.0)
    q_prev = torch.cat([s[:, :1, :], s[:, :-1, :]], dim=1)
    dq = torch.cat([torch.zeros_like(s[:, :1, :]), s[:, 1:, :] - s[:, :-1, :]], dim=1)
    return torch.cat([((q_prev - s_mean) / s_std).clamp(-10.0, 10.0), (dq / dq3_std).clamp(-10.0, 10.0)], dim=-1)


@app.function(
    image=train_image,
    gpu="H100",
    timeout=1800,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def smoke_gate_197m(micro_bs: int = 16, batch_size: int = 32, lr_max: float = 3e-4) -> Dict[str, Any]:
    """50-step `197M d_head=128` smoke gate (`~$0.08`): checks VRAM, `0` NaN, and exact `ms/step`."""
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.video_wm import VideoWorldModel

    t0 = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    mgqa.USE_FLEX_ATTENTION = True
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()

    data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    all_states = torch.load(data_dir / "states_f16.pt", map_location="cpu", weights_only=True)
    ns = index["norm_stats"]
    s_mean = torch.tensor(ns["state_mean"], device=device, dtype=torch.float32).view(1, 1, 8)
    s_std = torch.tensor(ns["state_std"], device=device, dtype=torch.float32).view(1, 1, 8)
    dq3_std = torch.tensor(ns["dq3_std"], device=device, dtype=torch.float32).view(1, 1, 8)
    train_eps = [e for e in index["episodes"] if (not e["is_val"]) and e["length"] >= 72]

    torch.manual_seed(42)
    model = VideoWorldModel(
        arm="jacobian_helical_2tier_w4", vocab_size=8192, n_layers=16, d_model=1024,
        n_heads=8, n_kv_heads=4, d_head=128, grid_hw=(8, 8), rope_base=10_000.0,
        slot_pool_mode="mean", ruler_window_frames=2, action_dim=16,
    ).to(device)
    n_params = model.count_parameters()
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    mgqa.prewarm_flex_block_masks(24, 64, ((2, 0), (4, 0)), device)
    run_m = torch.compile(model)
    rng = np.random.default_rng(42)
    grad_accum = batch_size // micro_bs
    torch.cuda.reset_peak_memory_stats()

    t_steady0 = 0.0
    n_nan = 0
    last_loss = 0.0
    for step in range(1, 51):
        if step == 11:
            torch.cuda.synchronize()
            t_steady0 = time.time()
        model.set_jacobian_eps(50.0 * ((1e-4 / 50.0) ** min(1.0, step / 700.0)))
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            ch = rng.integers(0, len(train_eps), size=micro_bs)
            t_rows, s_rows = [], []
            for ci in ch:
                e = train_eps[int(ci)]
                st_f = int(rng.integers(0, max(1, e["length"] - 70)))
                sl = slice(e["offset"] + st_f, e["offset"] + st_f + 24 * 3, 3)
                t_rows.append(all_tokens[sl].reshape(-1))
                s_rows.append(all_states[sl])
            xb = torch.stack(t_rows, dim=0).to(device=device, dtype=torch.long)
            ab = _build_action_cond(torch.stack(s_rows, dim=0).to(device), s_mean, s_std, dq3_std)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = run_m(xb, n_frames=24, grid_hw=(8, 8), action_cond=ab)
                loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1)) / float(grad_accum)
            loss.backward()
            last_loss = float(loss.item() * grad_accum)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
        else:
            n_nan += 1
    torch.cuda.synchronize()
    ms_per_step = (time.time() - t_steady0) * 1000.0 / 40.0
    peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
    proj_4arm_usd = 4.0 * ((3500.0 * ms_per_step / 1000.0 + 180.0) / 3600.0) * H100_RATE_PER_HR
    elapsed_s = time.time() - t0
    res = {
        "n_params": n_params,
        "micro_bs": micro_bs,
        "batch_size": batch_size,
        "ms_per_step": round(ms_per_step, 2),
        "tok_per_s": round(49152.0 / (ms_per_step / 1000.0), 1),
        "peak_vram_gb": round(peak_gb, 2),
        "n_skipped_nan": n_nan,
        "step50_loss": round(last_loss, 4),
        "proj_4arm_3500st_usd": round(proj_4arm_usd, 2),
        "SMOKE_PASS": (n_nan == 0) and math.isfinite(last_loss) and (peak_gb < 72.0) and (proj_4arm_usd <= 10.50),
        "elapsed_s": round(elapsed_s, 1),
        "est_cost_usd": round(elapsed_s / 3600.0 * H100_RATE_PER_HR, 3),
    }
    print(f"[Stage 9A SMOKE] {json.dumps(res)}", flush=True)
    return res


@app.function(
    image=train_image,
    gpu="H100",
    timeout=7200,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def train_one_197m(
    arm: str,
    seed: int = 42,
    steps: int = 3500,
    iso_step: int = 3000,
    batch_size: int = 32,
    micro_bs: int = 16,
    lr_max: float = 3e-4,
    lr_min: float = 3e-5,
) -> Dict[str, Any]:
    """Train ONE `197M d_head=128` action-conditioned DROID arm and evaluate BOTH `step 3000` (iso-token) & `step 3500`."""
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

    data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    ckpt_dir = Path("/vol/droid_wm_197m_act_v1")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eval_cache = ckpt_dir / f"{arm}_197m_act_s{steps}_seed{seed}_eval.json"
    if eval_cache.exists():
        print(f"[Stage 9A] Reused cached eval JSON {eval_cache.name}", flush=True)
        return json.loads(eval_cache.read_text())

    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    all_states = torch.load(data_dir / "states_f16.pt", map_location="cpu", weights_only=True)
    ns = index["norm_stats"]
    s_mean = torch.tensor(ns["state_mean"], dtype=torch.float32).view(1, 1, 8)
    s_std = torch.tensor(ns["state_std"], dtype=torch.float32).view(1, 1, 8)
    dq3_std = torch.tensor(ns["dq3_std"], dtype=torch.float32).view(1, 1, 8)

    eps_all = index["episodes"]
    train_eps = [e for e in eps_all if (not e["is_val"]) and e["length"] >= 72]
    val_eps_160 = [e for e in eps_all if e["is_val"] and e["length"] >= 160]

    # Exact Stage 8B-v2 `eval_rng=2026` clips for 1:1 `82M -> 197M` scaling comparison!
    eval_rng = np.random.default_rng(2026)
    val_160_perm = eval_rng.permutation(len(val_eps_160))
    eval_64_eps = [val_eps_160[int(i)] for i in val_160_perm[:64]]
    eval_48_eps = eval_64_eps[:48]

    def _build_clips_and_act(ep_list: List[Dict[str, Any]], n_frames: int, stride: int) -> Tuple[torch.Tensor, torch.Tensor]:
        span = (n_frames - 1) * stride + 1
        toks = torch.stack([all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0).to(torch.long)
        sts = torch.stack([all_states[e["offset"] : e["offset"] + span : stride] for e in ep_list], dim=0)
        return toks, _build_action_cond(sts, s_mean, s_std, dq3_std)

    clips_id24, act_id24 = _build_clips_and_act(eval_64_eps, 24, 3)
    clips_fps72, act_fps72 = _build_clips_and_act(eval_64_eps, 72, 1)
    clips_long144, act_long144 = _build_clips_and_act(eval_48_eps, 144, 1)
    st_id24 = torch.stack([all_states[e["offset"] : e["offset"] + 23 * 3 + 1 : 3] for e in eval_64_eps], dim=0)
    st_pause88 = torch.cat([st_id24[:, :12, :], st_id24[:, 11:12, :].repeat(1, 64, 1), st_id24[:, 12:24, :]], dim=1)
    act_pause88 = _build_action_cond(st_pause88, s_mean, s_std, dq3_std)
    clips_pause88 = torch.cat(
        [clips_id24[:, : 12 * 64], clips_id24[:, 11 * 64 : 12 * 64].repeat(1, 64), clips_id24[:, 12 * 64 : 24 * 64]], dim=1
    )
    mid144, non144 = strict_mid_reexp_mask(clips_long144, n_frames=144, patches_per_frame=64, min_gap=24, exclude_sink_frames=2)

    @torch.no_grad()
    def _compute_ce(
        m: VideoWorldModel,
        clips: torch.Tensor,
        act: torch.Tensor,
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
            ab = act[s : s + eval_bs].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, diags = m(
                    xb, n_frames=n_frames, grid_hw=(8, 8), return_diagnostics=True,
                    sink_window_frames=sink_window_frames,
                    evict_gate_threshold=evict_gate_threshold,
                    evict_protect_recent_frames=evict_protect_recent_frames,
                    action_cond=ab,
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

    is_hel = arm in ("naive_helical_mean_rot", "jacobian_helical_2tier_w4")
    is_jac = arm.startswith("jacobian_")

    def _run_full_eval(m: VideoWorldModel, tag: str) -> Dict[str, Any]:
        ce_id, _, _ = _compute_ce(m, clips_id24, act_id24, 24, eval_bs=16)
        act_z = act_id24.clone()
        act_z[:, :, 8:] = 0.0
        ce_idz, _, _ = _compute_ce(m, clips_id24, act_z, 24, eval_bs=16)
        ce_fps, _, _ = _compute_ce(m, clips_fps72, act_fps72, 72, eval_bs=4)
        ce_144, _, _ = _compute_ce(m, clips_long144, act_long144, 144, eval_bs=2)
        ce_p88, _, _ = _compute_ce(m, clips_pause88, act_pause88, 88, eval_bs=4)

        ce_144_f = torch.zeros((48, 144, 64), dtype=torch.float32)
        ce_144_f.view(48, -1)[:, 1:] = ce_144
        id_s = _sum_ce(ce_id, clips_id24, 1, 24)
        id_z = _sum_ce(ce_idz, clips_id24, 1, 24)
        unp_post_ch = _sum_ce(ce_id, clips_id24, 12, 24)["ch"]
        p_f76 = _sum_ce(ce_p88, clips_pause88, 76, 77)
        p_post = _sum_ce(ce_p88, clips_pause88, 76, 88)

        e_rec: Dict[str, Any] = {
            "id24_f1_24": id_s,
            "id24_zero_dq_delta_ov": round(id_z["ov"] - id_s["ov"], 4),
            "id24_zero_dq_delta_ch": round(id_z["ch"] - id_s["ch"], 4),
            "fps3x_f48_72": _sum_ce(ce_fps, clips_fps72, 48, 72),
            "long144_f96_144": _sum_ce(ce_144, clips_long144, 96, 144),
            "long144_mid_reexp_24plus": round(float(ce_144_f[mid144].mean().item()), 4),
            "long144_non_reexp_ch": round(float(ce_144_f[non144].mean().item()), 4),
            "sub16_dense_144f": {
                "f96_144": _sum_ce(ce_144[:16], clips_long144[:16], 96, 144),
                "mid_reexp_24plus": round(float(ce_144_f[:16][mid144[:16]].mean().item()), 4),
            },
            "pause64_f76_ch": p_f76["ch"],
            "pause64_post_ch": p_post["ch"],
            "pause64_dall_post_ch": round(p_post["ch"] - unp_post_ch, 4),
        }
        sub144, sub_a144 = clips_long144[:16], act_long144[:16]
        sub_p, sub_ap = clips_pause88[:16], act_pause88[:16]
        if is_hel:
            wp = 0 if is_jac else 4
            _, _, lp_r144 = _compute_ce(m, sub144, sub_a144, 144, eval_bs=2, return_logprobs_slice=(96, 144))
            ce_ev, ret_ev, lp_ev = _compute_ce(
                m, sub144, sub_a144, 144, eval_bs=2, evict_gate_threshold=0.05, evict_protect_recent_frames=wp, return_logprobs_slice=(96, 144)
            )
            assert lp_r144 is not None and lp_ev is not None
            ce_ev_f = torch.zeros((16, 144, 64), dtype=torch.float32)
            ce_ev_f.view(16, -1)[:, 1:] = ce_ev
            e_rec["evict144_tau005"] = {
                "w_protect": wp,
                "evict_pct": round((1.0 - ret_ev) * 100.0, 2),
                "f96_144": _sum_ce(ce_ev, sub144, 96, 144),
                "mid_reexp_24plus": round(float(ce_ev_f[mid144[:16]].mean().item()), 4),
                "kl": _kl(lp_r144, lp_ev),
            }
            if is_jac:
                ce_ev0, ret_ev0, lp_ev0 = _compute_ce(
                    m, sub144, sub_a144, 144, eval_bs=2, evict_gate_threshold=0.005, evict_protect_recent_frames=0, return_logprobs_slice=(96, 144)
                )
                assert lp_ev0 is not None
                ce_ev0_f = torch.zeros((16, 144, 64), dtype=torch.float32)
                ce_ev0_f.view(16, -1)[:, 1:] = ce_ev0
                e_rec["evict144_tau0005"] = {
                    "w_protect": 0,
                    "evict_pct": round((1.0 - ret_ev0) * 100.0, 2),
                    "f96_144": _sum_ce(ce_ev0, sub144, 96, 144),
                    "mid_reexp_24plus": round(float(ce_ev0_f[mid144[:16]].mean().item()), 4),
                    "kl": _kl(lp_r144, lp_ev0),
                }
            _, _, lp_rp = _compute_ce(m, sub_p, sub_ap, 88, eval_bs=4, return_logprobs_slice=(76, 88))
            ce_ep, ret_ep, lp_ep = _compute_ce(
                m, sub_p, sub_ap, 88, eval_bs=4, evict_gate_threshold=0.05, evict_protect_recent_frames=wp, return_logprobs_slice=(76, 88)
            )
            assert lp_rp is not None and lp_ep is not None
            e_rec["evict_pause64_tau005"] = {
                "evict_pct": round((1.0 - ret_ep) * 100.0, 2),
                "f76_ch": _sum_ce(ce_ep, sub_p, 76, 77)["ch"],
                "post_ch": _sum_ce(ce_ep, sub_p, 76, 88)["ch"],
                "kl": _kl(lp_rp, lp_ep),
            }
        else:
            ce_sw, ret_sw, _ = _compute_ce(m, sub144, sub_a144, 144, eval_bs=2, sink_window_frames=(2, 22))
            ce_sw_f = torch.zeros((16, 144, 64), dtype=torch.float32)
            ce_sw_f.view(16, -1)[:, 1:] = ce_sw
            e_rec["sink2_w22_144f"] = {
                "kv_retention_frac": round(ret_sw, 4),
                "f96_144": _sum_ce(ce_sw, sub144, 96, 144),
                "mid_reexp_24plus": round(float(ce_sw_f[mid144[:16]].mean().item()), 4),
            }
            ce_psw, ret_psw, _ = _compute_ce(m, sub_p, sub_ap, 88, eval_bs=4, sink_window_frames=(2, 22))
            e_rec["sink2_w22_pause64"] = {
                "kv_retention_frac": round(ret_psw, 4),
                "f76_ch": _sum_ce(ce_psw, sub_p, 76, 77)["ch"],
                "post_ch": _sum_ce(ce_psw, sub_p, 76, 88)["ch"],
            }
        print(
            f"[Stage 9A EVAL {arm:24s} {tag}] ID={id_s['ov']:.4f} (act_dCh=+{e_rec['id24_zero_dq_delta_ch']:.3f}) | "
            f"FPS3x={e_rec['fps3x_f48_72']['ov']:.4f}/{e_rec['fps3x_f48_72']['ch']:.4f} | "
            f"144f={e_rec['long144_f96_144']['ov']:.4f}/{e_rec['long144_f96_144']['ch']:.4f} Mid={e_rec['long144_mid_reexp_24plus']:.4f} | "
            f"P64={e_rec['pause64_f76_ch']:.4f} dall={e_rec['pause64_dall_post_ch']:+.4f}",
            flush=True,
        )
        return e_rec

    torch.manual_seed(seed)
    model = VideoWorldModel(
        arm=arm, vocab_size=8192, n_layers=16, d_model=1024, n_heads=8, n_kv_heads=4,
        d_head=128, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
        ruler_window_frames=2, action_dim=16,
    ).to(device)
    n_params = model.count_parameters()
    ckpt_iso = ckpt_dir / f"{arm}_197m_act_s{iso_step}_seed{seed}.pt"
    ckpt_fin = ckpt_dir / f"{arm}_197m_act_s{steps}_seed{seed}.pt"

    print(f"[Stage 9A] Training 197M d_head=128 {arm} seed={seed} ({n_params/1e6:.2f}M, d_ff={model.blocks[0].mlp.w_down.weight.shape[1]})...", flush=True)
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
    rng_tr = np.random.default_rng(2000 + 37 * seed)
    tr_w = np.array([max(1, e["length"] - 70) for e in train_eps], dtype=np.float64)
    tr_w /= tr_w.sum()

    s_mean_g, s_std_g, dq3_std_g = s_mean.to(device), s_std.to(device), dq3_std.to(device)

    def _sample_batch(bs: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ch = rng_tr.choice(len(train_eps), size=bs, replace=True, p=tr_w)
        t_rows, s_rows = [], []
        for ci in ch:
            e = train_eps[int(ci)]
            max_st = max(0, e["length"] - (24 - 1) * 3 - 1)
            st_f = int(rng_tr.integers(0, max_st + 1)) if max_st > 0 else 0
            sl = slice(e["offset"] + st_f, e["offset"] + st_f + 24 * 3, 3)
            t_rows.append(all_tokens[sl].reshape(-1))
            s_rows.append(all_states[sl])
        xb = torch.stack(t_rows, dim=0).to(device=device, dtype=torch.long)
        ab = _build_action_cond(torch.stack(s_rows, dim=0).to(device), s_mean_g, s_std_g, dq3_std_g)
        return xb, ab

    grad_accum = batch_size // micro_bs
    warmup_st = max(50, steps // 10)  # 350 steps
    eps_ann_st = max(50, steps // 5)  # 700 steps (canonical 20%)
    best_val, best_step, best_sd = 1e9, 0, None
    iso_eval: Optional[Dict[str, Any]] = None
    n_skipped_nan = 0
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
            xb, ab = _sample_batch(micro_bs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = run_m(xb, n_frames=24, grid_hw=(8, 8), action_cond=ab)
                loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1)) / float(grad_accum)
            loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
        else:
            n_skipped_nan += 1
            opt.zero_grad(set_to_none=True)

        if step % 250 == 0 or step == iso_step or step == steps:
            ce_v, _, _ = _compute_ce(model, clips_id24, act_id24, 24, eval_bs=16)
            v_ov = _sum_ce(ce_v, clips_id24, 1, 24)["ov"]
            if (not is_jac or step >= eps_ann_st) and v_ov < best_val:
                best_val = v_ov
                best_step = step
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if step in (250, 500) or step % 500 == 0 or step == steps:
                print(
                    f"  [9A 197M {arm:24s}] step {step:4d}/{steps} | val={v_ov:.4f} (best={best_val:.4f}@{best_step}) "
                    f"| nan_skip={n_skipped_nan} | {time.time()-t_tr0:.1f}s",
                    flush=True,
                )
        if step == iso_step:
            torch.save({"model": model.state_dict(), "val": v_ov, "step": step, "n_params": n_params, "action_dim": 16}, ckpt_iso)
            iso_eval = _run_full_eval(model, f"s{iso_step}_iso")
            vol.commit()

    train_s = time.time() - t_tr0
    if best_sd is not None:
        model.load_state_dict(best_sd)
    if is_jac:
        model.set_jacobian_eps(1e-4)
    torch.save(
        {"model": model.state_dict(), "best_val": best_val, "best_step": best_step, "train_s": train_s, "n_params": n_params, "action_dim": 16, "n_skipped_nan": n_skipped_nan},
        ckpt_fin,
    )
    del run_m, opt
    fin_eval = _run_full_eval(model, f"s{steps}_best@{best_step}")

    elapsed_s = time.time() - t0
    rec = {
        "arm": arm,
        "seed": seed,
        "n_params": n_params,
        "d_ff": int(model.blocks[0].mlp.w_down.weight.shape[1]),
        "best_step": best_step,
        "n_skipped_nan": n_skipped_nan,
        "train_s": round(train_s, 1),
        f"eval_step_{iso_step}_iso": iso_eval,
        f"eval_step_{steps}_final": fin_eval,
        "elapsed_s": round(elapsed_s, 1),
        "est_cost_usd": round(elapsed_s / 3600.0 * H100_RATE_PER_HR, 3),
    }
    eval_cache.write_text(json.dumps(rec, indent=2))
    vol.commit()
    print(f"[Stage 9A DONE 197M {arm:24s}] elapsed={elapsed_s:.1f}s (~${rec['est_cost_usd']:.3f})", flush=True)
    return rec


@app.local_entrypoint()
def main(smoke_only: bool = False) -> None:
    if smoke_only:
        sres = smoke_gate_197m.remote()
        out_p = Path("results/stage9a_197m_smoke.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(sres, indent=2))
        print(f"Saved {out_p} | SMOKE_PASS={sres['SMOKE_PASS']}")
        return

    arms = [
        ("standard_mrope_w2ruler", 42),
        ("standard_mrope_2tier_w4", 42),
        ("naive_helical_mean_rot", 42),
        ("jacobian_helical_2tier_w4", 42),
    ]
    print(f"Launching Stage 9A 197M d_head=128 4-arm parallel batch: {arms}", flush=True)
    runs = list(train_one_197m.starmap(arms))
    tot_cost = round(sum(r["est_cost_usd"] for r in runs), 3)
    out = {"runs": runs, "total_est_cost_usd": tot_cost}
    out_p = Path("results/stage9a_197m_scaling.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p} | 4 runs | total_cost=${tot_cost}")
