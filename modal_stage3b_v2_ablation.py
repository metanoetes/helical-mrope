"""Stage 3B-v2 (~$2.13 H100): Step 0 Audit of Cached v1 Checkpoints + 5 Surgical Ablation Arms.

Directly implements Area-Chair Review #2 (`343cd02f`) & `PREREG_STAGE3B_v2_ABLATION.md`:
  - Step 0 (~$0.05): Upgraded zero-retraining audit on cached Stage 3B checkpoints (learned gate
    params, actual C_24/C_72/C_144 clocks, full Eval E Overall/Static/Pause-f76/ΔReExp, shift-
    invariant `||log_p_full - log_p_evict||_inf` & `KL(p_full || p_evict)`, ReExp vs Non-ReExp).
  - 5 New Strictly Matched ~30.2M Arms (~$2.08):
      1. `standard_mrope_w2ruler`       (Attack C control)
      2. `hope_hybrid_t_w2ruler`        (Attack C + A control)
      3. `naive_helical_v2`             (`mean` clock + `T-NoPE` Vault hk=0, beta=0)
      4. `jacobian_helical_v2`          (`mean` clock + `T-NoPE` Vault hk=0, beta=1.0, g_patch)
      5. `jacobian_helical_v2_multiscale` (same + strictly causal `g_frame_causal` on hk=2)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage3b-v2"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "numpy>=1.26.0",
    )
    .add_local_dir(
        str(Path(__file__).resolve().parent / "helical_mrope"),
        remote_path="/root/helical_mrope",
    )
)

V1_ARMS = (
    "standard_mrope",
    "videorope_lowfreq",
    "hope_hybrid_t",
    "naive_helical_mrope",
    "jacobian_helical_mrope",
)

V2_ARMS = (
    "standard_mrope_w2ruler",
    "hope_hybrid_t_w2ruler",
    "naive_helical_v2",
    "jacobian_helical_v2",
    "jacobian_helical_v2_multiscale",
)


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage3b_v2_ablation(
    steps: int = 1600,
    batch_size: int = 32,
    micro_bs: int = 16,
    lr_max: float = 6e-4,
    lr_min: float = 6e-5,
    seed: int = 42,
    resume_cached: bool = True,
) -> Dict[str, Any]:
    import sys
    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root")
    from helical_mrope.mrope_gqa import HelicalMRoPEGQA
    from helical_mrope.video_wm import VideoWorldModel

    t_global = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    data_dir = Path("/vol/droid_vq8x8_v1")
    ckpt_dir = Path("/vol/droid_wm_32m_v2")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    eps_all = index["episodes"]
    train_eps = [e for e in eps_all if (not e["is_val"]) and e["length"] >= 72]
    val_eps_160 = [e for e in eps_all if e["is_val"] and e["length"] >= 160]

    # EXACT SAME deterministic held-out eval clips as Stage 3B!
    eval_rng = np.random.default_rng(2026)
    val_160_perm = eval_rng.permutation(len(val_eps_160))
    eval_64_eps = [val_eps_160[int(i)] for i in val_160_perm[: min(64, len(val_eps_160))]]
    eval_48_eps = eval_64_eps[: min(48, len(eval_64_eps))]

    def _build_fixed_clips(ep_list: List[Dict[str, Any]], n_frames: int, stride: int) -> torch.Tensor:
        clips = []
        span = (n_frames - 1) * stride + 1
        for e in ep_list:
            seq = all_tokens[e["offset"] : e["offset"] + span : stride]
            clips.append(seq.reshape(-1))
        return torch.stack(clips, dim=0).to(torch.long)

    clips_id24 = _build_fixed_clips(eval_64_eps, n_frames=24, stride=3)
    clips_fps72 = _build_fixed_clips(eval_64_eps, n_frames=72, stride=1)
    clips_long144 = _build_fixed_clips(eval_48_eps, n_frames=144, stride=1)
    clips_pause88 = torch.cat(
        [
            clips_id24[:, : 12 * 64],
            clips_id24[:, 11 * 64 : 12 * 64].repeat(1, 64),
            clips_id24[:, 12 * 64 : 24 * 64],
        ],
        dim=1,
    )

    def _precompute_reexpose_masks(clips_2d: torch.Tensor, n_frames: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N = clips_2d.shape[0]
        arr = clips_2d.view(N, n_frames, 64).numpy()
        m_all = np.zeros((N, n_frames, 64), dtype=bool)
        m_mid = np.zeros((N, n_frames, 64), dtype=bool)
        m_non_reexp_ch = np.zeros((N, n_frames, 64), dtype=bool)
        for bi in range(N):
            for p in range(64):
                col = arr[bi, :, p]
                seen_all = set()
                seen_mid = set()
                for f in range(24, n_frames):
                    seen_all.add(int(col[f - 24]))
                    if f - 24 >= 2:
                        seen_mid.add(int(col[f - 24]))
                    c = int(col[f])
                    if c != int(col[f - 1]):
                        is_re = (c != int(col[f - 2])) and (c in seen_all)
                        if is_re:
                            m_all[bi, f, p] = True
                            if c in seen_mid:
                                m_mid[bi, f, p] = True
                        else:
                            m_non_reexp_ch[bi, f, p] = True
        return torch.from_numpy(m_all), torch.from_numpy(m_mid), torch.from_numpy(m_non_reexp_ch)

    reexp_all_mask144, reexp_mid_mask144, non_reexp_ch_mask144 = _precompute_reexpose_masks(clips_long144, 144)

    train_weights = np.array([max(1, e["length"] - 72) for e in train_eps], dtype=np.float64)
    train_probs = train_weights / train_weights.sum()

    def _sample_train_batch(bs: int, rng: np.random.Generator) -> torch.Tensor:
        chosen = rng.choice(len(train_eps), size=bs, replace=True, p=train_probs)
        out = torch.empty((bs, 24 * 64), dtype=torch.long)
        for bi, idx_e in enumerate(chosen):
            e = train_eps[int(idx_e)]
            max_start = e["length"] - (23 * 3 + 1)
            st = int(rng.integers(0, max(1, max_start)))
            seq = all_tokens[e["offset"] + st : e["offset"] + st + 24 * 3 : 3]
            out[bi] = seq.reshape(-1)
        return out

    @torch.no_grad()
    def _compute_per_token_ce(
        model: VideoWorldModel,
        clips: torch.Tensor,
        n_frames: int,
        eval_bs: int = 8,
        sliding_window_frames: Optional[int] = None,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        return_logprobs_slice: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, Optional[List[float]], Optional[torch.Tensor]]:
        """Returns (ce_frames fp32, layer_kv_ret, optional shift-invariant log_softmax slice fp32)."""
        model.eval()
        N, T = clips.shape
        ce_all = torch.zeros((N, n_frames, 64), dtype=torch.float32)
        layer_rets: List[List[float]] = [[] for _ in range(model.n_layers)]
        saved_lp: List[torch.Tensor] = []

        for s in range(0, N, eval_bs):
            x = clips[s : s + eval_bs].to(device, non_blocking=True)
            want_diag = (evict_gate_threshold is not None) or (sliding_window_frames is not None) or (sink_window_frames is not None)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, diags = model(
                    x,
                    n_frames=n_frames,
                    return_diagnostics=want_diag,
                    sliding_window_frames=sliding_window_frames,
                    sink_window_frames=sink_window_frames,
                    evict_gate_threshold=evict_gate_threshold,
                )
            ce = F.cross_entropy(
                logits[:, :-1, :].float().reshape(-1, model.vocab_size),
                x[:, 1:].reshape(-1),
                reduction="none",
            ).view(x.shape[0], T - 1)
            ce_full = torch.zeros((x.shape[0], T), dtype=torch.float32, device=device)
            ce_full[:, 1:] = ce
            ce_all[s : s + x.shape[0]] = ce_full.view(x.shape[0], n_frames, 64).cpu()

            if return_logprobs_slice is not None:
                f0, f1 = return_logprobs_slice
                lp = F.log_softmax(logits[:, f0 * 64 - 1 : f1 * 64 - 1, :].float(), dim=-1).cpu()
                saved_lp.append(lp)

            if want_diag and diags is not None:
                for li, d in enumerate(diags):
                    if "kv_retention_frac" in d:
                        layer_rets[li].append(float(d["kv_retention_frac"].item()))

        mean_layer_rets = [round(float(np.mean(r)), 4) for r in layer_rets] if layer_rets[0] else None
        out_lp = torch.cat(saved_lp, dim=0) if saved_lp else None
        return ce_all, mean_layer_rets, out_lp

    def _summarize_ce_full(
        ce_3d: torch.Tensor,
        clips: torch.Tensor,
        f_start: int,
        f_end: int,
        extra_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        N, F_len, P = ce_3d.shape
        toks = clips.view(N, F_len, P)
        ce_sub = ce_3d[:, f_start:f_end, :]
        ov = float(ce_sub.mean().item())
        changed = toks[:, f_start:f_end, :] != toks[:, f_start - 1 : f_end - 1, :]
        static = ~changed
        ch = float(ce_sub[changed].mean().item()) if changed.any() else float("nan")
        st = float(ce_sub[static].mean().item()) if static.any() else float("nan")
        res = {"ov": round(ov, 4), "ch": round(ch, 4), "st": round(st, 4)}
        if extra_mask is not None:
            m = extra_mask[:, f_start:f_end, :]
            res["masked"] = round(float(ce_sub[m].mean().item()), 4) if m.any() else float("nan")
        return res

    def _kl_and_linf(lp_full: torch.Tensor, lp_ev: torch.Tensor) -> Tuple[float, float]:
        """Exact shift-invariant log-prob L_inf shift and forward KL(p_full || p_evict) in nats."""
        linf = float((lp_full - lp_ev).abs().max(dim=-1).values.mean().item())
        p_full = torch.exp(lp_full)
        kl = float((p_full * (lp_full - lp_ev)).sum(dim=-1).clamp(min=0.0).mean().item())
        return round(linf, 4), round(kl, 5)

    @torch.no_grad()
    def _inspect_helical_internals(model: VideoWorldModel) -> Dict[str, Any]:
        """Log learned per-layer (lambdas, gammas, deadzones, floors) and actual C_24/C_72/C_144 clocks."""
        model.eval()
        layers_info = []
        for li, blk in enumerate(model.blocks):
            if isinstance(blk.attn, HelicalMRoPEGQA):
                layers_info.append(
                    {
                        "layer": li,
                        "lambdas": [round(x, 5) for x in blk.attn.get_lambdas().cpu().tolist()],
                        "gammas": [round(x, 4) for x in blk.attn.get_gammas().cpu().tolist()],
                        "deadzones": [round(x, 4) for x in blk.attn.get_deadzones().cpu().tolist()],
                        "floors": [round(x, 4) for x in blk.attn.get_floors().cpu().tolist()],
                    }
                )
        clocks = {}
        for tag, clp, nf in [
            ("C24_5fps", clips_id24[:8], 24),
            ("C72_15fps", clips_fps72[:8], 72),
            ("C144_15fps", clips_long144[:4], 144),
            ("C88_pause64", clips_pause88[:8], 88),
        ]:
            x = clp.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, diags = model(x, n_frames=nf, return_diagnostics=True)
            assert diags is not None
            # Final visual token clock per KV group averaged across layers 0..7
            per_l = [d["clock_kv"][:, :, -1].mean(dim=0).cpu().tolist() for d in diags if "clock_kv" in d]
            arr = np.array(per_l)  # (L, Hk)
            clocks[tag] = {
                "mean_across_layers_per_kv": [round(float(v), 2) for v in arr.mean(axis=0)],
                "L0_per_kv": [round(float(v), 2) for v in arr[0]],
                "L7_per_kv": [round(float(v), 2) for v in arr[-1]],
            }
        return {"learned_params": layers_info, "clocks": clocks}

    @torch.no_grad()
    def _run_full_eval_suite(model: VideoWorldModel, arm: str) -> Dict[str, Any]:
        model.eval()
        # Eval A: ID 24f @ 5fps
        ce_id24, _, _ = _compute_per_token_ce(model, clips_id24, n_frames=24, eval_bs=16)
        id_all = _summarize_ce_full(ce_id24, clips_id24, 1, 24)
        unp_f12 = _summarize_ce_full(ce_id24, clips_id24, 12, 13)
        unp_f13_23 = _summarize_ce_full(ce_id24, clips_id24, 13, 24)
        unp_post = _summarize_ce_full(ce_id24, clips_id24, 12, 24)

        # Eval B: OOD 3x FPS (72f @ 15fps)
        ce_fps72, _, _ = _compute_per_token_ce(model, clips_fps72, n_frames=72, eval_bs=4)
        fps72 = _summarize_ce_full(ce_fps72, clips_fps72, 48, 72)

        # Eval C: OOD 6x Long Rollout (144f @ 15fps) + Attack A ReExp / Non-ReExp bucket decomposition
        ce_144, _, _ = _compute_per_token_ce(model, clips_long144, n_frames=144, eval_bs=2)
        b1_23 = _summarize_ce_full(ce_144, clips_long144, 1, 24)
        b24_47 = _summarize_ce_full(ce_144, clips_long144, 24, 48)
        b48_95 = _summarize_ce_full(ce_144, clips_long144, 48, 96)
        b96_143 = _summarize_ce_full(ce_144, clips_long144, 96, 144)

        re_all = _summarize_ce_full(ce_144, clips_long144, 24, 144, extra_mask=reexp_all_mask144)["masked"]
        re_mid = _summarize_ce_full(ce_144, clips_long144, 24, 144, extra_mask=reexp_mid_mask144)["masked"]
        nonre_ch = _summarize_ce_full(ce_144, clips_long144, 24, 144, extra_mask=non_reexp_ch_mask144)["masked"]
        re_buckets = {
            "f24_47": _summarize_ce_full(ce_144, clips_long144, 24, 48, extra_mask=reexp_all_mask144)["masked"],
            "f48_95": _summarize_ce_full(ce_144, clips_long144, 48, 96, extra_mask=reexp_all_mask144)["masked"],
            "f96_143": _summarize_ce_full(ce_144, clips_long144, 96, 144, extra_mask=reexp_all_mask144)["masked"],
        }
        nonre_buckets = {
            "f24_47": _summarize_ce_full(ce_144, clips_long144, 24, 48, extra_mask=non_reexp_ch_mask144)["masked"],
            "f48_95": _summarize_ce_full(ce_144, clips_long144, 48, 96, extra_mask=non_reexp_ch_mask144)["masked"],
            "f96_143": _summarize_ce_full(ce_144, clips_long144, 96, 144, extra_mask=non_reexp_ch_mask144)["masked"],
        }

        # Eval D: OOD Pause64 Dilution
        ce_pause, _, _ = _compute_per_token_ce(model, clips_pause88, n_frames=88, eval_bs=4)
        p_f76 = _summarize_ce_full(ce_pause, clips_pause88, 76, 77)
        p_f77_87 = _summarize_ce_full(ce_pause, clips_pause88, 77, 88)
        p_post = _summarize_ce_full(ce_pause, clips_pause88, 76, 88)

        out: Dict[str, Any] = {
            "eval_A_id24": {**id_all, "unp_f12_ch": unp_f12["ch"], "unp_f13_23_ch": unp_f13_23["ch"], "unp_post_ch": unp_post["ch"]},
            "eval_B_fps3x_72f": fps72,
            "eval_C_long144f": {
                "b1_23": b1_23,
                "b24_47": b24_47,
                "b48_95": b48_95,
                "b96_143": b96_143,
                "reexpose_24_nll": re_all,
                "mid_reexpose_24_nll": re_mid,
                "non_reexpose_ch_nll": nonre_ch,
                "reexpose_buckets": re_buckets,
                "non_reexpose_buckets": nonre_buckets,
            },
            "eval_D_pause64": {
                "f76_ov": p_f76["ov"],
                "f76_ch": p_f76["ch"],
                "delta_f76_ch": round(p_f76["ch"] - unp_f12["ch"], 4),
                "f77_87_ch": p_f77_87["ch"],
                "delta_f77_87_ch": round(p_f77_87["ch"] - unp_f13_23["ch"], 4),
                "post_all_ov": p_post["ov"],
                "post_all_ch": p_post["ch"],
                "delta_post_all_ch": round(p_post["ch"] - unp_post["ch"], 4),
            },
            "eval_E_eviction": {},
        }

        # Complete upgraded Eval E for Helical arms (shift-invariant log_softmax L_inf + KL + Overall/Static/f76/ΔReExp!)
        if isinstance(model.blocks[0].attn, HelicalMRoPEGQA):
            out["internals"] = _inspect_helical_internals(model)
            sub144 = clips_long144[:16]
            sub144_rm_all = reexp_all_mask144[:16]
            sub144_rm_mid = reexp_mid_mask144[:16]
            ce_144_ref, _, lp_144_ref = _compute_per_token_ce(
                model, sub144, n_frames=144, eval_bs=1, return_logprobs_slice=(96, 144)
            )
            ref144 = _summarize_ce_full(ce_144_ref, sub144, 96, 144)
            ref144_re = _summarize_ce_full(ce_144_ref, sub144, 24, 144, extra_mask=sub144_rm_all)["masked"]
            ref144_mid = _summarize_ce_full(ce_144_ref, sub144, 24, 144, extra_mask=sub144_rm_mid)["masked"]

            sub_p = clips_pause88[:24]
            ce_p_ref, _, lp_p_ref = _compute_per_token_ce(
                model, sub_p, n_frames=88, eval_bs=2, return_logprobs_slice=(76, 88)
            )
            refp_f76 = _summarize_ce_full(ce_p_ref, sub_p, 76, 77)
            refp_post = _summarize_ce_full(ce_p_ref, sub_p, 76, 88)

            out["eval_E_eviction"]["dense_subset_ref"] = {
                "long144_f96_143": ref144,
                "long144_reexpose_24": ref144_re,
                "long144_mid_reexpose_24": ref144_mid,
                "pause64_f76": refp_f76,
                "pause64_post": refp_post,
            }

            for tau in (0.02, 0.05):
                tkey = f"tau_{str(tau).replace('.', '')}"
                ce_144_ev, rets_144, lp_144_ev = _compute_per_token_ce(
                    model, sub144, n_frames=144, eval_bs=1, evict_gate_threshold=tau, return_logprobs_slice=(96, 144)
                )
                ev144 = _summarize_ce_full(ce_144_ev, sub144, 96, 144)
                ev144_re = _summarize_ce_full(ce_144_ev, sub144, 24, 144, extra_mask=sub144_rm_all)["masked"]
                ev144_mid = _summarize_ce_full(ce_144_ev, sub144, 24, 144, extra_mask=sub144_rm_mid)["masked"]
                assert lp_144_ref is not None and lp_144_ev is not None and rets_144 is not None
                linf_144, kl_144 = _kl_and_linf(lp_144_ref, lp_144_ev)

                ce_p_ev, rets_p, lp_p_ev = _compute_per_token_ce(
                    model, sub_p, n_frames=88, eval_bs=2, evict_gate_threshold=tau, return_logprobs_slice=(76, 88)
                )
                evp_f76 = _summarize_ce_full(ce_p_ev, sub_p, 76, 77)
                evp_post = _summarize_ce_full(ce_p_ev, sub_p, 76, 88)
                assert lp_p_ref is not None and lp_p_ev is not None and rets_p is not None
                linf_p, kl_p = _kl_and_linf(lp_p_ref, lp_p_ev)

                out["eval_E_eviction"][tkey] = {
                    "long144_kv_ret_mean": round(float(np.mean(rets_144)), 4),
                    "long144_kv_ret_per_layer": rets_144,
                    "long144_ov_evict": ev144["ov"],
                    "long144_delta_ov": round(ev144["ov"] - ref144["ov"], 4),
                    "long144_st_evict": ev144["st"],
                    "long144_delta_st": round(ev144["st"] - ref144["st"], 4),
                    "long144_ch_evict": ev144["ch"],
                    "long144_delta_ch": round(ev144["ch"] - ref144["ch"], 4),
                    "long144_reexpose_evict": ev144_re,
                    "long144_delta_reexpose": round(ev144_re - ref144_re, 4),
                    "long144_mid_reexpose_evict": ev144_mid,
                    "long144_delta_mid_reexpose": round(ev144_mid - ref144_mid, 4),
                    "long144_logp_linf": linf_144,
                    "long144_kl": kl_144,
                    "pause64_kv_ret_mean": round(float(np.mean(rets_p)), 4),
                    "pause64_kv_ret_per_layer": rets_p,
                    "pause64_f76_ch_evict": evp_f76["ch"],
                    "pause64_f76_delta_ch": round(evp_f76["ch"] - refp_f76["ch"], 4),
                    "pause64_post_ov_evict": evp_post["ov"],
                    "pause64_post_delta_ov": round(evp_post["ov"] - refp_post["ov"], 4),
                    "pause64_post_ch_evict": evp_post["ch"],
                    "pause64_post_delta_ch": round(evp_post["ch"] - refp_post["ch"], 4),
                    "pause64_logp_linf": linf_p,
                    "pause64_kl": kl_p,
                }
        return out

    # ===== STEP 0 (~$0.05): ZERO-RETRAINING AUDIT OF CACHED STAGE 3B CHECKPOINTS =====
    t_s0 = time.time()
    print("=== STEP 0: Zero-Retraining Audit of Cached Stage 3B Checkpoints ===", flush=True)
    step0_audit: Dict[str, Any] = {}
    for arm in V1_ARMS:
        cp = ckpt_dir / f"{arm}_rms_s1600.pt"
        if not cp.exists():
            print(f"  [Step 0] Missing cached checkpoint {cp}, skipping.", flush=True)
            continue
        m = VideoWorldModel(arm=arm, slot_pool_mode="rms").to(device)
        st = torch.load(cp, map_location=device, weights_only=False)
        m.load_state_dict(st["model"])
        if arm == "jacobian_helical_mrope":
            m.set_jacobian_eps(1e-4)
        res0 = _run_full_eval_suite(m, arm)
        step0_audit[arm] = res0
        if "eval_E_eviction" in res0 and "tau_005" in res0["eval_E_eviction"]:
            e5 = res0["eval_E_eviction"]["tau_005"]
            c144 = res0["internals"]["clocks"]["C144_15fps"]["mean_across_layers_per_kv"]
            print(
                f"  [Step 0 {arm:22s}] C144={c144} | 144f_ev Ov={e5['long144_ov_evict']:.3f}(Δ{e5['long144_delta_ov']:+.3f}) "
                f"St={e5['long144_st_evict']:.3f} Ch={e5['long144_ch_evict']:.3f} MidRe={e5['long144_mid_reexpose_evict']:.3f}(Δ{e5['long144_delta_mid_reexpose']:+.3f}) "
                f"lpLinf={e5['long144_logp_linf']:.3f} KL={e5['long144_kl']:.4f} | "
                f"Pause f76_ev={e5['pause64_f76_ch_evict']:.3f}(Δ{e5['pause64_f76_delta_ch']:+.3f}) KL={e5['pause64_kl']:.4f}",
                flush=True,
            )
        else:
            ec = res0["eval_C_long144f"]
            print(
                f"  [Step 0 {arm:22s}] 144f ReExp={ec['reexpose_buckets']} NonReExpCh={ec['non_reexpose_buckets']}",
                flush=True,
            )
        del m
        torch.cuda.empty_cache()
    step0_s = round(time.time() - t_s0, 1)
    print(f"=== Step 0 Complete in {step0_s}s (~${(step0_s/3600)*H100_RATE_PER_HR:.3f}) ===\n", flush=True)

    # ===== STAGE 3B-v2: TRAIN & EVALUATE ALL 5 SURGICAL ABLATION ARMS =====
    v2_results: Dict[str, Any] = {}
    v2_ckpts: Dict[str, Path] = {}
    grad_accum = max(1, batch_size // micro_bs)
    assert batch_size == micro_bs * grad_accum

    for arm in V2_ARMS:
        t_arm = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)

        model = VideoWorldModel(arm=arm, slot_pool_mode="mean").to(device)
        n_params = model.count_parameters()
        ckpt_path = ckpt_dir / f"{arm}_s{steps}.pt"
        val_curve: List[Dict[str, Any]] = []

        if resume_cached and ckpt_path.exists():
            print(f"[Stage 3B-v2] Reusing cached checkpoint for {arm} ({ckpt_path})", flush=True)
            st = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(st["model"])
            val_curve = st.get("val_curve", [])
            train_s = st.get("train_s", 0.0)
            if arm.startswith("jacobian_"):
                model.set_jacobian_eps(1e-4)
        else:
            print(f"[Stage 3B-v2] === Training {arm} ({n_params:,} params) for {steps} steps ===", flush=True)
            decay_p, nodecay_p = [], []
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                if p.dim() < 2 or "tok_emb" in name or "norm" in name:
                    nodecay_p.append(p)
                else:
                    decay_p.append(p)
            opt = torch.optim.AdamW(
                [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
                lr=lr_max,
                betas=(0.9, 0.95),
                fused=True,
            )

            warmup_steps = max(20, steps // 10)
            eps_anneal_steps = max(20, steps // 5)  # 20%: log-linear eps 50.0 -> 1e-4 at fixed beta=1.0
            log_eps_start, log_eps_end = math.log10(50.0), math.log10(1e-4)
            model.train()
            t_tr = time.time()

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
                    xb = _sample_train_batch(micro_bs, rng).to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits, _ = model(xb, n_frames=24)
                        loss = F.cross_entropy(
                            logits[:, :-1, :].float().reshape(-1, model.vocab_size),
                            xb[:, 1:].reshape(-1),
                        ) / float(grad_accum)
                    loss.backward()
                    step_loss += float(loss.item())

                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                opt.step()

                if step == 1 or step % 400 == 0 or step == steps:
                    ce_v, _, _ = _compute_per_token_ce(model, clips_id24[:32], n_frames=24, eval_bs=16)
                    vs = _summarize_ce_full(ce_v, clips_id24[:32], 1, 24)
                    tok_s = (step * batch_size * 1536) / max(time.time() - t_tr, 1e-3)
                    val_curve.append({"step": step, "train_loss": round(step_loss, 4), "val_ov": vs["ov"], "val_ch": vs["ch"], "gn": round(gn, 3)})
                    print(
                        f"  [{arm:30s}] step {step:4d}/{steps} | tr={step_loss:.4f} val={vs['ov']:.4f}/{vs['ch']:.4f} gn={gn:.2f} ({tok_s/1e3:.1f}k tok/s)",
                        flush=True,
                    )
                    model.train()

            train_s = round(time.time() - t_tr, 1)
            if arm.startswith("jacobian_"):
                model.set_jacobian_eps(1e-4)
            torch.save({"model": model.state_dict(), "val_curve": val_curve, "train_s": train_s, "n_params": n_params}, ckpt_path)
            vol.commit()

        v2_ckpts[arm] = ckpt_path
        eval_res = _run_full_eval_suite(model, arm)
        eval_res["params"] = n_params
        eval_res["train_s"] = train_s
        eval_res["val_curve"] = val_curve
        v2_results[arm] = eval_res

        ea = eval_res["eval_A_id24"]
        eb = eval_res["eval_B_fps3x_72f"]
        ec = eval_res["eval_C_long144f"]
        ed = eval_res["eval_D_pause64"]
        print(
            f"[Stage 3B-v2] Done {arm:30s} ({time.time()-t_arm:.1f}s) | ID={ea['ov']:.3f}/{ea['ch']:.3f} "
            f"FPS3x={eb['ov']:.3f}/{eb['ch']:.3f} L144_96={ec['b96_143']['ov']:.3f}/{ec['b96_143']['ch']:.3f} "
            f"MidRe={ec['mid_reexpose_24_nll']:.3f} Pause_f76={ed['f76_ch']:.3f}(Δ{ed['delta_f76_ch']:+.3f}) Δall={ed['delta_post_all_ch']:+.3f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    # ===== EQUAL-KV SINK(2f)+RECENT(W) CONTROLS ON W2RULER BASELINES =====
    # Match BOTH `jacobian_helical_v2` (sparse ~18% KV) AND `jacobian_helical_v2_multiscale` (~30-35% KV)!
    sub144 = clips_long144[:16]
    sub144_rm_all = reexp_all_mask144[:16]
    sub144_rm_mid = reexp_mid_mask144[:16]
    sub_p = clips_pause88[:24]

    match_targets: Dict[str, Tuple[float, float]] = {}
    for j_arm in ("jacobian_helical_v2", "jacobian_helical_v2_multiscale"):
        if j_arm in v2_results and "tau_005" in v2_results[j_arm]["eval_E_eviction"]:
            e5 = v2_results[j_arm]["eval_E_eviction"]["tau_005"]
            match_targets[j_arm] = (float(e5["long144_kv_ret_mean"]), float(e5["pause64_kv_ret_mean"]))

    for b_arm in ("standard_mrope_w2ruler", "hope_hybrid_t_w2ruler"):
        if b_arm not in v2_ckpts:
            continue
        m = VideoWorldModel(arm=b_arm, slot_pool_mode="mean").to(device)
        st = torch.load(v2_ckpts[b_arm], map_location=device, weights_only=False)
        m.load_state_dict(st["model"])
        m.eval()
        v2_results[b_arm]["eval_E_sink_window_matched"] = {}
        for j_arm, (t144, tp) in match_targets.items():
            # Total 4-group retention of w2ruler baseline = (3 * (2 + W)/F + 2/F) / 4 = target
            # => (2 + W)/F = (4 * target - 2/F) / 3
            r_mem_144 = max(4.0 / 144.0, (4.0 * t144 - 2.0 / 144.0) / 3.0)
            w144 = max(2, int(math.ceil(r_mem_144 * 144.0)) - 2)
            r_mem_p = max(4.0 / 88.0, (4.0 * tp - 2.0 / 88.0) / 3.0)
            wp = max(2, int(math.ceil(r_mem_p * 88.0)) - 2)

            ce144_sw, r144_sw, _ = _compute_per_token_ce(m, sub144, n_frames=144, eval_bs=1, sink_window_frames=(2, w144))
            s144 = _summarize_ce_full(ce144_sw, sub144, 96, 144)
            s144_re = _summarize_ce_full(ce144_sw, sub144, 24, 144, extra_mask=sub144_rm_all)["masked"]
            s144_mid = _summarize_ce_full(ce144_sw, sub144, 24, 144, extra_mask=sub144_rm_mid)["masked"]

            cep_sw, rp_sw, _ = _compute_per_token_ce(m, sub_p, n_frames=88, eval_bs=2, sink_window_frames=(2, wp))
            sp_f76 = _summarize_ce_full(cep_sw, sub_p, 76, 77)
            sp_post = _summarize_ce_full(cep_sw, sub_p, 76, 88)

            v2_results[b_arm]["eval_E_sink_window_matched"][j_arm] = {
                "long144_sink_recent": [2, w144],
                "long144_kv_ret": r144_sw[0] if r144_sw else None,
                "long144_ov": s144["ov"],
                "long144_ch": s144["ch"],
                "long144_reexpose_24": s144_re,
                "long144_mid_reexpose_24": s144_mid,
                "pause64_sink_recent": [2, wp],
                "pause64_kv_ret": rp_sw[0] if rp_sw else None,
                "pause64_f76_ch": sp_f76["ch"],
                "pause64_post_ch": sp_post["ch"],
            }
            print(
                f"  [Sink+W {b_arm:24s} matched to {j_arm:30s}] 144f KV={r144_sw[0]:.3f} Ov/Ch={s144['ov']:.3f}/{s144['ch']:.3f} MidRe={s144_mid:.3f} | "
                f"Pause KV={rp_sw[0]:.3f} f76={sp_f76['ch']:.3f} post={sp_post['ch']:.3f}",
                flush=True,
            )
        del m
        torch.cuda.empty_cache()

    total_s = round(time.time() - t_global, 1)
    est_cost = round((total_s / 3600.0) * H100_RATE_PER_HR, 4)
    summary = {
        "steps": steps,
        "batch_size": batch_size,
        "total_tokens_per_arm": steps * batch_size * 1536,
        "step0_elapsed_s": step0_s,
        "total_elapsed_s": total_s,
        "est_cost_usd": est_cost,
        "step0_v1_audit": step0_audit,
        "v2_arms": v2_results,
    }
    (ckpt_dir / "stage3b_v2_results.json").write_text(json.dumps(summary, indent=2))
    vol.commit()
    print(f"\n[Stage 3B-v2] COMPLETE in {total_s}s (~${est_cost:.3f} at $4.30/hr).", flush=True)
    return summary


@app.local_entrypoint()
def main(steps: int = 1600, batch_size: int = 32, micro_bs: int = 16, resume_cached: bool = True):
    rep = run_stage3b_v2_ablation.remote(
        steps=steps, batch_size=batch_size, micro_bs=micro_bs, resume_cached=resume_cached
    )
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage3b_v2_ablation_results.json").write_text(json.dumps(rep, indent=2))
    print(f"Saved results/stage3b_v2_ablation_results.json (elapsed={rep['total_elapsed_s']}s, cost~${rep['est_cost_usd']:.3f})")
