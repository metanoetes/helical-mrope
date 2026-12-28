"""Stage 3B-v3 (~$1.06 H100): Hard 1-Shot Forensics & Architecture Lock (`PREREG_STAGE3B_v3_LOCK.md`).

Part A (~$0.06, zero retraining on cached `/vol/droid_wm_32m_v2/` checkpoints):
  - Probe 1: `St_never_touched` vs `St_post_overwrite` across `b1_23..b96_143`
  - Probe 2: `W_protect in {0, 1, 2, 4}` recent un-evicted frames on `naive_helical_mrope` & `naive_helical_v2`
  - Probe 3: Zero-retrain `set_vault_mscale(True, orig_max_len=1536)` on `naive_helical_v2` & `jacobian_helical_v2`

Part B (~$1.00, 2 surgical ~30.2M arms, 1,600 steps, B=32, seed=42):
  - Arm 1: `naive_helical_mean_rot` (`mean` clock + rotating `hk=0`, beta=0)
  - Arm 2: `jacobian_helical_2tier_w4` (`hk=0,1` rotating Jacobian beta=1; `hk=2` W=4, `hk=3` W=2 beta=0)
  - Equal-KV `Sink(2f)+Recent(W)` controls on cached `standard_mrope_w2ruler` & `hope_hybrid_t_w2ruler`
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage3b-v3-lock"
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

V3_ARMS = (
    "naive_helical_mean_rot",
    "jacobian_helical_2tier_w4",
)


@app.function(
    image=image,
    gpu="H100",
    timeout=2400,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage3b_v3_lock(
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

    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    eps_all = index["episodes"]
    train_eps = [e for e in eps_all if (not e["is_val"]) and e["length"] >= 72]
    val_eps_160 = [e for e in eps_all if e["is_val"] and e["length"] >= 160]

    # Exact same deterministic held-out eval episodes as Stage 3B / 3B-v2!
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

    def _precompute_masks_144(clips_2d: torch.Tensor) -> Dict[str, torch.Tensor]:
        N, F_len = clips_2d.shape[0], 144
        arr = clips_2d.view(N, F_len, 64).numpy()
        m_re_all = np.zeros((N, F_len, 64), dtype=bool)
        m_re_mid = np.zeros((N, F_len, 64), dtype=bool)
        m_non_re = np.zeros((N, F_len, 64), dtype=bool)
        m_st_never = np.zeros((N, F_len, 64), dtype=bool)
        m_st_post = np.zeros((N, F_len, 64), dtype=bool)
        for bi in range(N):
            for p in range(64):
                col = arr[bi, :, p]
                seen_all = set()
                seen_mid = set()
                ever_changed = False
                for f in range(1, F_len):
                    c = int(col[f])
                    prev = int(col[f - 1])
                    if c == prev:
                        if ever_changed:
                            m_st_post[bi, f, p] = True
                        else:
                            m_st_never[bi, f, p] = True
                    else:
                        ever_changed = True
                    if f >= 24:
                        seen_all.add(int(col[f - 24]))
                        if f - 24 >= 2:
                            seen_mid.add(int(col[f - 24]))
                        if c != prev:
                            is_re = (c != int(col[f - 2])) and (c in seen_all)
                            if is_re:
                                m_re_all[bi, f, p] = True
                                if c in seen_mid:
                                    m_re_mid[bi, f, p] = True
                            else:
                                m_non_re[bi, f, p] = True
        return {
            "re_all": torch.from_numpy(m_re_all),
            "re_mid": torch.from_numpy(m_re_mid),
            "non_re": torch.from_numpy(m_non_re),
            "st_never": torch.from_numpy(m_st_never),
            "st_post": torch.from_numpy(m_st_post),
        }

    masks144 = _precompute_masks_144(clips_long144)

    @torch.no_grad()
    def _compute_ce(
        model: VideoWorldModel,
        clips: torch.Tensor,
        n_frames: int,
        eval_bs: int = 8,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        evict_protect_recent_frames: int = 0,
        return_logprobs_slice: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, Optional[List[float]], Optional[torch.Tensor]]:
        model.eval()
        N, T = clips.shape
        ce_all = torch.zeros((N, n_frames, 64), dtype=torch.float32)
        layer_rets: List[List[float]] = [[] for _ in range(model.n_layers)]
        saved_lp: List[torch.Tensor] = []

        for s in range(0, N, eval_bs):
            x = clips[s : s + eval_bs].to(device, non_blocking=True)
            want_diag = (evict_gate_threshold is not None) or (sink_window_frames is not None)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, diags = model(
                    x,
                    n_frames=n_frames,
                    return_diagnostics=want_diag,
                    sink_window_frames=sink_window_frames,
                    evict_gate_threshold=evict_gate_threshold,
                    evict_protect_recent_frames=evict_protect_recent_frames,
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
                saved_lp.append(F.log_softmax(logits[:, f0 * 64 - 1 : f1 * 64 - 1, :].float(), dim=-1).cpu())

            if want_diag and diags is not None:
                for li, d in enumerate(diags):
                    if "kv_retention_frac" in d:
                        layer_rets[li].append(float(d["kv_retention_frac"].item()))

        mean_rets = [round(float(np.mean(r)), 4) for r in layer_rets] if layer_rets[0] else None
        out_lp = torch.cat(saved_lp, dim=0) if saved_lp else None
        return ce_all, mean_rets, out_lp

    def _sum_ce(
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
        st = ~changed
        res = {
            "ov": round(ov, 4),
            "ch": round(float(ce_sub[changed].mean().item()), 4) if changed.any() else float("nan"),
            "st": round(float(ce_sub[st].mean().item()), 4) if st.any() else float("nan"),
        }
        if extra_mask is not None:
            m = extra_mask[:, f_start:f_end, :]
            res["masked"] = round(float(ce_sub[m].mean().item()), 4) if m.any() else float("nan")
        return res

    def _kl_and_linf(lp_full: torch.Tensor, lp_ev: torch.Tensor) -> Tuple[float, float]:
        linf = float((lp_full - lp_ev).abs().max(dim=-1).values.mean().item())
        kl = float((torch.exp(lp_full) * (lp_full - lp_ev)).sum(dim=-1).clamp(min=0.0).mean().item())
        return round(linf, 4), round(kl, 5)

    def _load_cached(arm: str, pool: str = "mean") -> VideoWorldModel:
        if arm in ("naive_helical_mrope", "jacobian_helical_mrope"):
            cp = ckpt_dir / f"{arm}_rms_s1600.pt"
            m = VideoWorldModel(arm=arm, slot_pool_mode="rms").to(device)
        else:
            cp = ckpt_dir / f"{arm}_s1600.pt"
            m = VideoWorldModel(arm=arm, slot_pool_mode=pool).to(device)
        st = torch.load(cp, map_location=device, weights_only=False)
        m.load_state_dict(st["model"])
        if arm.startswith("jacobian_"):
            m.set_jacobian_eps(1e-4)
        return m.eval()

    # ===== PART A (~$0.06): ZERO-RETRAINING CACHE FORENSICS (PROBES 1, 2, 3) =====
    t_pa = time.time()
    print("=== PART A: Zero-Retraining Forensics on Cached Checkpoints ===", flush=True)
    forensics: Dict[str, Any] = {"probe1_static_split": {}, "probe2_w_protect": {}, "probe3_vault_mscale": {}}

    # Probe 1: St_never_touched vs St_post_overwrite across b1_23..b96_143
    for arm in ("naive_helical_v2", "jacobian_helical_mrope", "jacobian_helical_v2", "jacobian_helical_v2_multiscale"):
        m = _load_cached(arm)
        ce_144, _, _ = _compute_ce(m, clips_long144, n_frames=144, eval_bs=2)
        p1 = {}
        for bname, f0, f1 in [("b1_23", 1, 24), ("b24_47", 24, 48), ("b48_95", 48, 96), ("b96_143", 96, 144)]:
            p1[bname] = {
                "st_all": _sum_ce(ce_144, clips_long144, f0, f1)["st"],
                "st_never": _sum_ce(ce_144, clips_long144, f0, f1, extra_mask=masks144["st_never"])["masked"],
                "st_post": _sum_ce(ce_144, clips_long144, f0, f1, extra_mask=masks144["st_post"])["masked"],
            }
        forensics["probe1_static_split"][arm] = p1
        print(
            f"  [Probe 1 {arm:30s}] b96_143: st_all={p1['b96_143']['st_all']:.3f} "
            f"(never_touched={p1['b96_143']['st_never']:.3f} vs post_overwrite={p1['b96_143']['st_post']:.3f}) | "
            f"b48_95: never={p1['b48_95']['st_never']:.3f} vs post={p1['b48_95']['st_post']:.3f}",
            flush=True,
        )
        del m
        torch.cuda.empty_cache()

    # Probe 2: W_protect in {0, 1, 2, 4} recent un-evicted frames on naive_helical_mrope & naive_helical_v2 (tau=0.05)
    sub144 = clips_long144[:16]
    sub144_mid = masks144["re_mid"][:16]
    for arm in ("naive_helical_mrope", "naive_helical_v2"):
        m = _load_cached(arm)
        ce_ref, _, lp_ref = _compute_ce(m, sub144, n_frames=144, eval_bs=1, return_logprobs_slice=(96, 144))
        ref96 = _sum_ce(ce_ref, sub144, 96, 144)
        ref_mid = _sum_ce(ce_ref, sub144, 24, 144, extra_mask=sub144_mid)["masked"]
        p2 = {"dense_ref": {**ref96, "mid_re": ref_mid}}
        for wp in (0, 1, 2, 4):
            ce_ev, rets, lp_ev = _compute_ce(
                m, sub144, n_frames=144, eval_bs=1, evict_gate_threshold=0.05, evict_protect_recent_frames=wp, return_logprobs_slice=(96, 144)
            )
            ev96 = _sum_ce(ce_ev, sub144, 96, 144)
            ev_mid = _sum_ce(ce_ev, sub144, 24, 144, extra_mask=sub144_mid)["masked"]
            assert lp_ref is not None and lp_ev is not None and rets is not None
            linf, kl = _kl_and_linf(lp_ref, lp_ev)
            p2[f"w_protect_{wp}"] = {
                "kv_ret": round(float(np.mean(rets)), 4),
                "ov": ev96["ov"], "delta_ov": round(ev96["ov"] - ref96["ov"], 4),
                "st": ev96["st"], "delta_st": round(ev96["st"] - ref96["st"], 4),
                "ch": ev96["ch"], "delta_ch": round(ev96["ch"] - ref96["ch"], 4),
                "mid_re": ev_mid, "delta_mid_re": round(ev_mid - ref_mid, 4),
                "lpLinf": linf, "kl": kl,
            }
            print(
                f"  [Probe 2 {arm:20s} W_prot={wp}] KV={100*np.mean(rets):4.1f}% Ov={ev96['ov']:.3f}(Δ{ev96['ov']-ref96['ov']:+.3f}) "
                f"St={ev96['st']:.3f} Ch={ev96['ch']:.3f} MidRe={ev_mid:.3f} KL={kl:.4f}",
                flush=True,
            )
        forensics["probe2_w_protect"][arm] = p2
        del m
        torch.cuda.empty_cache()

    # Probe 3: Zero-retrain vault_mscale on naive_helical_v2 & jacobian_helical_v2
    for arm in ("naive_helical_v2", "jacobian_helical_v2"):
        m = _load_cached(arm)
        for blk in m.blocks:
            if isinstance(blk.attn, HelicalMRoPEGQA):
                blk.attn.set_vault_mscale(True, orig_max_len=1536, coeff=0.1, power=1.0)
        ce_ms, _, _ = _compute_ce(m, clips_long144, n_frames=144, eval_bs=2)
        s96 = _sum_ce(ce_ms, clips_long144, 96, 144)
        s_mid = _sum_ce(ce_ms, clips_long144, 24, 144, extra_mask=masks144["re_mid"])["masked"]
        forensics["probe3_vault_mscale"][arm] = {**s96, "mid_re": s_mid}
        print(f"  [Probe 3 {arm:22s} +vault_mscale] 144f b96: Ov={s96['ov']:.3f} St={s96['st']:.3f} Ch={s96['ch']:.3f} MidRe={s_mid:.3f}", flush=True)
        del m
        torch.cuda.empty_cache()

    partA_s = round(time.time() - t_pa, 1)
    print(f"=== Part A Complete in {partA_s}s (~${(partA_s/3600)*H100_RATE_PER_HR:.3f}) ===\n", flush=True)

    # ===== PART B (~$1.00): 2 SURGICAL 30.2M ARMS =====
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

    grad_accum = max(1, batch_size // micro_bs)
    v3_results: Dict[str, Any] = {}

    for arm in V3_ARMS:
        t_arm = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)

        model = VideoWorldModel(arm=arm, slot_pool_mode="mean").to(device)
        n_params = model.count_parameters()
        ckpt_path = ckpt_dir / f"{arm}_s{steps}.pt"
        val_curve: List[Dict[str, Any]] = []

        if resume_cached and ckpt_path.exists():
            print(f"[Stage 3B-v3] Reusing cached {ckpt_path}", flush=True)
            st = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(st["model"])
            val_curve = st.get("val_curve", [])
            train_s = st.get("train_s", 0.0)
            if arm.startswith("jacobian_"):
                model.set_jacobian_eps(1e-4)
        else:
            print(f"[Stage 3B-v3] === Training {arm} ({n_params:,} params) for {steps} steps ===", flush=True)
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
            eps_anneal_steps = max(20, steps // 5)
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
                    ce_v, _, _ = _compute_ce(model, clips_id24[:32], n_frames=24, eval_bs=16)
                    vs = _sum_ce(ce_v, clips_id24[:32], 1, 24)
                    tok_s = (step * batch_size * 1536) / max(time.time() - t_tr, 1e-3)
                    val_curve.append({"step": step, "train_loss": round(step_loss, 4), "val_ov": vs["ov"], "val_ch": vs["ch"], "gn": round(gn, 3)})
                    print(f"  [{arm:26s}] step {step:4d}/{steps} | tr={step_loss:.4f} val={vs['ov']:.4f}/{vs['ch']:.4f} gn={gn:.2f} ({tok_s/1e3:.1f}k tok/s)", flush=True)
                    model.train()

            train_s = round(time.time() - t_tr, 1)
            if arm.startswith("jacobian_"):
                model.set_jacobian_eps(1e-4)
            torch.save({"model": model.state_dict(), "val_curve": val_curve, "train_s": train_s, "n_params": n_params}, ckpt_path)
            vol.commit()

        # Full Evals A-E
        model.eval()
        ce_id24, _, _ = _compute_ce(model, clips_id24, n_frames=24, eval_bs=16)
        ea = _sum_ce(ce_id24, clips_id24, 1, 24)
        unp_f12 = _sum_ce(ce_id24, clips_id24, 12, 13)
        unp_f13_23 = _sum_ce(ce_id24, clips_id24, 13, 24)
        unp_post = _sum_ce(ce_id24, clips_id24, 12, 24)

        ce_fps72, _, _ = _compute_ce(model, clips_fps72, n_frames=72, eval_bs=4)
        eb = _sum_ce(ce_fps72, clips_fps72, 48, 72)

        ce_144, _, _ = _compute_ce(model, clips_long144, n_frames=144, eval_bs=2)
        b1_23 = _sum_ce(ce_144, clips_long144, 1, 24)
        b24_47 = _sum_ce(ce_144, clips_long144, 24, 48)
        b48_95 = _sum_ce(ce_144, clips_long144, 48, 96)
        b96_143 = _sum_ce(ce_144, clips_long144, 96, 144)
        re_mid = _sum_ce(ce_144, clips_long144, 24, 144, extra_mask=masks144["re_mid"])["masked"]
        non_re = _sum_ce(ce_144, clips_long144, 24, 144, extra_mask=masks144["non_re"])["masked"]
        st_never_96 = _sum_ce(ce_144, clips_long144, 96, 144, extra_mask=masks144["st_never"])["masked"]
        st_post_96 = _sum_ce(ce_144, clips_long144, 96, 144, extra_mask=masks144["st_post"])["masked"]

        ce_pause, _, _ = _compute_ce(model, clips_pause88, n_frames=88, eval_bs=4)
        p_f76 = _sum_ce(ce_pause, clips_pause88, 76, 77)
        p_f77_87 = _sum_ce(ce_pause, clips_pause88, 77, 88)
        p_post = _sum_ce(ce_pause, clips_pause88, 76, 88)

        # Eval E (tau=0.02 & tau=0.05) + W_protect=2 check for naive_helical_mean_rot
        sub_p = clips_pause88[:24]
        ce_144_ref, _, lp_144_ref = _compute_ce(model, sub144, n_frames=144, eval_bs=1, return_logprobs_slice=(96, 144))
        ref144 = _sum_ce(ce_144_ref, sub144, 96, 144)
        ref144_mid = _sum_ce(ce_144_ref, sub144, 24, 144, extra_mask=sub144_mid)["masked"]
        ce_p_ref, _, lp_p_ref = _compute_ce(model, sub_p, n_frames=88, eval_bs=2, return_logprobs_slice=(76, 88))
        refp_f76 = _sum_ce(ce_p_ref, sub_p, 76, 77)
        refp_post = _sum_ce(ce_p_ref, sub_p, 76, 88)

        ev_dict: Dict[str, Any] = {"dense_ref": {"144f": {**ref144, "mid_re": ref144_mid}, "pause_f76": refp_f76, "pause_post": refp_post}}
        for tau in (0.02, 0.05):
            tkey = f"tau_{str(tau).replace('.', '')}"
            ce_144_ev, rets_144, lp_144_ev = _compute_ce(model, sub144, n_frames=144, eval_bs=1, evict_gate_threshold=tau, return_logprobs_slice=(96, 144))
            ev144 = _sum_ce(ce_144_ev, sub144, 96, 144)
            ev144_mid = _sum_ce(ce_144_ev, sub144, 24, 144, extra_mask=sub144_mid)["masked"]
            assert lp_144_ref is not None and lp_144_ev is not None and rets_144 is not None
            linf144, kl144 = _kl_and_linf(lp_144_ref, lp_144_ev)

            ce_p_ev, rets_p, lp_p_ev = _compute_ce(model, sub_p, n_frames=88, eval_bs=2, evict_gate_threshold=tau, return_logprobs_slice=(76, 88))
            evp_f76 = _sum_ce(ce_p_ev, sub_p, 76, 77)
            evp_post = _sum_ce(ce_p_ev, sub_p, 76, 88)
            assert lp_p_ref is not None and lp_p_ev is not None and rets_p is not None
            linfp, klp = _kl_and_linf(lp_p_ref, lp_p_ev)

            ev_dict[tkey] = {
                "long144_kv_ret": round(float(np.mean(rets_144)), 4),
                "long144_kv_per_layer": rets_144,
                "long144_ov": ev144["ov"], "long144_delta_ov": round(ev144["ov"] - ref144["ov"], 4),
                "long144_st": ev144["st"], "long144_delta_st": round(ev144["st"] - ref144["st"], 4),
                "long144_ch": ev144["ch"], "long144_delta_ch": round(ev144["ch"] - ref144["ch"], 4),
                "long144_mid_re": ev144_mid, "long144_delta_mid_re": round(ev144_mid - ref144_mid, 4),
                "long144_lpLinf": linf144, "long144_kl": kl144,
                "pause64_kv_ret": round(float(np.mean(rets_p)), 4),
                "pause64_f76_ch": evp_f76["ch"], "pause64_f76_delta": round(evp_f76["ch"] - refp_f76["ch"], 4),
                "pause64_post_ch": evp_post["ch"], "pause64_post_delta": round(evp_post["ch"] - refp_post["ch"], 4),
                "pause64_lpLinf": linfp, "pause64_kl": klp,
            }

        v3_results[arm] = {
            "params": n_params, "train_s": train_s, "val_curve": val_curve,
            "eval_A_id24": ea,
            "eval_B_fps3x_72f": eb,
            "eval_C_long144f": {
                "b1_23": b1_23, "b24_47": b24_47, "b48_95": b48_95, "b96_143": b96_143,
                "mid_reexpose_24_nll": re_mid, "non_reexpose_ch_nll": non_re,
                "b96_st_never_touched": st_never_96, "b96_st_post_overwrite": st_post_96,
            },
            "eval_D_pause64": {
                "f76_ch": p_f76["ch"], "delta_f76_ch": round(p_f76["ch"] - unp_f12["ch"], 4),
                "f77_87_ch": p_f77_87["ch"], "delta_f77_87_ch": round(p_f77_87["ch"] - unp_f13_23["ch"], 4),
                "post_all_ch": p_post["ch"], "delta_post_all_ch": round(p_post["ch"] - unp_post["ch"], 4),
            },
            "eval_E_eviction": ev_dict,
        }
        e5 = ev_dict["tau_005"]
        print(
            f"[Stage 3B-v3] Done {arm:26s} ({time.time()-t_arm:.1f}s) | ID={ea['ov']:.3f}/{ea['ch']:.3f} "
            f"FPS3x={eb['ov']:.3f}/{eb['ch']:.3f} L144_96={b96_143['ov']:.3f}/{b96_143['ch']:.3f}(St={b96_143['st']:.3f}, never={st_never_96:.3f}/post={st_post_96:.3f}) "
            f"MidRe={re_mid:.3f} NonRe={non_re:.3f} Pause_f76={p_f76['ch']:.3f}(Δ{p_f76['ch']-unp_f12['ch']:+.3f}) Δall={p_post['ch']-unp_post['ch']:+.3f} | "
            f"Ev(τ=0.05): KV={100*e5['long144_kv_ret']:.1f}% Ov={e5['long144_ov']:.3f} Ch={e5['long144_ch']:.3f} MidRe={e5['long144_mid_re']:.3f} KL={e5['long144_kl']:.4f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    # Equal-KV Sink+W controls on cached w2ruler baselines matched to jacobian_helical_2tier_w4!
    e5_2t = v3_results["jacobian_helical_2tier_w4"]["eval_E_eviction"]["tau_005"]
    t144 = float(e5_2t["long144_kv_ret"])
    tp = float(e5_2t["pause64_kv_ret"])
    r_mem_144 = max(4.0 / 144.0, (4.0 * t144 - 2.0 / 144.0) / 3.0)
    w144 = max(2, int(math.ceil(r_mem_144 * 144.0)) - 2)
    r_mem_p = max(4.0 / 88.0, (4.0 * tp - 2.0 / 88.0) / 3.0)
    wp = max(2, int(math.ceil(r_mem_p * 88.0)) - 2)
    sink_matched: Dict[str, Any] = {}
    sub_p = clips_pause88[:24]
    for b_arm in ("standard_mrope_w2ruler", "hope_hybrid_t_w2ruler"):
        m = _load_cached(b_arm)
        ce144_sw, r144_sw, _ = _compute_ce(m, sub144, n_frames=144, eval_bs=1, sink_window_frames=(2, w144))
        s144 = _sum_ce(ce144_sw, sub144, 96, 144)
        s144_mid = _sum_ce(ce144_sw, sub144, 24, 144, extra_mask=sub144_mid)["masked"]
        cep_sw, rp_sw, _ = _compute_ce(m, sub_p, n_frames=88, eval_bs=2, sink_window_frames=(2, wp))
        sp_f76 = _sum_ce(cep_sw, sub_p, 76, 77)
        sp_post = _sum_ce(cep_sw, sub_p, 76, 88)
        sink_matched[b_arm] = {
            "long144_sink_recent": [2, w144], "long144_kv_ret": r144_sw[0] if r144_sw else None,
            "long144_ov": s144["ov"], "long144_st": s144["st"], "long144_ch": s144["ch"], "long144_mid_re": s144_mid,
            "pause64_sink_recent": [2, wp], "pause64_kv_ret": rp_sw[0] if rp_sw else None,
            "pause64_f76_ch": sp_f76["ch"], "pause64_post_ch": sp_post["ch"],
        }
        print(
            f"  [Sink+W {b_arm:24s} matched to 2tier_w4] 144f KV={r144_sw[0]:.3f} Ov/St/Ch={s144['ov']:.3f}/{s144['st']:.3f}/{s144['ch']:.3f} MidRe={s144_mid:.3f} | "
            f"Pause KV={rp_sw[0]:.3f} f76={sp_f76['ch']:.3f} post={sp_post['ch']:.3f}",
            flush=True,
        )
        del m
        torch.cuda.empty_cache()

    total_s = round(time.time() - t_global, 1)
    est_cost = round((total_s / 3600.0) * H100_RATE_PER_HR, 4)
    out = {
        "partA_elapsed_s": partA_s,
        "total_elapsed_s": total_s,
        "est_cost_usd": est_cost,
        "forensics": forensics,
        "v3_arms": v3_results,
        "sink_matched_to_2tier_w4": sink_matched,
    }
    (ckpt_dir / "stage3b_v3_lock_results.json").write_text(json.dumps(out, indent=2))
    vol.commit()
    print(f"\n[Stage 3B-v3] COMPLETE in {total_s}s (~${est_cost:.3f} at $4.30/hr).", flush=True)
    return out


@app.local_entrypoint()
def main(steps: int = 1600, batch_size: int = 32, micro_bs: int = 16, resume_cached: bool = True):
    rep = run_stage3b_v3_lock.remote(steps=steps, batch_size=batch_size, micro_bs=micro_bs, resume_cached=resume_cached)
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage3b_v3_lock_results.json").write_text(json.dumps(rep, indent=2))
    print(f"Saved results/stage3b_v3_lock_results.json (elapsed={rep['total_elapsed_s']}s, cost~${rep['est_cost_usd']:.3f})")
