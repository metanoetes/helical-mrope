"""Stage 3B (~$2.20-$2.80 H100): Pre-Registered 31M 5-Arm Real-Video World-Model Kill-Gate (`VIDEO_WM_32M_v2`).

Trains 5 strictly parameter-matched (~30.8M, <0.12% spread, 0.000% Naive vs Jacobian) raster-causal
2D+T autoregressive video world models from scratch on cached `lerobot/droid_1.0.1` `amused-256` 8x8
discrete video tokens (`/vol/droid_vq8x8_v1/`), then evaluates the full un-gameable Evals A-E suite:
  - Eval A: ID `24f @ 5fps` (Overall NLL & Motion-Active `NLL_changed`)
  - Eval B: OOD `3x FPS` `72f @ 15fps` (+ `Standard M-RoPE W=24` control)
  - Eval C: OOD `6x` Long Rollout `144f @ 15fps` (bucketed NLL, `NLL_reexpose_24+`, `NLL_mid_reexpose_24+`)
  - Eval D: OOD `Pause64` Real-Video Skewed-Dwell Dilution (split `f76` vs `f77..87` & `ΔNLL_pause`)
  - Eval E: OOD Physical Causal KV Eviction (`tau in {0.02, 0.05}`, per-layer KV%, exact logit shift,
            and equal-KV-budget `Sink(2f)+Recent(W)` controls on `Standard M-RoPE` & `HoPE`)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage3b-wm32m"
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


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage3b_world_model(
    slot_pool_mode: str = "rms",
    steps: int = 1600,
    batch_size: int = 32,
    micro_bs: int = 16,
    lr_max: float = 6e-4,
    lr_min: float = 6e-5,
    arms: Optional[List[str]] = None,
    seed: int = 42,
    resume_cached: bool = True,
) -> Dict[str, Any]:
    import sys
    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root")
    from helical_mrope.video_wm import VIDEO_WM_ARMS, VideoWorldModel

    t_global = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    data_dir = Path("/vol/droid_vq8x8_v1")
    ckpt_dir = Path("/vol/droid_wm_32m_v2")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)  # (N, 64) int16
    print(f"[Stage 3B] Loaded tokens {tuple(all_tokens.shape)} ({all_tokens.numel()*2/1e6:.1f} MB), pool={slot_pool_mode}", flush=True)

    eps_all = index["episodes"]
    train_eps = [e for e in eps_all if (not e["is_val"]) and e["length"] >= 72]
    val_eps_72 = [e for e in eps_all if e["is_val"] and e["length"] >= 72]
    val_eps_160 = [e for e in eps_all if e["is_val"] and e["length"] >= 160]
    print(
        f"[Stage 3B] Episodes: train(>=72f)={len(train_eps)}, val(>=72f)={len(val_eps_72)}, val(>=160f)={len(val_eps_160)}",
        flush=True,
    )
    assert len(train_eps) >= 200 and len(val_eps_160) >= 48

    # Fixed deterministic evaluation clips (IDENTICAL across all 5 arms!)
    eval_rng = np.random.default_rng(2026)
    val_160_perm = eval_rng.permutation(len(val_eps_160))
    eval_64_eps = [val_eps_160[int(i)] for i in val_160_perm[: min(64, len(val_eps_160))]]
    eval_48_eps = eval_64_eps[: min(48, len(eval_64_eps))]

    def _build_fixed_clips(ep_list: List[Dict[str, Any]], n_frames: int, stride: int) -> torch.Tensor:
        clips = []
        span = (n_frames - 1) * stride + 1
        for e in ep_list:
            assert e["length"] >= span
            seq = all_tokens[e["offset"] : e["offset"] + span : stride]  # (n_frames, 64)
            clips.append(seq.reshape(-1))
        return torch.stack(clips, dim=0).to(torch.long)  # (N, n_frames * 64)

    clips_id24 = _build_fixed_clips(eval_64_eps, n_frames=24, stride=3)      # (64, 1536) 5fps
    clips_fps72 = _build_fixed_clips(eval_64_eps, n_frames=72, stride=1)     # (64, 4608) 15fps (exact same 4.8s!)
    clips_long144 = _build_fixed_clips(eval_48_eps, n_frames=144, stride=1)  # (48, 9216) 15fps
    # Pause64: first 12 frames @ 5fps + frame 11 repeated 64 times + frames 12..23 @ 5fps = 88 frames
    clips_pause88 = torch.cat(
        [
            clips_id24[:, : 12 * 64],
            clips_id24[:, 11 * 64 : 12 * 64].repeat(1, 64),
            clips_id24[:, 12 * 64 : 24 * 64],
        ],
        dim=1,
    )  # (64, 5632)

    # Precompute exact occlusion re-exposure masks on clips_long144 (144 frames, 64 patches)
    def _precompute_reexpose_masks(clips_2d: torch.Tensor, n_frames: int) -> Tuple[torch.Tensor, torch.Tensor]:
        N = clips_2d.shape[0]
        arr = clips_2d.view(N, n_frames, 64).numpy()
        m_all = np.zeros((N, n_frames, 64), dtype=bool)
        m_mid = np.zeros((N, n_frames, 64), dtype=bool)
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
                    if c != int(col[f - 1]) and c != int(col[f - 2]):
                        if c in seen_all:
                            m_all[bi, f, p] = True
                        if c in seen_mid:
                            m_mid[bi, f, p] = True
        return torch.from_numpy(m_all), torch.from_numpy(m_mid)

    reexp_all_mask144, reexp_mid_mask144 = _precompute_reexpose_masks(clips_long144, 144)
    print(
        f"[Stage 3B] Precomputed 144f eval masks: reexpose_24+={int(reexp_all_mask144.sum()):,}, "
        f"mid_reexpose_24+={int(reexp_mid_mask144.sum()):,}",
        flush=True,
    )

    # Sample a batch of 24-frame @ 5fps training clips (weighted by valid start positions, random phase 0/1/2)
    train_weights = np.array([max(1, e["length"] - 72) for e in train_eps], dtype=np.float64)
    train_probs = train_weights / train_weights.sum()

    def _sample_train_batch(bs: int, rng: np.random.Generator) -> torch.Tensor:
        chosen = rng.choice(len(train_eps), size=bs, replace=True, p=train_probs)
        out = torch.empty((bs, 24 * 64), dtype=torch.long)
        for bi, idx_e in enumerate(chosen):
            e = train_eps[int(idx_e)]
            max_start = e["length"] - (23 * 3 + 1)
            st = int(rng.integers(0, max(1, max_start)))
            seq = all_tokens[e["offset"] + st : e["offset"] + st + 24 * 3 : 3]  # (24, 64)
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
        return_logits_slice: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, Optional[List[float]], Optional[torch.Tensor]]:
        """Returns (ce_frames: (N, n_frames, 64) fp32 with frame 0 zeroed, layer_kv_ret, optional_logits)."""
        model.eval()
        N, T = clips.shape
        ce_all = torch.zeros((N, n_frames, 64), dtype=torch.float32)
        layer_rets: List[List[float]] = [[] for _ in range(model.n_layers)]
        saved_logits: List[torch.Tensor] = []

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
            # Next-token CE: logits[:, t] predicts x[:, t+1] for t = 0 .. T-2
            ce = F.cross_entropy(
                logits[:, :-1, :].float().reshape(-1, model.vocab_size),
                x[:, 1:].reshape(-1),
                reduction="none",
            ).view(x.shape[0], T - 1)
            # Align to target token index 1..T-1
            ce_full = torch.zeros((x.shape[0], T), dtype=torch.float32, device=device)
            ce_full[:, 1:] = ce
            ce_all[s : s + x.shape[0]] = ce_full.view(x.shape[0], n_frames, 64).cpu()

            if return_logits_slice is not None:
                f0, f1 = return_logits_slice
                # logits predicting frames [f0, f1) sit at positions [f0*64 - 1 : f1*64 - 1]
                saved_logits.append(logits[:, f0 * 64 - 1 : f1 * 64 - 1, :].float().cpu())

            if want_diag and diags is not None:
                for li, d in enumerate(diags):
                    if "kv_retention_frac" in d:
                        layer_rets[li].append(float(d["kv_retention_frac"].item()))

        mean_layer_rets = [round(float(np.mean(r)), 4) for r in layer_rets] if layer_rets[0] else None
        out_logits = torch.cat(saved_logits, dim=0) if saved_logits else None
        return ce_all, mean_layer_rets, out_logits

    def _summarize_ce(
        ce_3d: torch.Tensor,
        clips: torch.Tensor,
        f_start: int,
        f_end: int,
        extra_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[float, float]:
        N, F_len, P = ce_3d.shape
        toks = clips.view(N, F_len, P)
        ce_sub = ce_3d[:, f_start:f_end, :]
        ov = float(ce_sub.mean().item())
        changed = toks[:, f_start:f_end, :] != toks[:, f_start - 1 : f_end - 1, :]
        if extra_mask is not None:
            m = extra_mask[:, f_start:f_end, :]
            ch = float(ce_sub[m].mean().item()) if m.any() else float("nan")
        else:
            ch = float(ce_sub[changed].mean().item()) if changed.any() else float("nan")
        return round(ov, 4), round(ch, 4)

    target_arms = arms or list(VIDEO_WM_ARMS)
    all_results: Dict[str, Any] = {}
    trained_models_ckpts: Dict[str, Path] = {}

    grad_accum = max(1, batch_size // micro_bs)
    assert batch_size == micro_bs * grad_accum

    for arm in target_arms:
        t_arm = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)

        model = VideoWorldModel(arm=arm, slot_pool_mode=slot_pool_mode).to(device)
        n_params = model.count_parameters()
        ckpt_path = ckpt_dir / f"{arm}_{slot_pool_mode}_s{steps}.pt"
        val_curve: List[Dict[str, Any]] = []

        if resume_cached and ckpt_path.exists():
            print(f"\n[Stage 3B] Loading cached checkpoint for {arm} ({n_params:,} params) from {ckpt_path}", flush=True)
            state = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            val_curve = state.get("val_curve", [])
            train_s = state.get("train_s", 0.0)
            if arm == "jacobian_helical_mrope":
                model.set_jacobian_eps(1e-4)
        else:
            print(f"\n[Stage 3B] === Training {arm} ({n_params:,} params) for {steps} steps (bs={batch_size}) ===", flush=True)
            # Separate weight decay (no decay on norms, embeddings, 1D gate/decay scalars)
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
            eps_anneal_steps = max(20, steps // 5)  # 20% schedule: log-linear eps 50.0 -> 1e-4 at fixed beta=1.0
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

                if arm == "jacobian_helical_mrope":
                    # Verified 3/3-converged pole-free schedule: FIXED beta=1.0 + log-linear eps: 50.0 -> 1e-4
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

                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                opt.step()

                if step == 1 or step % 250 == 0 or step == steps:
                    ce_v, _, _ = _compute_per_token_ce(model, clips_id24[:32], n_frames=24, eval_bs=16)
                    v_ov, v_ch = _summarize_ce(ce_v, clips_id24[:32], 1, 24)
                    tok_s = (step * batch_size * 1536) / max(time.time() - t_tr, 1e-3)
                    cur_eps = 10.0 ** (log_eps_start + (log_eps_end - log_eps_start) * min(1.0, step / float(eps_anneal_steps))) if arm == "jacobian_helical_mrope" else 0.0
                    val_curve.append(
                        {"step": step, "train_loss": round(step_loss, 4), "val_ov": v_ov, "val_ch": v_ch, "gnorm": round(grad_norm, 3)}
                    )
                    print(
                        f"  [{arm:22s}] step {step:4d}/{steps} | tr={step_loss:.4f} val_ov={v_ov:.4f} val_ch={v_ch:.4f} "
                        f"gn={grad_norm:.2f} eps={cur_eps:.1e} ({tok_s/1e3:.1f}k tok/s)",
                        flush=True,
                    )
                    model.train()

            train_s = round(time.time() - t_tr, 1)
            if arm == "jacobian_helical_mrope":
                model.set_jacobian_eps(1e-4)
            torch.save({"model": model.state_dict(), "val_curve": val_curve, "train_s": train_s, "n_params": n_params}, ckpt_path)
            vol.commit()

        trained_models_ckpts[arm] = ckpt_path

        # ===== EVALS A, B, C, D (Dense) =====
        model.eval()
        # Eval A: ID 24f @ 5fps
        ce_id24, _, _ = _compute_per_token_ce(model, clips_id24, n_frames=24, eval_bs=16)
        id_ov, id_ch = _summarize_ce(ce_id24, clips_id24, 1, 24)
        unp_f12_ov, unp_f12_ch = _summarize_ce(ce_id24, clips_id24, 12, 13)
        unp_f13_23_ov, unp_f13_23_ch = _summarize_ce(ce_id24, clips_id24, 13, 24)
        unp_post_ov, unp_post_ch = _summarize_ce(ce_id24, clips_id24, 12, 24)

        # Eval B: OOD 3x FPS (72f @ 15fps)
        ce_fps72, _, _ = _compute_per_token_ce(model, clips_fps72, n_frames=72, eval_bs=4)
        fps72_ov, fps72_ch = _summarize_ce(ce_fps72, clips_fps72, 48, 72)

        # Eval C: OOD 6x Long Rollout (144f @ 15fps)
        ce_144, _, _ = _compute_per_token_ce(model, clips_long144, n_frames=144, eval_bs=2)
        b_0_23 = _summarize_ce(ce_144, clips_long144, 1, 24)
        b_24_47 = _summarize_ce(ce_144, clips_long144, 24, 48)
        b_48_95 = _summarize_ce(ce_144, clips_long144, 48, 96)
        b_96_143 = _summarize_ce(ce_144, clips_long144, 96, 144)
        _, reexp_all_nll = _summarize_ce(ce_144, clips_long144, 24, 144, extra_mask=reexp_all_mask144)
        _, reexp_mid_nll = _summarize_ce(ce_144, clips_long144, 24, 144, extra_mask=reexp_mid_mask144)

        # Eval D: OOD Pause64 Dilution (88f = 12 active + 64 static + 12 resumed)
        ce_pause, _, _ = _compute_per_token_ce(model, clips_pause88, n_frames=88, eval_bs=4)
        p_f76_ov, p_f76_ch = _summarize_ce(ce_pause, clips_pause88, 76, 77)
        p_f77_87_ov, p_f77_87_ch = _summarize_ce(ce_pause, clips_pause88, 77, 88)
        p_post_ov, p_post_ch = _summarize_ce(ce_pause, clips_pause88, 76, 88)

        arm_res: Dict[str, Any] = {
            "params": n_params,
            "train_s": train_s,
            "val_curve": val_curve,
            "eval_A_id24": {"overall": id_ov, "changed": id_ch, "unpaused_f12_ch": unp_f12_ch, "unpaused_f13_23_ch": unp_f13_23_ch, "unpaused_post_ch": unp_post_ch},
            "eval_B_fps3x_72f": {"overall_f48_71": fps72_ov, "changed_f48_71": fps72_ch},
            "eval_C_long144f": {
                "b1_23_ov_ch": list(b_0_23),
                "b24_47_ov_ch": list(b_24_47),
                "b48_95_ov_ch": list(b_48_95),
                "b96_143_ov_ch": list(b_96_143),
                "reexpose_24_nll": reexp_all_nll,
                "mid_reexpose_24_nll": reexp_mid_nll,
            },
            "eval_D_pause64": {
                "f76_changed": p_f76_ch,
                "delta_f76_changed": round(p_f76_ch - unp_f12_ch, 4),
                "f77_87_changed": p_f77_87_ch,
                "delta_f77_87_changed": round(p_f77_87_ch - unp_f13_23_ch, 4),
                "post_all_changed": p_post_ch,
                "delta_post_all_changed": round(p_post_ch - unp_post_ch, 4),
            },
            "eval_E_eviction": {},
        }

        # Area-Chair Control: Standard M-RoPE (W=24 sliding window) on Evals B, C, D!
        if arm == "standard_mrope":
            ce_fps_w24, _, _ = _compute_per_token_ce(model, clips_fps72, n_frames=72, eval_bs=4, sliding_window_frames=24)
            w24_fps_ov, w24_fps_ch = _summarize_ce(ce_fps_w24, clips_fps72, 48, 72)
            ce_144_w24, _, _ = _compute_per_token_ce(model, clips_long144, n_frames=144, eval_bs=2, sliding_window_frames=24)
            w24_96_ov, w24_96_ch = _summarize_ce(ce_144_w24, clips_long144, 96, 144)
            _, w24_reexp = _summarize_ce(ce_144_w24, clips_long144, 24, 144, extra_mask=reexp_all_mask144)
            _, w24_mid_reexp = _summarize_ce(ce_144_w24, clips_long144, 24, 144, extra_mask=reexp_mid_mask144)
            ce_p_w24, _, _ = _compute_per_token_ce(model, clips_pause88, n_frames=88, eval_bs=4, sliding_window_frames=24)
            _, w24_pf76 = _summarize_ce(ce_p_w24, clips_pause88, 76, 77)
            _, w24_ppost = _summarize_ce(ce_p_w24, clips_pause88, 76, 88)
            arm_res["control_w24_window"] = {
                "fps72_ov_ch": [w24_fps_ov, w24_fps_ch],
                "long144_96_143_ov_ch": [w24_96_ov, w24_96_ch],
                "reexpose_24_nll": w24_reexp,
                "mid_reexpose_24_nll": w24_mid_reexp,
                "pause64_f76_ch": w24_pf76,
                "pause64_delta_post_ch": round(w24_ppost - unp_post_ch, 4),
            }

        # Eval E: Physical Causal KV Eviction on Helical arms (`tau in (0.02, 0.05)`)
        if arm in ("naive_helical_mrope", "jacobian_helical_mrope"):
            # Reference dense logits on subset for exact logit-shift theorem measurement
            sub144 = clips_long144[:16]
            sub144_rm_all = reexp_all_mask144[:16]
            sub144_rm_mid = reexp_mid_mask144[:16]
            ce_144_ref, _, log_144_ref = _compute_per_token_ce(
                model, sub144, n_frames=144, eval_bs=1, return_logits_slice=(96, 144)
            )
            _, ref144_ch = _summarize_ce(ce_144_ref, sub144, 96, 144)
            _, ref144_re = _summarize_ce(ce_144_ref, sub144, 24, 144, extra_mask=sub144_rm_all)
            _, ref144_mid = _summarize_ce(ce_144_ref, sub144, 24, 144, extra_mask=sub144_rm_mid)

            sub_p = clips_pause88[:24]
            ce_p_ref, _, log_p_ref = _compute_per_token_ce(
                model, sub_p, n_frames=88, eval_bs=2, return_logits_slice=(76, 88)
            )
            _, refp_ch = _summarize_ce(ce_p_ref, sub_p, 76, 88)

            for tau in (0.02, 0.05):
                tkey = f"tau_{str(tau).replace('.', '')}"
                ce_144_ev, rets_144, log_144_ev = _compute_per_token_ce(
                    model, sub144, n_frames=144, eval_bs=1, evict_gate_threshold=tau, return_logits_slice=(96, 144)
                )
                _, ev144_ch = _summarize_ce(ce_144_ev, sub144, 96, 144)
                _, ev144_re = _summarize_ce(ce_144_ev, sub144, 24, 144, extra_mask=sub144_rm_all)
                _, ev144_mid = _summarize_ce(ce_144_ev, sub144, 24, 144, extra_mask=sub144_rm_mid)
                assert log_144_ref is not None and log_144_ev is not None and rets_144 is not None
                ls_144 = round(float((log_144_ref - log_144_ev).abs().max(dim=-1).values.mean().item()), 4)

                ce_p_ev, rets_p, log_p_ev = _compute_per_token_ce(
                    model, sub_p, n_frames=88, eval_bs=2, evict_gate_threshold=tau, return_logits_slice=(76, 88)
                )
                _, evp_ch = _summarize_ce(ce_p_ev, sub_p, 76, 88)
                assert log_p_ref is not None and log_p_ev is not None and rets_p is not None
                ls_p = round(float((log_p_ref - log_p_ev).abs().max(dim=-1).values.mean().item()), 4)

                arm_res["eval_E_eviction"][tkey] = {
                    "long144_kv_ret_mean": round(float(np.mean(rets_144)), 4),
                    "long144_kv_ret_per_layer": rets_144,
                    "long144_changed_evict": ev144_ch,
                    "long144_delta_changed": round(ev144_ch - ref144_ch, 4),
                    "long144_reexpose_24_evict": ev144_re,
                    "long144_mid_reexpose_24_evict": ev144_mid,
                    "long144_logit_shift": ls_144,
                    "pause64_kv_ret_mean": round(float(np.mean(rets_p)), 4),
                    "pause64_kv_ret_per_layer": rets_p,
                    "pause64_changed_evict": evp_ch,
                    "pause64_delta_changed": round(evp_ch - refp_ch, 4),
                    "pause64_logit_shift": ls_p,
                }

        all_results[arm] = arm_res
        print(
            f"[Stage 3B] Done {arm} in {time.time()-t_arm:.1f}s | ID={id_ov:.3f}/{id_ch:.3f} "
            f"FPS3x={fps72_ch:.3f} L144_96={b_96_143[1]:.3f} ReExp={reexp_all_nll:.3f} MidReExp={reexp_mid_nll:.3f} "
            f"PauseΔ={arm_res['eval_D_pause64']['delta_post_all_changed']:+.4f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    # Equal-KV-budget Sink(2f) + Recent(W) controls on Standard M-RoPE & HoPE matched to Jacobian tau=0.05!
    if "jacobian_helical_mrope" in all_results and "tau_005" in all_results["jacobian_helical_mrope"]["eval_E_eviction"]:
        jac_ev = all_results["jacobian_helical_mrope"]["eval_E_eviction"]["tau_005"]
        ret144 = float(jac_ev["long144_kv_ret_mean"])
        retp = float(jac_ev["pause64_kv_ret_mean"])
        w144 = max(2, int(math.ceil(ret144 * 144)) - 2)
        wp = max(2, int(math.ceil(retp * 88)) - 2)
        print(f"\n[Stage 3B] Running equal-KV Sink(2f)+Recent(W) controls: 144f W={w144} (target {ret144:.3f}), Pause64 W={wp} (target {retp:.3f})", flush=True)

        sub144 = clips_long144[:16]
        sub144_rm_all = reexp_all_mask144[:16]
        sub144_rm_mid = reexp_mid_mask144[:16]
        sub_p = clips_pause88[:24]

        for b_arm in ("standard_mrope", "hope_hybrid_t"):
            if b_arm not in trained_models_ckpts:
                continue
            m = VideoWorldModel(arm=b_arm, slot_pool_mode=slot_pool_mode).to(device)
            st = torch.load(trained_models_ckpts[b_arm], map_location=device, weights_only=False)
            m.load_state_dict(st["model"])
            m.eval()

            ce144_sw, r144_sw, _ = _compute_per_token_ce(m, sub144, n_frames=144, eval_bs=1, sink_window_frames=(2, w144))
            _, sw144_ch = _summarize_ce(ce144_sw, sub144, 96, 144)
            _, sw144_re = _summarize_ce(ce144_sw, sub144, 24, 144, extra_mask=sub144_rm_all)
            _, sw144_mid = _summarize_ce(ce144_sw, sub144, 24, 144, extra_mask=sub144_rm_mid)

            cep_sw, rp_sw, _ = _compute_per_token_ce(m, sub_p, n_frames=88, eval_bs=2, sink_window_frames=(2, wp))
            _, swp_ch = _summarize_ce(cep_sw, sub_p, 76, 88)

            all_results[b_arm]["eval_E_sink_window_matched"] = {
                "long144_sink_recent": [2, w144],
                "long144_kv_ret": r144_sw[0] if r144_sw else None,
                "long144_changed": sw144_ch,
                "long144_reexpose_24": sw144_re,
                "long144_mid_reexpose_24": sw144_mid,
                "pause64_sink_recent": [2, wp],
                "pause64_kv_ret": rp_sw[0] if rp_sw else None,
                "pause64_changed": swp_ch,
            }
            del m
            torch.cuda.empty_cache()

    total_s = round(time.time() - t_global, 1)
    est_cost = round((total_s / 3600.0) * H100_RATE_PER_HR, 4)
    summary = {
        "slot_pool_mode": slot_pool_mode,
        "steps": steps,
        "batch_size": batch_size,
        "total_tokens_per_arm": steps * batch_size * 1536,
        "total_elapsed_s": total_s,
        "est_cost_usd": est_cost,
        "arms": all_results,
    }
    (ckpt_dir / "stage3b_results.json").write_text(json.dumps(summary, indent=2))
    vol.commit()
    print(f"\n[Stage 3B] COMPLETE in {total_s}s (~${est_cost:.3f} at $4.30/hr).", flush=True)
    return summary


@app.local_entrypoint()
def main(
    slot_pool_mode: str = "rms",
    steps: int = 1600,
    batch_size: int = 32,
    micro_bs: int = 16,
    resume_cached: bool = True,
):
    rep = run_stage3b_world_model.remote(
        slot_pool_mode=slot_pool_mode,
        steps=steps,
        batch_size=batch_size,
        micro_bs=micro_bs,
        resume_cached=resume_cached,
    )
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage3b_wm32m_results.json").write_text(json.dumps(rep, indent=2))
    print(f"Saved results/stage3b_wm32m_results.json (elapsed={rep['total_elapsed_s']}s, cost~${rep['est_cost_usd']:.3f})")
