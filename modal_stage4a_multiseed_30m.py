"""Stage 4A (~$1.95 H100): 3-Seed Confidence Intervals at ~30.2M on DROID (`PREREG_STAGE4_PAPER_SCALE.md`).

Reuses cached seed=42 checkpoints from `/vol/droid_wm_32m_v2/` and trains seeds {101, 202} for the
3 locked comparison arms: `standard_mrope_w2ruler`, `hope_hybrid_t_w2ruler`, `naive_helical_mean_rot`.
Evaluates all dense metrics, `+vault_mscale`, and `W_protect=4` (~79% KV evicted) vs equal-KV `Sink+W`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage4a-multiseed"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy>=1.26.0")
    .add_local_dir(
        str(Path(__file__).resolve().parent / "helical_mrope"),
        remote_path="/root/helical_mrope",
    )
)

CORE_ARMS = ("standard_mrope_w2ruler", "hope_hybrid_t_w2ruler", "naive_helical_mean_rot")
SEEDS = (42, 101, 202)


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage4a_multiseed(steps: int = 1600, batch_size: int = 32, micro_bs: int = 16) -> Dict[str, Any]:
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
        model: VideoWorldModel,
        clips: torch.Tensor,
        n_frames: int,
        eval_bs: int = 8,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        evict_protect_recent_frames: int = 0,
    ) -> Tuple[torch.Tensor, Optional[float]]:
        model.eval()
        N, T = clips.shape
        ce_all = torch.zeros((N, n_frames, 64), dtype=torch.float32)
        rets: List[float] = []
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
            if wd and diags is not None:
                rets.append(float(np.mean([float(d["kv_retention_frac"].item()) for d in diags if "kv_retention_frac" in d])))
        return ce_all, (round(float(np.mean(rets)), 4) if rets else None)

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

    grad_accum = max(1, batch_size // micro_bs)
    runs: List[Dict[str, Any]] = []
    sub144, sub144_mid = clips_long144[:16], mid_mask144[:16]

    for seed in SEEDS:
        seed_ret_target = 0.215  # updated dynamically from naive_helical_mean_rot W_prot=4
        seed_models_ckpts: Dict[str, Path] = {}
        for arm in CORE_ARMS:
            t_arm = time.time()
            # Reuse seed=42 cached checkpoints from Stage 3B-v2/v3!
            ckpt_path = ckpt_dir / (f"{arm}_s{steps}.pt" if seed == 42 else f"{arm}_seed{seed}_s{steps}.pt")
            model = VideoWorldModel(arm=arm, slot_pool_mode="mean").to(device)
            if ckpt_path.exists():
                print(f"[Stage 4A] Reusing cached {ckpt_path.name}", flush=True)
                st = torch.load(ckpt_path, map_location=device, weights_only=False)
                model.load_state_dict(st["model"])
                train_s = st.get("train_s", 0.0)
            else:
                print(f"[Stage 4A] Training {arm} seed={seed} ({model.count_parameters():,} params)...", flush=True)
                torch.manual_seed(seed)
                np.random.seed(seed)
                rng = np.random.default_rng(seed)
                decay_p, nodecay_p = [], []
                for name, p in model.named_parameters():
                    if not p.requires_grad:
                        continue
                    (nodecay_p if (p.dim() < 2 or "tok_emb" in name or "norm" in name) else decay_p).append(p)
                opt = torch.optim.AdamW(
                    [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
                    lr=6e-4, betas=(0.9, 0.95), fused=True,
                )
                warmup_steps = max(20, steps // 10)
                model.train()
                t_tr = time.time()
                for step in range(1, steps + 1):
                    lr = 6e-4 * (step / warmup_steps) if step <= warmup_steps else 6e-5 + 0.5 * (6e-4 - 6e-5) * (1.0 + math.cos(math.pi * (step - warmup_steps) / max(1, steps - warmup_steps)))
                    for pg in opt.param_groups:
                        pg["lr"] = lr
                    opt.zero_grad(set_to_none=True)
                    for _ in range(grad_accum):
                        xb = _sample_batch(micro_bs, rng).to(device, non_blocking=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            logits, _ = model(xb, n_frames=24)
                            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, model.vocab_size), xb[:, 1:].reshape(-1)) / float(grad_accum)
                        loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    if step % 800 == 0:
                        print(f"  [{arm:24s} s{seed}] step {step}/{steps} loss={loss.item()*grad_accum:.4f}", flush=True)
                train_s = round(time.time() - t_tr, 1)
                torch.save({"model": model.state_dict(), "train_s": train_s}, ckpt_path)
                vol.commit()

            seed_models_ckpts[arm] = ckpt_path
            model.eval()
            ce_id, _ = _compute_ce(model, clips_id24, 24, eval_bs=16)
            ea = _sum_ce(ce_id, clips_id24, 1, 24)
            unp_f12 = _sum_ce(ce_id, clips_id24, 12, 13)["ch"]
            unp_post = _sum_ce(ce_id, clips_id24, 12, 24)["ch"]

            ce_fps, _ = _compute_ce(model, clips_fps72, 72, eval_bs=4)
            eb = _sum_ce(ce_fps, clips_fps72, 48, 72)

            ce_144, _ = _compute_ce(model, clips_long144, 144, eval_bs=2)
            ec96 = _sum_ce(ce_144, clips_long144, 96, 144)
            mid_re = _sum_ce(ce_144, clips_long144, 24, 144, mask=mid_mask144)["masked"]
            non_re = _sum_ce(ce_144, clips_long144, 24, 144, mask=non_mask144)["masked"]

            ce_p, _ = _compute_ce(model, clips_pause88, 88, eval_bs=4)
            pf76 = _sum_ce(ce_p, clips_pause88, 76, 77)["ch"]
            ppost = _sum_ce(ce_p, clips_pause88, 76, 88)["ch"]

            row: Dict[str, Any] = {
                "arm": arm, "seed": seed, "train_s": train_s,
                "id_ov": ea["ov"], "id_ch": ea["ch"],
                "fps3x_ov": eb["ov"], "fps3x_ch": eb["ch"],
                "l144_ov": ec96["ov"], "l144_st": ec96["st"], "l144_ch": ec96["ch"],
                "mid_re": mid_re, "non_re": non_re,
                "pause_f76": pf76, "pause_df76": round(pf76 - unp_f12, 4),
                "pause_post": ppost, "pause_dall": round(ppost - unp_post, 4),
            }

            if arm == "naive_helical_mean_rot":
                # Also eval W_protect=4 tau=0.05 sparse KV eviction & +vault_mscale!
                ce_ev, ret_ev = _compute_ce(model, sub144, 144, eval_bs=1, evict_gate_threshold=0.05, evict_protect_recent_frames=4)
                ev96 = _sum_ce(ce_ev, sub144, 96, 144)
                ev_mid = _sum_ce(ce_ev, sub144, 24, 144, mask=sub144_mid)["masked"]
                row["evict_w4_kv"] = ret_ev
                row["evict_w4_ov"] = ev96["ov"]
                row["evict_w4_ch"] = ev96["ch"]
                row["evict_w4_mid_re"] = ev_mid
                if ret_ev is not None:
                    seed_ret_target = ret_ev

                for blk in model.blocks:
                    if isinstance(blk.attn, HelicalMRoPEGQA):
                        blk.attn.set_vault_mscale(True, orig_max_len=1536, coeff=0.1, power=1.0)
                ce_ms, _ = _compute_ce(model, clips_long144, 144, eval_bs=2)
                ms96 = _sum_ce(ce_ms, clips_long144, 96, 144)
                row["mscale_l144_ov"] = ms96["ov"]
                row["mscale_l144_ch"] = ms96["ch"]
                row["mscale_mid_re"] = _sum_ce(ce_ms, clips_long144, 24, 144, mask=mid_mask144)["masked"]

            runs.append(row)
            print(
                f"  [4A {arm:24s} s{seed}] ({time.time()-t_arm:5.1f}s) | ID={ea['ov']:.3f}/{ea['ch']:.3f} "
                f"FPS3x={eb['ov']:.3f}/{eb['ch']:.3f} L144={ec96['ov']:.3f}/{ec96['ch']:.3f} MidRe={mid_re:.3f} Pause_f76={pf76:.3f}(Δ{row['pause_df76']:+.3f})",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()

        # Equal-KV Sink+W matched to this seed's naive_helical_mean_rot W_prot=4 retention!
        r_mem = max(4.0 / 144.0, (4.0 * seed_ret_target - 2.0 / 144.0) / 3.0)
        w144 = max(2, int(math.ceil(r_mem * 144.0)) - 2)
        for b_arm in ("standard_mrope_w2ruler", "hope_hybrid_t_w2ruler"):
            m = VideoWorldModel(arm=b_arm, slot_pool_mode="mean").to(device)
            m.load_state_dict(torch.load(seed_models_ckpts[b_arm], map_location=device, weights_only=False)["model"])
            ce_sw, ret_sw = _compute_ce(m, sub144, 144, eval_bs=1, sink_window_frames=(2, w144))
            sw96 = _sum_ce(ce_sw, sub144, 96, 144)
            sw_mid = _sum_ce(ce_sw, sub144, 24, 144, mask=sub144_mid)["masked"]
            for r in runs:
                if r["arm"] == b_arm and r["seed"] == seed:
                    r["evict_w4_kv"] = ret_sw
                    r["evict_w4_ov"] = sw96["ov"]
                    r["evict_w4_ch"] = sw96["ch"]
                    r["evict_w4_mid_re"] = sw_mid
            del m
            torch.cuda.empty_cache()

    # Aggregate 3-seed mean ± std
    agg: Dict[str, Any] = {}
    metric_keys = [
        "id_ov", "id_ch", "fps3x_ov", "fps3x_ch", "l144_ov", "l144_st", "l144_ch",
        "mid_re", "non_re", "pause_f76", "pause_df76", "pause_dall",
        "evict_w4_kv", "evict_w4_ov", "evict_w4_ch", "evict_w4_mid_re",
    ]
    for arm in CORE_ARMS:
        arows = [r for r in runs if r["arm"] == arm]
        agg[arm] = {}
        for k in metric_keys:
            vals = [r[k] for r in arows if k in r and r[k] is not None]
            if vals:
                arr = np.array(vals, dtype=np.float64)
                agg[arm][k] = {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4)}

    total_s = round(time.time() - t_global, 1)
    est_cost = round((total_s / 3600.0) * H100_RATE_PER_HR, 4)
    out = {"total_elapsed_s": total_s, "est_cost_usd": est_cost, "runs": runs, "summary_3seed": agg}
    (ckpt_dir / "stage4a_multiseed_results.json").write_text(json.dumps(out, indent=2))
    vol.commit()
    print(f"\n[Stage 4A] COMPLETE in {total_s}s (~${est_cost:.3f}).", flush=True)
    print(json.dumps(agg, indent=2), flush=True)
    return out


@app.local_entrypoint()
def main():
    rep = run_stage4a_multiseed.remote()
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage4a_multiseed_30m.json").write_text(json.dumps(rep, indent=2))
    print(f"Saved results/stage4a_multiseed_30m.json (cost~${rep['est_cost_usd']:.3f})")
