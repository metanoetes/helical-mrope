"""Stage 4C (~$2.40 H100): 2nd Real-Video Domain (`lerobot/abc_130k_v3_smoke`, Native 30 fps Bimanual Manipulation).

1. Tokenizes all ~313k frames (`85` long-horizon episodes, `224x224 -> 128x128 -> 8x8` aMUSEd-256 bfloat16 VQ,
   deterministic 80/20 episode-hash split -> ~68 train / ~17 val episodes, avg ~3,680 frames/ep!) to `/vol/abc30fps_vq8x8_v1/`.
2. Trains 4 strictly parameter-matched ~30.2M arms (`standard_mrope_w2ruler`, `hope_hybrid_t_w2ruler`,
   `naive_helical_mean_rot`, `jacobian_helical_2tier_w4`) for 1,600 steps on `24` frames @ `5 fps` (`stride = 6`).
3. Evaluates ZERO-SHOT on held-out episodes:
   - ID `24f @ 5fps`
   - OOD `3x FPS`: `72f @ 15fps` (stride 2)
   - OOD `6x REAL CAMERA FPS`: `144f @ 30fps` (stride 1, exact same 4.8s duration at 6x native FPS!)
   - OOD `10x Long Horizon`: `240f @ 30fps` (`15,360` tokens!) + `Mid-ReExp 24+` + `Non-ReExp Ch`
   - OOD `Pause64` + physical KV eviction (`W_protect=4` & Mode B `τ=0.05`) vs matched-KV `Sink+W`!
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage4c-abc30fps"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

tok_image = (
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

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy>=1.26.0")
    .add_local_dir(
        str(Path(__file__).resolve().parent / "helical_mrope"),
        remote_path="/root/helical_mrope",
    )
)

ABC_ARMS = (
    "standard_mrope_w2ruler",
    "hope_hybrid_t_w2ruler",
    "naive_helical_mean_rot",
    "jacobian_helical_2tier_w4",
)


def _abc_is_val(ep_idx: int) -> bool:
    h = int(hashlib.sha256(f"abc_{int(ep_idx)}".encode()).hexdigest()[:8], 16)
    return (h % 100) >= 80  # 80/20 split -> ~17 strictly held-out episodes (~62k val frames!)


@app.function(
    image=tok_image,
    gpu="H100",
    timeout=900,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage4c_tokenize_abc(encode_bs: int = 512, force: bool = False) -> Dict[str, Any]:
    import av
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    import torch.nn.functional as F
    from diffusers import VQModel
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    out_dir = Path("/vol/abc30fps_vq8x8_v1")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "index.json"
    tok_path = out_dir / "tokens_i16.pt"

    if tok_path.exists() and meta_path.exists() and not force:
        idx = json.loads(meta_path.read_text())
        print(f"[Stage 4C Tok] Reusing cached ABC 30fps tokens ({idx['total_frames']:,} frames)", flush=True)
        return {"reused": True, "total_frames": idx["total_frames"], "n_episodes": len(idx["episodes"]), "est_cost_usd": 0.0}

    device = torch.device("cuda")
    vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()

    repo = "lerobot/abc_130k_v3_smoke"
    vkey = "observation.images.top"
    ep_pq = hf_hub_download(repo_id=repo, repo_type="dataset", filename="meta/episodes/chunk-000/file-000.parquet")
    tbl = pq.read_table(ep_pq)

    ep_idx_col = tbl["episode_index"].to_pylist()
    ep_len_col = tbl["length"].to_pylist()
    c_chunk = f"videos/{vkey}/chunk_index"
    c_file = f"videos/{vkey}/file_index"
    c_from = f"videos/{vkey}/from_timestamp"
    chunk_col = tbl[c_chunk].to_pylist()
    file_col = tbl[c_file].to_pylist()
    from_col = tbl[c_from].to_pylist()

    by_file: Dict[int, List[Tuple[int, int, float]]] = {}
    for ei, el, ci, fi, ft in zip(ep_idx_col, ep_len_col, chunk_col, file_col, from_col):
        if int(ci) == 0:
            by_file.setdefault(int(fi), []).append((int(ei), int(el), float(ft)))
    for fi in by_file:
        by_file[fi].sort(key=lambda r: r[2])

    @torch.no_grad()
    def _encode_chunk(arr: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(arr).to(device=device, non_blocking=True).permute(0, 3, 1, 2).to(torch.bfloat16) / 255.0
        x = F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)
        lat = vq.encode(x * 2.0 - 1.0).latents
        _, _, (_, _, idx_t) = vq.quantize(lat)
        return idx_t.reshape(arr.shape[0], 64).to(torch.int16).cpu()

    all_chunks: List[torch.Tensor] = []
    episodes_meta: List[Dict[str, Any]] = []
    g_off = 0

    for fi in sorted(by_file):
        mp4_p = hf_hub_download(repo_id=repo, repo_type="dataset", filename=f"videos/{vkey}/chunk-000/file-{fi:03d}.mp4")
        q_b: "queue.Queue[Any]" = queue.Queue(maxsize=4)
        dec_err: List[BaseException] = []
        dec_n = [0]

        def _prod(p_str: str) -> None:
            try:
                cont = av.open(p_str)
                st = cont.streams.video[0]
                st.thread_type = "AUTO"
                st.thread_count = 8
                buf: List[np.ndarray] = []
                for fr in cont.decode(st):
                    buf.append(fr.to_ndarray(format="rgb24"))
                    dec_n[0] += 1
                    if len(buf) >= encode_bs:
                        q_b.put(np.stack(buf, axis=0))
                        buf.clear()
                if buf:
                    q_b.put(np.stack(buf, axis=0))
                    buf.clear()
                cont.close()
            except BaseException as exc:
                dec_err.append(exc)
            finally:
                q_b.put(None)

        th = threading.Thread(target=_prod, args=(mp4_p,), daemon=True)
        th.start()
        ftoks = []
        while True:
            item = q_b.get()
            if item is None:
                break
            ftoks.append(_encode_chunk(item))
        th.join()
        if dec_err:
            raise dec_err[0]

        ftensor = torch.cat(ftoks, dim=0)
        n_dec = dec_n[0]
        ep_rows = by_file[fi]
        print(f"[Stage 4C Tok] file-{fi:03d}: decoded={n_dec:,}, sum_meta={sum(r[1] for r in ep_rows):,} (diff={n_dec - sum(r[1] for r in ep_rows)})", flush=True)
        cur = 0
        for ei, el, ft in ep_rows:
            sf = int(round(ft * 30.0))
            if abs(sf - cur) > 2:
                sf = cur
            if sf + el > n_dec:
                break
            if el >= 300:
                episodes_meta.append({"episode_index": ei, "offset": g_off + sf, "length": el, "is_val": _abc_is_val(ei)})
            cur = sf + el
        all_chunks.append(ftensor)
        g_off += n_dec

    all_toks = torch.cat(all_chunks, dim=0)
    # Quick static rate & flicker check at native 30fps!
    val_eps = [e for e in episodes_meta if e["is_val"]]
    same30, tot30, aba30, aba_tot = 0, 0, 0, 0
    for e in val_eps:
        seq = all_toks[e["offset"] : e["offset"] + min(1000, e["length"])].to(torch.int32)
        same30 += int((seq[1:] == seq[:-1]).sum().item())
        tot30 += int(seq[1:].numel())
        aba30 += int(((seq[:-2] == seq[2:]) & (seq[1:-1] != seq[:-2])).sum().item())
        aba_tot += int(seq[2:].numel())

    idx_obj = {
        "total_frames": int(all_toks.shape[0]),
        "fps": 30,
        "vocab_size": 8192,
        "static_30fps": round(same30 / max(1, tot30), 4),
        "flicker_aba_30fps": round(aba30 / max(1, aba_tot), 4),
        "episodes": episodes_meta,
    }
    torch.save(all_toks, tok_path)
    meta_path.write_text(json.dumps(idx_obj, indent=2))
    vol.commit()
    el_s = round(time.time() - t0, 1)
    cost = round((el_s / 3600.0) * H100_RATE_PER_HR, 4)
    print(
        f"[Stage 4C Tok] Saved {all_toks.shape[0]:,} frames ({len(episodes_meta)} eps, val={len(val_eps)}), "
        f"static_30fps={idx_obj['static_30fps']:.3f}, flicker={idx_obj['flicker_aba_30fps']:.4f} in {el_s}s (~${cost:.3f})",
        flush=True,
    )
    return {**idx_obj, "episodes": len(episodes_meta), "n_val_eps": len(val_eps), "elapsed_s": el_s, "est_cost_usd": cost}


@app.function(
    image=train_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage4c_train_abc(steps: int = 1600, batch_size: int = 32, micro_bs: int = 16, seed: int = 42) -> Dict[str, Any]:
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

    data_dir = Path("/vol/abc30fps_vq8x8_v1")
    ckpt_dir = Path("/vol/abc30fps_wm_30m_v1")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    eps_all = index["episodes"]
    train_eps = [e for e in eps_all if (not e["is_val"]) and e["length"] >= 300]
    val_eps = [e for e in eps_all if e["is_val"] and e["length"] >= 300]
    print(f"[Stage 4C] ABC 30fps: train_eps={len(train_eps)}, val_eps={len(val_eps)}", flush=True)

    # Sample 4 non-overlapping windows per held-out val episode (episodes are ~3,680 frames long!) -> 48+ clean held-out clips!
    eval_rng = np.random.default_rng(2026)
    eval_anchors: List[Tuple[int, int]] = []  # (offset, length_available)
    for e in val_eps:
        n_win = min(4, e["length"] // 400)
        for wi in range(n_win):
            st = wi * 400 + 20
            if st + 260 <= e["length"]:
                eval_anchors.append((e["offset"] + st, e["length"] - st))
    eval_rng.shuffle(eval_anchors)
    eval_48 = eval_anchors[: min(48, len(eval_anchors))]
    eval_32 = eval_48[: min(32, len(eval_48))]

    def _build(anchors: List[Tuple[int, int]], n_frames: int, stride: int) -> torch.Tensor:
        span = (n_frames - 1) * stride + 1
        return torch.stack([all_tokens[off : off + span : stride].reshape(-1) for off, _ in anchors], dim=0).to(torch.long)

    # Train at 5 fps (stride=6 from 30 fps) -> test 3x FPS (15 fps, stride=2), 6x FPS (30 fps, stride=1!), 10x horizon (240f @ 30fps!), & Pause64!
    clips_id24 = _build(eval_48, 24, 6)       # 5 fps (4.8s)
    clips_fps3x = _build(eval_48, 72, 2)      # 15 fps (exact same 4.8s, 3x FPS!)
    clips_fps6x = _build(eval_32, 144, 1)     # 30 fps (exact same 4.8s, 6x REAL CAMERA FPS!)
    clips_long240 = _build(eval_32[:16], 240, 1)  # 10x training frames (15,360 tokens!)
    clips_pause88 = torch.cat(
        [clips_id24[:, : 12 * 64], clips_id24[:, 11 * 64 : 12 * 64].repeat(1, 64), clips_id24[:, 12 * 64 : 24 * 64]],
        dim=1,
    )

    def _precompute_mid_reexp(clips_2d: torch.Tensor, n_frames: int) -> torch.Tensor:
        N = clips_2d.shape[0]
        arr = clips_2d.view(N, n_frames, 64).numpy()
        m_mid = np.zeros((N, n_frames, 64), dtype=bool)
        for bi in range(N):
            for p in range(64):
                col = arr[bi, :, p]
                seen_mid = set()
                for f in range(26, n_frames):
                    seen_mid.add(int(col[f - 24]))
                    c = int(col[f])
                    if c != int(col[f - 1]) and c != int(col[f - 2]) and c in seen_mid:
                        m_mid[bi, f, p] = True
        return torch.from_numpy(m_mid)

    mid_mask144 = _precompute_mid_reexp(clips_fps6x, 144)
    mid_mask240 = _precompute_mid_reexp(clips_long240, 240)
    print(f"[Stage 4C] Mid-ReExp24+ counts: 144f={int(mid_mask144.sum()):,}, 240f={int(mid_mask240.sum()):,}", flush=True)

    train_weights = np.array([max(1, e["length"] - 150) for e in train_eps], dtype=np.float64)
    train_probs = train_weights / train_weights.sum()

    def _sample_batch(bs: int, rng: np.random.Generator) -> torch.Tensor:
        chosen = rng.choice(len(train_eps), size=bs, replace=True, p=train_probs)
        out = torch.empty((bs, 24 * 64), dtype=torch.long)
        for bi, idx_e in enumerate(chosen):
            e = train_eps[int(idx_e)]
            st = int(rng.integers(0, max(1, e["length"] - 144)))
            out[bi] = all_tokens[e["offset"] + st : e["offset"] + st + 144 : 6].reshape(-1)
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
                    x, n_frames=n_frames, return_diagnostics=wd,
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
        res = {"ov": round(float(sub.mean().item()), 4), "ch": round(float(sub[ch].mean().item()), 4), "st": round(float(sub[st].mean().item()), 4)}
        if mask is not None:
            m = mask[:, f0:f1, :]
            res["masked"] = round(float(sub[m].mean().item()), 4) if m.any() else float("nan")
        return res

    grad_accum = max(1, batch_size // micro_bs)
    results: Dict[str, Any] = {}
    ckpts: Dict[str, Path] = {}

    for arm in ABC_ARMS:
        t_arm = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)

        model = VideoWorldModel(arm=arm, slot_pool_mode="mean").to(device)
        ckpt_path = ckpt_dir / f"{arm}_abc_s{steps}.pt"
        if ckpt_path.exists():
            model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model"])
            if arm.startswith("jacobian_"):
                model.set_jacobian_eps(1e-4)
            train_s = 0.0
        else:
            print(f"\n[Stage 4C ABC-30fps] === Training {arm} ({model.count_parameters():,} params) ===", flush=True)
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
            eps_steps = max(20, steps // 5)
            log_s, log_e = math.log10(50.0), math.log10(1e-4)
            model.train()
            t_tr = time.time()
            for step in range(1, steps + 1):
                lr = 6e-4 * (step / warmup_steps) if step <= warmup_steps else 6e-5 + 0.5 * (6e-4 - 6e-5) * (1.0 + math.cos(math.pi * (step - warmup_steps) / max(1, steps - warmup_steps)))
                for pg in opt.param_groups:
                    pg["lr"] = lr
                if arm.startswith("jacobian_"):
                    model.set_jacobian_eps(10.0 ** (log_s + (log_e - log_s) * min(1.0, step / float(eps_steps))))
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
                    print(f"  [ABC {arm:26s}] step {step}/{steps} loss={loss.item()*grad_accum:.4f}", flush=True)
            train_s = round(time.time() - t_tr, 1)
            if arm.startswith("jacobian_"):
                model.set_jacobian_eps(1e-4)
            torch.save({"model": model.state_dict(), "train_s": train_s}, ckpt_path)
            vol.commit()

        ckpts[arm] = ckpt_path
        model.eval()
        ce_id, _ = _compute_ce(model, clips_id24, 24, eval_bs=16)
        ea = _sum_ce(ce_id, clips_id24, 1, 24)
        unp_f12 = _sum_ce(ce_id, clips_id24, 12, 13)["ch"]
        unp_post = _sum_ce(ce_id, clips_id24, 12, 24)["ch"]

        ce_3x, _ = _compute_ce(model, clips_fps3x, 72, eval_bs=4)
        e3x = _sum_ce(ce_3x, clips_fps3x, 48, 72)

        ce_6x, _ = _compute_ce(model, clips_fps6x, 144, eval_bs=2)
        e6x = _sum_ce(ce_6x, clips_fps6x, 96, 144)
        mid144 = _sum_ce(ce_6x, clips_fps6x, 26, 144, mask=mid_mask144)["masked"]

        ce_240, _ = _compute_ce(model, clips_long240, 240, eval_bs=1)
        e240 = _sum_ce(ce_240, clips_long240, 180, 240)
        mid240 = _sum_ce(ce_240, clips_long240, 26, 240, mask=mid_mask240)["masked"]

        ce_p, _ = _compute_ce(model, clips_pause88, 88, eval_bs=4)
        pf76 = _sum_ce(ce_p, clips_pause88, 76, 77)["ch"]
        ppost = _sum_ce(ce_p, clips_pause88, 76, 88)["ch"]

        arm_out: Dict[str, Any] = {
            "train_s": train_s, "id24_5fps": ea, "fps3x_72f_15fps": e3x,
            "fps6x_144f_30fps": {**e6x, "mid_re": mid144},
            "long10x_240f_30fps": {**e240, "mid_re": mid240},
            "pause64": {"f76_ch": pf76, "df76": round(pf76 - unp_f12, 4), "post_ch": ppost, "dall": round(ppost - unp_post, 4)},
            "eviction": {},
        }
        if arm in ("naive_helical_mean_rot", "jacobian_helical_2tier_w4"):
            wprot = 4 if arm == "naive_helical_mean_rot" else 0
            ce_ev, ret_ev = _compute_ce(model, clips_fps6x[:16], 144, eval_bs=1, evict_gate_threshold=0.05, evict_protect_recent_frames=wprot)
            ev96 = _sum_ce(ce_ev, clips_fps6x[:16], 96, 144)
            arm_out["eviction"]["fps6x_144f"] = {
                "w_protect": wprot, "kv_ret": ret_ev, **ev96,
                "mid_re": _sum_ce(ce_ev, clips_fps6x[:16], 26, 144, mask=mid_mask144[:16])["masked"],
            }
        results[arm] = arm_out
        print(
            f"[Stage 4C ABC] Done {arm:26s} ({time.time()-t_arm:.1f}s) | ID={ea['ov']:.3f}/{ea['ch']:.3f} "
            f"3xFPS={e3x['ov']:.3f}/{e3x['ch']:.3f} 6xFPS={e6x['ov']:.3f}/{e6x['ch']:.3f}(MidRe={mid144:.3f}) "
            f"10x(240f)={e240['ov']:.3f}/{e240['ch']:.3f}(MidRe={mid240:.3f}) Pause_f76={pf76:.3f}(Δ{arm_out['pause64']['df76']:+.3f})",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    # Matched Sink+W on baselines at 144f @ 30fps
    t144 = float(results["naive_helical_mean_rot"]["eviction"]["fps6x_144f"]["kv_ret"])
    r_mem = max(4.0 / 144.0, (4.0 * t144 - 2.0 / 144.0) / 3.0)
    w144 = max(2, int(math.ceil(r_mem * 144.0)) - 2)
    for b_arm in ("standard_mrope_w2ruler", "hope_hybrid_t_w2ruler"):
        m = VideoWorldModel(arm=b_arm, slot_pool_mode="mean").to(device)
        m.load_state_dict(torch.load(ckpts[b_arm], map_location=device, weights_only=False)["model"])
        ce_sw, ret_sw = _compute_ce(m, clips_fps6x[:16], 144, eval_bs=1, sink_window_frames=(2, w144))
        sw96 = _sum_ce(ce_sw, clips_fps6x[:16], 96, 144)
        results[b_arm]["eviction"]["sink_matched_flagship"] = {
            "kv_ret": ret_sw, **sw96, "mid_re": _sum_ce(ce_sw, clips_fps6x[:16], 26, 144, mask=mid_mask144[:16])["masked"],
        }
        del m
        torch.cuda.empty_cache()

    total_s = round(time.time() - t_global, 1)
    est_cost = round((total_s / 3600.0) * H100_RATE_PER_HR, 4)
    summary = {"elapsed_s": total_s, "est_cost_usd": est_cost, "arms": results}
    (ckpt_dir / "stage4c_abc30fps_results.json").write_text(json.dumps(summary, indent=2))
    vol.commit()
    print(f"\n[Stage 4C ABC] COMPLETE in {total_s}s (~${est_cost:.3f}).", flush=True)
    return summary


@app.local_entrypoint()
def main(steps: int = 1600):
    tok_rep = run_stage4c_tokenize_abc.remote()
    tr_rep = run_stage4c_train_abc.remote(steps=steps)
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    full = {"tokenize": tok_rep, "train_eval": tr_rep, "total_est_cost_usd": round(tok_rep.get("est_cost_usd", 0.0) + tr_rep["est_cost_usd"], 4)}
    (out_dir / "stage4c_abc30fps_results.json").write_text(json.dumps(full, indent=2))
    print(f"Saved results/stage4c_abc30fps_results.json (total cost~${full['total_est_cost_usd']:.3f})")
