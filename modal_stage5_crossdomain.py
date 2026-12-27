"""Stage 5 Cross-Domain & Moving-Camera Validation on Modal H100 (`PREREG_STAGE5_CROSSDOMAIN_AND_MOVINGCAM.md`).

Supports BOTH pre-registered Stage 5 real-video datasets with identical anti-overfitting guardrails:
  1. `utaustin_mutex`: `lerobot/utaustin_mutex` (1,500 real Franka eps across 100 tasks, 20 fps static exterior)
       - Train: 24f @ 5 fps (stride=4), 700 steps = 34.4M tok (1.75x raw / 7.0x 5fps epochs), best-val every 100 steps
       - Evals: ID 24f@5fps, OOD 4x FPS (96f@20fps), OOD 6x Horizon (144f@20fps), Pause64, Eviction vs matched Sink+W
  2. `berkeley_rpt`: `lerobot/berkeley_rpt` (908 real moving wrist-camera `hand_image` eps, 30 fps)
       - Train: 24f @ 10 fps (stride=3), 700 steps = 34.4M tok (1.61x raw / 4.83x 10fps epochs), best-val every 100 steps
       - Evals: ID 24f@10fps, OOD 3x FPS (72f@30fps), OOD 6x Horizon (144f@30fps), Pause64, Eviction + g_frame audit

5 strictly parameter-matched ~30.2M arms (8L, d=512, H=8/4, d_head=64, rope_base=10,000):
  1. standard_mrope_w2ruler      (1-head W=2 control for naive_helical_mean_rot)
  2. hope_hybrid_t_w2ruler       (1-head W=2 hybrid-NoPE control)
  3. standard_mrope_2tier_w4     (NEW 2-head W=4,W=2 control strictly matched to jacobian_helical_2tier_w4!)
  4. naive_helical_mean_rot      (Flagship)
  5. jacobian_helical_2tier_w4   (Mode B)

Usage:
  modal run modal_stage5_crossdomain.py --dataset utaustin_mutex --steps 700
  modal run modal_stage5_crossdomain.py --dataset berkeley_rpt --steps 700
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage5-crossdomain"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "utaustin_mutex": {
        "repo_id": "lerobot/utaustin_mutex",
        "video_key": "observation.images.image",
        "fps_native": 20,
        "train_stride": 4,        # 5 fps train (24f = 4.8s)
        "ood_fps_frames": 96,     # 4x real FPS (96f @ 20fps = same 4.8s!)
        "ood_fps_eval_start": 64, # last third of 96f (frames 64..95)
        "camera_type": "static_exterior",
        "n_mp4_files": 3,
    },
    "berkeley_rpt": {
        "repo_id": "lerobot/berkeley_rpt",
        "video_key": "observation.images.hand_image",
        "fps_native": 30,
        "train_stride": 3,        # 10 fps train (24f = 2.4s; avoids 200ms wrist jumps & keeps 4.83x epoch ratio!)
        "ood_fps_frames": 72,     # 3x real FPS (72f @ 30fps = same 2.4s!)
        "ood_fps_eval_start": 48, # last third of 72f (frames 48..71)
        "camera_type": "moving_wrist_camera",
        "n_mp4_files": 3,
    },
}

ARMS_STAGE5: Tuple[str, ...] = (
    "standard_mrope_w2ruler",
    "hope_hybrid_t_w2ruler",
    "standard_mrope_2tier_w4",
    "naive_helical_mean_rot",
    "jacobian_helical_2tier_w4",
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

tok_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "diffusers==0.32.2",
        "transformers==4.48.3",
        "accelerate==1.3.0",
        "huggingface_hub>=0.28.0",
        "pyarrow>=18.0.0",
        "av>=13.0.0",
        "numpy>=1.26.0",
    )
)

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy>=1.26.0")
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)


def _is_val_ep(dataset_key: str, ep_idx: int) -> bool:
    h = int(hashlib.sha256(f"{dataset_key}:{ep_idx}".encode("utf-8")).hexdigest()[:8], 16)
    return (h % 100) >= 85


@app.function(
    image=tok_image,
    gpu="H100",
    timeout=1800,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage5_tokenize(dataset_key: str, encode_bs: int = 256) -> Dict[str, Any]:
    """Gate 0 Pre-Flight: decode LeRobot v3.0 AV1 MP4s, tokenize via amused-256 bfloat16 VQ, check quality."""
    import queue
    import threading
    import av
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    import torch.nn.functional as F
    from diffusers import VQModel
    from huggingface_hub import hf_hub_download

    assert dataset_key in DATASET_SPECS, f"Unknown dataset_key {dataset_key}"
    spec = DATASET_SPECS[dataset_key]
    repo_id = spec["repo_id"]
    vkey = spec["video_key"]
    fps_native = int(spec["fps_native"])
    train_stride = int(spec["train_stride"])

    out_dir = Path(f"/vol/stage5_{dataset_key}_vq8x8_v1")
    idx_path = out_dir / "index.json"
    tok_path = out_dir / "tokens_i16.pt"
    if idx_path.exists() and tok_path.exists():
        cached = json.loads(idx_path.read_text())
        if cached.get("gate0", {}).get("ALL_PASS"):
            print(f"[Stage5 Gate0 {dataset_key}] Reusing cached tokens ({cached['total_frames']:,} frames).", flush=True)
            return {**cached["gate0"], "cached": True, "elapsed_s": 0.0, "est_cost_usd": 0.0}

    t0 = time.time()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    device = torch.device("cuda")
    out_dir.mkdir(parents=True, exist_ok=True)

    vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()

    ep_pq = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename="meta/episodes/chunk-000/file-000.parquet")
    tbl = pq.read_table(ep_pq)
    cols = tbl.column_names
    c_chunk = f"videos/{vkey}/chunk_index"
    c_file = f"videos/{vkey}/file_index"
    c_from = f"videos/{vkey}/from_timestamp"
    c_to = f"videos/{vkey}/to_timestamp"
    for req_c in ("episode_index", "length", c_chunk, c_file, c_from, c_to):
        assert req_c in cols, f"Missing {req_c} in {repo_id}; cols={cols[:20]}"

    by_file: Dict[Tuple[int, int], List[Tuple[int, int, float, float]]] = {}
    for ei, el, ci, fi, ft, tt in zip(
        tbl["episode_index"].to_pylist(),
        tbl["length"].to_pylist(),
        tbl[c_chunk].to_pylist(),
        tbl[c_file].to_pylist(),
        tbl[c_from].to_pylist(),
        tbl[c_to].to_pylist(),
    ):
        by_file.setdefault((int(ci), int(fi)), []).append((int(ei), int(el), float(ft), float(tt)))
    for k in by_file:
        by_file[k].sort(key=lambda r: r[2])

    file_keys = sorted(by_file.keys())
    mp4_paths: Dict[Tuple[int, int], str] = {}
    for ci, fi in file_keys:
        rel = f"videos/{vkey}/chunk-{ci:03d}/file-{fi:03d}.mp4"
        mp4_paths[(ci, fi)] = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=rel)
    print(f"[Stage5 Gate0 {dataset_key}] Downloaded {len(mp4_paths)} mp4 files in {time.time()-t0:.1f}s.", flush=True)

    # Frame-0 VQ reconstruction PSNR gate ([-1, 1] vs [0, 1])
    c0 = av.open(mp4_paths[file_keys[0]])
    s0 = c0.streams.video[0]
    first_img = next(c0.decode(s0)).to_ndarray(format="rgb24")
    c0.close()
    with torch.no_grad():
        t_img = torch.from_numpy(first_img).unsqueeze(0).permute(0, 3, 1, 2).to(device, torch.bfloat16) / 255.0
        t_img = F.interpolate(t_img, size=(128, 128), mode="bilinear", align_corners=False)
        r_m11 = (vq(t_img * 2.0 - 1.0).sample.float().clamp(-1, 1) + 1.0) * 0.5
        r_01 = vq(t_img).sample.float().clamp(0, 1)
        tf = t_img.float()
        psnr_m11 = float(-10.0 * np.log10(max(float((r_m11 - tf).pow(2).mean().item()), 1e-8)))
        psnr_01 = float(-10.0 * np.log10(max(float((r_01 - tf).pow(2).mean().item()), 1e-8)))
        use_m11 = psnr_m11 >= psnr_01
        vq_psnr = round(max(psnr_m11, psnr_01), 2)
    print(f"[Stage5 Gate0 {dataset_key}] VQ PSNR={vq_psnr} dB (m11={psnr_m11:.2f}, 01={psnr_01:.2f}, use_m11={use_m11})", flush=True)

    @torch.no_grad()
    def _encode_chunk(arr: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(arr).to(device=device, non_blocking=True)
        x = x.permute(0, 3, 1, 2).to(torch.bfloat16) / 255.0
        x = F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)
        x_in = (x * 2.0 - 1.0) if use_m11 else x
        lat = vq.encode(x_in).latents
        _, _, (_, _, indices) = vq.quantize(lat)
        return indices.reshape(arr.shape[0], 64).to(torch.int16).cpu()

    all_chunks: List[torch.Tensor] = []
    episodes_meta: List[Dict[str, Any]] = []
    global_off = 0

    for fk in file_keys:
        q_b: "queue.Queue[Any]" = queue.Queue(maxsize=4)
        dec_err: List[BaseException] = []

        def _prod(mp4_f: str) -> None:
            try:
                cont = av.open(mp4_f)
                st = cont.streams.video[0]
                st.thread_type = "AUTO"
                st.thread_count = 8
                buf_f: List[np.ndarray] = []
                for fr in cont.decode(st):
                    buf_f.append(fr.to_ndarray(format="rgb24"))
                    if len(buf_f) >= encode_bs:
                        q_b.put(np.stack(buf_f, axis=0))
                        buf_f.clear()
                if buf_f:
                    q_b.put(np.stack(buf_f, axis=0))
                    buf_f.clear()
                cont.close()
            except BaseException as exc:
                dec_err.append(exc)
            finally:
                q_b.put(None)

        th = threading.Thread(target=_prod, args=(mp4_paths[fk],), daemon=True)
        th.start()
        f_toks: List[torch.Tensor] = []
        while True:
            item = q_b.get()
            if item is None:
                break
            f_toks.append(_encode_chunk(item))
        th.join()
        if dec_err:
            raise dec_err[0]
        file_tensor = torch.cat(f_toks, dim=0)
        n_dec = int(file_tensor.shape[0])
        ep_rows = by_file[fk]
        # In LeRobot v3.0, each episode's exact frame range inside file-k.mp4 is [round(from_ts*fps), +length).
        # The single file-boundary episode at the end of file-k may roll over to [0, len) of file-(k+1); skip it cleanly.
        kept_here = 0
        skipped_here = 0
        for ei, el, ft, tt in ep_rows:
            start_f = int(round(ft * float(fps_native)))
            end_f = start_f + int(el)
            if start_f < 0 or end_f > n_dec:
                skipped_here += 1
                continue
            episodes_meta.append({
                "episode_index": int(ei),
                "offset": int(global_off + start_f),
                "length": int(el),
                "is_val": _is_val_ep(dataset_key, int(ei)),
            })
            kept_here += 1
        assert skipped_here <= 2, f"Unexpectedly skipped {skipped_here} episodes in {fk} (n_dec={n_dec})"
        all_chunks.append(file_tensor)
        global_off += n_dec
        print(
            f"[Stage5 Gate0 {dataset_key}] Encoded {fk}: {n_dec:,} frames "
            f"(kept={kept_here}, boundary_skipped={skipped_here}), total={global_off:,}",
            flush=True,
        )

    tokens = torch.cat(all_chunks, dim=0)  # (N_tot, 64) int16
    assert tokens.shape[0] == global_off

    # Compute exact Gate 0 diagnostics (static rates, A-B-A flicker, codebook usage, val episode lengths)
    tot_pairs_nat, tot_same_nat = 0, 0
    tot_pairs_tr, tot_same_tr = 0, 0
    tot_triples, tot_aba = 0, 0
    for e in episodes_meta:
        off, ln = e["offset"], e["length"]
        if ln >= 3:
            tk = tokens[off : off + ln]
            same1 = (tk[1:] == tk[:-1])
            tot_same_nat += int(same1.sum().item())
            tot_pairs_nat += int(same1.numel())
            aba = (tk[2:] == tk[:-2]) & (tk[1:-1] != tk[:-2])
            tot_aba += int(aba.sum().item())
            tot_triples += int(aba.numel())
        if ln > train_stride:
            tk_tr = tokens[off : off + ln : train_stride]
            if tk_tr.shape[0] >= 2:
                s_tr = (tk_tr[1:] == tk_tr[:-1])
                tot_same_tr += int(s_tr.sum().item())
                tot_pairs_tr += int(s_tr.numel())

    static_native = round(tot_same_nat / max(1, tot_pairs_nat), 4)
    static_train = round(tot_same_tr / max(1, tot_pairs_tr), 4)
    flicker_aba = round(tot_aba / max(1, tot_triples), 4)
    uniq_codes = int(torch.unique(tokens).numel())
    n_train_eps = sum(1 for e in episodes_meta if not e["is_val"])
    n_val_eps = sum(1 for e in episodes_meta if e["is_val"])
    min_tr_len = (24 - 1) * train_stride + 1
    n_train_valid = sum(1 for e in episodes_meta if not e["is_val"] and e["length"] >= min_tr_len)
    n_val_ge160 = sum(1 for e in episodes_meta if e["is_val"] and e["length"] >= 160)
    raw_train_toks = sum(e["length"] * 64 for e in episodes_meta if not e["is_val"] and e["length"] >= min_tr_len)
    uniq_tr_fps_toks = raw_train_toks // train_stride

    gate0 = {
        "dataset": dataset_key,
        "repo_id": repo_id,
        "camera_type": spec["camera_type"],
        "fps_native": fps_native,
        "train_fps": round(fps_native / train_stride, 2),
        "train_stride": train_stride,
        "total_frames": global_off,
        "total_episodes": len(episodes_meta),
        "n_train_eps": n_train_eps,
        "n_train_valid": n_train_valid,
        "n_val_eps": n_val_eps,
        "n_val_ge160": n_val_ge160,
        "raw_train_tokens": raw_train_toks,
        "unique_train_fps_tokens": uniq_tr_fps_toks,
        "vq_psnr_db": vq_psnr,
        "codebook_used": uniq_codes,
        "codebook_pct": round(100.0 * uniq_codes / 8192.0, 2),
        "static_native_fps": static_native,
        "static_train_fps": static_train,
        "flicker_aba_native": flicker_aba,
        "PASS_vq_psnr": vq_psnr > 18.0,
        "PASS_flicker": flicker_aba <= 0.15,
        "PASS_val_eps": n_val_ge160 >= 48,
        "ALL_PASS": (vq_psnr > 18.0) and (flicker_aba <= 0.15) and (n_val_ge160 >= 48),
    }

    torch.save(tokens, tok_path)
    idx_path.write_text(json.dumps({"total_frames": global_off, "gate0": gate0, "episodes": episodes_meta}))
    vol.commit()

    elapsed = round(time.time() - t0, 1)
    est_cost = round((elapsed / 3600.0) * H100_RATE_PER_HR, 4)
    gate0["elapsed_s"] = elapsed
    gate0["est_cost_usd"] = est_cost
    print(f"[Stage5 Gate0 {dataset_key}] COMPLETE ({elapsed}s, ~${est_cost:.3f}): {json.dumps(gate0)}", flush=True)
    return gate0


def _make_30m_model(arm: str):
    from helical_mrope.video_wm import VideoWorldModel

    return VideoWorldModel(
        arm=arm,
        vocab_size=8192,
        n_layers=8,
        d_model=512,
        n_heads=8,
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
    timeout=5400,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage5_train_eval(
    dataset_key: str,
    steps: int = 700,
    batch_size: int = 32,
    micro_bs: int = 16,
    lr_max: float = 6e-4,
    lr_min: float = 6e-5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train & evaluate all 5 Stage-5 30.2M arms with every-100-step best-val restore & matched 2-tier controls."""
    import sys
    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root")
    from helical_mrope.mrope_gqa import HelicalMRoPEGQA
    from helical_mrope.video_wm import strict_mid_reexp_mask

    assert dataset_key in DATASET_SPECS
    spec = DATASET_SPECS[dataset_key]
    train_stride = int(spec["train_stride"])
    ood_fps_frames = int(spec["ood_fps_frames"])
    ood_fps_eval_start = int(spec["ood_fps_eval_start"])

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    data_dir = Path(f"/vol/stage5_{dataset_key}_vq8x8_v1")
    ckpt_dir = Path(f"/vol/stage5_{dataset_key}_wm30m_v1")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    index = json.loads((data_dir / "index.json").read_text())
    gate0 = index["gate0"]
    assert gate0["ALL_PASS"], f"Gate 0 did not pass for {dataset_key}: {gate0}"
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    episodes = index["episodes"]

    min_tr_span = (24 - 1) * train_stride + 1
    train_eps = [e for e in episodes if (not e["is_val"]) and e["length"] >= min_tr_span]
    val_eps_tr = [e for e in episodes if e["is_val"] and e["length"] >= min_tr_span]
    val_eps_160 = [e for e in episodes if e["is_val"] and e["length"] >= 160]
    assert len(val_eps_160) >= 48, f"Need >=48 val eps >=160f, got {len(val_eps_160)}"

    train_weights = np.array([e["length"] - min_tr_span + 1 for e in train_eps], dtype=np.float64)
    train_probs = train_weights / train_weights.sum()

    def _sample_batch(bs: int, rng: np.random.Generator) -> torch.Tensor:
        chosen = rng.choice(len(train_eps), size=bs, p=train_probs)
        out = torch.empty((bs, 24 * 64), dtype=torch.long)
        for i, idx_e in enumerate(chosen):
            e = train_eps[int(idx_e)]
            s = int(rng.integers(0, e["length"] - min_tr_span + 1))
            out[i] = all_tokens[e["offset"] + s : e["offset"] + s + min_tr_span : train_stride].reshape(-1).to(torch.long)
        return out

    eval_rng = np.random.default_rng(2026)

    def _build_eval_clips(ep_list: List[Dict[str, Any]], n_clips: int, n_frames: int, stride: int) -> torch.Tensor:
        span = (n_frames - 1) * stride + 1
        n_use = min(n_clips, len(ep_list))
        perm = eval_rng.permutation(len(ep_list))
        out = torch.empty((n_use, n_frames * 64), dtype=torch.long)
        for i in range(n_use):
            e = ep_list[int(perm[i])]
            out[i] = all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1).to(torch.long)
        return out

    clips_id24 = _build_eval_clips(val_eps_tr, 64, 24, train_stride)
    clips_ood_fps = _build_eval_clips(val_eps_160, 64, ood_fps_frames, 1)
    clips_long144 = _build_eval_clips(val_eps_160, 48, 144, 1)
    clips_pause88 = torch.cat(
        [clips_id24[:, : 12 * 64], clips_id24[:, 11 * 64 : 12 * 64].repeat(1, 64), clips_id24[:, 12 * 64 : 24 * 64]],
        dim=1,
    )

    def _legacy_mid_mask(clips: torch.Tensor, n_frames: int) -> torch.Tensor:
        N = clips.shape[0]
        cf = clips.view(N, n_frames, 64)
        m = torch.zeros((N, n_frames, 64), dtype=torch.bool)
        for f in range(25, n_frames):
            cur = cf[:, f, :]
            m[:, f, :] = (cur != cf[:, f - 1, :]) & (cf[:, : f - 24, :] == cur.unsqueeze(1)).any(dim=1)
        return m

    mid_mask144, non_mask144 = strict_mid_reexp_mask(clips_long144, 144, patches_per_frame=64, min_gap=24, exclude_sink_frames=2)
    mid_mask144_legacy = _legacy_mid_mask(clips_long144, 144)
    sub144 = clips_long144[:16]
    sub144_mid = mid_mask144[:16]
    sub144_mid_legacy = mid_mask144_legacy[:16]
    sub_p = clips_pause88[:16]

    @torch.no_grad()
    def _compute_ce(
        model,
        clips: torch.Tensor,
        n_frames: int,
        eval_bs: int = 8,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        evict_protect_recent_frames: int = 0,
        return_logprobs_slice: Optional[Tuple[int, int]] = None,
        return_g_stats: bool = False,
    ) -> Tuple[torch.Tensor, float, Optional[torch.Tensor], Optional[Dict[str, Any]]]:
        N = clips.shape[0]
        ce_all = torch.zeros((N, n_frames, 64), dtype=torch.float32)
        rets: List[float] = []
        ret_per_grp_acc: List[torch.Tensor] = []
        g_frame_vals: List[torch.Tensor] = []
        lp_chunks: List[torch.Tensor] = []
        need_diag = (sink_window_frames is not None) or (evict_gate_threshold is not None) or return_g_stats
        for s in range(0, N, eval_bs):
            xb = clips[s : s + eval_bs].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, diags = model(
                    xb,
                    n_frames=n_frames,
                    return_diagnostics=need_diag,
                    sink_window_frames=sink_window_frames,
                    evict_gate_threshold=evict_gate_threshold,
                    evict_protect_recent_frames=evict_protect_recent_frames,
                )
            lf = logits[:, :-1, :].float()
            ce = F.cross_entropy(lf.reshape(-1, model.vocab_size), xb[:, 1:].reshape(-1), reduction="none").view(xb.shape[0], -1)
            ce_pad = torch.zeros((xb.shape[0], n_frames * 64), device=device, dtype=torch.float32)
            ce_pad[:, 1:] = ce
            ce_all[s : s + xb.shape[0]] = ce_pad.view(xb.shape[0], n_frames, 64).cpu()
            if return_logprobs_slice is not None:
                f0, f1 = return_logprobs_slice
                lp = F.log_softmax(logits[:, f0 * 64 - 1 : f1 * 64 - 1, :].float(), dim=-1)
                lp_chunks.append(lp.cpu())
            if diags:
                if "kv_retention_frac" in diags[0]:
                    rets.append(float(np.mean([float(d["kv_retention_frac"].item()) for d in diags if "kv_retention_frac" in d])))
                if "kv_retention_per_group" in diags[0]:
                    ret_per_grp_acc.append(
                        torch.stack([d["kv_retention_per_group"].float().cpu() for d in diags if "kv_retention_per_group" in d]).mean(dim=0)
                    )
                if return_g_stats and "g_frame" in diags[0]:
                    g_frame_vals.append(
                        torch.stack([d["g_frame"].float().cpu() for d in diags if "g_frame" in d], dim=0)  # (L, B, Hk, F)
                    )
        g_stats: Optional[Dict[str, Any]] = None
        if return_g_stats and g_frame_vals:
            gf_all = torch.cat(g_frame_vals, dim=1)  # (L, N, Hk, F)
            # Exclude frame 0 (cold-start) and ruler group(s); report per-KV-group percentiles across all layers/frames!
            g_stats = {}
            for hk in range(gf_all.shape[2]):
                vals = gf_all[:, :, hk, 1:].reshape(-1).numpy()
                g_stats[f"hk{hk}"] = {
                    "mean": round(float(vals.mean()), 4),
                    "p10": round(float(np.percentile(vals, 10)), 4),
                    "p50": round(float(np.percentile(vals, 50)), 4),
                    "p90": round(float(np.percentile(vals, 90)), 4),
                    "frac_le_005": round(float((vals <= 0.05).mean()), 4),
                }
            if ret_per_grp_acc:
                g_stats["kv_ret_per_group"] = [round(float(x), 4) for x in torch.stack(ret_per_grp_acc).mean(dim=0).tolist()]
        elif ret_per_grp_acc:
            g_stats = {"kv_ret_per_group": [round(float(x), 4) for x in torch.stack(ret_per_grp_acc).mean(dim=0).tolist()]}
        return (
            ce_all,
            round(float(np.mean(rets)), 4) if rets else 1.0,
            (torch.cat(lp_chunks, dim=0) if lp_chunks else None),
            g_stats,
        )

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

    def _kl(lp_ref: torch.Tensor, lp_ev: torch.Tensor) -> float:
        return round(float((lp_ref.exp() * (lp_ref - lp_ev)).sum(dim=-1).mean().item()), 5)

    results: Dict[str, Any] = {
        "dataset": dataset_key,
        "spec": spec,
        "gate0": gate0,
        "steps": steps,
        "total_tokens_per_arm": steps * batch_size * 1536,
        "raw_epochs": round((steps * batch_size * 1536) / max(1, gate0["raw_train_tokens"]), 3),
        "train_fps_epochs": round((steps * batch_size * 1536) / max(1, gate0["unique_train_fps_tokens"]), 3),
        "arms": {},
    }
    grad_accum = batch_size // micro_bs
    ckpts: Dict[str, Path] = {}

    for arm in ARMS_STAGE5:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        rng = np.random.default_rng(seed)
        model = _make_30m_model(arm).to(device)
        n_params = model.count_parameters()
        ckpt_path = ckpt_dir / f"{arm}_s{steps}_seed{seed}.pt"

        val_curve: List[Dict[str, Any]] = []
        t_arm = time.time()
        best_step = steps
        if ckpt_path.exists():
            print(f"[Stage5 {dataset_key}] Loading cached {ckpt_path.name}...", flush=True)
            st = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(st["model"])
            val_curve = st.get("val_curve", [])
            train_s = st.get("train_s", 0.0)
            best_step = st.get("best_step", steps)
            if arm.startswith("jacobian_"):
                model.set_jacobian_eps(1e-4)
        else:
            print(
                f"\n[Stage5 {dataset_key}] === Training {arm} ({n_params:,} params) for {steps} steps "
                f"({steps*batch_size*1536/1e6:.1f}M tok, {results['train_fps_epochs']}x train-fps ep) ===",
                flush=True,
            )
            decay_p, nodecay_p = [], []
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                (nodecay_p if (p.dim() < 2 or "tok_emb" in name or "norm" in name) else decay_p).append(p)
            opt = torch.optim.AdamW(
                [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
                lr=lr_max, betas=(0.9, 0.95), fused=True,
            )
            warmup_steps = max(35, steps // 10)
            eps_anneal_steps = max(40, steps // 5)  # 140 steps for steps=700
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

                if step == 1 or step % 100 == 0 or step == steps:
                    # Evaluate on ALL 64 clips_id24 so best_val_ov matches final id24 exactly!
                    ce_v, _, _, _ = _compute_ce(model, clips_id24, 24, eval_bs=16)
                    vs = _sum_ce(ce_v, clips_id24, 1, 24)
                    tok_s = (step * batch_size * 1536) / max(time.time() - t_tr, 1e-3)
                    val_curve.append({"step": step, "tr": round(step_loss, 4), "val_ov": vs["ov"], "val_ch": vs["ch"], "gn": round(gn, 3)})
                    if step >= eps_anneal_steps and vs["ov"] < best_val_ov:
                        best_val_ov = vs["ov"]
                        best_step = step
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    print(
                        f"  [{dataset_key:14s} {arm:26s}] step {step:3d}/{steps} | tr={step_loss:.4f} "
                        f"val={vs['ov']:.4f}/{vs['ch']:.4f} (best={best_val_ov:.4f}@{best_step}) gn={gn:.2f} ({tok_s/1e3:.1f}k tok/s)",
                        flush=True,
                    )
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
        ce_id, _, _, _ = _compute_ce(model, clips_id24, 24, eval_bs=16)
        ea = _sum_ce(ce_id, clips_id24, 1, 24)
        unp_f12 = _sum_ce(ce_id, clips_id24, 12, 13)["ch"]
        unp_post = _sum_ce(ce_id, clips_id24, 12, 24)["ch"]

        ce_fps, _, _, _ = _compute_ce(model, clips_ood_fps, ood_fps_frames, eval_bs=4)
        eb = _sum_ce(ce_fps, clips_ood_fps, ood_fps_eval_start, ood_fps_frames)

        is_hel = arm in ("naive_helical_mean_rot", "jacobian_helical_2tier_w4")
        ce_144, _, _, g_stats_144 = _compute_ce(model, clips_long144, 144, eval_bs=2, return_g_stats=is_hel)
        b1_23 = _sum_ce(ce_144, clips_long144, 1, 24)
        b48_95 = _sum_ce(ce_144, clips_long144, 48, 96)
        b96_143 = _sum_ce(ce_144, clips_long144, 96, 144)
        mid_re = _sum_ce(ce_144, clips_long144, 24, 144, mask=mid_mask144)["masked"]
        mid_re_legacy = _sum_ce(ce_144, clips_long144, 24, 144, mask=mid_mask144_legacy)["masked"]
        non_re = _sum_ce(ce_144, clips_long144, 24, 144, mask=non_mask144)["masked"]

        ce_p, _, _, g_stats_p = _compute_ce(model, clips_pause88, 88, eval_bs=4, return_g_stats=is_hel)
        pf76 = _sum_ce(ce_p, clips_pause88, 76, 77)["ch"]
        ppost = _sum_ce(ce_p, clips_pause88, 76, 88)["ch"]

        arm_out: Dict[str, Any] = {
            "params": n_params,
            "train_s": train_s,
            "best_step": best_step,
            "val_curve": val_curve,
            "id24": ea,
            "ood_fps": eb,
            "long144f": {
                "b1_23": b1_23, "b48_95": b48_95, "b96_143": b96_143,
                "mid_re": mid_re, "mid_re_legacy": mid_re_legacy, "non_re": non_re,
            },
            "pause64": {"f76_ch": pf76, "df76": round(pf76 - unp_f12, 4), "post_ch": ppost, "dall": round(ppost - unp_post, 4)},
            "eviction": {},
        }
        if g_stats_144 is not None:
            arm_out["g_frame_stats_144f"] = g_stats_144
        if g_stats_p is not None:
            arm_out["g_frame_stats_pause64"] = g_stats_p

        if is_hel:
            ce_ref, _, lp_ref, _ = _compute_ce(model, sub144, 144, eval_bs=2, return_logprobs_slice=(96, 144))
            ref96 = _sum_ce(ce_ref, sub144, 96, 144)
            wprot = 4 if arm == "naive_helical_mean_rot" else 0
            ce_ev, ret_ev, lp_ev, ev_gs = _compute_ce(
                model, sub144, 144, eval_bs=2, evict_gate_threshold=0.05, evict_protect_recent_frames=wprot, return_logprobs_slice=(96, 144)
            )
            ev96 = _sum_ce(ce_ev, sub144, 96, 144)
            ev_mid = _sum_ce(ce_ev, sub144, 24, 144, mask=sub144_mid)["masked"]
            assert lp_ref is not None and lp_ev is not None
            arm_out["eviction"]["long144_tau005"] = {
                "w_protect": wprot,
                "kv_ret": ret_ev,
                "kv_ret_per_group": (ev_gs or {}).get("kv_ret_per_group"),
                "dense_ov": ref96["ov"], "dense_st": ref96["st"], "dense_ch": ref96["ch"],
                "ov": ev96["ov"], "delta_ov": round(ev96["ov"] - ref96["ov"], 4),
                "st": ev96["st"], "ch": ev96["ch"], "delta_ch": round(ev96["ch"] - ref96["ch"], 4),
                "mid_re": ev_mid, "kl": _kl(lp_ref, lp_ev),
            }
            ce_pr, _, lp_pr, _ = _compute_ce(model, sub_p, 88, eval_bs=4, return_logprobs_slice=(76, 88))
            ce_pe, ret_pe, lp_pe, _ = _compute_ce(
                model, sub_p, 88, eval_bs=4, evict_gate_threshold=0.05, evict_protect_recent_frames=wprot, return_logprobs_slice=(76, 88)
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
                ce_ms, _, _, _ = _compute_ce(model, clips_long144, 144, eval_bs=2)
                ms96 = _sum_ce(ce_ms, clips_long144, 96, 144)
                arm_out["vault_mscale_144f"] = {
                    **ms96,
                    "mid_re": _sum_ce(ce_ms, clips_long144, 24, 144, mask=mid_mask144)["masked"],
                }

        results["arms"][arm] = arm_out
        print(
            f"[Stage5 {dataset_key}] Done {arm:26s} ({time.time()-t_arm:5.1f}s, best@{best_step}) | "
            f"ID={ea['ov']:.3f}/{ea['ch']:.3f} OOD_FPS={eb['ov']:.3f}/{eb['ch']:.3f} "
            f"L144={b96_143['ov']:.3f}/{b96_143['ch']:.3f}(St={b96_143['st']:.3f}) "
            f"MidRe={mid_re:.3f} NonRe={non_re:.3f} Pause_f76={pf76:.3f}(Δall={arm_out['pause64']['dall']:+.3f})",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    # Exact equal-KV Sink(2)+W matched eviction controls on ALL 3 baselines (including standard_mrope_2tier_w4!)
    ret_naive = results["arms"]["naive_helical_mean_rot"]["eviction"]["long144_tau005"]["kv_ret"]
    ret_jac = results["arms"]["jacobian_helical_2tier_w4"]["eviction"]["long144_tau005"]["kv_ret"]

    for base_arm in ("standard_mrope_w2ruler", "hope_hybrid_t_w2ruler", "standard_mrope_2tier_w4"):
        m = _make_30m_model(base_arm).to(device)
        m.load_state_dict(torch.load(ckpts[base_arm], map_location=device, weights_only=False)["model"])
        m.eval()
        is_2t = base_arm == "standard_mrope_2tier_w4"
        for tgt_name, tgt_ret in [("naive_helical_mean_rot", ret_naive), ("jacobian_helical_2tier_w4", ret_jac)]:
            # Exact W matching total KV retention:
            #   1-tier w2ruler: ret = (3*(2+W)/144 + 2/144) / 4  => W = round((4*ret*144 - 2)/3 - 2)
            #   2-tier (W=4,2): ret = (2*(2+W)/144 + 6/144) / 4  => W = round((4*ret*144 - 6)/2 - 2)
            if is_2t:
                w_rec = max(1, int(round((4.0 * tgt_ret * 144.0 - 6.0) / 2.0 - 2.0)))
            else:
                w_rec = max(1, int(round((4.0 * tgt_ret * 144.0 - 2.0) / 3.0 - 2.0)))
            ce_sw, ret_sw, _, _ = _compute_ce(m, sub144, 144, eval_bs=2, sink_window_frames=(2, w_rec))
            sw96 = _sum_ce(ce_sw, sub144, 96, 144)
            results["arms"][base_arm]["eviction"][f"sink_matched_{tgt_name}"] = {
                "sink_w": [2, w_rec],
                "kv_ret": ret_sw,
                **sw96,
                "mid_re": _sum_ce(ce_sw, sub144, 24, 144, mask=sub144_mid)["masked"],
                "mid_re_legacy": _sum_ce(ce_sw, sub144, 24, 144, mask=sub144_mid_legacy)["masked"],
            }
        # Also evaluate Sink(2)+W(22) (=24f exact training horizon) on Pause64 so Pause64 Sink+W blind spot is measured!
        ce_psw, ret_psw, _, _ = _compute_ce(m, sub_p, 88, eval_bs=4, sink_window_frames=(2, 22))
        results["arms"][base_arm]["eviction"]["pause64_sink2_w22"] = {
            "sink_w": [2, 22],
            "kv_ret": ret_psw,
            "f76_ch": _sum_ce(ce_psw, sub_p, 76, 77)["ch"],
            "post_ch": _sum_ce(ce_psw, sub_p, 76, 88)["ch"],
        }
        del m
        torch.cuda.empty_cache()

    elapsed = round(time.time() - t0, 1)
    est_cost = round((elapsed / 3600.0) * H100_RATE_PER_HR, 4)
    results["elapsed_s"] = elapsed
    results["est_cost_usd"] = est_cost
    print(f"[Stage5 {dataset_key}] ALL 5 ARMS COMPLETE in {elapsed}s (~${est_cost:.3f}).", flush=True)
    return results


@app.local_entrypoint()
def main(dataset: str = "utaustin_mutex", steps: int = 700, tokenize_only: bool = False):
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    g0 = run_stage5_tokenize.remote(dataset_key=dataset)
    (out_dir / f"stage5_{dataset}_gate0.json").write_text(json.dumps(g0, indent=2))
    print(f"Saved results/stage5_{dataset}_gate0.json (ALL_PASS={g0['ALL_PASS']}, cost~${g0['est_cost_usd']:.3f})")
    if tokenize_only or not g0["ALL_PASS"]:
        if not g0["ALL_PASS"]:
            raise RuntimeError(f"Gate 0 FAILED for {dataset} — aborting training cleanly before spending GPU budget!")
        return
    rep = run_stage5_train_eval.remote(dataset_key=dataset, steps=steps)
    rep["total_est_cost_usd"] = round(g0["est_cost_usd"] + rep["est_cost_usd"], 4)
    suffix = "" if steps == 700 else f"_s{steps}"
    out_p = out_dir / f"stage5_{dataset}{suffix}_results.json"
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"Saved {out_p} (total cost~${rep['total_est_cost_usd']:.3f})")
